"""Bound execution, not just Gaussian means; preserve PPO sample likelihoods."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import Normal

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.joint_motion_controller import BoundedJointMotionController
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config, validate_config

CONFIG = Path(__file__).resolve().parents[1] / 'configs/experiments/paper_s1_single_obb_smooth_10deg_delta3_horizon120_2m.yaml'


def config():
    cfg = load_config(CONFIG)
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['ppo'].update(epochs=1, minibatch_size=8, hidden_dims=[16, 16])
    return cfg


def observations(agent, n=8):
    obs = np.random.default_rng(31).normal(0, .1, (n, agent.obs_dim)).astype(np.float32)
    if agent.stage == 's0':
        return obs
    start = 34 + agent.max_obstacles * agent.obstacle_feature_dim
    obs[:, start:start+agent.max_obstacles] = 0
    obs[:, start:start+2] = 1
    return obs


def test_experiment_motion_parameters_and_action_ranges():
    cfg = config()
    assert cfg['thesis']['horizon'] == 100
    assert cfg['thesis']['control_dt'] == pytest.approx(0.4)
    assert cfg['thesis']['horizon'] * cfg['thesis']['control_dt'] == pytest.approx(40)
    motion = cfg['thesis']['joint_motion_controller']
    assert motion['enabled'] is True
    assert motion['position_gain_s_inv'] == 3
    assert motion['trajectory_smoothing']['enabled'] is True
    assert motion['trajectory_smoothing']['butterworth_cutoff_hz'] == pytest.approx(0.5)
    assert motion['trajectory_smoothing']['quintic_blend_duration_s'] == pytest.approx(0.4)
    np.testing.assert_allclose(np.rad2deg(motion['joint_velocity_limits_rad_s']), 30)
    np.testing.assert_allclose(np.rad2deg(motion['joint_acceleration_limits_rad_s2']), 130)
    assert np.rad2deg(cfg['thesis']['qdot_observation_scale']) == pytest.approx(30)
    assert np.rad2deg(cfg['thesis']['joint_delta_limit_rad']) == pytest.approx(3)
    assert np.rad2deg(cfg['thesis']['residual_joint_delta_limit_rad']) == pytest.approx(6)


def test_speed_validation_accepts_30_degrees_but_rejects_higher_limits():
    cfg = config()
    validate_config(cfg)
    cfg['thesis']['joint_motion_controller']['joint_velocity_limits_rad_s'][0] = np.deg2rad(30.1)
    with pytest.raises(ValueError, match='must not exceed 30 deg/s'):
        validate_config(cfg)


@pytest.mark.parametrize('deterministic', [True, False])
def test_both_policy_mean_and_training_samples_are_bounded(deterministic):
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config())
    obs = observations(agent, 2048)
    with torch.no_grad():
        agent.actor[-1].bias.fill_(10)
        agent.residual_actor[-1].bias.copy_(torch.tensor([-1., -.2, -.08, .08, .2, 1.]))
        agent.actor_log_std.fill_(0)
    action, logp, _, policy = agent.act(obs, deterministic=deterministic)
    base = agent.predict_base_actions(obs)
    assert np.max(np.abs(base)) <= np.deg2rad(3)+1.e-7
    assert np.max(np.abs(action-base)) <= np.deg2rad(6)+1.e-7
    assert np.max(np.abs(action)) <= np.deg2rad(9)+1.e-7
    assert np.max(np.abs(policy['residual_actions'])) <= np.deg2rad(6)+1.e-7
    assert np.isfinite(logp).all()
    assert np.max(np.abs(policy['raw_actions']-base)) > np.deg2rad(6)


def test_log_prob_matches_sample_and_transform_jacobian():
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config())
    obs = observations(agent)
    action, saved_logp, _, policy = agent.act(obs, episode_fraction=.4)
    x = torch.from_numpy(obs)
    latent = torch.from_numpy(policy['raw_actions'])
    scale = torch.from_numpy(policy['std_scale'])
    recomputed = agent._log_prob(x, latent, scale)
    np.testing.assert_allclose(recomputed.detach().numpy(), saved_logp, atol=5.e-6)
    dist = agent._dist(x)
    base = torch.from_numpy(agent.predict_base_actions(obs))
    z = (latent-base)/agent.residual_action_limit
    manual_jacobian = torch.log1p(-torch.tanh(z).square()).sum(-1)
    expected = Normal(dist.mean,dist.stddev*scale).log_prob(latent).sum(-1)-manual_jacobian
    torch.testing.assert_close(recomputed,expected)
    np.testing.assert_allclose(action, (base+agent._squash_residual(latent-base)).detach().numpy())
    old_latent_logp = Normal(dist.mean,dist.stddev*scale).log_prob(latent).sum(-1).detach()
    with torch.no_grad():
        agent.residual_actor[-1].bias.add_(.0001)
    new_dist=agent._dist(x)
    latent_ratio=Normal(new_dist.mean,new_dist.stddev*scale).log_prob(latent).sum(-1)-old_latent_logp
    physical_ratio=agent._log_prob(x,latent,scale)-torch.from_numpy(saved_logp)
    torch.testing.assert_close(latent_ratio,physical_ratio,atol=5.e-6,rtol=1.e-5)


def test_saturated_transform_has_finite_density_entropy_and_gradients():
    agent=ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM,6,config())
    obs=observations(agent)
    with torch.no_grad():
        agent.residual_actor[-1].bias.fill_(100)
    _,logp,_,policy=agent.act(obs)
    assert np.isfinite(logp).all()
    x=torch.from_numpy(obs)
    entropy=agent._policy_entropy(x,agent._dist(x),torch.from_numpy(policy['std_scale']))
    assert torch.isfinite(entropy)
    (-entropy).backward()
    assert torch.isfinite(agent.residual_actor[-1].bias.grad).all()
    assert agent.residual_actor[-1].bias.grad.abs().sum()>0


def test_update_uses_latent_samples_and_preserves_frozen_base():
    agent=ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM,6,config())
    obs=observations(agent)
    base_before=deepcopy(agent.actor.state_dict())
    _,logp,values,policy=agent.act(obs)
    batch=dict(obs=obs,actions=policy['raw_actions'],std_scale=policy['std_scale'],
               logp=logp,advantages=np.linspace(-1,1,len(obs),dtype=np.float32),returns=values+.1)
    metrics=agent.update(batch,progress=0)
    assert metrics['optimizer_steps']==metrics['critic_optimizer_steps']==1
    assert np.isfinite(metrics['entropy'])
    for key,value in base_before.items():
        torch.testing.assert_close(agent.actor.state_dict()[key],value,rtol=0,atol=0)


def test_deployment_handoff_and_checkpoint_roundtrip():
    cfg=config()
    agent=ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM,6,cfg)
    obs=observations(agent)
    action,_,_,details=agent.act_for_deployment(obs,np.full(len(obs),.02))
    np.testing.assert_array_equal(action,details['base_actions'])
    restored=ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM,6,cfg)
    restored.load_state_dict(agent.state_dict())
    np.testing.assert_array_equal(agent.act(obs,deterministic=True)[0],restored.act(obs,deterministic=True)[0])
    cfg['thesis']['residual_joint_delta_limit_rad']=None
    unbounded=ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM,6,cfg)
    with pytest.raises(ValueError,match='action bound differs'):
        unbounded.load_state_dict(agent.state_dict())


def test_legacy_checkpoint_load_retains_weights_but_explicitly_changes_distribution():
    cfg=config()
    cfg['thesis']['residual_joint_delta_limit_rad']=None
    old=ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM,6,cfg)
    state=deepcopy(old.state_dict())
    state.pop('residual_joint_delta_limit_rad')
    state.pop('action_distribution')
    cfg['thesis']['residual_joint_delta_limit_rad']=np.deg2rad(6)
    target=ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM,6,cfg)
    with pytest.warns(UserWarning,match='unbounded checkpoint'):
        target.load_state_dict(state)
    for name in ['actor','residual_actor','actor_obstacle_encoder','value']:
        for key,value in getattr(old,name).state_dict().items():
            torch.testing.assert_close(getattr(target,name).state_dict()[key],value,rtol=0,atol=0)
    torch.testing.assert_close(target.actor_log_std,old.actor_log_std)


def test_s0_and_legacy_unbounded_policies_keep_original_distribution():
    from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM
    for stage,limit in [('s0',np.deg2rad(6)),('s1',None)]:
        cfg=config()
        cfg['thesis']['stage']=stage
        cfg['thesis']['residual_joint_delta_limit_rad']=limit
        dimension=S0_OBSERVATION_DIM if stage=='s0' else REFERENCE_PPO_OBSERVATION_DIM
        agent=ThesisPPOAgent(dimension,6,cfg)
        assert getattr(agent,'residual_action_limit',None) is None
        obs=observations(agent)
        action,logp,_,policy=agent.act(obs)
        np.testing.assert_array_equal(action,policy['raw_actions'])
        x=torch.from_numpy(obs)
        torch.testing.assert_close(agent._dist(x).mean,agent._actor_output(x))


@pytest.mark.parametrize('bad',[0,-1,float('nan'),float('inf'),True])
def test_config_rejects_invalid_residual_bounds(bad):
    cfg=config()
    cfg['thesis']['residual_joint_delta_limit_rad']=bad
    with pytest.raises(ValueError,match='residual_joint_delta_limit_rad'):
        validate_config(cfg)


def test_controller_integral_distinguishes_two_three_five_and_six_degrees():
    motion = config()['thesis']['joint_motion_controller']
    displacements=[]
    for degrees in [2,3,5,6,9]:
        controller=BoundedJointMotionController(
            joint_velocity_limits=np.asarray(motion['joint_velocity_limits_rad_s']),
            joint_acceleration_limits=np.asarray(motion['joint_acceleration_limits_rad_s2']),
            position_gain=motion['position_gain_s_inv'],position_tolerance=.0005,
            trajectory_smoothing_enabled=True,
            butterworth_cutoff_hz=0.5,quintic_blend_duration_s=0.4,
        )
        q=np.zeros(6)
        target=np.full(6,np.deg2rad(degrees))
        controller.begin_policy_step(q,target,.4)
        for _ in range(50):
            command=controller.command(q,target,.008)
            assert np.max(np.abs(command.velocity))<=np.deg2rad(30)+1.e-7
            assert not command.joint_acceleration_limited
            q+=command.velocity*.008
        displacements.append(np.rad2deg(q[0]))
    assert np.all(np.diff(displacements)>0)


def test_s1_controller_does_not_flatten_bounded_requests_or_reversals():
    thesis = config()['thesis']
    motion = thesis['joint_motion_controller']
    smoothing = motion['trajectory_smoothing']
    controller = BoundedJointMotionController(
        joint_velocity_limits=np.asarray(motion['joint_velocity_limits_rad_s']),
        joint_acceleration_limits=np.asarray(motion['joint_acceleration_limits_rad_s2']),
        position_gain=motion['position_gain_s_inv'],
        position_tolerance=motion['position_tolerance_rad'],
        trajectory_smoothing_enabled=smoothing['enabled'],
        butterworth_cutoff_hz=smoothing['butterworth_cutoff_hz'],
        quintic_blend_duration_s=smoothing['quintic_blend_duration_s'],
    )
    maximum_delta = thesis['joint_delta_limit_rad'] + thesis['residual_joint_delta_limit_rad']
    rng = np.random.default_rng(11001)
    requests = np.concatenate([
        np.full(12, maximum_delta), np.full(12, -maximum_delta),
        np.tile([maximum_delta, maximum_delta, -maximum_delta, -maximum_delta], 20),
        rng.uniform(-maximum_delta, maximum_delta, 100),
    ])
    dt = 1.0 / motion['real_control_frequency_hz']
    updates = round(thesis['control_dt'] / dt)
    q = np.zeros(6)
    for delta in requests:
        target = q + delta
        _, boundary_velocity_limited = controller._target_velocity(q, target)
        assert not boundary_velocity_limited
        controller.begin_policy_step(q, target, thesis['control_dt'])
        for _ in range(updates):
            command = controller.command(q, target, dt)
            alpha = controller._quintic_smoothstep(
                controller.blend_elapsed_s / smoothing['quintic_blend_duration_s']
            )
            blended = controller.blend_start_velocity + alpha * (
                controller.blend_target_velocity - controller.blend_start_velocity
            )
            # With smoothing, this blended velocity is the actual pre-limit
            # command; the instantaneous P-velocity diagnostic is not executed.
            assert np.all(np.abs(blended) < controller.velocity_limits)
            assert not command.joint_acceleration_limited
            np.testing.assert_allclose(command.velocity, blended, atol=1.e-7, rtol=0)
            q += command.velocity * dt


def test_physical_env_uses_new_controller_and_distinguishes_increments():
    env=ThesisHomotopyEnv(config())
    displacements=[]
    try:
        for degrees in [2,3,5,6]:
            env.configure_episode('none')
            env.reset(seed=41057)
            q0,_=env.robot.joint_state_exact()
            action=np.zeros(6,dtype=np.float32)
            action[0]=np.deg2rad(degrees)
            _,_,_,_,_,info=env.step(action)
            q1,_=env.robot.joint_state_exact()
            displacements.append(float(np.rad2deg(q1[0]-q0[0])))
            assert info['controller_updates']==50
            assert env.motion_controller.position_gain==3
            assert env.motion_controller.trajectory_smoothing_enabled
            np.testing.assert_allclose(env.motion_controller.acceleration_limits,np.deg2rad(130))
            np.testing.assert_allclose(env.motion_controller.velocity_limits,np.deg2rad(30))
        assert np.all(np.diff(displacements)>0)
    finally:
        env.close()
