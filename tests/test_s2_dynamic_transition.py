"""S2 warm-start and late-obstacle behavior must preserve the S1 policy contract."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.tasks.reference_reaching import compose_bidirectional_action
from rl_risk_sac.utils.config import load_config, validate_config
from rl_risk_sac.prediction.obstacle_lstm import load_lstm_predictor
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.utils.obstacle_counts import hybrid_static_count_distribution

ROOT=Path(__file__).resolve().parents[1]

def config():
    cfg=load_config(ROOT/'configs/experiments/paper_s2_lstm_sweep_single.yaml')
    cfg['device']='cpu';cfg['device_selection']['print_summary']=False
    return cfg

def test_s1_to_s2_transfer_is_explicit_and_preserves_all_policy_modules():
    cfg=config();source_cfg=deepcopy(cfg);source_cfg['thesis']['stage']='s1'
    source=ThesisPPOAgent(130,6,source_cfg)
    target=ThesisPPOAgent(130,6,cfg)
    state=source.state_dict()
    with pytest.raises(ValueError,match='incompatible checkpoint'):
        load_policy_for_evaluation(target,state)
    mode=load_policy_for_evaluation(target,state,allow_stage_transfer=True)
    assert mode=='stage_transfer' and target.stage=='s2'
    for name in ['actor','residual_actor','actor_obstacle_encoder','value','value_obstacle_encoder']:
        assert all(torch.equal(v,getattr(target,name).state_dict()[k]) for k,v in getattr(source,name).state_dict().items())
    assert torch.equal(source.actor_log_std,target.actor_log_std)

def test_incoming_obstacle_after_goal_handoff_reactivates_only_reversible_control():
    base=np.full((1,6),.01,dtype=np.float32);residual=np.full((1,6),.02,dtype=np.float32)
    safe=np.full((1,8),.12);goal=np.array([.04])
    _,_,_,latch=compose_bidirectional_action(base,residual,safe,safe,goal,residual_cutoff_position_m=.05)
    assert latch[0]
    current=safe.copy();predicted=safe.copy();current[0,6]=.035;predicted[0,6]=.015
    _,old_base,old_residual,_=compose_bidirectional_action(base,residual,current,predicted,goal,
        residual_cutoff_position_m=.05,base_handoff_latched=latch)
    _,new_base,new_residual,new_latch=compose_bidirectional_action(base,residual,current,predicted,goal)
    assert old_base[0]==1 and old_residual[0]==0
    assert new_base[0]<1 and new_residual[0]>0 and not new_latch[0]

def test_formal_lstm_is_explicitly_frozen_and_keeps_legacy_horizon():
    predictor=load_lstm_predictor(ROOT/'outputs/base_models/s2_obstacle_lstm_frozen_v1/obstacle_lstm_frozen.pt',
        expected_history_length=10,expected_history_hz=30.,expected_horizon_times=np.array([.4/3,.8/3,.4]))
    assert not predictor.model.training
    assert all(not p.requires_grad for p in predictor.model.parameters())
    assert predictor.horizon_times[-1] == pytest.approx(100/240)

def test_invalid_dynamic_endpoint_scope_is_rejected():
    cfg=config();cfg['thesis']['dynamic_endpoint_clearance_scope']='future_oracle'
    with pytest.raises(ValueError,match='dynamic_endpoint_clearance_scope'):
        validate_config(cfg)

@pytest.mark.parametrize('total_count',[2,3,4,5])
def test_hybrid_episode_contains_exactly_one_mover_and_requested_static_context(total_count):
    cfg=load_config(ROOT/'configs/experiments/paper_s2_lstm_sweep_count1to5.yaml')
    cfg['device']='cpu';cfg['device_selection']['print_summary']=False
    cfg['thesis']['hybrid_static_obstacle_count_probabilities']={total_count-1:1.}
    env=ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('hybrid',terminate_on_success=False)
        obs,info=env.reset(seed=61001)
        assert info['obstacle_count']==total_count and info['dynamic_obstacle_count']==1
        assert info['static_obstacle_count']==total_count-1
        before=env.obstacle_positions.copy()
        env.step(np.zeros(6,dtype=np.float32))
        np.testing.assert_array_equal(env.obstacle_positions[1:],before[1:])
        assert np.linalg.norm(env.obstacle_positions[0]-before[0])>1.e-6
        assert env.observation_space.contains(obs)
    finally:
        env.close()

def test_moving_scene_count_mixture_matches_requested_total_count_proportions():
    cfg=load_config(ROOT/'configs/experiments/paper_s2_lstm_sweep_count1to5.yaml')
    thesis=cfg['thesis'];counts,probabilities=hybrid_static_count_distribution(thesis)
    motion_mass=thesis['scene_mixture']['s2']['dynamic']+thesis['scene_mixture']['s2']['hybrid']
    np.testing.assert_array_equal(counts,[1,2,3,4])
    np.testing.assert_allclose(np.r_[thesis['scene_mixture']['s2']['dynamic']/motion_mass,
        probabilities*thesis['scene_mixture']['s2']['hybrid']/motion_mass],[.05,.10,.20,.25,.40])

@pytest.mark.parametrize('weights',[{}, {1:-1}, {1:float('nan')}, {1:0}, {7:1}, {1.5:1}])
def test_invalid_hybrid_count_distributions_fail_before_sampling(weights):
    cfg=config();cfg['thesis']['hybrid_static_obstacle_count_probabilities']=weights
    with pytest.raises(ValueError):
        validate_config(cfg)
