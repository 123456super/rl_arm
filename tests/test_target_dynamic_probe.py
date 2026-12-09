"""Dynamic branches and frozen-gate transfer must preserve actual scene state."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_risk_sac.envs.generalization_scenes import SceneObject, crossing_motion, motion_position
from rl_risk_sac.envs.thesis_scene_replay import export_dynamic_branch, import_static_branch
from rl_risk_sac.risk.dynamic_probe import DynamicProbeEnv, existing_objects, install_mover
from rl_risk_sac.risk.rl_gate import gate_features
from rl_risk_sac.risk.static_gate import risk_features
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.utils.config import load_config


@pytest.fixture
def dynamic_scene():
    torch.set_num_threads(1)
    config=load_config('configs/experiments/paper_s2_target_multi_shelf_probe.yaml')
    env=DynamicProbeEnv(config)
    try:
        env.configure_episode('static',terminate_on_success=False)
        env.reset(seed=41001)
        statics=existing_objects(env)
        motion=crossing_motion(np.array([.8,.5,.8]),[1,0,0],5.,.15,.05)
        mover=SceneObject('box',np.array([.04,.04,.08]),np.array([0.,0.,0.,1.]),
                          motion_position(motion,0.),'probe',motion)
        obs,info=install_mover(env,statics,mover)
        yield env,obs,info,statics
    finally:
        env.close()


def test_dynamic_composition_preserves_all_shelf_panels_and_fills_eight_slots(dynamic_scene):
    env,obs,info,statics=dynamic_scene
    assert len(statics)==6 and len(env.obstacle_positions)==7
    assert env.obstacle_dynamic_mask.tolist()==[False]*6+[True]
    assert env.contract.scene=='hybrid'
    assert obs.shape==(130,) and np.isfinite(obs).all()
    assert np.sum(obs[-8:])==8
    for i,obj in enumerate(statics):
        np.testing.assert_array_equal(env.obstacle_positions[i],obj.position)
    assert env.dynamic_position_history[-1][-1][0]==0
    assert all(t<=0 for t,_ in env.dynamic_position_history[-1])


def test_supervised_static_guard_stays_strict_and_dynamic_gate_is_explicit(dynamic_scene):
    env,obs,*_=dynamic_scene
    a=np.zeros(6,dtype=np.float32)
    with pytest.raises(ValueError,match='static scenes only'):
        risk_features(env,obs,a)
    with pytest.raises(ValueError,match='static scenes only'):
        gate_features(env,obs,a,a)
    f=gate_features(env,obs,a,a,swept_transfer=True)
    assert all(np.isfinite(x).all() for x in f.values())
    assert f['obstacles'].shape==(8,11)
    env.dynamic_prediction_enabled=False
    with pytest.raises(ValueError,match='one predicted mover'):
        gate_features(env,obs,a,a,swept_transfer=True)


def test_dynamic_branch_restores_phase_history_controller_and_solver_state(dynamic_scene):
    env,obs,*_=dynamic_scene
    packet=export_dynamic_branch(env)
    history=deepcopy(env.dynamic_position_history)
    action=np.zeros(6,dtype=np.float32)
    first=env.step(action)
    world=sim._world(env.client_id)
    state=(world.data.qpos.copy(),world.data.qvel.copy(),world.data.qacc_warmstart.copy())
    positions=env.obstacle_positions.copy()
    assert env.dynamic_motion_time>0
    import_static_branch(env,packet)
    assert env.dynamic_motion_time==0 and env.step_count==0
    assert [t for t,_ in env.dynamic_position_history[-1]]==[t for t,_ in history[-1]]
    second=env.step(action)
    world=sim._world(env.client_id)
    for a,b in zip(state,[world.data.qpos,world.data.qvel,world.data.qacc_warmstart]):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(first[0],second[0])
    np.testing.assert_array_equal(positions,env.obstacle_positions)


def test_oracle_future_is_only_an_evaluation_mode_and_matches_physical_motion(dynamic_scene):
    env,*_=dynamic_scene
    env.prediction_evaluation_mode='oracle'
    positions=env._predicted_obstacle_positions(6)
    motion=(env.dynamic_motion_centers[6],env.dynamic_motion_directions[6],
            env.dynamic_motion_amplitudes[6],env.dynamic_motion_angular_frequencies[6],
            env.dynamic_motion_phases[6])
    expected=np.stack([motion_position(motion,float(t)) for t in env.dynamic_prediction_times])
    np.testing.assert_allclose(positions[1:],expected,atol=1e-7)
    assert positions.shape==(4,3)
    env.prediction_evaluation_mode='current'
    np.testing.assert_array_equal(env._predicted_obstacle_positions(6),env.obstacle_positions[6][None])


@pytest.mark.parametrize('start',[.1,.2])
def test_shifted_sweep_interpolates_boundary_and_stays_inside_full_box(dynamic_scene,monkeypatch,start):
    env,*_=dynamic_scene
    times=np.r_[0.,env.dynamic_prediction_times]
    positions=(env.obstacle_positions[6]+times[:,None]*np.array([.05,0.,0.])).astype(np.float32)
    monkeypatch.setattr(env,'_predicted_obstacle_positions',lambda index:positions.copy())
    full_center,full_half,full_points=env._predicted_obstacle_envelope(6)
    np.testing.assert_array_equal(full_points,positions)
    before=(env.robot.joint_state_exact()[0],env.obstacle_positions.copy(),env.dynamic_motion_time)
    env.set_prediction_window(start)
    center,half,points=env._predicted_obstacle_envelope(6)
    np.testing.assert_allclose(points[0],positions[0]+[.05*start,0,0],atol=1e-7)
    np.testing.assert_array_equal(points[-1],positions[-1])
    assert len(points)==1+sum(times>start)
    assert np.all(center-half>=full_center-full_half-1e-7)
    assert np.all(center+half<=full_center+full_half+1e-7)
    np.testing.assert_allclose(half[0],full_half[0]-.05*start/2,atol=1e-7)
    np.testing.assert_array_equal(env.robot.joint_state_exact()[0],before[0])
    np.testing.assert_array_equal(env.obstacle_positions,before[1])
    assert env.dynamic_motion_time==before[2]


def test_shifted_window_preserves_static_features_masks_and_branch_state(dynamic_scene):
    env,original,*_=dynamic_scene
    env.set_prediction_window(.2)
    obs,*_=env._observe()
    np.testing.assert_array_equal(obs[34:34+6*11],original[34:34+6*11])
    np.testing.assert_array_equal(obs[-8:],original[-8:])
    packet=export_dynamic_branch(env)
    env.set_prediction_window(.1)
    import_static_branch(env,packet)
    assert env.prediction_window_start_s==.2


@pytest.mark.parametrize('start',[-.1,float('nan'),float('inf'),.416667,1.])
def test_window_rejects_missing_or_outside_prediction_support(dynamic_scene,start):
    env,*_=dynamic_scene
    with pytest.raises(ValueError,match='window start'):
        env.set_prediction_window(start)
