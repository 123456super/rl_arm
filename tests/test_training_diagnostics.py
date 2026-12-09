from copy import deepcopy
from unittest.mock import patch
import numpy as np
import pytest
from test_mujoco_speed_paths import config
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import export_static_scene, import_static_scene


def test_minimal_diagnostics_preserves_policy_reward_control_and_substep_contacts():
    cfg=config(2);envs=[]
    try:
        envs=[ThesisHomotopyEnv(deepcopy(cfg)) for _ in range(2)]
        full,small=envs
        for env in envs:
            env.configure_episode('static',terminate_on_success=False);env.reset(seed=41001)
        small.set_training_diagnostics('minimal')
        np.testing.assert_array_equal(full._observe()[0],small._observe()[0])
        def forbidden(*args,**kwargs):raise AssertionError('disabled diagnostic was evaluated')
        with patch.object(small,'_mesh_link_clearances',side_effect=forbidden), \
             patch.object(small,'_self_geometry',side_effect=forbidden), \
             patch.object(small,'_envelope_link_motion',side_effect=forbidden), \
             patch.object(small,'_collision_events',wraps=small._collision_events) as contacts:
            for i in range(4):
                action=np.array([.01,-.07,.04,-.03,.02,-.01],dtype=np.float32)
                predictions=[e.base_clearance_changes(action) for e in envs]
                np.testing.assert_array_equal(*predictions)
                a,b=[e.step(action,base_clearance_changes=x) for e,x in zip(envs,predictions)]
                np.testing.assert_array_equal(a[0],b[0]);assert a[1]==b[1] and a[3:5]==b[3:5]
                assert np.isnan(b[2]) and b[-1]['cost'] is None and not b[-1]['cost_measured']
                for key in ['collision','self_collision','environment_collision','joint_limit','success',
                            'process_envelope_minimum_m','process_envelope_queries',
                            'process_envelope_below_margin_duration_s','endpoint_envelope_minimum_m',
                            'reference_near_penalty','executed_substeps','controller_updates']:
                    assert a[-1][key]==b[-1][key]
                for key in ['risk_global','self_d_min','swept_d_min','ttc_body']:
                    assert b[-1][key] is None
                assert b[-1]['swept_clearance_queries']==0
                assert b[-1]['executed_substeps']==96 and b[-1]['process_envelope_queries']==97
                assert contacts.call_count==(i+1)*96
                for x,y in zip(full.robot.joint_state_exact(),small.robot.joint_state_exact()):np.testing.assert_array_equal(x,y)
                for x,y in zip(full.motion_controller._state_snapshot(),small.motion_controller._state_snapshot()):np.testing.assert_array_equal(x,y)
                assert full.rng.bit_generator.state==small.rng.bit_generator.state
    finally:
        for e in envs:e.close()


def test_imported_scene_keeps_local_diagnostic_mode_in_both_directions():
    envs=[]
    try:
        envs=[ThesisHomotopyEnv(config()) for _ in range(2)];a,b=envs
        a.configure_episode('static',terminate_on_success=False);result=a.reset(seed=41001)
        packet=export_static_scene(a,result)
        b.set_training_diagnostics('minimal');obs,info=import_static_scene(b,packet)
        assert b.training_diagnostics_mode=='minimal' and info['risk_global'] is None
        result=b.reset(seed=41001);packet=export_static_scene(b,result)
        obs,info=import_static_scene(a,packet)
        assert a.training_diagnostics_mode=='full' and info['risk_global'] is not None
        np.testing.assert_array_equal(obs,a._observe()[0])
    finally:
        for e in envs:e.close()


def test_minimal_diagnostics_rejects_reward_contracts_that_need_mesh_distances():
    cfg=config();cfg['thesis']['reward']['reference_clearance_process_minimum']=False
    env=ThesisHomotopyEnv(cfg)
    try:
        with pytest.raises(ValueError,match='process-envelope'):env.set_training_diagnostics('minimal')
    finally:env.close()


def test_training_config_does_not_silently_reduce_evaluation_diagnostics():
    cfg=config();cfg['train']['environment_diagnostics']='minimal'
    env=ThesisHomotopyEnv(cfg)
    try:
        assert env.training_diagnostics_mode=='full'
    finally:env.close()
