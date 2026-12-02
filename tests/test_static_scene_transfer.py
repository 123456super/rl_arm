from pathlib import Path
import pickle

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import export_static_scene, import_static_scene
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def environments():
    cfg = load_config(ROOT / 'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['static_obstacle_count_probabilities'] = {2: 1.}
    instances = [ThesisHomotopyEnv(cfg), ThesisHomotopyEnv(cfg)]
    try:
        for env in instances:
            env.configure_episode('static', terminate_on_success=False)
        yield instances
    finally:
        for env in instances:
            env.close()


def test_transfer_preserves_owned_client_full_state_and_future_trajectory(environments):
    source, target = environments
    reset = source.reset(seed=41001)
    target.reset(seed=41869)
    for _ in range(3):
        target.step(np.full(6, .03))
    source.base_clearance_changes(np.full(6, .02))
    client, robot = target.client_id, target.robot
    packet = export_static_scene(source, reset)
    actual = import_static_scene(target, packet)
    assert target.client_id == client
    assert target.robot is robot
    np.testing.assert_array_equal(actual[0], reset[0])
    first, second = [sim._world(env.client_id) for env in environments]
    for name in ('qpos', 'qvel', 'qacc', 'qacc_warmstart', 'ctrl', 'qfrc_bias',
                 'geom_xpos', 'geom_xmat', 'site_xpos', 'site_xmat', 'cvel'):
        np.testing.assert_array_equal(getattr(first.data, name), getattr(second.data, name), err_msg=name)
    for name in ('body_mass', 'body_inertia', 'geom_size', 'geom_contype',
                 'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange'):
        np.testing.assert_array_equal(getattr(first.model, name), getattr(second.model, name), err_msg=name)
    rng = np.random.default_rng(917)
    for _ in range(8):
        action = rng.uniform(-.06, .06, 6).astype(np.float32)
        predicted = [env.base_clearance_changes(action) for env in environments]
        np.testing.assert_array_equal(*predicted)
        a, b = [env.step(action, base_clearance_changes=change)
                for env, change in zip(environments, predicted)]
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:5] == b[1:5]
        for key in ('collision', 'swept_d_min', 'process_envelope_minimum_m',
                    'process_envelope_below_margin_duration_s', 'joint_speed_peak_rad_s'):
            assert a[-1][key] == b[-1][key]
    # A consumed scene cannot be accidentally exported as a fresh reset.
    with pytest.raises(ValueError, match='unstepped'):
        export_static_scene(source, reset)


def test_transfer_drops_historical_shapes_and_rejects_live_snapshots(environments):
    source, _ = environments
    reset = source.reset(seed=41001)
    world = sim._world(source.client_id)
    unused = sim.createCollisionShape(sim.GEOM_BOX, halfExtents=[.02]*3,
                                      physicsClientId=source.client_id)
    packet = export_static_scene(source, reset)
    transferred = pickle.loads(packet)['world']
    assert unused in world.shapes
    assert unused not in transferred.shapes
    assert set(transferred.shapes) == {body['shape'] for body in transferred.bodies.values()}
    saved = sim.saveState(physicsClientId=source.client_id)
    try:
        with pytest.raises(ValueError, match='worker-local snapshots'):
            export_static_scene(source, reset)
    finally:
        sim.removeState(saved, physicsClientId=source.client_id)
