from unittest.mock import Mock
import numpy as np
import pytest
from rl_risk_sac.envs.scene_reset import GeneratedSceneResetter


def test_retry_preserves_family_and_only_retries_failed_workers():
    pool = Mock()
    observation = np.zeros(3)
    spec = dict(layout='frame', shape_plan=())
    pool.try_reset_many.side_effect = [
        {0: (True, observation, {}, ''), 1: (False, None,
         dict(sampling_retry_contract=dict(obstacle_sampling_spec=spec)), 'failed')},
        {1: (True, observation, {}, '')}]
    resets = GeneratedSceneResetter(pool, 2)
    result = resets.reset_many({0: dict(scene='none'), 1: dict(scene='static')})
    assert set(result) == {0, 1}
    assert pool.try_reset_many.call_args_list[1].args[0] == {
        1: dict(scene='static', obstacle_sampling_spec=spec)}
    assert resets.metrics()['scene_sampling_reset_retries'] == 1


def test_infeasible_scenes_stop_and_programming_errors_propagate():
    pool = Mock()
    pool.try_reset_many.return_value = {0: (False, None, {}, 'infeasible')}
    with pytest.raises(RuntimeError, match='after 2 attempts'):
        GeneratedSceneResetter(pool, 2).reset_many({0: dict(scene='static')})
    assert pool.try_reset_many.call_count == 2
    pool.try_reset_many.side_effect = ValueError('bad geometry')
    with pytest.raises(ValueError, match='bad geometry'):
        GeneratedSceneResetter(pool, 2).reset_many({0: dict(scene='static')})
