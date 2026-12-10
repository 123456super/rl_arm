from copy import deepcopy
from pathlib import Path

import pytest

from rl_risk_sac.utils.config import load_config, validate_config


ROOT = Path(__file__).resolve().parents[1]


def test_resolved_config_contains_only_active_pipeline_sections():
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    assert set(config) == {
        "seed", "device", "device_selection", "robot", "thesis", "ppo", "train"
    }


def test_obsolete_top_level_section_is_rejected():
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    invalid = deepcopy(config)
    invalid["reward"] = {"legacy": True}
    with pytest.raises(KeyError, match="obsolete or unknown"):
        validate_config(invalid)


def test_obsolete_thesis_curriculum_and_projection_are_rejected():
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    for field in ("protocol", "joint_pose_curriculum", "self_safety_projection"):
        invalid = deepcopy(config)
        invalid["thesis"][field] = {}
        with pytest.raises(KeyError, match="obsolete thesis"):
            validate_config(invalid)




def test_s2_lstm_training_and_frozen_inference_share_history_contract():
    config = load_config(
        ROOT / "configs/mainline/residual.yaml"
    )
    prediction = config["thesis"]["dynamic_prediction"]
    assert prediction["mode"] == "lstm"
    training = load_config(ROOT / "configs/mainline/lstm.yaml")["thesis"]["dynamic_prediction"]
    assert 'training' not in prediction
    assert 'outputs/base_models/' in prediction['checkpoint']
    assert Path(training["training"]["output_dir"]) == Path(
        training["checkpoint"]
    ).parent
    assert training['history_length'] == prediction['history_length']
    assert training['history_sample_hz'] == prediction['history_sample_hz']
    assert prediction["history_length"] == 10
    assert prediction["history_sample_hz"] == 30.0


@pytest.mark.parametrize('role,stage', [('s0','s0'),('lstm','s2'),('residual','s1'),('gate','s1')])
def test_mainline_configs_declare_their_actual_stage(role, stage):
    config = load_config(ROOT/f'configs/mainline/{role}.yaml')
    assert config['thesis']['stage'] == stage
    assert config['thesis']['simple_reaching_mode'] == (stage == 's0')
    assert 'generalization_scenes' not in config['thesis']
    assert 'scene_prefetch' not in config['train']
