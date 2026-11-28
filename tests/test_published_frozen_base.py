"""Active S0 overrides embedded S1 Base, preserving learned avoidance modules."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config
from rl_risk_sac.utils import frozen_base
from scripts.core.publish_s0_base import publish, BASE_RELATIVE, REGISTRY_RELATIVE

ROOT = Path(__file__).resolve().parents[1]


def config(stage):
    cfg = load_config(ROOT / 'configs/experiments/paper_s1_single_obb_smooth_10deg_delta3_horizon120_2m.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['stage'] = stage
    cfg['ppo']['hidden_dims'] = [16, 16]
    return cfg


@pytest.fixture
def published(tmp_path, monkeypatch):
    s0 = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, config('s0'))
    path = tmp_path / 'new_s0.pt'
    torch.save(dict(agent=s0.state_dict(), global_step=6000000), path)
    registry = tmp_path / 'active_s0_base.json'
    registry.write_text(json.dumps(dict(checkpoint=str(path), training_steps=6000000,
                                        sha256=frozen_base.sha256_file(path))))
    monkeypatch.setattr(frozen_base, 'REGISTRY', registry)
    return s0, path, registry


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


@pytest.mark.parametrize('stage', ['s1', 's2'])
def test_default_load_replaces_base_and_only_base(published, stage):
    s0, _, _ = published
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config(stage))
    before = deepcopy(avoidance.state_dict())
    assert load_policy_for_evaluation(avoidance, before) == 'full_state+frozen_base_override'
    after = avoidance.state_dict()
    assert_same(after['actor'], s0.state_dict()['actor'])
    for key in ('residual_actor', 'actor_obstacle_encoder', 'value', 'value_obstacle_encoder',
                'actor_log_std', 'actor_optimizer', 'value_optimizer', 'actor_std_ema'):
        assert_same(before[key], after[key])
    assert not any(p.requires_grad for p in avoidance.actor.parameters())
    assert after['base_checkpoint_provenance']['training_steps'] == 6000000


def test_historical_switch_preserves_embedded_base(published):
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    before = deepcopy(avoidance.state_dict())
    assert load_policy_for_evaluation(avoidance, before, use_checkpoint_base=True) == 'full_state'
    assert_same(avoidance.state_dict(), before)


def test_s0_load_is_never_replaced_by_active_registry(published):
    target = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, config('s0'))
    before = deepcopy(target.state_dict())
    assert load_policy_for_evaluation(target, before) == 'full_state'
    assert_same(target.state_dict(), before)


def test_missing_or_corrupt_published_base_fails_instead_of_using_old(published):
    _, path, registry = published
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        frozen_base.apply_frozen_base(avoidance)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        frozen_base.apply_frozen_base(avoidance)


def test_explicit_override_conflicts_with_historical_switch(published):
    _, path, _ = published
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    with pytest.raises(ValueError, match='mutually exclusive'):
        frozen_base.apply_frozen_base(avoidance, checkpoint=path, use_checkpoint_base=True)


def test_publication_replaces_exact_frozen_weight_without_deleting_history(tmp_path):
    cfg = config('s0')
    source_agent = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, cfg)
    run = tmp_path / 'outputs/ppo/new_s0'
    (run / 'checkpoints').mkdir(parents=True)
    source = run / 'checkpoints/step_6000000.pt'
    torch.save(dict(agent=source_agent.state_dict(), config=cfg, global_step=6000000), source)
    name = 'deterministic_eval_step6000000_seed41001_1000'
    (run / f'{name}.json').write_text(json.dumps(dict(
        checkpoint=str(source), checkpoint_step=6000000, episodes=1000,
        pose5_arrival={'reached_episodes': 1000}, rates={'collision': .001})))
    (run / f'{name}.csv').write_text('seed,final_position_m\n41001,0.002\n')
    target = tmp_path / BASE_RELATIVE / 's0_base.pt'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'old frozen weights')
    old_digest = frozen_base.sha256_file(target)
    historical = tmp_path / 'historical.pt'
    historical.write_bytes(b'historical experiment remains intact')
    with pytest.raises(FileExistsError):
        publish(source, replace=False, root=tmp_path)
    report = publish(source, replace=True, dry_run=True, root=tmp_path)
    assert report['dry_run']
    assert frozen_base.sha256_file(target) == old_digest
    assert not (tmp_path / REGISTRY_RELATIVE).exists()
    report = publish(source, replace=True, root=tmp_path)
    assert report['replaced_frozen_sha256'] == old_digest
    assert frozen_base.sha256_file(target) == frozen_base.sha256_file(source)
    assert frozen_base.sha256_file(target) != old_digest
    assert list(target.parent.glob('*.pt')) == [target]
    assert historical.read_bytes() == b'historical experiment remains intact'
    assert source.exists()
    registered = json.loads((tmp_path / REGISTRY_RELATIVE).read_text())
    assert registered['training_steps'] == 6000000
    assert (target.parent / f'{name}.json').is_file()
    assert (target.parent / f'{name}.csv').is_file()
