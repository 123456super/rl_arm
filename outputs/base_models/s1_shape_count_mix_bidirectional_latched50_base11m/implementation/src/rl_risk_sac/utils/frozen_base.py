"""One published S0 Base for all operational S1/S2 entry points.

Historical checkpoints remain immutable. Explicit checkpoint-Base replay is
available for reproducing experiments recorded before a Base promotion.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / 'outputs/base_models/active_s0_base.json'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def add_frozen_base_arguments(parser, *, include_checkpoint=True):
    if include_checkpoint:
        parser.add_argument('--base-actor-checkpoint', type=Path,
                            help='Explicit S0 Base override; otherwise use the published active Base.')
    parser.add_argument('--use-checkpoint-base', action='store_true',
                        help='Historical reproduction only: retain embedded Base instead of the active Base.')


def apply_frozen_base(agent, *, checkpoint=None, use_checkpoint_base=False, registry_path=None):
    """Replace only the frozen Actor, never Residual/encoders/value/optimizers.

    Precedence: explicit path > published Base > embedded checkpoint. The
    explicit historical switch bypasses publication, not contract validation.
    Missing/corrupt published weights fail closed rather than using old Base.
    """
    if checkpoint is not None and use_checkpoint_base:
        raise ValueError('explicit Base and --use-checkpoint-base are mutually exclusive')
    if agent.stage == 's0':
        if checkpoint is not None:
            raise ValueError('Base override is only valid for S1/S2')
        return None
    if use_checkpoint_base:
        return getattr(agent, 'base_checkpoint_provenance', None)
    registry = REGISTRY if registry_path is None else Path(registry_path)
    published = None
    if checkpoint is None:
        if not registry.is_file():
            # Before the first explicit publication, preserve historical use.
            return getattr(agent, 'base_checkpoint_provenance', None)
        published = json.loads(registry.read_text(encoding='utf-8'))
        checkpoint = Path(published['checkpoint'])
    path = Path(checkpoint)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    digest = sha256_file(path)
    if published is not None and digest != published['sha256']:
        raise ValueError(f'published Base SHA256 mismatch: {path}')
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=False)
    state = payload.get('agent', payload)
    step = int(payload.get('global_step', payload.get('step', 0)))
    if published is not None and step != int(published['training_steps']):
        raise ValueError('published Base step differs from registry')
    agent.replace_base_actor_from_s0_checkpoint(state)
    provenance = dict(checkpoint=str(path), sha256=digest, training_steps=step,
                      selection='published' if published is not None else 'explicit')
    agent.base_checkpoint_provenance = provenance
    print(f'Frozen Base: step={step} sha256={digest} source={path}; Residual/encoders/Critic unchanged',
          flush=True)
    return provenance
