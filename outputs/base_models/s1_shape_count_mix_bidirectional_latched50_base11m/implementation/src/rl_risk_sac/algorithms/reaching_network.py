"""Historical frozen-Actor loading for S1/S2."""
from collections import OrderedDict

import torch

from rl_risk_sac.tasks.reference_reaching import REFERENCE_BASE_OBSERVATION_DIM


def reaching_actor_weights(module, weights):
    """Remove zero padding or insert missing state columns, never discard state."""
    target = module.state_dict()
    result = OrderedDict()
    if set(weights) != set(target):
        raise ValueError("incompatible S0 Actor parameter names")
    for name, value in weights.items():
        if name != "0.weight" or value.shape == target[name].shape:
            if value.shape != target[name].shape:
                raise ValueError(f"incompatible S0 Actor parameter {name}")
            result[name] = value
            continue
        if value.ndim != 2 or value.shape[0] != target[name].shape[0]:
            raise ValueError("incompatible S0 Actor input shape")
        width = value.shape[1]
        migrated = torch.zeros_like(target[name], device=value.device)
        if width == 66:
            # Historical columns 34:66 were exactly zero on every Base call.
            migrated.copy_(value[:, :REFERENCE_BASE_OBSERVATION_DIM])
        elif width == 31:
            migrated[:, :22] = value[:, :22]
            migrated[:, 22:28] = value[:, 25:31]
        elif width == 28:
            migrated[:, :28] = value
        else:
            raise ValueError("incompatible S0 Actor input shape")
        result[name] = migrated
    return result


def load_reaching_actor(module, weights):
    module.load_state_dict(reaching_actor_weights(module, weights))
