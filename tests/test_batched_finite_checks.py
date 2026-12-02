"""Batched validation retains every dtype, error path and read-only property."""
import numpy as np
import pytest
import torch

from rl_risk_sac.algorithms.ppo_core import _require_finite


@pytest.fixture(params=['cpu', 'cuda:0'])
def device(request):
    if request.param.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


def test_mixed_precision_empty_noncontiguous_and_gradient_inputs_are_read_only(device):
    parameter = torch.arange(12., device=device).reshape(3, 4).requires_grad_()
    parameter.square().sum().backward()
    before = parameter.detach().clone()
    gradient = parameter.grad.clone()
    random_state = torch.get_rng_state().clone()
    values = [parameter.T, parameter.grad, torch.empty(0, device=device),
              torch.tensor([torch.finfo(torch.float64).max], device=device, dtype=torch.float64),
              torch.tensor([2.], device=device, dtype=torch.float16),
              torch.tensor([3.], device=device, dtype=torch.bfloat16),
              torch.tensor([1 + 2j], device=device),
              torch.tensor([2**62], device=device, dtype=torch.int64),
              torch.tensor([True], device=device), None]
    _require_finite({'values': values, 'array': np.array([1.]), 'number': 1.}, 'state')
    assert torch.equal(parameter, before)
    assert torch.equal(parameter.grad, gradient)
    assert torch.equal(torch.get_rng_state(), random_state)
    assert parameter.grad_fn is None


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_tensor_paths_keep_original_order_across_dtype_groups(device, bad):
    values = {str(i): torch.tensor([bad], device=device,
                                  dtype=torch.float64 if i % 2 else torch.float32)
              for i in range(10)}
    with pytest.raises(FloatingPointError) as caught:
        _require_finite({'weights': values}, 'checkpoint')
    assert str(caught.value) == 'non-finite ' + ', '.join(
        f'checkpoint.weights.{i}' for i in range(8))


def test_complex_imaginary_nonfinite_value_is_not_discarded(device):
    values = [torch.tensor([1.], device=device),
              torch.tensor([complex(0., float('inf'))], device=device)]
    with pytest.raises(FloatingPointError, match=r'non-finite gradients\[1\]'):
        _require_finite(values, 'gradients')


def test_numpy_and_python_failures_retain_traversal_precedence(device):
    values = {'tensor': torch.tensor([float('nan')], device=device),
              'array': np.array([float('nan')])}
    with pytest.raises(FloatingPointError, match=r'^non-finite state.array$'):
        _require_finite(values, 'state')
    values['array'] = 1.
    values['scalar'] = float('inf')
    with pytest.raises(FloatingPointError, match=r'^non-finite state.scalar: inf$'):
        _require_finite(values, 'state')


def test_repeated_call_observes_parameter_and_adam_state_mutation(device):
    values = {'parameter': torch.ones(8, device=device),
              'optimizer': {'exp_avg': torch.zeros(8, device=device)}}
    _require_finite(values, 'state')
    values['optimizer']['exp_avg'][3] = float('nan')
    with pytest.raises(FloatingPointError, match=r'state.optimizer.exp_avg'):
        _require_finite(values, 'state')


def test_scalar_only_and_empty_containers():
    _require_finite({'none': None, 'tuple': (), 'dict': {}, 'number': 1.}, 'state')
