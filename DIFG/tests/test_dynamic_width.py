import os
import sys
from copy import deepcopy
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch

from models import AlexCifar100, FjordFemnistCNN
from utils.torch_utils import fjord_average_learners, model_coverage_masks


def _learner(model):
    return SimpleNamespace(model=model, device=torch.device("cpu"))


def test_noop_partial_width_aggregation_preserves_every_parameter():
    target = FjordFemnistCNN(62)
    client = deepcopy(target)
    client.p = 0.2
    before = {key: value.clone() for key, value in target.state_dict().items()}

    fjord_average_learners([_learner(client)], _learner(target))

    for key, expected in before.items():
        assert torch.equal(target.state_dict()[key], expected), key


def test_partial_coverage_updates_prefix_and_preserves_server_tail():
    target = FjordFemnistCNN(62)
    client = deepcopy(target)
    client.p = 0.2
    with torch.no_grad():
        for parameter in client.parameters():
            parameter.add_(3.0)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    masks = model_coverage_masks(client, client.p)

    fjord_average_learners([_learner(client)], _learner(target))

    for key, mask in masks.items():
        actual = target.state_dict()[key]
        assert torch.equal(actual[mask], client.state_dict()[key][mask]), key
        assert torch.equal(actual[~mask], before[key][~mask]), key


def test_full_width_matches_sample_weighted_fedavg():
    target = FjordFemnistCNN(62)
    first = deepcopy(target)
    second = deepcopy(target)
    first.p = second.p = 1.0
    with torch.no_grad():
        for parameter in first.parameters():
            parameter.add_(1.0)
        for parameter in second.parameters():
            parameter.sub_(2.0)
    expected = {
        key: 0.25 * first.state_dict()[key] + 0.75 * second.state_dict()[key]
        for key in target.state_dict()
    }

    fjord_average_learners(
        [_learner(first), _learner(second)],
        _learner(target),
        weights=torch.tensor([0.25, 0.75]),
    )

    for key, value in target.state_dict().items():
        assert torch.allclose(value, expected[key]), key


@pytest.mark.parametrize(
    "model,input_tensor",
    [
        (FjordFemnistCNN(62), torch.randn(2, 1, 28, 28)),
        (
            AlexCifar100(10, channel_widths=(4, 6, 8, 6, 6), hidden_widths=(12, 8)),
            torch.randn(1, 3, 224, 224),
        ),
    ],
)
def test_forward_gradients_do_not_escape_model_coverage(model, input_tensor):
    p = 0.6
    output = model(input_tensor, p=p)
    output.sum().backward()
    masks = model.coverage_masks(p)
    assert output.shape[-1] in {10, 62}
    active_gradient_count = 0
    for key, parameter in model.named_parameters():
        gradient = parameter.grad
        assert gradient is not None, key
        assert torch.count_nonzero(gradient[~masks[key]]) == 0, key
        active_gradient_count += int(torch.count_nonzero(gradient[masks[key]]))
    assert active_gradient_count > 0


def test_cifar_dynamic_width_keeps_classes_and_reduces_coverage():
    model = AlexCifar100(10, channel_widths=(4, 6, 8, 6, 6), hidden_widths=(12, 8))
    x = torch.randn(1, 3, 224, 224)
    small = model(x, p=0.2)
    small_count = sum(int(mask.count_nonzero()) for mask in model.coverage_masks(0.2).values())
    full = model(x, p=1.0)
    full_count = sum(int(mask.count_nonzero()) for mask in model.coverage_masks(1.0).values())
    assert small.shape == full.shape == (1, 10)
    assert small_count < full_count


def test_unsupported_model_fails_fast_below_full_width():
    model = torch.nn.Linear(3, 2)
    with pytest.raises(RuntimeError, match="does not support dynamic width"):
        model_coverage_masks(model, 0.6)
