import warnings

import torch
import torch.nn as nn


def model_coverage_masks(model, p):
    """Return the exact parameter coverage used by a dynamic-width forward pass."""
    p = float(p)
    if not 0 < p <= 1:
        raise ValueError(f"dynamic model width p must lie in (0, 1], got {p}")
    provider = getattr(model, "coverage_masks", None)
    if provider is None:
        if p < 1.0:
            raise RuntimeError(
                f"{type(model).__name__} does not support dynamic width, but received p_i={p:.6g}"
            )
        return {
            key: torch.ones_like(value, dtype=torch.bool, device=value.device)
            for key, value in model.state_dict(keep_vars=True).items()
            if torch.is_floating_point(value)
        }
    masks = provider(p)
    state = model.state_dict(keep_vars=True)
    for key, value in state.items():
        if not torch.is_floating_point(value):
            continue
        if key not in masks:
            raise RuntimeError(f"dynamic-width mask is missing floating tensor {key}")
        if masks[key].shape != value.shape:
            raise RuntimeError(
                f"dynamic-width mask shape mismatch for {key}: {masks[key].shape} != {value.shape}"
            )
    return masks


def model_coverage_ratio(model, p):
    masks = model_coverage_masks(model, p)
    covered = sum(int(mask.count_nonzero().item()) for mask in masks.values())
    total = sum(mask.numel() for mask in masks.values())
    return covered / total if total else 1.0


def fjord_average_learners(learners,
                           target_learner,
                           weights=None,
                           average_params=True,
                           average_gradients=False):
    if not average_params and not average_gradients:
        return

    target_device = next(target_learner.model.parameters()).device
    if weights is None:
        n_learners = len(learners)
        weights = (1 / n_learners) * torch.ones(n_learners, device=target_device)

    else:
        weights = weights.to(target_device)

    target_state_dict = target_learner.model.state_dict(keep_vars=True)
    previous_state = {
        key: value.detach().clone()
        for key, value in target_state_dict.items()
    }
    learner_masks = [
        model_coverage_masks(learner.model, getattr(learner.model, "p", 1.0))
        for learner in learners
    ]

    for key in target_state_dict:

        if torch.is_floating_point(target_state_dict[key].data):

            weighted_sum = torch.zeros_like(target_state_dict[key].data)
            coverage_weight = torch.zeros_like(target_state_dict[key].data)

            if average_gradients:
                target_state_dict[key].grad = target_state_dict[key].data.clone()
                target_state_dict[key].grad.data.fill_(0.)

            for learner_id, learner in enumerate(learners):
                state_dict = learner.model.state_dict(keep_vars=True)
                learner_weight = weights[learner_id]

                if average_params:
                    mask = learner_masks[learner_id][key].to(
                        device=target_state_dict[key].device,
                        dtype=target_state_dict[key].dtype,
                    )
                    source_value = state_dict[key].data.to(target_state_dict[key].device)
                    coverage_weight += learner_weight * mask
                    weighted_sum += learner_weight * source_value * mask

                if average_gradients:
                    if state_dict[key].grad is not None:
                        target_state_dict[key].grad += (
                            weights[learner_id]
                            * state_dict[key].grad.detach().to(target_state_dict[key].device)
                        )
                    elif state_dict[key].requires_grad:
                        warnings.warn(
                            "trying to average_gradients before back propagation,"
                            " you should set `average_gradients=False`."
                        )
            if average_params:
                covered = coverage_weight > 0
                target_state_dict[key].data.copy_(previous_state[key])
                target_state_dict[key].data[covered] = (
                    weighted_sum[covered] / coverage_weight[covered]
                )


        else:
            # Integer/bool buffers are server state, not arithmetic parameters.
            target_state_dict[key].data.copy_(previous_state[key])


def average_learners(
        learners,
        target_learner,
        weights=None,
        average_params=True,
        average_gradients=False):
    """
    Compute the average of a list of learners_ensemble and store it into learner

    :param learners:
    :type learners: List[Learner]
    :param target_learner:
    :type target_learner: Learner
    :param weights: tensor of the same size as learners_ensemble, having values between 0 and 1, and summing to 1,
                    if None, uniform learners_weights are used
    :param average_params: if set to true the parameters are averaged; default is True
    :param average_gradients: if set to true the gradient are also averaged; default is False
    :type weights: torch.Tensor

    """
    if not average_params and not average_gradients:
        return

    if weights is None:
        n_learners = len(learners)
        weights = (1 / n_learners) * torch.ones(n_learners, device=learners[0].device)

    else:
        weights = weights.to(learners[0].device)

    target_state_dict = target_learner.model.state_dict(keep_vars=True)

    for key in target_state_dict:

        if target_state_dict[key].data.dtype == torch.float32:

            if average_params:
                target_state_dict[key].data.fill_(0.)

            if average_gradients:
                target_state_dict[key].grad = target_state_dict[key].data.clone()
                target_state_dict[key].grad.data.fill_(0.)

            for learner_id, learner in enumerate(learners):
                state_dict = learner.model.state_dict(keep_vars=True)

                if average_params:
                    target_state_dict[key].data += weights[learner_id] * state_dict[key].data.clone()

                if average_gradients:
                    if state_dict[key].grad is not None:
                        target_state_dict[key].grad += weights[learner_id] * state_dict[key].grad.clone()
                    elif state_dict[key].requires_grad:
                        warnings.warn(
                            "trying to average_gradients before back propagation,"
                            " you should set `average_gradients=False`."
                        )

        else:
            # tracked batches
            target_state_dict[key].data.fill_(0)
            for learner_id, learner in enumerate(learners):
                state_dict = learner.model.state_dict()
                target_state_dict[key].data += state_dict[key].data.clone()


def partial_average(learners, average_learner, alpha):
    """
    performs a step towards aggregation for learners, i.e.

    .. math::
        \forall i,~x_{i}^{k+1} = (1-\alpha) x_{i}^{k} + \alpha \bar{x}^{k}

    :param learners:
    :type learners: List[Learner]
    :param average_learner:
    :type average_learner: Learner
    :param alpha:  expected to be in the range [0, 1]
    :type: float

    """
    source_state_dict = average_learner.model.state_dict()

    target_state_dicts = [learner.model.state_dict() for learner in learners]

    for key in source_state_dict:
        if source_state_dict[key].data.dtype == torch.float32:
            for target_state_dict in target_state_dicts:
                target_state_dict[key].data = \
                    (1 - alpha) * target_state_dict[key].data + alpha * source_state_dict[key].data


def differentiate_learner(target, reference_state_dict, coeff=1.):
    """
    set the gradient of the model to be the difference between `target` and `reference` multiplied by `coeff`

    :param target:
    :type target: Learner
    :param reference_state_dict:
    :type reference_state_dict: OrderedDict[str, Tensor]
    :param coeff: default is 1.
    :type: float

    """
    target_state_dict = target.model.state_dict(keep_vars=True)

    for key in target_state_dict:
        if target_state_dict[key].data.dtype == torch.float32:
            target_state_dict[key].grad = \
                coeff * (target_state_dict[key].data.clone() - reference_state_dict[key].data.clone())


def copy_model(target, source):
    """
    Copy learners_weights from target to source
    :param target:
    :type target: nn.Module
    :param source:
    :type source: nn.Module
    :return: None

    """
    target.load_state_dict(source.state_dict())


def simplex_projection(v, s=1):
    r"""
    Compute the Euclidean projection on a positive simplex
    Solves the optimisation problem (using the algorithm from [1]):

    .. math::
        min_w 0.5 * || w - v ||_2^2,~s.t. \sum_i w_i = s, w_i >= 0

    Parameters
    ----------
    v: (n,) torch tensor,
       n-dimensional vector to project
    s: int, optional, default: 1,
       radius of the simplex

    Returns
    -------
    w: (n,) torch tensor,
       Euclidean projection of v on the simplex

    Notes
    -----
    The complexity of this algorithm is in O(n log(n)) as it involves sorting v.

    References
    ----------
    [1] Wang, Weiran, and Miguel A. Carreira-Perpinán. "Projection
        onto the probability simplex: An efficient algorithm with a
        simple proof, and an application." arXiv preprint
        arXiv:1309.1541 (2013)
        https://arxiv.org/pdf/1309.1541.pdf

    """

    assert s > 0, "Radius s must be strictly positive (%d <= 0)" % s
    n, = v.shape

    u, _ = torch.sort(v, descending=True)

    cssv = torch.cumsum(u, dim=0)

    rho = int(torch.nonzero(u * torch.arange(1, n + 1) > (cssv - s))[-1][0])

    lambda_ = - float(cssv[rho] - s) / (1 + rho)

    w = v + lambda_

    w = (w * (w > 0)).clip(min=0)

    return w
