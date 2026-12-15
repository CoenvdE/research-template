"""Training losses: what the optimizer minimises. Scores reported for evaluation live in
src/eval/metrics.py; a loss can also be a metric, but each has one definition.

Weighted losses are weighted means over every entry of a batch: sum_i w_i * loss_i / sum_i w_i.
Weight 0 drops an entry (padding, unscored or missing values); weights can also be precisions.
Dividing by sum w keeps the loss a mean, so its size, and what the learning rate means, does not
change with how many real entries a batch happens to hold. (From muzies, src/training/losses.py.)
"""

import math

import torch


def mean_squared_error(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean of (prediction - target)^2 over every entry."""
    return ((prediction - target) ** 2).mean()


def weighted_mse(prediction, target, weight):
    """sum_i w_i * (prediction_i - target_i)^2 / sum_i w_i over every entry of the batch.

    The denominator is clamped to the smallest positive float, so a batch with all weights 0
    gives loss 0 instead of 0 / 0 = NaN.
    """
    smallest_positive = torch.finfo(weight.dtype).tiny
    return (weight * (prediction - target) ** 2).sum() / weight.sum().clamp_min(smallest_positive)


def weighted_gaussian_nll(mean, std, target, weight, beta=0.0):
    """Gaussian negative log-likelihood per entry, as a weighted mean like weighted_mse:
    nll_i = ln std_i + 1/2 ((target_i - mean_i) / std_i)^2 + 1/2 ln 2 pi.

    The first term punishes a wide std, the second a narrow std that misses the target, so the
    best std is the actual size of the error. std must be > 0 (e.g. sqrt(softplus(h))).

    beta > 0: beta-NLL (Seitzer et al. 2022, "On the pitfalls of heteroscedastic uncertainty
    estimation"): loss_i = stop_gradient(std_i^(2 beta)) * nll_i. The plain NLL's gradient on the
    mean is (mean - target) / std^2, so entries with a tiny std dominate; the fixed factor
    std^(2 beta) scales it to (mean - target) / std^(2 - 2 beta): beta = 0.5 gives / std, beta = 1
    the plain MSE gradient. The best mean and std per entry stay the same. beta = 0: plain NLL.
    """
    nll = torch.log(std) + 0.5 * ((target - mean) / std) ** 2 + 0.5 * math.log(2 * math.pi)
    if beta > 0:
        nll = std.detach() ** (2 * beta) * nll
    smallest_positive = torch.finfo(weight.dtype).tiny
    return (weight * nll).sum() / weight.sum().clamp_min(smallest_positive)
