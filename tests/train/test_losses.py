"""Losses (src/train/losses.py) against closed-form values and required properties."""

import math

import torch

from src.train.losses import mean_squared_error, weighted_gaussian_nll, weighted_mse


def test_mean_squared_error_closed_form():
    prediction = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    target = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    assert mean_squared_error(prediction, target).item() == (0 + 4 + 9) / 3


def test_weighted_mse_with_unit_weights_is_the_mean_squared_error():
    torch.manual_seed(0)
    prediction, target = (
        torch.randn(5, 3, dtype=torch.float64),
        torch.randn(5, 3, dtype=torch.float64),
    )
    weight = torch.ones_like(target)
    expected = mean_squared_error(prediction, target)
    assert torch.allclose(weighted_mse(prediction, target, weight), expected, rtol=1e-12)


def test_weighted_mse_drops_zero_weight_entries():
    """A padded entry with a huge error must not change the loss (control: weight 1 changes it)."""
    prediction = torch.tensor([1.0, 2.0, 1000.0], dtype=torch.float64)
    target = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    masked = weighted_mse(prediction, target, torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64))
    assert masked.item() == (1 + 4) / 2
    unmasked = weighted_mse(prediction, target, torch.ones(3, dtype=torch.float64))
    assert unmasked.item() != masked.item()


def test_weighted_mse_all_zero_weights_is_zero_not_nan():
    zeros = torch.zeros(4, dtype=torch.float64)
    assert weighted_mse(torch.ones(4, dtype=torch.float64), zeros, zeros).item() == 0.0


def test_gaussian_nll_closed_form_at_unit_std():
    """mean = target, std = 1: nll = ln 1 + 0 + 1/2 ln 2 pi."""
    values = torch.zeros(6, dtype=torch.float64)
    ones = torch.ones(6, dtype=torch.float64)
    nll = weighted_gaussian_nll(values, ones, values, ones)
    assert math.isclose(nll.item(), 0.5 * math.log(2 * math.pi), rel_tol=1e-12)


def test_gaussian_nll_is_minimal_at_the_true_error_size():
    """For a fixed error e, d/d std of (ln std + e^2 / 2 std^2) = 0 at std = |e|."""
    error = 0.7
    stds = torch.tensor([0.35, 0.7, 1.4], dtype=torch.float64)
    one = torch.ones(1, dtype=torch.float64)
    nlls = [
        weighted_gaussian_nll(torch.zeros(1, dtype=torch.float64), std.reshape(1), error * one, one)
        for std in stds
    ]
    assert nlls[1] < nlls[0] and nlls[1] < nlls[2]


def test_beta_nll_keeps_the_value_scaled_by_detached_std():
    """beta = 1 multiplies each entry's nll by std^2 (no gradient through the factor)."""
    std = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    mean, target, weight = (torch.tensor([v], dtype=torch.float64) for v in (0.0, 1.0, 1.0))
    plain = weighted_gaussian_nll(mean, std, target, weight)
    scaled = weighted_gaussian_nll(mean, std, target, weight, beta=1.0)
    assert math.isclose(scaled.item(), 4.0 * plain.item(), rel_tol=1e-12)
