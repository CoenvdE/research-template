"""Data-contract checks: one assert per convention your data must satisfy.

Use them inside transforms/datamodules (fail at load time, not after an hour of
GPU) and in tests. `assert_radians` is one instance of the pattern; add one
checker per physical convention your project relies on.
"""

import math

import torch


def assert_finite(t: torch.Tensor, name: str = "tensor") -> None:
    """No NaN/Inf anywhere."""
    bad = int(torch.isnan(t).sum() + torch.isinf(t).sum())
    if bad:
        raise ValueError(f"{name}: {bad} NaN/Inf values out of {t.numel()}")


def assert_radians(t: torch.Tensor, name: str = "coords") -> None:
    """Fail loudly if angular coordinates look like degrees instead of radians."""
    absmax = t.abs().max().item()
    if absmax > math.pi + 1e-6:
        raise ValueError(
            f"{name}: |max| = {absmax:.4g} > pi. Angular inputs must be radians; "
            "this looks like degrees."
        )


def assert_in_range(
    t: torch.Tensor, lo: float, hi: float, name: str = "tensor"
) -> None:
    """Hard physical bounds for raw (pre-normalization) quantities.

    Examples: fractions/concentrations in [0, 1]; surface temperature in
    Kelvin in [180, 340]; salinity in [0, 45] psu. Violations mean wrong units,
    a corrupt shard, or a bad transform.
    """
    tmin, tmax = t.min().item(), t.max().item()
    if tmin < lo or tmax > hi:
        raise ValueError(
            f"{name}: values in [{tmin:.4g}, {tmax:.4g}] outside physical range "
            f"[{lo:.4g}, {hi:.4g}]: check units and preprocessing"
        )


def assert_absmax(t: torch.Tensor, limit: float = 100.0, name: str = "tensor") -> None:
    """No extreme magnitudes entering the model.

    Large values (raw Pascals, unnormalized elevations, degree coordinates)
    produce huge activations and gradients: loss spikes, NaNs, or silently
    broken training. Post-normalization inputs should live within a few sigma;
    default limit 100 is deliberately generous. The runtime InputStatsGuard
    applies the same check to live batches; this is the static variant for
    transforms and tests.
    """
    assert_finite(t, name)
    absmax = t.abs().max().item()
    if absmax > limit:
        raise ValueError(
            f"{name}: |max| = {absmax:.4g} > {limit:.4g}. Values this large will "
            "destabilize gradients: check units and normalization."
        )


def assert_standardized(
    t: torch.Tensor,
    name: str = "tensor",
    mean_tol: float = 0.5,
    std_range: tuple[float, float] = (0.3, 3.0),
) -> None:
    """Check a field was actually standardized (~zero mean, ~unit std).

    Catches normalization silently not applied: e.g. pressure fed in raw Pascals
    (~1e5) instead of standardized, or stats computed on the wrong variable.
    Tolerances are loose on purpose: single batches wobble around the dataset
    statistics.
    """
    assert_finite(t, name)
    mean, std = t.float().mean().item(), t.float().std().item()
    if abs(mean) > mean_tol or not (std_range[0] <= std <= std_range[1]):
        raise ValueError(
            f"{name}: mean={mean:.4g}, std={std:.4g}: does not look standardized "
            f"(expected |mean| <= {mean_tol}, std in {std_range}). "
            "Was normalization applied, with the right statistics?"
        )


def expected_mse_at_init(y: torch.Tensor) -> float:
    """Theoretical MSE of a model that knows nothing.

    The best constant prediction is the target mean, and the error it incurs is
    by definition Var(y). A freshly initialized net outputs near zero, which for
    standardized targets is near the mean, so its initial MSE should land here.
    (Classification analog: cross-entropy at init is ln(num_classes).)
    """
    return y.float().var(unbiased=False).item()


def assert_loss_near_theoretical(
    loss: float, expected: float, factor: float = 5.0, name: str = "initial loss"
) -> None:
    """Assert a loss sits within `factor` of its theoretical know-nothing value.

    A model at init outputs near zero, so its loss is E[y^2] = Var(y) + mean(y)^2,
    while the theoretical value is Var(y). What that does and does not detect:

    - **Caught**: targets with a large offset (Kelvin, Pascals, raw counts), where
      mean^2 dominates and the ratio explodes. Also a badly scaled init, and
      unnormalized inputs, both of which inflate the model's outputs.
    - **Not caught**: rescaling *centered* targets, since Var(y) and E[y^2] grow
      together and the ratio stays at 1.
    - **Suspicious when far below**: at step zero the model should not already
      have information. Suspect leakage.

    See tests/test_guardrails_detect_bugs.py for both cases proven.
    """
    if not (expected / factor <= loss <= expected * factor):
        raise ValueError(
            f"{name} {loss:.4g} is not within {factor}x of the theoretical "
            f"value {expected:.4g}: check target normalization, init, or leakage"
        )


def _backward_training_step(pl_module, batch) -> None:
    """Fresh gradients of one training step on `batch`, in each parameter's `.grad`."""
    pl_module.zero_grad()
    loss = pl_module.training_step(batch, 0)
    if isinstance(loss, dict):
        loss = loss["loss"]
    loss.backward()


def find_parameters_without_gradient(pl_module, batch, learning_rate: float = 1e-2) -> list[str]:
    """Names of trainable parameters whose gradient is missing or exactly zero; [] = all learn.

    Catches parts the loss never reaches: a head forward never calls, a `.detach()` in the wrong
    place, a branch multiplied by 0. Gradients are read on the second of two steps, after one
    plain SGD step of `learning_rate`: a layer that starts at zero on purpose gives the layers
    before it zero gradient on the first step only. Moves the module's parameters by that step.
    """
    trainable = [(name, p) for name, p in pl_module.named_parameters() if p.requires_grad]
    _backward_training_step(pl_module, batch)
    with torch.no_grad():
        for _, parameter in trainable:
            if parameter.grad is not None:
                parameter -= learning_rate * parameter.grad
    _backward_training_step(pl_module, batch)
    without_gradient = [
        name for name, parameter in trainable if parameter.grad is None or not parameter.grad.any()
    ]
    pl_module.zero_grad()
    return without_gradient
