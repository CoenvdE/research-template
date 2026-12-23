"""Every trainable parameter must receive a non-zero gradient; anything that doesn't is a part
the loss never reaches, so it never learns.

Bantham (another digiLab model) shipped with its starting states and its path-noise layer
untrained: a `.detach()` cut them off and nothing checked. The planted defects below are that
detach, a forgotten head, and a branch multiplied by 0 (a gradient of zeros, not None, which a
check for missing gradients alone misses). The zero-start control proves a layer that starts at
0 on purpose is not reported.

A model with several losses or lanes gets one more test per loss: backward that loss alone and
assert which modules it must reach and which it must not (e.g. a path loss that must not train
the quantile lane), with `parameter.grad` read as here.
"""

import torch
from torch import nn

from src.utils.checks import find_parameters_without_gradient


class DetachedOutput(nn.Module):
    """Wraps a layer and detaches its output: the layer's parameters get no gradient (None)."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layer(inputs).detach()


class ScaledByZero(nn.Module):
    """Wraps a layer and multiplies its output by 0: its parameters get a gradient of zeros."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layer(inputs) * 0.0


def first_batch(datamodule):
    """One training batch (inputs, targets)."""
    return next(iter(datamodule.train_dataloader()))


def test_every_parameter_gets_a_gradient(model, datamodule):
    without_gradient = find_parameters_without_gradient(model, first_batch(datamodule))
    assert without_gradient == [], f"parameters without gradient: {without_gradient}"


def test_detects_planted_unused_head(model, datamodule):
    model.dead_head = nn.Linear(4, 4)  # never called in forward
    without_gradient = find_parameters_without_gradient(model, first_batch(datamodule))
    assert "dead_head.weight" in without_gradient


def test_detects_planted_detach(model, datamodule):
    model.net[0] = DetachedOutput(model.net[0])  # first layer of the MLP
    without_gradient = find_parameters_without_gradient(model, first_batch(datamodule))
    assert "net.0.layer.weight" in without_gradient


def test_detects_planted_zero_gradient(model, datamodule):
    model.net[0] = ScaledByZero(model.net[0])
    without_gradient = find_parameters_without_gradient(model, first_batch(datamodule))
    assert "net.0.layer.weight" in without_gradient


def test_zero_start_layer_is_not_reported(model, datamodule):
    last_layer = model.net[-1]
    nn.init.zeros_(last_layer.weight)  # output 0 at start: earlier layers get 0 on step one only
    nn.init.zeros_(last_layer.bias)
    without_gradient = find_parameters_without_gradient(model, first_batch(datamodule))
    assert without_gradient == [], f"zero start reported as without gradient: {without_gradient}"
