"""Guard against bad numbers entering the model: degrees instead of radians, raw physical units
(Kelvin ~288, Pascals ~1e5, metres of elevation) where standardized or log-scaled values were
expected, NaNs. Logs absmax and std always, and warns or raises when thresholds are violated.

Checked in two places, on the first `check_first_n_steps` steps and then every `every_n_steps`:
- the batch as the dataloader delivers it (`input/batch...`), and
- the tensors passed to the module's forward (`input/forward...`), i.e. after anything
  training_step does to them (unit conversions, feature construction, normalization). A bug there
  (radians turned into degrees, a normalization skipped) is invisible in the batch.

absmax_limit 10 is a few-sigma rule for standardized inputs: degrees (90, 180, 360), Kelvin,
Pascals, raw counts all exceed it, radians (<= pi), standardized and log-scaled values do not.
Raise it in the config only with a reason (e.g. a heavy-tailed field), not to make a run pass.
"""

from typing import Literal

import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.utilities import rank_zero_warn


def _iter_tensors(batch, prefix="t"):
    if isinstance(batch, torch.Tensor):
        yield prefix, batch
    elif isinstance(batch, (tuple, list)):
        for i, b in enumerate(batch):
            yield from _iter_tensors(b, f"{prefix}{i}")
    elif isinstance(batch, dict):
        for k, b in batch.items():
            yield from _iter_tensors(b, f"{prefix}.{k}")


class InputStatsGuard(Callback):
    def __init__(
        self,
        every_n_steps: int = 100,
        absmax_limit: float = 10.0,
        std_range: tuple[float, float] = (1e-3, 1e3),
        mode: Literal["warn", "raise"] = "raise",
        check_first_n_steps: int = 3,
        check_forward_inputs: bool = True,
    ):
        self.every_n_steps = every_n_steps
        self.absmax_limit = absmax_limit
        self.std_range = std_range
        self.mode = mode
        self.check_first_n_steps = check_first_n_steps
        self.check_forward_inputs = check_forward_inputs
        self._forward_hook_handle = None
        self._forward_check_pending = False
        self._forward_check_step: int | None = None
        self._forward_metrics: dict[str, float] = {}

    def check_batch(self, batch, step: int | None = None, prefix: str = "t") -> dict[str, float]:
        metrics, problems = {}, []
        for name, t in _iter_tensors(batch, prefix):
            if not t.is_floating_point() or t.numel() == 0:
                continue
            t = t.detach().float()
            absmax = t.abs().max().item()
            std = t.std().item() if t.numel() > 1 else 0.0
            nans = int(torch.isnan(t).sum() + torch.isinf(t).sum())
            metrics[f"input/{name}_absmax"] = absmax
            metrics[f"input/{name}_std"] = std
            if nans:
                problems.append(f"{name}: {nans} NaN/Inf values")
            if absmax > self.absmax_limit:
                problems.append(f"{name}: absmax {absmax:.3g} > {self.absmax_limit:.3g}")
            if std > 0 and not (self.std_range[0] <= std <= self.std_range[1]):
                problems.append(f"{name}: std {std:.3g} outside {self.std_range}")
        if problems:
            msg = (
                f"InputStatsGuard tripped at step {step}: "
                + "; ".join(problems)
                + " (check units, angles in radians, normalization)"
            )
            if self.mode == "raise":
                raise ValueError(msg)
            rank_zero_warn(msg)
        return metrics

    def _is_check_step(self, step: int) -> bool:
        return step < self.check_first_n_steps or step % self.every_n_steps == 0

    def _check_forward_inputs(self, module, args, kwargs):
        """Forward pre-hook: checks the first forward call of a check step (the training one)."""
        if not self._forward_check_pending:
            return
        self._forward_check_pending = False
        inputs = (*args, *kwargs.values())
        self._forward_metrics = self.check_batch(
            inputs, step=self._forward_check_step, prefix="forward"
        )

    def on_fit_start(self, trainer, pl_module):
        if self.check_forward_inputs and self._forward_hook_handle is None:
            self._forward_hook_handle = pl_module.register_forward_pre_hook(
                self._check_forward_inputs, with_kwargs=True
            )

    def on_fit_end(self, trainer, pl_module):
        if self._forward_hook_handle is not None:
            self._forward_hook_handle.remove()
            self._forward_hook_handle = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        step = trainer.global_step
        if not self._is_check_step(step):
            return
        self._forward_check_pending = self.check_forward_inputs
        self._forward_check_step = step
        metrics = self.check_batch(batch, step=step, prefix="batch")
        if metrics:
            pl_module.log_dict(metrics, on_step=True, on_epoch=False)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._forward_check_pending = False  # a step whose forward was never called
        if self._forward_metrics:
            pl_module.log_dict(self._forward_metrics, on_step=True, on_epoch=False)
            self._forward_metrics = {}
