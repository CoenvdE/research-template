"""Interrupt-and-resume must equal an uninterrupted run: weights, EMA state, LR, and the data
order, also when the interruption falls in the middle of an epoch.

This is the test that catches scheduler-state bugs, callbacks without state_dict, a data loader
that restarts its epoch on resume, and every other 'weird bug after resume'.
"""

import lightning.pytorch as pl
import pytest
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint

from src.callbacks import EMACallback
from src.data.resumable import ResumableDataModule
from src.data.synthetic import SyntheticDataModule
from src.train.module import TemplateModule

STEPS_PER_EPOCH = 3  # n_train 24 / batch 8
TOTAL_STEPS = 2 * STEPS_PER_EPOCH


class StopAfterSteps(Callback):
    """Simulate a preemption: request a graceful stop after N optimizer steps."""

    def __init__(self, n: int):
        self.n = n

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step >= self.n:
            trainer.should_stop = True


def _make(seed=0):
    pl.seed_everything(seed)
    # shuffle=True: the resumable data order (src/data/resumable.py) depends only on
    # (seed, epoch, step), so a resumed run must see exactly the batches of an uninterrupted one.
    dm = SyntheticDataModule(n_train=24, n_val=16, batch_size=8, seed=0, shuffle=True)
    model = TemplateModule(in_dim=8, hidden_dim=32, out_dim=4, lr=1e-2, scheduler="wsd")
    return model, dm


def _trainer(tmp_path, callbacks, max_epochs=2):
    return pl.Trainer(
        max_epochs=max_epochs,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        deterministic=True,
    )


def _run_interrupted_then_resumed(tmp_path, stop_step):
    """Train to stop_step, checkpoint, then resume from that checkpoint to the end."""
    model_b, dm = _make()
    ema_b = EMACallback(decay=0.99)
    # every step, so the checkpoint is taken exactly at the interruption
    checkpoint = ModelCheckpoint(
        dirpath=tmp_path / "ckpt",
        filename="last",
        every_n_train_steps=1,
        enable_version_counter=False,
    )
    _trainer(tmp_path / "b1", [ema_b, checkpoint, StopAfterSteps(stop_step)]).fit(model_b, dm)
    assert (tmp_path / "ckpt" / "last.ckpt").exists()

    model_resumed, dm = _make()
    ema_resumed = EMACallback(decay=0.99)
    trainer = _trainer(tmp_path / "b2", [ema_resumed])
    trainer.fit(model_resumed, dm, ckpt_path=str(tmp_path / "ckpt" / "last.ckpt"))
    return model_resumed, ema_resumed, trainer


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory):
    model_a, dm = _make()
    ema_a = EMACallback(decay=0.99)
    trainer = _trainer(tmp_path_factory.mktemp("a"), [ema_a])
    trainer.fit(model_a, dm)
    return model_a, ema_a, trainer


@pytest.mark.parametrize(
    "stop_step",
    [STEPS_PER_EPOCH, 2],  # at an epoch boundary, and in the middle of an epoch
    ids=["epoch_end", "mid_epoch"],
)
def test_resume_matches_uninterrupted(tmp_path, uninterrupted, stop_step):
    model_a, ema_a, trainer_a = uninterrupted
    model_b, ema_b, trainer_b = _run_interrupted_then_resumed(tmp_path, stop_step)

    assert trainer_b.global_step == TOTAL_STEPS
    # Weights identical to the uninterrupted run (same batches, same optimizer state).
    for (name, weight_a), (_, weight_b) in zip(
        model_a.state_dict().items(), model_b.state_dict().items()
    ):
        assert torch.allclose(weight_a, weight_b, atol=1e-6), (
            f"weight mismatch after resume: {name}"
        )
    # EMA state restored and identical.
    for name in ema_a._ema:
        assert torch.allclose(ema_a._ema[name], ema_b._ema[name], atol=1e-6), (
            f"EMA mismatch after resume: {name}"
        )
    # Scheduler continued (same final LR).
    lr_a = trainer_a.optimizers[0].param_groups[0]["lr"]
    lr_b = trainer_b.optimizers[0].param_groups[0]["lr"]
    assert abs(lr_a - lr_b) < 1e-12


def test_mid_epoch_resume_check_catches_a_loader_that_forgets_its_position(
    tmp_path, uninterrupted, monkeypatch
):
    """Sensitivity proof for the mid_epoch case. Planted defect: the loader ignores its saved
    position (what happens when Lightning builds the loader before restoring it, as with a
    scheduler that reads estimated_stepping_batches), so the resumed run replays the start of
    the epoch. Its weights must then differ from the uninterrupted run, or the test above proves
    nothing about the data position."""
    monkeypatch.setattr(ResumableDataModule, "load_state_dict", lambda self, state_dict: None)
    model_a, _, _ = uninterrupted
    model_b, _, _ = _run_interrupted_then_resumed(tmp_path, stop_step=2)
    weights_match = all(
        torch.allclose(weight_a, weight_b, atol=1e-6)
        for weight_a, weight_b in zip(model_a.state_dict().values(), model_b.state_dict().values())
    )
    assert not weights_match, "a resume that replays the epoch start still matched: check is blind"


def test_resume_refuses_changed_training_data(tmp_path):
    """The control is every resume above: on unchanged data the same check lets the run continue."""
    _run_interrupted_then_resumed(tmp_path, stop_step=2)
    model, _ = _make()
    changed_data = SyntheticDataModule(n_train=24, n_val=16, batch_size=8, seed=1, shuffle=True)
    with pytest.raises(ValueError, match="training data changed"):
        _trainer(tmp_path / "changed", [EMACallback(decay=0.99)]).fit(
            model, changed_data, ckpt_path=str(tmp_path / "ckpt" / "last.ckpt")
        )
