"""REGRESSION test, not a correctness test: a short CPU run reproduces the stored loss curve.

It says that a refactor left the numerics alone (init, data order, loss, optimizer, schedule), not
that the numerics are right; the guardrail tests do that, and the reference may only be stored
from a state in which they pass. If it fails after a change that should not affect training, the
change is wrong. If the numerics changed on purpose, the researcher decides to store a new curve:

    uv run python -m tests.test_reference_loss     # rewrites tests/references/synthetic_loss.json
"""

import json
import tempfile
from pathlib import Path

import lightning.pytorch as pl
import pytest
import torch
from lightning.pytorch.callbacks import Callback

from src.data.synthetic import SyntheticDataModule
from src.train.module import TemplateModule

REFERENCE_PATH = Path(__file__).parent / "references" / "synthetic_loss.json"
NUM_EPOCHS = 4  # of 3 steps, so the curve covers several epoch orders and the whole schedule
# Not bitwise: the CPU kernels of a Mac and the Linux CI round differently. Float32 rounding is
# about 1e-7 per operation; 1e-4 leaves a factor 1000 for its growth over the 12 steps. The
# controls below show which changes it still detects.
RELATIVE_TOLERANCE = 1e-4


class RecordTrainLoss(Callback):
    def __init__(self):
        self.losses = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.losses.append(outputs["loss"].item())


def train_losses(root, learning_rate=1e-2, shuffle=True):
    pl.seed_everything(0)
    datamodule = SyntheticDataModule(n_train=24, n_val=16, batch_size=8, seed=0, shuffle=shuffle)
    model = TemplateModule(in_dim=8, hidden_dim=32, out_dim=4, lr=learning_rate, scheduler="wsd")
    recorder = RecordTrainLoss()
    pl.Trainer(
        accelerator="cpu",
        max_epochs=NUM_EPOCHS,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=root,
        num_sanity_val_steps=0,
        callbacks=[recorder],
        deterministic=True,
    ).fit(model, datamodule)
    return recorder.losses


def stored_losses():
    return json.loads(REFERENCE_PATH.read_text())["train_loss_per_step"]


def test_loss_curve_matches_the_stored_reference(tmp_path):
    assert train_losses(tmp_path) == pytest.approx(stored_losses(), rel=RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    "planted_change",
    [{"learning_rate": 1.01e-2}, {"shuffle": False}],
    ids=["learning_rate_1_percent_higher", "other_data_order"],
)
def test_reference_detects_changed_numerics(tmp_path, planted_change):
    changed_losses = train_losses(tmp_path, **planted_change)
    assert changed_losses != pytest.approx(stored_losses(), rel=RELATIVE_TOLERANCE)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary_folder:
        reference = {
            "torch_version": torch.__version__,
            "train_loss_per_step": train_losses(temporary_folder),
        }
    REFERENCE_PATH.write_text(json.dumps(reference, indent=2) + "\n")
    print(f"wrote {REFERENCE_PATH}")
