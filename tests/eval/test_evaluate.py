"""`uv run evaluate` on the best checkpoint reproduces the val/loss that training logged for it.

Catches an evaluation that scores something else than training did: other weights (raw instead of
EMA), another split, another normalization, a metric defined twice.
"""

import csv
import json

import pytest

from src.eval.evaluate import main as evaluate
from tests.cli_runs import fit, small_run_arguments

# Same weights, batches, device and precision: only float32 rounding (1.2e-7 per operation) over
# a mean of 64 values may differ, e.g. from the 8 digits a CSV or JSON file keeps.
RELATIVE_TOLERANCE = 1e-5


def logged_val_losses(run_folder):
    with open(run_folder / "metrics.csv", newline="") as file:
        return [float(row["val/loss"]) for row in csv.DictReader(file) if row.get("val/loss")]


def evaluated_val_loss(tmp_path, run_folder, *extra_arguments):
    (best_checkpoint,) = (run_folder / "checkpoints").glob("epoch=*.ckpt")
    evaluate(
        args=[*small_run_arguments(tmp_path), *extra_arguments, "--ckpt_path", str(best_checkpoint)]
    )
    return json.loads((run_folder / "eval" / "metrics.json").read_text())["val/loss"]


@pytest.mark.parametrize(
    "callback_arguments",
    [[], ["--trainer.callbacks+=src.callbacks.EMACallback"]],
    ids=["raw_weights", "ema_weights"],
)
def test_evaluate_reproduces_the_logged_val_loss(tmp_path, monkeypatch, callback_arguments):
    monkeypatch.delenv("RUN_RESTART_ID", raising=False)
    fit(tmp_path, *callback_arguments)
    run_folder = tmp_path / "runs" / "smoke" / "version_0"
    best_logged = min(logged_val_losses(run_folder))  # the best checkpoint monitors val/loss

    evaluated = evaluated_val_loss(tmp_path, run_folder, *callback_arguments)
    assert evaluated == pytest.approx(best_logged, rel=RELATIVE_TOLERANCE)

    # Planted defect: evaluation on other data must not reproduce the logged value.
    other_data = [*callback_arguments, "--data.init_args.seed", "1"]
    evaluated_on_other_data = evaluated_val_loss(tmp_path, run_folder, *other_data)
    assert evaluated_on_other_data != pytest.approx(best_logged, rel=RELATIVE_TOLERANCE)
