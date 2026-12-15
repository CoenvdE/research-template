"""Run folders (src/train/cli.py) and restarts (src/train/restart.py): a run writes
runs/<run_name>/version_N with its config, checkpoints and status; a restarted job continues its
own folder instead of starting a new one; a time-limited run says so, so a launcher continues it.

Small CPU runs through the real CLI and the committed configs.
"""

from pathlib import Path

import pytest

from src.train import restart
from src.train.cli import main, run_folder_for_checkpoint, wandb_run_name

ROOT = Path(__file__).resolve().parents[2]
STACK = ["base.yaml", "data/synthetic.yaml", "model/mlp.yaml"]
STEPS_PER_EPOCH = 4  # n_train 32 / batch 8
MAX_STEPS = 20  # = the base config's last.ckpt interval, so last.ckpt exists at the end


def fit(tmp_path, *extra_arguments):
    config_arguments = [arg for name in STACK for arg in ("--config", str(ROOT / "configs" / name))]
    main(
        args=[
            "fit",
            *config_arguments,
            "--run_name", "smoke",
            "--runs_folder", str(tmp_path / "runs"),
            "--trainer.default_root_dir", str(tmp_path),
            "--trainer.max_epochs", "-1",
            "--trainer.max_steps", str(MAX_STEPS),
            "--trainer.precision", "32",
            "--trainer.enable_progress_bar", "false",
            "--data.init_args.n_train", "32",
            "--data.init_args.n_val", "16",
            "--data.init_args.batch_size", "8",
            *extra_arguments,
        ]
    )  # fmt: skip


def version_folders(tmp_path):
    return sorted(path.name for path in (tmp_path / "runs" / "smoke").glob("version_*"))


def test_fit_writes_a_complete_run_folder(tmp_path, monkeypatch):
    monkeypatch.delenv(restart.RESTART_ID_VARIABLE, raising=False)
    fit(tmp_path)
    run_folder = tmp_path / "runs" / "smoke" / "version_0"
    assert (run_folder / "metrics.csv").is_file()
    assert (run_folder / "config.yaml").is_file()
    assert restart.checkpoint_step(restart.last_checkpoint(run_folder)) == MAX_STEPS
    assert restart.read_training_status(run_folder) == restart.STATUS_FINISHED


def test_restarted_job_continues_its_own_run_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(restart.RESTART_ID_VARIABLE, "job-1")
    fit(tmp_path)
    fit(tmp_path)  # the platform runs the same job again
    assert version_folders(tmp_path) == ["version_0"]
    # Control: a different job id is a new run, so the check above can fail.
    monkeypatch.setenv(restart.RESTART_ID_VARIABLE, "job-2")
    fit(tmp_path)
    assert version_folders(tmp_path) == ["version_0", "version_1"]


def test_time_limit_is_reported_for_continuation(tmp_path, monkeypatch):
    monkeypatch.delenv(restart.RESTART_ID_VARIABLE, raising=False)
    fit(tmp_path, "--trainer.max_time", "00:00:00:00")  # stops after the first batch
    run_folder = tmp_path / "runs" / "smoke" / "version_0"
    assert restart.read_training_status(run_folder) == restart.STATUS_TIME_LIMIT


def test_needs_continuation(tmp_path):
    restart.write_training_status(tmp_path, restart.STATUS_FINISHED)
    assert not restart.needs_continuation(tmp_path, start_step=0)
    restart.write_training_status(tmp_path, restart.STATUS_TIME_LIMIT)
    with pytest.raises(RuntimeError, match="no progress"):  # no last.ckpt: step 0 -> 0
        restart.needs_continuation(tmp_path, start_step=0)


def test_run_folder_and_wandb_name_from_checkpoint(monkeypatch):
    checkpoint = Path("runs/heat_batch64/version_3/checkpoints/last.ckpt")
    assert run_folder_for_checkpoint(checkpoint) == Path("runs/heat_batch64/version_3")
    monkeypatch.setenv("WANDB_RUN_NAME_PREFIX", "modal/")
    assert wandb_run_name("runs/heat_batch64/version_3") == "modal/heat_batch64/version_3"
