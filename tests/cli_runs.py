"""Small runs through the real CLI and the committed configs, shared by the run-folder and
evaluation tests."""

from pathlib import Path

from src.train.cli import main

ROOT = Path(__file__).resolve().parents[1]
STACK = ["base.yaml", "data/synthetic.yaml", "model/mlp.yaml"]
MAX_STEPS = 20  # = the base config's last.ckpt interval, so last.ckpt exists at the end


def small_run_arguments(tmp_path):
    """The config stack with a tiny dataset (4 steps per epoch), writing to tmp_path/runs/smoke."""
    config_arguments = [arg for name in STACK for arg in ("--config", str(ROOT / "configs" / name))]
    return [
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
    ]  # fmt: skip


def fit(tmp_path, *extra_arguments):
    main(args=["fit", *small_run_arguments(tmp_path), *extra_arguments])
