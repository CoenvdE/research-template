"""The committed configs must always run: one fast_dev_run batch through the full CLI stack
(base + data + model, plus each experiment file). Catches config drift the moment a rename
breaks a class_path or init_arg."""

from pathlib import Path

import pytest

from src.train.cli import main

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
BASE_STACK = ["base.yaml", "data/synthetic.yaml", "model/mlp.yaml"]
GPU_ONLY_EXPERIMENTS = {"ddp.yaml"}  # needs several GPUs; parsed by the smoke test only on GPU
EXPERIMENTS = sorted(path.name for path in (CONFIGS / "experiment").glob("*.yaml"))


def config_arguments(config_files):
    return [argument for name in config_files for argument in ("--config", str(CONFIGS / name))]


@pytest.mark.parametrize("experiment", [None, *EXPERIMENTS])
def test_config_stack_runs_fast_dev_run(tmp_path, experiment):
    if experiment in GPU_ONLY_EXPERIMENTS:
        pytest.skip(f"{experiment} needs several GPUs")
    stack = BASE_STACK + ([f"experiment/{experiment}"] if experiment else [])
    main(
        args=[
            "fit",
            *config_arguments(stack),
            "--trainer.fast_dev_run",
            "true",
            "--trainer.default_root_dir",
            str(tmp_path),
            "--runs_folder",
            str(tmp_path / "runs"),
            "--trainer.enable_progress_bar",
            "false",
        ]
    )
