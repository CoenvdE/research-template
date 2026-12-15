"""Evaluate a checkpoint and write its metrics next to the run: <run folder>/eval/metrics.json.

    uv run evaluate --config configs/base.yaml --config configs/data/synthetic.yaml \\
        --config configs/model/mlp.yaml \\
        --ckpt_path runs/<run_name>/version_N/checkpoints/<file>.ckpt

(`uv run train validate|test` also work on a checkpoint; this wrapper persists the metrics as
JSON in the run folder, which the anti-drift hook watches, nudging a docs/experiments.md row.)
Add evaluations beyond the validation metrics as further scripts in src/eval/, each writing its
own subfolder of the run, and metric definitions to src/eval/metrics.py.
"""

import json
from pathlib import Path
from typing import Optional

import lightning.pytorch as pl

from src.train.cli import RunFolderCLI, run_folder_for_checkpoint


class EvaluateCLI(RunFolderCLI):
    def add_arguments_to_parser(self, parser):
        super().add_arguments_to_parser(parser)
        parser.add_argument("--ckpt_path", type=Optional[str], default=None)


def main(args=None):
    cli = EvaluateCLI(
        pl.LightningModule,
        pl.LightningDataModule,
        subclass_mode_model=True,
        subclass_mode_data=True,
        run=False,
        save_config_callback=None,
        args=args,
    )
    checkpoint_path = cli.config["ckpt_path"]
    if checkpoint_path is None:
        raise SystemExit("evaluate needs --ckpt_path, so results can be stored next to that run")
    cli.trainer.loggers = []  # results go to the JSON file only
    results = cli.trainer.validate(cli.model, datamodule=cli.datamodule, ckpt_path=checkpoint_path)
    output_folder = Path(run_folder_for_checkpoint(checkpoint_path)) / "eval"
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / "metrics.json"
    with open(output_path, "w") as file:
        json.dump({"checkpoint": str(checkpoint_path), **results[0]}, file, indent=2)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
