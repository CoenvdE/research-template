"""Training entry point: LightningCLI with run folders that resume (RunFolderCLI, from muzies).

Configs stack: a base, one data file, one model file, then an experiment file with only what it
changes (and its run_name). Any value can still be overridden on the command line.

    uv run train fit --config configs/base.yaml --config configs/data/synthetic.yaml \\
        --config configs/model/mlp.yaml
    uv run train fit ... --config configs/experiment/batch_size_16.yaml   # one change, own run name
    uv run train fit ... --data.init_args.batch_size 16                   # a one-off try
    uv run train fit ... --print_config                                   # the resolved config

Every run gets its own folder, runs/<run_name>/version_N/: metrics.csv, config.yaml (the full
resolved config), checkpoints/, wandb_run_id.txt (if W&B logs), training_status.txt.

Resume an interrupted run (same folder, same W&B run, same optimizer, schedule and data position):
    uv run train fit <same configs> --ckpt_path runs/<run_name>/version_N/checkpoints/last.ckpt
A job restarted by its platform resumes by itself (src/train/restart.py, RUN_RESTART_ID).

Test a checkpoint; results go next to the run, into <run folder>/test/metrics.csv:
    uv run train test <same configs> --ckpt_path runs/<run_name>/version_N/checkpoints/<file>.ckpt
"""

import os
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Timer
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from src.train.loggers import ResumableCSVLogger
from src.train.restart import (
    RESTART_ID_VARIABLE,
    STATUS_FINISHED,
    STATUS_RUNNING,
    STATUS_TIME_LIMIT,
    last_checkpoint,
    mark_run_folder,
    run_folder_marked_with,
    write_training_status,
)
from src.utils.provenance import get_or_create_wandb_id

# Set by compute/modal ("modal/") and compute/slurm ("slurm/"): cloud run folders are numbered
# from version_0 on their own volume, so without a prefix they could share a W&B name with a
# laptop run.
WANDB_RUN_NAME_PREFIX_VARIABLE = "WANDB_RUN_NAME_PREFIX"


def run_folder_for_checkpoint(checkpoint_path) -> Path:
    """runs/<name>/version_N/checkpoints/<file>.ckpt -> runs/<name>/version_N (two levels up).

    Relative to the working directory when inside it, because that is how a run stores its
    checkpoint folder (runs/...): ModelCheckpoint only restores its best/last bookkeeping on
    resume if the folder string matches.
    """
    run_folder = Path(checkpoint_path).resolve().parents[1]
    try:
        return run_folder.relative_to(Path.cwd())
    except ValueError:  # checkpoint outside the working directory: keep the absolute path
        return run_folder


def wandb_run_name(run_folder) -> str:
    """runs/<name>/version_N -> "<prefix><name>/version_N": a W&B run is named after its folder."""
    run_folder = Path(run_folder)
    prefix = os.environ.get(WANDB_RUN_NAME_PREFIX_VARIABLE, "")
    return f"{prefix}{run_folder.parent.name}/{run_folder.name}"


class RunFolderCLI(LightningCLI):
    """LightningCLI with run folders runs/<run_name>/version_N that resume (before_fit), a
    training status for launchers (after_fit) and test results stored next to the tested run
    (before_test)."""

    def add_arguments_to_parser(self, parser):
        parser.add_argument(
            "--run_name",
            default="default",
            help="Folder name under runs_folder; experiment configs set their own.",
        )
        parser.add_argument("--runs_folder", default="runs")

    def before_fit(self):
        """Fix the run folder and the W&B run id before training starts, so a resume continues both.

        New run: logs to runs/<run_name>/version_N (the next free N).
        Resume (--ckpt_path, or a restarted job, see src/train/restart.py): logs into the
        checkpoint's own run folder (metrics.csv is appended to, checkpoints continue there) and
        continues the W&B run whose id is stored there, with resume="must".
        LightningCLI calls this after the Trainer is built and before trainer.fit() runs.
        """
        if self.trainer.fast_dev_run:  # wiring check: Lightning uses dummy loggers, nothing saved
            return
        fit_config = self.config["fit"]
        restart_id = os.environ.get(RESTART_ID_VARIABLE)
        checkpoint_path = fit_config["ckpt_path"]
        if checkpoint_path is None and restart_id:
            restarted_folder = run_folder_marked_with(fit_config["runs_folder"], restart_id)
            restart_checkpoint = last_checkpoint(restarted_folder)
            if restart_checkpoint is not None:
                checkpoint_path = str(restart_checkpoint)
                print(f"job {restart_id} restarted: resuming {checkpoint_path}", flush=True)
                # Both: config is what gets saved, config_init is what trainer.fit() receives.
                fit_config["ckpt_path"] = checkpoint_path
                self.config_init["fit"]["ckpt_path"] = checkpoint_path

        if checkpoint_path is not None:
            resumed_folder = run_folder_for_checkpoint(checkpoint_path)
            csv_logger = ResumableCSVLogger(
                save_dir=resumed_folder.parent.parent,
                name=resumed_folder.parent.name,
                version=resumed_folder.name,
            )
        else:
            csv_logger = ResumableCSVLogger(
                save_dir=fit_config["runs_folder"], name=fit_config["run_name"]
            )
        # First logger = run folder (checkpoints and config.yaml go there).
        other_loggers = [log for log in self.trainer.loggers if not isinstance(log, CSVLogger)]
        self.trainer.loggers = [csv_logger] + other_loggers
        run_folder = Path(csv_logger.log_dir)
        if self.trainer.global_rank != 0:
            return
        run_folder.mkdir(parents=True, exist_ok=True)
        write_training_status(run_folder, STATUS_RUNNING)
        if restart_id:
            mark_run_folder(run_folder, restart_id)

        for logger in self.trainer.loggers:
            if isinstance(logger, WandbLogger):
                run_id = get_or_create_wandb_id(str(run_folder))
                # WandbLogger has no public setter; it passes _wandb_init to wandb.init(...).
                logger._wandb_init["id"] = logger._id = run_id
                logger._wandb_init["name"] = wandb_run_name(run_folder)
                if checkpoint_path is not None:
                    logger._wandb_init["resume"] = "must"  # fail loudly, never a silent new run

    def after_fit(self):
        """training_status.txt: "time_limit" if --trainer.max_time stopped training (a launcher
        then continues the run in a new job), else "finished"."""
        if self.trainer.fast_dev_run or self.trainer.global_rank != 0:
            return
        timer = next((cb for cb in self.trainer.callbacks if isinstance(cb, Timer)), None)
        seconds_remaining = timer.time_remaining() if timer is not None else None
        stopped_by_time_limit = seconds_remaining is not None and seconds_remaining <= 0
        status = STATUS_TIME_LIMIT if stopped_by_time_limit else STATUS_FINISHED
        write_training_status(self.trainer.loggers[0].log_dir, status)

    def before_test(self):
        """Replace the config's loggers by one local CSV logger in <run folder>/test.

        The W&B logger is dropped before it ever connects: it only contacts the server when it
        logs for the first time.
        """
        checkpoint_path = self.config["test"]["ckpt_path"]
        if checkpoint_path is None:
            raise SystemExit("train test needs --ckpt_path: results are stored next to that run")
        run_folder = run_folder_for_checkpoint(checkpoint_path)
        # CSVLogger writes to save_dir/name/version; name="" and version="test" give <run>/test.
        self.trainer.loggers = [CSVLogger(save_dir=run_folder, name="", version="test")]


def main(args=None):
    """uv run train <fit|test|validate|predict> --config ... (args: for tests, not sys.argv)."""
    RunFolderCLI(
        pl.LightningModule,
        pl.LightningDataModule,
        subclass_mode_model=True,  # configs/model/*.yaml choose the module by class_path
        subclass_mode_data=True,  # configs/data/*.yaml choose the datamodule by class_path
        save_config_kwargs={"overwrite": True},  # re-testing a run replaces its test config
        args=args,
    )


if __name__ == "__main__":
    main()
