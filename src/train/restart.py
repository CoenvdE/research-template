"""Continue a run after a crash, a platform restart or a time limit, instead of training again.

Two cases, both handled through files in the run folder (runs/<run name>/version_N/):

- Restart of the same job: Modal can run the same function call again in a new container, and
  Slurm requeues a preempted job under the same job id. The job exports its id as RUN_RESTART_ID
  (compute/modal/modal_app.py: the function call id; compute/slurm/train.sbatch: SLURM_JOB_ID).
  The CLI marks the run folder it trains in with that id (restart_id.txt) and, when a job with
  the same id starts without --ckpt_path, resumes that folder from its last.ckpt.
- Time limit: training stops itself with --trainer.max_time before the platform's limit. The CLI
  then writes training_status.txt = "time_limit", and the launcher starts a new job with
  --ckpt_path <run folder>/checkpoints/last.ckpt (needs_continuation).

(From muzies, src/training/resume_after_restart.py, generalised from Modal to any launcher.)
"""

from pathlib import Path
from typing import Optional

import torch

RESTART_ID_VARIABLE = "RUN_RESTART_ID"
RESTART_ID_FILE = "restart_id.txt"
TRAINING_STATUS_FILE = "training_status.txt"
STATUS_RUNNING = "running"  # written at the start; still there after a crash
STATUS_TIME_LIMIT = "time_limit"  # stopped by --trainer.max_time: continue in a new job
STATUS_FINISHED = "finished"  # reached max_steps / max_epochs, or stopped early on purpose


def run_folder_marked_with(runs_folder, restart_id: str) -> Optional[Path]:
    """The newest runs/<run name>/version_N folder marked with restart_id, or None (first start)."""
    marked_folders = [
        marker.parent
        for marker in Path(runs_folder).glob(f"*/version_*/{RESTART_ID_FILE}")
        if marker.read_text().strip() == restart_id
    ]
    return max(marked_folders, key=lambda folder: folder.stat().st_mtime, default=None)


def mark_run_folder(run_folder, restart_id: str) -> None:
    Path(run_folder, RESTART_ID_FILE).write_text(restart_id + "\n")


def last_checkpoint(run_folder) -> Optional[Path]:
    """<run folder>/checkpoints/last.ckpt if training got that far, else None."""
    if run_folder is None:
        return None
    checkpoint_path = Path(run_folder) / "checkpoints" / "last.ckpt"
    return checkpoint_path if checkpoint_path.is_file() else None


def checkpoint_step(checkpoint_path) -> int:
    """The training step (Lightning's global_step) stored in a checkpoint; 0 for None."""
    if checkpoint_path is None:
        return 0
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return checkpoint["global_step"]


def write_training_status(run_folder, status: str) -> None:
    Path(run_folder, TRAINING_STATUS_FILE).write_text(status + "\n")


def read_training_status(run_folder) -> Optional[str]:
    status_file = Path(run_folder, TRAINING_STATUS_FILE)
    return status_file.read_text().strip() if status_file.is_file() else None


def needs_continuation(run_folder, start_step: int) -> bool:
    """True if the job that trained run_folder from start_step stopped at its time limit, so a new
    job should continue it. Raises if that job made no progress, so a failing run cannot start
    jobs forever."""
    if read_training_status(run_folder) != STATUS_TIME_LIMIT:
        return False
    end_step = checkpoint_step(last_checkpoint(run_folder))
    if end_step <= start_step:
        raise RuntimeError(
            f"no progress in this job (step {start_step} -> {end_step}); not continuing"
        )
    return True
