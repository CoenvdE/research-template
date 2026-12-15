# Compute: where code runs that is not the laptop

| Where | Folder | Use it for |
|---|---|---|
| Laptop (CPU / MPS) | none | tests, smoke runs, small models |
| Modal | `modal/modal_app.py` | GPU training and evaluation on demand, many runs at once |
| Runpod | `runpod/README.md` | a GPU machine of your own: interactive work, long runs |
| Slurm (Snellius) | `slurm/train.sbatch` | cluster jobs, billed in SBU |

Every launcher runs the same command as the laptop (`python -m src.train fit --config ...`)
from the repository root, with the same `runs/<run_name>/version_N` layout, so results copy back
without renaming.

## Approval before every run

No compute job starts without an explicit yes for that specific run: anything on Modal, Runpod,
Slurm or another cloud/GPU service, and local training, profiling or test runs of models.
Writing the code is not approval to run it. Before asking, state:

- **what** runs (command, config stack, run name),
- **where** (platform, GPU type and count),
- **how long** (from a timing run, or an estimate labelled as one, and how to check it),
- **the cost** (per hour and in total; Slurm in SBU), also labelled when estimated.

`.claude/settings.json` makes Claude Code ask before `modal run`, `sbatch`, `uv run train`,
`uv run evaluate` and `pytest`, and before Runpod calls that create or run something.

## Crashes, restarts and time limits

A run continues instead of starting over (`src/train/restart.py`):

- **Same job again** (Modal restarts a container, Slurm requeues a preempted job, you rerun a
  command on a Pod): the job's id is exported as `RUN_RESTART_ID`; the CLI resumes the run folder
  marked with it from `last.ckpt`.
- **Platform time limit**: training stops itself first (`--trainer.max_time`), writes
  `training_status.txt = time_limit`, and the launcher starts a new job on the same run folder.
  A job that made no progress is not continued.
- The data order depends only on (seed, epoch, step) (`src/data/resumable.py`), so a resumed run
  trains on the same batches as an uninterrupted one, also mid-epoch and on another GPU count.
  At most the steps since the last `last.ckpt` are trained again.

## Many runs at once on Modal

`train_many` starts every run with `spawn_map` and exits; run it with `modal run --detach`.
Never launch a batch with a blocking `map`/`starmap` from a local entrypoint: it ties the runs to
the terminal, and when that closes Modal cancels them (1 Dec 2026: a detached `starmap` was
cancelled, nothing saved, $8.58 lost). Each run writes its own folder to the runs volume.
