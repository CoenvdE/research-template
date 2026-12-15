# Runpod

For a GPU machine of your own (a Pod): interactive work, Jupyter, or training that does not fit
Modal's 24-hour calls. The Runpod plugin is enabled in `.claude/settings.json`; its skills
(`runpod-discovery`, `runpod-pod-deploy`, `runpod-pod-doctor`, `runpod-cost-audit`, ...) know the
API. Every create, start or command that bills needs approval first (`../README.md`).

## Flow

1. **Price and stock** (read-only): ask Claude which GPUs fit and what they cost per hour.
2. **Approval**: what runs, which GPU, how long, the cost per hour and in total.
3. **Pod with a network volume** mounted at `/workspace`, so `runs/` and the data outlive the Pod.
   For SSH, set the `PUBLIC_KEY` environment variable when creating the Pod; the SSH port can
   change at every start, so read it again after each start.
4. **On the Pod**: clone the repository into `/workspace`, `uv sync`, then the same commands as
   on the laptop, inside `tmux` so they survive a closed connection:

   ```bash
   export RUN_RESTART_ID=<a name for this run>   # rerun the same command after a crash: it resumes
   export WANDB_RUN_NAME_PREFIX=runpod/
   uv run train fit --config ... --trainer.accelerator gpu
   ```

   With `RUN_RESTART_ID` set, running the same command again (after a crash, or a Pod restart)
   continues the run folder marked with that name from its `last.ckpt`
   (`src/train/restart.py`).
5. **Stop the Pod** when the run ends (a stopped Pod bills only its disk). Copy results back with
   `runpodctl` or `rsync`, then record the run in `docs/experiments.md`.
