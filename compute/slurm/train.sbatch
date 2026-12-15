#!/bin/bash
# Train one run on a Slurm cluster (written for Snellius; check partition names with `sinfo`).
# Submit only after approval (CLAUDE.md, compute/README.md): say what runs, the GPU-hours and the
# cost first. Snellius bills 128 SBU per A100 GPU-hour (platonic-subq, BENCHMARK); this job is at
# most 1 GPU x 24 h = 24 GPU-hours = 3,072 SBU per job, plus its continuations.
#
# From the repository root (runs/ must exist: the log goes there):
#   CONFIGS=configs/base.yaml,configs/data/synthetic.yaml,configs/model/mlp.yaml \
#       sbatch compute/slurm/train.sbatch
#   (optional: EXTRA_ARGUMENTS="--trainer.max_steps 100000")
#
# Restarts (src/train/restart.py): --requeue puts a preempted job back in the queue under the
# same job id, exported as RUN_RESTART_ID, so the CLI resumes its run folder from last.ckpt.
# No --signal: Lightning would then save its own hpc checkpoint and requeue, a second mechanism.
# Time limit: training stops after STOP_AFTER; the job then submits a new job that continues the
# same run folder (the same approved run), and refuses if the job made no progress.
#SBATCH -p gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH -o runs/slurm_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

STOP_AFTER="00:23:15:00"   # Lightning max_time (DD:HH:MM:SS): 45 min before the -t limit above
export RUN_RESTART_ID="$SLURM_JOB_ID"
export WANDB_RUN_NAME_PREFIX="slurm/"

if [ -n "${RESUME_RUN:-}" ]; then
  # A continuation: mark the run folder with this job's id, so the CLI resumes it.
  echo "$SLURM_JOB_ID" > "$RESUME_RUN/restart_id.txt"
fi

CONFIG_ARGUMENTS=()
IFS=',' read -ra CONFIG_FILES <<< "$CONFIGS"
for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
  CONFIG_ARGUMENTS+=(--config "$CONFIG_FILE")
done

nvidia-smi --query-gpu=name,driver_version --format=csv
START_STEP=$(python -c "from src.train import restart
folder = restart.run_folder_marked_with('runs', '$SLURM_JOB_ID')
print(restart.checkpoint_step(restart.last_checkpoint(folder)))")
echo "job $SLURM_JOB_ID: starting at step $START_STEP"

# shellcheck disable=SC2086  # EXTRA_ARGUMENTS is meant to split into arguments
python -m src.train fit "${CONFIG_ARGUMENTS[@]}" --trainer.max_time "$STOP_AFTER" ${EXTRA_ARGUMENTS:-}

RUN_FOLDER=$(python -c "from src.train import restart
print(restart.run_folder_marked_with('runs', '$SLURM_JOB_ID'))")
if python -c "import sys
from src.train import restart
sys.exit(0 if restart.needs_continuation('$RUN_FOLDER', $START_STEP) else 1)"; then
  echo "time limit reached; continuing $RUN_FOLDER in a new job"
  sbatch --export=ALL,CONFIGS="$CONFIGS",RESUME_RUN="$RUN_FOLDER",EXTRA_ARGUMENTS="${EXTRA_ARGUMENTS:-}" \
    compute/slurm/train.sbatch
fi
