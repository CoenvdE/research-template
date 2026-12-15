"""Training and evaluation on Modal (from muzies' modal_app.py). Run every command from the
repository root. Every GPU command needs approval first (CLAUDE.md, compute/README.md).

Two Volumes, mounted so the configs' relative paths work unchanged (working directory
/root/project):
  <APP_NAME>-datasets -> /root/project/datasets   the data, same layout as local datasets/
  <APP_NAME>-runs     -> /root/project/runs       run folders, same layout as local runs/

A config stack is the comma-separated list of config files, as locally:
  STACK=configs/base.yaml,configs/data/synthetic.yaml,configs/model/mlp.yaml

Check that the image's code imports and the stack parses (CPU, seconds; after moving code):
  uv run modal run compute/modal/modal_app.py::check_code --configs $STACK
Check that the W&B key reaches the project (CPU, seconds):
  uv run modal run compute/modal/modal_app.py::check_wandb --entity <entity> --project <project>
Train one run (GPU). --detach keeps it running when the terminal closes:
  uv run modal run --detach compute/modal/modal_app.py::train --configs $STACK
Train several runs at once, one container each (GPU; one stack per line of the file):
  uv run modal run --detach compute/modal/modal_app.py::train_many --stacks-file <file>
Evaluate a checkpoint (GPU):
  uv run modal run compute/modal/modal_app.py::evaluate --configs $STACK \\
      --checkpoint runs/<run_name>/version_N/checkpoints/<file>.ckpt
Results back to the laptop:
  uv run modal volume get <APP_NAME>-runs <run_name> runs/

Restarts and time limits (src/train/restart.py): each call exports its function call id as
RUN_RESTART_ID. If Modal restarts the container and runs the same call again, the CLI resumes the
run folder marked with that id from its last.ckpt. Training stops itself after
TRAINING_STOP_AFTER; train then starts a new call that continues the same run folder.
"""

import os
import subprocess
from pathlib import Path

# The workspace default may be Modal's legacy image builder, whose uv_sync needs modal in
# pyproject.toml. A newer builder for this app's images only (no workspace setting is changed).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402 (after the builder version is set)

APP_NAME = "research-template"  # rename per project; the volume names follow it
PROJECT_DIR = "/root/project"
DATASETS_DIR = f"{PROJECT_DIR}/datasets"
RUNS_DIR = f"{PROJECT_DIR}/runs"
TRAINING_GPU = "A100-80GB"  # choose after a timing run; price per hour: modal.com/pricing
TRAINING_TIMEOUT_SECONDS = 24 * 60 * 60  # Modal's maximum; longer runs continue in a new call
# Lightning max_time (DD:HH:MM:SS): stop cleanly 45 min before Modal's kill, then continue.
TRAINING_STOP_AFTER = "00:23:15:00"
CONTAINER_MEMORY_MEGABYTES = 32 * 1024

app = modal.App(APP_NAME)
# Create once: uv run modal secret create wandb WANDB_API_KEY=<key>
wandb_secret = modal.Secret.from_name("wandb", required_keys=["WANDB_API_KEY"])
datasets_volume = modal.Volume.from_name(f"{APP_NAME}-datasets", create_if_missing=True, version=2)
runs_volume = modal.Volume.from_name(f"{APP_NAME}-runs", create_if_missing=True, version=2)
VOLUMES = {DATASETS_DIR: datasets_volume, RUNS_DIR: runs_volume}

# Dependencies from uv.lock (cached until pyproject.toml / uv.lock change), then the code and
# configs on top (re-added on every run, no rebuild). The project is not installed: the
# repository root goes on PYTHONPATH, so `python -m src.train` works as locally.
training_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync()
    .env({"PYTHONPATH": PROJECT_DIR, "WANDB_RUN_NAME_PREFIX": "modal/"})  # src/train/cli.py
    .add_local_dir("src", f"{PROJECT_DIR}/src", ignore=["**/__pycache__"])
    .add_local_dir("configs", f"{PROJECT_DIR}/configs")
)

# Data: add a function per dataset that fills the datasets volume from its source directly, so
# nothing goes through the laptop (muzies: download_zebra_datasets, from Hugging Face).


def config_arguments(configs: str) -> list[str]:
    """Comma-separated stack to arguments: "a.yaml,b.yaml" -> --config a.yaml --config b.yaml"""
    return [argument for name in configs.split(",") for argument in ("--config", name.strip())]


@app.function(image=training_image, cpu=2, timeout=10 * 60)
def check_code(configs: str):
    """CPU, seconds (plus an image build after pyproject.toml or uv.lock change): the code imports
    and the stack parses (--print_config resolves every class path, then exits before any data,
    model or GPU is touched)."""
    import importlib

    for module_name in ["src.train.cli", "src.train.module", "src.eval.evaluate"]:
        importlib.import_module(module_name)
        print(f"import {module_name}: ok")
    arguments = ["python", "-m", "src.train", "fit", *config_arguments(configs), "--print_config"]
    printed = subprocess.run(
        arguments, cwd=PROJECT_DIR, env=os.environ, check=True, capture_output=True, text=True
    )
    print(f"{configs}: parses ({len(printed.stdout.splitlines())} lines of resolved config)")


@app.function(image=training_image, secrets=[wandb_secret], timeout=5 * 60)
def check_wandb(entity: str, project: str):
    """CPU, seconds: which W&B user the secret's key belongs to, and whether it reaches
    <entity>/<project>. Prints names only, never the key."""
    import wandb

    api = wandb.Api()
    print(f"key belongs to W&B user: {api.viewer.username}; teams: {api.viewer.teams}")
    runs = api.runs(f"{entity}/{project}", per_page=1)
    print(f"{entity}/{project}: reachable, {len(runs)} runs")


@app.function(
    image=training_image,
    gpu=TRAINING_GPU,
    cpu=4,
    memory=CONTAINER_MEMORY_MEGABYTES,
    timeout=TRAINING_TIMEOUT_SECONDS,
    volumes=VOLUMES,
    secrets=[wandb_secret],
)
def train(configs: str, extra_arguments: str = "", resume_run: str = ""):
    """uv run train fit <stack> on a GPU, from /root/project.

    extra_arguments: further CLI overrides, space-separated, e.g. "--trainer.max_steps 100".
    resume_run: runs/<run_name>/version_N to continue from its last.ckpt, in that folder (set by
    the continuation after a time limit; also usable by hand).
    """
    from src.train import restart

    call_id = modal.current_function_call_id()
    runs_volume.reload()
    if resume_run:
        if restart.last_checkpoint(Path(PROJECT_DIR, resume_run)) is None:
            raise FileNotFoundError(f"no checkpoints/last.ckpt in {resume_run}")
        # Marked with this call's id, the CLI resumes it now and after a restart of this call.
        restart.mark_run_folder(Path(PROJECT_DIR, resume_run), call_id)
        runs_volume.commit()
    start_checkpoint = restart.last_checkpoint(restart.run_folder_marked_with(RUNS_DIR, call_id))
    start_step = restart.checkpoint_step(start_checkpoint)
    print(f"function call {call_id}: starting at step {start_step}", flush=True)
    arguments = [
        "python", "-m", "src.train", "fit", *config_arguments(configs),
        "--trainer.accelerator", "gpu",
        "--trainer.max_time", TRAINING_STOP_AFTER,
        *extra_arguments.split(),
    ]  # fmt: skip
    print(" ".join(arguments), flush=True)
    environment = {**os.environ, restart.RESTART_ID_VARIABLE: call_id}
    try:
        subprocess.run(arguments, cwd=PROJECT_DIR, env=environment, check=True)
    finally:
        runs_volume.commit()
    run_folder = restart.run_folder_marked_with(RUNS_DIR, call_id)
    if restart.needs_continuation(run_folder, start_step):
        run = str(run_folder.relative_to(PROJECT_DIR))
        continuation = train.spawn(configs, extra_arguments, resume_run=run)
        print(f"time limit reached; continuing {run} in call {continuation.object_id}", flush=True)


@app.local_entrypoint()
def train_many(stacks_file: str):
    """One train call per line of stacks_file (a config stack, optionally a TAB and extra
    arguments; # comments), all started at once with spawn_map, then this exits.

    spawn_map hands the calls to Modal without waiting for them. A blocking map/starmap ties the
    calls to this terminal: when it closes, Modal cancels them (muzies, 1 Dec 2026: a detached
    starmap was cancelled and nothing was saved). Each call writes its own run folder to the
    runs volume; there are no results to collect here.
    """
    lines = [
        line.split("\t")
        for line in Path(stacks_file).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    stacks = [fields[0] for fields in lines]
    extra_arguments = [fields[1] if len(fields) > 1 else "" for fields in lines]
    train.spawn_map(stacks, extra_arguments)
    print(f"{len(stacks)} runs started; run folders land in the {APP_NAME}-runs volume")


@app.function(
    image=training_image,
    gpu=TRAINING_GPU,
    cpu=4,
    memory=CONTAINER_MEMORY_MEGABYTES,
    timeout=4 * 60 * 60,
    volumes=VOLUMES,
)
def evaluate(configs: str, checkpoint: str):
    """uv run evaluate <stack> --ckpt_path <checkpoint> on a GPU: writes <run folder>/eval/."""
    runs_volume.reload()
    arguments = [
        "python", "-m", "src.eval.evaluate", *config_arguments(configs),
        "--trainer.accelerator", "gpu", "--ckpt_path", checkpoint,
    ]  # fmt: skip
    print(" ".join(arguments), flush=True)
    try:
        subprocess.run(arguments, cwd=PROJECT_DIR, env=os.environ, check=True)
    finally:
        runs_volume.commit()
