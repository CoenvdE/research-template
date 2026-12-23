# research-template

A PyTorch Lightning template for research that is fast to iterate on and hard to
fool yourself with. Ships with correctness guardrails (the tests top labs are
paranoid about), performance callbacks (is the dataloader the bottleneck? what's
my MFU?), and a Claude-collaborative workflow (living docs kept honest by an
anti-drift hook).

I wrote up the reasoning behind it in [a blog post](https://coenvde.github.io/blogs/research-template/index.html).
The version I actually edit is [BLOG.md](BLOG.md) in this repo, so read it here
if you prefer.

Everything runs CPU-only on a synthetic dataset, so the full test suite works on
any machine with no data download.

## Quickstart

```bash
uv sync
uv run pytest                                   # the whole guardrail suite (CPU)
uv run train fit --config configs/base.yaml --config configs/data/synthetic.yaml \
    --config configs/model/mlp.yaml             # writes runs/default/version_0/
```

## Layout

```
src/
  model/        networks only (nn.Module)
  train/        cli.py (entry point, run folders), module.py (LightningModule),
                losses.py, restart.py, loggers.py, checkpoints.py
  eval/         metrics.py (every score), evaluate.py -> runs/<run>/version_N/eval/
  data/         datamodules, resumable.py (data order from (seed, epoch, step))
  callbacks/  schedulers/  utils/
configs/        base.yaml, data/, model/, experiment/, sweep.yaml
compute/        modal/, runpod/, slurm/, README.md (approval rule, restarts)
tests/          guardrail tests; tests/<package>/ mirrors src/<package>/
docs/           TODO.md, experiments.md, conclusions.md, DATASETS.md
runs/           run folders (git-ignored)
.claude/        settings.json (hooks, compute prompts), knowledge-map.json, hooks/, skills/, agents/
```

## What's inside

**Callbacks** (`src/callbacks/`)
- `TimingCallback`: dataloader-wait vs forward vs backward time; `time/data_frac` tells you if the dataloader is the bottleneck
- `FlopsParamsCallback`: exact param count + forward FLOPs/MACs per sample from DeepSpeed's FLOPs profiler, with a per-module table in the run folder (`flops_profile.txt`)
- `ThroughputCallback`: samples/sec, GPU memory, MFU (set `peak_flops_per_sec`)
- `InputStatsGuard`: raises when big numbers (absmax > 10), NaNs, or unnormalized inputs reach the model, checked in the batch *and* at the module's forward, so a conversion inside `training_step` is caught too (the degrees-instead-of-radians class of bug)
- `ActivationMonitor`: activation RMS per layer, catches explosions inside the net
- `GradNormCallback`: total (and top-k per-layer) gradient norms
- `EMACallback`: exponential moving average weights, checkpoint-safe
- `VisualizationCallback`: plots the same fixed val batch every epoch
- `ProvenanceCallback`: git SHA + dirty flag logged to every run

**Schedulers** (`src/schedulers/`): WSD and warmup-cosine, specified in
*fractions* of the run, working with `interval: step` or `epoch`.

**Tests** (`tests/`): overfit-one-batch, initial-loss sanity,
interrupt-and-resume equivalence (weights + EMA + LR + data position, also
mid-epoch), every parameter gets a non-zero gradient (catches a forgotten head, a stray
`.detach()`, a branch multiplied by 0; zero starts pass), data-leakage asserts (overlap + temporal gap), dataloader
determinism (seed + num_workers + GPU count), input-range guards, scheduler
shapes, a smoke test of every committed config stack, run folders and restarts,
evaluation reproducing the val/loss that training logged (raw and EMA weights), a stored
reference loss curve (a regression test: refactors must not change the numerics),
FLOPs counting against a closed form, losses against closed-form values,
and a generic equivariance harness with examples.

**Tests of the tests** (`tests/test_guardrails_detect_bugs.py`): a suite that is
green because it *cannot fail* is worse than no suite. Every guardrail here is
paired with a planted defect it must catch, and CLAUDE.md states the validation
integrity rules: never weaken a test to reach green, derive expected values from
theory or a reference rather than from current output, and ship every new check
with a proof that it can fail.

## Working with Claude

The repo carries everything Claude Code needs (`.claude/`); nothing depends on one person's
global setup.

| piece | what it does | when |
|---|---|---|
| `new-idea` skill | turns an idea into the smallest runnable version: datamodule, model, loss, metric, configs, ported guardrail tests, first planned run; then removes the example | "I have this idea", a new dataset or model |
| `update-experiment-notes` skill | brings TODO, experiments, conclusions and DATASETS up to date from the run folders | a run finished, or "where do we stand?" |
| `efficiency-review` skill | measures first (data wait, throughput, MFU), then reviews data loading, CPU-GPU syncs, attention kernels and precision, and says which fixes are worth their cost in readability | a slow run, before a long run |
| `audit-docs` skill | flags skills whose sources changed, stale skills and dead references | after a refactor, periodically |
| `readable-code`, `clear-naming`, `karpathy-guidelines` skills | how code is written: names by meaning, shapes and units where a value is made, short comments, minimal and surgical changes | all code |
| `modal` skill, Runpod plugin | how to use the cloud launchers | any cloud work |
| `model-sparring` agent | design review: correctness findings, a cost profile and ranked proposals, each with an invariance verdict and a decisive ablation; writes tests and TODO rows, never the model | "what should I try next?" |
| knowledge-drift hook | after every edit, matches the file against `.claude/knowledge-map.json` and names the doc to re-check | automatic |
| notes check at session start | lists notes that fell behind the runs (see Experiment notes) | automatic |
| compute prompts | Claude Code asks before every training, test or cloud command (see Compute) | automatic |

## Rules the code follows

The full list is in `CLAUDE.md`; the ones that most shape the code:

- **Readable first.** Every function has a docstring with what goes in and out (shapes, units);
  names say what a value means; index tricks go behind a named helper.
- **Validation integrity.** Never weaken a test to reach green; expected values come from theory
  or a reference; every new check ships with a planted defect it must catch.
- **Gradients reach every part, as intended.** With several losses or lanes, one test per loss
  says which modules it must and must not train.
- **Inputs stay small.** Standardised or log-scaled fields, angles in radians; `InputStatsGuard`
  stops a run when absmax exceeds 10.
- **Attention head size a multiple of 32** (hidden size / heads), so fast attention kernels can run.
- **Backwards compatible only when something needs it.** No aliases or shims for code nothing uses.

## Config discipline

`configs/base.yaml` is the single base (trainer, callbacks, logging). Data and model
each get one file per dataset or model, chosen by `class_path`; an experiment is a
*small override file* in `configs/experiment/` with only what it changes and its own
`run_name`:

```bash
STACK="--config configs/base.yaml --config configs/data/synthetic.yaml --config configs/model/mlp.yaml"
uv run train fit $STACK                                                # baseline
uv run train fit $STACK --config configs/experiment/batch_size_16.yaml # one change, runs/batch_size_16/
uv run train fit $STACK --data.init_args.batch_size 16                 # a one-off try
uv run train fit $STACK --print_config                                 # the resolved config
```

Never copy-and-edit the base. Swapping the dataset is swapping one `--config`. Every
run folder saves its full resolved config (`config.yaml`), so file names never have to
list hyperparameters.

## Run folders

Every run writes `runs/<run_name>/version_N/`: `metrics.csv`, `config.yaml`,
`checkpoints/` (best by `val/loss`, and `last.ckpt` every few steps),
`wandb_run_id.txt` when W&B logs, and `training_status.txt` (`finished`, or
`time_limit` for a launcher to continue). Evaluations go inside the run they evaluate:

- **Test**: `uv run train test $STACK --ckpt_path runs/<run>/version_N/checkpoints/<file>.ckpt`
  writes `runs/<run>/version_N/test/metrics.csv`.
- **Evaluate**: `uv run evaluate $STACK --ckpt_path ...` writes `.../eval/metrics.json`
  (which the anti-drift hook watches, nudging a `docs/experiments.md` row). Metric
  definitions live in `src/eval/metrics.py`; add further evaluation scripts in `src/eval/`.
- **W&B**: stack `configs/experiment/wandb.yaml`. The run is named after its folder
  (`<run_name>/version_N`, with a `modal/`, `slurm/` or `runpod/` prefix in the cloud).
- **Multi-GPU**: stack `configs/experiment/ddp.yaml`. `data.batch_size` is the global
  batch, so 1 and 4 GPUs train on the same batches.
- **Sweeps**: `configs/sweep.yaml` is a ready wandb sweep spec; LightningCLI
  accepts the agent's `--model.init_args.lr=...` flags natively.

## Resume (training + data + wandb, crash-safe)

1. Resume by hand: `uv run train fit $STACK --ckpt_path runs/<run>/version_N/checkpoints/last.ckpt`.
   Training continues in the same run folder (metrics appended) and the same W&B run
   (`resume="must"`: fails loudly instead of silently starting a new run). Keep
   `max_epochs`/`max_steps` unchanged so fraction-based schedules line up.
2. The data order depends only on (seed, epoch, step) (`src/data/resumable.py`): a
   resumed run trains on exactly the batches of an uninterrupted one, also when it
   stopped mid-epoch or resumes on a different number of GPUs. The checkpoint also holds a
   fingerprint of the training data, and a resume on changed data raises.
3. A restarted job resumes by itself: launchers export a job id as `RUN_RESTART_ID`,
   and a job with the same id continues its own run folder from `last.ckpt`
   (`src/train/restart.py`). On a Pod or the laptop, set it yourself and rerun the same
   command after a crash.
4. `tests/test_resume.py` proves interrupted == uninterrupted (at an epoch end and
   mid-epoch, with a planted-defect control). Any stateful custom callback must
   implement `state_dict`/`load_state_dict` or it silently resets on resume;
   `EMACallback` shows the pattern.

## Compute

`compute/` holds the launchers: Modal (`modal/modal_app.py`), Runpod
(`runpod/README.md`) and Slurm (`slurm/train.sbatch`). All run the same command with
the same run-folder layout, stop themselves before their platform's time limit, and
continue the run in a new job. **No run starts without approval**: state what runs,
where, how long and the cost first (`compute/README.md`); `.claude/settings.json`
makes Claude Code ask before every compute command.

## Experiment notes

Four files, each with one job:

- `docs/TODO.md`: open work, planned runs with their question, config stack and approval.
- `docs/experiments.md`: an overview of where each dataset stands (best model, blocker,
  next), then one section per dataset with a row per finished run.
- `docs/conclusions.md`: dated, newest first: what the runs showed, and **Decision**
  lines with the reason.

- `docs/DATASETS.md`: every dataset (source, splits, units, normalization, checks).

Raw numbers stay in the run folder and W&B. The flow: TODO -> run -> experiments row
-> conclusion (-> paper).

So the notes do not go stale, every Claude session starts with
`.claude/skills/update-experiment-notes/check_notes.sh`: it lists finished runs without a row,
planned runs that already finished, stuck runs, datasets without an entry, runs newer than
the last conclusion, and numbers in `docs/experiments.md` that differ from the run's result
files (`eval/`, `test/`) or results no row mentions yet. Write a row's numbers as
`<metric> <value>` (`val/loss 0.041`) so they can be checked. The `update-experiment-notes` skill then brings the four files up to date
(after a run finishes, or when you ask where things stand). The check sees local run folders
only; cloud runs count once their folder is copied back.

## Figures

Figures, pages and decks follow digiLab's design system (digiSystem). The repo keeps no
copy of it: Claude uses the `digilab-marketing` skill for decks and the `digisystem` skill for
figures and pages. Both are company plugins, synced to Claude Code when you sign in with your
digiLab Claude account.

## Using this template

Click "Use this template" on GitHub, or run `gh repo create my-project --template
CoenvdE/research-template`.

The easiest way to tailor it is to hand it to Claude. Start a session in your new
clone and say something like:

> /new-idea I want to test whether ... on ... data.

The `new-idea` skill (`.claude/skills/new-idea/`) reads the docs, asks what it needs about
your data (units, normalization, split), model, loss, metric and compute, shows its plan, and
then adds the datamodule, model, configs, ported guardrail tests and the first planned run
next to the synthetic pair, then removes the example once the tests are ported. It asks before
running or deleting anything.

It should rename the project in `pyproject.toml` and `compute/modal/modal_app.py`,
put your goal into README and `CLAUDE.md`, clear the example rows out of `docs/TODO.md`,
`docs/experiments.md` and `docs/conclusions.md`, stub the real dataset section in
`docs/DATASETS.md`, tailor the regexes in `.claude/knowledge-map.json` to your
layout, delete `BLOG.md`, and then ask before running `uv run pytest` to confirm
the suite is still green before the first commit. Once your own model and data are in and
the guardrail tests are ported to them, it removes the example MLP and synthetic data (after
asking); the tests keep running anywhere on a small generated dataset with your data's shapes.
It never exempts anything from the guardrail tests; `CLAUDE.md` tells it as much.

By hand it is the same list: rename, add your model (`src/model/`,
`src/train/module.py`, `configs/model/`) and data (`src/data/`, `configs/data/`)
next to the synthetic pair, port the tests and delete the example, tailor the knowledge map,
and fill in `docs/DATASETS.md`.
