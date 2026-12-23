---
name: new-idea
description: Set up a new research idea in this template, minimally - a datamodule, model, loss, metric, configs, ported guardrail tests and the first planned run, then removes the example model and data. Use when the researcher says "I have this idea", "set this up", "add a new dataset/model/experiment", or starts a project from the template. Never runs training or tests without approval.
last_validated: 2026-12-15
sources: CLAUDE.md, README.md, src/data/resumable.py, src/data/synthetic.py, src/train/module.py, src/train/losses.py, src/eval/metrics.py, configs/base.yaml, tests/test_config_smoke.py, docs/TODO.md, docs/experiments.md
---

# New idea: minimal setup

Turn an idea into the smallest runnable version of it inside this template: one datamodule,
one model, one loss and metric, configs, guardrail tests and one planned run. Nothing more
until the first run has said something. Follow `CLAUDE.md` throughout (config discipline,
determinism, inputs stay small, validation integrity) and the `clear-naming`,
`readable-code` and `karpathy-guidelines` skills on all code.

## 1. Read, then ask

Read `README.md`, `CLAUDE.md`, `docs/TODO.md` and `docs/experiments.md`. Then ask the
researcher only what is still missing, in one round:

- **Question**: the idea in one sentence, and what result would count as "it works".
- **Data**: where it lives, size, format, input and target shapes, **units and normalization**
  (angles in degrees or radians? raw Kelvin/Pascals? counts?), how to split train/val
  (random, by time, by site) and what must never leak across the split.
- **Model**: architecture and its key sizes (attention head size a multiple of 32, `CLAUDE.md`);
  reuse `src/model/mlp.py` if a baseline is enough.
- **Loss and metric**: what the optimizer minimizes (`src/train/losses.py` has MSE, weighted
  MSE and Gaussian/beta-NLL) and the one metric that decides (`src/eval/metrics.py`); the
  baseline to beat, if any.
- **Compute**: laptop, Modal, Runpod or Slurm, and a rough budget.

Do not guess units, shapes or the split. An unasked convention that happens to pass is the
bug this template exists to catch.

## 2. Show the plan, wait for the yes

List every file you will create or change, and every assumption, labelled as such. Wait for
the researcher's yes before writing anything.

## 3. Build, next to the synthetic pair

Name files after what they hold (`src/data/era5_temperature.py`, not `src/data/new.py`).
Build next to the example pair (`MLP`, `TemplateModule`, `SyntheticDataModule`) so the suite
stays runnable while you work; it is removed in step 5. Before changing any existing name,
signature or format, check whether anything still depends on the old form (`CLAUDE.md`,
backwards compatible only when something needs it); if nothing does, change it without
compatibility code.

- **Data**: `src/data/<name>.py`, a subclass of `ResumableDataModule` (copy the shape of
  `src/data/synthetic.py`: `super().__init__()`, `save_hyperparameters()`, loaders built with
  `self.batch_sampler(...)`). Fill the split metadata the leakage tests read (`train_ids`,
  `val_ids`, `train_times`, `val_times`, `temporal_gap`), compute normalization stats on train
  only, and add a static check from `src/utils/checks.py` (`assert_radians`,
  `assert_standardized`, `assert_in_range`) for each unit convention the data relies on.
  Config: `configs/data/<name>.yaml` (`class_path`, comment on top saying what it is and how to
  run it).
- **Model**: `src/model/<name>.py`, an `nn.Module` only. If the training step is plain
  regression and only the network differs, make the smallest change to `TemplateModule` that
  lets it build the new network; otherwise write `src/train/<name>_module.py` next to it.
  New losses go in `src/train/losses.py`, new scores in `src/eval/metrics.py`, each with a
  closed-form test. Config: `configs/model/<name>.yaml`.
- **First experiment**: `configs/experiment/<question>.yaml` with only what differs from the
  base and its own `run_name`.
- **Tests** (port, never exempt): overfit-one-batch, unused-params, initial-loss (the expected
  value from theory for the new loss), resume, evaluation reproducing the logged metric, data
  splits and input ranges, for the new model and data. Once these pass, store a reference loss
  curve for the new model (`tests/test_reference_loss.py`; it trains, so ask first). Add the new data and model configs as a second stack in
  `tests/test_config_smoke.py` (it stacks experiments on synthetic + mlp only). Tests that need the real data files are marked `slow`; the
  model's guardrail tests run on a small generated dataset with the real data's shapes and
  units, so they run anywhere. Every new
  guardrail gets a planted defect it must catch (`CLAUDE.md`, validation integrity).
- **Notes**: a section in `docs/DATASETS.md`; a row in the overview of `docs/experiments.md`
  and a `## <dataset>` section under it; the first run in `docs/TODO.md` with an id, the
  question, the config stack and an approval line (what, where, how long, cost, labelled as an
  estimate) marked "not yet approved".
- **Wiring**: add `.claude/knowledge-map.json` entries for the new files; for a new project
  (first idea in a fresh clone) also do the "Using this template" list in `README.md`.

## 4. Check what is free, ask for the rest

Run `uv run ruff check .` and `bash .claude/skills/audit-docs/audit.sh` (no compute). Then ask
for approval to run `uv run pytest`, saying what, where, how long and the cost (`CLAUDE.md`,
compute approval). Never start the planned training run; it waits in `docs/TODO.md` for its
own yes.

## 5. Remove the example

When the new model and data pass their ported tests, the example pair has no job left. List
what would go (`src/model/mlp.py`, `TemplateModule`, `src/data/synthetic.py`,
`configs/model/mlp.yaml`, `configs/data/synthetic.yaml`, their fixtures in `tests/conftest.py`
and every test or config that names them) and delete it only after the researcher's yes. Point
the tests that used it at the new pair and the small generated dataset, then ask again before
re-running `uv run pytest`. Keep the example if the researcher wants it as a baseline.

## 6. Report

Files created and changed, the assumptions you made, what has not been run, test results if
approved (failures reported as findings, never patched to green), and the planned run waiting
for approval.
