# research-template

Lightning research template with correctness guardrails, run folders that resume, and launchers
for Modal, Runpod and Slurm. This file is committed; see README for the full tour.

## Commands

- `uv run pytest` runs the guardrail suite (CPU, about a minute); `-m "not slow"` in CI.
- Train: `uv run train fit --config configs/base.yaml --config configs/data/synthetic.yaml --config configs/model/mlp.yaml`
  (add `--config configs/experiment/<name>.yaml` for an experiment).
- Test a checkpoint: `uv run train test <same configs> --ckpt_path runs/<run_name>/version_N/checkpoints/<file>.ckpt`;
  evaluate: `uv run evaluate <same configs> --ckpt_path ...` (writes `<run folder>/eval/metrics.json`).

## Compute runs need approval (non-negotiable)

Never start a compute job without the researcher's explicit yes for that specific run: anything
on Modal, Runpod, Slurm or another cloud/GPU service, and local training, profiling or test runs
of models (`uv run train`, `uv run evaluate`, `pytest`). Writing the code is fine; "write it" is
not approval to run it. Before running, say **what** will run, **where**, **how long** and the
**cost**, label every estimate as an estimate and say how to check it, then wait for the yes.
`.claude/settings.json` makes Claude Code ask before these commands; the rule holds where it
cannot (a wrapper script, another tool). Details: `compute/README.md`.

## Layout

- `src/model/`: networks only (`nn.Module`), no training logic.
- `src/train/`: `cli.py` (entry point, run folders), `module.py` (the LightningModule: steps,
  optimizer), `losses.py` (what the optimizer minimises), `restart.py`, `loggers.py`,
  `checkpoints.py`.
- `src/eval/`: `metrics.py` (every score, one definition, also used for validation logging),
  `evaluate.py` and further evaluation scripts, each writing a subfolder of the run.
- `src/data/`: datamodules and `resumable.py`; `src/callbacks/`, `src/schedulers/`, `src/utils/`.
- `configs/`: `base.yaml`, `data/`, `model/`, `experiment/`.
- `compute/`: `modal/`, `runpod/`, `slurm/` and the approval and restart rules (`README.md`).
- `tests/`: guardrail tests at the top; unit tests in `tests/<package>/`, mirroring `src/<package>/`.
- `docs/`: `TODO.md`, `experiments.md`, `conclusions.md`, `DATASETS.md`.

## Conventions

- **Config discipline**: `configs/base.yaml` is the only base (trainer, callbacks, logging). One
  file per dataset in `configs/data/` and per model in `configs/model/` (chosen by `class_path`),
  stacked on the base. An experiment is a small file in `configs/experiment/` with only what it
  changes (e.g. `data: {init_args: {batch_size: 16}}`) and its own `run_name`. Never
  copy-and-edit the base; name experiment files after the question, not after a list of
  hyperparameters. Every config starts with a comment: what it is for and how to run it.
- **Run folders**: every run writes `runs/<run_name>/version_N/` (`metrics.csv`, `config.yaml`,
  `checkpoints/`, `wandb_run_id.txt`, `training_status.txt`); `test/` and `eval/` results go
  inside the run they evaluate. Cloud launchers use the same layout.
- **Determinism everywhere**: the data order depends only on (seed, epoch, step)
  (`src/data/resumable.py`), so a resumed run, also mid-epoch or on another GPU count, trains on
  the same batches. Every datamodule subclasses `ResumableDataModule` (it checkpoints the
  position); `data.batch_size` is the global batch; `trainer.use_distributed_sampler` stays false. Any other randomness during training
  (augmentation, noise) is seeded with `derive_seed(run_seed(), global_step, ...)`, never the
  global RNG. `tests/test_resume.py` and `tests/data/test_resumable.py` are the proof.
- **Changed data refuses a resume**: the checkpoint holds a fingerprint of the training data
  (length, and statistics of 16 samples), and a resume on other data raises. Start a new run
  instead; do not bypass the check.
- **Reference loss**: `tests/test_reference_loss.py` compares a short run with a stored loss
  curve, so a refactor cannot change the numerics unnoticed. It is a regression test. Never
  re-store the curve to make it pass; only the researcher decides that the numerics changed on
  purpose.
- **Resume**: keep `max_steps`/`max_epochs` unchanged across resumes (schedules are
  fraction-based). wandb resumes with the persisted id + `resume="must"`, never `"allow"`.
  Restarted jobs (`RUN_RESTART_ID`) and time-limited runs continue their own run folder
  (`src/train/restart.py`).
- **Stateful callbacks must implement `state_dict`/`load_state_dict`** (see `EMACallback`), or
  resume silently resets them; `tests/test_resume.py` must stay green.
- **Every change to models/data/schedulers keeps the tests green.** When adding a model, port the
  guardrail tests to it (overfit-one-batch, unused-params, initial-loss, resume) rather than
  exempting it.
- **Gradients reach every part, as intended.** `tests/test_unused_params.py` checks that every
  trainable parameter gets a non-zero gradient (read on the second step, so zero starts pass).
  Bantham shipped with untrained parts because a `.detach()` cut them off and nothing checked.
  With several losses or lanes, add a test per loss: backward that loss alone and assert which
  modules it must reach and which it must not (a path loss must not train the quantile lane).
- **Attention head size is a multiple of 32** (hidden size / heads = 32, 64 or 128). Fast
  attention kernels (flash) need a multiple of 8 and GPU matrix units prefer larger multiples
  (from memory, not checked; `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` errors on an unsupported
  size). Bantham's 28 rules flash out and cannot change without retraining, so fix it before
  the first run.
- **Notes**: `docs/TODO.md` holds open work, planned runs and their approvals (no result numbers).
  `docs/experiments.md` starts with an overview (best model per dataset, blocker, next), then a
  section per dataset with one row per finished run (run folder, W&B link, key metric).
  `docs/conclusions.md` gets dated entries, newest first: what the runs showed and **Decision**
  lines with the reason. Raw numbers stay in the run folder and W&B. When a run finishes, update
  all four notes files with the `update-experiment-notes` skill; a session-start hook runs its
  check and lists what is behind.
- **Inputs stay small**: `InputStatsGuard` (base config) checks the batch and what enters the
  module's forward: NaNs, and absmax above 10 (degrees, Kelvin, Pascals, raw counts). Angles go in
  radians, fields standardized or log-scaled. Raise a limit only with a written reason; add a
  static check from `src/utils/checks.py` in the datamodule for each convention the data relies on.
- **docs/DATASETS.md** describes every dataset; update it in the same change that alters data
  loading.
- **Backwards compatible only when something needs it.** Before changing a name, signature,
  config key, checkpoint or file format, or layout, check what still depends on the old form
  (checkpoints and run folders that will be resumed or evaluated, configs, other repos, other
  people's code) and say what you found. If nothing does, change it outright and update every
  caller: no aliases, fallbacks, deprecation shims or `if old_format:` branches. If something
  does, ask before adding compatibility code.
- **The example pair goes once it is replaced.** `MLP`, `TemplateModule`, `SyntheticDataModule`
  and their configs are the template's demo. In a project, delete them (with the researcher's
  yes) once the project's own model and data exist and the guardrail tests are ported to them.
  The tests must still run on any machine without the real data files: give them a small
  generated dataset with the real data's shapes and units (a tiny datamodule or a fixture).
- **Figures, pages and decks** follow digiLab's design system (digiSystem, owned by Jason Fowler,
  Design); this repo keeps no copies of colours, fonts or logos. Decks and client material: use
  the `digilab-marketing` skill. Figures (matplotlib), diagrams and HTML pages: use the
  `digisystem` skill, which reads the current tokens from the published design system. Brand type
  is Manrope + Roboto Mono, light theme by default, and no hex values that are not in digiSystem.
- **Code style**: follow the `clear-naming`, `readable-code` and `karpathy-guidelines` skills on
  all code; read the `modal` skill before any Modal work. Review speed with the
  `efficiency-review` skill when a run is slow or before a long run (dataloader, CPU-GPU syncs,
  attention kernels; it weighs each fix against readability). Runpod work goes through the Runpod plugin
  (enabled in `.claude/settings.json`).
- **Explain every function**, briefly and to the point. In code: a docstring that says what it does, what goes
  in and what comes out (with units and tensor shapes), plus the why if a step is surprising. One step per line
  instead of dense one-liners. In chat: what goes in, the steps, what comes out, and one real example.
- **Third-party code** copied into the repo goes in its own folder, verbatim, with its source and
  commit noted; it is not edited.

## Validation integrity (non-negotiable)

Tests exist to detect defects, not to be green. When writing or fixing tests,
here or anywhere in a project based on this template:

- **Never weaken a test to make it pass.** A failing test is a finding to report,
  not a number to adjust. Do not loosen a tolerance, narrow an input range, add
  `skip`/`xfail`, wrap an assertion in try/except, or soften an assertion in
  order to reach green. Only the researcher decides whether the test or the code
  is wrong.
- **Expectations come from theory, a reference implementation, or a required
  property. Never from current output.** Legitimate: a closed-form value (MSE at
  init is Var(y), cross-entropy is ln(C)), an independent implementation, a
  property that must hold (equivariance, invariance, conservation), a physical
  bound. Recording what the model currently produces and asserting it keeps
  producing that is a *regression* test: legitimate only from an independently
  verified state, and it must be labeled as regression, not correctness.
- **Every new guardrail ships with a proof that it can fail**, either a planted
  defect it must catch or a written reason no control is possible. See
  `tests/test_guardrails_detect_bugs.py`; add new sensitivity proofs there or
  beside the test they belong to.
- **Tolerances are derived, not tuned.** Justify atol/rtol from dtype precision
  and accumulated operations; prefer float64 for property tests. A test that only
  passes at a loose tolerance is a finding.
- **Never assume a convention you did not read** (group action side, index order,
  channel layout, units). Read it from the code or detect it empirically. A wrong
  assumption that produces a pass is invisible.

The test to apply before committing any test: name the defect it would catch, and
say whether it would still pass if the model were subtly wrong. If you cannot,
delete it.

## Adapting this template to a new project

The `new-idea` skill walks through setting up an idea minimally. Three tiers; when in doubt,
keep.

- **KEEP always** (the point of the template): the guardrail tests and the rule
  that they get *ported* to the real model, never exempted, and run anywhere without
  the real data (CI stays green); config
  discipline (base + overrides); run folders and the resumable data order; the
  compute approval rule; the TODO -> experiments -> conclusions flow; anti-drift
  wiring; provenance and resume rules.
- **REPLACE per project**: `src/model/mlp.py`, `src/train/module.py` and `src/data/` with the
  real network, training step and data (built next to the example pair, which is deleted once
  the guardrail tests are ported to the real ones), each with its `configs/model/` and `configs/data/` file; guard thresholds and
  `src/utils/checks.py` contracts tightened to the real data's units and normalization;
  `APP_NAME`, the GPU and the data download in `compute/modal/modal_app.py`; the W&B project in
  `configs/experiment/wandb.yaml`; `.claude/knowledge-map.json` regexes; DATASETS.md content; the example
  rows in docs/TODO.md, docs/experiments.md and docs/conclusions.md.
- **DELETE if unused**: `BLOG.md` (the source of the template's blog post; it belongs to the
  template repo only); `tests/equivariance/` when no symmetry is claimed; `EMACallback` if not
  wanted; `configs/sweep.yaml`, `configs/experiment/ddp.yaml` and the `compute/` launchers you do
  not use (they are templates-in-waiting, costless while unused).

Improvements made here that are project-agnostic get ported back to the
research-template repo in a separate commit.

## Maintaining this knowledge

The anti-drift system keeps docs honest: `.claude/hooks/knowledge-drift.sh`
(wired in `.claude/settings.json`) nudges when code covered by a doc changes,
per `.claude/knowledge-map.json`. Audit staleness and dead skill references with
`bash .claude/skills/audit-docs/audit.sh`. The copied general skills (`clear-naming`,
`readable-code`, `karpathy-guidelines`, `modal`) are not audited; update them from their source (`modal`:
`uv run modal skills update --claude`). One local edit to re-apply after a `modal` update: the sample Docker
token in `references/guide/existing-images.md` is replaced by `dckr_pat_<your-token>`, because
GitHub push protection blocks it as a secret.

**Keep the map current.** It is not a one-time config. When a doc or skill starts
describing a new area of code, add a mapping for it in
`.claude/knowledge-map.json`; when a fact moves to a different doc, update that
entry's `doc` field so the nudge points at where the fact now lives. A map that
stops growing quietly stops catching drift.
