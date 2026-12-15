# Experiments

Where we are, then one section per dataset with a row per run. Raw numbers live with the run
(`runs/<run_name>/version_N/`: `metrics.csv`, `eval/metrics.json`, `config.yaml`) and in W&B;
this file holds the condensed results. What the runs taught us and the decisions taken go to
`docs/conclusions.md`; open work and run approvals to `docs/TODO.md`. Last updated: 2026-12-15.

## Overview

The best model per dataset so far, read first. Update it whenever a run changes the picture.

| Dataset | Best model so far (run) | Key metric (split, seeds) | Main blocker (our reading) | Next |
|---|---|---|---|---|
| synthetic | (example) mlp, `runs/default/version_0` | val/loss 0.041 (val, 1 seed) | none: smoke data only | real data |

Metric definitions: `src/eval/metrics.py`. State the split, the number of seeds and the
checkpoint (best by val/loss, or last) wherever a number appears.

## synthetic

Smoke data shipped with the template (`configs/data/synthetic.yaml`, `docs/DATASETS.md`).

| id | run | change (against) | result | note |
|----|-----|------------------|--------|------|
| E000 | (example) `runs/default/version_0`, [wandb](https://wandb.ai/...) | baseline: base + synthetic + mlp | val/loss 0.041 (1 seed) | smoke config works |

<!-- One section per dataset, named as its configs/data/<dataset>.yaml, with the same columns.
Tables comparing models across datasets go under the overview. -->
