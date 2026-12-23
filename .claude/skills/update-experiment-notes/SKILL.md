---
name: update-experiment-notes
description: Bring docs/experiments.md, docs/TODO.md, docs/conclusions.md and docs/DATASETS.md up to date with the finished runs and datasets. Use when a training or evaluation run finishes, when the session-start check lists notes that are behind, when a dataset is added, or when the researcher asks where things stand.
last_validated: 2026-12-23
sources: .claude/skills/update-experiment-notes/check_notes.sh, .claude/skills/update-experiment-notes/check_numbers.py, docs/experiments.md, docs/TODO.md, docs/conclusions.md, docs/DATASETS.md, src/train/restart.py
---

# Update experiment notes

The four notes files are how the next person (or session) knows where the project stands. They
go stale one finished run at a time, so update them as soon as a run finishes.

| file | holds |
|---|---|
| `docs/TODO.md` | open work, planned runs and their approvals; no result numbers |
| `docs/experiments.md` | overview (best model per dataset, blocker, next), then a section per dataset with one row per finished run |
| `docs/conclusions.md` | dated findings and the researcher's **Decision** lines, newest first |
| `docs/DATASETS.md` | one entry per dataset in `configs/data/` |

## 1. See what is behind

```bash
bash .claude/skills/update-experiment-notes/check_notes.sh
```

It lists finished runs without a row, planned runs that already finished, runs stuck in
`running` or `time_limit`, datasets without an entry or section, runs newer than the newest
conclusion, numbers in experiments.md that differ from the run's result files (`eval/`,
`test/` and any other evaluation subfolder), and result files that no row mentions, such as a
test run added later (`check_numbers.py`). Write a row's numbers as `<metric> <value>`, e.g.
`val/loss 0.041, test/loss 0.05`, so they can be checked.

It only sees run folders on this machine: for runs on Modal or Slurm, ask before
copying their run folders here (`modal volume get <app>-runs <run_name> runs/`, or `rsync` from
the cluster), then run it again.

## 2. Update, in this order

1. **experiments.md**: for each finished run, add a row under its dataset's section: id (from
   TODO), run folder, W&B link (`wandb_run_id.txt`), what changed and against what, the key
   metric and a one-line note. Read numbers from the run folder (`metrics.csv`,
   `eval/metrics.json`, `config.yaml`), never from memory; state the split, the number of
   seeds and the checkpoint (best or last). Update the overview row if the run changes the best
   model, the blocker or the next step, and bump "Last updated".
2. **TODO.md**: remove planned runs that finished (git keeps the history). Add follow-ups the
   results suggest as planned runs with an approval line marked "not yet approved".
3. **conclusions.md**: a dated entry when the runs showed something (finding in bold, evidence
   with experiment ids). Write a **Decision** line only for a choice the researcher made; ask
   rather than inferring one. When a result contradicts an earlier entry, revise that entry and
   say so.
4. **DATASETS.md**: an entry for every new dataset (source, size, splits, units and
   normalization, the checks in its datamodule).

## 3. Report, do not act

Runs reported as stuck (`running` or `time_limit` with no change for a day) are crashes or
continuations that never started: tell the researcher, with the run folder and the end of its
log; restarting is a compute run and needs their yes (`CLAUDE.md`). Label anything you inferred
rather than read (a likely cause, a reading of a trend).

Run the check again until it reports the notes are up to date, then show the researcher the
diff of the four files.
