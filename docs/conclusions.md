# Conclusions and decisions

What the experiments showed and what was decided, newest first. **Decision** marks a choice made
by the researcher, with the reason, so it is not reopened by accident. The runs behind each entry:
`docs/experiments.md` (by id). Open work: `docs/TODO.md`.

Format: date, a one-line finding in bold, then bullets with the evidence (numbers, split, seeds,
experiment ids) and what it changes. Revise an entry when later runs contradict it; say so in the
entry rather than deleting it.

2026-12-15, **Decision: the template keeps one base config plus small override files** (data,
model, experiment), so a dataset can be swapped and one value changed per experiment, while every
run folder still saves its full resolved config.
