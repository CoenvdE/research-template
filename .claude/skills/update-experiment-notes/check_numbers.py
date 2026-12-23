"""Compare docs/experiments.md with the result files in the run folders; one line per problem.

    python3 .claude/skills/update-experiment-notes/check_numbers.py docs/experiments.md

A result file holds the metrics of one evaluation of a run: <run folder>/<subfolder>/metrics.json
(`uv run evaluate` writes eval/, further evaluation scripts their own subfolder) or
<run folder>/<subfolder>/metrics.csv (`uv run train test` writes test/; the last value of each
column counts). The training log <run folder>/metrics.csv is not one: it has a value per step.

Two checks for every run folder that a row of experiments.md names:
1. A number written as "<metric> <value>" ("val/loss 0.041", "test/loss 0.05") equals that metric
   in one of the run's result files, up to its last written digit (0.041 allows 0.0405 to 0.0415).
   Metrics in no result file (read from the training log or W&B) are not checked.
2. Every result file has at least one of its metrics written in a row of that run, so results that
   arrive later (a test run, a new evaluation) do not go unrecorded.
Not checked: run folders that are not on this machine, and run folders after the first in a row.
Called by check_notes.sh; prints nothing when everything matches.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

RUN_FOLDER_PATTERN = re.compile(r"runs/[^\s`|]+/version_\d+")
# "val/loss 0.041", "val/loss: 0.041", "val/rmse = 1.2e-3"
METRIC_PATTERN = re.compile(r"([A-Za-z_]+/[A-Za-z0-9_]+)[\s:=]+(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)")


def to_number(text) -> Decimal | None:
    """A stored value (number or text) -> Decimal, or None when it is not a finite number."""
    try:
        number = Decimal(str(text))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def read_result_file(path: Path) -> dict[str, Decimal]:
    """metrics.json or metrics.csv -> {metric name: value}, only names like "val/loss".

    For a CSV, the last non-empty value of each column (a test run writes one row)."""
    if path.suffix == ".json":
        stored = json.loads(path.read_text())
    else:
        stored = {}
        with open(path, newline="") as file:
            for csv_row in csv.DictReader(file):
                stored.update({name: value for name, value in csv_row.items() if value})
    numbers = {name: to_number(value) for name, value in stored.items() if "/" in name}
    return {name: number for name, number in numbers.items() if number is not None}


def read_result_files(run_folder: Path) -> dict[Path, dict[str, Decimal]]:
    """Run folder -> {result file: its metrics}, for every metrics file one subfolder deep."""
    json_paths = sorted(run_folder.glob("*/metrics.json"))
    csv_paths = sorted(run_folder.glob("*/metrics.csv"))
    result_paths = json_paths + csv_paths
    return {path: read_result_file(path) for path in result_paths}


def is_equal_to_written(stored_value: Decimal, written_text: str) -> bool:
    """True when stored_value rounds to the written number at its last digit."""
    written_value = Decimal(written_text)
    last_digit = Decimal(1).scaleb(written_value.as_tuple().exponent)  # 0.041 -> 0.001
    return abs(stored_value - written_value) <= last_digit / 2


def find_problems(experiments_path: Path) -> list[str]:
    """experiments.md path -> one message per number that differs, and per unrecorded result."""
    rows_by_run_folder = defaultdict(list)  # run folder -> [(line number, row)]
    for line_number, row in enumerate(experiments_path.read_text().splitlines(), start=1):
        run_folder_match = RUN_FOLDER_PATTERN.search(row)
        if row.startswith("|") and run_folder_match is not None:
            rows_by_run_folder[run_folder_match.group(0)].append((line_number, row))

    problems = []
    for run_folder, rows in rows_by_run_folder.items():
        result_files = read_result_files(Path(run_folder))
        if not result_files:
            continue
        written_metric_names = set()
        for line_number, row in rows:
            for metric_name, written_text in METRIC_PATTERN.findall(row):
                stored_values = [
                    metrics[metric_name]
                    for metrics in result_files.values()
                    if metric_name in metrics
                ]
                if not stored_values:
                    continue
                written_metric_names.add(metric_name)
                if not any(is_equal_to_written(value, written_text) for value in stored_values):
                    stored_text = " or ".join(f"{float(value):.6g}" for value in stored_values)
                    problems.append(
                        f"{experiments_path}:{line_number} says {metric_name} {written_text} "
                        f"for {run_folder}, but its result files have {stored_text}"
                    )
        for result_path, metrics in result_files.items():
            if metrics and not written_metric_names & metrics.keys():
                metric_list = ", ".join(sorted(metrics))
                problems.append(
                    f"{result_path} ({metric_list}) is in no row of {experiments_path}: "
                    f"add its key metric to the {run_folder} row"
                )
    return problems


if __name__ == "__main__":
    for problem in find_problems(Path(sys.argv[1])):
        print(problem)
