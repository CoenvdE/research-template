#!/usr/bin/env bash
# Lists where docs/experiments.md, docs/TODO.md, docs/conclusions.md and docs/DATASETS.md are
# behind the run folders (runs/) and the dataset configs (configs/data/). Read-only.
#
#   bash .claude/skills/update-experiment-notes/check_notes.sh           # report, also when clean
#   bash .claude/skills/update-experiment-notes/check_notes.sh --quiet   # silent when clean (hook)
#
# Sees only run folders on this machine: runs on Modal or Slurm count once their folder is synced.
# Never fails: any error exits 0, so the SessionStart hook cannot block a session.
set -uo pipefail

ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$ROOT" || exit 0
quiet=0
[ "${1:-}" = "--quiet" ] && quiet=1

EXPERIMENTS=docs/experiments.md
TODO=docs/TODO.md
CONCLUSIONS=docs/conclusions.md
DATASETS=docs/DATASETS.md
findings=()
newest_finished_date=""

# 1. Run folders: finished without a row, or stuck in "running" / "time_limit".
for status_file in runs/*/version_*/training_status.txt; do
  [ -f "$status_file" ] || continue
  run_folder="${status_file%/training_status.txt}"
  status="$(tr -d '[:space:]' < "$status_file")"
  status_date="$(date -r "$status_file" +%F)"
  case "$status" in
    finished)
      [[ "$status_date" > "$newest_finished_date" ]] && newest_finished_date="$status_date"
      grep -qF "$run_folder" "$EXPERIMENTS" 2>/dev/null ||
        findings+=("finished run $run_folder ($status_date) has no row in $EXPERIMENTS")
      ;;
    running | time_limit)
      # Nothing in the folder changed for a day: crashed, or the continuation never started.
      if [ -z "$(find "$run_folder" -type f -mtime -1 -print -quit 2>/dev/null)" ]; then
        findings+=("run $run_folder says '$status' but nothing changed since $status_date: crashed or not continued?")
      fi
      ;;
  esac
done

# 2. Planned runs in TODO whose experiment config already has a finished run.
while IFS= read -r todo_row; do
  run_id="$(printf '%s' "$todo_row" | grep -oE 'E[0-9]+' | head -1)"
  experiment_config="$(printf '%s' "$todo_row" | grep -oE 'experiment/[A-Za-z0-9_.-]+\.yaml' | head -1)"
  [ -n "$experiment_config" ] && [ -f "configs/$experiment_config" ] || continue
  run_name="$(grep -m1 -E '^run_name:' "configs/$experiment_config" | sed -E 's/^run_name:[[:space:]]*//; s/[[:space:]]*#.*$//')"
  [ -n "$run_name" ] || continue
  if grep -lqx 'finished' runs/"$run_name"/version_*/training_status.txt 2>/dev/null; then
    findings+=("$TODO lists $run_id ($experiment_config) as planned, but runs/$run_name has a finished run")
  fi
done < <(grep -E '^\|[[:space:]]*E[0-9]+' "$TODO" 2>/dev/null)

# 3. Every dataset config has a DATASETS.md entry and an experiments.md section.
for data_config in configs/data/*.yaml; do
  [ -f "$data_config" ] || continue
  dataset="$(basename "$data_config" .yaml)"
  grep -qE "^## $dataset([[:space:]]|$)" "$DATASETS" 2>/dev/null ||
    findings+=("dataset '$dataset' ($data_config) has no '## $dataset' entry in $DATASETS")
  grep -qE "^## $dataset[[:space:]]*$" "$EXPERIMENTS" 2>/dev/null ||
    findings+=("dataset '$dataset' has no '## $dataset' section in $EXPERIMENTS")
done

# 4. Runs finished after the newest conclusion: was anything learned or decided?
newest_conclusion_date="$(grep -m1 -oE '^[0-9]{4}-[0-9]{2}-[0-9]{2}' "$CONCLUSIONS" 2>/dev/null)"
if [ -n "$newest_finished_date" ] && [[ "$newest_finished_date" > "${newest_conclusion_date:-0}" ]]; then
  findings+=("runs finished up to $newest_finished_date, newest entry in $CONCLUSIONS is ${newest_conclusion_date:-missing}")
fi

# 5. Numbers in experiments.md equal the run's result files (eval/, test/, other evaluation
#    subfolders), and every result file appears in a row (rules and limits: check_numbers.py).
if command -v python3 >/dev/null 2>&1 && [ -f "$EXPERIMENTS" ]; then
  numbers_script="$(dirname "${BASH_SOURCE[0]}")/check_numbers.py"
  while IFS= read -r mismatch; do
    [ -n "$mismatch" ] && findings+=("$mismatch")
  done < <(python3 "$numbers_script" "$EXPERIMENTS" 2>/dev/null)
fi

if [ ${#findings[@]} -eq 0 ]; then
  [ "$quiet" -eq 1 ] || echo "Research notes are up to date with runs/ and configs/data/."
  exit 0
fi
echo "Research notes are behind (${#findings[@]}); update them with the update-experiment-notes skill:"
for finding in "${findings[@]}"; do
  echo "• $finding"
done
exit 0
