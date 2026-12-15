---
name: clear-naming
description: Clear, descriptive names for variables, functions, files and constants. Use whenever writing or editing code in any language, in every project, including small scripts, examples and tests.
---

# Clear naming

Code is read far more often than written. A reader should understand what a name holds without looking elsewhere.

## Rules

1. **Say what it holds, in full words.** `windows_on_gpu`, `file_size_mb`, `results_folder`, not `x`, `g`, `res`,
   `tmp`, `d`.
2. **Put units in the name** when a number has one: `timeout_seconds`, `size_gb`, `learning_rate`, `speed_mb_per_second`.
3. **Collections are plural, single items singular:** `windows` / `window`, `timings_seconds` / `seconds`.
4. **Booleans read as yes/no questions:** `is_training`, `has_ceiling`, `should_commit`.
5. **Functions are verbs that say what they do:** `write_example_data`, `load_windows`, `compute_channel_stats`.
6. **Constants are UPPER_CASE** and named for their meaning: `VOLUME_PATH`, `CONTEXT_LENGTH`, not `P`, `C1`.
7. **No unexplained abbreviations.** Allowed: widely known ones (`gpu`, `cpu`, `ram`, `url`, `id`, `config`) and
   the standard short names of a library (`np`, `torch`, `pd`). Loop counters `i`, `j` only in short, obvious loops.
8. **Maths may use the paper's symbols** (`mu`, `sigma`, `alpha`) when the code implements that formula; say so in
   a comment once.
9. **Same thing, same name** across files and functions. Do not call it `windows` in one place and `data` in another.
10. **Names match reality.** If a value changes meaning (e.g. scaled vs raw), the name changes too:
    `scaled_target`, not `target`.

## Scope

- Apply the rules to every line you write or change.
- Do not rename names in code you are not otherwise changing (keep edits surgical); suggest renames instead.
- Before finishing, scan the new code once for single letters, vague words (`data`, `info`, `stuff`, `val`, `obj`)
  and numbers without units, and fix them.

## Example

```python
# unclear
t = time.time(); g = x.to("cuda"); torch.cuda.synchronize(); r["a"] = s / (time.time() - t)

# clear
start_time = time.perf_counter()
windows_on_gpu = windows_in_ram.to("cuda")
torch.cuda.synchronize()
speed_mb_per_second["ram_to_gpu"] = file_size_mb / (time.perf_counter() - start_time)
```
