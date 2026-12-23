---
name: readable-code
description: Write code a person can follow line by line - names by meaning, shape and unit comments where a value is made, short end-of-line comments, named helpers for index tricks, worked numbers in docstrings. Use whenever writing or editing code in any language, together with clear-naming (names) and karpathy-guidelines (scope).
---

# Readable code

A reader should follow each line without running it or looking elsewhere. Clearer is not always
shorter, but keep it as short as it can be while staying clear. Names follow `clear-naming`; this
skill is about the lines and comments around them.

## Lines

1. **Name a value by what it means, not by how it was computed.**
   `tokens = position + now + cycle`, not `shared + last_patch + copied`.
2. **One name per meaning.** Do not reuse a variable for a second thing:
   `scratch_input` and `answer_input`, not `inputs` twice.
3. **Put index tricks behind a named helper.** `_same_every_step(gate_features, horizon_length)`,
   not `gate_features[:, None].expand(-1, horizon_length, -1, -1)`. The helper's docstring gives
   the shape in -> out, once.
4. **A function body is a few named steps**, and the last line says what comes out.
5. **Fewer moving parts.** No optional, default or assert for a value that always exists; build
   the result in one place; a plain `if` instead of a nested function used once.
6. **Group long setup by role** with one-line section comments (`# Quantile lane.`).

## Comments

7. **Shape or unit on the line that makes the value**:
   `tokens = ...  # [batch, horizon_patches, targets, d_model]`, `delay = ...  # seconds`.
8. **A few words at the end of a line** for what a value means:
   `# how far ahead`, `# 0 where the fit failed`, `# rows = batch * paths`, `# 1/64 ... 1`.
9. **Why, only when it is surprising**: `# Detached: the path loss never trains the quantile lane.`
10. **Cut comments that repeat the code**; a comment is one line unless the why needs more.
11. **Name the source** when code follows a paper or other code: "answer is TRM's `y`".

## Docstrings

12. Every function: what it does, what goes in and comes out (shapes, units). One to three lines
    for simple functions.
13. **A worked example with real numbers** when the logic is subtle (an index mapping, a formula,
    an edge case):
    `Example: levels 8.0 / 10.0 / 12.0, baseline 12.0, weight 0.3: every level moves 0.6, giving
    8.6 / 10.6 / 12.6; the spread stays 4.0.`

## Scope

- Apply to every line you write or change. In code you are not otherwise changing, suggest
  instead of rewriting (surgical changes).
- A readability change must not change outputs. Say "outputs unchanged" only after the tests
  showed it (compute approval rules still apply to running them).
- Before finishing, scan once for: an unnamed index trick, an array without its shape, a reused
  name, a comment that repeats the code.

## Example

```python
# before
shared = self.forecast_token_embedding + self.horizon_position_embedding[:horizon_patches]
shared = shared[:, None]
last_patch = self.last_patch_projection(last_history_patch)[:, None]
copied = self.seasonal_copy_network(copy_features.to(last_patch.dtype))
# Broadcast to [batch, horizon_patches, targets, d_model], then patch by patch into tokens.
return (shared + last_patch + copied).reshape(batch, horizon_patches * targets, -1)

# after
# "Forecast token, horizon patch h"; the same for every target. [horizon_patches, 1, d_model]
position = self.forecast_token_embedding + self.horizon_position_embedding[:horizon_patches]
position = position[:, None]
# Where the target is now; the same for every horizon patch. [batch, 1, targets, d_model]
now = self.last_patch_projection(last_history_patch)[:, None]
# What its cycle says comes next. [batch, horizon_patches, targets, d_model]
cycle = self.seasonal_copy_network(copy_features.to(now.dtype))
tokens = position + now + cycle  # [batch, horizon_patches, targets, d_model]
return tokens.flatten(1, 2)  # patch by patch
```
