#!/usr/bin/env bash
# Lists lines in the code that often slow training down, grouped by kind, as file:line. A hit is
# a place to look, not a finding: the same call is harmless in a script that runs once and costly
# in training_step. Read-only; greps only.
#
#   bash .claude/skills/efficiency-review/scan_suspects.sh [folder ...]   # default: src
set -uo pipefail

ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$ROOT" || exit 0
folders=("${@:-src}")

# Prints the heading and the matching lines of one kind; prints nothing when there is no hit.
report() {
  local heading="$1" pattern="$2" exclude="${3:-^$}"
  local hits
  hits="$(grep -rnE --include='*.py' "$pattern" "${folders[@]}" 2>/dev/null | grep -vE "$exclude")"
  [ -n "$hits" ] || return 0
  echo "== $heading"
  echo "$hits"
  echo
}

report "GPU -> CPU syncs (costly inside a training or forward step)" \
  '\.item\(\)|\.cpu\(\)|\.numpy\(\)|\.tolist\(\)|print\('
report "Tensors made without device= (made on the CPU, then copied?)" \
  'torch\.(tensor|arange|zeros|ones|empty|full|randn|rand|linspace|eye)\(' 'device|_like\('
report "Moves to a device (every step, or once?)" \
  '\.to\((self\.)?device|\.cuda\(\)'
report "Manual attention (scaled_dot_product_attention builds no [tokens, tokens] matrix)" \
  'softmax\(.*@|@ *[a-z_]+\.transpose\(-2, *-1\)|matmul\(.*transpose\(-2'
report "Attention calls (an attn_mask usually rules out flash: check with sdpa_kernel)" \
  'scaled_dot_product_attention\(|attn_mask='
report "Copies (.expand or a view is enough when only read)" \
  '\.repeat\(|\.clone\(\)|\.contiguous\(\)'
report "Python loops over a tensor dimension (one tensor op instead?)" \
  'for .+ in range\(.*(\.shape|\.size\(|len\()'
report "DataLoader settings (num_workers > 0, pin_memory, persistent_workers on GPU)" \
  'DataLoader\(|num_workers|pin_memory|persistent_workers'
report "Syncs across GPUs per logged value" \
  'sync_dist=True'
report "Float32 forced (bf16-mixed is the default; is there a reason?)" \
  '\.float\(\)|torch\.float32|dtype=torch\.float64|\.double\(\)'
exit 0
