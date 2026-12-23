---
name: efficiency-review
description: Review training and model code for GPU efficiency and say which fixes are worth it - does the dataloader keep up (num_workers, pin_memory, work in __getitem__), are there hidden CPU<->GPU copies and syncs (.item(), .cpu(), tensors made on the CPU every step), does attention run on a fast kernel (flash / scaled_dot_product_attention), do precision and shapes use the hardware. Use whenever a run is slow, GPU utilisation or MFU is low, before a long or expensive run, when adding a new model or datamodule, or when the researcher asks whether code is efficient, even if they don't say "efficiency". Keeps the code readable and never runs anything without approval.
last_validated: 2026-12-23
sources: .claude/skills/efficiency-review/scan_suspects.sh, src/callbacks/timing.py, src/callbacks/throughput.py, src/callbacks/flops_params.py, src/data/synthetic.py, configs/base.yaml
---

# Efficiency review

Find what makes training slower than it needs to be, estimate what each fix would gain, and
recommend only the fixes that are worth their cost. Many are not: a fix that saves 3% of a
10-minute run but makes the model code harder to follow is a bad trade. The output is a ranked
report; nothing is changed until the researcher picks.

## 1. Measure before reading code

The callbacks in `configs/base.yaml` already log what is needed, so start from an existing run
(`runs/<run_name>/version_N/metrics.csv` or W&B). Measuring first stops the review from
polishing code that is not the bottleneck.

| metric | callback | reading it |
|---|---|---|
| `time/data_frac` | `TimingCallback` | share of a step spent waiting for the next batch. Above about 0.1 (rule of thumb) the dataloader is the bottleneck: fix that before anything in the model. |
| `time/forward_s`, `time/backward_s` | `TimingCallback` | where the rest of the step goes. |
| `perf/samples_per_sec`, `perf/gpu_mem_gb` | `ThroughputCallback` | the number to compare before and after a fix; spare memory means the batch could grow. |
| `perf/mfu` | `ThroughputCallback` | achieved over peak FLOPs; only logged when `peak_flops_per_sec` is set. Small models stay low whatever you do, so compare with a similar model, not with 100%. |
| `flops_profile.txt` (run folder) | `FlopsParamsCallback` | which modules hold the FLOPs, so you know where a faster kernel can matter. |

No run to read? Propose a short profiling run (what, where, how long, cost, estimates labelled)
and wait for the yes: profiling is a compute run (`CLAUDE.md`).

## 2. Read the code

Run the scanner for a first list of suspects; it only greps, so it costs nothing:

```bash
bash .claude/skills/efficiency-review/scan_suspects.sh            # src/
bash .claude/skills/efficiency-review/scan_suspects.sh src/model  # one folder
```

A hit is a place to look, not a finding: `.item()` in an eval script that runs once is fine,
the same call in `training_step` stalls every step. Then read the hot path yourself:
`training_step`, the model's `forward`, the datamodule's `__getitem__` and collate.

**Data loading.** The GPU idles whenever the next batch is not ready.
- `num_workers` > 0 on a GPU machine (start near the CPU cores per GPU and measure),
  `persistent_workers=True` so workers are not restarted every epoch, `pin_memory=True` so the
  copy to the GPU can overlap with compute.
- Heavy work in `__getitem__` (parsing files, resampling, computing normalisation statistics)
  is repeated every epoch; do it once in `setup` or offline.
- Many small files or slow storage: pack them into one array file, or load into RAM when it fits.

**CPU <-> GPU copies and syncs.** The GPU runs ahead of Python through a queue; anything that
needs a GPU value on the CPU empties that queue and the GPU waits while Python catches up.
- `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `float(tensor)`, `print(tensor)`, or
  `if tensor > 0:` inside the step.
- Tensors made on the CPU inside the step (`torch.arange(n)`, `torch.tensor([...])` without
  `device=`) and then moved: make them on the right device, or register a constant once as a
  buffer.
- Python loops over the batch, time steps or channels where one tensor operation would do the
  same; each iteration launches small kernels.
- Logging every step with `sync_dist=True` on several GPUs adds a sync per logged value.
- To find syncs empirically: `torch.cuda.set_sync_debug_mode("warn")` in a short approved run
  warns at every syncing call, or use the PyTorch profiler.

**Attention.**
- `F.scaled_dot_product_attention` instead of `softmax(q @ k.transpose(-2, -1)) @ v`; the
  manual version builds the full [batch, heads, tokens, tokens] matrix in memory.
- Flash attention needs bf16 or fp16 inputs and a supported head size, and an explicit
  `attn_mask` usually forces a slower kernel (`is_causal=True` does not). Check it instead of
  assuming: inside `with sdpa_kernel(SDPBackend.FLASH_ATTENTION):` (from `torch.nn.attention`)
  the call raises if flash cannot run on these inputs.

**Precision and shapes.**
- bf16-mixed is the base default; look for ops cast to float32 without a reason in a comment.
- `torch.set_float32_matmul_precision("high")` where float32 matmuls remain.
- Attention head size (hidden size / heads) a multiple of 32, the rule in `CLAUDE.md`: flash
  needs a multiple of 8. Changing it means retraining, so flag it for the next model rather than
  as a fix.
- Hidden and batch sizes that are multiples of 8 use the tensor cores better (rule of thumb;
  measure before reshaping a model around it).
- `.repeat`, `.clone`, `.contiguous` copy memory; `.expand` or a view is enough when the result
  is only read.

**Evaluation.** `torch.inference_mode()` (or `no_grad`) in eval scripts, and validation no more
often or on no more data than the question needs.

## 3. Decide what is worth fixing

For each finding estimate the gain (share of step time, or minutes per run), label it as an
estimate and say how to measure it, and weigh it against the cost in code and readability.
Fix when the run is long or repeated and the gain is a clear share of the step. Skip when
another part dominates the step (fix that first), or when the gain is a few percent and the
code gets harder to read. "Measure first" is a valid verdict when the gain cannot be estimated
from the code.

## 4. When a fix is made

- Keep it readable (`readable-code`): put the trick in a named helper with a one-line why, so
  the hot path still reads as what it computes.
- An efficiency fix must not change results. The reference-loss and resume tests still pass
  (running them needs approval); if numerics change, it is a model change and goes to the
  researcher as one.
- Show the before and after (`time/data_frac`, `perf/samples_per_sec`) from approved runs.

## 5. Report

```markdown
## Efficiency review: <what was reviewed>
Measured: <run folder; data_frac, samples/sec, MFU, or "no run yet">

| # | where | finding | expected gain (estimate) | cost | verdict |
|---|---|---|---|---|---|
| 1 | src/data/era5.py:42 | statistics recomputed in __getitem__ | data_frac 0.4 -> ~0.05 | 6 lines | fix |
| 2 | src/model/net.py:88 | manual attention, [B, H, T, T] in memory | ~1.5x forward at T = 1024 | swap 3 lines | fix, check flash runs |
| 3 | src/eval/evaluate.py:30 | .item() per batch | none: runs once | - | skip |

Not checked: <what you could not see, e.g. multi-GPU behaviour>
```
