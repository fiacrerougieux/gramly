# Phase I hardware calibration and publisher transfer

**Keep production unchanged.** A single correction inferred from dense A100
runs cannot reconcile either sparse prediction with the display traces.
Fitting separate GPU corrections on other publishers still leaves large
biases on both workloads.

## Leave one publisher out

Use the Phase H ML.ENERGY GPU replay (300 prompt tokens, sequence cap as
batch, 400 chat output tokens or rounded mean GPQA length). Within each
workload, withhold every checkpoint of one publisher. For each estimator,
multiply predictions by the geometric mean of measured/predicted on other
publishers, either pooled or separately for H100 and B200. Each training
run gets equal weight. The existing hardware multipliers remain in place.
The unchanged column uses no additional fit.

Errors below are median symmetric factors for 75% shared weights. Bias is
geometric predicted/measured after GPU calibration. Gain compares median
error against legacy fitted on the same GPU folds. Negative gain means
legacy was more accurate.

| Task | Held out | Runs | Unchanged | Pooled | GPU | GPU bias | GPU gain |
|---|---|---:|---:|---:|---:|---:|---:|
| gpqa | deepseek-ai | 5 | 2.821 | 2.777 | 2.163 | 0.490 | -66.1% |
| gpqa | openai | 65 | 1.347 | 1.966 | 1.728 | 1.806 | 44.5% |
| gpqa | qwen | 55 | 1.464 | 1.674 | 1.452 | 0.615 | 41.7% |
| lm-arena-chat | deepseek-ai | 11 | 1.709 | 1.682 | 1.118 | 0.808 | 42.5% |
| lm-arena-chat | meta-llama | 29 | 1.536 | 1.922 | 1.439 | 1.452 | 36.9% |
| lm-arena-chat | qwen | 85 | 1.365 | 1.397 | 1.325 | 0.914 | 28.7% |

Only Qwen chat meets both the 10% gain and 0.90 to 1.10 bias targets
when applied per fold. On GPQA, the DeepSeek fold has just five runs.
OpenAI GPQA gets worse relative to unchanged continuous predictions even
though it beats recalibrated legacy. Precision, workload, parallelism and
publisher mix can all affect the fitted factors. Some GPU fits draw on just
one publisher. The 75% choice and existing estimator were already exposed
to this benchmark. Only the new calibration excludes the test publisher.

## External A100 controls

[LLM Power Trace Explorer](https://systems-power-review.github.io/AI-power-trace-explorer/),
systems-power-review, accessed 22 December 2026, [CC BY 4.0](https://github.com/systems-power-review/AI-power-trace-explorer#license).
Use all five dense Qwen3 controls matching the Phase H single A100,
BF16, default KV, closed-loop concurrency 32 protocol. Integrate left-held
display power over every placement of the request window. Divide by
arrivals × 512 and use rounded arrival-weighted prompt means. The factor
is reconstructed GPU J/output token divided by Gramly's dense H100 estimate.

| Control | Binned arrivals | Metadata arrivals | Factor using bins |
|---|---:|---:|---:|
| `kvquant_a100_qwen3-14b_bf16_b32` | 1472 | 1504 | 0.851 to 1.025 |
| `kvquant_a100_qwen3-32b_bf16_b32` | 734 | 736 | 0.848 to 1.010 |
| `kvquant_a100_qwen3-8b_bf16_b32` | 2598 | 2624 | 0.882 to 1.076 |
| `tp_a100_qwen3-14b_tp1_b32` | 1504 | 1504 | 0.929 to 1.003 |
| `wquant_a100_qwen3-14b_bf16_b32` | 1504 | 1504 | 0.926 to 1.001 |

The two consistent 14B controls give **0.927 to 1.002×**.
Including all five and allowing either count for each denominator gives
**0.871 to 1.031×**. Take geometric means of each endpoint within
checkpoint, then across checkpoints. The sensitivity holds prompts and
durations fixed. Neither interval accounts for unknown completion counts,
cache hits, downsampling or actual occupancy.

Apply the two-control range to the three Phase H sparse Qwen3-30B-A3B runs.
The last column gives the multiplier each uncorrected prediction would
need to intersect its reconstructed range. Energy is GPU J/output token.

| Sweep | Method | Reconstructed | Corrected | Required factor |
|---|---|---:|---:|---:|
| kvquant | legacy | 0.241 to 0.312 | 0.156 to 0.168 | 1.436 to 1.857 |
| kvquant | three_quarters | 0.241 to 0.312 | 0.523 to 0.566 | 0.427 to 0.552 |
| tp | legacy | 0.221 to 0.317 | 0.156 to 0.168 | 1.319 to 1.887 |
| tp | three_quarters | 0.221 to 0.317 | 0.523 to 0.566 | 0.392 to 0.561 |
| wquant | legacy | 0.283 to 0.314 | 0.156 to 0.168 | 1.686 to 1.870 |
| wquant | three_quarters | 0.283 to 0.314 | 0.523 to 0.566 | 0.501 to 0.556 |

Even the five-control sensitivity leaves legacy below and continuous
above each sparse range. Dense residuals combine hardware and model error.
These data cannot identify an A100 multiplier specific to sparse inference.
All three sparse runs repeat one publisher and checkpoint already examined
in Phase H. Independent validation remains open.

For the next test, freeze both predictors before collecting synchronized
GPU energy and completed output counts for unseen sparse publishers on
matched devices. Record actual batch, precision, cache hits and parallelism.
Compare the same checkpoint across GPUs before transferring corrections.

## Reproduction

Run `python3 scripts/no_network.py -- python3 scripts/hardware_transfer.py --check`.
Use `--write` to regenerate the report, phase_i.csv (publisher and checkpoint
scores) and phase_i.json (fit provenance, scores and external comparisons).
To rebuild a100_controls.json append `--bundles` followed by the three
public display JSON paths containing the KV, TP and weight sweeps for
Qwen3-8B, 14B and 32B. Record hashes use sorted-key Python JSON. The sparse
input is Phase H trace_windows.json.
