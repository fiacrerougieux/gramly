# Phase F closed-model GPU thresholds

Keep the production fallback pending independent validation. Continuous estimates remove a
rounding effect. Replacing the rounded count with fractional capacity worsens median
GPU error and underprediction. E256 improves pooled error and bias but worsens the
Meta median. Qwen supplies most runs. E512 has the lowest full-sample median and
underpredicts on aggregate. Neither result validates a proprietary architecture or
whole-server accuracy.

## Measured GPU energy per output token

Phase A ML.ENERGY v3 mask, sparse models only, H100 and B200 chat runs without flagged
artefacts. Use the same 300 input and 400 output token proxy, recorded precision, maximum
sequences as batch and hardware multiplier as the Phase A legacy control. Hide expert
routing and device count, retain known sizes. No new fitting. Runs share models and
publishers, and existing calibration can overlap this retrospective sample.

Median is the median of max(predicted/measured, measured/predicted). Bias is the
geometric mean predicted/measured. Wins count strictly lower errors than legacy on
paired rows. Compare aggregate medians only for methods covering the full sample.

| Method | Publisher | Runs | Median | Bias | Wins |
|---|---|---:|---:|---:|---:|
| legacy | all | 125/125 | 1.720× | 0.616× | 0 |
| legacy | deepseek-ai | 11/11 | 1.720× | 0.785× | 0 |
| legacy | meta-llama | 29/29 | 1.613× | 0.932× | 0 |
| legacy | qwen | 85/85 | 1.883× | 0.518× | 0 |
| capacity | all | 125/125 | 1.782× | 0.535× | 28 |
| capacity | deepseek-ai | 11/11 | 1.782× | 0.501× | 3 |
| capacity | meta-llama | 29/29 | 1.502× | 0.753× | 14 |
| capacity | qwen | 85/85 | 1.901× | 0.480× | 11 |
| E64 | all | 20/125 | 2.082× | 2.102× | 5 |
| E64 | meta-llama | 20/29 | 2.082× | 2.102× | 5 |
| E128 | all | 105/125 | 1.459× | 1.232× | 68 |
| E128 | meta-llama | 20/29 | 1.787× | 1.809× | 6 |
| E128 | qwen | 85/85 | 1.328× | 1.126× | 62 |
| E256 | all | 125/125 | 1.429× | 1.016× | 83 |
| E256 | deepseek-ai | 11/11 | 1.452× | 0.674× | 8 |
| E256 | meta-llama | 29/29 | 1.687× | 1.698× | 9 |
| E256 | qwen | 85/85 | 1.367× | 0.900× | 66 |
| E512 | all | 125/125 | 1.417× | 0.802× | 94 |
| E512 | deepseek-ai | 11/11 | 1.660× | 0.542× | 4 |
| E512 | meta-llama | 29/29 | 1.355× | 1.322× | 19 |
| E512 | qwen | 85/85 | 1.357× | 0.711× | 71 |

## Server Wh immediately across each boundary

At 80B active, vary total parameters from 400B to 8000B. Probe ±0.00001% around each
power-of-two capacity limit. All server scenarios use the H100 energy kernel with
500 input and 500 output tokens, seven assumed generation seconds and batch 64 unless
specified. Excludes fleet adjustments, PUE and embodied impacts. The same threshold
can correspond to different device counts at different precisions.

| Bits | Total B | GPUs | Legacy ratio | Capacity ratio | E256 ratio | E512 ratio |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 533.33 | 8 to 16 | 1.940 | 1.000000 | 1.000000 | 1.000000 |
| 8 | 1066.67 | 16 to 32 | 1.969 | 1.000000 | 1.000000 | 1.000000 |
| 8 | 2133.33 | 32 to 64 | 1.984 | 1.000000 | 1.000000 | 1.000000 |
| 8 | 4266.67 | 64 to 128 | 1.992 | 1.000000 | infeasible | 1.000000 |
| 16 | 533.33 | 16 to 32 | 1.949 | 1.000000 | 1.000000 | 1.000000 |
| 16 | 1066.67 | 32 to 64 | 1.974 | 1.000000 | 1.000000 | 1.000000 |
| 16 | 2133.33 | 64 to 128 | 1.987 | 1.000000 | 1.000000 | 1.000000 |
| 16 | 4266.67 | 128 to 256 | 1.993 | 1.000000 | infeasible | 1.000000 |

Capacity replaces rounded GPU count in base decode and host time with continuous
weight memory divided by 80 GB (1.2 overhead, minimum one GPU). Prefill and KV remain
unchanged. This isolates rounding and can understate actual provisioning. E methods
use the calibrated routed branch with top-8 and the indicated number of experts.
They change both decode and server conversion. They require active/total ≥ 8/E
to avoid negative shared weights. Missing entries are infeasible. E256 excludes gpt-6-sol high, gpt-terra high, gpt-sol-5 high, gemini-3-flash low, grok-4.7 low, grok-4.5 low.

## Closed tier midpoints at 8 bits

These are assumed sizes. The ratios compare server Wh against legacy within each row.
No proprietary measurement establishes the sign of the error.

| Tier | Total / active B | Legacy Wh | Capacity / legacy | E256 / legacy |
|---|---:|---:|---:|---:|
| flagship | 1800 / 70 | 1.9135 | 0.846 | 1.234 |
| mid | 700 / 35 | 0.7459 | 0.665 | 1.298 |
| small | 100 / 8 | 0.0751 | 0.767 | 2.095 |
| unknown | 700 / 35 | 0.7459 | 0.665 | 1.298 |
| codex-auto-review | 200 / 12 | 0.1538 | 0.763 | 1.883 |
| gpt-astra | 4500 / 150 | 11.5376 | 0.529 | 0.498 |
| gpt-6-sol | 1200 / 45 | 1.5983 | 0.569 | 0.980 |
| gpt-luna | 200 / 12 | 0.1538 | 0.763 | 1.883 |
| gpt-5.4-mini | 150 / 10 | 0.1494 | 0.581 | 1.495 |
| gpt-terra | 1000 / 35 | 0.7459 | 0.939 | 1.730 |
| gpt-sol-5 | 2000 / 70 | 1.9135 | 0.938 | 1.346 |
| gpt-5.2 | 1500 / 70 | 1.9135 | 0.708 | 1.066 |
| claude-fable | 3500 / 150 | 5.7942 | 0.822 | 0.807 |
| claude-opus-5.5 | 1600 / 80 | 2.0397 | 0.754 | 1.083 |
| claude-opus-5 | 1600 / 100 | 2.2919 | 0.754 | 1.017 |
| claude-sonnet-5 | 700 / 50 | 0.8425 | 0.666 | 1.258 |
| claude-haiku | 150 / 12 | 0.1538 | 0.584 | 1.534 |
| gemini-4-neon | 2000 / 100 | 2.2919 | 0.939 | 1.204 |
| gemini-3-pro | 2000 / 90 | 2.1658 | 0.938 | 1.246 |
| gemini-3-flash | 900 / 30 | 0.7137 | 0.848 | 1.615 |
| grok-4.7 | 2100 / 105 | 2.3549 | 0.985 | 1.230 |
| grok-4.5 | 1500 / 75 | 1.9766 | 0.708 | 1.048 |

Rebuild with `python3 scripts/no_network.py -- python3 scripts/closed_sizing.py --write`.
See the [sizing investigation](../research_notes/Closed%20model%20sizing/closed_model_sizing_investigation.md)
and [scenario CSV](../research_notes/Closed%20model%20sizing/phase_f.csv) for low, mid and high
pairs at batches 8, 64 and 256 with 8 and 16 bits. Next collect matched deployment,
routing, occupancy, GPU and AC readings on unseen workloads on both sides of the limits.
