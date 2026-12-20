# How does serving load change throughput?

## Single-GPU concurrency sweeps

Given one calibration run at a limit of eight sequences, the saturation curve predicts
higher-limit throughput with **1.228×** typical error.
The nearest-limit empirical baseline scores **1.207×**.
These are conditional forecasts for the same setup under backlog.

| Method | Runs | Typical error | Bias | Median absolute % error | Worst |
|---|---:|---:|---:|---:|---:|
| Fixed | 153 | 5.031× | 0.199 | 81.7% | 26.902× |
| Linear | 153 | 2.800× | 2.779 | 124.9% | 39.615× |
| Median gain | 153 | 1.207× | 0.992 | 12.1% | 2.770× |
| Saturation | 153 | 1.228× | 1.026 | 16.0% | 2.939× |

Use [ML.ENERGY v3](../data/mlenergy_v3.json) single-GPU H100 and B200 runs.
Exclude flagged artefacts and ambiguous duplicate cells using the serving audit.
Keep 25 sweeps with a limit of eight and at least one higher limit.
Each sweep fixes checkpoint, task, precision, GPU and parallel layout.
Infer generated tokens/s from average GPU watts divided by GPU joules per
generated token. Rounding and differences in measurement windows can affect this proxy.
Only the eight-sequence anchor uses measurements from the target sweep for prediction.

Assume step time has fixed overhead plus a cost per active sequence.
Use the configured sequence limit b as a proxy for active sequences.
The forecast is rate(8) × (1 + k/8) / (1 + k/b), where k is the limit
at half the asymptotic rate. Hold out the entire checkpoint across tasks and GPUs.
Choose k on other checkpoints by minimising mean absolute log error averaged
equally across training sweeps on a quarter-octave grid from 1 to 4096.
Fitting all sweeps gives k = 76.11 for reuse outside this evaluation.
Fixed repeats the anchor. Linear multiplies by b/8. Median gain transfers the
median rate(b)/rate(8) from other checkpoints at the nearest available log limit.
Scores weight each held-out prediction equally. Related checkpoints may share architecture.

## Eight-GPU server experiment

The [hybrid benchmark](Hybrid%20validation.md) lacks active sequence counts and
matched eight-sequence anchors. We therefore evaluate two available controls separately
from the single-GPU curve. Keep the Phase 1 watts estimate fixed for all methods.

### Generated tokens per second

| Method | Runs | Typical error | Bias | Median absolute % error | Worst |
|---|---:|---:|---:|---:|---:|
| Hybrid | 18 | 1.385× | 1.385 | 40.2% | 1.854× |
| Cap only | 18 | 1.310× | 1.287 | 29.0% | 1.845× |
| Pooled | 18 | 1.278× | 1.096 | 20.7% | 1.643× |
| Mode | 18 | 1.275× | 1.096 | 19.3% | 1.668× |
| Mode + cap | 18 | 1.271× | 1.102 | 21.3% | 1.796× |

### AC joules per generated token

| Method | Runs | Typical error | Bias | Median absolute % error | Worst |
|---|---:|---:|---:|---:|---:|
| Hybrid | 18 | 1.336× | 0.749 | 23.3% | 1.862× |
| Cap only | 18 | 1.281× | 0.807 | 21.6% | 1.862× |
| Pooled | 18 | 1.291× | 0.947 | 27.7% | 1.650× |
| Mode | 18 | 1.291× | 0.947 | 26.7% | 1.683× |
| Mode + cap | 18 | 1.283× | 0.942 | 21.1% | 1.812× |

Mode + cap gives a mean absolute log error reduction of 12.2% against the
original candidate (1.328×). Its bias meets the 0.90 to 1.10
target. It misses the 1.25× error target and meets the 10% reduction target. Compare with cap
only before attributing any improvement to serving mode.

### Typical energy error by held-out GPU family

| Method | Runs | Typical error | Bias | Median absolute % error | Worst |
|---|---:|---:|---:|---:|---:|
| b200 | 6 | 1.159× | 1.133 | 15.2% | 1.365× |
| h100 | 8 | 1.404× | 0.712 | 25.8% | 1.812× |
| h200 | 4 | 1.250× | 1.250 | 24.4% | 1.476× |

Cap only multiplies hybrid throughput by min(1, board cap / assumed normal
board watts), leaving uncapped runs unchanged. This is a sensitivity assumption.
Pooled multiplies hybrid throughput by the geometric mean observed/predicted
rate on other metered GPU families. Mode limits that calibration to the same
Offline or Server scenario. Mode + cap applies the power adjustment before
both calibration and prediction. Calibration refits the hybrid without either
the target or calibration GPU family. H100 includes NVL. The calibrated methods
need additional historical metered runs. Hardware, workload and power limits
are confounded across just three families. Paired scenarios share machines.

Typical error is exp(mean absolute log ratio). Bias is geometric mean predicted
over observed. Worst is the largest symmetric error factor. The [JSON](Load%20validation.json)
includes individual forecasts, group scores and input hashes.

These retrospective experiments cannot estimate the effect of arrival rates or
queueing. Next, meter the [controlled sweep](Serving%20experiment.md) with both
backlogged and time-stamped demand. Keep production unchanged and reserve the
next independent release for prospective testing.

Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_load.py --write`.
Verify with `--check`.
