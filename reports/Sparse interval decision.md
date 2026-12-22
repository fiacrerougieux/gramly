# Phase K. Sparse fallback and uncertainty decision

**Retain the existing fallback for unknown routing. Do not publish these
intervals as calibrated bounds.** Continuous has the lowest average log
interval score and improves pooled point estimates. Its intervals miss
four of five DeepSeek GPQA observations. The small sample makes the failure
rate uncertain. There is no independent evidence of reliable transfer.

## Point estimates

Repeat the Phase H GPU replay on 250 sparse ML.ENERGY runs with its original
inputs (sequence cap, 300 uncached prompt tokens, 400 chat output tokens or
rounded GPQA mean, recorded sizes, precision and GPU family). The blend is
the equal-weight geometric mean of legacy and 75% continuous predictions.
It needs no publisher label. Phase J's recorded occupancy and known routing
are excluded. Error is median symmetric factor, bias geometric
predicted/measured and gain relative reduction in median error.

| Workload | Method | Runs | Median error | Bias | Gain vs legacy |
|---|---|---:|---:|---:|---:|
| gpqa | legacy | 125 | 2.212× | 0.587× | 0.0% |
| gpqa | continuous | 125 | 1.413× | 0.947× | 36.1% |
| gpqa | blend | 125 | 1.658× | 0.746× | 25.1% |
| lm-arena-chat | legacy | 125 | 1.720× | 0.616× | 0.0% |
| lm-arena-chat | continuous | 125 | 1.428× | 0.932× | 17.0% |
| lm-arena-chat | blend | 125 | 1.459× | 0.757× | 15.2% |

Apply the Phase G accuracy (at least 10% gain), bias (0.90 to 1.10),
family (no publisher or checkpoint regression) and robustness (accuracy
and bias after each omission) screens. Each must hold on both tasks.

| Method | Accuracy | Bias | Families | Robustness | Independent |
|---|---|---|---|---|---|
| continuous | Pass | Pass | Fail | Fail | Unverified |
| blend | Pass | Fail | Fail | Fail | Unverified |

Phase H verified scenario coverage and continuity for continuous. The blend
fails the point screens and inherits legacy jumps, so it did not advance
to scenario testing. Retention is a decision under uncertainty. Legacy
also has substantial bias.

## Exploratory 90% prediction intervals

Within each workload, hold out all runs from one publisher. On the two
remaining publishers, give each publisher half the weight and divide it
equally among its runs. Take the smallest factor F covering at least 90%
of that weight by symmetric error. Test [prediction/F, prediction × F]
on the withheld publisher. Width is upper divided by lower, or F².
This procedure excludes the publisher from radius fitting only. The
estimator and 75% assumption have already seen the benchmark.

| Method | Covered | Run coverage | Mean fold coverage | Median width | Mean log interval score |
|---|---:|---:|---:|---:|---:|
| legacy | 204/250 | 81.6% | 88.3% | 22.15× | 4.324 |
| continuous | 234/250 | 93.6% | 78.6% | 6.73× | 2.768 |
| blend | 214/250 | 85.6% | 85.7% | 10.19× | 2.968 |

Each fold receives equal weight for mean coverage, median width and mean
score. Lower scores reward narrower intervals and penalise misses. Each
run scores 2 ln F + 20 max(0, ln(error/F)), using its symmetric factor
error. Runs repeat checkpoints. These descriptive rates carry no guarantee
for a new publisher or closed API.

### Continuous intervals by held-out publisher

| Task | Held out | Covered | Coverage | Factor F | Width |
|---|---|---:|---:|---:|---:|
| gpqa | deepseek-ai | 1/5 | 20.0% | 2.31× | 5.33× |
| gpqa | openai | 65/65 | 100.0% | 2.90× | 8.43× |
| gpqa | qwen | 51/55 | 92.7% | 2.88× | 8.27× |
| lm-arena-chat | deepseek-ai | 7/11 | 63.6% | 2.03× | 4.13× |
| lm-arena-chat | meta-llama | 29/29 | 100.0% | 2.62× | 6.85× |
| lm-arena-chat | qwen | 81/85 | 95.3% | 2.57× | 6.61× |

## Stopping decision

Close this benchmark iteration. Keep the current production estimates
and uncertainty descriptions. Reopen with new, independently collected
sparse measurements spanning unseen publishers, matched hardware and
parallelism, synchronized energy windows and completed token counts.
Freeze predictors and interval rules before scoring. The Phase I A100
alignment ranges are unsuitable as exact test labels. These conclusions
concern GPU energy alone, with no validation of server or carbon bounds.

See phase_k.csv for all interval folds and phase_k.json for folds, point
scores and decisions in research_notes/Closed model sizing. Verify with
`python3 scripts/no_network.py -- python3 scripts/sparse_decision.py --check`.
Use `--write` to regenerate.
