# Does the frozen load curve transfer to Kestrel?

**Keep the simpler empirical comparison.** The frozen curve improved on a fixed throughput prediction in all 54 series. Transferring the throughput change measured on the other workload was more accurate in 47 of 54 series and had lower component energy error in every series. Both approaches require measurements on this hardware.

Run the commands below to generate the comparison chart in `benchmark.png`.

## What this experiment establishes

This is a retrospective transfer test on the [DOE/NLR/ALLIANCE Kestrel dataset](https://data.nlr.gov/submissions/312), DOI 10.7799/3025227, [Vercellino et al.](https://doi.org/10.1016/j.adapen.2026.100320). The data and descriptive results were inspected before choosing this protocol. No coefficients were fitted on Kestrel. [Input checks and instrumentation](measurements.md) cover the two missing results, telemetry gaps, timing and licences.

The [Phase 2 study](../../reports/Load%20validation.md) had two distinct experiments.

- The eight-GPU model uses MLPerf workload specifications, board power caps and Offline/Server mode. Kestrel used four H100s, BF16 Llama 3.1 70B Instruct and CPU/GPU sensors. Neither the checkpoint configuration nor whole-server AC is available to score that model here. A constant mode multiplier and fixed cap cancel in within-series ratios. Fixed throughput therefore represents a flat response to demand, without supplying a score for the actual cap-only model.
- The single-GPU curve was calibrated under backlog with a configured sequence limit of eight as the anchor. Kestrel varies arrivals, with no matching sequence-limit sweep. This study reuses [rate_at_limit](../../scripts/load_candidate.py) and the published knee of 76.109255. Substituting sampled peak running requests and changing the calibration point makes this a test of transfer under a proxy. A peak is neither the configured limit nor an average count across decode steps.

## Comparisons

Group by workload, output limit, seed and repetition. Use the 10 requests/s run for each of 54 series as the only calibration window from that series. Score all 970 higher-rate windows, including both incomplete series where data exist. For each prediction, use only the opposite workload's series with the same requested output limit and both rates present (eight or nine pairs). Each workload in turn supplies calibration data for the other. No target-window measurements enter the primary predictions.

| Throughput method | Throughput error | Bias | Component J/output error | Bias |
|---|---:|---:|---:|---:|
| Fixed at calibration | 3.485× | 0.287 | 2.499× | 2.499 |
| Linear in offered requests/s | 4.874× | 4.874 | 1.289× | 0.789 |
| Linear in estimated peak running requests | 3.613× | 3.613 | 1.295× | 0.778 |
| Frozen saturation | 1.523× | 0.657 | 1.432× | 1.432 |
| Empirical gain | **1.172×** | 1.001 | **1.160×** | 1.154 |

For linear concurrency and saturation take the median peak running count on the opposite workload at each of the two rates. The frozen throughput multiplier is (1 + knee / calibration peak) / (1 + knee / target peak). Empirical gain uses the median of the other workload's paired throughput ratios. Apply each multiplier to the measured calibration tokens/s. The empirical method requires historical throughput at the requested rate, so extrapolation beyond the donor sweep remains untested.

**Why the curve misses.** Even as target concurrency approaches infinity, the frozen multiplier cannot exceed 1 + knee / calibration peak. In 804 of 970 windows the measured gain exceeded this ceiling. The calibration proxy alone constrains the result. Substituting the scored run's own observed peak and its corresponding calibration peak as a diagnostic gave 1.529× throughput error. This result does not isolate whether the failure comes from the proxy, the different serving regime or the original curve.

**Energy accounting.** Every method uses the same calibration values for mean CPU plus GPU watts P, generated token count N and extra seconds D outside the benchmark. Given a throughput prediction T, predicted component joules per generated token are P × (1/T + D/N). This is a common accounting assumption introduced for this comparison. The measured value integrates components across the full wrapper interval. At high demand the overhead term is substantial. Implausibly large throughput predictions can still score fairly well on energy. None of these numbers tests the server AC target.

Typical error is exp(mean absolute log prediction/measurement). Bias is the geometric mean prediction/measurement. Each target run gets equal weight. Series wins compare mean absolute log errors within each series. The same machine, related prompts, ordered sweeps and shared donor data preclude treating 970 rows as independent experiments.

## Sensitivity and decision

| Calibration or proxy | Targets | Frozen throughput error | Empirical throughput error |
|---|---:|---:|---:|
| 10 requests/s, peak in-flight requests | 970 | 1.731× | 1.172× |
| 20 requests/s, peak running | 916 | 1.266× | 1.181× |
| 100 requests/s, peak running | 486 | 1.058× | 1.027× |

Higher calibration rates leave progressively easier high-load targets. Compare methods within each row. At 100 requests/s even fixed throughput achieves 1.080×. The empirical method's pooled throughput bias hides opposite errors on code (0.854) and conversation (1.172). Its component energy bias of 1.154 also warrants caution.

Keep production unchanged. Retain the empirical approach as a benchmark where a comparable sweep exists. For direct validation, freeze the cap-only and mode-plus-cap predictions on a supported metered system before collection. Include a backlogged limit-eight calibration and a controlled sequence-limit sweep separately if testing the original saturation curve. Keep the second machine sealed for replication.

## Reproduce the comparison

Use a private working directory outside the checkout. These optional research scripts use pandas 2.3.3, NumPy 1.26.4 and matplotlib 3.10.8 with Python 3.11. Leave Python assertions enabled. The scripts overwrite their CSV and chart outputs in the working directory. No downloads are performed by the scripts.

From the checkout root set STUDY as below. Set DATA to the absolute path of your external working directory. Save [Kestrel v2](https://data.nlr.gov/system/files/312/1775845072-dataset.zip) there as `kestrel.zip` and keep the [full DOE/NLR/ALLIANCE notice](https://data.nlr.gov/node/312/license) with the archive. For the optional GPU comparison save the [WattGPU ZIP](https://codeload.github.com/maufadel/wattgpu/zip/4e010359c167ac8c65b55aabd1aafbf765ae5d91) as `wattgpu.zip` and [Open Telco](https://huggingface.co/datasets/emolero/open-telco-energy-logs/resolve/ee10de207ec78928699444747c4aed500a0bed29/all_runs.jsonl) as `telco-all_runs.jsonl`.

```sh
STUDY="$PWD/studies/kestrel"
cd "${DATA:?Set DATA to the external data directory}"
head -1 "$STUDY/inputs.sha256" | shasum -a 256 -c -
python3 "$STUDY/kestrel.py"
python3 "$STUDY/benchmark.py"
python3 "$STUDY/verify.py"
shasum -a 256 -c "$STUDY/benchmark.sha256"
python3 "$STUDY/benchmark_chart.py"
python3 "$STUDY/chart.py"
python3 "$STUDY/rate.py"
# Optional GPU comparison with all three downloads present
shasum -a 256 -c "$STUDY/inputs.sha256"
python3 "$STUDY/gpu.py"
```

The checksums pin the exact source archives and output serialisation used in this study. Differences in CSV formatting or numeric libraries may affect byte comparisons. Inspect differences before comparing scores. The observed saturation rows are diagnostic only. In paired-errors.csv positive values indicate lower mean absolute log error for frozen saturation.
