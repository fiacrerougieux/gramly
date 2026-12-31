# What 93,576 queries cannot tell us

31 December 2026 · Exploratory methodology study · GPT-J Server, MLPerf Inference v4.0

**A run average can be reproduced even when the direction for a particular query is unknowable.** Two MLPerf v4.0 GPT-J Server runs used the same target rate, sample list and scheduling seeds. Dell used less AC energy per logged query across its window. NVIDIA had a shorter mean latency. Neither fact establishes which service would use less energy to answer the same individual request.

## A two-query example

Suppose a server uses 10 J and a second uses 12 J. Both answer two queries. Equal shares give each query 5 J on the first server and 6 J on the second. Now divide the energy in proportion to elapsed time, including waiting.

| Which queries correspond? | First server, by query | Second server, by query | Reversals |
|---|---|---|---|
| Fast with fast | 2 J, 8 J | 3 J, 9 J | 0 of 2 |
| Fast with slow | 2 J, 8 J | 9 J, 3 J | 1 of 2 |

The first server recorded durations of 2 and 8 seconds. The second recorded 3 and 9 seconds. Both rows preserve every duration and both energy totals. Even publishing both complete lists without a shared query key would leave the two rows indistinguishable. The reversal concerns an accounting rule. It says nothing about the electricity saved by removing a request.

## Measurements and denominators

We selected this pair after examining the benchmark settings. Both submissions targeted 150 queries per second with eight H100s. These are benchmark systems. Their results do not rank commercial API providers.

| Quantity | Dell XE9680 | NVIDIA DGX H100 |
|---|---:|---:|
| Target queries/s | 150 | 150 |
| Logged queries | 93,576 | 93,576 |
| Power window (s) | 626.640 | 626.491 |
| Largest sample gap (s) | 1.021 | 1.001 |
| Integrated AC energy (MJ), previous reading held | 2.880 | 3.027 |
| J/query, previous reading held | 30.777 | 32.343 |
| J/query, next reading held | 30.798 | 32.367 |
| Mean watts / published completed queries per second (J/query) | 30.730 | 32.333 |
| Mean latency (s) | 3.403 | 3.065 |
| 99th percentile latency (s) | 6.016 | 5.407 |
| Queries exceeding 20 s | 0 | 0 |

The integrals clip each sample interval at the logged power markers. Both sampling conventions give the same ordering. Their spread describes integration sensitivity only. Calibration, cross-clock offset, wall coverage and unrelated work remain unresolved. The published throughput and the query count divided by the power window are different denominators. The small difference here does not establish a bug in either metric. These counts do not establish accepted output counts.

Total reported latency divided by window length implies about 508 versus 458 outstanding queries if all reported latencies lie within the respective windows. This includes waiting. It cannot identify accelerator occupancy or batch size. Charging the average by elapsed time gives a specific test. For a matched query the Dell allocation would exceed NVIDIA's if its latency ratio (Dell divided by NVIDIA) exceeded about **1.167**, assuming one attempt per query, all joules assigned and no error. That threshold follows from the ratio of equal shares multiplied by the ratio of mean latencies. The missing datum is the paired latency ratio.

For window energy E, query count N and latency L, the equal allocation is E/N. The latency share is (E/N) × L/mean(L). The Dell share exceeds the NVIDIA share when the ratio of latencies exceeds (32.343/30.777) × (3.403/3.065). Only a change of strict direction between rules counts as a reversal.

## How much does pairing matter?

Construct one sorted latency list per run matching the reported sample count, integer mean, extremes and percentile ranks at 50, 90, 95, 97, 99 and 99.9 percent. Allocate the entire window by each query's fraction of summed latency. Compare this with equal shares. First pair fast queries with fast queries, then pair fast with slow. All marginal values and joule totals stay unchanged within each experiment.

| Invented latency shape | Relative allowance per run | Same ranks, reversals / strict | Opposite ranks, reversals / strict |
|---|---:|---:|---:|
| Stepped | 0% | 1 / 93,576 | 46,788 / 93,576 |
| Smooth between ranks | 0% | 13 / 93,576 | 45,750 / 93,576 |
| Stepped | 1% | 0 / 93,575 | 46,788 / 93,576 |
| Smooth between ranks | 1% | 0 / 92,093 | 45,183 / 92,498 |

Each row uses 93,576 hypothetical matches. A pair is strict when the intervals are disjoint under both rules. Each interval extends the stated fraction above and below the assigned value. Touching or overlapping intervals count as ties. Subtract the strict denominator from 93,576 to recover the tie count. For the stepped construction distribute the excess over minimum feasible latency proportionally to available slack in each interval. The smoother alternative fits a common power exponent within the intervals. Each is a mathematical example consistent with the reported latency summaries. Neither reproduces the actual arrival history, batching, per-second power or response quality. These examples are not upper or lower bounds on real reversals.

Symmetric relative intervals around both equal shares first touch at (32.3431 − 30.7769) / (32.3431 + 30.7769), about **2.48%**. At 2.5% and 5% every hypothetical comparison ties under at least one rule. No strict denominator remains. These are assumed allowances, not measured instrument errors. Common multiplicative calibration error would cancel in the ratio.

**Measured result remains undefined.** No eligible matched task pair, no empirical reversal rate, no independent replication and no routing decision. No inference about incremental power or avoided emissions.

## A smaller evidence request

An operator with both logs could match locally using a workload occurrence key shared across runs. Verify the same accepted output, deadline, model revision, precision, cache conditions, arrival schedule, reservation, occupancy and background work first. Check feed coverage, timing, error bounds and repeated windows. Keep machine and day together. For complete one-attempt runs, [`count_pairs`](../studies/pairing/counts.py) accepts two local mappings from occurrence key to elapsed time, both energy totals, expected count and a relative bound. It returns only aggregate counts and a rate. Use separate blocks per independent machine/day and retain provenance privately. If there are retries, failures, missing matches or unassigned work, stop and reconcile under the [transfer protocol](../studies/transfer/protocol.md). The helper cannot verify those preconditions by itself.

## Source audit and replay

The [Dell run](https://github.com/mlcommons/inference_results_v4.0/tree/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/Dell/results/XE9680_H100_SXM_80GBx8_TRT_MaxQ/gptj-99.9/Server/performance/run_1) and [NVIDIA run](https://github.com/mlcommons/inference_results_v4.0/tree/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/gptj-99.9/Server/performance/run_1) were accessed 31 December 2026. Each detail, summary and SPL log matched Gramly's SHA-256 manifest. Both performance mlperf_log_accuracy.json files contained empty arrays. Both mlperf_log_trace.json paths returned 404. Other private traces could exist. Percentiles use the zero-based integer part of count times percentile, following [LoadGen results.cc](https://github.com/mlcommons/inference/blob/486a629ea4d5c5150f452d0b0a196bf71fd2021e/loadgen/results.cc).

### Reproduce from the repository root

The [offline inputs](../research_notes/Query%20pairing/windows.json) contain only run summaries, derived integrals and source references. The [replay](../studies/pairing/replay.py) checks their provenance against the [power manifest](../data/mlperf_power_runs.json). It constructs the synthetic latency lists and checks that their allocations sum to the window totals.

```sh
python3 scripts/no_network.py -- python3 -m studies.pairing.replay
python3 scripts/no_network.py -- python3 -m unittest tests.test_query_pairing
```

To independently verify the inputs, use the source directory URL for each run in the offline inputs. Append each of the three filenames under `sha256` and save the original bytes in `LOG_DIRECTORY/<run ID>/<filename>`. Preserve line endings. Run `python3 scripts/no_network.py -- python3 -m studies.pairing.replay LOG_DIRECTORY`. This additionally verifies all six hashes, repeats the channel and window checks and compares the extracted summaries and integrals with the offline inputs. Raw files are excluded.
