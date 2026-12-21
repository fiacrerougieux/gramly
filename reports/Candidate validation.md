# Can Gramly predict energy on another inference server?

The experimental forecast was closer than the current default in **18 of 18 runs**. Its typical error factor was **1.33×**. It underestimated 15 runs and the geometric mean forecast was 78% of measured energy. Gramly uses this experimental forecast only for explicitly selected eight-GPU server profiles. Ordinary requests retain the default baseline.

## Electricity at the server input

For each run the target is measured AC watts divided by aggregate generated tokens per second. The candidate excludes the target accelerator and all three vendors that supplied wall data from its throughput references. The last row uses measured target throughput to isolate power error and is scored separately from the forecasts.

| Method | Typical error | Geometric prediction / measurement | Underestimates | Worst error |
|---|---:|---:|---:|---:|
| Gramly default | 3.904× | 3.904 | 0/18 | 10.17× |
| Gramly with assumed batch | 3.025× | 3.025 | 0/18 | 5.47× |
| Other devices’ throughput without scaling | 2.405× | 0.920 | 12/18 | 4.89× |
| Memory bandwidth only | 1.768× | 0.822 | 12/18 | 2.45× |
| Peak compute only | 1.340× | 0.805 | 14/18 | 1.76× |
| Candidate | 1.328× | 0.777 | 15/18 | 1.82× |
| Candidate excluding the entire GPU generation | 1.289× | 0.889 | 13/18 | 1.55× |
| Candidate excluding the target model too | 1.571× | 0.982 | 8/18 | 3.02× |
| Conditional on measured throughput | 1.047× | 1.038 | 5/18 | 1.16× |

Typical error is exp(mean absolute log ratio), so halving and doubling incur equal error. Each row of the test data has equal weight. Offline and Server share systems and workloads. These are descriptive results on nine configuration pairs, with no claim of statistical independence. Prior work already checked the power coefficients against the 12 MLPerf 5.x rows. The six earlier MaxQ cases also informed the design. This is a retrospective comparison.

| GPU | Workload | Mode | AC J/token | Default | Forecast | Forecast error | Predicted / actual output tokens/s |
|---|---|---|---:|---:|---:|---:|---:|
| h100 | llama2-70b | Offline | 0.3353 | 1.1654 | 0.2222 | -33.7% | 27,276 / 17,562 |
| h100 | llama2-70b | Server | 0.3815 | 1.1654 | 0.2298 | -39.8% | 26,376 / 15,487 |
| h200 | llama2-70b | Offline | 0.2436 | 0.9906 | 0.2015 | -17.3% | 32,751 / 25,262 |
| h200 | llama2-70b | Server | 0.2717 | 0.9906 | 0.2063 | -24.1% | 31,996 / 23,113 |
| h200 | mixtral-8x7b | Offline | 0.1256 | 0.8977 | 0.1374 | +9.4% | 48,037 / 48,988 |
| h200 | mixtral-8x7b | Server | 0.1357 | 0.8977 | 0.1364 | +0.5% | 48,403 / 45,497 |
| b200 | llama3.1-8b | Offline | 0.0642 | 0.1300 | 0.0523 | -18.5% | 200,361 / 146,960 |
| b200 | llama3.1-8b | Server | 0.0700 | 0.1300 | 0.0526 | -24.8% | 199,213 / 128,689 |
| h100_nvl | mixtral-8x7b | Offline | 0.1318 | 1.3398 | 0.0960 | -27.1% | 51,185 / 37,714 |
| h100_nvl | mixtral-8x7b | Server | 0.1338 | 1.3398 | 0.1000 | -25.3% | 49,169 / 37,934 |
| b200 | llama2-70b | Offline | 0.1011 | 0.6191 | 0.0859 | -15.0% | 122,143 / 102,909 |
| b200 | llama2-70b | Server | 0.1053 | 0.6191 | 0.0895 | -15.0% | 117,215 / 99,159 |
| h100_nvl | llama2-70b | Offline | 0.2738 | 1.1654 | 0.1699 | -37.9% | 28,921 / 18,085 |
| h100_nvl | llama2-70b-interactive | Offline | 0.3120 | 1.1654 | 0.1718 | -44.9% | 28,614 / 15,553 |
| h100_nvl | llama2-70b | Server | 0.2964 | 1.1654 | 0.1789 | -39.6% | 27,472 / 16,849 |
| h100_nvl | llama2-70b-interactive | Server | 0.4490 | 1.1654 | 0.3232 | -28.0% | 15,210 / 11,042 |
| b200 | llama3.1-405b | Offline | 6.0422 | 11.1086 | 5.4028 | -10.6% | 1,941 / 1,637 |
| b200 | llama3.1-405b | Server | 7.6588 | 11.1086 | 9.2686 | +21.0% | 1,132 / 1,249 |

Peak compute scaling came close to the full candidate. These data therefore provide weak evidence for the extra memory terms. The larger gain comes from using comparable benchmark throughput. Missing queue load, precision-specific kernels and power throttling limit transfer.

## New throughput test on B300

MLPerf 6.1 has no measured wall power. The following test checks only aggregate output speed. The B300 rows were excluded from calibration. Predictions were recorded before inspecting their actual speeds. The Llama 2 accuracy target changed from 99 to 99.9, and software and system configurations may differ.

| Workload | Mode | Submissions | Forecast tok/s | Median actual tok/s | Forecast error vs median | Reusing B200 speed, error vs median |
|---|---|---:|---:|---:|---:|---:|
| llama2-70b | Offline | 13 | 140,491 | 111,247 | +26.3% | -9.5% |
| llama2-70b | Server | 13 | 133,451 | 106,898 | +24.8% | -7.3% |
| llama3.1-8b | Offline | 2 | 207,545 | 166,440 | +24.7% | -14.6% |
| llama3.1-8b | Server | 2 | 196,887 | 165,408 | +19.0% | -22.2% |

The exploratory last column reuses the median B200 speed across reference vendors without scaling. It was closer for three of four medians. Scaling up from peak hardware specifications is too optimistic here. Prefer independently measured throughput on the target system whenever possible.

### Dell XE9780 with eight B300s

- llama2-70b Offline measured 104,006.0 output tokens/s. The forecast exceeded that rate by 35.1%. Each kW of simultaneous AC load at that speed corresponds to 0.0027 kWh per million output tokens.
- llama2-70b Server measured 96,180.6 output tokens/s. The forecast exceeded that rate by 38.8%. Each kW of simultaneous AC load at that speed corresponds to 0.0029 kWh per million output tokens.

Multiply by measured average kW only for a matched run. No electricity or carbon total is reported for this hardware. These high-load results do not describe an intermittent single-user workload.

## How to reproduce the forecast

Use 197 closed single-node eight-GPU throughput results from 14 submitters in MLPerf 5.0/5.1. Exclude power submissions, inferred results, errors, and all NVIDIA, Fujitsu and Lenovo submissions. Use the same workload and scenario on other accelerator variants. For the unseen-model stress test exclude all variants of the target checkpoint and pool the remaining workloads. For the generation stress test exclude all Hopper or all Blackwell devices as appropriate.

Estimate seconds per output token per GPU from the slower of decode compute and memory reads, plus prompt compute. Compute uses two operations per active parameter and token. Memory traffic includes amortised weight reads, expert coverage where relevant and a one-byte KV cache. Use nominal peak bandwidth and dense tensor throughput as proxies. Actual HBM traffic and arithmetic utilisation were unavailable. Divide eight by the per-GPU time to get an idealised node rate. Transfer the log ratio of measured to idealised rate using nested medians over systems within each vendor, then vendors, workloads and GPU variants. The comparison methods replace the idealised rate with one, bandwidth or compute peak, keeping the aggregation and power model fixed.

Divide estimated server watts by the transferred rate. Use the existing 1,200 W host base and 1.35 slope with eight boards at 86% of rated power, clipped to any MaxQ cap. The cap affects watts only. Clock throttling can reduce throughput too. The H100 NVL baseline uses the existing H100 proxy. Both forecasts assume the same representative prompts and completion lengths. The alternative Gramly baseline also uses the candidate batch assumptions.

| Workload | Input | Output | Assumed batch |
|---|---:|---:|---:|
| llama2-70b | 500 | 290 | 256 |
| llama2-70b-interactive | 500 | 290 | 64 |
| mixtral-8x7b | 500 | 145 | 256 |
| llama3.1-8b | 750 | 120 | 256 |
| llama3.1-405b | 8192 | 650 | 256 |

Changing assumptions for both reference and target nodes gives the following typical forecast errors.

- Batch × 0.5 gives 1.326×.
- Batch × 2 gives 1.319×.
- Prompt × 0.5 gives 1.325×.
- Prompt × 2 gives 1.330×.

### Sources and scope

Use the [source snapshot](Throughput%20references.json) with SHA-256 hashes and rows ordered by GPU, workload, scenario, vendor, platform and tokens/s. Derived from MLCommons [v5.0](https://github.com/mlcommons/inference_results_v5.0/blob/main/summary_results.json), [v5.1](https://github.com/mlcommons/inference_results_v5.1/blob/main/summary_results.json) and [v6.1](https://github.com/mlcommons/inference_results_v6.1/blob/main/summary.csv) results. Compare against the [six MaxQ runs](Wall%20validation.md) and [12 AC results](../data/mlperf_power.json).

Hardware inputs use NVIDIA [H100](https://www.nvidia.com/en-us/data-center/h100.html), [H200](https://www.nvidia.com/en-us/data-center/h200/), [HGX compute](https://www.nvidia.com/en-us/data-center/hgx/) and [bandwidth specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components). Precision is coupled to accelerator generation in this sample. No independent effect of precision can be inferred.

Run `python3 scripts/validate_candidate.py --check` offline. To verify the extraction, put the three linked summaries in one directory as `gramly-mlperf5.0.json`, `gramly-mlperf5.1.json` and `gramly-mlperf61.csv` and add `--sources DIR`.
