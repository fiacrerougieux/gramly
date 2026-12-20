# What changes when inference demand rises?

Local Phase 4 research, 20 December 2026. All three downloads contain useful evidence. None establishes whole-server AC energy per delivered token. The production estimator and controlled pilot count are unchanged.

[Frozen Phase 2 comparison on Kestrel](README.md)

## Kestrel finite runs

`kestrel.png` · `pairs.csv` · `rates.csv` · `finite.csv`

The finite experiment ran Llama 3.1 70B Instruct with tensor parallelism four, BF16 and prefix caching enabled. Each window scheduled 1,000 requests. Of 1,026 scheduled windows, 1,024 had matching vLLM results and all 1,000 completions. IDs 000687 and 000709 had no matching result. Both workloads contribute 512 windows.

| Offered requests/s | Benchmark output tokens/s | Full-window output tokens/s | CPU + GPU J/output | Mean latency (s) |
|---|---:|---:|---:|---:|
| 10 | 1,858 | 1,375 | 1.38 | 4.02 |
| 100 | 7,035 | 3,215 | 0.52 | 11.95 |
| 1,000 | 7,696 | 3,362 | 0.49 | 16.81 |

Entries are separate medians across runs. Pairing on workload, requested output limit, seed and repetition gives 54 comparisons at each contrast below. Total input counts match in each pair. Actual generation lengths vary. The rates were swept in a fixed order and the same machine and prompts recur. The pairs are descriptive, with no claim of independent replication.

| Offered rate change | Benchmark throughput | Full-window throughput | Component J/output | Mean latency |
|---|---:|---:|---:|---:|
| 10 to 100 | +265% | +125% | −61.3% | +207% |
| 100 to 1,000 | +8.5% | +3.8% | −5.9% | +33.8% |

These are median within-pair changes. The smaller energy gain at higher load comes with a substantial latency cost. In all 54 pairs energy per output fell from 100 to 1,000 offered requests/s. This does not establish an optimal production rate.

**Measurement boundary.** The outer log interval exceeds vLLM duration by a median 33.16 s. At 1,000 requests/s the benchmark itself lasts a median 26.89 s. The measured window therefore includes considerable overhead. Extrapolating these joules to a continuously busy server would be unreliable. The code sums four NVML channels and two RAPL package channels, excludes nested core readings, and integrates by trapezoids with interpolated boundary samples. It drops 199 incomplete CPU samples. Maximum gaps are below 0.25 s. These estimates depend on the recorded host clocks. Running and waiting counts are sampled gauges, never exact decoder counts.

## Other checks

- `sustained.csv`. The separate 200 windows had 3,030,000 planned requests and 2,777,330 logged HTTP 200 POSTs. This discrepancy cannot establish a failure rate. We lack matched completion totals. The first sampled nonzero queue occurred at 42 requests/s for code and 44 for conversation prompts, after omitting the first 45 seconds of each window. Sampling can miss short queues. Use only as an operating-range clue.
- `wattgpu-pairs.csv`. Of 4,798 rows, 200 offline rows had different numbers of prompt and generation records. Excluded those rows. All 3,200 online runs remained. Median GPU J/output fell in all 297 model/GPU combinations between 0.017 and 0.33 configured requests/s. The median high/low ratio was 0.1003 for energy, 18.64 for output throughput and 1.86 for mean watts. With both mean token lengths within 20% across conditions, 232 combinations remained and the energy ratio was 0.1017. Sparse runs had only seven requests at the median. Collapsing repetitions within a combination cannot control all workload differences. See `wattgpu-cells.csv`.
- `telco-audit.csv`. 65 of 67 rows supported recomputing GPU J/output from Wh and generated tokens. The largest relative discrepancy was under 0.004%. The single-H100 olmo2-13b and olmo2-7b records delivered zero tokens and consumed 2.0232 Wh together. Per-token energy is undefined. Hardware, workload, engine and concurrency differences prevent interpreting cross-campaign ratios as hardware effects.

## Sources and reproduction

- DOE/NLR/ALLIANCE, [Kestrel v2](https://data.nlr.gov/submissions/312), [Vercellino et al.](https://doi.org/10.1016/j.adapen.2026.100320), [licence notice](https://data.nlr.gov/node/312/license). Keep the full notice with any copies. Facility simulations excluded.
- Fadel Argerich et al., [WattGPU snapshot](https://github.com/maufadel/wattgpu/tree/4e010359c167ac8c65b55aabd1aafbf765ae5d91). Apache 2.0 repository includes a Watt Counts subset. No separate redistribution clearance inferred.
- Molero et al., [Open Telco snapshot](https://huggingface.co/datasets/emolero/open-telco-energy-logs/tree/ee10de207ec78928699444747c4aed500a0bed29), CC BY 4.0. The analysis uses the aggregate all_runs.jsonl.
