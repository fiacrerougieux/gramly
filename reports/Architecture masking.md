# What does hiding architecture cost?

Retrospective v3 study. Run `python3 scripts/no_network.py -- python3 scripts/architecture_study.py --check`. Use `--json` for fold metrics and `--write` to regenerate this report. See the [six-memo audit](../research/benchmarks/evidence-review.md).

## Frozen research baseline

Version 3 was frozen on 1 January 2027, when the InferenceX file gained its readings at 64 requests at once. This study doesn't use them, so its fits equal those of [version 2](../research/benchmarks/architecture-v2.json). Version 2 was frozen the same day, after we corrected InferenceX readings that left out the GPUs reading the prompt and took in its newer runs. [Version 1](../research/benchmarks/architecture-v1.json) is kept unchanged. Its results used the old readings.

The [v3 reference](../research/benchmarks/architecture-v3.json) records input and source hashes, ordered publisher membership, fits and inner-fold bands. Training uses every other publisher. The dense auxiliary fit also excludes the held publisher. Changes to inputs or splits stop comparison. Delta is current minus frozen median factor.

| GPU set | Rows | Publishers | Median factor | Bias | Coverage | Width | Seen n / factor | Unseen n / factor | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 174 | 3 | 1.159 | 1.032 | 90.8% | 2.93 | 174 / 1.159 | 0 / n.a. | +0.000 |
| moe | 66 | 6 | 1.163 | 1.003 | 87.9% | 3.62 | 61 / 1.155 | 5 / 1.513 | +0.000 |

## Architecture masking

On 299 ML.ENERGY chat runs, median error rose from 1.17× with both sizes to 1.37× without sizes and 2.44× when GPU count was hidden too. GPU count can reveal model size indirectly. These results cannot establish proprietary API accuracy.

This is a separate pooled dense and MoE experiment. The baseline above uses InferenceX for MoE. Keep measured H100 and B200 rows, excluding known artefacts. Leave each publisher out across all its models, precisions and batch sizes. GPQA has already been inspected and cannot serve as an untouched reserve.

Fit log GPU joules/output token by ridge regression (unit penalty, free intercept). Deployment inputs are GPU type, log GPU count, log bytes per weight and log configured batch with a hinge at 64. No realised throughput, duration, average batch, names or measured power enter these predictors.

- A adds log total and active parameters, expert count, top-k and an upper bound on experts touched. It is the richest available feature set, with no kernel or interconnect telemetry.
- B retains both sizes. C gives only their powers-of-two bins. D uses broad total-size classes (30B and 100B cutoffs) as a synthetic sensitivity. No independent capability label exists here. D intentionally reveals some size information. E has deployment inputs alone.
- Active and total use one log size. Hierarchical adds penalised training publisher intercepts to B with zero offset at test. Ensemble averages B predictions geometrically over distinct training size pairs. Median uses training outcomes alone.
- Physics and legacy call the existing routing-aware and EcoLogits kernels at recorded precision and batch. Fallback uses EcoLogits at 16 bits and batch 64. Blind fallback averages over training sizes. All four use 300 input and 400 output tokens as a common scenario, not a transcript reconstruction. These fixed references can reuse prior calibration data and are not independently trained competitors.

Factor is median multiplicative error. Bias is geometric predicted/measured. MALE is mean absolute log error. Worst is the largest publisher median. Inner publisher holdouts set the 90th percentile absolute log error. Coverage counts outer hits and width is geometric upper/lower. Few correlated publishers limit generalisation.

| Inputs | Factor | Bias | MALE | Worst | Coverage | Width | Pair accuracy | Wrong | Ties | Regret J/token |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| A | 1.188 | 0.965 | 0.223 | meta-llama 1.24 | 89.6% | 2.67 | 68.3% | 13 | 0 | 0.0554 |
| B | 1.170 | 0.975 | 0.219 | qwen 1.20 | 89.3% | 2.73 | 46.3% | 22 | 0 | 0.0299 |
| C | 1.295 | 0.913 | 0.321 | deepseek-ai 1.56 | 86.6% | 3.65 | 31.7% | 28 | 0 | 0.0329 |
| D | 1.559 | 0.990 | 0.450 | meta-llama 1.78 | 90.0% | 5.12 | 31.7% | 28 | 0 | 0.0329 |
| E | 1.368 | 0.998 | 0.368 | deepseek-ai 1.51 | 88.6% | 4.90 | 31.7% | 28 | 0 | 0.0329 |
| active | 1.283 | 0.949 | 0.314 | qwen 1.36 | 88.6% | 4.27 | 31.7% | 28 | 0 | 0.0329 |
| total | 1.258 | 1.028 | 0.296 | deepseek-ai 1.44 | 93.3% | 3.76 | 46.3% | 22 | 0 | 0.0299 |
| ensemble | 2.258 | 0.961 | 0.875 | deepseek-ai 3.47 | 90.6% | 19.85 | 46.3% | 22 | 0 | 0.0299 |
| median | 2.749 | 0.926 | 1.147 | qwen 2.98 | 85.6% | 69.91 | 50.0% | 0 | 41 | 0.0442 |
| legacy | 1.745 | 0.831 | 0.641 | meta-llama 1.75 | 86.3% | 12.66 | 68.3% | 13 | 0 | 0.0554 |
| physics | 1.311 | 0.963 | 0.291 | deepseek-ai 1.45 | 90.0% | 3.51 | 68.3% | 13 | 0 | 0.0554 |
| hierarchical | 1.188 | 0.958 | 0.229 | qwen 1.23 | 89.6% | 2.81 | 34.1% | 27 | 0 | 0.0709 |
| no count | 2.442 | 1.015 | 0.873 | meta-llama 2.57 | 92.3% | 24.18 | 31.7% | 28 | 0 | 0.0329 |
| fallback | 2.035 | 1.051 | 0.820 | deepseek-ai 2.64 | 90.0% | 30.44 | 68.3% | 13 | 0 | 0.0554 |
| blind fallback | 3.164 | 1.043 | 1.235 | qwen 3.73 | 86.0% | 101.04 | 68.3% | 13 | 0 | 0.0554 |

Compare 41 H100/B200 pairs at matched model, GPU count, precision and batch. Average repeated readings per device. Ties get half credit and half the absolute energy difference. Regret averages excess GPU joules per output token over all pairs. At fixed grid and overhead it is proportional to operational carbon regret. No endpoint location or facility energy was observed.

A picks the lower-energy GPU 68.3% of the time versus 46.3% for B, but incurs 0.0554 versus 0.0299 J/token regret. One GPU indicator cannot model workload-dependent reversals within a fold. Test interactions on new families before promotion.

## Whole-server AC sensitivity

Divide measured AC watts by measured output tokens/second. Use the [wall protocol](Wall%20validation.md) at default batch and at each configured limit. The power scenario divides reference by capped model watts at fixed throughput. Residual divides the original ratio by both assumed factors.

| Run | Default/measured | Batch | Power | Residual | Floor/measured |
|---|---:|---:|---:|---:|---:|
| h100 llama2-70b Offline | 3.471 | 1.395 | 1.271 | 1.957 | 1.606 |
| h100 llama2-70b Server | 3.050 | 1.401 | 1.271 | 1.713 | 1.411 |
| h200 llama2-70b Offline | 4.064 | 1.390 | 1.167 | 2.505 | 1.879 |
| h200 llama2-70b Server | 3.643 | 1.395 | 1.167 | 2.238 | 1.685 |
| h200 mixtral-8x7b Offline | 7.141 | 2.523 | 1.167 | 2.426 | 1.852 |
| h200 mixtral-8x7b Server | 6.611 | 2.401 | 1.167 | 2.360 | 1.715 |
| Geometric mean | 4.414 | 1.686 | 1.201 | 2.181 | 1.684 |

Default bands cover 0/6. The product reconstructs the discrepancy by definition. Configured batch is a ceiling. AC watts divided by eight GPU caps gives a conditional lower bound on AC/GPU (1.577× geometric mean). Actual GPU draw and batch occupancy were unobserved. The residual cannot identify precision, engine or host effects.

## Other memo checks

- The 103 inventory rows have 81 distinct direct URL strings. Missing JSON fields (blank CSV cells): `MOD-05` (`reported_values_and_units`).
- Sparse B200/H100 GPU energy ratios at batch 64 across tasks, matched on checkpoint, workload, precision and device count: 0.675, 0.692, 0.780, 1.062, 1.124.
- Pinned high strategy, 1,500 input and 500 output tokens: 17 models and 97 endpoints. 17 models fall below the 85% pairwise threshold. The implied incremental costs per attributed tonne are $31,063 for Gemma 12B and $1,584 for Mistral Nemo.
- Across 10 open-weight models, mean failed/successful output tokens range from 1.39× to 2.92×. Pairing Sonnet then Opus on failures resolves 395/500 in replay at 23,546 output tokens/resolution versus 12,516 for Opus alone.
- The hierarchy assigns 37.7% and 48.1% of illustrative utility input to active silicon on air H100 and liquid GB200 respectively.
