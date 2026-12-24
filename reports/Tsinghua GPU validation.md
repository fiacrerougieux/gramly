# Gramly's GPU energy against Tsinghua's benchmark

On 24 runs of 12 open models, the default is typically off by **1.8 times** and averages 1.6 times the measured GPU energy. 16 of 24 readings fall inside its range.

**This covers GPU energy only, on one server.** The benchmark did not measure the rest of the server, so these runs do not count towards the [whole-server results](MLPerf%20power%20validation.md).

| Workload | Runs | Typical error | Average ratio | Inside range | Rank agreement |
|---|---:|---:|---:|---:|---:|
| Chat | 12 | 1.96× | 1.92× | 6 of 12 | 0.86 |
| Code completion | 12 | 1.57× | 1.32× | 10 of 12 | 0.79 |

Average ratio is estimate divided by reading, so above 1 means too high. Rank agreement is Spearman's correlation: 1 means the models are in the same order.

### Request-only energy sensitivity

The headline uses the paper's steady-state figure. Using request-only GPU energy per token (`cycle_j × request_kj ÷ cycle_kj`), typical error across all 24 runs is **1.61×** (vs 1.75× steady-state) and **20 of 24** readings fall inside the default range (vs 16 of 24). We keep steady-state as the headline rather than switching after seeing the smaller error.

| Workload (request-only) | Runs | Typical error | Average ratio | Inside range | Rank agreement |
|---|---:|---:|---:|---:|---:|
| Chat | 12 | 1.68× | 1.59× | 9 of 12 | 0.86 |
| Code completion | 12 | 1.54× | 1.29× | 11 of 12 | 0.83 |

## Every run

| Model | Workload | Measured J/token | Default low / mid / high | Default ÷ measured | Estimate built from |
|---|---|---:|---|---:|---|
| gpt-oss-120b | Chat | 0.323 | 0.48 / 1.45 / 4.51 | 4.50 | Hardware-scaled InferenceX benchmark (MI325X) |
| Hy3 | Chat | 0.852 | 1.24 / 3.37 / 9.39 | 3.95 | Similar architecture benchmark (H100) |
| MiniMax-M3 | Chat | 1.202 | 1.44 / 3.92 / 10.92 | 3.26 | Similar architecture benchmark (H100) |
| MiMo-V2.5 | Chat | 0.947 | 0.97 / 2.64 / 7.36 | 2.79 | Similar architecture benchmark (H100) |
| Qwen3.5-397B | Chat | 1.100 | 0.60 / 2.19 / 8.79 | 1.99 | Hardware-scaled InferenceX benchmark (MI355X) |
| Llama 4 Maverick | Chat | 0.634 | 0.62 / 1.13 / 3.05 | 1.78 | Modelled expert routing |
| Mistral Medium 3.5 | Chat | 0.747 | 0.79 / 1.24 / 2.68 | 1.66 | Hardware and model estimate |
| GLM-5.3-Flash | Chat | 2.068 | 1.12 / 3.04 / 8.47 | 1.47 | Similar architecture benchmark (H100) |
| Sarashina 2.2 | Chat | 0.156 | 0.21 / 0.21 / 0.64 | 1.34 | Legacy EcoLogits fallback (GPU-count scaled) |
| Ling 3.0 Flash | Chat | 0.710 | 0.34 / 0.93 / 2.60 | 1.32 | Similar architecture benchmark (H100) |
| Granite 4.2 | Chat | 0.253 | 0.19 / 0.29 / 0.62 | 1.15 | Hardware and model estimate |
| Gemma 4 31B | Chat | 0.516 | 0.28 / 0.47 / 1.14 | 0.90 | Hardware and model estimate |
| gpt-oss-120b | Code completion | 0.447 | 0.53 / 1.71 / 4.58 | 3.82 | Hardware-scaled InferenceX benchmark (MI325X) |
| Hy3 | Code completion | 1.494 | 1.61 / 3.89 / 10.04 | 2.61 | Similar architecture benchmark (H100) |
| MiniMax-M3 | Code completion | 1.978 | 1.85 / 4.46 / 11.52 | 2.26 | Similar architecture benchmark (H100) |
| MiMo-V2.5 | Code completion | 1.770 | 1.27 / 3.06 / 7.88 | 1.73 | Similar architecture benchmark (H100) |
| Llama 4 Maverick | Code completion | 1.025 | 0.73 / 1.30 / 3.29 | 1.27 | Modelled expert routing |
| GLM-5.3-Flash | Code completion | 2.771 | 1.46 / 3.50 / 9.02 | 1.26 | Similar architecture benchmark (H100) |
| Mistral Medium 3.5 | Code completion | 1.520 | 1.18 / 1.81 / 3.54 | 1.19 | Hardware and model estimate |
| Qwen3.5-397B | Code completion | 2.579 | 0.88 / 2.77 / 9.70 | 1.08 | Hardware-scaled InferenceX benchmark (MI355X) |
| Granite 4.2 | Code completion | 0.702 | 0.38 / 0.57 / 1.04 | 0.81 | Hardware and model estimate |
| Ling 3.0 Flash | Code completion | 1.377 | 0.46 / 1.10 / 2.85 | 0.80 | Similar architecture benchmark (H100) |
| Sarashina 2.2 | Code completion | 0.301 | 0.23 / 0.24 / 0.67 | 0.79 | Legacy EcoLogits fallback (GPU-count scaled) |
| Gemma 4 31B | Code completion | 1.129 | 0.51 / 0.80 / 1.65 | 0.71 | Hardware and model estimate |

## Why gpt-oss-120b is so high

The default is 3.8 to 4.5 times the reading. The measured table has no H100 row for this model, so the estimator scales one from another GPU. It picks the MI325X, which reads 1.77 J/token at the median, over the H200 at 0.75. The rule takes the GPU whose assumed efficiency is closest to the H100's and ignores the maker.

**That is only part of the gap.** With NVIDIA rows only, the default is still 2.5 to 3.3 times the reading. The table stores the median over all tested speeds, and many of those serve few users fast. On the H200, energy falls from 0.75 J/token at the median to 0.36 at the slowest setting (81 tokens/s per user). ML.ENERGY reads 0.27 on H100s at 64 sequences and 0.22 at 128, close to Tsinghua.

Dropping AMD rows changes 2 of the 12 models here (Qwen3.5-397B, gpt-oss-120b). Typical error over all runs would go from 1.75 to 1.73 times. **The rule is unchanged.** We found this by looking at these runs, so they cannot also prove a fix. It needs its own change and a check on other data.

Without gpt-oss-120b, typical error is 1.62 times.

## Starting and stopping the server

Counting startup and shutdown, GPU energy was a median 4.5 times the request energy for chat (256 requests) and 1.9 times for code (1,024 requests). The estimator leaves this out. It matters for short jobs on a server started for them, not for a service that stays up.

## Method and limits

- Measured values in the headline are the paper's steady-state GPU joules per output token; request-only GPU energy (`cycle_j × request_kj ÷ cycle_kj`) is shown alongside it.
- The default uses its usual batch of 64 on an H100. The benchmark allowed up to 128 active sequences, and does not report how many ran.
- Input length is the paper's average per workload. Reply length is worked out from its energy totals.
- To get GPU energy, the default is divided by its own server-to-GPU ratio. Its range still includes the spread in that ratio, so it is slightly wide.
- All models ran across eight GPUs, which wastes energy on the smallest ones. Each setting ran once.
- DeepSeek-V4-Flash is left out because its model card gives no active parameter count. Image runs are left out because the estimator has no image tokens.
- The runs were seen before this report was written, so it describes past fit and is not a blind test.
- No estimator coefficient was changed.

Source: [Tsinghua University, Benchmark 1.5](https://aitra.ai/assets/research/Tsinghua-LLM-Inference-Energy-Efficiency-Benchmark-1.5-EN-2026-10.pdf), October 2026 ([methods](https://www.aitra.ai/benchmark/results/tsinghua-1-5/methodology)). Data: [cited figures](../data/tsinghua_gpu_energy.json).
