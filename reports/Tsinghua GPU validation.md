# Gramly's GPU energy against Tsinghua's benchmark

On 24 runs of 12 open models, the default is typically off by **1.5 times** and averages 1.0 times the measured GPU energy. 18 of 24 readings fall inside its range.

**This covers GPU energy only, on one server.** The benchmark did not measure the rest of the server, so these runs do not count towards the [whole-server results](MLPerf%20power%20validation.md).

| Workload | Runs | Typical error | Average ratio | Inside range | Rank agreement |
|---|---:|---:|---:|---:|---:|
| Chat | 12 | 1.58× | 1.20× | 8 of 12 | 0.92 |
| Code completion | 12 | 1.50× | 0.88× | 10 of 12 | 0.83 |

Average ratio is estimate divided by reading, so above 1 means too high. Rank agreement is Spearman's correlation: 1 means the models are in the same order.

### Request-only energy sensitivity

The headline uses the paper's steady-state figure. Using request-only GPU energy per token (`cycle_j × request_kj ÷ cycle_kj`), typical error across all 24 runs is **1.46×** (vs 1.54× steady-state) and **21 of 24** readings fall inside the default range (vs 18 of 24). We keep steady-state as the headline rather than switching after seeing the smaller error.

| Workload (request-only) | Runs | Typical error | Average ratio | Inside range | Rank agreement |
|---|---:|---:|---:|---:|---:|
| Chat | 12 | 1.46× | 0.99× | 10 of 12 | 0.92 |
| Code completion | 12 | 1.47× | 0.86× | 11 of 12 | 0.86 |

## Every run

| Model | Workload | Measured J/token | Default low / mid / high | Default ÷ measured | Estimate built from |
|---|---|---:|---|---:|---|
| Hy3 | Chat | 0.852 | 1.18 / 2.06 / 9.22 | 2.42 | Similar architecture benchmark (H100) |
| MiniMax-M3 | Chat | 1.202 | 1.37 / 2.39 / 10.72 | 1.99 | Similar architecture benchmark (H100) |
| Llama 4 Maverick | Chat | 0.634 | 0.62 / 1.13 / 3.05 | 1.78 | Modelled expert routing |
| MiMo-V2.5 | Chat | 0.947 | 0.92 / 1.61 / 7.22 | 1.70 | Similar architecture benchmark (H100) |
| Mistral Medium 3.5 | Chat | 0.747 | 0.79 / 1.24 / 2.68 | 1.66 | Hardware and model estimate |
| gpt-oss-120b | Chat | 0.323 | 0.28 / 0.47 / 1.81 | 1.45 | Hardware-scaled InferenceX benchmark (H200) |
| Granite 4.2 | Chat | 0.253 | 0.19 / 0.29 / 0.62 | 1.15 | Hardware and model estimate |
| Qwen3.5-397B | Chat | 1.100 | 0.67 / 1.24 / 6.73 | 1.13 | Matched InferenceX benchmark (H100) |
| Gemma 4 31B | Chat | 0.516 | 0.28 / 0.47 / 1.14 | 0.90 | Hardware and model estimate |
| GLM-5.3-Flash | Chat | 2.068 | 1.06 / 1.86 / 8.31 | 0.90 | Similar architecture benchmark (H100) |
| Ling 3.0 Flash | Chat | 0.710 | 0.33 / 0.57 / 2.56 | 0.80 | Similar architecture benchmark (H100) |
| Sarashina 2.2 | Chat | 0.156 | 0.03 / 0.04 / 0.11 | 0.29 | Hardware and model estimate |
| Hy3 | Code completion | 1.494 | 1.52 / 2.55 / 9.85 | 1.71 | Similar architecture benchmark (H100) |
| MiniMax-M3 | Code completion | 1.978 | 1.75 / 2.92 / 11.30 | 1.48 | Similar architecture benchmark (H100) |
| Llama 4 Maverick | Code completion | 1.025 | 0.73 / 1.30 / 3.29 | 1.27 | Modelled expert routing |
| gpt-oss-120b | Code completion | 0.447 | 0.40 / 0.55 / 2.02 | 1.23 | Hardware-scaled InferenceX benchmark (H200) |
| Mistral Medium 3.5 | Code completion | 1.520 | 1.18 / 1.81 / 3.54 | 1.19 | Hardware and model estimate |
| MiMo-V2.5 | Code completion | 1.770 | 1.20 / 2.01 / 7.73 | 1.14 | Similar architecture benchmark (H100) |
| GLM-5.3-Flash | Code completion | 2.771 | 1.37 / 2.30 / 8.85 | 0.83 | Similar architecture benchmark (H100) |
| Granite 4.2 | Code completion | 0.702 | 0.38 / 0.57 / 1.04 | 0.81 | Hardware and model estimate |
| Gemma 4 31B | Code completion | 1.129 | 0.51 / 0.80 / 1.65 | 0.71 | Hardware and model estimate |
| Qwen3.5-397B | Code completion | 2.579 | 0.92 / 1.66 / 7.50 | 0.64 | Matched InferenceX benchmark (H100) |
| Ling 3.0 Flash | Code completion | 1.377 | 0.43 / 0.72 / 2.79 | 0.52 | Similar architecture benchmark (H100) |
| Sarashina 2.2 | Code completion | 0.301 | 0.05 / 0.08 / 0.15 | 0.26 | Hardware and model estimate |

## Why the default fell in January 2027

InferenceX tests each chip at many loads. The default used to take the median over all of them, and many of those serve few users fast. It now takes the reading at 64 requests at once, the load we say we assume. On these runs the average ratio went from 1.40 to 1.03 and typical error from 1.87 to 1.54 times. We knew these readings before making the change, so this is not a blind test.

gpt-oss-120b moved most. The measured table has no H100 row for it, so the estimator scales one from the H200, where the reading falls from 0.75 J/token at the median to 0.32 at 64 requests. The default was 2.5 to 3.3 times Tsinghua's reading and is now 1.2 to 1.4 times. ML.ENERGY reads 0.27 on H100s at 64 sequences and 0.22 at 128. Against its 10 runs with 16 to 256 requests at once, the average ratio went from 3.6 to 1.5.

Before that, until December 2026, the estimator scaled this model from a 4-bit run on an AMD MI325X, which reads 1.77 J/token at the median. That chip handles 4-bit weights in software, so its run now only answers for its own chip.

Without gpt-oss-120b, typical error is 1.56 times.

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
