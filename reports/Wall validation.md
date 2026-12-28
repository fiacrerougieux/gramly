# Gramly against whole-server electricity measurements

On six power-limited eight-GPU runs, the estimate before fleet idle was **3.05–7.14 times** measured AC joules per output token. The reported energy range contained **0/6** measurements. These are optimised benchmark systems. Applying a single correction to interactive use would go beyond the evidence.

## What the meters recorded

| Configuration | Mode | Samples | AC W | Output tokens/s | J/output token | Wh/request |
|---|---|---:|---:|---:|---:|---:|
| H100 llama2-70b | Offline | 723 | 5888.2 | 17,561.6 | 0.3353 | 0.0272 |
| H100 llama2-70b | Server | 950 | 5908.8 | 15,487.5 | 0.3815 | 0.0309 |
| H200 llama2-70b | Offline | 3116 | 6153.0 | 25,262.1 | 0.2436 | 0.0197 |
| H200 llama2-70b | Server | 2500 | 6280.2 | 23,113.1 | 0.2717 | 0.0220 |
| H200 mixtral-8x7b | Offline | 2592 | 6154.8 | 48,987.9 | 0.1256 | 0.0051 |
| H200 mixtral-8x7b | Server | 2424 | 6174.9 | 45,496.9 | 0.1357 | 0.0055 |

Use the total AC channel within each LoadGen power window, checking it against the channel sum and checking one-second sample spacing. Divide mean watts by measured output throughput, using completed throughput for Server. Wh/request uses completed samples per second. Requests differ in length and difficulty. Neither metric measures successful work or facility cooling.

## Does the power limit explain the discrepancy?

| Configuration | Mode | Cap W/GPU | Reference W | Capped W | Capped error |
|---|---|---:|---:|---:|---:|
| H100 llama2-70b | Offline | 450 | 7702 | 6060 | +2.9% |
| H100 llama2-70b | Server | 450 | 7702 | 6060 | +2.6% |
| H200 llama2-70b | Offline | 500 | 7702 | 6600 | +7.3% |
| H200 llama2-70b | Server | 500 | 7702 | 6600 | +5.1% |
| H200 mixtral-8x7b | Offline | 500 | 7702 | 6600 | +7.2% |
| H200 mixtral-8x7b | Server | 500 | 7702 | 6600 | +6.9% |

The standalone server-power check uses the existing host base plus eight times the GPU slope times 86% of rated board power. The alternative clips expected GPU draw at the published limit. This assumes the cap binds. Actual GPU draw is unavailable. This is a diagnostic using the server coefficients, separate from the per-token calculation below.

## How far are the current energy estimates from the meter?

| Configuration | Mode | Measured J/token | Default low / mid / high | Mid ÷ measured | Mid at 256 | Configured limit | Mid at limit |
|---|---|---:|---|---:|---:|---:|---:|
| H100 llama2-70b | Offline | 0.335 | 0.742 / 1.164 / 2.483 | 3.47× | 0.897 | 896 | 0.834 |
| H100 llama2-70b | Server | 0.382 | 0.742 / 1.164 / 2.483 | 3.05× | 0.897 | 1024 | 0.831 |
| H200 llama2-70b | Offline | 0.244 | 0.629 / 0.990 / 2.129 | 4.06× | 0.764 | 806 | 0.712 |
| H200 llama2-70b | Server | 0.272 | 0.629 / 0.990 / 2.129 | 3.64× | 0.764 | 896 | 0.710 |
| H200 mixtral-8x7b | Offline | 0.126 | 0.418 / 0.897 / 2.685 | 7.14× | 0.483 | 3072 | 0.356 |
| H200 mixtral-8x7b | Server | 0.136 | 0.418 / 0.897 / 2.685 | 6.61× | 0.483 | 1200 | 0.374 |

Run the current estimate_it_energy function without refitting, idle uplift, cache reuse or PUE. Use FP8, the reported hardware, a 70B dense proxy for Llama 2 and Gramly’s Mixtral routing model. Use mean generated length inferred from the two throughput metrics, rounded to whole tokens. The primary input length is a 500-token assumption. Configured batch limits are upper settings. The actual active batch is unknown.

Across 0, 256, 500 and 1,024 assumed input tokens and the three batch choices per run, the smallest midpoint-to-meter ratio was **1.60×**. Zero input is an artificial stress case. These scenarios have no assigned probabilities.

## Can a larger batch alone close the gap?

The current midpoint has a mathematical lower bound. Even if the cost of reading weights per token tends to zero and prompt processing is free, the compute term remains. The context adjustment retains at least 85% of base decode energy. Multiply 0.85 by the H100 compute coefficient, active billions of parameters, the MoE scale where applicable, the IT/GPU ratio and the hardware midpoint. This bounds the current parametric midpoint with speculation and idle uplift off. It is neither a physical limit nor the lower end of the reported uncertainty range.

| Configuration | Minimum possible midpoint J/token | Highest measured J/token | Floor ÷ highest measured |
|---|---:|---:|---:|
| H100 llama2-70b | 0.5385 | 0.3815 | 1.41× |
| H200 llama2-70b | 0.4577 | 0.2717 | 1.68× |
| H200 mixtral-8x7b | 0.2327 | 0.1357 | 1.71× |

All three floors exceed both observations in their group. Batch size alone cannot bring these midpoints into agreement. Test the fixed compute term and its dependence on precision, runtime and hardware in a separate dataset before changing it.

## Interpretation and provenance

The hardware limit matters for watts. Accurate J/token also requires throughput at the observed operating point. The logs cannot isolate errors due to throughput, active batch, host overhead, precision or runtime. Collect synchronised GPU counters, AC power, scheduler activity and actual token lengths before recalibrating. Do not extrapolate these results to B300 or derive a causal difference between GPU generations.

The four Llama results revisit earlier project research notes. The two Mixtral runs extend that comparison. Each pair shares a platform and workload. Treat these as case studies, with no independent replications. The results are local calculations from MLCommons Inference Power submissions. No model coefficients changed.

- H100 llama2-70b Offline [meter](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Offline/performance/run_1/spl.txt), [timing](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Offline/performance/run_1/mlperf_log_detail.txt), [throughput](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Offline/performance/run_1/mlperf_log_summary.txt), [configuration](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/configs/llama2-70b/Offline/__init__.py)
- H100 llama2-70b Server [meter](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Server/performance/run_1/spl.txt), [timing](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Server/performance/run_1/mlperf_log_detail.txt), [throughput](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Server/performance/run_1/mlperf_log_summary.txt), [configuration](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/configs/llama2-70b/Server/__init__.py)
- H200 llama2-70b Offline [meter](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99/Offline/performance/run_1/spl.txt), [timing](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99/Offline/performance/run_1/mlperf_log_detail.txt), [throughput](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99/Offline/performance/run_1/mlperf_log_summary.txt), [configuration](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/configs/llama2-70b/Offline/__init__.py)
- H200 llama2-70b Server [meter](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99/Server/performance/run_1/spl.txt), [timing](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99/Server/performance/run_1/mlperf_log_detail.txt), [throughput](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99/Server/performance/run_1/mlperf_log_summary.txt), [configuration](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/configs/llama2-70b/Server/__init__.py)
- H200 mixtral-8x7b Offline [meter](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Offline/performance/run_1/spl.txt), [timing](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Offline/performance/run_1/mlperf_log_detail.txt), [throughput](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Offline/performance/run_1/mlperf_log_summary.txt), [configuration](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/configs/mixtral-8x7b/Offline/__init__.py)
- H200 mixtral-8x7b Server [meter](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Server/performance/run_1/spl.txt), [timing](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Server/performance/run_1/mlperf_log_detail.txt), [throughput](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Server/performance/run_1/mlperf_log_summary.txt), [configuration](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/configs/mixtral-8x7b/Server/__init__.py)

The [derived snapshot](Wall%20measurements.json) includes file hashes and pinned commits. Run `python3 scripts/validate_wall.py --check` offline or add `--logs DIR --download` to verify the raw files in a fresh directory.
