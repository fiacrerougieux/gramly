# Gramly against every public MLPerf LLM power run

On 21 saturated whole-server runs across 6 systems, the estimate before fleet idle averaged **3.77 times** the measured energy per output token, weighting each system equally (95% interval 2.4 to 6.0). Weighting each run equally gives 3.90 times. Single runs ranged from 1.45 to 10.2 times. The reported energy range contained **1/21** measurements.

Every scored run is a busy eight-GPU NVIDIA server running TensorRT-LLM. On a [lightly loaded server](Light%20load%20validation.md) the error runs the other way.

| Set | Runs | Systems | Mean ratio | Range | In band | System mean (95% interval) |
|---|---:|---:|---:|---|---:|---|
| **Chat models** | 21 | 6 | 3.90× | 1.45 to 10.17 | 1/21 | 3.77× (2.4 to 6.0) |
| Same runs with fleet idle (sensitivity only) | 21 | 6 | 4.33× | 1.61 to 11.29 | 1/21 | 4.18× (2.6 to 6.7) |
| Of which the frozen 18-run suite | 18 | 5 | 3.90× | 1.45 to 10.17 | 1/18 | 3.90× (2.1 to 7.2) |
| GPT-J, tokens as credited | 12 | 5 | 0.46× | 0.21 to 0.71 | 5/12 | 0.48× (0.3 to 0.7) |
| GPT-J, counting four beams | 12 | 5 | 0.99× | 0.45 to 1.51 | 11/12 | 1.03× (0.7 to 1.5) |

Except for the sensitivity row, ratios divide the midpoint before fleet idle (batch 64) by measured AC joules per output token. Means are geometric. The nominal t interval assumes independent system log means. Shared workloads and software limit transfer to other servers. Leaving one system out at a time gives 3.44× to 4.38×. The 21 runs use 7 distinct prediction triples. The benchmark supplies hardware and precision. Adding idle tests the allowance but cannot validate it on a busy run.

## By system

| System | Runs | Mean ratio |
|---|---:|---:|
| Dell PowerEdge XE9680 | 2 | 3.19× |
| Fujitsu PRIMERGY CDI (H100 NVL) | 6 | 5.05× |
| Lenovo SR680a V3 B200 | 3 | 5.96× |
| Lenovo SR780a V3 B200 | 4 | 1.78× |
| NVIDIA DGX-H100 | 2 | 3.26× |
| NVIDIA H200-SXM x8 | 4 | 5.15× |

Dell and NVIDIA ran the same GPU, model and power cap in v4.0, so their meters can be compared:

| Mode | NVIDIA J/token | Dell J/token | Difference |
|---|---:|---:|---:|
| Offline | 0.3353 | 0.3347 | -0.2% |
| Server | 0.3815 | 0.3995 | +4.7% |

## Other estimators on the same runs

| Method | Typical error | Geometric bias | Within 2× | Worst |
|---|---:|---:|---:|---:|
| Gramly loaded-server forecast | 1.34× | 0.77× | 21/21 | 1.7× |
| EcoLogits (JOSS 2025) | 2.84× | 2.81× | 2/21 | 4.9× |
| green-ai | 2.87× | 2.85× | 2/21 | 4.9× |
| Gramly default | 3.90× | 3.90× | 3/21 | 10.2× |

The loaded-server forecast uses 163 reference speeds and excludes every vendor that supplied a metered run. Dell now supplies two, so its reference speeds are removed here. The frozen 18-run suite and the shipped server profiles keep them.

## Chat model runs

| Round | System | Workload | Mode | AC W | Output tokens/s | J/token | Default low / mid / high | Ratio | In 18 |
|---|---|---|---|---:|---:|---:|---|---:|---|
| v4.0 | NVIDIA DGX-H100 | llama2-70b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Offline/performance/run_1) | 5,888 | 17,562 | 0.3353 | 0.744 / 1.165 / 2.486 | 3.48× | yes |
| v4.0 | NVIDIA DGX-H100 | llama2-70b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/llama2-70b-99.9/Server/performance/run_1) | 5,909 | 15,487 | 0.3815 | 0.744 / 1.165 / 2.486 | 3.05× | yes |
| v4.1 | NVIDIA H200-SXM x8 | llama2-70b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99.9/Offline/performance/run_1) | 6,153 | 25,262 | 0.2436 | 0.629 / 0.991 / 2.130 | 4.07× | yes |
| v4.1 | NVIDIA H200-SXM x8 | llama2-70b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/llama2-70b-99.9/Server/performance/run_1) | 6,280 | 23,113 | 0.2717 | 0.629 / 0.991 / 2.130 | 3.65× | yes |
| v4.1 | NVIDIA H200-SXM x8 | mixtral-8x7b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Offline/performance/run_1) | 6,155 | 48,988 | 0.1256 | 0.419 / 0.898 / 2.686 | 7.14× | yes |
| v4.1 | NVIDIA H200-SXM x8 | mixtral-8x7b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/mixtral-8x7b/Server/performance/run_1) | 6,175 | 45,497 | 0.1357 | 0.419 / 0.898 / 2.686 | 6.61× | yes |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | llama2-70b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/llama2-70b-99.9/Offline/performance/run_1) | 4,952 | 18,085 | 0.2738 | 0.744 / 1.165 / 2.486 | 4.26× | yes |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | llama2-70b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/llama2-70b-99.9/Server/performance/run_1) | 4,994 | 16,849 | 0.2964 | 0.744 / 1.165 / 2.486 | 3.93× | yes |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | llama2-70b-interactive | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/llama2-70b-interactive-99.9/Offline/performance/run_1) | 4,852 | 15,553 | 0.3120 | 0.744 / 1.165 / 2.486 | 3.74× | yes |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | llama2-70b-interactive | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/llama2-70b-interactive-99.9/Server/performance/run_1) | 4,958 | 11,041 | 0.4490 | 0.744 / 1.165 / 2.486 | 2.60× | yes |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | mixtral-8x7b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/mixtral-8x7b/Offline/performance/run_1) | 4,970 | 37,714 | 0.1318 | 0.625 / 1.340 / 3.849 | 10.17× | yes |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | mixtral-8x7b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/mixtral-8x7b/Server/performance/run_1) | 5,076 | 37,934 | 0.1338 | 0.625 / 1.340 / 3.849 | 10.01× | yes |
| v5.1 | Lenovo SR680a V3 B200 | llama2-70b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR680a_V3_B200SXMx8_TRT/llama2-70b-99.9/Offline/performance/run_1) | 10,401 | 102,909 | 0.1011 | 0.375 / 0.619 / 1.156 | 6.13× | yes |
| v5.1 | Lenovo SR680a V3 B200 | llama2-70b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR680a_V3_B200SXMx8_TRT/llama2-70b-99/Server/performance/run_1) | 10,442 | 99,159 | 0.1053 | 0.375 / 0.619 / 1.156 | 5.88× | yes |
| v5.1 | Lenovo SR780a V3 B200 | llama3.1-405b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR780a_V3_B200SXMx8_TRT/llama3.1-405b/Offline/performance/run_1) | 9,892 | 1,637 | 6.0422 | 6.659 / 11.109 / 19.092 | 1.84× | yes |
| v5.1 | Lenovo SR780a V3 B200 | llama3.1-405b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR780a_V3_B200SXMx8_TRT/llama3.1-405b/Server/performance/run_1) | 9,566 | 1,249 | 7.6588 | 6.659 / 11.109 / 19.092 | 1.45× | yes |
| v5.1 | Lenovo SR780a V3 B200 | llama3.1-8b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR780a_V3_B200SXMx8_TRT/llama3.1-8b/Offline/performance/run_1) | 9,436 | 146,960 | 0.0642 | 0.078 / 0.130 / 0.229 | 2.02× | yes |
| v5.1 | Lenovo SR780a V3 B200 | llama3.1-8b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR780a_V3_B200SXMx8_TRT/llama3.1-8b/Server/performance/run_1) | 9,011 | 128,689 | 0.0700 | 0.078 / 0.130 / 0.229 | 1.86× | yes |
| v4.0 | Dell PowerEdge XE9680 | llama2-70b | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/Dell/results/XE9680_H100_SXM_80GBx8_TRT_MaxQ/llama2-70b-99.9/Offline/performance/run_1) | 5,722 | 17,099 | 0.3347 | 0.744 / 1.165 / 2.486 | 3.48× | new |
| v4.0 | Dell PowerEdge XE9680 | llama2-70b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/Dell/results/XE9680_H100_SXM_80GBx8_TRT_MaxQ/llama2-70b-99.9/Server/performance/run_1) | 5,741 | 14,370 | 0.3995 | 0.744 / 1.165 / 2.486 | 2.92× | new |
| v5.1 | Lenovo SR680a V3 B200 | llama2-70b | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR680a_V3_B200SXMx8_TRT/llama2-70b-99.9/Server/performance/run_1) | 10,435 | 99,204 | 0.1052 | 0.375 / 0.619 / 1.156 | 5.89× | new |

The Lenovo Server run at the 99.9% accuracy target is a separate run from the 99% one, with its own meter log. `scripts/refresh_mlperf.py` treats the two as duplicates, so `data/mlperf_power.json` omits it.

## GPT-J runs, kept apart

MLPerf GPT-J generates [four beams](https://raw.githubusercontent.com/mlcommons/inference/v4.1/language/gpt-j/backend_PyTorch.py) and credits one. The default ignores beams, so its high bias and the missing beams cancel. **Do not cite these runs as evidence that the default is accurate.** Tokens are LoadGen's fixed 69 per sample, not observed counts. We assume 750 input tokens.

| Round | System | Mode | AC W | J/credited token | Ratio | Ratio with beams |
|---|---|---|---:|---:|---:|---:|
| v3.1 | NVIDIA DGX-H100 | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v3.1/f7b504d40dfb65180fe59438d4b4d6f9f8598647/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/gptj-99.9/Offline/performance/run_1) | 3,805 | 0.8550 | 0.28× | 0.60× |
| v3.1 | NVIDIA DGX-H100 | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v3.1/f7b504d40dfb65180fe59438d4b4d6f9f8598647/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/gptj-99.9/Server/performance/run_1) | 3,831 | 1.1361 | 0.21× | 0.45× |
| v3.1 | Gigabyte G482-Z54 H100-PCIe | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v3.1/f7b504d40dfb65180fe59438d4b4d6f9f8598647/closed/NVIDIA/results/H100-PCIe-80GBx8_TRT_MaxQ/gptj-99.9/Offline/performance/run_1) | 2,195 | 0.6291 | 0.38× | 0.81× |
| v3.1 | Gigabyte G482-Z54 H100-PCIe | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v3.1/f7b504d40dfb65180fe59438d4b4d6f9f8598647/closed/NVIDIA/results/H100-PCIe-80GBx8_TRT_MaxQ/gptj-99.9/Server/performance/run_1) | 2,187 | 0.8007 | 0.30× | 0.64× |
| v4.0 | Dell PowerEdge XE9680 | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/Dell/results/XE9680_H100_SXM_80GBx8_TRT_MaxQ/gptj-99.9/Offline/performance/run_1) | 4,612 | 0.3842 | 0.62× | 1.33× |
| v4.0 | Dell PowerEdge XE9680 | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/Dell/results/XE9680_H100_SXM_80GBx8_TRT_MaxQ/gptj-99.9/Server/performance/run_1) | 4,596 | 0.4454 | 0.53× | 1.14× |
| v4.0 | NVIDIA DGX-H100 | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/gptj-99.9/Offline/performance/run_1) | 4,791 | 0.3881 | 0.61× | 1.31× |
| v4.0 | NVIDIA DGX-H100 | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/NVIDIA/results/DGX-H100_H100-SXM-80GBx8_TRT_MaxQ/gptj-99.9/Server/performance/run_1) | 4,834 | 0.4686 | 0.51× | 1.09× |
| v4.1 | NVIDIA H200-SXM x8 | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/gptj-99.9/Offline/performance/run_1) | 4,775 | 0.3646 | 0.56× | 1.19× |
| v4.1 | NVIDIA H200-SXM x8 | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v4.1/198fc46799b3328b36ee4bcbdebfa2db5a8e6183/closed/NVIDIA/results/H200-SXM-141GBx8_TRT_MaxQ/gptj-99.9/Server/performance/run_1) | 4,723 | 0.4036 | 0.50× | 1.07× |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/gptj-99.9/Offline/performance/run_1) | 4,972 | 0.3367 | 0.71× | 1.51× |
| v5.0 | Fujitsu PRIMERGY CDI (H100 NVL) | [Server](https://raw.githubusercontent.com/mlcommons/inference_results_v5.0/0bc17ab3f4b33f730d7869e04cc29cb70835e513/closed/Fujitsu/results/H100-NVL-94GBx8_TRT/gptj-99.9/Server/performance/run_1) | 5,010 | 0.3375 | 0.71× | 1.51× |

Two desktop runs have no GPU profile and are not scored:

| System | Mode | Batch | AC W | J/credited token |
|---|---|---:|---:|---:|
| PCSPECIALIST RTX 4090 | [Offline](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/CTuning/results/PCSPECIALIST_AMD_AM5_PC_with_Nvidia_RTX_4090-nvidia_original-gpu-tensorrt-vdefault-default_config/gptj-99.9/offline/performance/run_1) | 7 | 543 | 1.688 |
| PCSPECIALIST RTX 4090 | [SingleStream](https://raw.githubusercontent.com/mlcommons/inference_results_v4.0/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/CTuning/results/PCSPECIALIST_AMD_AM5_PC_with_Nvidia_RTX_4090-nvidia_original-gpu-tensorrt-vdefault-default_config/gptj-99.9/singlestream/performance/run_1) | 1 | 440 | 5.064 |

## Limits

- Power is the mean of the total AC channel inside the LoadGen power window. Rounds 3.1 and the desktop runs log no per-supply channels, so the channel-sum check does not apply to them.
- H100 PCIe and H100 NVL use the H100 profile as a proxy.
- Prompt lengths and active batch are not in the logs. Token shapes follow `scripts/serving_candidate.py`. Real requests are often shaped differently: see [request patterns](Request%20patterns.md).
- With this few systems the interval is a rough guide. More runs on the same servers would not narrow it.
- MLPerf rounds 6.0 and 6.1 contain no LLM power results.

The [run data](../data/mlperf_power_runs.json) pins each source commit and log hash (Apache-2.0, MLCommons). Run `python3 scripts/validate_mlperf_power.py --logs DIR --download --check` to recompute it from the raw logs.
