# ML.ENERGY Benchmark / Leaderboard v3 as a measured source of dense-LLM energy per token

Researched 2026-12-05. All values below were read directly from machine-readable files unless marked **[derived]**. Raw files were downloaded with `curl`/`gh api` and parsed with stdlib Python. URL patterns:

- v3 leaderboard JSON: `https://raw.githubusercontent.com/ml-energy/leaderboard/master/public/data/models/<org>__<model>__<task>.json`. Index: `.../public/data/index.json`. Repo HEAD is `2bdd007` (2026-09-23). `index.json` says `"last_updated": "2026-02-16"`.
- v2 leaderboard JSON: `https://raw.githubusercontent.com/ml-energy/leaderboard-v2/master/data/llm_text_generation/chat/<GPU>/<org>/<model>/bs<N>+tp<T>+pp1.json`

---

## Q1. Where is the v3 data published, is there a raw file or API, and what licence applies?

### Takeaway
There are now three open machine-readable paths:
1. **Ungated JSON in the leaderboard GitHub repo.** This holds every stable configuration per model and task.
2. **A Hugging Face parquet plus raw per-run JSON dataset.** It is Apache-2.0 but behind an automatic access gate.
3. **The `mlenergy-data` Python toolkit**, which loads the HF dataset.

The dataset and toolkit are explicitly **Apache-2.0**. The leaderboard repo has no LICENSE file, but it only republishes the Apache-2.0 HF data. This closes the earlier "no bulk download / no licence" gap.

### Cited Findings
- The `ml-energy/leaderboard` repo (web app, no LICENSE file per the GitHub API) ships the compiled data at `public/data/index.json`, `public/data/models/*.json` (one file per model×task) and `public/data/tasks/*.json`. Files can be fetched without authentication from the `master` branch. — [GitHub tree](https://github.com/ml-energy/leaderboard/tree/master/public/data)
- The leaderboard README says the data is built with `uv run --with mlenergy-data scripts/build_data.py --output-dir public/data` from the ML.ENERGY Benchmark data. — [leaderboard README](https://github.com/ml-energy/leaderboard)
- Each model JSON has these model-level fields: `model_id`, `task`, `architecture`, `weight_precision`, `activated_params_billions`, `total_params_billions`. It then has a `configurations[]` list. Each configuration has `gpu_model`, `num_gpus`, `parallelization{tensor_parallel, expert_parallel, data_parallel}`, `max_num_seqs`, `avg_batch_size`, `energy_per_token_joules`, `energy_per_request_joules`, `avg_output_len`, `avg_power_watts`, `output_throughput_tokens_per_sec`, `median/p90/p95/p99_itl_ms` and `output_length_distribution`. There is **no input or prompt length field** in this JSON. — [Llama-3.1-8B JSON](https://raw.githubusercontent.com/ml-energy/leaderboard/master/public/data/models/meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json)
- The data README says: "Actual data are stored in Hugging Face Hub: `ml-energy/benchmark-v3`… This repository contains the toolkit code, not the data itself." Install with `pip install mlenergy-data`. — [ml-energy/data README](https://github.com/ml-energy/data)
- The HF dataset `ml-energy/benchmark-v3` is tagged `license:apache-2.0` with `gated: auto`, meaning access is approved automatically. The gate form asks for "Organization" and "Country". The data is in `runs/llm.parquet` and `runs/diffusion.parquet`. Created 2026-02-16, last modified 2026-10-30. — [HF API](https://huggingface.co/api/datasets/ml-energy/benchmark-v3), [dataset page](https://huggingface.co/datasets/ml-energy/benchmark-v3)
- The dataset card ends with "## License Apache-2.0". The `data_publishing/LICENSE` file is the Apache License 2.0 text. — [DATASET_CARD.md](https://github.com/ml-energy/data/blob/master/data_publishing/DATASET_CARD.md), [LICENSE](https://github.com/ml-energy/data/blob/master/data_publishing/LICENSE)
- The toolkit's skill doc says the HF dataset holds "parquet summaries plus per-run raw JSONs". The LLM run record has 38 public fields, including `prompt_tokens`, `total_output_tokens`, `completed_requests` and `request_throughput_req_per_sec`. Per-run raw `results.json` and `prometheus.json` files can be downloaded through the toolkit. — [SKILL.md](https://github.com/ml-energy/data/blob/master/skills/mlenergy-data/SKILL.md)
- Code licences: `ml-energy/benchmark` is Apache-2.0, `ml-energy/data` is Apache-2.0, `ml-energy/zeus` is Apache-2.0 and `ml-energy/leaderboard-v2` is Apache-2.0. `ml-energy/leaderboard` has no licence (GitHub API returned null). — [GitHub org repos API](https://github.com/ml-energy)
- Catalog counts: 838 stable LLM runs out of 1,138 total (about 300 marked unstable), plus 1,020 diffusion runs. — [DATA_CATALOG.md](https://github.com/ml-energy/data/blob/master/skills/mlenergy-data/references/DATA_CATALOG.md)
- arXiv 2601.22076 ("Where Do the Joules Go? Diagnosing Inference Energy Consumption", Chung, Wu, Ma, Chowdhury; v1 29 Jan 2026, v2 30 Jan 2026) is the v3 paper. It covers 46 models, 7 tasks and 1,858 configurations on H100 and B200. The arXiv comment says "The ML.ENERGY Leaderboard v3.0 is open". — [arXiv abs](https://arxiv.org/abs/2601.22076)

### Inferences
- For a stdlib-only estimator, the leaderboard GitHub JSON is the easiest path: no token, plain JSON, and a pinnable commit SHA. The HF parquet is needed only for `prompt_tokens` (input lengths), unstable runs, or power timelines. Reading parquet needs pyarrow/pandas or the toolkit, so it would be an offline build step, not a runtime dependency.
- Attribution under Apache-2.0: keep the licence notice and cite the requested BibTeX. Redistributing derived numbers in the repo is allowed.

### Gaps
- I did not download the HF parquet: no `HF_TOKEN` was available in this environment. Average **prompt (input) token counts** per run are therefore unverified. They exist in the parquet as `prompt_tokens`.
- The leaderboard GitHub repo itself has no LICENSE file. Licensing rests on the upstream HF dataset's Apache-2.0 declaration.

---

## Q2. Measured values for dense models (and gpt-oss)

### Takeaway
v3 has dense measurements for Llama-3.1-8B, Llama-3.1-70B, Llama-3.3-70B, Llama-3.1-405B (BF16 and FP8), Qwen3-8B/14B/32B and Gemma-3-12B/27B. All run on H100 and B200 with vLLM 0.11.1, BF16 unless noted, swept over batch size (`max_num_seqs` 8 to 4096). Llama-3.1-8B on 1×H100 (LM Arena chat) ranges from **0.4548 J/out-tok at batch 8** to **0.0702 J/out-tok at batch 512**. Llama-3.1-70B on 4×H100 ranges from **3.7587 J at batch 8** to **0.3731 J at batch 1024**. These are GPU-only figures.

### Cited Findings: full per-configuration rows for Llama (read directly)
Source files:
- [Llama-3.1-8B JSON](https://raw.githubusercontent.com/ml-energy/leaderboard/master/public/data/models/meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json)
- [Llama-3.1-70B JSON](https://raw.githubusercontent.com/ml-energy/leaderboard/master/public/data/models/meta-llama__Llama-3.1-70B-Instruct__lm-arena-chat.json)
- [Llama-3.3-70B JSON](https://raw.githubusercontent.com/ml-energy/leaderboard/master/public/data/models/meta-llama__Llama-3.3-70B-Instruct__lm-arena-chat.json)

Column meanings:
- J/tok = `energy_per_token_joules`
- J/req = `energy_per_request_joules`
- avgOut = `avg_output_len`
- W_avg = `avg_power_watts`, summed over all GPUs in the configuration
- tok/s = `output_throughput_tokens_per_sec`
- medITLms = median inter-token latency in ms
- Task is lm-arena-chat. Precision is bfloat16. TP is the tensor-parallel degree; EP=DP=1.

```
### meta-llama/Llama-3.1-8B-Instruct (8B dense, bf16)
gpu  nGPU TP maxseq avgbatch  J/tok   J/req   avgOut  W_avg   tok/s   medITLms
B200   1 1     8      8.0  0.3905   151.5   387.9     639     1637    4.57
B200   1 1    16     15.9  0.2423    99.1   409.0     667     2751    5.08
B200   1 1    32     31.8  0.1511    60.1   397.8     576     3810    6.35
B200   1 1    64     63.8  0.1103    43.0   389.7     617     5589    9.00
B200   1 1   128    127.5  0.0983    38.9   395.6     449     4570   26.66
B200   1 1   256    255.2  0.0705    28.2   399.5     540     7664   31.69
B200   1 1   512    510.6  0.0602    23.9   396.1     577     9571   50.23
B200   1 1  1024   1021.3  0.0549    21.7   395.6     600    10922   87.12
B200   1 1  2048   2042.9  0.0467    18.5   395.6     691    14799  124.86
H100   1 1     8      8.0  0.4548   176.8   388.7     486     1070    7.32
H100   1 1    16     16.0  0.2627   106.2   404.2     513     1954    7.91
H100   1 1    32     31.9  0.1651    64.4   390.3     560     3391    8.91
H100   1 1    64     63.9  0.1186    46.9   395.5     610     5147   11.50
H100   1 1    96     95.7  0.1029    40.4   392.8     644     6260   14.08
H100   1 1   128    127.6  0.0951    38.5   404.6     669     7037   16.48
H100   1 1   192    191.7  0.0837    33.2   396.8     688     8223   20.91
H100   1 1   256    255.2  0.0766    31.0   404.2     691     9010   26.13
H100   1 1   384    383.0  0.0742    29.3   394.3     687     9248   37.70
H100   1 1   512    510.9  0.0702    27.8   396.7     688     9806   47.41
H100   1 1   768    690.9  0.0713    28.4   397.4     685     9603   62.93

### meta-llama/Llama-3.1-70B-Instruct (70B dense, bf16)
B200   2 2     8      8.0  3.5693  1256.5   352.0    1698      476   16.36
B200   2 2    16     15.9  1.9027   684.3   359.7    1733      911   16.78
B200   2 2    32     31.9  1.0915   377.8   346.2    1735     1590   18.68
B200   2 2    64     63.8  0.6971   241.0   345.7    1811     2598   21.75
B200   2 2   128    127.7  0.4810   169.7   352.8    1913     3978   27.30
B200   2 2   256    255.3  0.3614   130.5   361.1    1942     5372   35.84
B200   2 2   512    510.5  0.2708    95.2   351.7    1932     7134   63.74
B200   2 2  1024   1021.5  0.2267    79.5   350.7    1938     8551  105.36
B200   2 2  1536   1407.3  0.2210    77.2   349.5    1919     8682  134.79
B200   2 2  2048   2041.9  0.1887    66.2   350.8    1907    10108  140.47
H100   4 4     8      8.0  3.7587  1315.5   350.0    1765      470   16.57
H100   4 4    16     16.0  2.0910   741.1   354.4    1804      863   17.70
H100   4 4    32     31.9  1.2069   423.1   350.6    1794     1487   20.05
H100   4 4    64     63.8  0.7972   280.6   352.0    2002     2511   22.43
H100   4 4    96     95.7  0.6478   231.6   357.5    2102     3244   25.36
H100   4 4   128    127.6  0.5634   202.2   358.9    2184     3876   27.87
H100   4 4   192    191.6  0.5140   183.6   357.2    2293     4461   33.70
H100   4 4   256    255.3  0.4790   167.2   349.0    2354     4915   39.84
H100   4 4   384    383.0  0.4406   160.3   363.9    2344     5319   55.12
H100   4 4   512    510.5  0.4210   147.4   350.1    2493     5921   73.89
H100   4 4   768    766.3  0.3896   136.9   351.4    2535     6507  103.64
H100   4 4  1024    898.5  0.3731   130.9   350.8    2548     6827  105.61

### meta-llama/Llama-3.3-70B-Instruct (70B dense, bf16)
B200   2 2     8      8.0  3.6168  1487.2   411.2    1701      470   16.62
B200   2 2    16     16.0  1.9215   779.4   405.6    1746      908   16.94
B200   2 2    32     31.9  1.0984   446.8   406.7    1758     1600   18.65
B200   2 2    64     63.8  0.6836   283.8   415.2    1815     2655   21.81
B200   2 2   128    127.7  0.4811   197.1   409.8    1912     3973   27.56
B200   2 2   256    255.5  0.3521   144.5   410.3    1942     5515   36.70
B200   2 2   512    510.6  0.2727   112.8   413.7    1930     7079   63.53
B200   2 2  1024   1021.6  0.2186    89.3   408.7    1935     8854  105.57
H100   4 4     8      8.0  3.8469  1572.8   408.8    1787      465   16.87
H100   4 4    16     16.0  2.1016   861.2   409.8    1839      875   17.56
H100   4 4    32     31.9  1.2491   515.8   412.9    1896     1518   19.86
H100   4 4    64     63.9  0.8223   336.2   408.8    2108     2564   22.34
H100   4 4    96     95.9  0.6708   281.9   420.3    2224     3315   25.38
H100   4 4   128    127.7  0.6036   248.3   411.4    2351     3895   27.76
H100   4 4   192    191.5  0.5400   219.5   406.4    2461     4558   33.61
H100   4 4   256    255.5  0.4911   203.0   413.3    2519     5130   39.06
H100   4 4   384    382.9  0.4437   181.2   408.3    2511     5658   53.85
H100   4 4   512    510.8  0.4251   175.8   413.6    2491     5858   73.59
H100   4 4   768    724.2  0.4231   174.9   413.4    2546     6018   97.54
```

### Cited Findings: other dense models, minimum and batch-64 points
- The J/out-tok values are read directly from each file. The µWh conversion and the ×1.4 IT conversion are **[derived]**: µWh = J/3.6, and IT = J × 1.4, the midpoint of the estimator's `IT_TO_GPU_RATIO_BAND` of 1.30–1.50.
- Files follow the pattern `.../public/data/models/<org>__<model>__<task>.json` from [the leaderboard repo](https://github.com/ml-energy/leaderboard/tree/master/public/data/models).

| Model (bf16 unless noted) | Task | GPUs | min J/out-tok @ max_num_seqs | J/out-tok @ bs64 | [derived] min µWh/tok | [derived] min ×1.4 IT J |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | lm-arena-chat | 1×H100 | 0.0702 @ 512 | 0.1186 | 19.5 | 0.098 |
| Llama-3.1-8B | lm-arena-chat | 1×B200 | 0.0467 @ 2048 | 0.1103 | 13.0 | 0.065 |
| Llama-3.1-70B | lm-arena-chat | 4×H100 TP4 | 0.3731 @ 1024 (avg batch 898.5) | 0.7972 | 103.6 | 0.522 |
| Llama-3.1-70B | lm-arena-chat | 2×B200 TP2 | 0.1887 @ 2048 | 0.6971 | 52.4 | 0.264 |
| Llama-3.3-70B | lm-arena-chat | 4×H100 TP4 | 0.4231 @ 768 | 0.8223 | 117.5 | 0.592 |
| Llama-3.3-70B | lm-arena-chat | 2×B200 TP2 | 0.2186 @ 1024 | 0.6836 | 60.7 | 0.306 |
| Llama-3.1-405B-FP8 | lm-arena-chat | 8×H100 TP8 | 2.0626 @ 256 | 3.0825 | 572.9 | 2.888 |
| Llama-3.1-405B-FP8 | lm-arena-chat | 4×B200 TP4 | 1.1467 @ 512 | 2.5613 | 318.5 | 1.605 |
| Llama-3.1-405B (bf16) | lm-arena-chat | 8×B200 TP8 | 1.0150 @ 4096 | 4.0822 | 282.0 | 1.421 |
| Qwen3-8B | lm-arena-chat | 1×H100 | 0.0721 @ 512 | 0.1192 | 20.0 | 0.101 |
| Qwen3-8B | lm-arena-chat | 1×B200 | 0.0531 @ 1536 | 0.1225 | 14.7 | 0.074 |
| Qwen3-8B | gpqa | 1×H100 | 0.2211 @ 96 | 0.2668 | 61.4 | 0.310 |
| Qwen3-8B | gpqa | 1×B200 | 0.1732 @ 128 | 0.2622 | 48.1 | 0.242 |
| Qwen3-14B | lm-arena-chat | 1×H100 | 0.1119 @ 256 | 0.1672 | 31.1 | 0.157 |
| Qwen3-14B | lm-arena-chat | 1×B200 | 0.0548 @ 2048 | 0.1669 | 15.2 | 0.077 |
| Qwen3-14B | gpqa | 1×H100 | 0.2796 @ 64 | 0.2796 | 77.7 | 0.391 |
| Qwen3-32B | lm-arena-chat | 2×H100 TP2 | 0.2285 @ 256 | 0.3671 | 63.5 | 0.320 |
| Qwen3-32B | lm-arena-chat | 1×H100 | 0.6240 @ 32 (largest stable) | n/a | 173.3 | 0.874 |
| Qwen3-32B | lm-arena-chat | 1×B200 | 0.1406 @ 384 | 0.3126 | 39.1 | 0.197 |
| Qwen3-32B | gpqa | 2×H100 TP2 | 0.5360 @ 64 | 0.5360 | 148.9 | 0.750 |
| Qwen3-32B | gpqa | 1×B200 | 0.3116 @ 128 | 0.4672 | 86.6 | 0.436 |
| Gemma-3-12B | lm-arena-chat | 1×H100 | 0.1661 @ 128 | 0.2008 | 46.1 | 0.233 |
| Gemma-3-12B | lm-arena-chat | 1×B200 | 0.0954 @ 512 | 0.1717 | 26.5 | 0.134 |
| Gemma-3-27B | lm-arena-chat | 2×H100 TP2 | 0.2895 @ 192 | 0.3880 | 80.4 | 0.405 |
| Gemma-3-27B | lm-arena-chat | 1×B200 | 0.1767 @ 256 | 0.2937 | 49.1 | 0.247 |
| gpt-oss-20b (MoE, mxfp4) | gpqa | 1×H100 | 0.0442 @ 1536 | 0.1023 | 12.3 | 0.062 |
| gpt-oss-20b (MoE, mxfp4) | gpqa | 1×B200 | 0.0284 @ 4096 | 0.0799 | 7.9 | 0.040 |
| gpt-oss-120b (MoE, mxfp4) | gpqa | 2×H100 TP2 | 0.0860 @ 2048 | 0.2980 | 23.9 | 0.121 |
| gpt-oss-120b (MoE, mxfp4) | gpqa | 1×H100 | 0.2676 @ 64 | 0.2676 | 74.3 | 0.375 |
| gpt-oss-120b (MoE, mxfp4) | gpqa | 1×B200 | 0.0397 @ 3072 | 0.1806 | 11.0 | 0.056 |

Workload output lengths:
- Average output lengths, read directly: lm-arena-chat is about 350–415 tokens for Llama, about 610–660 for Qwen3 (thinking) and about 710–730 for Gemma-3. GPQA is about 6,700–8,400 tokens for Qwen3 dense and about 1,600–2,600 for gpt-oss. — same JSON files
- GPQA J/tok is roughly 2–3× the chat J/tok at the same batch size (for example Qwen3-14B 1×H100 bs64: 0.2796 vs 0.1672). This is consistent with long outputs carrying large KV caches. — same JSON files
- The DATA_CATALOG lists dense coverage as Llama 3.1 8B, 70B and 405B (+FP8), Llama 3.3 70B, Qwen 3 8B, 14B and 32B, Gemma 3 12B and 27B, and Qwen 3 VL 8B and 32B. There is **no Mistral/Mixtral, Gemma 2, Qwen2.5, Phi or Llama-3.2** in v3. — [DATA_CATALOG.md](https://github.com/ml-energy/data/blob/master/skills/mlenergy-data/references/DATA_CATALOG.md)
- The paper cross-check matches the JSON. arXiv 2601.22076 §3.1 quotes Qwen 3 32B per-token energy at batch size 128 as 0.209 J for text conversation and 0.312 J for problem solving, on B200. The JSON gives 0.2086 and 0.3116. — [arXiv HTML v2](https://arxiv.org/html/2601.22076v2)

### Inferences
- **[derived]** Energy per token versus model size at matched batch size. At bs64 on H100, 8B is 0.1186 J and 70B on 4 GPUs is 0.7972 J, a ratio of about 6.7×. At each model's minimum, the ratio is 0.3731/0.0702 ≈ 5.3×. Both are below the 8.75× parameter ratio, partly because 70B uses 4 GPUs, which gives more aggregate memory bandwidth and a larger usable KV cache.
- **[derived]** B200 versus H100 at the minimum-energy point: Llama-8B uses 33% less energy on B200, Llama-70B (2×B200 vs 4×H100) 49% less, and Qwen3-14B chat 51% less. At small batch (bs8) B200 is **not** better for 8B: 0.3905 vs 0.4548 J. For 70B it is similar: 3.57 vs 3.76 J.
- **[derived]** Average GPU power per device at saturation is about 640–690 W on H100, close to the 700 W TDP. On B200 it reaches about 970 W in multi-GPU or large-model runs, but only about 450–690 W for 8B. So 8B on B200 is not power-saturated.
- **Anomaly.** Llama-3.1-8B on B200 at bs128 has lower throughput (4,570 tok/s) and lower power (449 W) than at bs64 (5,589 tok/s, 617 W). This looks like a scheduling or measurement artefact. Prefer interpolation across neighbours rather than single points.

### Gaps
- The leaderboard JSON has no input length or prompt token count, so J/out-tok cannot be split into prefill and decode from it alone. `prompt_tokens` and per-request `input_len` are in the gated HF parquet and raw results. I did not retrieve them.
- No v3 Mistral/Mixtral, Gemma 2 or Qwen2.5 data exists. Only v2 has these (see Q4).
- The leaderboard JSON lists only stable runs. Unstable runs, about 300 overall, need `LLMRuns.from_hf(stable_only=False)`.

---

## Q3. Measurement basis, operating point, and comparison with InferenceX "IT J/out-tok"

### Takeaway
ML.ENERGY v3 numbers are **GPU-only energy**: Zeus `gpu_energy`, summed over all GPUs in the configuration, from NVML counters. Each figure is taken over a **steady-state window at a fixed `max_num_seqs`** under continuous batching (vLLM 0.11.1), divided by **output tokens generated in that window**. CPU, DRAM, NIC and PUE are excluded. The leaderboard UI shows the **minimum-energy configuration under the user's latency slider**, not a fixed batch.

To compare with the estimator's IT J/out-tok, use these points:
- Multiply by the existing `IT_TO_GPU_RATIO_BAND` of 1.30–1.50.
- Choose a batch point that matches InferenceX's operating point.
- Remember that prefill energy for in-window arrivals is already inside the numerator.

### Cited Findings
- The benchmark code imports `from zeus.monitor import ZeusMonitor`. It opens `zeus_monitor.begin_window("steady_state")` and computes `steady_state_energy = sum(steady_state_mes.gpu_energy.values())` and `steady_state_energy_per_token = steady_state_energy / steady_state_tokens`. Here `steady_state_tokens` is the number of generated tokens between window start and end. — [benchmark.py](https://github.com/ml-energy/benchmark/blob/master/mlenergy/benchmark/llm/benchmark.py) (lines around 900–962)
- The steady-state window is defined in a docstring in the same file. The start is "When `max_num_seqs` requests have sent back their first output tokens, we assume the server has ramped up to its steady state". The end is "When `num_requests - max_num_seqs - 1` requests have completely finished". — [benchmark.py](https://github.com/ml-energy/benchmark/blob/master/mlenergy/benchmark/llm/benchmark.py)
- Per-request energy is computed as `steady_state_energy_per_token * output_len`, so `energy_per_request_joules` = J/tok × avg output length. It is not separately measured. — [benchmark.py](https://github.com/ml-energy/benchmark/blob/master/mlenergy/benchmark/llm/benchmark.py)
- The docs define `steady_state_energy` as "Total GPU energy consumption during steady state (Joules)" and say the steady-state window "excludes warmup/cooldown". — [docs/overview.md](https://github.com/ml-energy/benchmark/blob/master/docs/overview.md)
- The paper says "We focus on GPU energy, as AI accelerators account for 50–70% of datacenter power/energy". Energy per token is "steady-state total energy consumption by the number of tokens generated during steady state". It uses vLLM 0.11.1, BF16 by default, and H100 and B200 nodes with NVSwitch. — [arXiv 2601.22076 HTML](https://arxiv.org/html/2601.22076v2)
- Runtime: vLLM 0.11.1 for LLM/MLLM and xDiT 0.4.5 for diffusion ("For the ML.ENERGY Benchmark 3.0"). — [docs/overview.md](https://github.com/ml-energy/benchmark/blob/master/docs/overview.md)
- vLLM config for Llama-3.1-8B on H100: `async-scheduling: true`, `max-num-batched-tokens: 8192` (chunked prefill), `max-model-len: 20480`, `dtype: bfloat16`, `api-server-count: 3`. The sweep covers `max_num_seqs` [8…192] with 1 request repeat, [256, 384, 512] with 2 repeats, and [768, 1024] with 3 repeats. — [configs/vllm/lm-arena-chat/meta-llama/Llama-3.1-8B-Instruct/H100](https://github.com/ml-energy/benchmark/tree/master/configs/vllm/lm-arena-chat/meta-llama/Llama-3.1-8B-Instruct/H100)
- Input datasets: lm-arena-chat uses "LMArena Human Preference" prompts and gpqa uses GPQA diamond. The models generate their own outputs. — [docs/overview.md](https://github.com/ml-energy/benchmark/blob/master/docs/overview.md)
- `avg_power_watts` is "Average GPU power (W)". — [DATASET_CARD.md](https://github.com/ml-energy/data/blob/master/data_publishing/DATASET_CARD.md). **[derived check]** It equals J/tok × tok/s summed across GPUs. For example, Llama-8B H100 bs8 gives 0.4548 × 1070 ≈ 486 W, which matches the listed 486 W.
- Stability rule: a run is unstable if `steady_state_duration < 20s`, or `avg_batch_size / max_num_seqs < 0.85`, or a smaller batch in the same group was unstable. — [PITFALLS.md](https://github.com/ml-energy/data/blob/master/skills/mlenergy-data/references/PITFALLS.md)
- Leaderboard display: "one row per model: the lowest-energy config that satisfies the user's current latency-deadline and energy-budget sliders. It is *not* an aggregate… and *not* a canonical config". — [SKILL.md](https://github.com/ml-energy/data/blob/master/skills/mlenergy-data/SKILL.md)
- The toolkit authors warn that their logistic fits have 22–38% of groups with maximum residuals above 15%. They recommend "interpolating directly between measured batch sizes". — [PITFALLS.md](https://github.com/ml-energy/data/blob/master/skills/mlenergy-data/references/PITFALLS.md)
- The paper does not discuss PUE or facility overhead. It criticises batch-1 benchmarks (AI Energy Score) because GPU underutilisation "would inflate energy numbers". — [arXiv 2601.22076 HTML](https://arxiv.org/html/2601.22076v2)
- The estimator already defines `IT_TO_GPU_RATIO_BAND = (1.30, 1.40, 1.50)`, labelled "Whole-node IT / GPU-only ratio for normalizing gpu_measured InferenceX rows". Its InferenceX outputs are "IT J/out-tok (no PUE, no idle)". — `token_carbon.py` lines 50–52 and 498

### Inferences
- **Prefill inclusion [derived from code reading].** Under continuous batching with chunked prefill, new requests are admitted during the steady window as earlier ones finish. Their prefill compute therefore runs inside the window and is counted in the GPU energy, while the denominator counts only output tokens. So ML.ENERGY J/tok is an "all-in GPU J per output token" for a chat prompt mix. This is the same accounting style as InferenceX J/out-tok, so the estimator's separate FLOP prefill term should **not** be added on top when calibrating against these points. The alternative is to back out prefill using `prompt_tokens` from the parquet. The paper itself does not state explicitly whether prefill is included.
- **Conversion recipe.**
  - IT J/out-tok ≈ ML.ENERGY J/tok × 1.4 (band 1.3–1.5).
  - Wh/out-tok = that value / 3600.
  - No idle overhead applies, because the steady state is saturated at the given `max_num_seqs`.
- **Operating point choice.** InferenceX rows are throughput-per-GPU points at stated concurrency. Match on concurrency or `max_num_seqs`, or on an interactivity (ITL) target. Do not use ML.ENERGY minima blindly: those occur at batch 512–2048 with median ITL of 47–140 ms, which is slower than typical API serving. A defensible "typical serving" band for dense chat on H100 is roughly bs64–256 (median ITL 11–40 ms for 8B, 22–40 ms for 70B TP4). For example, Llama-3.1-8B H100 is 0.119 → 0.077 J (GPU-only) across that range, which is about 0.166 → 0.107 J IT at ×1.4. **[derived]**
- **Workload mismatch.** lm-arena-chat averages about 400 output tokens for Llama, with an unknown but short-ish prompt length (gap). InferenceX scenarios are 1k/1k and 8k/1k. ML.ENERGY points are therefore closer to "short chat" than to the 1k/1k scenario.
- **Calibration targets for the dense fallback [derived].** These H100 BF16 GPU-only anchors span bs64 to minimum:

  | Model | Configuration | J/out-tok, bs64 → minimum |
  |---|---|---|
  | 8B | 1 GPU | 0.119 → 0.070 |
  | 14B | 1 GPU | 0.167 → 0.112 |
  | 27B Gemma | TP2 | 0.388 → 0.290 |
  | 32B | TP2 | 0.367 → 0.229 |
  | 70B | TP4 | 0.797 → 0.373 |
  | 405B-FP8 | TP8 | 3.08 → 2.06 |

  Fitting J/tok ∝ active_params^k at bs64 over 8B→70B gives k ≈ ln(6.72)/ln(8.75) ≈ 0.88.

### Gaps
- No official ML.ENERGY statement gives a node-level or IT multiplier. The 1.3–1.5 band is the project's own assumption, not an ML.ENERGY figure.
- I did not inspect Zeus's internal GPU energy source per GPU type (NVML total-energy counter versus power sampling) in this pass. The paper names Zeus but not the underlying interface.

---

## Q4. Earlier ML.ENERGY versions (v1/v2) with downloadable dense data

### Takeaway
Leaderboard v2 is deprecated but has openly downloadable, **Apache-2.0** per-configuration JSON for dense models on **H100 80GB HBM3 and A100-SXM4-40GB**, including models v3 lacks: Llama-3.1-8B/70B/405B, Mistral-7B-v0.3, Mistral-Nemo, Mistral-Large-2407, Mixtral-8x7B/8x22B, Gemma-2-2B/9B/27B and Phi-3. However, v2 used a much older engine, and its J/token is about 1.5–2× v3 for the same model and GPU.

### Cited Findings
- The `ml-energy/leaderboard-v2` README says "The ML.ENERGY Benchmark & Leaderboard V2 (deprecated)… We have completely upgraded… to V3". The repo licence is Apache-2.0. — [leaderboard-v2](https://github.com/ml-energy/leaderboard-v2)
- Data lives at `data/llm_text_generation/chat/{A100-SXM4-40GB | H100 80GB HBM3}/<org>/<model>/bs<N>+tp<T>+pp1.json` (385 files under `data/llm*`). The schema fields are `Model`, `GPU`, `TP`, `PP`, `Energy/req (J)`, `Avg TPOT (s)`, `Token tput (tok/s)`, `Avg Output Tokens`, `Avg BS (reqs)` and `Max BS (reqs)`. — [example file](https://raw.githubusercontent.com/ml-energy/leaderboard-v2/master/data/llm_text_generation/chat/H100%2080GB%20HBM3/meta-llama/Meta-Llama-3.1-8B-Instruct/bs1024+tp1+pp1.json)
- The v2 chat benchmark README references Docker images `mlenergy/vllm:v0.4.2-openai` and `mlenergy/tgi:v2.0.2`. — [v2 chat README](https://github.com/ml-energy/leaderboard-v2/blob/master/benchmark/llm_text_generation/chat/README.md)
- The H100 rows below show `Energy/req (J)` and `Avg Output Tokens`, both read directly. The J/out-tok column is **[derived]** as Energy/req ÷ Avg Output Tokens.

  | Model (v2, H100) | TP | max BS | J/req | avg out | [derived] J/out-tok | tok/s |
  |---|---|---|---|---|---|---|
  | Meta-Llama-3.1-8B-Instruct | 1 | 64 | 82.6 | 483 | 0.171 | 1785 |
  | Meta-Llama-3.1-8B-Instruct | 1 | 1024 | 53.9 | 482 | 0.112 | 2178 |
  | Meta-Llama-3.1-70B-Instruct | 4 | 64 | 605.5 | 461 | 1.313 | 811 |
  | Meta-Llama-3.1-70B-Instruct | 4 | 1024 | 281.6 | 456 | 0.618 | 1923 |
  | Mistral-7B-Instruct-v0.3 | 1 | 64 | 66.9 | 428 | 0.157 | 1780 |
  | Mistral-7B-Instruct-v0.3 | 1 | 1280 | 42.9 | 421 | 0.102 | 2190 |
  | Mistral-Nemo-Instruct-2407 (12B) | 1 | 64 | 93.0 | 435 | 0.214 | 1603 |
  | Mistral-Nemo-Instruct-2407 (12B) | 1 | 768 | 57.9 | 440 | 0.132 | 2124 |
  | Mistral-Large-Instruct-2407 (123B) | 8 | 64 | 1511.1 | 509 | 2.970 | 544 |
  | Mistral-Large-Instruct-2407 (123B) | 8 | 1536 | 558.4 | 512 | 1.091 | 1902 |
  | Mixtral-8x7B-Instruct-v0.1 (MoE) | 4 | 64 | 377.8 | 376 | 1.006 | 874 |
  | Mixtral-8x7B-Instruct-v0.1 (MoE) | 4 | 1280 | 136.1 | 379 | 0.359 | 2238 |
  | gemma-2-9b-it | 1 | 64 | 89.0 | 382 | 0.233 | 1242 |
  | gemma-2-9b-it | 1 | 320 | 61.3 | 381 | 0.161 | 1791 |
  | gemma-2-27b-it | 2 | 63 | 232.7 | 396 | 0.588 | 976 |
  | gemma-2-27b-it | 2 | 512 | 126.3 | 396 | 0.319 | 1793 |

  — files under [leaderboard-v2/data/llm_text_generation/chat/H100 80GB HBM3](https://github.com/ml-energy/leaderboard-v2/tree/master/data/llm_text_generation/chat)
- A100-40GB v2 values: Llama-3.1-8B is 0.211 J/out-tok at bs32 and 0.106 at bs320. Llama-3.1-70B on TP8 is 1.601 at bs64 and 0.957 at bs512 (both **[derived]** from J/req ÷ avg out). — same tree, `A100-SXM4-40GB`

### Inferences
- **[derived]** v2 versus v3, Llama-3.1-8B on H100 at bs64: 0.171 vs 0.119 J/tok, so v2 is 1.44× higher. At the best point it is 0.112 vs 0.070 (1.6×). For 70B TP4 at bs64 it is 1.313 vs 0.797 (1.65×). Peak throughput for 8B went from 2,178 to 9,806 tok/s. v2 therefore reflects 2024-era serving software. Use v3 for current calibration, and use v2 only for *ratios* (for example Mistral-7B ≈ Llama-8B × 0.9; Mistral-Large-123B ≈ 1.76× Llama-70B at large batch) to extend coverage to Mistral and Gemma 2.
- The vLLM version of v2 Llama-3.1 runs is uncertain. The README lists v0.4.2, but Llama 3.1 was released after that and needs newer vLLM for its RoPE scaling. The exact image used for those runs is not documented in what I read.

### Gaps
- I did not find v1 (2023) machine-readable data in this pass. v1 used older models (Llama-2 era) and is not relevant for current calibration.
- v2 measurement details (steady-state definition, GPU-only basis) were not re-verified here. The v2 benchmark directory includes `start_nvml_container.sh`, which suggests NVML/Zeus GPU-only measurement like v3, but that is unconfirmed.

---

## Q5. Licence, contact and citation requirements

### Takeaway
No permission request is needed. Data and code are Apache-2.0. The only obligations are to keep the licence notice and to attribute, ideally with the NeurIPS 2025 D&B citation and the arXiv 2601.22076 paper. Questions go to the `ml-energy/data` GitHub repository.

### Cited Findings
- Dataset licence: Apache-2.0 (dataset card, HF tag `license:apache-2.0`). The HF gate is automatic and collects Organization and Country. — [HF API](https://huggingface.co/api/datasets/ml-energy/benchmark-v3), [DATASET_CARD.md](https://github.com/ml-energy/data/blob/master/data_publishing/DATASET_CARD.md)
- The contact route given is "Please direct any issues, questions, or discussions to The ML.ENERGY Data Toolkit GitHub repository". — [DATASET_CARD.md](https://github.com/ml-energy/data/blob/master/data_publishing/DATASET_CARD.md)
- The requested citation (in the dataset card and every README) is: `@inproceedings{mlenergy-neuripsdb25, title={The {ML.ENERGY Benchmark}: Toward Automated Inference Energy Measurement and Optimization}, author={Jae-Won Chung and Jeff J. Ma and Ruofan Wu and Jiachen Liu and Oh Jun Kweon and Yuxuan Xia and Zhiyu Wu and Mosharaf Chowdhury}, year={2025}, booktitle={NeurIPS Datasets and Benchmarks}}`. — [ml-energy/data README](https://github.com/ml-energy/data)
- The v3 analysis paper is Chung, Wu, Ma, Chowdhury, "Where Do the Joules Go? Diagnosing Inference Energy Consumption", arXiv:2601.22076 (2026). — [arXiv](https://arxiv.org/abs/2601.22076)

### Inferences
- Recommended practice:
  - Vendor a small derived JSON, for example `data/mlenergy_v3_dense.json`, with the fields `model_id`, `task`, `gpu_model`, `num_gpus`, `tp`, `max_num_seqs`, `avg_batch_size`, `energy_per_token_joules`, `avg_output_len`, `median_itl_ms`, `avg_power_watts` and `source_url@commit`.
  - Add an Apache-2.0 attribution note and the two citations.
  - Pin it to leaderboard commit `2bdd007` or to an HF dataset revision.

### Gaps
- The leaderboard repo lacks its own LICENSE file. If the team wants zero ambiguity, pull from the HF dataset (explicit Apache-2.0) instead of the GitHub JSON, or open an issue on `ml-energy/leaderboard` asking for a LICENSE.
