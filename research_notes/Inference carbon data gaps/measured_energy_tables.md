# Measured energy-per-token datasets for LLM inference, and how to combine them with an EcoLogits fallback

Scope: publicly available measured (not purely modelled) J/token datasets, a catalogue of each, measured Hopper to Blackwell and AMD ratios, and a recommended estimator fallback hierarchy for `token_carbon.py`. Researched 2026-12-04.

Method note: besides web sources, I pulled the SemiAnalysis InferenceX public API directly (`https://inferencex.semianalysis.com/api/v1/views/inference?model=<M>&metric=itModeledJPerOutputToken&scenario=<8k-1k|1k-1k>&optimal=false&best=false&allPoints=true`) on 2026-12-04 and computed GPU-only J/out-token per row as `measuredGpuWatts / metrics.outputTputPerGpu`. Each row also carries `x` (median interactivity, tok/s/user), `concurrency`, `gpu`, `framework`, `specMethod` (MTP or none), `deployment`, `topologyKey` (TP/EP/DP), `date` and `runId`. The y metric is labelled by the API as "All in Measured IT J per Output Token, no PUE (J/tok)" ([InferenceX API](https://inferencex.semianalysis.com/api/v1/views/inference?model=gpt-oss-120b&metric=itModeledJPerOutputToken&scenario=8k-1k&optimal=false&best=false)). The scripts (`an.py` and `fr.py`) are not included here. The raw JSON is not included here. "Frontier at interactivity X" below means the minimum GPU-only J/out-tok among all points for that GPU with interactivity of at least X tok/s/user. That gives an iso-interactivity comparison.

---

## Q1. What does ML.ENERGY v3 (2025-2026) report, on which GPUs, and is the data downloadable?

### Takeaway
ML.ENERGY Leaderboard/Benchmark v3.0 (4 Feb 2026) measures GPU-only energy with Zeus on vLLM 0.11.1. It covers 46 models, 7 tasks and 1,858 configurations on H100 and B200. Its headline hardware finding is that B200 uses a median 35% less energy per LLM token than H100 when each GPU runs its own minimum-energy configuration, and B200 wins 63 of 72 comparisons. The code is open on GitHub. I found no explicit bulk-download dataset link or licence for the measurements.

### Cited Findings
- v3.0 was released on 4 Feb 2026 with an "up-to-date software & hardware stack" that includes NVIDIA H100 and B200. It added new tasks, including problem solving with reasoning, and named models including GPT-OSS, Qwen 3 and DeepSeek R1. It has a rewritten benchmark driver at github.com/ml-energy/benchmark and the leaderboard is at ml.energy/leaderboard — [ML.ENERGY newsletter](https://buttondown.com/ml-energy/archive/release-the-mlenergy-leaderboard-v30)
- Companion paper "Where Do the Joules Go?" (arXiv 2601.22076): 46 models, 7 tasks, 1,858 configurations on H100 and B200 nodes with NVSwitch. It uses vLLM 0.11.1 for LLMs and xDiT 0.4.5 for diffusion — [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2)
- Measurement scope is GPU energy only, measured with Zeus. The authors cite accelerators as 50–70% of datacenter power/energy to justify the focus. Energy per token is steady-state energy divided by tokens generated in steady state — [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2)
- Batch size is vLLM `max_num_seqs` and is swept per model. Examples: Qwen3-32B on 1×B200 reaches a maximum batch of 512 (Text Conversation) and 128 (Problem Solving). GPT-OSS-120B reaches batch 3,072 on 1×B200, against 64 on 1×H100 and 2,048 on 2×H100 — [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2)
- Representative numbers (GPU-only):
  - Qwen3-32B, 1×B200, batch 128: 0.209 J/token (Text Conversation) and 0.312 J/token (Problem Solving).
  - Per response, the same model uses 95 J against 2,192 J, with mean output lengths of 627 and 7,035 tokens.
  - Qwen3-235B-A22B-Thinking FP8 on 4×B200 reaches about 0.4 J/token at its lowest.
  - Qwen3-30B-A3B uses 3.56× less energy per token than Qwen3-32B.
  - Across LLMs (B200, minimum-energy configurations), the mean energy per response is 4,625 J for Problem Solving and 184 J for Text Conversation (25×). Mean outputs are 6,988 and 717 tokens.
  - [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2)
- B200 vs H100 (each GPU at its minimum-energy configuration):
  - LLMs: B200 wins 63/72 (88%), median 35% less energy, range from 53% more to 82% less.
  - Best case: 82% less for Qwen3-235B-A22B-Thinking on Problem Solving.
  - Counter-examples: 2×H100 uses 53% less than 1×B200 for Qwen3-30B-A3B-Thinking at a 50 ms latency target, and Qwen3-235B-A22B-Instruct FP8 uses 33% less on 8×H100 than on 2×B200.
  - Diffusion: text-to-image median 15% less on B200; text-to-video median 4% less.
  - [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2)
- GPT-OSS-120B: minimum energy is 68% lower on 2×H100 than on 1×H100, because the larger KV-cache capacity allows a much higher batch — [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2)
- The earlier ML.ENERGY Benchmark paper (v2 era, NeurIPS 2025 Datasets & Benchmarks) is arXiv 2505.06371 — [arXiv 2505.06371](https://arxiv.org/html/2505.06371v2)

### Inferences
- ML.ENERGY reports minimum-energy (high-batch) GPU-only numbers. They are therefore a lower bound and line up roughly with the InferenceX p10 frontier, not its median. Treat them as `basis = gpu_measured, batch = max feasible`.
- The 35% median B200 saving (about a 1.5× H100/B200 ratio) applies to single-node vLLM at each GPU's own optimum. It is smaller than the InferenceX iso-interactivity ratios (about 2.2–3×) below. The gap is plausibly due to InferenceX's use of FP4/FP8, MTP and tuned TRT/SGLang recipes on Blackwell, while ML.ENERGY uses a uniform vLLM stack.
- An "extra GPUs reduce energy" effect (2×H100 vs 1×H100: −68%) means GPU count should not be a monotonic energy penalty in the estimator. Memory headroom raises batch.

### Gaps
- I did not confirm a bulk CSV/JSON export or a data licence for v3 measurements. The leaderboard web app is backed by data in the ml-energy GitHub org, but I did not verify a file path. The newsletter lists none.
- No ML.ENERGY v3 J/token values were extracted for Llama-3.1-8B, Llama-3.3-70B, DeepSeek-R1/V3, Kimi or GLM. DeepSeek R1 appears only in figures.
- Update cadence is not stated (major versions so far: v1 2023, v2 2025, v3 Feb 2026).

---

## Q2. InferenceX (formerly InferenceMAX): power methodology, access and hardware coverage

### Takeaway
InferenceX measures per-GPU board power by telemetry (`measuredGpuWatts`, DCGM/NVML on NVIDIA and an AMD exporter on AMD) during fixed-sequence sweeps. It derives an "All-in Measured IT J/token, no PUE" figure by feeding the GPU watts, plus measured CPU-socket power where available, into an open GPL-3.0 chassis/rack power model. In the data, IT/GPU-only ratios cluster at 1.29–1.51. The benchmark is Apache-2.0 on GitHub and has a public JSON API. It covers H100, H200, B200, B300, GB200/GB300 NVL72 and MI300X/MI325X/MI355X, and recipes update roughly weekly.

### Cited Findings
- Hardware coverage is "all 6 NVIDIA western GPU SKUs from the past 4 years" (H100, H200, B200, B300, GB200 NVL72, GB300 NVL72) and every AMD SKU of the past 3 years (MI300X, MI325X, MI355X). A full run uses about 1,000 GPUs. TPUv7 Ironwood and Trainium3 were planned. The benchmark is open source under Apache 2.0 at github.com/SemiAnalysisAI/InferenceX, the dashboard is inferencemax.ai and the full-data visualiser is inferencex.com. Recipes update "O(weekly)" and the benchmark is "continuously updated" — [SemiAnalysis InferenceX v2](https://newsletter.semianalysis.com/p/inferencex-v2-nvidia-blackwell-vs)
- SemiAnalysis states that NVIDIA shows "much lower all-in provisioned picoJoules of energy per token across all workloads". The article excerpt gives no numeric pJ/token values — [SemiAnalysis InferenceX v2](https://newsletter.semianalysis.com/p/inferencex-v2-nvidia-blackwell-vs)
- Power model (repo `power_model/`, labelled "Beta Experimental"):
  - It starts from the observation that "on most publicly accessible clusters, only GPU-level power telemetry is available". It combines measured GPU watts per GPU with modelled CPU, DRAM, NICs, optics, NVMe, NVSwitch trays, fans, PSU/DC-DC loss and, optionally, PUE.
  - Measured CPU power can replace the modelled values: the ACPI "Grace Power Socket" (CPU+DRAM) on GB200/GB300, or RAPL package power on HGX x86.
  - Supported workloads are `fixed-seq-len`, `agentic` and `agentic-cpu-offloading`. A scale-out (NIC/switch) flag defaults to off.
  - It is licensed GPL-3.0-only, unlike the Apache-2.0 root.
  - [InferenceX power_model README](https://github.com/SemiAnalysisAI/InferenceX/tree/main/power_model)
- The repo has a PowerX results pipeline (`inferencex-e2e/infx/results/power/*`, including `cpu_side.py`, `window.py` and `audit.py`). It integrates socket meter series over the same "formal window" as the GPU leg, using trapezoid integration and boundary interpolation — [InferenceX GitHub](https://github.com/SemiAnalysisAI/InferenceX)
- API row schema (pulled 2026-12-04): `measuredGpuWatts` (per GPU), `metrics.outputTputPerGpu`, `metrics.inputTputPerGpu`, `x` (median interactivity tok/s/user), `concurrency`, `tp`, `topologyKey`, `framework`, `specMethod`, `date`, `runId`, and `status`/`unavailableReason` (for example "telemetry"). Many rows have `y` = null, meaning no IT-modelled value, but still carry GPU watts — [InferenceX API](https://inferencex.semianalysis.com/api/v1/views/inference?model=gpt-oss-120b&metric=itModeledJPerOutputToken&scenario=8k-1k&optimal=false&best=false)
- Models available via the API on 2026-12-04 (from the API's own error message): DeepSeek-R1-0528, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, GLM-5, GLM-5.2, GLM-5.3-Flash, Kimi-K2.5, Kimi-K3, Kimi-K3.1-Pro, Llama-3.3-70B-Instruct-FP8, MiniMax-M2.5, MiniMax-M3, MiniMax-M3.1-Flash, Muse-Spark-Open, Qwen-3.5-397B-A17B, Qwen3.8-27B, Qwen3.8-27B-Eager, Qwen3.8-Flash-Next and gpt-oss-120b. Scenarios are 1k/1k, 1k/8k and 8k/1k. The 1k/8k scenario returned no rows, and Llama-3.3-70B-Instruct-FP8 returned no rows for any scenario — [InferenceX API](https://inferencex.semianalysis.com/api/v1/views/inference?model=Llama-3.3-70B&metric=itModeledJPerOutputToken&scenario=1k-1k)
- Measured IT/GPU-only ratio (median over rows that have both values, 8k/1k):

  | Model | Hardware | IT/GPU-only ratio |
  |---|---|---|
  | DeepSeek-R1 | H200 | 1.51 |
  | DeepSeek-R1 | MI300X | 1.33 |
  | DeepSeek-R1 | MI325X | 1.29 |
  | DeepSeek-R1 | MI355X | 1.33 |
  | Kimi-K2.5 | B200 | 1.40 |
  | Kimi-K2.5 | B300 | 1.40 |
  | Qwen3.5-397B | B200 | 1.36 |
  | Qwen3.5-397B | B300 | 1.40 |
  | Qwen3.5-397B | MI355X | 1.35 |

  Median measured GPU board power was 575 W on H200 (DeepSeek-R1), 610–870 W on B200 and 700–910 W on MI3xx — computed from the [InferenceX API](https://inferencex.semianalysis.com/api/v1/views/inference?model=DeepSeek-R1-0528&metric=itModeledJPerOutputToken&scenario=8k-1k&optimal=false&best=false)

### Inferences
- The repo file `data/inferencex_power.json` mixes bases. gpt-oss-120b and GLM-5 are `gpu_measured`, while DeepSeek-R1, Kimi-K2.5 and Qwen3.5 are `it_modeled`. Their medians are therefore not directly comparable. To put the GPU-only ones on an IT basis, multiply them by about 1.4 (range 1.3–1.5): gpt-oss med 0.86 becomes about 1.2 J IT, and GLM-5 med 5.15 becomes about 7.2 J IT.
- The pooled median in `inferencex_power.json` mixes hardware generations: DeepSeek-R1 is H200 plus MI300X/325X/355X, and Kimi/GLM/Qwen are B200/B300/GB200 plus MI355X. It is not an H100 number, which matters when comparing it with the H100 EcoLogits fit. For example, the DeepSeek-R1 median of 9.93 is pulled up by MI300X/MI325X points (IT median about 14.7). The H200-only IT median is 7.75, below the EcoLogits H100 value of 8.25.
- Because rows carry `date`/`runId`, the estimator can pin a snapshot (`date <= X`) for reproducibility.

### Gaps
- Exact GPU telemetry source and sampling rate (DCGM field, sampling interval) were not confirmed from docs. They are inferred from the repo structure and the README wording "GPU-level power telemetry".
- The "all-in provisioned" pJ/token headline numbers in the SemiAnalysis article were not extracted (the article is partly paywalled).

---

## Q3. TokenPowerBench: what it measures and what it found

### Takeaway
TokenPowerBench (arXiv 2512.03024, AAAI 2026) is an open-source harness that measures GPU (NVML/DCGM), CPU and DRAM (RAPL) and whole-node power (IPMI/PDU) on 4×H100 nodes. It attributes energy to the prefill and decode phases. Its findings are qualitative-plus-ratio: batch 32 to 256 cuts J/token by about 25% (70B), going from 2K to 10K context raises J/token about 3×, FP8 vs FP16 saves about 30% (405B), and GPUs are more than 60% of node energy. Few absolute J/token numbers appear in the text.

### Cited Findings
- Authors Niu et al. Posted on arXiv on 2 Dec 2025 and published at AAAI-26 — [arXiv 2512.03024](https://arxiv.org/abs/2512.03024v1); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40535)
- Hardware: 8 nodes, each with 4×H100 94 GB, 2× Xeon Gold 6426Y and 512 GB RAM. Power is measured through NVML/DCGM (GPU), Intel RAPL (CPU, DRAM), IPMI or rack PDU (node), plus NIC and fans where sensors exist. GPUs "typically account for over 60% of total energy use" and fans contribute "only a few percent" — [arXiv 2512.03024](https://arxiv.org/html/2512.03024)
- Models: Llama 3 (1B, 3B, 8B, 70B, 405B), Mistral (7B, 24B, 8×7B, 8×22B), Qwen (8B, 32B, 480B) and Falcon (7B, 10B, 180B) — [arXiv 2512.03024](https://arxiv.org/html/2512.03024)
- Findings — [arXiv 2512.03024](https://arxiv.org/html/2512.03024):
  - Model size: J/token rises 7.3× from Llama-3 1B to 70B, while parameters grow 70×.
  - Batch size: the steepest drop in J/token is from batch 32 to 256, about −25% for 70B. The curve is flat above 256, and the overall spread is 2–3×.
  - Context: Llama-3-70B J/token rises about 3× from 2K to 10K tokens.
  - Quantisation: FP8 vs FP16 on 405B gives about −30% J/token, with batch energy falling from about 45 kJ to about 32 kJ.
  - Parallelism: pure TP (TP16, PP1) is the most energy-efficient. The spread between best and worst TP/PP splits on 16×H100 is about 40 J/token under standard load and more than 60 J/token under high throughput.
  - Engines: vLLM and TensorRT-LLM cut J/token by 25–40% compared with HF Transformers.
  - MoE: Mixtral-8×7B uses about the same J/token as a dense 8B model.

### Inferences
- "GPU more than 60% of node energy" implies node/GPU of about 1.4–1.7×, consistent with InferenceX's 1.29–1.51 IT/GPU ratio and Google's accelerator share of 58% (see Q5).
- The ≈3× context effect (2K to 10K) supports keeping an explicit prefill/context term, rather than scaling only by output tokens. That matters when converting InferenceX 8k/1k data to other prompt shapes. InferenceX's own 1k/1k vs 8k/1k data shows a ratio of about 1.5–2.5× (see the table below).

### Gaps
- Absolute J/token values per model (for example Llama-3-8B and 70B on H100) are only in figures. I could not extract them. No repository URL or licence was found in the HTML text.

---

## Q4. Measured hardware scaling ratios (H100 → H200 → B200 → B300/GB200, MI300X/MI325X/MI355X) at matched interactivity

### Takeaway
At iso-interactivity in InferenceX GPU-only data (8k/1k), measured ratios are: H100/H200 about 1.5, H200/B200 about 1.5 (MiniMax, FP8) to about 2.5–3.0 (gpt-oss-120b, FP4), so H100/B200 is about 2.2–2.4. B300 is about equal to B200 (0.9–1.0, with one outlier at 0.53). MI355X/B200 is about 1.0–1.7, MI355X/H200 about 0.8–1.6, and MI300X/MI325X/H200 about 2–4 (DeepSeek-R1, software-dependent). GB200 NVL72 with disaggregated Dynamo serving reaches about 3.4× lower minimum J/token than B200 on Qwen3.5-397B, but only at low interactivity.

### Cited Findings
All values below are computed from the [InferenceX public API](https://inferencex.semianalysis.com/api/v1/views/inference?model=MiniMax-M2.5&metric=itModeledJPerOutputToken&scenario=8k-1k&optimal=false&best=false&allPoints=true), pulled 2026-12-04. They are GPU-only J per output token, taken as the frontier minimum at or above the stated interactivity. Interactivity targets are the p10/p25/p50/p75 of that model's pooled interactivity distribution.

**MiniMax-M2.5, 8k/1k** (the only model with H100, H200 and B200 in one sweep; runs 2026-05-28 to 06-05). Interactivity targets: 14 / 24 / 42 / 86 tok/s/user.

| GPU | @14 | @24 | @42 | @86 |
|---|---|---|---|---|
| H100 | 1.69 | 2.00 | 2.48 | 3.92 |
| H200 | 1.16 | 1.31 | 1.65 | 3.37 |
| B200 | 0.74 | 0.84 | 1.12 | 1.86 |
| MI325X | 2.20 | 2.53 | 3.40 | 6.36 |
| MI355X | 0.96 | 1.42 | 1.80 | 3.23 |

Ratios across the four targets: H100/H200 = 1.46, 1.53, 1.50, 1.16; H200/B200 = 1.57, 1.55, 1.47, 1.81; H100/B200 = 2.29, 2.37, 2.21, 2.11; MI355X/B200 = 1.30, 1.69, 1.60, 1.74.

**gpt-oss-120b, FP4, 8k/1k.** Interactivity targets: 39 / 73 / 128 / 212.

| GPU | @39 | @73 | @128 | @212 |
|---|---|---|---|---|
| H200 | 0.56 | 0.73 | 0.87 | 1.49 |
| B200 | 0.185 | 0.29 | 0.35 | 0.50 |
| MI355X | 0.29 | 0.36 | 0.48 | 0.92 |
| MI325X | 1.50 | 2.31 | – | – |

H200/B200 = 3.0, 2.5, 2.5, 3.0. MI355X/B200 = 1.6, 1.3, 1.4, 1.9. For gpt-oss-120b 1k/1k, H200/B200 = 3.0, 2.5, 3.0, 3.8.

**DeepSeek-R1-0528, FP8, 8k/1k.** Interactivity targets: 20 / 29 / 45 / 73.

| GPU | @20 | @29 | @45 | @73 |
|---|---|---|---|---|
| H200 | 2.05 | 2.68 | 4.70 | 6.41 |
| MI355X | 3.38 | 3.38 | 4.43 | 7.59 |
| MI325X | 7.75 | 8.27 | 10.06 | 15.19 |
| MI300X | 9.06 | 11.09 | 14.65 | – |

No B200 points were present in this pull. IT-basis: H200 minimum 2.44, median 7.75; MI355X minimum 4.09, median 7.20.

**Kimi-K2.5, 8k/1k.** Interactivity targets: 13 / 29 / 58 / 115.

| GPU | @13 | @29 | @58 | @115 |
|---|---|---|---|---|
| B200 | 1.84 | 1.84 | 3.03 | 5.68 |
| B300 | 0.97 | 1.71 | 2.89 | 5.02 |
| MI355X | 1.72 | 2.04 | 3.14 | 5.73 |

IT-basis medians: B200 4.40, B300 3.15.

**GLM-5, 8k/1k.** Interactivity targets: 13 / 24 / 32 / 57.

| GPU | @13 | @24 | @32 | @57 |
|---|---|---|---|---|
| B200 | 3.72 | 4.23 | 5.08 | 6.18 |
| MI355X | 3.69 | 3.69 | 7.14 | – |

No IT-modelled values.

**Qwen3.5-397B-A17B, 8k/1k.** Minimum GPU J/out-tok (the frontier is flat across targets, because the minimum points sit at the high end of each GPU's interactivity range):

| GPU | Min GPU J/out-tok | Interactivity range (tok/s/user) |
|---|---|---|
| GB200 (Dynamo-SGLang) | 0.197 | ≤30 |
| GB300 | 0.386 | ≤28 |
| B200 | 0.676 | – |
| B300 | 0.771 | – |
| MI355X | 0.929 | – |

IT-basis medians: B200 1.88, B300 1.91, MI355X 2.64.

**Scenario effect (8k/1k vs 1k/1k, frontier minimum, same GPU):** gpt-oss B200 0.185 vs 0.101 (1.8×); GLM-5 B200 3.72 vs 1.36 at p10 (2.7×); Kimi B200 1.84 vs 0.91 (2.0×); Qwen3.5 B200 0.676 vs 0.356 (1.9×).

**Other measured ratios from other sources:**
- ML.ENERGY v3: B200 has a median 35% lower minimum energy than H100 (an H100/B200 ratio of about 1.54), measured at each GPU's own minimum-energy configuration with vLLM — [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2)
- NVIDIA claims Blackwell gives 10× throughput per MW for MoE models compared with the previous generation. This is a vendor claim on a throughput/power basis — [NVIDIA blog](https://blogs.nvidia.com/blog/blackwell-inferencemax-benchmark-results/)

### Inferences
- Recommended default hardware multipliers, as GPU-only J/out-tok relative to H100 = 1.00 at matched interactivity. They are based on MiniMax-M2.5 (FP8, all three NVIDIA generations in one sweep), cross-checked against gpt-oss and ML.ENERGY.
  - H200 ≈ 0.67 (range 0.65–0.86)
  - B200 ≈ 0.45 (range 0.30–0.65). The 0.30 end applies to FP4-native models such as gpt-oss; the 0.65 end matches ML.ENERGY's vLLM-uniform result.
  - B300 ≈ B200 × 0.95 (range 0.53–1.0)
  - GB200/GB300 NVL72 ≈ B200 × 0.3–1.0. The low end applies only to disaggregated, wide-EP MoE serving at low interactivity; use ≈B200 for interactive serving.
  - MI300X/MI325X ≈ 1.0–1.4 × H100. They are worse than H200 by 2–4× on DeepSeek-R1, but this is a software maturity issue, so attach a wide band.
  - MI355X ≈ B200 × 1.0–1.7 (central 1.4), or about H200 × 1.0.
- Ratios widen at high interactivity for Hopper (gpt-oss H200/B200 reaches 3.0–3.8 at p75). A single scalar should therefore be applied to a percentile-matched point, not to pooled medians.
- Precision is a confounder. Blackwell runs FP4 for gpt-oss and Kimi, while Hopper runs FP8. Our EcoLogits quantization handling should not double-count when applying B200/H100 ratios derived from FP4-vs-FP8 runs.

### Gaps
- No H100 or B200 rows for DeepSeek-R1, Kimi, GLM or Qwen3.5 in this pull, so the H100-to-B200 ratio rests mainly on MiniMax-M2.5 plus gpt-oss (H200-to-B200) and ML.ENERGY.
- DeepSeek-V4-Pro shows B200 at 0.208 GPU J/tok at low interactivity against B300 at 1.0. This looks like an outlier or MTP artefact and was not used.
- I did not check MLPerf Inference Power (v5.x) system-level results for H100/H200/B200 ratios this session.

---

## Q5. Other datasets: AI Energy Score, Google Gemini, Mistral, Epoch, Jegham et al., MLPerf Power

### Takeaway
AI Energy Score v2 (Dec 2025) gives GPU-only Wh per 1,000 queries via CodeCarbon on H100, and is useful for reasoning-mode multipliers. Google's Gemini study gives the cleanest published accelerator-to-facility conversion: 0.10 Wh (active accelerator only) against 0.24 Wh (comprehensive), a factor of 2.4×, with accelerators at 58% of the total. The other sources (Mistral LCA, Epoch, Jegham et al., MLPerf Power) were not verified this session.

### Cited Findings
- AI Energy Score v2 — [HF blog: AI Energy Score v2](https://huggingface.co/blog/sasha/ai-energy-score-v2); [AI Energy Score docs](https://huggingface.github.io/AIEnergyScore)
  - Refreshed December 2025, first launched February 2025. It still uses CodeCarbon and the v1 datasets, now with Neuralwatt.
  - Reports GPU energy in Wh per 1,000 queries, with model classes A, B and C by hardware need.
  - Reasoning off vs on: DeepSeek-R1-Distill-Llama-70B rises from 49.53 to 7,626.53 Wh/1k queries (154×), Phi-4-reasoning-plus from 18.42 to 9,461.61 (514×), and SmolLM3-3B from 18.35 to 12,791.22 (697×). Reasoning uses about 30× more energy on average.
  - GPT-OSS high vs low reasoning effort differs 4.8× (20B) and 1.6× (120B).
  - Code is at github.com/huggingface/AIEnergyScore, with the leaderboard in the HF Space AIEnergyScore/Leaderboard.
- The H100 focus and the about-twice-yearly update cadence are as reported in search summaries of the same blog — [scour.ing mirror of HF blog](https://scour.ing/@matmat/p/https://huggingface.co/blog/sasha/ai-energy-score-v2)
- Google Gemini (Aug 2025, arXiv 2508.15734) — [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference); [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1); [DCD](https://www.datacenterdynamics.com/en/news/google-median-gemini-prompt-uses-024-watt-hours-of-power-and-consumes-026ml-of-water/)
  - Median Gemini Apps text prompt: 0.24 Wh, 0.03 gCO2e and 0.26 mL water under the comprehensive method. That covers active TPUs, host CPU and DRAM, idle provisioned machines, and data-centre overhead, and excludes network, end-user devices and training.
  - The active-accelerator-only method gives 0.10 Wh, 0.02 gCO2e and 0.12 mL, which Google calls an underestimate.
  - Breakdown: accelerators 58%, host CPU and DRAM 24%, and idle capacity plus data-centre overhead the remaining 18%.
  - Not independently verified.

### Inferences
- Google's 0.24/0.10 = 2.4× is the measured ratio from active accelerator to facility, including idle. Splitting it out: (58 + 24)/58 ≈ 1.41× gives the node (IT, active), consistent with InferenceX's 1.29–1.51. The remaining 18% covers idle capacity and PUE overhead, roughly 1.1–1.2× idle and PUE ≈ 1.09. Google's ratios are measured on TPUs, so take them as indicative for GPUs.
- AI Energy Score is the best measured source for reasoning-mode token multipliers. It is weak for J/token, because per-query output lengths are not stated.

### Gaps
- Not verified this session (no fetch). These figures are recalled, should not be relied on until checked, and are listed for follow-up only:
  - Mistral Large 2 LCA (July 2025, with Carbone 4/ADEME): about 1.14 gCO2e and 45 mL water per 400-token response.
  - Epoch AI (Feb 2025): about 0.3 Wh per typical GPT-4o query.
  - Jegham et al. "How Hungry is AI?" (arXiv 2505.09598). This is an API-latency × assumed-hardware-power estimate, not a meter measurement. Long-prompt reasoning queries for o3/DeepSeek-R1 run to tens of Wh.
  - MLPerf Inference Power: system-level wall power for Llama-2-70B and similar on a few submitters' systems.
- No measured J/token for dense Llama-3.1-8B or Llama-3.3-70B was extracted from any source in this session. InferenceX has a Llama-3.3-70B-FP8 entry but returned no rows. ML.ENERGY and TokenPowerBench values are only in figures.

---

## Q6. Recommended fallback hierarchy for the estimator

### Takeaway
Use measured data first, normalised to one basis (IT, no PUE) and matched on scenario and interactivity percentile. Fall back through hardware scaling, then active-parameter interpolation within architecture class, and finally EcoLogits. Always carry the basis and band, and apply idle and PUE last.

### Cited Findings (supporting the parameter choices)
- IT/GPU-only ratio 1.29–1.51 — measured in [InferenceX API](https://inferencex.semianalysis.com/api/v1/views/inference?model=Kimi-K2.5&metric=itModeledJPerOutputToken&scenario=8k-1k&optimal=false&best=false) data, with the methodology in the [InferenceX power_model](https://github.com/SemiAnalysisAI/InferenceX/tree/main/power_model)
- GPUs make up more than 60% of node energy — [TokenPowerBench](https://arxiv.org/html/2512.03024)
- Accelerators are 58% and host 24%; the comprehensive-to-active ratio is 2.4× — [Google](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference)
- Median B200 vs H100 saving is 35% at minimum-energy configurations — [ML.ENERGY](https://arxiv.org/html/2601.22076v2)
- Batch 32 to 256 gives about −25% J/token, and the curve is flat above 256 — [TokenPowerBench](https://arxiv.org/html/2512.03024)

### Inferences (recommended design)

1. **Normalise every measurement to "IT J/out-tok, no PUE, scenario S, interactivity percentile p".**
   - GPU-only data (ML.ENERGY, AI Energy Score, InferenceX `measuredGpuWatts`, gpt-oss and GLM-5 in our JSON) × 1.40 (band 1.30–1.50) for HGX 8-GPU nodes. For GB200/GB300 racks, use InferenceX's own IT value where it exists. Otherwise use about 1.35, since Grace plus NVSwitch trays amortise over 72 GPUs (an unverified assumption).
   - Then apply idle/provisioning overhead (1.0–1.25, matching the current `idle_overhead`) and provider PUE. Do not apply Google's 2.4× wholesale on top of a batch-64 point: it already contains low-utilisation idle and PUE.
2. **Tier 1, exact (model, hardware) measured.** Use the InferenceX rows for that (model, GPU, scenario) and take percentiles of the per-row distribution:
   - low = p10, the high-batch efficient frontier
   - central = the frontier at the median interactivity of production serving (about 30–60 tok/s/user for large MoE, about 100+ for small models), or the row median
   - high = p90, low concurrency
   - Prefer the frontier at matched interactivity over the pooled median. The pooled median depends on how many low-concurrency points SemiAnalysis happened to run.
   - If the request's observed tokens/s is known (OpenRouter generation time), use it as the interactivity target.
3. **Tier 2, same model on other hardware.** Pick the closest measured GPU and scale by the hardware multipliers from Q4: H100 1.00, H200 0.67, B200 0.45, B300 0.43, MI355X 0.6 (relative to H100), MI300X/MI325X 1.0–1.4. Widen the band to the observed ratio range.
   - Do not pool across GPUs before scaling. The current `inferencex_power.json` pools DeepSeek-R1 across H200 and MI300X, which inflates the median from 7.75 (H200 IT) to 9.93.
4. **Tier 3, same architecture class interpolated by active parameters.** Within classes (dense, MoE with MLA, MoE with GQA, and FP4-native vs FP8), fit J/out-tok ∝ a·N_active^b on measured points at the same hardware, scenario and percentile. The available MoE points at B200 8k/1k frontier p50 (GPU-only) span gpt-oss (5.1B active, 0.35), Qwen3.5 (17B, about 0.7–1.4), MiniMax-M2.5 (1.12) and Kimi-K2.5 (32B, 3.0), with GLM-5 at about 5.1.
   - Sub-linearity is expected: TokenPowerBench finds 7.3× energy for 70× params.
   - Include total parameters or KV-cache size as a second regressor. Large total-parameter models such as GLM-5 and Kimi pay a memory and EP-communication cost not captured by active parameters.
5. **Tier 4, EcoLogits parametric fit.** Use it for unseen models and hardware. Calibrate it with a per-class multiplier from the Tier-1 residuals:
   - Using comparable bases, the H100 EcoLogits fit is about H200-measured for DeepSeek-R1. It underestimates gpt-oss-120b by about 2.7× against the GPU median, or about 3.7× against the IT basis. For Qwen3.5, Kimi and GLM it overestimates against Blackwell data, which is expected given B200 is about 0.45× H100.
   - Rescaled to H100 with the ÷0.45 multiplier, the Blackwell-measured medians become Qwen3.5 about 4.2, Kimi about 9.1 and GLM about 11.4 IT J/tok, against EcoLogits 3.17, 7.61 and 8.13. So EcoLogits on an H100 basis is plausibly a 1.3–1.4× underestimate for large MoE. This is an inference with wide uncertainty.
6. **Scenario conversion.** Measured 8k/1k J/out-tok is about 1.8–2.7× the 1k/1k value on the same GPU. Convert using EcoLogits' prefill term or the measured ratio. For reasoning output, use AI Energy Score multipliers only for token-count effects. J/token for long outputs rises modestly (Qwen3-32B: 0.312 vs 0.209 J/tok, about 1.5×, per ML.ENERGY), because batch shrinks under KV pressure.
7. **Provenance.** Store per estimate the tier used, basis (gpu/it/facility), hardware, scenario, percentile, InferenceX `runId`/date or paper version, and the multiplier chain. This lets `test_calibration.py` assert tier consistency.

### Gaps
- The architecture-class interpolation has fewer than 6 MoE points per hardware type and no dense 8B or 70B measured points pulled. A Llama-3.3-70B or 8B anchor from ML.ENERGY figures or MLPerf would be needed.
- GB200/GB300 IT/GPU ratios were not available in the pull (IT `y` was null for those rows).
