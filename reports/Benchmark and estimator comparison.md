# Benchmark and estimator comparison

*Snapshot: 2026-12-05 (`v0.3.0`). Compares `grams-per-token` (ML.ENERGY v3 two-term dense decode, routing-aware MoE coverage with FP4-on-Hopper penalty, Tier-2 held-out cross-GPU scaling, MLPerf Power saturation floors, and InferenceX Llama-3.3-70B TDP bridge) against open-source estimators, hardware-measured benchmarks, published lab disclosures, and carbon-aware routing projects.*

## 1. Related projects

| Project | What it does | Closest overlap with `grams-per-token` |
|---|---|---|
| **[llm-carbon-index](https://github.com/wyl2607/llm-carbon-index)** *(live OpenRouter dashboard)* | Estimates CO₂ for public OpenRouter rankings traffic; reports low/mid/high bands with live EIA / Electricity Maps data | Closest estimator peer; uses AI Energy Score (small-batch) Wh/tok rather than hardware-tiered empirical/EcoLogits estimates and tracks aggregate rankings rather than per-request routing |
| **[EcoLogits](https://github.com/mlco2/ecologits)** | Standard parametric LLM inference library (JOSS 2025) | We use its H100 decode regression (`α=1.17e-6`, `β=-1.12e-2`, `γ=4.05e-5`, `B=64`) as our Tier-4 dense baseline and extend it with FLOP quadratic prefill, architecture-level KV scaling, post-H100 hardware tiers, log-RSS uncertainty, facility PUE classes, BTM gas blends, and live grid operators |
| **[wattsup-open-router](https://github.com/ucodia/wattsup-open-router)** / **eco-impact-openwebui** | Applies EcoLogits to OpenRouter rankings or per-message Open WebUI chats | Wraps OpenRouter traffic like `token_carbon.py`, without live grid-operator lookups or endpoint routing |
| **[ML.ENERGY Benchmark v3](https://huggingface.co/datasets/ml-energy/benchmark-v3)** (`ml-energy/zeus`, Apache-2.0) | Measured GPU `J/token` across 46 models on H100 & B200 (vLLM) | Ground-truth dense-model hardware benchmark; confirms B200/H100 dense ratios and serving-stack variance |
| **[TokenPowerBench](https://github.com/chenxuniu/TokenPowerBench)** (AAAI 2026) | Phase-aligned NVML + RAPL + IPMI power attribution up to Llama-3-405B | A rough check on how our dense `70B` estimate grows with context. Its text says about `3×` from `2k` to `10k`, but its Figure 3 shows about `1.3×`. No estimate uses it |
| **[SemiAnalysis InferenceX / PowerX](https://inferencex.semianalysis.com/)** (Apache-2.0 data) | Public read-only API of single-GPU `J/out-tok` speed-vs-energy curves across H100, H200, B200, B300, GB200/GB300, MI300X–MI355X (`1k/1k` & `8k/1k`) | Stored as strictly single-GPU rows + Pareto curves in `data/inferencex_power.json`; powers Tiers 1–3 and non-circular Tier-4 validation in `test_calibration.py` |
| **[LowRouter](https://lowrouter.ai/)** | Commercial EU sovereign OpenAI-compatible gateway with EcoLogits carbon receipts and Ember annual routing | Closest routing peer, but closed-source SaaS using annual averages rather than live grid operators |
| **EcoServe, CarbonRouter, GAR, Bernhard & Yardimci, CAIR** | Research carbon-aware routers and schedulers across geo-distributed clusters (`arXiv:2502.05043`, `2610.35230`, `2605.11603`, `2608.06188`) | EcoServe co-designs operational + embodied capacity allocation; CarbonRouter prices multi-turn KV-cache locality; GAR enforces latency/accuracy feasibility gates; Bernhard & Yardimci expose concurrency-driven energy swings (~32x) and MOER settlement |

---

## 2. Dense calibration: ML.ENERGY v3 (`H100` & `B200`) and MLPerf Power (`node_ac`)

Replacing the EcoLogits dense curve (`0.52×–2.54×` size-dependent bias on H100) with the two-term weight-read + per-token model (`0.203·P·bytes_pp/B + 0.00566·P` J/out-tok on H100, GPU-count-free decode, normalized to ML.ENERGY baseline chat context) brings **all 18 H100 dense checks** (`8B` to `405B`, at `B=64` and minimum-energy batch) inside **`0.65×–1.27×`** (`test_dense_vs_mlenergy`):

| Model (H100, `lm-arena-chat`) | ML.ENERGY `B=64` (GPU J/tok) | Old EcoLogits (`ratio`) | New Two-Term (`ratio`) |
|---|---:|---:|---:|
| `meta-llama/Llama-3.1-8B-Instruct` | 0.119 | 0.169 (1.43×) | **0.096 (0.81×)** |
| `Qwen/Qwen3-14B` | 0.167 | 0.182 (1.09×) | **0.168 (1.01×)** |
| `google/gemma-3-27b-it` | 0.388 | 0.210 (0.54×) | **0.324 (0.84×)** |
| `Qwen/Qwen3-32B` | 0.367 | 0.220 (0.60×) | **0.384 (1.05×)** |
| `meta-llama/Llama-3.1-70B-Instruct` | 0.797 | 1.207 (1.51×) | **0.840 (1.05×)** |
| `meta-llama/Llama-3.3-70B-Instruct` | 0.822 | 1.207 (1.47×) | **0.840 (1.02×)** |
| `meta-llama/Llama-3.1-405B-Instruct-FP8` | 3.082 | 8.157 (2.65×) | **3.577 (1.16×)** |

**Independent IT-basis & InferenceX dense cross-checks:**
- **MLPerf Inference Power v5.0 & v5.1 (`data/mlperf_power.json`, `basis: "node_ac"`):** Tier-4 IT mid sits strictly above audited Offline wall-power saturation floors for `Llama-3.1-8B` (`B200`: `0.0642 J/tok`) and `Llama-2-70B` (`B200`: `0.1011 J/tok`, `H100-NVL`: `0.2738 J/tok`).
- **InferenceX `Llama-3.3-70B-Instruct-FP8` TDP bridge (`basis: "gpu_tdp_provisioned"`, `× 0.80 × 1.40`):** Two-term batch-64 IT estimates match the `p25` serving-concurrency bridge across `H100`, `H200`, and `B200` on both `1k/1k` and `8k/1k` (`test_inferencex_70b_tdp_bridge_and_tokenpowerbench`).

---

## 3. MoE calibration: Routing-aware Tier-4 formula vs. InferenceX (all 62 measured rows)

Adding verified HuggingFace `config.json` expert counts (`MOE_ROUTING`), coupon-collector expert coverage (`B_eff = 1.44·B^0.62` skewed mid, uniform upper bound, `KAPPA_MOE_GPU = 3.9` calibrated at matched interactivity `60 tok/s/user`), and the `1.60×` FP4-on-Hopper emulation penalty brings **all 6 measured MoE families** into one unified envelope (`log-SD = 0.38 <= 0.40` across all 60 non-CDNA3-FP4 rows; `test_tier4_parametric_vs_inferencex_all_rows`):

- **`deepseek/deepseek-r1` (9 rows):** `p50` **`0.63×–1.01×`** (`8k/1k` `0.83×–1.01×`); `@75 tok/s` geom **`0.74×`**
- **`moonshotai/kimi-k2.5` (6 rows):** `8k/1k p50` **`0.75×–1.01×`**; `@75 tok/s` geom **`0.71×`**
- **`qwen/qwen3.5-397b-a17b` (16 rows):** `p50` **`0.62×–1.76×`**; `@75 tok/s` geom **`1.17×`** (after fixing InferenceX `e2e` latency axis conversion)
- **`z-ai/glm-5` (7 rows):** `p50` **`0.66×–1.40×`**
- **`minimax/minimax-m2.5` (16 rows):** `8k/1k p50` **`0.78×–1.21×`** (including `mi355x fp4`, up from old `0.36×` outlier); `@75 tok/s` geom **`0.88×`**
- **`openai/gpt-oss-120b` (6 B200/H200/MI355X rows):** `8k/1k p50` **`0.66×–0.83×`**; `@75 tok/s` **`1.01×–2.06×`** (geom **`1.39×`** — closing the old `0.15–0.29×` gap by separating operating-point speed skew, Hopper FP4 emulation, and routing coverage). CDNA3 (`mi325x`) running FP4 remains a separately tagged software-emulation outlier.
- **Cross-model MoE transfer ratios (`test_moe_routing_transfer_ratios`):** `gpt-oss-20b / gpt-oss-120b = 0.46` (measured `0.38–0.44` in ML.ENERGY v3); `Qwen3-32B / Qwen3-30B-A3B = 3.68×` at `B=256` before our expert-model factor of 3.5, which brings it to about `1.05×`. At the same batch, ML.ENERGY readings give `1.5–1.6×`. The published `3.56×` compares each model at its own best batch.

### Held-out cross-GPU validation (Tier-2 multiplier accuracy)

Holding out measured GPUs and predicting them via `data/provider_hardware.json` multipliers (including the `1.60×` FP4-on-Hopper penalty on `gpt-oss-120b`) using the exact same `_row_it_j` (`p50`) reader as the estimator lands **all 11 held-out pairs within `0.67×–1.50×`** (guarded by `test_calibration.py`).

### Context scaling profiles (`L_kv`)

Four architecture-level `L_kv` constants (dense `≥40B` `4.5k` anchored to TokenPowerBench dense 70B `2k → 10k ≈ 3×`, GQA MoE `5k`, MLA MoE `9k`, hybrid/small-dense `12k`) are checked against InferenceX `8k/1k` vs `1k/1k` scaling and TokenPowerBench dense 70B batch/context ratios. Note that `MiniMax-M2.5` is the sole `gqa_moe` model in InferenceX, so it serves as a consistency check rather than an independent held-out test for that class.

---

## 3. Published per-prompt and per-token comparisons (with log-RSS bands)

Figures below come from `token_carbon.footprint()` using log-RSS uncertainty bands, provider default hardware, facility-class or published PUE, and `US-MIDA-PJM` (`415.5 g/kWh`), `IE` (`256.5 g/kWh`), `FR` (`41.4 g/kWh`), or `CN` (`525.3 g/kWh`):

| External source | Workload / Scope | Their figure | Comparable `grams-per-token` figure (`low / mid / high`) | Why they agree or differ |
|---|---|---|---|---|
| **ML.ENERGY Benchmark v3** | Llama 3.1 8B (H100, GPU-only) | `0.12–0.20 J/tok` (down to `~0.05` on B200) | **`0.18 J/out-tok`** GPU (`0.036 / 0.041 / 0.072 Wh` meter for 500/500 on H100) | Tight match on H100; `--hardware b200` scales dense models to `0.62×` |
| **Google (Aug 2025 paper)** | Median Gemini text prompt (58% TPU, 25% host, 10% idle, 8% PUE; model size & prompt length undisclosed) | **`0.24 Wh`** (`0.03 g CO₂e` is *market-based*, not comparable to location-based gCO₂e) | 70B FP16 (500/500, H200): **`0.24 / 0.28 / 0.58 Wh`** (`2.4×` band) | Order-of-magnitude energy consistency check only (undisclosed architecture/length; location-based CO₂e cannot be compared to Google's market-based 0.03 g) |
| **Epoch AI (Feb 2025)** / **OpenAI** | Typical ChatGPT / GPT-4o prompt (~500 out) | **`0.30–0.34 Wh`** | 70B FP16 H200: **`0.28 Wh`** (H100: `0.33 Wh`); GPT-4o user-est (200B, ERCOT BTM): `0.69 / 1.08 / 2.43 Wh` (`[estimated size]`) | Open-weight 70B matches closely; closed models carry explicit `[estimated size]` widening |
| **Jegham et al. (2025)** (*"How Hungry is AI?"*) | GPT-4o short (`0.42 Wh`); DeepSeek R1 long reasoning (`29–33+ Wh`) | `0.42 Wh` short; `29–33+ Wh` long CoT | DeepSeek R1 (2k/4k): **`12.1 Wh`** (`6.9–30.0 Wh`) on DeepSeek H800; **`5.3 Wh`** (`3.2–12.0 Wh`) on DeepInfra B200/H200; **`4.0 Wh`** (`1.1–12.0 Wh`) on Together GB200 | **Not the same workload.** Their `29 Wh` is for 10k in and 1.5k out. At their three sizes, their R1 figures are about 33, 12 and 5 times our middle and above our range. They infer energy from response time, so this doesn't show which is closer |
| **Mistral AI LCA (2025)** | Mistral Large 2 (123B, 400 tokens, cradle-to-grave) | **`1.14 g CO₂e`**, `~1.8 Wh`, `45 mL` water | 123B FP16 (100/400, FR): **`0.22 / 0.28 / 0.62 Wh`**, **`0.009–0.026 g`** usage | **Boundary difference:** Mistral amortizes training, DC construction, and full hardware lifecycle; we cover inference operational + amortized inference server only |
| **HuggingFace `gpt-oss` blog** | `gpt-oss-120b` single-GPU low-batch long reasoning | `1.84 Wh/query` | `gpt-oss-120b` (500/500, Bedrock H200/B200): **`0.097 Wh`** (`0.055–0.261 Wh`) | Tier-1 InferenceX fixed the old 4× EcoLogits undercount; HF blog ran longer low-batch reasoning |
