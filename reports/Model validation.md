# Model validation report

*Generated: 2026-12-21 (`grams-per-token v0.7.0`) by `scripts/validate_model.py`.*

Offline, non-circular validation across vendored ML.ENERGY v3 (453 rows), SemiAnalysis InferenceX (78 rows), and MLPerf Inference Power v5.0/v5.1 (12 rows).

## 1. Leave-One-Model-Out (LOMO) CV: dense two-term decode (ML.ENERGY v3 H100)

Fitting `(a_w, c)` by relative least squares on 8 models and predicting the held-out 9th across its full batch sweep (`n = 88` points) gives overall geometric mean **`0.97×`** (`log-SD = 0.178`), and at `B = 64` **`0.95×`** (`0.73×–1.23×`, `log-SD = 0.180`). Fitted coefficients stay tightly stable (`a_w ≈ 0.19–0.21`, `c ≈ 0.0055–0.0061`).

| Held-out model (H100 chat) | Fit `a_w` | Fit `c` | OOS `B=64` | OOS full-sweep geom (min–max) |
|---|---:|---:|---:|---|
| `Qwen/Qwen3-14B` | 0.2079 | 0.00584 | 1.03× | 1.03× (0.93×–1.15×) |
| `Qwen/Qwen3-32B` | 0.2093 | 0.00587 | 1.08× | 1.06× (0.96×–1.15×) |
| `Qwen/Qwen3-8B` | 0.2054 | 0.00568 | 0.81× | 0.80× (0.71×–1.03×) |
| `google/gemma-3-12b-it` | 0.2018 | 0.00584 | 0.73× | 0.78× (0.65×–0.96×) |
| `google/gemma-3-27b-it` | 0.2029 | 0.00583 | 0.85× | 0.89× (0.74×–1.01×) |
| `meta-llama/Llama-3.1-405B-Instruct-FP8` | 0.2004 | 0.00625 | 1.23× | 1.17× (0.91×–1.38×) |
| `meta-llama/Llama-3.1-70B-Instruct` | 0.2033 | 0.00616 | 1.10× | 1.13× (1.06×–1.23×) |
| `meta-llama/Llama-3.1-8B-Instruct` | 0.2059 | 0.00564 | 0.81× | 0.80× (0.69×–1.00×) |
| `meta-llama/Llama-3.3-70B-Instruct` | 0.2047 | 0.00600 | 1.05× | 1.07× (1.04×–1.12×) |

## 2. Leave-One-Family-Out (LOMO) CV: MoE routing-aware decode (InferenceX)

Fitting `kappa_moe` on 5 MoE families and predicting the 6th held-out family across `n = 60` non-CDNA3-FP4 rows gives OOS `p50` geometric mean **`1.02×`** (`log-SD = 0.310`) and matched-interactivity `@75 tok/s` **`0.81×`** (`log-SD = 0.563`).

| Held-out MoE family | Rows | Train `kappa` (`@60` / `p50`) | OOS `p50` geom (min–max) | OOS `@75 tok/s` geom |
|---|---:|---|---:|---:|
| `deepseek/deepseek-r1` | 9 | 4.10 / 5.65 | 0.91× (0.81×–1.16×) | 0.63× |
| `minimax/minimax-m2.5` | 16 | 4.45 / 6.00 | 1.18× (0.77×–2.31×) | 0.84× |
| `moonshotai/kimi-k2.5` | 6 | 4.20 / 5.55 | 0.76× (0.42×–1.03×) | 0.65× |
| `openai/gpt-oss-120b` | 6 | 4.30 / 5.50 | 0.72× (0.58×–0.86×) | 1.29× |
| `qwen/qwen3.5-397b-a17b` | 16 | 4.95 / 6.10 | 1.24× (0.85×–2.05×) | 1.24× |
| `z-ai/glm-5` | 7 | 3.95 / 5.65 | 0.91× (0.63×–1.39×) | 0.30× |

## 3. True out-of-sample Tier-3 transfer check (5 ML.ENERGY MoEs absent from InferenceX)

Evaluates `estimate_it_energy` (Tier 3 routing-aware transfer, no idle) on MoE models that have **no** rows in InferenceX (`ML.ENERGY GPU J/tok × 1.599` reference). Geometric mean `pred / meas`: **`1.37×`** (`log-SD = 0.405`), band coverage: **`10/10 (100%)`**.

| Unseen MoE model | Task · Prec · GPU | `B` | Tier | Derived IT (`×1.599`) | Pred `[low / mid / high]` | Ratio | In band? |
|---|---|---:|---:|---:|---|---:|---|
| `meta-llama/llama-4-maverick` | lm-arena-chat · fp8 · H100 | 64 | T3 | 1.509 | 0.973 / **1.763** / 4.819 | 1.17× | Yes |
| `meta-llama/llama-4-scout` | lm-arena-chat · bf16 · H100 | 64 | T3 | 1.694 | 1.374 / **3.442** / 8.850 | 2.03× | Yes |
| `openai/gpt-oss-20b` | gpqa · mxfp4 · B200 | 64 | T3 | 0.128 | 0.065 / **0.150** / 0.409 | 1.18× | Yes |
| `openai/gpt-oss-20b` | gpqa · mxfp4 · H100 | 64 | T3 | 0.164 | 0.160 / **0.334** / 0.848 | 2.04× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · bf16 · B200 | 64 | T3 | 3.267 | 1.038 / **3.024** / 8.283 | 0.93× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · bf16 · H100 | 64 | T3 | 3.828 | 2.499 / **6.720** / 17.170 | 1.76× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · fp8 · B200 | 64 | T3 | 2.354 | 0.641 / **1.672** / 4.360 | 0.71× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · fp8 · H100 | 64 | T3 | 2.784 | 1.558 / **3.716** / 9.004 | 1.33× | Yes |
| `qwen/qwen3-30b-a3b` | lm-arena-chat · bf16 · B200 | 64 | T3 | 0.399 | 0.142 / **0.404** / 1.105 | 1.01× | Yes |
| `qwen/qwen3-30b-a3b` | lm-arena-chat · bf16 · H100 | 64 | T3 | 0.355 | 0.343 / **0.899** / 2.291 | 2.53× | Yes |

## 4. Out-of-sample long-output context scaling (`GPQA` vs. `lm-arena-chat`)

Tests the additive model-config KV decode law (`KV_BETA_J_PER_GB = 0.22 J/GB` × verified HF `config.json` KV bytes/tok) on models with both short chat (`~400–600` out) and long reasoning (`~5k–8k` out) at the same batch size in ML.ENERGY v3. Geometric mean `pred_ratio / meas_ratio`: **`1.0×`** (`log-SD = 0.055`).

| Model | Prec · GPU | `B` | Out (chat → GPQA) | KV KB/tok | Measured `GPQA/chat` | Predicted `GPQA/chat` | Pred / Meas |
|---|---|---:|---|---:|---:|---:|---:|
| `qwen/qwen3-14b` | bf16 · B200 | 64 | 609 → 6990 | 160.0 | 1.74× | 1.63× | **0.94×** |
| `qwen/qwen3-14b` | bf16 · H100 | 64 | 617 → 6711 | 160.0 | 1.67× | 1.60× | **0.96×** |
| `qwen/qwen3-235b-a22b` | bf16 · B200 | 64 | 869 → 9434 | 188.0 | 0.95× | 1.04× | **1.10×** |
| `qwen/qwen3-235b-a22b` | bf16 · H100 | 32 | 865 → 8955 | 188.0 | 0.94× | 1.03× | **1.09×** |
| `qwen/qwen3-235b-a22b` | fp8 · B200 | 64 | 869 → 9158 | 188.0 | 1.14× | 1.08× | **0.95×** |
| `qwen/qwen3-235b-a22b` | fp8 · H100 | 64 | 876 → 9020 | 188.0 | 1.09× | 1.07× | **0.98×** |
| `qwen/qwen3-30b-a3b` | bf16 · B200 | 64 | 929 → 8298 | 96.0 | 1.22× | 1.14× | **0.93×** |
| `qwen/qwen3-30b-a3b` | bf16 · H100 | 64 | 918 → 8116 | 96.0 | 1.11× | 1.14× | **1.02×** |
| `qwen/qwen3-32b` | bf16 · B200 | 64 | 631 → 7088 | 256.0 | 1.49× | 1.47× | **0.98×** |
| `qwen/qwen3-32b` | bf16 · H100 | 64 | 635 → 7058 | 256.0 | 1.46× | 1.46× | **1.00×** |
| `qwen/qwen3-8b` | bf16 · B200 | 64 | 643 → 8368 | 144.0 | 2.14× | 2.22× | **1.04×** |
| `qwen/qwen3-8b` | bf16 · H100 | 64 | 644 → 8367 | 144.0 | 2.24× | 2.22× | **0.99×** |

## 5. In-sample uncertainty band coverage, sharpness & IT/GPU bridge

These groups reuse calibration data. The shared GPU-to-IT conversion cannot validate host power independently. See [whole-server AC validation](Wall%20validation.md) for independent measurements.

| Validation bucket | `n` | Empirical coverage (`meas ∈ [lo, hi]`) | Geom `mid / meas` | Geom sharpness (`hi / lo`) | Center offset (`log`) |
|---|---:|---:|---:|---:|---:|
| ML.ENERGY dense H100 (`B ∈ [16, 256]`) | 64 | **95.3%** (61/64) | 0.91× | 4.7× | -0.20 |
| ML.ENERGY dense B200 (`B ∈ [16, 256]`) | 51 | **78.4%** (40/51) | 0.64× | 5.22× | -0.16 |
| InferenceX MoE `p50` via Tier-4 only (bypassing T1/T2) | 60 | **96.7%** (58/60) | 0.64× | 5.6× | -0.08 |

**Cross-dataset IT / GPU ratios (reference default `1.599×`, band `1.35–1.86×`)**

- Llama-3.1-8B B200 min (ML.ENERGY BF16 GPU vs MLPerf FP4 node_ac): GPU `0.0467` J vs IT `0.0642` J → **`1.37×`**
- openai/gpt-oss-120b B200 (ML.ENERGY GPQA B=64 GPU vs InferenceX 8k/1k p50 IT): GPU `0.181` J vs IT `0.723` J → **`4.0×`**
- deepseek/deepseek-r1 B200 (ML.ENERGY GPQA B=64 GPU vs InferenceX 8k/1k p50 IT): GPU `3.859` J vs IT `4.498` J → **`1.17×`**

## 6. Component shares & variance attribution (Tornado)

For a 500/500 dense 70B prompt at Google PUE `1.09` (`0.245 Wh` vs Google Aug 2025 median `0.24 Wh`):

| Component | `grams-per-token` (70B, PUE 1.09) | Google Aug 2025 median prompt |
|---|---:|---:|
| Accelerator (GPU / TPU) | 51.7% | 58.0% |
| Host (CPU / DRAM / network) | 31.0% | 25.0% |
| Provisioned idle | 9.1% | 10.0% |
| Facility PUE | 8.3% | 8.0% |

**Log-variance attribution across deployment types (1500 in / 500 out):**

| Deployment scenario | Total `hi / lo` | Grid + BTM variance share | IT energy variance share | PUE variance share |
|---|---:|---:|---:|---:|
| Pinned clean (Azure Sweden, DeepSeek-R1) | 11.0× | 0.0% | 99.9% | 0.1% |
| Multi-region neocloud (DeepInfra, DeepSeek-R1) | 29.1× | 44.6% | 55.0% | 0.4% |
| Unpinned + BTM (OpenAI, Llama-3.3-70B) | 4.0× | 4.7% | 93.8% | 1.5% |
| Unpinned + closed size (OpenAI, GPT-4o 200B est) | 5.3× | 3.3% | 95.7% | 1.0% |

## 7. External 2026 benchmarks, node-draw conservation & literature anchors

### 7a. Berget node-draw conservation invariant

- Checked `123` `(model, batch)` cells (`B ∈ {1, 8, 64}` across all `41` catalog models): **`0` dense TDP violations** (max `60.6%` TDP), **`5` total violations** under MoE effective-bandwidth step floor (max `121.9%` of node GPU TDP).
- H100 HBM3 roofline check: `DENSE_A_W_J_PER_GB × 3350 GB/s = 680.1 W <= 700 W` TDP.

These cases exceed the nominal GPU power budget at the assumed step time. The calculation combines modeled energy and timing. Neither is a power measurement.

| Model | Batch | Implied GPU power (W) | Node GPU TDP (W) |
|---|---:|---:|---:|
| `google/gemma-4-26b-a4b-it` | 64 | 743.1 | 700 |
| `mistralai/mixtral-8x7b-instruct` | 8 | 1414.9 | 1400 |
| `mistralai/mixtral-8x7b-instruct` | 64 | 1706.2 | 1400 |
| `qwen/qwen3-30b-a3b` | 64 | 778.7 | 700 |
| `qwen/qwen3-coder-30b-a3b-instruct` | 64 | 778.7 | 700 |

### 7b. Token-Energy Law (`arXiv:2610.28576`) GH200 & GB300 held-out dense cells

Geometric mean `pred / Token-Energy Law ref`: **`0.84×`** across `B = 8..32`, `4k..16k` context. GH200 cells track within `1.02–1.20×`; GB300 cells sit at `0.55–0.69×` because our flat `gb300 mult_dense = 0.52×` scales the byte terms down too, whereas `arXiv:2610.28576` measured GB300 `α ≈ 0.116` and `β ≈ 0.192 J/GB` nearly equal to GH200.

| Model | GPU | `B` | Context | Token-Energy ref (J/tok) | `grams-per-token` (J/tok) | Ratio |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | GH200 | 8 | 4000 | 0.395 | 0.473 | 1.20× |
| Qwen2.5-7B-Instruct | GH200 | 16 | 8000 | 0.284 | 0.330 | 1.16× |
| Qwen2.5-7B-Instruct | GH200 | 32 | 16000 | 0.309 | 0.335 | 1.08× |
| Qwen2.5-14B-Instruct | GH200 | 8 | 4000 | 0.843 | 0.986 | 1.17× |
| Qwen2.5-14B-Instruct | GH200 | 16 | 8000 | 0.710 | 0.784 | 1.10× |
| Qwen2.5-14B-Instruct | GH200 | 32 | 16000 | 0.924 | 0.942 | 1.02× |
| Qwen2.5-7B-Instruct | GB300 | 8 | 4000 | 0.358 | 0.246 | 0.69× |
| Qwen2.5-7B-Instruct | GB300 | 16 | 8000 | 0.263 | 0.172 | 0.65× |
| Qwen2.5-7B-Instruct | GB300 | 32 | 16000 | 0.295 | 0.174 | 0.59× |
| Qwen2.5-14B-Instruct | GB300 | 8 | 4000 | 0.771 | 0.513 | 0.67× |
| Qwen2.5-14B-Instruct | GB300 | 16 | 8000 | 0.667 | 0.408 | 0.61× |
| Qwen2.5-14B-Instruct | GB300 | 32 | 16000 | 0.887 | 0.490 | 0.55× |

### 7c. SIMPLE Table 7 (`arXiv:2611.03330`) reasoning-length KV scaling & 68k agentic cache

Model-to-model comparison: SIMPLE Table 7 reports the paper's own *estimated* decode energy, not measurements. Our column runs the production `energy()` path (GPU decode energy per output token, `B = 256`, BF16, 105-token prompt). Qwen3-1.7B falls below the `7B` two-term dense threshold and uses the EcoLogits fallback, whose large per-token static term dilutes KV growth; this is a known under-prediction of reasoning-length scaling for small models.

| Model | Output budget | SIMPLE estimate (mJ/tok) | SIMPLE growth | `grams-per-token` (mJ/tok) | Our growth | Our branch |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (SIMPLE T7) | 2048 -> 11896 | 43.6 -> 190.4 | 4.37× | 174.7 -> 298.9 | 1.71× | EcoLogits fallback (<7B) |
| R1-Distill-Llama-8B (SIMPLE T7) | 2048 -> 8145 | 64.0 -> 167.3 | 2.61× | 76.1 -> 164.0 | 2.16× | two-term dense |

- **68k agentic prefix caching (`Llama-3.1-8B`, 93% hit rate):** measured `-62.6%` request energy (KV `86.0%` of remaining) vs. predicted `-75.3%` (decode `54.3%` of remaining).

### 7d. Vellaisamy et al. (`arXiv:2608.28044`) MoE vs. dense `B1/B16` amortisation & H200/H100

| Model | `C=512` `B1/B16` | `C=1k` `B1/B16` | `C=2k` `B1/B16` | `C=4k` `B1/B16` |
|---|---:|---:|---:|---:|
| Llama-3.1-8B (dense) | 13.18× | 12.50× | 11.34× | 9.62× |
| Qwen3-30B-A3B (MoE) | 4.70× | 4.67× | 4.61× | 4.49× |
| Mixtral-8x7B (MoE) | 6.06× | 6.04× | 6.01× | 5.94× |

- **Context-length batching collapse:** Every model shows monotonically declining `B1/B16` batching gain as context grows (`512 -> 4k`), matching `arXiv:2608.28044` because the additive KV read term is batch-independent. Note: our routed-expert vLLM/SGLang model reads only `k` experts at `B = 1` (so MoE `B1/B16` is smaller than Vellaisamy's HF-eager all-expert launch).
- **H200/H100 ratio:** Vellaisamy dense range `0.61–0.84×` vs. our `mult_dense = 0.85×` (band `0.80–0.95×`, upper edge) and `mult_moe = 0.67×`.

### 7e. Opt-in speculative decoding (`arXiv:2610.40287`)

The paper reports only the scheme with the largest saving per model and batch (Table 2, CUDA graph capture on). Its 54% single-stream median is that best scheme per model across all 11 models (block drafters on most), not an MTP figure. Bands below use only cells where the named method was the best scheme, or bounds from them.

| Case | Paper evidence | `grams-per-token` decode band `(lo, mid, hi)` |
|---|---|---|
| Dense MTP B=1 | Not measured as best (block drafters 54-77% lead); MTP best at B=8: 48-62% | `(0.40, 0.55, 0.75)` |
| Dense MTP B=64 | 25-52% (gemma-4-12B-it, gemma-4-31B-it) | `(0.48, 0.65, 0.85)` |
| MoE MTP B=1 | 15-39% (4 MoE models) | `(0.61, 0.70, 0.85)` |
| MoE MTP B=64 | 15-36% (4 MoE models) | `(0.64, 0.72, 0.85)` |
| Dense EAGLE3 B=1 | Never best; bounded by best scheme 54-62% on Qwen3 | `(0.45, 0.65, 0.90)` |
| Dense EAGLE3 B=64 | Costs energy on Qwen3-14B (Section 4) | `(0.75, 0.92, 1.10)` |
| MoE EAGLE3 B=1 | Bounded by GLM-4.7-Flash MTP head, 22% | `(0.78, 0.90, 1.05)` |
| MoE EAGLE3 B=64 | Bounded by GLM-4.7-Flash MTP head, 15% | `(0.85, 0.97, 1.10)` |

The web comparison uses the dense EAGLE band at B=8 for Live and B=64 for Batch.

### 7f. Published literature anchors (Wh and CO2e, with basis annotations)

| Anchor | Published Wh | Our Wh | Published CO2e | Our CO2e | Scope / basis note |
|---|---|---|---|---|---|
| [Google Gemini Apps (Aug 2025, median prompt)](https://arxiv.org/abs/2508.15734) | 0.24 Wh comprehensive (0.10 Wh active-chip narrow) | 0.244 Wh (70B dense proxy, PUE 1.09, 1.11x idle) | 0.030 gCO2e (market-based electricity + allocated Scope 1 + Scope 3 incl. embodied) | 0.084 g electricity only (US location-based 345 g/kWh); +0.0034 g server embodied | Electricity compared directly: 1.02x Google's comprehensive 0.24 Wh. CO2e not comparable: Google's total adds market-based factors and Scope 1/3 terms (incl. embodied) under its own allocation; we do not attribute the gap to one cause. |
| [Mistral Large 2 (Jul 2025 LCA, 400-token Le Chat response)](https://mistral.ai/news/our-contribution-to-a-global-environmental-standard-for-ai/) | not separately published | 0.413 Wh (123B dense, assumed 500-token prompt, FR PUE 1.25) | 1.14 gCO2e (marginal inference impact per response; training reported separately) | 0.022 gCO2e (FR 41 g/kWh, inference + server embodied) | UNRESOLVED ~51x gap. Mistral does not publish Wh, utilisation, batch, hardware count, or how embodied and facility impacts are allocated per response, so the cause cannot be isolated. Candidates (none confirmed): lower serving utilisation, LCA boundary and allocation, grid factor, and response length/mix. |
| [Epoch AI GPT-4o (Feb 2025, ~500 output tokens)](https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use) | ~0.30 Wh | 0.191 Wh (70B dense 8-bit proxy, PUE 1.17; band 0.120-0.420 Wh) | not published by Epoch (0.30 Wh x 367 g/kWh = 0.11 g for reference) | 0.070 gCO2e (US-PJM 367 g/kWh) | Single proxy run for all three values. Epoch's 0.30 Wh is inside our band; our mid is 0.64x Epoch. GPT-4o size and serving precision are undisclosed. |
