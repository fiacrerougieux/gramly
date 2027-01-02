# Model validation report

*Generated: 2027-01-02 (`grams-per-token v0.14.0`) by `scripts/validate_model.py`.*

Offline calibration and validation across vendored ML.ENERGY v3, SemiAnalysis InferenceX and MLCommons MaxQ wall measurements.

## Grouped transfer across model families

Each outer fold withholds one publisher namespace across both datasets, including all sizes, precisions and deployments. For example, the Qwen MoE fold excludes Qwen dense measurements too. Only three dense and six MoE groups are available. Repeated rows within a family are dependent.

| GPU observations | Groups | Rows | Predicted/measured (row geom) | Equal-group geom | Median error factor | Band hits | Geom high/low |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 3 | 174 | 1.032× | 0.965× | 1.16× | 158/174 (90.8%) | 2.93× |
| moe | 6 | 66 | 1.003× | 0.927× | 1.16× | 58/66 (87.9%) | 3.62× |

The error factor is the larger of predicted/measured and its inverse. For each outer fit, inner folds leave out each remaining group in turn and refit every coefficient. The band divides and multiplies the prediction by the nearest-rank 90th percentile of inner error factors. The hit rate measures held-out agreement. These few groups cannot establish a calibrated 90% interval.

| Sample | Held-out publisher | Rows | Dense a | Dense c | B200 κ | Band factor | Hits | Predicted/measured | GPUs unseen in training |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| dense | google | 29 | 0.1989 | 0.00578 | n/a | 1.66× | 29 | 0.807× | none |
| dense | meta-llama | 87 | 0.1912 | 0.00717 | n/a | 1.49× | 71 | 1.207× | none |
| dense | qwen | 58 | 0.2158 | 0.00555 | n/a | 2.14× | 58 | 0.923× | none |
| moe | deepseek | 9 | 0.2047 | 0.00589 | 2.65 | 2.13× | 8 | 0.909× | mi300x |
| moe | minimax | 16 | 0.2047 | 0.00589 | 2.90 | 1.68× | 12 | 1.346× | none |
| moe | moonshotai | 6 | 0.2047 | 0.00589 | 2.50 | 1.71× | 4 | 0.723× | none |
| moe | openai | 6 | 0.2047 | 0.00589 | 2.65 | 1.92× | 6 | 0.802× | none |
| moe | qwen | 22 | 0.2158 | 0.00555 | 2.70 | 1.97× | 21 | 1.025× | gb200, gb300, rtx6000pro |
| moe | z-ai | 7 | 0.2047 | 0.00589 | 2.60 | 2.13× | 7 | 0.873× | none |

Dense fits use relative least squares on ML.ENERGY H100 chat sweeps, with maximum sequences as a batch proxy. B200 gets a separate multiplier. Known artefacts are excluded. The MoE fit uses InferenceX GPU medians at assumed batch 64, excluding provisioned TDP and MI325X FP4. It includes RTX 6000 Pro even though the production hardware catalogue lacks that entry.

MoE decode uses the refitted dense coefficients and a routing scale fitted on B200, which spans all six families. The grid from 0.05 to 20 in steps of 0.05 minimises squared log error including prefill and KV. This B200 scale has a different reference from production κ. Architecture, the external Qwen expert-coverage curve, prefill and KV assumptions stay fixed. The test assesses this refitted estimator on held-out energy data. It cannot establish independent physical validation of production estimates.

Each non-reference GPU multiplier is the geometric mean measured/base ratio on training rows for that GPU. An unseen GPU uses the pooled training ratio for its sample. Per-fold multipliers are in `--json` under `grouped_cv`.

- MoE hardware seen in training (61 rows) had a median error factor of 1.15× and geometric mean predicted/measured of 1.016×.
- MoE hardware unseen in training (5 rows) had a median error factor of 1.51× and geometric mean predicted/measured of 0.857×.

## Additional diagnostics

Sections 1 and 2 refit selected coefficients. Sections 3 and 5 report in-sample GPU agreement. Section 5 separately scores whole-server AC measurements. These checks do not validate the closed-model EcoLogits fallback.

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

## 2. Partial refit with fixed hardware multipliers (InferenceX)

Only the routing coefficient is refitted. Targets use measured GPU medians and GPU curves, excluding provisioned TDP and modelled IT. Hardware multipliers retain information from InferenceX, including held-out families.

Fitting `kappa_moe` on 5 MoE families and predicting the 6th held-out family across `n = 65` non-CDNA3-FP4 rows gives a `p50` geometric mean **`1.01×`** (`log-SD = 0.286`) and curve estimates at `75 tok/s` (clamped to available rates, median if missing) **`0.79×`** (`log-SD = 0.559`).

| Held-out MoE family | Rows | Train `kappa` (`@60` / `p50`) | Fold `p50` geom (min–max) | Fold `@75 tok/s` geom |
|---|---:|---|---:|---:|
| `deepseek/deepseek-r1` | 9 | 4.55 / 6.40 | 0.97× (0.84×–1.21×) | 0.63× |
| `minimax/minimax-m2.5` | 16 | 5.05 / 6.80 | 1.25× (0.77×–2.43×) | 0.94× |
| `moonshotai/kimi-k2.5` | 6 | 4.65 / 6.30 | 0.81× (0.46×–1.06×) | 0.69× |
| `openai/gpt-oss-120b` | 6 | 4.75 / 6.25 | 0.77× (0.60×–0.93×) | 1.42× |
| `qwen/qwen3.5-397b-a17b` | 21 | 5.10 / 6.60 | 1.07× (0.54×–1.54×) | 0.92× |
| `z-ai/glm-5` | 7 | 4.40 / 6.30 | 0.86× (0.67×–1.16×) | 0.30× |

## 3. Tier-3 calibration check (5 ML.ENERGY MoEs absent from InferenceX)

The routing coefficient uses both ML.ENERGY and InferenceX. Each eligible B=64 row counts once, using chat for Llama and Qwen and GPQA for GPT-OSS. Known artefacts are excluded. The GPU prediction includes prefill for an assumed 300-token prompt and decode at the reported mean output length. The range varies batch, prefill efficiency, routing and hardware, excluding host, idle and cooling.

Both columns use GPU joules per output token. Geometric mean `pred / meas`: **`1.35×`** (`log-SD = 0.403`), band coverage: **`14/14 (100%)`**. Giving each model equal weight yields a geometric mean ratio of **`1.44×`**.

| MoE model | Task · Prec · GPU | `B` | Boundary | Measured GPU | Pred `[low / mid / high]` | Ratio | In band? |
|---|---|---:|---:|---:|---|---:|---|
| `meta-llama/llama-4-maverick` | lm-arena-chat · fp8 · 8x H100 | 64 | GPU | 0.944 | 0.624 / **1.103** / 2.980 | 1.17× | Yes |
| `meta-llama/llama-4-scout` | lm-arena-chat · bf16 · 4x H100 | 64 | GPU | 1.059 | 0.873 / **2.153** / 5.468 | 2.03× | Yes |
| `meta-llama/llama-4-scout` | lm-arena-chat · bf16 · 8x H100 | 64 | GPU | 1.261 | 0.873 / **2.153** / 5.469 | 1.71× | Yes |
| `openai/gpt-oss-20b` | gpqa · mxfp4 · 1x B200 | 64 | GPU | 0.080 | 0.041 / **0.094** / 0.253 | 1.18× | Yes |
| `openai/gpt-oss-20b` | gpqa · mxfp4 · 1x H100 | 64 | GPU | 0.102 | 0.102 / **0.209** / 0.524 | 2.04× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · bf16 · 4x B200 | 64 | GPU | 2.043 | 0.658 / **1.891** / 5.122 | 0.93× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · bf16 · 8x B200 | 64 | GPU | 2.542 | 0.658 / **1.891** / 5.122 | 0.74× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · bf16 · 8x H100 | 64 | GPU | 2.394 | 1.586 / **4.203** / 10.609 | 1.76× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · fp8 · 2x B200 | 64 | GPU | 1.472 | 0.407 / **1.046** / 2.695 | 0.71× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · fp8 · 4x H100 | 64 | GPU | 1.741 | 0.991 / **2.324** / 5.559 | 1.33× | Yes |
| `qwen/qwen3-235b-a22b` | lm-arena-chat · fp8 · 8x H100 | 64 | GPU | 2.116 | 0.991 / **2.324** / 5.559 | 1.10× | Yes |
| `qwen/qwen3-30b-a3b` | lm-arena-chat · bf16 · 1x B200 | 64 | GPU | 0.249 | 0.090 / **0.253** / 0.684 | 1.01× | Yes |
| `qwen/qwen3-30b-a3b` | lm-arena-chat · bf16 · 1x H100 | 64 | GPU | 0.222 | 0.218 / **0.562** / 1.416 | 2.53× | Yes |
| `qwen/qwen3-30b-a3b` | lm-arena-chat · bf16 · 2x H100 | 64 | GPU | 0.272 | 0.218 / **0.562** / 1.416 | 2.07× | Yes |

## 4. Long-output context scaling (`GPQA` vs. `lm-arena-chat`)

Compares total GPU energy per output token including an assumed 300-token prompt. Tests the additive model-config KV decode law (`KV_BETA_J_PER_GB = 0.22 J/GB` × verified HF `config.json` KV bytes/tok) on models with both short chat (`~400–600` out) and long reasoning (`~5k–8k` out) at the same batch size in ML.ENERGY v3. Geometric mean `pred_ratio / meas_ratio`: **`1.0×`** (`log-SD = 0.054`).

| Model | Prec · GPU | `B` | Out (chat → GPQA) | KV KB/tok | Measured `GPQA/chat` | Predicted `GPQA/chat` | Pred / Meas |
|---|---|---:|---|---:|---:|---:|---:|
| `qwen/qwen3-14b` | bf16 · B200 | 64 | 609 → 6990 | 160.0 | 1.74× | 1.63× | **0.94×** |
| `qwen/qwen3-14b` | bf16 · H100 | 64 | 617 → 6711 | 160.0 | 1.67× | 1.60× | **0.96×** |
| `qwen/qwen3-235b-a22b` | bf16 · B200 | 64 | 869 → 9434 | 188.0 | 0.95× | 1.04× | **1.10×** |
| `qwen/qwen3-235b-a22b` | bf16 · H100 | 32 | 865 → 8955 | 188.0 | 0.94× | 1.02× | **1.09×** |
| `qwen/qwen3-235b-a22b` | fp8 · B200 | 64 | 869 → 9158 | 188.0 | 1.14× | 1.07× | **0.94×** |
| `qwen/qwen3-235b-a22b` | fp8 · H100 | 64 | 876 → 9020 | 188.0 | 1.09× | 1.07× | **0.98×** |
| `qwen/qwen3-30b-a3b` | bf16 · B200 | 64 | 929 → 8298 | 96.0 | 1.22× | 1.14× | **0.93×** |
| `qwen/qwen3-30b-a3b` | bf16 · H100 | 64 | 918 → 8116 | 96.0 | 1.11× | 1.13× | **1.02×** |
| `qwen/qwen3-32b` | bf16 · B200 | 64 | 631 → 7088 | 256.0 | 1.49× | 1.46× | **0.98×** |
| `qwen/qwen3-32b` | bf16 · H100 | 64 | 635 → 7058 | 256.0 | 1.46× | 1.46× | **1.00×** |
| `qwen/qwen3-8b` | bf16 · B200 | 64 | 643 → 8368 | 144.0 | 2.14× | 2.22× | **1.04×** |
| `qwen/qwen3-8b` | bf16 · H100 | 64 | 644 → 8367 | 144.0 | 2.24× | 2.22× | **0.99×** |

## 5. Coverage and sharpness by measurement boundary

GPU calibration uses raw joules per output token. The parametric predictor uses the default single-node batch range with known precision. ML.ENERGY uses an assumed 300-token prompt. InferenceX uses the scenario lengths and measured GPU medians, bypassing empirical lookup. Hardware multipliers remain fixed.

| Validation bucket | `n` | Empirical coverage (`meas ∈ [lo, hi]`) | Geom `mid / meas` | Geom sharpness (`hi / lo`) | Center offset (`log`) |
|---|---:|---:|---:|---:|---:|
| ML.ENERGY dense H100 (`B ∈ [16, 256]`) | 64 | **92.2%** (59/64) | 0.91× | 4.52× | -0.20 |
| ML.ENERGY dense B200 (`B ∈ [16, 256]`) | 51 | **78.4%** (40/51) | 0.64× | 5.05× | -0.17 |
| ML.ENERGY MoE H100 (`B ∈ [16, 256]`) | 53 | **64.2%** (34/53) | 1.73× | 5.98× | -0.03 |
| ML.ENERGY MoE B200 (`B ∈ [16, 256]`) | 27 | **88.9%** (24/27) | 0.87× | 7.22× | +0.00 |
| InferenceX MoE GPU `p50` | 65 | **93.8%** (61/65) | 0.58× | 5.41× | -0.09 |

### External whole-server AC measurements

The [wall audit](Wall%20validation.md) compares default active server IT predictions with measured AC watts divided by output tokens/s. These power-limited runs use an assumed 500-token prompt. Differences in serving conditions limit transfer. No PUE is applied.

Band hits **0/6**, geometric mean predicted/measured **4.41×**, geometric mean high/low **4.17×**.

### Facility energy

No matched facility measurements are available in these inputs. Section 6 compares component shares for context only. Unpaired GPU and server runs cannot establish a host overhead ratio.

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
| Pinned clean (Azure Sweden, DeepSeek-R1) | 10.5× | 0.0% | 99.9% | 0.1% |
| Multi-region neocloud (DeepInfra, DeepSeek-R1) | 50.2× | 54.3% | 45.4% | 0.3% |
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

### 7b. Token-Energy Law (`arXiv:2610.28576`) GH200 & GB300, model against model

Geometric mean `pred / Token-Energy Law ref`: **`0.84×`** across `B = 8..32`, `4k..16k` context. This compares our formula with theirs at a speed we assume, not with their readings, so it isn't a held-out test. GH200 cells track within `1.02–1.20×`; GB300 cells sit at `0.55–0.69×` because our flat `gb300 mult_dense = 0.52×` scales the byte terms down too, whereas `arXiv:2610.28576` measured GB300 `α ≈ 0.116` and `β ≈ 0.192 J/GB` nearly equal to GH200.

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

Model-to-model comparison: SIMPLE Table 7 reports the paper's own *estimated* decode energy, not measurements. Our column runs the production `energy()` path (GPU decode energy per output token, `B = 256`, BF16, 105-token prompt). Both models use the two-term dense formula.

| Model | Output budget | SIMPLE estimate (mJ/tok) | SIMPLE growth | `grams-per-token` (mJ/tok) | Our growth | Our branch |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (SIMPLE T7) | 2048 -> 11896 | 43.6 -> 190.4 | 4.37× | 28.2 -> 152.4 | 5.41× | two-term dense |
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
| Dense EAGLE3 B=1 | Never best; bounded by best scheme 54-62% on Qwen3 | `(0.45, 0.65, 1.30)` |
| Dense EAGLE3 B=64 | Costs energy on Qwen3-14B (Section 4) | `(0.75, 0.92, 1.30)` |
| MoE EAGLE3 B=1 | Bounded by GLM-4.7-Flash MTP head, 22% | `(0.78, 0.90, 1.30)` |
| MoE EAGLE3 B=64 | Bounded by GLM-4.7-Flash MTP head, 15% | `(0.85, 0.97, 1.30)` |

The web comparison uses the dense EAGLE band at B=8 for Live and B=64 for Batch.

### 7f. Published literature anchors (Wh and CO2e, with basis annotations)

| Anchor | Published Wh | Our Wh | Published CO2e | Our CO2e | Scope / basis note |
|---|---|---|---|---|---|
| [Google Gemini Apps (Aug 2025, median prompt)](https://arxiv.org/abs/2508.15734) | 0.24 Wh comprehensive (0.10 Wh chip only, in the most efficient 10% of data centres) | 0.244 Wh (70B dense proxy, PUE 1.09, 1.11x idle) | 0.030 gCO2e (market-based electricity + allocated Scope 1 + Scope 3 incl. embodied) | 0.084 g electricity only (US location-based 345 g/kWh); +0.0027 g server embodied | Electricity compared directly: 1.02x Google's comprehensive 0.24 Wh. CO2e not comparable: Google's total adds market-based factors and Scope 1/3 terms (incl. embodied) under its own allocation; we do not attribute the gap to one cause. |
| [Mistral Large 2 (Jul 2025 LCA, 400-token Le Chat response)](https://mistral.ai/news/our-contribution-to-a-global-environmental-standard-for-ai/) | not separately published | 0.413 Wh (123B dense, assumed 500-token prompt, FR PUE 1.25) | 1.14 gCO2e (marginal inference impact per response; training reported separately) | 0.021 gCO2e (FR 41 g/kWh, inference + server embodied) | UNRESOLVED ~54x gap. Mistral does not publish Wh, utilisation, batch, hardware count, or how embodied and facility impacts are allocated per response, so the cause cannot be isolated. Candidates (none confirmed): lower serving utilisation, LCA boundary and allocation, grid factor, and response length/mix. |
| [Epoch AI GPT-4o (Feb 2025, ~500 output tokens)](https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use) | ~0.30 Wh | 0.191 Wh (70B dense 8-bit proxy, PUE 1.17; band 0.120-0.420 Wh) | not published by Epoch (0.30 Wh x 367 g/kWh = 0.11 g for reference) | 0.070 gCO2e (US-PJM 367 g/kWh) | Single proxy run for all three values. Epoch's 0.30 Wh is inside our band; our mid is 0.64x Epoch. GPT-4o size and serving precision are undisclosed. |
