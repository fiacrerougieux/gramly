# Systemic Analysis of Closed AI Model Sizes and Inference Energy Implications (Through December 2026)

> Research draft. Numerical claims and citations await independent verification.

**Date:** 22 December 2026
**Scope:** Closed-weight commercial LLMs (OpenAI, Anthropic, Google DeepMind, xAI, Amazon, Cohere, Mistral) through December 2026
**Companion Evidence Inventories:**
- [closed_model_sizing_evidence_inventory.json](./evidence_inventory.json) (24 structured records)
- [closed_model_sizing_evidence_inventory.csv](./evidence_inventory.csv) (24 flat rows)

---

## Executive Summary

No major frontier closed-model provider (OpenAI, Anthropic, Google DeepMind, xAI, or Amazon) has publicly disclosed exact parameter counts for any commercial model currently in service as of December 2026. Yet parameter size uncertainty is not a secondary detail for inference energy accounting: a live variance decomposition of Gramly's 20 closed-model tiers in [closed_model_sizes.json](../../data/closed_model_sizes.json) (`SIZE-24`) shows that **size uncertainty alone accounts for 40.3% to 90.1% (median ~61%) of total log-energy variance**, exceeding serving/hardware uncertainty on 19 of 20 tiers.

This systemic investigation combines primary-source evidence through December 2026 with live empirical audits of Gramly's codebase ([token_carbon.py](../../token_carbon.py)) and open-weight model catalog. Four central findings emerge:

1. **Contrary to popular intuition, total parameters ($P_{\text{tot}}$) dominate batched MoE inference energy more than active parameters ($P_{\text{act}}$).** Under continuous batching ($B = 32\text{--}64$), the coupon-collector union of routed experts activates most of the weight table on every decode step. In Gramly's calibrated MoE physics (`moe_decode_j_raw` with $E=256, K=8$, `SIZE-24`), the log-log energy elasticity to `total_b` is **0.652 to 0.790**, whereas the elasticity to `active_b` is only **0.209 to 0.344**. This aligns with our earlier live audit of ML.ENERGY v3 ($N=452$ clean rows), where $\ln(P_{\text{tot}})$ alone explained $R^2 = 0.563$ of $\ln(\text{J/tok})$ versus $R^2 = 0.333$ for $\ln(P_{\text{act}})$. Consequently, black-box methods that bound or estimate $P_{\text{tot}}$ (Incompressible Knowledge Probes `SIZE-05` and Nikolić memorisation floors `SIZE-06`) carry far higher value for energy estimation than previously assumed.
2. **Gramly's current code has a critical structural bug for closed models: the legacy `routing=None` GPU-cliff fallback.** Because closed models lack a published `(num_experts, active_experts)` routing tuple, [token_carbon.py](../../token_carbon.py#L1760-L1789) drops them out of the calibrated MoE decode path and into the legacy EcoLogits branch (`gpus * f_e`), where `gpus` rounds up to a power of 2 on 80 GB H100s (`SIZE-24`). This creates discontinuous **2.00x energy cliffs** at `total_b` = 533B, 1,067B, 2,133B, and 4,267B. As a result, `gpt-astra` (4.5T / 150B) is estimated at **26.21 Wh** (500 in / 500 out), exactly **2.00x** `claude-fable` (3.5T / 150B, 13.14 Wh), and **2.01x** higher than calibrated MoE physics (`5.75 Wh` vs `11.54 Wh` at 8-bit) purely because 4,500B crosses the 64-to-128 H100 cliff.
3. **Open-weight fine-grained MoE architectures follow a tight sublinear sparsity scaling law.** Across 14 deduplicated 2025–2026 fine-grained open-weight MoEs in `token_carbon.MODELS` (`SIZE-23`), $\ln(P_{\text{act}}) = -0.894 + 0.670 \ln(P_{\text{tot}})$ ($r = 0.921$, $R^2 = 0.849$, residual SD $= 0.378$, 90% factor $1.86\times$). Activation ratios ($P_{\text{act}}/P_{\text{tot}}$) fall systematically from 15–17% at 20–30B to 3.2–5.5% at 671B–1T, extrapolating to 2.5–3.6% at 1.6T–4.5T. Gramly's current closed-model `active_b` midpoints sit **+31% to +55% above** this open-weight trend at 700B–4.5T.
4. **Epistemic limits remain hard.** Even after fusing all public signals (IKP knowledge probes, Nikolić memorisation floors, within-vendor decode speed ratios, Cerebras wafer-scale anchors, and within-vendor price ratios), honest 90% uncertainty intervals remain **~2.6x to 3.2x each way on $P_{\text{tot}}$** (after floor truncation) and **~4x to 8x (low-to-high) on $P_{\text{act}}$**. Exact logit-rank extraction (`SIZE-01`, `SIZE-02`) is blocked on frontier reasoning APIs that strip logprobs, and major providers (xAI Grok 3/4, Amazon Nova, Google Gemini 4 Carbon/Argon/Hydrogen) currently have zero empirical black-box sizing anchors in Gramly.

---

## 1. Why Closed-Model Size Matters for Inference Energy (Physics & Sensitivity Audit)

To prioritize which sizing signals matter most, we must first understand how total parameters ($P_{\text{tot}}$), active parameters ($P_{\text{act}}$), and architectural sparsity ($P_{\text{act}}/P_{\text{tot}}$) enter inference energy physics.

### 1.1 Physical Channels Linking Model Size to Electricity

| Architectural Quantity | Primary Physical Channel | Dominant Workload Regime | Effect on Electricity per Token |
|---|---|---|---|
| **Total parameters ($P_{\text{tot}}$)** | (1) HBM weight bytes read per decode step under batching ($B \ge 32$): coupon-collector union of routed experts approaches $P_{\text{tot}}$; (2) Minimum GPU/TPU count $N_{\text{dev}} \ge \lceil 1.2 P_{\text{tot}} b / \text{VRAM} \rceil$, setting static idle power, host overhead, EP/TP interconnect traffic, and embodied carbon. | Batched interactive & offline decode ($B \ge 16$); multi-node MoE serving. | **Dominant driver** of batched decode HBM energy and minimum hardware footprint. |
| **Active parameters ($P_{\text{act}}$)** | (1) Compute FLOPs per token ($\approx 2 P_{\text{act}}$ FLOPs/tok for prefill and decode GEMMs); (2) Single-request ($B=1$) weight bytes read per decode step. | Prefill-heavy prompts (uncached long context), reasoning chains at very high $B$ (compute-bound), and low-batch ($B=1\text{--}4$) latency-optimized decode. | Linear driver of prefill energy and decode compute floor; secondary to $P_{\text{tot}}$ in memory-bound batched MoE decode. |
| **Sparsity & expert granularity ($E, K$)** | Controls how quickly active-weight union saturates toward $P_{\text{tot}}$ with batch size $B$: $f_{\text{read}}(B) \approx 1 - (1 - K/E)^B$ (with skew adjustments). | Intermediate batching ($B = 4\text{--}64$). | Finer-grained MoEs (higher $E/K$, e.g., DeepSeek-V3 $256/8$) delay full-table saturation to higher $B$ but increase all-to-all dispatch overhead. |
| **Precision ($b$ bits/param)** | Scales HBM bytes per parameter ($b/8$) and tensor-core throughput (BF16 vs FP8 vs FP4/MXFP4). | All regimes (especially memory-bound decode and minimum GPU count). | Halving precision (BF16 to FP8, or FP8 to FP4) halves minimum $N_{\text{dev}}$ and HBM weight bytes, though small-batch kernel overhead can invert gains (see Investigation 3). |
| **KV-cache bytes/tok ($K_{\text{KV}}$)** | Determined by hidden dim, GQA/MLA compression, and sliding-window ratio, not directly by $P_{\text{tot}}$ or $P_{\text{act}}$. | Long-context agentic coding ($L \ge 16\text{k}$). | Scales decode energy linearly with context length $L$, independent of batch size $B$. |

### 1.2 Live Audit of Gramly's Energy Elasticities (`SIZE-24`)

Executing [token_carbon.py](../../token_carbon.py#L1730-L1820) directly (`SIZE-24`) reveals a stark divergence between Gramly's **current legacy path for closed models** (`routing=None`) and its **calibrated MoE-routed path** (`routing=(256, 8, 1.0, 1.0)`):

#### A. Current Legacy Path (`routing=None`): Discontinuous GPU Cliffs
Because closed models have no published `(E, K)` routing tuple, `use_routing_moe` evaluates to `False` ([token_carbon.py](../../token_carbon.py#L1768)). Execution falls into the legacy EcoLogits branch (`gpus * f_e`, lines 1784–1785), where `gpus = 2 ** ceil(log2(ceil(1.2 * total_b * bpp / 80)))`. Sweeping `total_b` at fixed `active_b = 80B` (500 in / 500 out, default settings) produces exact 2.00x step cliffs:

| `total_b` (B) | Implied H100-80GB `gpus` | Gramly `it_wh` (500 in / 500 out) | Step Jump |
|---|---|---|---|
| 400 | 8 | 1.1455 Wh | baseline |
| 600 – 1,000 | 16 | 2.2496 Wh | **1.96x jump at 533B** |
| 1,200 – 2,000 | 32 | 4.4579 Wh | **1.98x jump at 1,067B** |
| 2,500 – 4,000 | 64 | 8.8743 Wh | **1.99x jump at 2,133B** |
| 4,500 – 8,000 | 128 | 17.7073 Wh | **2.00x jump at 4,267B** |

At a 1,600B / 80B baseline (`claude-opus-5.5`), this legacy branch yields local log-log elasticities of **0.990 on `total_b`** and **0.548 on `active_b`** for short chat (0.897 / 0.551 for 20k-context agent coding with 80% cache hit; 0.983 / 0.539 for 8k-output reasoning). Comparing legacy vs calibrated MoE-routed physics at 8-bit quantization (500 in / 500 out, $B=64$):

| Model Archetype (`total_b / active_b`) | Legacy Path (`routing=None`, q=8) | Calibrated MoE Path (`E=256, K=8`, q=8) | Legacy / MoE Ratio |
|---|---|---|---|
| Haiku / Luna (`150B / 12B`) | 0.1538 Wh (`gpus=4`) | 0.2359 Wh | **0.65x** (underpredicts) |
| Sonnet 5.5 (`700B / 50B`) | 0.8425 Wh (`gpus=16`) | 1.0602 Wh | **0.79x** (underpredicts) |
| Opus 5.5 (`1600B / 80B`) | 2.0397 Wh (`gpus=32`) | 2.2085 Wh | **0.92x** |
| Gemini 3 Pro (`2000B / 90B`) | 2.1658 Wh (`gpus=32`) | 2.6985 Wh | **0.80x** |
| Fable 5 (`3500B / 150B`) | 5.7942 Wh (`gpus=64`) | 4.6735 Wh | **1.24x** (overpredicts) |
| GPT-6 Astra (`4500B / 150B`) | 11.5376 Wh (`gpus=128`) | 5.7457 Wh | **2.01x** (cliff distortion) |

#### B. Calibrated MoE-Routed Physics (`E=256, K=8`): Smooth Elasticities Across Batch Size
Even after eliminating the legacy GPU cliff, `total_b` remains the dominant size elasticity across realistic serving batch sizes ($B = 8\text{--}256$, base `1600B / 80B`, 500 in / 500 out, q=8):

| Batch Size $B$ | MoE-Routed `server_wh` | Elasticity to `total_b` ($\partial \ln E / \partial \ln P_{\text{tot}}$) | Elasticity to `active_b` ($\partial \ln E / \partial \ln P_{\text{act}}$) |
|---|---|---|---|
| $B = 8$ | 5.7248 Wh | **0.716** | **0.284** |
| $B = 32$ | 3.0433 Wh | **0.790** | **0.209** |
| $B = 64$ | 2.2085 Wh | **0.779** | **0.220** |
| $B = 256$ | 1.1347 Wh | **0.652** | **0.344** |

**Key takeaway:** Sizing efforts that pin down $P_{\text{tot}}$ (via IKP and Nikolić floors) reduce batched-decode energy variance by roughly **3x more per unit log-uncertainty** than sizing $P_{\text{act}}$, whereas $P_{\text{act}}$ becomes increasingly important at very high batching ($B \ge 256$, compute-bound) and in uncached prefill-dominated workloads.

### 1.3 Variance Decomposition of Gramly's Current 20 Closed-Model Tiers (`SIZE-24`)

Across all 20 tiers in [closed_model_sizes.json](../../data/closed_model_sizes.json) (evaluated at 500 in / 500 out via `footprint()`), size spread (`E(high)/E(low)`) ranges from **5.01x** (`gpt-astra`, where low/mid/high span fewer GPU cliffs) to **23.56x** (`gemini-4-neon`) and **287.26x** (`unknown`), while serving spread (`high_wh/low_wh` at mid size) stays tightly bounded at **6.11x to 7.11x**. In quadrature log-variance terms, **size uncertainty contributes 50.4% to 72.7% of total variance for named families** (40.3% for `gpt-astra`, 90.1% for `unknown`). Narrowing closed-model size ranges and removing artificial GPU cliffs is therefore the single highest-leverage accuracy improvement for closed-model footprints.

---

## 2. Epistemic Taxonomy of Closed-Model Sizing Methods (Through December 2026)

To prevent conflating hard measurements with model extrapolations or rumours, every public sizing signal is classified into four epistemic tiers: **independently measured**, **provider reported**, **modelled estimate**, and **hypothesis / rumour**.

| Evidence Class | Primary Sources | Epistemic Class | Target Quantity | Honest 90% Error / Bound | Active Status (Dec 2026) |
|---|---|---|---|---|---|
| **1. Exact Logit-Rank / Softmax Bottleneck** | Carlini et al. (`SIZE-01`, `arXiv:2403.06634`); NightVision (`SIZE-02`, `arXiv:2607.01313`) | Independently measured | $d_{\text{model}}$ (exact or 9–21% MRE); $L$ (36% MRE) & $P_{\text{tot}}$ (25% MRE dense) via TTFT | Exact where logprobs open; 21% MRE ($d$) / 25% MRE ($P_{\text{tot}}$) with top-1 logprob | **Blocked on frontier reasoning APIs** that remove all logprobs (e.g., OpenAI GPT-5.2+, Anthropic Claude APIs). Usable only on non-reasoning endpoints exposing $\ge 1$ logprob. |
| **2. Memorisation Capacity Lower Bounds** | Morris et al. (`SIZE-04`, `arXiv:2505.24832`); Allen-Zhu & Li (`SIZE-03`, `arXiv:2404.05405`); Nikolić v2 (`SIZE-06`, `arXiv:2605.29223`) | Measured capacity laws; modelled lower bounds | $P_{\text{tot}}$ **one-sided floor only** | Bound held 16/16 (100%) open MoEs, sitting at **11%–86%** of true $P_{\text{tot}}$ | **Active & robust.** Requires text generation only. Capped near ~405B by largest dense baseline; depressed by copyright/memorisation refusal filters. |
| **3. Incompressible Knowledge Probes (IKP)** | Bojie Li / Pine AI (`SIZE-05`, `arXiv:2604.24827v2`); LessWrong audit (`SIZE-07`) | Modelled estimate | $P_{\text{tot}}$ (weak on $P_{\text{act}}$: $R^2=0.41\text{--}0.51$) | **~3.2x each way** at 90% LOO PI ($R^2=0.91$ all; $0.67\text{--}0.79$ MoE $P_{\text{tot}}$) | **Active, primary $P_{\text{tot}}$ estimator.** Only 2 open anchors >1T; refusal-heavy models (Opus 4.7/4.8) read artificially low; sensitive to scoring pipeline (`SIZE-07`). |
| **4. Decode Speed & Bandwidth Inversion** | Artificial Analysis (`SIZE-09`); Cerebras (`SIZE-08`); Vertex calibration (`SIZE-10`) | Independently measured speed; modelled $P_{\text{act}}$ | $P_{\text{act}}$ **within-provider ratio / upper bound** | 1.7x–10x cross-host spread; $\pm 30\%$ same-weight variance; 2.6x–4x inverted $P_{\text{act}}$ | **Active for within-vendor ordering.** Fails across tiers/hosts (Fable 5.2 streams faster than Opus 5.5 via wider sharding; TPU sharding unidentifiable). |
| **5. Training Compute & Scaling Laws** | Epoch AI Notable Models (`SIZE-11`) | Modelled estimate | Training FLOP $C$; weak constraint on $P_{\text{act}}$ | 2x–5x on $C$; non-unique $(P_{\text{act}}, D_{\text{tok}}, C_{\text{RL}})$ inversion | **Weak indirect check.** Overtraining ($D \gg 20N$) and heavy RL post-training break Chinchilla $C=6ND$ inversion. |
| **6. API List Pricing & Capability kNN** | OpenRouter 48-model fit (`SIZE-12`); CLEER (`SIZE-13`); EcoLogits (`SIZE-14`) | Measured prices; modelled proxy ranges | Broad capability tier; within-vendor relative ratios | 5.1x ($P_{\text{tot}}$) / 4.6x ($P_{\text{act}}$) on open models + 30–85% margin gap; ~85% CLEER coverage | **Absolute price tiers fail systematically.** Strategic pricing (Haiku 5.5 \$0.50/M, Gemini Flash/Pro, Luna 80% cut) misplaces models; EcoLogits `models.json` violates Nikolić floors. |
| **7. Provider Disclosures & Model Cards** | Google (`SIZE-15`), Anthropic (`SIZE-16`), OpenAI (`SIZE-17`), Cohere (`SIZE-18`) | Provider reported | Architecture class (sparse MoE), weight identity, ordinal hierarchy | Exact for stated facts; zero $P_{\text{tot}}/P_{\text{act}}$ numbers (except Cohere) | **Essential structural backbone.** Fixes lineage (Fable=Mythos, Gemini 3/4 sparse MoE, `codex-auto-review` alias) and relative compute direction (Opus 5.5 < Opus 5). |
| **8. Social-Media Rumours & Leaks** | Wccftech / NextBigFuture / `@scaling01` (`SIZE-19`, `SIZE-20`, `SIZE-21`) | Hypothesis / rumour | Unverified $P_{\text{tot}}/P_{\text{act}}$ | Unquantifiable | **Excluded from central estimates.** Includes 10T Mythos/Bel, 5T Opus, Grok 3/4, Amazon Nova analyst guesses. |

### 2.1 Deep Dive on the Three Most Important Technical Methods

1. **NightVision (`SIZE-02`, `arXiv:2607.01313`, July 2026):** Extends Carlini et al. (`SIZE-01`) to restrictive APIs returning only a single top-1 log-probability (no `top_k`, no `logit_bias`). Using *common-set prompting* to construct a sparse logprob matrix and spectral change-point detection on its Gram matrix, NightVision recovers hidden dimension $d$ with **21% MRE overall** (12 exact recoveries, **9% MRE on MoE models**). Combining recovered $d$ with end-to-end **Time-to-First-Token (TTFT)** sweeps across prompt lengths recovers layer depth $L$ (36% MRE) and dense parameter count (25% MRE). **Limitation for December 2026 frontier models:** OpenAI removed logprobs from reasoning models and GPT-5.2+, and Anthropic does not expose token logprobs on commercial Claude APIs, blocking NightVision's spectral step on those endpoints. Where top-1 logprobs *are* available (e.g., non-reasoning OpenAI/Gemini/xAI endpoints or cloud-hosted APIs), NightVision is the strongest direct architectural probe available.
2. **Incompressible Knowledge Probes (`SIZE-05`, `arXiv:2604.24827v2`, April 2026, MIT / CC BY 4.0):** Anchored in the ~2.0 bits/param factual knowledge capacity law (`SIZE-03`, Allen-Zhu & Li `arXiv:2404.05405`), IKP tests 1,400 obscure factual questions across 7 obscurity tiers and calibrates a log-linear mapping across 93 open-weight models (135M to 1.6T; $R^2 = 0.91$). Critically, for MoE models, $P_{\text{tot}}$ correlates much more strongly ($R^2 = 0.67\text{--}0.79$) than $P_{\text{act}}$ ($R^2 = 0.41\text{--}0.51$). However, the LessWrong code audit (`SIZE-07`) exposed a v1 scoring bug that inflated GPT-5.5 from ~1.5T–4.7T to 9.7T, and safety refusals caused Opus 4.6 (1.6T) → 4.7 (738B) → 4.8 (236B) to read non-monotonically downward. **Best practice:** Pool IKP readings at the family level (taking the refusal-unbiased upper median) and always apply the ~3.2x 90% prediction interval.
3. **Nikolić Popular-Text Memorisation Floors (`SIZE-06`, `arXiv:2605.29223v2`, May 2026):** Anchored in the ~3.6 bits/param unintended memorisation capacity law (`SIZE-04`, Morris et al. `arXiv:2505.24832`), Nikolić applies PCA to next-token continuation accuracy on ubiquitous public texts (classical literature, religious works) to derive a conservative lower bound on $P_{\text{tot}}$. Across 16 open MoE models, the floor held **16/16 (100%)**, sitting between **11% and 86% of true $P_{\text{tot}}$**. Because upper floors cluster near 405B (Opus 4.6 $\ge 433$B, Sonnet 4.6 $\ge 405$B, Gemini 3 Flash $\ge 405$B), the method appears soft-capped by its largest dense calibration baseline (Llama 3.1 405B). Its primary role is a **hard truncation floor** that immediately refutes under-sized proxy tables (e.g., EcoLogits `SIZE-14` placing Sonnet 5 at 293B and Haiku at 10–35B).

---

## 3. Open-Weight Frontier MoE Scaling Law: Empirical Prior for `active_b | total_b` (`SIZE-23`)

Because IKP and Nikolić constrain $P_{\text{tot}}$ while leaving $P_{\text{act}}$ weakly identified (4x–8x spread), a principled statistical prior for $P_{\text{act}} \mid P_{\text{tot}}$ is essential. Auditing all 41 published open-weight models in [token_carbon.py](../../token_carbon.py) (`SIZE-23`) yields 16 unique MoE architectures (after deduplicating DeepSeek-V3/R1 and Kimi K2 variants) and 14 fine-grained 2025–2026 MoE architectures (excluding the older 2024 coarse 8-expert Mixtral 8x7B / 8x22B designs):

$$\ln(P_{\text{act}}) = -0.894 + 0.670 \ln(P_{\text{tot}}) \qquad (n = 14, \; r = 0.921, \; R^2 = 0.849, \; \sigma_{\text{res}} = 0.378)$$

The residual standard deviation of 0.378 in log space corresponds to a **90% conditional prediction factor of 1.86x** within the 21B–1,000B calibration range (all 16 unique MoEs including Mixtral give slope $0.608$, $R^2 = 0.703$, 90% factor $2.32\times$). Because the exponent $0.670 < 1$, **optimal MoE architectures become systematically sparser as total parameter count grows**:

| Total Size $P_{\text{tot}}$ | Open Fine-Grained MoE Trend $P_{\text{act}}$ (Ratio) | 90% Conditional Band ($\pm 1.86\times$) | Gramly Current Mid $P_{\text{act}}$ (Representative Family) | Gramly vs Trend |
|---|---|---|---|---|
| 150B | 11.7B (7.8%) | 6.3B – 21.8B | 10–12B (Haiku / mini / Luna) | **0.85x – 1.03x** (aligned) |
| 700B | 32.9B (4.7%) | 17.7B – 61.2B | 50B (Sonnet 5.5) / 35B (generic mid) | **+52%** (Sonnet) |
| 1,000B | 41.8B (4.2%) | 22.5B – 77.7B | 35B (GPT-5.4/Terra) | **-16%** (aligned) |
| 1,600B | 57.3B (3.6%) | 30.8B – 106.6B | 80B (Opus 5.5) / 100B (Opus 5) | **+40% to +75%** |
| 2,000B | 66.6B (3.3%) | 35.8B – 123.9B | 70B (GPT-5.6 Sol) / 90–100B (Gemini 3/4) | **+5% to +50%** |
| 3,500B | 96.8B (2.8%) | 52.0B – 180.0B | 150B (Claude Fable 5) | **+55%** |
| 4,500B | 114.6B (2.5%) | 61.6B – 213.2B | 150B (GPT-6 Astra) | **+31%** |

**Interpretation:** Gramly's current `active_b` midpoints for ultra-large closed models (Opus 5/5.5, Fable 5, Gemini 3 Pro / 4 Neon, GPT-6 Astra) assume a flatter 4–6% activation ratio rather than the sublinear $P_{\text{tot}}^{0.67}$ trend seen in open fine-grained MoEs (Kimi K2 3.2%, DeepSeek-V3 5.5%, GLM-5 5.4%, Llama 4 Maverick 4.3%, Qwen3.5 4.3%). While closed labs with proprietary TPU/GB200 interconnects *could* run slightly denser MoEs than commodity H100 open-weight releases (and Epoch's $9.4\times 10^{26}$ FLOP estimate for Astra mildly favours $\ge 120$B active or looped layers), this +31% to +55% offset is an explicit upward assumption that should be documented and reflected in the `low` active bounds.

---

## 4. Cross-Vendor Systemic Synthesis of Closed Model Families (Through December 2026)

The table below synthesizes all verified primary evidence through December 2026 across **seven commercial providers**, explicitly distinguishing **measured floors/anchors**, **modelled estimates**, and **speculative/unprobed tiers** (highlighting the gaps currently missing from [closed_model_sizes.json](../../data/closed_model_sizes.json)).

| Provider & Model Family | Architecture & Lineage (Provider-Reported) | Hard Floor (`SIZE-06`) | Direct Probe / Anchor (`SIZE-05,08,09,11`) | Plausible 90% Range: $P_{\text{tot}}$ / $P_{\text{act}}$ (B) | Epistemic Grade & Gramly Status |
|---|---|---|---|---|---|
| **OpenAI GPT-6 Astra** | Undisclosed flagship above Sol (`SIZE-17`) | None | 43–49 tok/s (`SIZE-09`); Epoch ~$9.4\times 10^{26}$ FLOP (`SIZE-11`); 4–5x Sol price | 2,500–8,000 / 80–300 (mid 4,500 / 150) | **Weak–speculative.** Currently inflated 2.01x by legacy GPU cliff! |
| **OpenAI GPT-5.5 / 5.6 Sol** | Frontier Sol tier (`SIZE-17`) | None | IKP 4.7T (1.5–15.1T, `SIZE-05`); LessWrong ~1.5T (`SIZE-07`); Cerebras 750 tok/s (`SIZE-08`); 64–72 tok/s (`SIZE-09`) | 800–5,000 / 35–150 (mid 2,000 / 70) | **Moderate.** Cerebras anchor strongly bounds $P_{\text{act}} \lesssim 150$B. |
| **OpenAI GPT-6 Sol** | Faster/cheaper 2nd-gen Sol (`SIZE-17`) | None | 97–121 tok/s (1.7x GPT-5.6 Sol, `SIZE-09`); 0.33–0.5x price | 500–3,000 / 20–90 (mid 1,200 / 45) | **Weak** (within-vendor speed/price ratio). |
| **OpenAI GPT-5.4 / 5.6 Terra** | Mid tier; Terra replaces 5.4 (`SIZE-17`) | $\ge 111$B (5.4) | IKP 1.1T (334B–3.4T, `SIZE-05`); 112–137 tok/s (`SIZE-09`) | 350–2,500 / 15–70 (mid 1,000 / 35) | **Moderate.** |
| **OpenAI GPT-5.2** | Earlier GPT-5 continuation | $\ge 217$B (5.3-chat) | IKP GPT-5 ~2T, 5.1 ~634B (`SIZE-05`); 64–87 tok/s (`SIZE-09`) | 600–3,500 / 30–150 (mid 1,500 / 70) | **Weak** (extrapolated). |
| **OpenAI GPT-5.4 mini / Luna / `codex-auto-review`** | Small tier; `codex-auto-review` switched GPT-5.4 $\to$ 5.6 Luna ~2026-08-05 (`SIZE-17`) | $\ge 12$B (5.4-mini); $\ge 2\text{--}3$B (nano) | 151–189 tok/s (`SIZE-09`); open anchor `gpt-oss-120b` (117B/5.1B) | 30–600 / 3–30 (mid 150–200 / 10–12) | **Weak.** Date-aware alias mapping essential for Codex logs. |
| **Anthropic Claude Fable / Mythos 5** | Same underlying weights, above Opus (`SIZE-16`) | None | IKP 3.5T (1.1–11.2T, `SIZE-05`); 2x Opus price; 83–109 tok/s (`SIZE-09`) | 1,200–8,000 / 60–300 (mid 3,500 / 150) | **Moderate ($P_{\text{tot}}$), weak ($P_{\text{act}}$).** Rumoured 10T excluded. |
| **Anthropic Claude Opus 5 / 5.5** | Opus 5.5 requires less serving compute than Opus 5 (`SIZE-16`) | $\ge 433$B (4.6) | IKP Opus 4.6 1.6T (0.5–5.1T, `SIZE-05`); 76 vs 96 tok/s (`SIZE-09`); Vertex 42–170B (`SIZE-10`) | 800–3,000 / 40–170 (mid 1,600 / 80–100) | **Moderate.** Best-anchored closed frontier line. |
| **Anthropic Claude Sonnet 5 / 5.5** | Mid tier; 5.5 is 30%+ faster than 5 (`SIZE-16`) | $\ge 405$B (4.6/4) | IKP Sonnet 5 584B, 4.6 766B (`SIZE-05`); 136–146 tok/s (`SIZE-09`); 0.5x Opus price | 350–1,500 / 25–100 (mid 700 / 50) | **Weak–moderate.** Floor 405B refutes EcoLogits (293B). |
| **Anthropic Claude Haiku 4.5 / 5.5** | Small tier; strategic \$0.50/M price | $\ge 49$B (4.5); $\ge 35$B (3.5) | 213–256 tok/s (`SIZE-09`); zero IKP readings | 50–400 / 4–30 (mid 150 / 12) | **Weak.** Floor 49B refutes EcoLogits (10–35B). |
| **Google Gemini 3 / 3.1 Pro** | Sparse MoE (`SIZE-15`) | None (must clear Flash 405B) | IKP 2.5 Pro 3.0T (0.94–9.6T, `SIZE-05`); Siri 1.2T report; 108 tok/s (`SIZE-09`) | 1,000–4,000 / 40–200 (mid 2,000 / 90) | **Speculative.** Excluded from IKP v2 (3.1 Pro is landmark); TPU speed uninvertible. |
| **Google Gemini 3 Flash** | Sparse MoE based on 3 Pro (`SIZE-15`) | $\ge 405$B (`SIZE-06`) | 185 tok/s (1.7x Pro, `SIZE-09`); 2.5 Flash floor 104B; 3.1 Flash Lite 124B | 405–1,500 / 10–60 (mid 900 / 30) | **Weak.** Large-$P_{\text{tot}}$, low-$P_{\text{act}}$ sparse MoE. |
| **Google Gemini 4 Argon / Carbon / Neon / Hydrogen** | Argon = sparse MoE; Carbon based on Argon; Neon adapted from Carbon (`SIZE-15`) | None | Neon 101 tok/s (`SIZE-09`), 0.75x Carbon output price | Neon: 1,000–4,500 / 40–250; **Carbon/Argon/Hydrogen: MISSING in Gramly** | **Speculative.** Gap: Carbon/Argon fall onto 3T flagship fallback *below* Neon's 4.5T high! |
| **xAI Grok 3 / Grok 4 / 4.x** | Undisclosed (Grok-1 was 314B/86B MoE) | None | Analyst aggregations ~3T (Grok 3), ~1.7T (Grok 4) (`SIZE-11,19`); zero IKP/Nikolić in Gramly | **Speculative:** 800–5,000 / 35–200 (unprobed) | **Speculative / MISSING in Gramly** (currently falls back to list price). |
| **Amazon Nova Micro / Lite / Pro / Premier** | Undisclosed (dense vs MoE unknown) | None | Analyst guesses ~11B / 20B / 90B / 470B (`SIZE-20`); zero IKP/Nikolić | **Speculative** (unprobed) | **Speculative / MISSING in Gramly** (falls back to list price). |
| **Cohere Command A / Command A+** | **Disclosed!** Command A = 111B dense; Command A+ = 218B/25B MoE (`SIZE-18`) | Exact | Official model cards & Apache 2.0 weights (`SIZE-18`) | Exact: 111/111 and 218/25 | **Provider-reported exact.** Should be in `MODELS`, not closed fallback. |
| **Mistral Large 3 / Closed Variants** | Large 3 = **disclosed** 675B/41B MoE (`SIZE-22`); Medium 3 / Magistral closed | Exact (Large 3) | Official Mistral 3 release | Exact (Large 3: 675/41); closed variants on price fallback | **Disclosed (Large 3)**; weak for closed Medium/Magistral. |

---

## 5. Statistical Fusion, Overlap Control, and Uncertainty Propagation

### 5.1 Avoiding Double-Counting Across Overlapping Sources

A major pitfall in closed-model sizing is treating derivative summaries as independent measurements. Our inventory maps five major overlap clusters that must **never** be combined as independent signals:

1. **IKP cluster (`SIZE-03`, `SIZE-05`, `SIZE-07`, `SIZE-22`):** `SIZE-07` (LessWrong) is a re-scoring of `SIZE-05` (IKP v1/v2), not a new probe set; `SIZE-22` (Gramly's table) already ingests `SIZE-05`. Use IKP v2 pooled family medians once, with `SIZE-07` informing the refusal/scoring-sensitivity uncertainty floor.
2. **Memorisation cluster (`SIZE-04`, `SIZE-06`, `SIZE-22`):** `SIZE-06` (Nikolić) operationalizes the information-theoretic capacity bound (`SIZE-04`). Apply `SIZE-06` strictly as a one-sided truncation floor, never as a central point estimate.
3. **Throughput cluster (`SIZE-08`, `SIZE-09`, `SIZE-10`, `SIZE-13`, `SIZE-22`):** `SIZE-10` (Vertex Opus calibration) and `SIZE-13` (CLEER latency projection) both rely on `SIZE-09` (Artificial Analysis decode speeds). Count speed once per model family as a within-vendor relative ratio or upper bound.
4. **Proxy-table cluster (`SIZE-13`, `SIZE-14`):** EcoLogits (`SIZE-14`) is actively integrating CLEER (`SIZE-13`); neither provides an independent parameter measurement beyond open-weight capability matching.
5. **Rumour echo chamber (`SIZE-11`, `SIZE-19`, `SIZE-21`):** Social-media parameter claims (10T Mythos/Bel, 3T Grok 3) are recycled across blogs (`Wccftech`, `NextBigFuture`, `LifeArchitect`, `ApXML`). Treat repeated mentions of an unsourced number as zero independent observations.

### 5.2 Principled Log-Space Fusion & Decoupling `(total_b, active_b)` Sampling

1. **Precision-weighted log-space fusion for $P_{\text{tot}}$:** Combine independent log-estimates (e.g., pooled family IKP with $\sigma_{\text{IKP}} \approx 0.71$, corresponding to $3.2\times$ at 90%, plus within-vendor relative price ratios with $\sigma_{\text{price}} \approx 0.99$) via inverse-variance weighting, then **left-truncate the posterior at the Nikolić floor** $P_{\text{floor}}$. Because cross-method errors may be positively correlated (e.g., larger models are both more knowledgeable and priced higher), report intervals under both independence ($\sim 2.6\times$ at 90%) and full correlation ($\sim 3.2\times$), following IPCC Good Practice Guidance Ch. 6.
2. **Conditional hierarchical model for $P_{\text{act}} \mid P_{\text{tot}}$:** Rather than drawing $P_{\text{tot}}$ and $P_{\text{act}}$ at the exact same quantile (perfect rank correlation $\rho = 1$, which ignores sparsity uncertainty), model:
   $$\ln P_{\text{tot}} \sim \mathcal{N}_{\ge \ln P_{\text{floor}}}(\mu_{\text{tot}}, \sigma_{\text{tot}}^2), \qquad \ln P_{\text{act}} \mid P_{\text{tot}} \sim \mathcal{N}\!\big(-0.894 + 0.670 \ln P_{\text{tot}} + \delta_{\text{vendor}}, \; \sigma_{\text{sparsity}}^2\big)$$
   with $\sigma_{\text{sparsity}} \approx 0.38\text{--}0.50$ (`SIZE-23`), truncated by within-provider decode speed upper bounds (e.g., Cerebras 750 tok/s for `GPT-5.6 Sol`).
3. **Vendor-correlated Monte Carlo draws:** Within a single vendor (e.g., Anthropic's Fable, Opus, Sonnet, Haiku), sizing errors are strongly correlated because tiers are anchored to each other via speed and price ratios. Portfolio aggregation across a user's multi-model usage log should draw one **shared vendor-level size latent factor** plus smaller family-specific residuals, rather than independent draws per model.

---

## 6. Ranked Recommendations for Gramly

Recommendations are ranked by **expected accuracy improvement**, **engineering feasibility**, and **strength of evidence**.

| Rank | Recommendation | Expected Accuracy Improvement | Feasibility | Strength of Evidence | Concrete Implementation Target |
|---|---|---|---|---|---|
| **1** | **Eliminate the legacy `routing=None` GPU-cliff fallback for closed MoE models.** Route closed MoEs through calibrated `moe_decode_j_raw` using a frontier fine-grained MoE routing prior (e.g., $E=256, K=8$, sensitivity band $E \in [64, 512]$) instead of `gpus * f_e`. | **Very High:** Immediately removes artificial 2.00x discontinuities at 533B/1,067B/2,133B/4,267B (fixing the **2.01x** `gpt-astra` distortion and **0.65x** Haiku underprediction) and restores physical `total_b`/`active_b` elasticities (`SIZE-24`). | **High** (localized change in `token_carbon.py` + unit tests + artifact regen). | **Very Strong** (exact deterministic audit of `token_carbon.py` + ML.ENERGY v3 calibration). | `token_carbon.py` (`energy()` lines 1768–1789), `estimate_it_energy()`. |
| **2** | **Adopt the empirical sublinear open-MoE sparsity prior (`active_b ~ total_b^0.67`) for unanchored active parameters.** Reconcile the +31% to +55% upward offset in `active_b` mids for 700B–4.5T tiers, or explicitly document vendor-specific $\delta_{\text{vendor}}$ where speed/compute evidence justifies denser active ratios. | **High:** Reduces systematic bias on prefill-heavy and compute-bound workloads; anchors `low` active bounds to measured open-weight scaling (`SIZE-23`). | **High** (data update to `data/closed_model_sizes.json`). | **Strong** ($n=14$ deduplicated fine-grained MoEs, $R^2=0.849$, $r=0.921$). | `data/closed_model_sizes.json`, `reports/Closed model sizes by family.md`. |
| **3** | **Close the missing-family coverage gaps (Gemini 4 Carbon/Argon/Hydrogen, xAI Grok 3/4, Amazon Nova) and promote Cohere Command A / A+ to `MODELS`.** Fix the ordering inversion where Gemini 4 Carbon/Argon currently sit below Neon's 4.5T high on the generic 3T flagship fallback. | **Medium–High:** Eliminates misordered Gemini 4 footprints and brings Cohere Command A (111B) / A+ (218B/25B) to 0% parameter error (`SIZE-18`). | **High** (JSON/table additions + `MODELS` update). | **Strong** (Cohere exact; Gemini 4 lineage official `SIZE-15`; Grok/Nova flagged `speculative`). | `token_carbon.py` (`MODELS`), `data/closed_model_sizes.json`. |
| **4** | **Decouple `total_b` and `active_b` uncertainty and add vendor-correlated size sampling in portfolio Monte Carlo.** Replace single co-monotonic `(low, mid, high)` quantile sweeps with joint `(total_b, active_b | total_b)` sampling sharing a vendor-level latent quantile across same-vendor models. | **Medium–High:** Prevents misstated portfolio CIs on multi-model agentic logs (e.g., Opus + Sonnet + Haiku ledgers) and exposes sensitivity to ultra-sparse vs denser MoEs. | **Medium** (updates `report.py` Monte Carlo / quadrature aggregation). | **Strong** (statistical propagation theory + live variance decomposition `SIZE-24`). | `report.py`, `data/closed_model_sizes.json`. |
| **5** | **Run reproducible IKP (`19PINE-AI/ikp`) and Nikolić (`arXiv:2605.29223`) probes on unprobed 2026 frontier releases (Claude 5.5, Fable 5.2, GPT-6, Gemini 4, Grok 4, Nova) and test NightVision (`arXiv:2607.01313`) on logprob-enabled endpoints.** | **Medium–High:** Directly replaces `weak`/`speculative` tiers with empirical $P_{\text{tot}}$ estimates and hard floors; NightVision can pin $d_{\text{model}}$ within 9–21% where top-1 logprobs remain open. | **Medium** (API budget + automated offline snapshot pipeline; CC BY 4.0 / MIT code exists for IKP). | **Moderate–Strong** (validated on 93 open models for IKP and 16 open MoEs for Nikolić). | New offline data refresh script in `scripts/` + `data/closed_model_sizes.json`. |

---

## 7. Questions That Cannot Be Resolved From Existing Public Evidence

Even with optimal statistical fusion of all public data through December 2026, six energy-critical architectural questions remain **fundamentally unidentifiable** without vendor disclosure or hardware-level telemetry:

1. **Exact active parameter count ($P_{\text{act}}$) under speculative decoding and multi-token prediction (MTP):** Because speculative decoding (draft-model or MTP heads) increases observed API tok/s by 1.5x–3x at roughly constant or slightly higher compute per accepted token, black-box decode speed cannot separate a 45B-active model without speculation from a 90B-active model with 2x speculation.
2. **Looped / recurrent layer multipliers (e.g., claimed looping in GPT-6 Astra):** If a frontier model loops a subset of transformer blocks at inference time, its effective FLOPs and HBM traffic per token exceed its static weight parameter count $P_{\text{tot}}$ by the loop factor, while knowledge/memorisation probes (IKP, Nikolić) only see the unique weight capacity.
3. **Per-layer / per-expert mixed quantization precision:** Public APIs do not disclose whether a model serves attention in BF16, experts in FP8 or MXFP4/NVFP4, and KV caches in FP8/INT8. This creates an irreducible ~1.5x–2.5x uncertainty in HBM traffic and minimum GPU count even if $(P_{\text{tot}}, P_{\text{act}})$ were known exactly.
4. **KV-cache architecture (GQA vs Multi-Head Latent Attention vs hybrid sliding-window/Mamba layers):** Without knowing $K_{\text{KV}}$ bytes/token, long-context decode energy ($L \ge 32\text{k}$) remains uncertain by 3x–5x across MLA (DeepSeek-style ~70 KB/tok) versus standard GQA (~200–500 KB/tok).
5. **Silent server-side routing, dynamic quantization, and model distillation behind fixed API slugs:** As demonstrated by `codex-auto-review` silently switching from GPT-5.4 to GPT-5.6 Luna (`SIZE-17`), commercial endpoints can alter underlying weights, routing, or quantization without changing the model ID.
6. **True serving hardware and sharding topology (TPU pods vs GB200 NVL72 vs H200 clusters, EP/TP degree, and live batch size $B$):** Knowing $(P_{\text{tot}}, P_{\text{act}})$ alone cannot determine whether a provider runs latency-optimized wide sharding (low $B$, high static power, as seen in Fable 5.2 outpacing Opus 5.5) or throughput-optimized deep batching (high $B$, low Wh/tok).

---

## Reproducibility Instructions

1. **Reproduce open-weight MoE scaling law (`SIZE-23`) and Gramly physics/elasticity audit (`SIZE-24`):**
   - Run from the repository root with Python $\ge 3.11$ (offline, zero network calls):
     - Deduplicate `token_carbon.MODELS` by `(round(total_b, 1), round(active_b, 1))`, filter `active_b < 0.99 * total_b` (and exclude `mixtral` for 2025–2026 fine-grained MoEs, $n=14$), and fit OLS of `log(active_b)` on `log(total_b)`.
     - Call `token_carbon.footprint(gen, total_b=..., active_b=..., offline=True)` across the 20 tiers in `data/closed_model_sizes.json` and sweep `total_b` from 400B to 8,000B at `active_b=80B`.
     - Compare `token_carbon.energy(..., quant_bits=8, batch=64, routing=None)` against `routing=(256, 8, 1.0, 1.0)`.
2. **Reproduce external primary datasets:**
   - **IKP v2 (`SIZE-05`):** Clone `https://github.com/19PINE-AI/ikp` (MIT code, CC BY 4.0 data) and inspect calibration JSONs / run `ikp_budget.py`.
   - **Epoch AI (`SIZE-11`):** Download CSV from `https://epoch.ai/data/notable-ai-models` (CC BY 4.0).
   - **CLEER (`SIZE-13`):** Download `https://github.com/sustainableaigroup/cleer-public/blob/main/data/v1/cleer-dashboard-data.csv`.
   - **EcoLogits (`SIZE-14`):** Inspect `https://github.com/mlco2/ecologits/blob/main/ecologits/data/models.json` (MPL-2.0).
