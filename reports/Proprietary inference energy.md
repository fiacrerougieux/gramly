# Empirical Inference Electricity Consumption of Proprietary AI Models: Evidence Audit, Proxy Validity, and Validation Protocol (Through December 2026)

> **Research draft, 2026-12-22.** Gemini generated this memo. Its claims have not been independently verified. Check the cited sources before using these figures for calibration. The source inventory omits `reported_values_and_units` for `MOD-05` (blank in CSV).

**Companion machine-readable evidence inventories:**
- [evidence_inventory.json](../research_notes/Proprietary%20inference%20energy/evidence_inventory.json) (33 structured primary records, schema v1.0.0)
- [evidence_inventory.csv](../research_notes/Proprietary%20inference%20energy/evidence_inventory.csv) (tabular export of the same 33 records)

---

## Executive Summary & Epistemic Ledger

As of December 2026, **there are zero independently metered, externally audited, per-model or per-token electricity measurements of proprietary frontier AI inference** (OpenAI, Anthropic, Google Gemini, xAI, Cohere, Amazon Nova). Every number in the public record falls into one of four strictly distinct epistemic classes that must never be conflated:

| Epistemic Class | What Actually Exists Through Dec 2026 | Representative Primary Sources | Can It Independently Validate a Closed-Model Estimator? |
| :--- | :--- | :--- | :--- |
| **1. Independently Measured Observations (Open-Weight Only)** | Hardware-metered GPU, CPU+GPU, and whole-server AC wall runs on open-weight models (`N > 6,000+` combined runs across Hopper/Blackwell/Ampere). | ML.ENERGY v3 (`MEAS-01`), MLPerf Power v4.0-5.1 (`MEAS-02`), InferenceX (`MEAS-03`), DOE/NLR Kestrel v2 (`MEAS-04`), Watt Counts / WattGPU (`MEAS-05/06`), LLM-PowerTrace (`MEAS-07`), JouleShare (`MEAS-08`), AI Energy Score (`MEAS-09`). | **Indirectly only**, via blinded architecture-masking and distribution-shift holdouts. Cannot verify closed hardware (TPU, Trainium) or undisclosed proprietary weights. |
| **2. Provider-Reported Figures (Unaudited Self-Disclosures)** | Fleet-aggregate summary statistics from OpenAI (Dec 2026 PDF) and Google (Aug 2025 paper); lifecycle CO2e (without Wh) from Mistral (July 2025); throughput-only (without watts) from DeepSeek (Mar 2025). **Zero** per-query figures from Anthropic, xAI, Cohere, Meta, or Amazon Nova. | OpenAI Dec 2026 (`PROV-01`: 0.33 Wh median / 2.9 Wh mean), Google Aug 2025 (`PROV-03`: 0.24 Wh median), Mistral (`PROV-04`: 1.14 g CO2e / 400 tok), DeepSeek (`PROV-05`: 14.8k out tok/s per 8xH800 node). | **Weak macro sanity check only.** No token-length distributions, no per-model splits, no raw logs, and incompatible boundaries (median vs mean; market vs location). |
| **3. Indirect Inference & Modelled Estimates** | Bottom-up FLOP/TDP models, open-weight capability proxies, and black-box parameter probes. | Jegham et al. (`MOD-01`), Epoch AI (`MOD-02`), CLEER (`MOD-03`), EcoLogits (`MOD-04`), Token-Energy Law (`MOD-05`), IKP v2 (`ARCH-01`), Nikolic (`ARCH-02`), NightVision (`ARCH-03`). | **No (these are candidate estimators, not ground truth).** Validating one model against another model is circular. |
| **4. Speculation & Unsourced Rumours (Excluded)** | Social-media parameter claims ("10T Bel", "Mythos 10T", "Opus 5T / Sonnet 1T") and legacy "10x Google Search (~3 Wh/chat)" heuristics. | Unsourced posts cited and rejected in [Closed model sizes by family.md](./Closed%20model%20sizes%20by%20family.md). | **Never.** Must be excluded from point estimates and calibration targets. |

> [!IMPORTANT]
> **Key empirical finding from OpenAI's December 9, 2026 disclosure (`PROV-01`):** OpenAI's first formal measurement report (*Inference Water and Energy Use*, July 2026 production data) reports a **median** ChatGPT/Codex query of **0.33 Wh** (`0.15 g CO2e`) but a **mean** of **2.9 Wh** (`2.5 Wh IT`, `1.5 g CO2e`) and a **P90** of **2.7 Wh**. That **8.8x mean-to-median ratio** proves that earlier headline medians (Altman's 0.34 Wh blog post, Google's 0.24 Wh Gemini median) drastically understate aggregate electricity consumption once reasoning and coding-agent tails are included.

---

## 1. Exhaustive Audit of Proprietary Provider Disclosures, Infrastructure & Regulatory Filings

### 1.1 Provider-by-Provider Primary Disclosure Ledger

| Provider | Model / Scope | Status (Dec 2026) | Reported Electricity / Carbon / Water | Measurement Boundary & Date | Critical Gaps |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenAI** (`PROV-01`, `PROV-02`) | ChatGPT & Codex fleet (text, image, audio, coding, reasoning) | **Fleet summary PDF** (Dec 9, 2026; supersedes June 10, 2025 blog `0.34 Wh`) | **Median:** `0.33 Wh`, `0.15 g CO2e`, `0.002 mL` direct / `0.91 mL` indirect US water.<br>**P90:** `2.7 Wh`.<br>**Mean:** `2.9 Wh` (`2.5 Wh` IT), `1.5 g CO2e`, `0.97 mL` direct / `11 mL` indirect US water. | Full-stack datacenter (IT + PUE ~1.16 implied by 2.9/2.5), location-based hourly US grid (July 2026 telemetry). [PDF](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf) | Zero per-model breakdown (GPT-5.4 vs GPT-6 Astra vs Luna); no token counts; no raw telemetry or external audit. |
| **Google (Gemini)** (`PROV-03`) | Gemini Apps text prompts on TPU fleet | **Technical paper** (`arXiv:2508.15734`, Aug 21, 2025) | **Full-stack median:** `0.24 Wh` (`0.14 Wh` [58%] active TPU, `0.06 Wh` [25%] host CPU/DRAM, `0.02 Wh` [10%] idle capacity, `0.02 Wh` [8%] PUE), `0.03 g CO2e` (market-based), `0.26 mL` water.<br>**Active-chip-only median:** `0.10 Wh`.<br>**12-month trend:** 33x energy / 44x carbon drop. | Full-stack TPU production boundary (May 2025 telemetry); excludes user device & network. [arXiv:2508.15734](https://arxiv.org/abs/2508.15734) | Median text prompt only (no mean, P90, reasoning, or coding tail); no token counts; no Flash vs Pro split; market-based CO2e only. |
| **Mistral AI** (`PROV-04`) | Mistral Large 2 (123B dense) on Le Chat | **Carbone 4 / ADEME LCA summary** (July 22, 2025; peer-reviewed by Resilio & Hubblo) | **Marginal 400-tok response:** `1.14 g CO2e`, `45 mL` water, `0.16 mg Sb eq`.<br>**18-month cumulative:** `20.4 ktCO2e`, `281,000 m3` water, `660 kg Sb eq`. | Full LCA (training + 18 mo inference + embodied hardware, excl. user device), as of Jan 2025. [Mistral News](https://mistral.ai/news/our-contribution-to-a-global-environmental-standard-for-ai) | **Does not report Wh/query** separately from carbon intensity and amortized training/embodied share; older dense 123B model, not 2026 MoE flagships. |
| **DeepSeek** (`PROV-05`) | DeepSeek-V3 & R1 (671B / 37B MoE) on 8xH800 clusters | **Throughput & occupancy telemetry** (Mar 1, 2025, Open Source Week Day 6) | `278` peak / `226.75` avg 8xH800 nodes; `73,700` input tok/s/node and `14,800` output tok/s/node (PD-disaggregated: prefill EP32/DP32, decode EP144/DP144, FP8). | **No power meter.** Throughput and GPU occupancy only. Implies `~0.54-0.68 J/out-tok` node IT energy *if* an 8xH800 node draws 8-10 kW (derived, not measured). [GitHub](https://github.com/deepseek-ai/profile-data) | No wattage, PUE, or energy meter; mixes V3 and R1; requires external H800 power assumption. |
| **Anthropic** (`PROV-06`, `REG-04`) | Claude 4.x / 5.x (Haiku, Sonnet, Opus, Fable/Mythos) | **Zero per-request disclosure** (verified Dec 2026) | None per query/token. Mid-2025 energy report and late-2026 IPO/S-1 filings disclose only macro grid-power risk, cooling burdens, and multi-GW compute leases. | Macro corporate financial/risk disclosures only. | Zero Wh/token, zero parameter counts, zero per-model hardware mapping. |
| **xAI** (`PROV-06`, `REG-04`) | Grok models (Colossus clusters) | **Zero per-request disclosure** (verified Dec 2026) | None per query/token. Mid-to-late 2026 SpaceX/xAI SEC filings and Memphis permits confirm reliance on **on-site behind-the-meter natural gas turbines** and GW-scale nameplate capacity. | Facility nameplate power and fuel source only (training + inference combined). | Constrains carbon intensity (high gas-turbine gCO2e/kWh), but provides zero per-query Wh. |
| **Cohere, Meta, Amazon Nova** (`PROV-06`) | Command, Llama API, Amazon Nova | **Zero per-request disclosure** (verified Dec 2026) | Meta discloses training GPU-hours/CO2e in Llama model cards, not inference Wh. AWS publishes regional PUE/WUE (`1.14` global 2025) and states most Bedrock inference runs on Trainium, with zero per-model Wh. | Corporate/regional facility metrics only. | No per-request or per-model electricity measurements. |

### 1.2 Regulatory Filings & Cloud Carbon Telemetry: Why They Do Not Yet Close the Gap

1. **EU AI Act (Regulation (EU) 2024/1689, Art. 53 & Annex XI, `REG-01`):** Requires GPAI providers to document "known or estimated energy consumption" (in MWh) for **training and development** in regulator-facing technical documentation to the EU AI Office. It does **not** mandate public, per-request inference electricity disclosures; inference energy labelling remains under European Commission study.
2. **EU Energy Efficiency Directive (Directive (EU) 2023/1791 Art. 12 & Delegated Reg (EU) 2024/1364; EC Report `COM(2026) 500`, `REG-02`):** Mandates annual May 15 reporting (2024 and 2026 cycles completed) of facility-level electricity, PUE, WUE, and waste heat for EU data centres `>= 500 kW`, feeding A-G facility labels scheduled for August 2027. Useful for **PUE priors**, but cannot isolate AI inference from general cloud compute or disaggregate by model.
3. **Cloud Carbon Telemetry (`REG-03`):**
   - **Google Cloud Carbon Footprint** (BigQuery export: monthly Scope 1/2 LBM & MBM / Scope 3 by project, region, service including Vertex AI/Gemini API).
   - **AWS Sustainability / CCFT & Data Exports** (S3 Parquet: monthly Scope 1-3, LBM added June 2025 alongside MBM; Bedrock historically grouped under "Other", though CUR 2.0 IAM attribution aids cost mapping).
   - **Microsoft Azure Emissions Impact Dashboard / Carbon Optimization** (Power BI / REST: monthly resource-group and resource-level emissions including Azure OpenAI endpoints).
   - **Fundamental limitation:** Monthly cadence, opaque provider allocation formulas, and zero raw `kWh/token`. However, **controlled single-model isolated billing-account experiments** (running one model exclusively in one cloud region for a full billing month and dividing reported LBM kgCO2e by regional grid intensity and billed tokens) are a feasible, under-exploited empirical audit method for Vertex AI, Bedrock, and Azure OpenAI.

---

## 2. Independent Empirical Datasets, Benchmarks, and Overlap / Double-Counting Map

Because proprietary servers cannot be externally metered, **all independently measured empirical datasets cover open-weight models**. To validate an estimator rigorously without inflating effective sample size, overlapping datasets must be explicitly tracked and deduplicated.

### 2.1 Primary Measured Datasets Available for Independent Validation

| ID | Dataset / Benchmark | Boundary | Hardware & Scale | Licence | Download / Pin | Best Validation Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `MEAS-01` | **ML.ENERGY Benchmark v3** (Chung et al., `arXiv:2505.06371`, NeurIPS 2025 Spotlight; v3 early 2026) | GPU-only (Zeus/NVML) | 22+ LLMs (dense 8B-70B+, 8 MoE families incl. DeepSeek-R1/V3.1, Qwen3-235B, Llama 4, gpt-oss-120B), H100 & B200, batch caps 8-256+, `N = 452` clean rows in Gramly pin | Apache-2.0 | [HF `ml-energy/benchmark-v3`](https://huggingface.co/datasets/ml-energy/benchmark-v3) | Primary blinded architecture-masking & concurrency-shift suite (chat + GPQA). |
| `MEAS-02` | **MLPerf Inference Power v4.0-v5.1** (MLCommons) | **Whole-server AC wall** (calibrated SPEC PTDaemon) | 8x H100, H100 NVL, H200, B200; Llama 2 70B, Llama 3.1 8B/405B, Mixtral 8x7B (`N = 18` audited AC wall runs; v6.0 dropped power) | Apache-2.0 | [GitHub `mlcommons/inference_results_v5.1`](https://github.com/mlcommons/inference_results_v5.1) | Only audited whole-server AC wall-power ground truth; tests GPU-to-AC boundary transfer. |
| `MEAS-03` | **SemiAnalysis InferenceX** | GPU-only | Frontier open-weight (DeepSeek-R1, Llama 3.3, Qwen3) on H100, H200, B200, GB200, MI300X/325X across interactivity bins (`tok/s/user`) | Apache-2.0 | [GitHub `SemiAnalysisAI/InferenceX`](https://github.com/SemiAnalysisAI/InferenceX) | Cross-engine (SGLang/TRT-LLM/vLLM), cross-vendor (AMD vs NVIDIA), and interactivity-regime transfer. |
| `MEAS-04` | **DOE/NLR/ALLIANCE Kestrel v2** (Vercellino et al., DOI `10.7799/3025227`, `10.1016/j.adapen.2026.100320`) | Component CPU + GPU sensors | 4x H100, Llama 3.1 70B BF16, 54 series / 970+ arrival-rate windows (code + conversation, 10-100+ req/s) | DOE/NLR Notice | [NLR Submission 312](https://data.nlr.gov/submissions/312) | True Poisson arrival-rate / load-shift transfer test (independent of ML.ENERGY & MLPerf). |
| `MEAS-05` | **Watt Counts** (Fadel Argerich et al., `arXiv:2604.09048`, Apr 2026) | GPU-only (pyNVML) | **50 LLMs (0.1B-27B) x 10 NVIDIA GPUs** (5 architectures), `>5,000` offline + server vLLM runs | Apache-2.0 | [GitHub `maufadel/wattgpu`](https://github.com/maufadel/wattgpu) | Broadest heterogeneous-GPU leave-one-GPU-out & leave-one-model-out testbed. |
| `MEAS-06` | **WattGPU** (Fadel Argerich et al., `arXiv:2607.02391`, Jul 2026) | GPU-only (pyNVML) | 42 LLMs x 8 NVIDIA GPUs (subset of `MEAS-05`) | Apache-2.0 | [GitHub `maufadel/wattgpu`](https://github.com/maufadel/wattgpu) | Reference baseline for unseen-GPU/unseen-LLM power & ITL prediction (**overlaps `MEAS-05`**). |
| `MEAS-07` | **LLM-PowerTrace** (Wang et al., `arXiv:2610.38315`, Oct 2026) | GPU-only (100 ms time-resolved NVML) | Multi-family sweeps over concurrency, DVFS frequency, weight/KV quantization, prompt/output lengths, bursty arrivals | Open-access | Linked from [arXiv:2610.38315](https://arxiv.org/abs/2610.38315) | Non-stationary load, KV/weight quantization shift, and power-ramp dynamics. |
| `MEAS-08` | **JouleShare** (Luo et al., `arXiv:2608.00026`) and **StepSplit** (`arXiv:2611.13802`, source of the H100 data) | GPU-only (Shapley subset replay) | Qwen2.5-7B on H100, 32 batched request groups + continuous logs | MIT | [GitHub `rocky-lq/LLM-Energy-Attribution`](https://github.com/rocky-lq/LLM-Energy-Attribution) | Tests per-request marginal attribution fairness under continuous batching. |
| `MEAS-09` | **Hugging Face AI Energy Score** (Luccioni et al., 2025) | GPU + CPU (CodeCarbon) | 166+ open-weight models across 10 tasks (H100, batch=1) | MIT (code) | [GitHub `huggingface/AIEnergyScore`](https://github.com/huggingface/AIEnergyScore) | Relative rank-order check only (batch=1 overstates production API J/tok by 5-30x). |
| `MEAS-12` | **Open Telco Energy Logs** | GPU-only | Telecom & general open-weight LLM runs | CC BY 4.0 | [HF `emolero/open-telco-energy-logs`](https://huggingface.co/datasets/emolero/open-telco-energy-logs) | Domain-prompt transfer check (already wired in [studies/kestrel/README.md](../studies/kestrel/README.md)). |

### 2.2 Overlap & Double-Counting Guardrails

```mermaid
flowchart LR
    M5["MEAS-05: Watt Counts (50 LLMs, 10 GPUs)"] -->|Strict subset| M6["MEAS-06: WattGPU (42 LLMs, 8 GPUs)"]
    M1["MEAS-01: ML.ENERGY v3"] -->|In-sample calibration| G["Gramly Dense/MoE Fit"]
    M1 -->|Training/eval overlap| MOD4["MOD-04: EcoLogits / MOD-05: Token-Energy Law"]
    M3["MEAS-03: InferenceX"] -->|Jointly tunes MoE kappa & hw_mult| G
    M2["MEAS-02: MLPerf v4.0-5.1 AC Wall"] -->|Same MLCommons ecosystem| M3
    M9["MEAS-09: AI Energy Score"] -->|Same group/CodeCarbon batch=1 lineage| M10["MEAS-10: Power Hungry Processing"]
    P1["PROV-01: OpenAI Dec 2026 PDF"] -->|Supersedes| P2["PROV-02: Altman June 2025 Blog"]
    MOD1["MOD-01: Jegham et al."] -->|Shared heuristic lineage| MOD2["MOD-02: Epoch AI"]
```

**Mandatory deduplication rules for any validation study:**
1. **Never count `MEAS-05` (Watt Counts) and `MEAS-06` (WattGPU) as separate datasets** (same authors, repo, and vLLM/NVML runs).
2. **Never treat `MEAS-01` (ML.ENERGY v3) or `MEAS-03` (InferenceX) as out-of-sample for Gramly** without strict leave-one-family-out / leave-one-GPU-out refitting (both currently inform Gramly's `dense_decode_j`, `KAPPA_MOE_GPU = 3.5`, and `hw_mult`).
3. **Never treat `PROV-01` (OpenAI Dec 2026) and `PROV-02` (Altman June 2025) as two independent observations**; `PROV-01` supersedes `PROV-02`.
4. **Never score a closed-model estimator against `MOD-01` (Jegham), `MOD-02` (Epoch), `MOD-03` (CLEER), or `MOD-04` (EcoLogits) as "ground truth."** Cross-estimator comparisons measure *inter-model agreement*, not physical accuracy.

---

## 3. Experimental Methods for Estimating Undisclosed Architectures

When a provider hides total parameters ($N_{\text{tot}}$), active parameters ($N_{\text{act}}$), hardware, precision ($q$), and batch size ($B$), researchers rely on five black-box inference methods. None yields exact serving energy; each constrains a different latent variable with documented failure modes:

| Method | Primary Source | Target Latent Variable | Empirical Accuracy / Bound | Structural Failure Mode (2026) |
| :--- | :--- | :--- | :--- | :--- |
| **Incompressible Knowledge Probes (IKP v2)** | Li, `arXiv:2604.24827v2` (`ARCH-01`) | $N_{\text{tot}}$ (weak on $N_{\text{act}}$) | $R^2 = 0.910$ overall (93 open models); on MoEs, $R^2 = 0.67$ total vs **$0.41$ active**; LOO 90% PI = **3.2x each way**. | Safety-tuning refusals cause severe downward bias (Opus 4.6 `1.6T` -> 4.7 `738B` -> 4.8 `236B`); only 2 calibration anchors >1T. |
| **Memorisation Lower Bounds** | Nikolic, `arXiv:2605.29223v2` (`ARCH-02`) | One-sided floor on $N_{\text{tot}}$ | **100% valid** across 16 open MoEs, but bound sits at **11%-86%** of true size. | Saturates near `405B` (largest dense calibration anchor); gives zero constraint on $N_{\text{act}}$. |
| **Spectral Logprob + TTFT (NightVision / Carlini)** | Ellis et al., `arXiv:2607.01313` (`ARCH-03`); Carlini et al., `arXiv:2403.06634` (`ARCH-04`) | Hidden width $d$, depth $L$, $N_{\text{tot}}$ | Exact or low-MRE $d$ recovery on 31 open LLMs under single-token logprob APIs. | **Blocked on modern frontier APIs** (OpenAI GPT-5.2+ reasoning models and Anthropic Claude disable logprobs entirely). |
| **API Decode Speed (ITL) / Roofline Inversion** | Artificial Analysis; live ML.ENERGY v3 test (`ARCH-05`) | Upper bound on $N_{\text{act}}$ (within-vendor only) | `1.7-10x` cross-host spread for identical weights; **blind ITL-only energy $R^2 = 0.008$** (see below). | **Confounded by batching & parallelism:** higher batching *raises* ITL while *lowering* J/tok; wider TP/EP sharding speeds up large models (e.g., Fable 5.2 streams faster than Opus 5.5). |
| **List Price & Capability kNN** | OpenRouter 48-model fit (`ARCH-05`); CLEER (`MOD-03`) | $N_{\text{tot}}$ (price) / capability tier (CLEER) | Price: $r=0.81$ total ($5.1\times$ 90% error), $r=0.49$ active ($4.6\times$). CLEER kNN: 92% range coverage (33 of 36), 21% median error (version 2). | Strategic pricing breaks tiers (Anthropic ~85% margin vs OpenAI ~30%; Haiku/Luna/Gemini Flash priced 40-100x below flagships). CLEER reuses identical 5-proxy clusters across distinct frontier releases. |

### Empirical Proof of Observational ITL Confounding (Live Test on ML.ENERGY v3)

To test whether black-box API latency (`median_itl_ms`) can predict energy per token when architecture, hardware, and batch size are masked, we ran a single-feature log-linear ablation on Gramly's pinned `data/mlenergy_v3.json` (`N = 452` clean runs across 22 open-weight models on H100 & B200; J/tok spans `0.028` to `21.86 J/tok`, a `769x` range):

| Masked Regime (ML.ENERGY v3) | Subset | Log-Linear $R^2$ | Slope | Typical Error ($\exp(\text{mean}|\log(\hat{y}/y)|)$) |
| :--- | :--- | ---: | ---: | ---: |
| Constant median (zero features) | All (`N = 452`) | 0.000 | — | **3.150x** |
| **Observed `log(median_itl_ms)` only** | All (`N = 452`) | **0.008** | `-0.163` | **3.170x** (worse than constant!) |
| **Observed `log(median_itl_ms)` only** | Chat-only (`N = 299`) | **0.003** | `-0.100` | **2.953x** |
| `log(avg_batch_size)` only | Chat-only (`N = 299`) | 0.292 | `-0.450` | 2.664x |
| `log(active_params_b)` only | Chat-only (`N = 299`) | 0.333 | `+0.616` | 2.434x |
| `log(total_params_b)` only | Chat-only (`N = 299`) | **0.563** | `+0.727` | **2.041x** |

**Takeaway:** Any estimator (including Jegham et al. `MOD-01` or naive latency-proportional formulas) that treats observed API `tok/s` as a direct proxy for per-token energy without observing concurrency $B$ and chip count $G$ is mathematically unidentifiable. In contrast, `total_params_b` alone explains more variance (`R^2 = 0.563`) than `active_params_b` alone (`R^2 = 0.333`) because total parameter footprint governs minimum GPU allocation and MoE weight-movement traffic.

---

## 4. Can Open-Weight Models Serve as Scientifically Defensible Proxies for Proprietary Models?

**Verdict: Conditionally YES for bounded interval estimation (factor of ~2-4x uncertainty), and NO for narrow point estimates or cross-silicon comparisons (NVIDIA GPU -> Google TPU / AWS Trainium) without explicit transfer-error inflation.**

Open-weight models share the same underlying transformer/MoE physics (HBM weight-read energy, KV-cache memory traffic, GEMM compute energy, and continuous-batching amortization). However, they fail as direct point proxies whenever proprietary deployments diverge along **four axes of distribution shift**:

1. **Architectural shift:** Dense -> sparse fine-grained MoE -> Multi-head Latent Attention (MLA) -> speculative decoding / looped layers / hybrid SSM-attention.
2. **Silicon shift:** NVIDIA Hopper/Blackwell GPUs (where 99% of open measurements live) vs. Google TPU v5p/Trillium/Ironwood (`PROV-03`) and AWS Trainium2/3 (`PROV-06`).
3. **Serving-stack & concurrency shift:** Saturated single-node vLLM (`MEAS-01`) or TensorRT-LLM (`MEAS-02`) vs. multi-node prefill-decode disaggregation (`PROV-05`), prefix-cache hit rates (85-90% in coding agents), and diurnal fleet idle floors (10% in Google's TPU fleet `PROV-03`, likely higher on smaller GPU clouds).
4. **Workload-tail shift:** Short single-turn chat medians (`0.24-0.33 Wh`) vs. long-context multi-turn coding and test-time reasoning (`2.9 Wh` mean in OpenAI `PROV-01`, `10-40+ Wh` in extended reasoning tails).

### Scientifically Defensible Proxy Methodology

To make open-weight proxies defensible rather than heuristic, estimators must combine three statistical tools:

1. **Blinded Architecture-Masking Validation:** Hide $(N_{\text{tot}}, N_{\text{act}}, \text{HW}, q, B, \text{stack})$ on held-out open-weight models and require the candidate estimator to predict metered J/token using *only* the observable signals actually available for a closed API (list price, capability benchmarks, memorisation floor, IKP probe, observed ITL/TTFT). This directly measures the **true degradation from missing variables**.
2. **Hierarchical Partial-Pooling Model:** Fit log-energy per token using a hierarchical (multi-level) Bayesian / mixed-effects structure:
   $$\log E_i = \mu_{\text{physics}}(N_{\text{tot}}, N_{\text{act}}, q, B, L_{\text{ctx}}, \text{HW}) + u_{\text{arch\_class}} + u_{\text{model\_family}} + u_{\text{silicon\_vendor}} + u_{\text{serving\_stack}} + \varepsilon_i$$
   When evaluating a proprietary model whose family, silicon, or serving stack is unobserved, the predictive distribution automatically integrates over the learned random-effect variances ($\sigma^2_{\text{family}}, \sigma^2_{\text{silicon}}, \sigma^2_{\text{stack}}$) rather than collapsing to an overconfident point estimate.
3. **Missing-Variable Marginalization (Joint Prior Sampling):** Instead of plugging a single point guess (e.g., `B = 64`, `q = 16`, `H100`) into a physics equation, marginalize over the joint posterior of latent variables $p(N_{\text{tot}}, N_{\text{act}}, \text{HW}, q, B \mid \text{observables})$ using Monte Carlo draws that respect physical and empirical constraints:
   - Truncate $N_{\text{tot}}$ below at Nikolic memorisation floors (`ARCH-02`).
   - Draw $N_{\text{act}} = f_{\text{act}} \cdot N_{\text{tot}}$ with $f_{\text{act}} \in [0.03, 0.08]$ for frontier MoEs (constrained by same-vendor speed ratios).
   - **Never fall back to legacy dense/16-bit EcoLogits (`token_carbon.py:1777`) when architecture is unknown**; run the validated physics engine across the posterior draws.
   - Sample a **shared** vendor-level size quantile across models from the same lab (since Opus/Sonnet/Fable sizing errors are positively correlated) and separate **epistemic** (shared across calls) from **aleatoric** (per-call batch/length) variance when aggregating ledgers.

---

## 5. Rigorous Experimental Protocol for Comparing Candidate Estimators

This protocol is designed to be executable offline in Gramly (extending `scripts/calibration_leaderboard.py`) with zero data leakage and strict separation of measured evidence from indirect inference.

### 5.1 Disjoint Validation Suites (Zero Overlap)

| Suite | Datasets Used | Boundary | Distribution Shift Tested | Anti-Leakage Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Suite A: Blinded Open-Weight Masking** | `MEAS-01` (ML.ENERGY v3, `N=452`) | GPU-only J/tok | Unknown $N_{\text{tot}}, N_{\text{act}}, q, B$, dense vs MoE | Strict **Leave-One-Family-Out (LOFO)** CV; refit any Gramly/hierarchical parameters on `F - 1` families only. |
| **Suite B: Cross-GPU & Cross-Model Generalization** | `MEAS-05` (Watt Counts, `>5,000` runs; **exclude `MEAS-06`**) | GPU-only J/tok | Unseen GPU architectures (5 families) & unseen LLMs (50 models) | **Leave-One-GPU-Out (LOGO)** + **LOFO**; zero coefficients tuned on Watt Counts. |
| **Suite C: Whole-Server AC Wall Boundary** | `MEAS-02` (MLPerf Power v4.0-5.1, `N=18`) | Whole-server AC J/tok | GPU-to-AC server overhead, host CPU/DRAM, saturated concurrency | Exclude target GPU and all 3 wall-power server vendors from throughput transfer. |
| **Suite D: Load & Engine Shift** | `MEAS-04` (Kestrel v2, `N=970` windows) + `MEAS-03` (InferenceX) + `MEAS-07` (LLM-PowerTrace) | CPU+GPU / GPU-only | Poisson arrival-rate sweeps, SGLang/TRT-LLM engines, AMD MI300X, DVFS/quantization | Zero tuning on Kestrel or LLM-PowerTrace; evaluate InferenceX interactivity bins separately from ML.ENERGY. |
| **Suite E: Macro Production Sanity Bounds (Non-Scoring)** | `PROV-01` (OpenAI Dec 2026: `0.33` med / `2.9` mean Wh) & `PROV-03` (Google Aug 2025: `0.24` med Wh) | Full-stack datacenter Wh/query | Live production fleets (TPU & GPU) | **Sanity-envelope check only** (never tune to these); verify whether simulated ChatGPT/Codex/Gemini workload mixes fall inside each estimator's 90% predictive interval. |

### 5.2 Five Progressive Information-Masking Tiers

Every candidate estimator is evaluated across five masking tiers on Suites A-D to isolate *exactly* which missing variable causes accuracy collapse:
- **Tier 0 (Full Oracle):** Exact $(N_{\text{tot}}, N_{\text{act}}, \text{routing}, \text{HW}, q, B, L_{\text{in}}, L_{\text{out}})$ given. Measures pure physics-model error.
- **Tier 1 (Unknown Concurrency & Stack):** Mask $B$ and serving engine; provide model + HW + $q$ + observed ITL.
- **Tier 2 (Unknown Hardware & Precision):** Also mask GPU type and $q$; provide only provider hardware fleet prior + model architecture.
- **Tier 3 (Blinded Closed-Model Emulation — Core Test):** Mask $N_{\text{tot}}, N_{\text{act}}, \text{routing}, \text{HW}, q, B$; provide **only** observables available for closed APIs (OpenRouter list price, public capability score, IKP/Nikolic-style noisy total-size prior with 3.2x log-noise, observed ITL/TTFT, prompt/output tokens).
- **Tier 4 (Zero-Signal Fallback):** Model name and token counts only (tests worst-case unknown model handling).

### 5.3 Candidate Estimators to Compare Head-to-Head

1. **Gramly Current Closed-Model Path (`report.py` + `token_carbon.py`):** Uses `closed_model_sizes.json` + legacy EcoLogits fallback (`user_sized=True`, `q_bits=16`, `routing=None`) + double-counted `is_unlisted_model` band.
2. **Gramly Unified Physics + Marginalized Prior (Proposed):** Routes closed models through the validated MoE/dense physics model with `q_bits` drawn from `{4, 8}`, marginalized batch $B$, and single-counted size uncertainty.
3. **Hierarchical Partial-Pooling Physics Model (Proposed):** Adds learned random effects ($\sigma_{\text{family}}, \sigma_{\text{silicon}}, \sigma_{\text{stack}}$) fitted via LOFO/LOGO CV.
4. **CLEER Capability-kNN Proxy (`MOD-03`):** Non-financial capability nearest-neighbor projection.
5. **EcoLogits JOSS 2025 (`MOD-04`)** & **green-ai prompt extension**.
6. **Jegham et al. Latency-TDP Model (`MOD-01`)** (ablation testing observational ITL susceptibility).
7. **Baseline Nulls:** Constant median J/tok and blind ITL-only log-linear regression.

### 5.4 Primary Evaluation Metrics (Point + Probabilistic Calibration)

- **Point accuracy:** Typical multiplicative error $\exp(\text{mean}|\log(\hat{E}/E)|)$, median error, geometric bias $\exp(\text{mean}\log(\hat{E}/E))$, and fraction within 2x.
- **Probabilistic interval calibration (crucial for closed models):**
  - Empirical 90% coverage (target: `85%-95%` on Tier 3 blinded masking; flags both under-coverage and artificial band inflation).
  - **Interval Sharpness / Winkler Score** and **Log-space CRPS (Continuous Ranked Probability Score)** so estimators cannot cheat coverage by outputting absurdly wide 100x bands.
- **Rank-order preservation:** Kendall's $\tau$ across models (critical for Gramly's model-switching advisor and router).

---

## 6. Ranked Recommendations for Gramly

Ranked by **Expected Accuracy Improvement**, **Implementation Feasibility**, and **Strength of Empirical Evidence**:

| Rank | Recommendation | Expected Accuracy Gain | Feasibility | Strength of Evidence | Concrete Implementation in Gramly |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Eliminate the legacy EcoLogits / 16-bit fallback for closed models & fix double-counted size bands** | **Very High** (fixes 3-5x systematic upward bias on flagship closed MoEs like Claude Opus 4.6/5.5 and fixes artificial band inflation from 4.78x to 6.73x) | **High** (small localized change in `token_carbon.py` & `report.py`, stdlib-only) | **Strong** (directly verified against Gramly's own ML.ENERGY/MLPerf calibration leaderboard where EcoLogits has 2.77x AC wall error and `q_bits=16` overstates FP8/FP4 MoE serving by ~2-4x) | Route `user_sized=True` closed models through `moe_decode_j_raw` (using a generic sparse-MoE prior for routing + `q_bits` prior over FP8/FP4) instead of `gpus * f_e`; suppress `is_unlisted_model` band `(0.65, 1.00, 1.55)` when `closed_model_sizes.json` P5/P95 tier runs already supply size uncertainty. |
| **2** | **Add a Tier-3 Blinded Architecture-Masking Suite to `scripts/calibration_leaderboard.py`** | **High** (first objective, leak-free benchmark of Gramly's closed-model accuracy & interval calibration) | **High** (reuses pinned `data/mlenergy_v3.json`, `data/mlperf_power.json`, and `data/list_prices.json` offline) | **Strong** (directly measures Tier 0 -> Tier 3 error degradation using LOFO CV and CRPS/coverage) | Mask $(N_{\text{tot}}, N_{\text{act}}, \text{HW}, q, B)$ on the 22 ML.ENERGY v3 models; feed only price/IKP-noise/floors/ITL to Gramly, CLEER-style kNN, and EcoLogits; publish Tier-3 typical error, 90% coverage, and CRPS in `reports/Calibration leaderboard.md`. |
| **3** | **Integrate OpenAI's Dec 2026 (`PROV-01`) Mean/Median Skew Check & Fix Ledger Aggregation** | **High** (fixes systematic underestimation of mean multi-turn/reasoning ledger totals and over-wide linear `[lo, hi]` sums) | **High** (stdlib-only math update in `report.py:_add()`) | **Strong** (`PROV-01` empirically confirms an 8.8x mean/median ratio on real ChatGPT/Codex traffic; lognormal skew & epistemic vs aleatoric separation are standard statistics) | Report lognormal **mean** alongside **median** in `report.py`; separate shared epistemic uncertainty (vendor size quantile, hardware, PUE) from independent per-call noise (batch/load) via quadrature/MC; add `PROV-01` & `PROV-03` as non-tuned macro sanity checks. |
| **4** | **Fix Google Gemini Hardware Resolution & `gemini-3-pro` Regex Mismatch** | **Medium-High** (prevents Gemini calls from resolving to `mix:b200+h200` GPUs instead of Google TPUs and fixes missing regex match) | **Very High** (one-line fixes in `token_carbon.py` and `data/closed_model_sizes.json`) | **Strong** (verified directly in repo code + `PROV-03` confirms Gemini serves on TPUs) | Map `provider_name="Google"` to TPU fleet (`tpu-v5p` / `tpu-v6e` mix) in `provider_hardware.json` / `normalize_response()`; ensure `google/gemini-3-pro` matches `gemini-3-pro` tier without requiring `-preview`. |
| **5** | **Adopt Hierarchical Partial-Pooling + External Transfer Validation (`Watt Counts` + `Kestrel v2`)** | **Medium-High** (reduces cross-GPU/cross-model bias and calibrates realistic out-of-distribution random-effect widths) | **Medium** (offline Python fitting script + external dataset download verification like `studies/kestrel/`) | **Moderate-Strong** (`MEAS-05` adds 50 LLMs x 10 GPUs; `MEAS-04` adds 970 Poisson arrival-rate windows) | Fit random-effect variances $(\sigma_{\text{family}}, \sigma_{\text{silicon}}, \sigma_{\text{stack}})$ via LOGO/LOFO on `ML.ENERGY v3` + `Watt Counts`, validate out-of-sample on `Kestrel v2` and `MLPerf AC`, and inflate intervals explicitly for unmeasured ASICs (TPU, Trainium). |
| **6** | **Conduct Controlled Isolated Cloud-Billing Audit (Vertex AI / Bedrock / Azure OpenAI)** | **Medium-High** (only feasible independent empirical bridge to proprietary silicon/serving stacks without provider cooperation) | **Low-Medium** (requires small cloud budget + 1-2 months dedicated single-model project isolation) | **Moderate** (indirect via cloud carbon tools `REG-03`, subject to provider allocation opacity) | Run a controlled synthetic workload on a single model in a single region (e.g., Gemini 3 Flash in `us-central1` on a dedicated GCP project) for 1 calendar month; invert BigQuery LBM kgCO2e / regional grid intensity / billed tokens to cross-check Gramly's interval. |

---

## 7. Questions That Cannot Be Resolved from Existing Public Evidence

Even with exhaustive primary-source synthesis through December 2026, the following questions are **fundamentally unresolvable** from public data and must be explicitly flagged as irreducible epistemic uncertainty in Gramly's documentation and UI:

1. **Exact active parameters ($N_{\text{act}}$) and internal architectural tricks of frontier closed models:** Whether GPT-6 Astra uses looped layers, how many experts Claude Fable 5 / Opus 5.5 activate per token, or what speculative-decoding acceptance rates and KV-cache compression (e.g., MLA vs GQA) proprietary serving engines run. Public probes (`ARCH-01`, `ARCH-02`) bound *total* parameters loosely (`3.2x` or one-sided floor) and leave *active* parameters uncertain by `4-8x`.
2. **True energy efficiency of proprietary custom ASICs (Google TPU v5p / Trillium / Ironwood; AWS Trainium2 / Trainium3) under controlled, open-weight head-to-head benchmarks:** Zero audited whole-server AC wall-power datasets (analogous to MLPerf Power on NVIDIA GPUs) exist for modern Google TPUs or AWS Trainium running frontier LLMs.
3. **Production serving concurrency ($B$), multi-node parallelism (TP/EP/PP), and prefill-decode disaggregation ratios at commercial APIs:** Because batching varies dynamically by time of day, latency SLA, and tier (e.g., ChatGPT Free vs Plus vs Codex vs Batch API), and observational ITL has `R^2 = 0.008` with J/tok, real-time serving concurrency is unobservable from outside the API.
4. **Per-model disaggregation of OpenAI's Dec 2026 (`0.33 Wh` median / `2.9 Wh` mean) and Google's Aug 2025 (`0.24 Wh` median) fleet figures:** Neither disclosure reports the underlying prompt/output token distributions, reasoning-token shares, or model traffic weights needed to convert fleet-wide `Wh/query` into audited per-model `J/token`.
5. **Provisioned fleet idle overhead across providers:** Google disclosed `10%` provisioned idle overhead on its vertically integrated TPU fleet (`PROV-03`). Whether GPU-renting providers (Anthropic, OpenAI, xAI, third-party OpenRouter hosts) experience `10%`, `30%`, or `50%+` idle capacity overhead during off-peak hours is completely undisclosed.
6. **True behind-the-meter vs. grid-dispatched electricity shares for xAI and other gas-turbine-backed clusters:** Permits and SEC filings confirm on-site gas generation (`REG-04`), but real-time hourly dispatch splits between on-site turbines and utility grids are not publicly metered.
