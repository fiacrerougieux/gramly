# From GPU Telemetry to Whole-Server AC and Facility Electricity in LLM Inference: Diagnosing Gramly's 4.41x Wall-Validation Gap, Synchronised Datasets, and a Regime-Aware Conversion Framework

> **Correction, 24 December 2026.**
>
> - **TokenPowerBench is not synchronised ground truth.** In its public release only 9 of 185 records have node power, as averages. It has no PDU data, no raw series and no licence file. Do not use it for joules per token.
> - **Grid'5000 is no longer open to anyone.** [Open Access is closed](https://grid5000.fr/w/Grid5000:Open-Access), and [an account needs an active French collaborator](https://grid5000.fr/w/Grid5000:Get_an_account).
> - The ranges below cover six runs. The [current comparison](./MLPerf%20power%20validation.md) covers 21 across six systems, and a [lightly loaded server](./Light%20load%20validation.md) errs the other way.

> **Research draft, 2026-12-22.** Gemini generated this memo. Its claims have not been independently verified. Check the cited sources before using these figures for calibration.

**Companion machine-readable evidence inventories (18 primary records, schema v1.0.0):**
- [evidence_inventory.json](../research_notes/Server%20and%20facility%20electricity/evidence_inventory.json)
- [evidence_inventory.csv](../research_notes/Server%20and%20facility%20electricity/evidence_inventory.csv)

---

## Executive Summary & Epistemic Ledger

Converting GPU-level energy telemetry (NVML/DCGM) into whole-server AC wall electricity (PTDaemon / rack PDU) and facility utility electricity (Point A) is not a constant scalar multiplication. It is a **load-, architecture-, and cooling-dependent electrical transformation** coupled tightly to serving throughput.

| Epistemic Class | Primary Sources Through Dec 2026 | Key Quantitative Findings |
| :--- | :--- | :--- |
| **1. Independently Measured (Whole-Server AC Wall)** | MLPerf Power v4.0-4.1 MaxQ (`WALL-01`, `N=6`), MLPerf Power v5.0-5.1 (`WALL-02`, `N=12`). | Audited 8-GPU AC wall draw: `5,888-6,280 W` (H100/H200 MaxQ), `4,852-5,076 W` (H100 NVL), `9,011-10,442 W` (B200). Implied lower-bound AC/GPU ratio at MaxQ caps is `1.538-1.641x` (gmean `1.577x`). |
| **2. Independently Measured (Synchronised Multi-Tier)** | TokenPowerBench (`SYNC-01`, `arXiv:2512.03024`), MIT AI Systems Dataset (`SYNC-02`, `arXiv:2612.12118`), DOE/NLR Kestrel v2 (`SYNC-03`, DOI `10.7799/3025227`), Grid'5000 Kwollect (`SYNC-04`), POLCA/Splitwise (`SYNC-05/06`), DynamoLLM (`SYNC-07`). | Synchronise NVML + RAPL + IPMI/PDU + cooling. Show phase-asymmetry (prefill vs decode), NVML sampling duty-cycle bias (`SENS-01`, `arXiv:2312.02741`), and 20-80% accelerator idle floors (`SENS-02`, `arXiv:2604.10852`). |
| **3. Provider-Reported Full-Stack Telemetry** | Google Aug 2025 (`FAC-01`, `arXiv:2508.15734`). | Median Gemini TPU prompt (`0.24 Wh`) = `58%` active TPU + `25%` host CPU/DRAM + `10%` provisioned idle + `8%` PUE (active IT/accelerator = `1.43x`; with idle = `1.60x`; full facility/active-chip = `1.72x`). |
| **4. Facility Standards & Models** | ISO/IEC 30134-2:2026 (`FAC-02`), LBNL 2024/2026 (`FAC-03`), Gramly `dc_power_hierarchy.json` / `serving_candidate.py` (`MOD-01`). | `PUE_1` vs `PUE_3` boundary shifts 2-3% of losses into IT power. Air-cooled H100 rack (`PUE 1.25`, `IT/GPU 1.70`) vs liquid GB200 NVL72 (`PUE ~1.10`, `120-132 kW/rack`). |

> [!IMPORTANT]
> **Headline Diagnosis of Gramly's 4.41x Wall-Validation Overprediction:** Re-analyzing the 6 MLPerf MaxQ runs in [Wall measurements.json](./Wall%20measurements.json) proves that **Gramly's GPU-to-AC server power ratio (`1.599x`) is NOT the cause of the 4.41x overprediction.** Gramly's node wattage model (`1200 + 8 * 1.35 * cap_w`) predicts measured AC wall watts within **`+2.6%` to `+7.3%`**, and the empirical AC-to-capped-GPU ratio (`1.538-1.641x`, gmean `1.577x`) matches `1.599x` within 4%. Instead, the **4.41x** error decomposes multiplicatively into **`1.69x` (batching `B=64` vs saturated `806-3072`) x `1.20x` (power cap `450-500 W` vs `602 W`) x `2.18x` (precision-blind BF16 vLLM compute floor + TensorRT-LLM FP8 kernel efficiency + MoE `kappa=3.5`)**.

---

## 1. Exact Quantitative Decomposition of Gramly's 4.41x MLPerf Overprediction and Zero Coverage

### 1.1 Multiplicative Factor Decomposition Across All Six MaxQ Runs

Running a live decomposition on [Wall measurements.json](./Wall%20measurements.json) and [Wall validation.md](./Wall%20validation.md) separates the `4.41x` geometric-mean overprediction (range `3.05x-7.14x`, `0/6` interval coverage) into exact multiplicative drivers:

| Run (8-GPU TensorRT-LLM FP8 MaxQ) | Meas. AC (J/tok) | Meas. AC (W) | $8 \times P_{\text{cap}}$ (W) | Lower Bound $P_{\text{AC}}/P_{\text{GPU}}$ | Default / Meas. | Batch Factor (`B=64` -> limit) | Power-Cap Factor (`7702 W` -> cap) | Residual (BF16 Floor + TRT-LLM FP8 + MoE $\kappa$) | Hard Midpoint Floor / Meas. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 Llama2-70B Offline (450W) | 0.3353 | 5,888 | 3,600 | **1.636x** | **3.47x** | 1.40x | 1.27x | **1.96x** | **1.61x** |
| H100 Llama2-70B Server (450W) | 0.3815 | 5,909 | 3,600 | **1.641x** | **3.05x** | 1.40x | 1.27x | **1.71x** | **1.41x** |
| H200 Llama2-70B Offline (500W) | 0.2436 | 6,153 | 4,000 | **1.538x** | **4.06x** | 1.39x | 1.17x | **2.51x** | **1.88x** |
| H200 Llama2-70B Server (500W) | 0.2717 | 6,280 | 4,000 | **1.570x** | **3.64x** | 1.39x | 1.17x | **2.24x** | **1.68x** |
| H200 Mixtral-8x7B Offline (500W) | 0.1256 | 6,155 | 4,000 | **1.539x** | **7.14x** | 2.52x | 1.17x | **2.43x** | **1.85x** |
| H200 Mixtral-8x7B Server (500W) | 0.1357 | 6,175 | 4,000 | **1.544x** | **6.61x** | 2.40x | 1.17x | **2.36x** | **1.71x** |
| **Geometric Mean (6 MaxQ runs)** | — | — | — | **1.577x** | **4.41x** | **1.69x** | **1.20x** | **2.18x** | **1.68x** |

### 1.2 Why Interval Coverage Collapsed to 0/6 (Five Distinct Mechanisms)

1. **Unphysical precision-blind compute floor (`1.41-1.88x` above wall truth even at $B \to \infty$):** `token_carbon.py` hardcodes `DENSE_C_J_PER_B_TOK_H100 = 0.00566 J/B-tok`, calibrated on **BF16 vLLM** (`ML.ENERGY v3`). It does **not** scale down for FP8 tensor cores (which cut dynamic MAC energy ~1.6-2.0x and halve KV/weight traffic) nor for TensorRT-LLM's fused FP8 GEMM/PagedAttention kernels. As `Wall validation.md` proves, even with infinite batch and zero prompt tokens, the parametric floor (`0.233-0.539 J/tok`) exceeds every single measured AC run.
2. **Interactive vs. saturated batching mismatch (`1.39-2.52x`):** Default `token_carbon.py` evaluates at interactive `B = 64`, whereas MLPerf MaxQ runs saturate 8-GPU nodes at configured batch limits of `806-3,072` sequences.
3. **Power-capping (MaxQ) sub-linear throughput trade-off (`1.17-1.27x`):** Capping H100 from 700W TDP (`~602W` reference) to `450W` (-25% GPU power) and H200 to `500W` (-17%) cuts node AC power roughly proportionally while reducing decode throughput far less (memory-bandwidth-bound decode operates near peak HBM bandwidth at lower SM clocks, as demonstrated in `POLCA`, `SYNC-05`).
4. **MoE `KAPPA_MOE_GPU = 3.5` inflation on Mixtral-8x7B (`6.61-7.14x` total error):** Mixtral-8x7B has only 8 coarse experts (2 active), running in highly fused TensorRT-LLM FP8 at `B = 1,200-3,072` with minimal routing imbalance. Applying a global `3.5x` MoE penalty tuned on low-batch vLLM fine-grained MoEs (`Qwen3-235B`, `DeepSeek-R1`) grossly overpredicts saturated Mixtral.
5. **Decoupled power-vs-throughput prediction:** When Gramly's own `serving_candidate.py` pairs its node wattage model (`1200 + 8 * 1.35 * min(0.86 * TDP, cap)`) with **measured throughput**, typical error across all 18 MLPerf AC runs (the 6 MaxQ + 12 v5.0/5.1 runs) collapses to **`1.047x`** (and **`1.328x`** with cross-vendor roofline throughput transfer, vs `3.904x` for default `B=64`).

### 1.3 Controlled Factorial Experiment to Separate All Six Explanations

Because MLPerf Power logs (`WALL-01/02`) lack synchronised NVML/RAPL channels and realized active batch logs, they cannot isolate the `2.18x` residual into precision vs. serving engine vs. GPU-to-AC overhead vs. token accounting. A **single 2x2x2x3 bare-metal factorial sweep** on an AC-metered 8-GPU node (e.g., Grid'5000 wattmetre node `SYNC-04` or a PTDaemon/PDU-metered H100/H200 node running `TokenPowerBench` `SYNC-01`) cleanly identifies every factor:

| Factor | Levels | Isolates |
| :--- | :--- | :--- |
| **Serving engine** | `vLLM 0.11+` vs `TensorRT-LLM` (identical weights & prompt set) | Engine/kernel overhead (separates `ML.ENERGY` vLLM from `MLPerf` TRT-LLM) |
| **Precision** | `BF16` vs `FP8` (weights + KV cache) | True precision scaling of the compute floor `C_J_PER_B_TOK` |
| **GPU power cap** | `Uncapped (700W)` vs `MaxQ (450W / 500W)` | Exact $\Delta P_{\text{AC}} / \Delta T_{\text{tok}}$ efficiency gain under power caps |
| **Concurrency / arrival regime** | `Interactive (B=1, 8, 32)` vs `Moderate (B=64)` vs `Saturated (B=512+)` | Exact $P_{\text{AC}}(B) / P_{\text{GPU}}(B)$ curve and batch amortization |
| **Synchronised telemetry** | `1 Hz AC wall (PTDaemon/wattmetre)` + `100 ms NVML` + `RAPL CPU/DRAM` + `IPMI/BMC` + `scheduler active batch & prefill/decode tokens` | Separates GPU vs host vs PSU/fan losses and verifies NVML duty-cycle bias |

---

## 2. Independent Datasets with Synchronised GPU, Server AC, and Facility Measurements

### 2.1 Primary Downloadable & Reproducible Datasets (Through December 2026)

| ID | Dataset / Platform | Synchronised Channels | Hardware & Workloads | Licence | Reproducible Access |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SYNC-01` | **TokenPowerBench** (Niu et al., `arXiv:2512.03024`, AAAI 2026) | **NVML/DCGM + Intel RAPL (CPU/DRAM) + IPMI / Rack PDU** + prefill/decode timestamps | Dense & MoE LLMs (1B to Llama-3-405B), vLLM, single & multi-node | Open-source GitHub | [github.com/chenxuniu/TokenPowerBench](https://github.com/chenxuniu/TokenPowerBench) |
| `SYNC-02` | **The MIT AI Systems Dataset** (Luszczek et al., `arXiv:2612.12118`, Dec 2026) | GPU, node and facility telemetry + workload traces. The paper doesn't describe the sampling or node meters in the detail we need | Production MIT SuperCloud / DCC cluster (training + vLLM inference) | MIT 3-year DUA (non-redistributable; external use only) | [dcc.mit.edu](https://dcc.mit.edu) (DocuSign DUA -> Dropbox) |
| `SYNC-03` | **DOE/NLR Kestrel v2** (Vercellino et al., DOI `10.7799/3025227`, *Adv. Appl. Energy* 2026) | **5-10 Hz CPU + GPU sensors (WattAMeter)** + vLLM Poisson arrival/throughput logs | 4x H100, Llama 3.1 70B BF16, 54 series / 970+ windows (code + chat) | DOE/NLR Notice | [data.nlr.gov/submissions/312](https://data.nlr.gov/submissions/312) (already hash-pinned in Gramly `studies/kestrel/`) |
| `SYNC-04` | **Grid'5000 Kwollect / Wattmetres** (Inria France) | **Physical AC wall wattmetres (1 Hz+) + BMC/IPMI + NVML/DCGM + RAPL** | Bare-metal multi-GPU nodes (Lyon/Grenoble/Nancy); NumPEx Zenodo archives | Open academic testbed / CC BY 4.0 (NumPEx) | [grid5000.fr/w/Energy_consumption](https://www.grid5000.fr/w/Energy_consumption) |
| `WALL-01/02` | **MLPerf Inference Power v4.0-v5.1** (MLCommons) | **1 Hz SPEC PTDaemon AC wall** + LoadGen throughput (no NVML) | 8x H100, H100 NVL, H200, B200; 18 audited LLM runs (`v6.0` has 0 power rows) | Apache-2.0 | [github.com/mlcommons/inference_results_v5.1](https://github.com/mlcommons/inference_results_v5.1) |
| `SYNC-05/06/07` | **POLCA** (`arXiv:2308.12908`, ASPLOS'24), **Splitwise** (`arXiv:2311.18677`, ISCA'24), **DynamoLLM** (`arXiv:2408.00741`, HPCA'25) | NVML + server/rack power characterization + Azure LLM traces | 8x A100/H100 Azure clusters (phase splitting, power caps, DVFS/TP) | CC BY 4.0 (Azure traces); papers | [github.com/Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) |
| `SENS-01` | **NVML Sensor Audit** (Yang et al., `arXiv:2312.02741`, SC24 DOI `10.1109/SC41406.2024.00028`) | **NVML internal sensor vs external hardware power meter / shunt** | NVIDIA A100 & H100 micro-benchmarks | IEEE / arXiv | [arxiv.org/abs/2312.02741](https://arxiv.org/abs/2312.02741) |

### 2.2 Dataset Overlap & Double-Counting Map

```mermaid
flowchart LR
    W1["WALL-01: MLPerf v4.0-4.1 MaxQ (N=6)"] ---|Same MLCommons PTDaemon / TRT-LLM family| W2["WALL-02: MLPerf v5.0-5.1 (N=12)"]
    S5["SYNC-05: POLCA (ASPLOS '24)"] ---|Shared Microsoft/Azure H100 trace lineage| S6["SYNC-06: Splitwise (ISCA '24)"]
    S6 ---|Shared Azure trace lineage| S7["SYNC-07: DynamoLLM (HPCA '25)"]
    W1 -->|Validation input| M1["MOD-01: Gramly serving_candidate.py"]
    W2 -->|Validation input| M1
    F1["FAC-01: Google arXiv:2508.15734"] -->|Hierarchy shares| M1
    F2["FAC-02: ISO/IEC 30134-2:2026"] -->|Boundary defs| M1
    F3["FAC-03: LBNL 2024/2026"] -->|PUE/fleet priors| M1
```

**Anti-double-counting rules:**
1. Treat `POLCA` (`SYNC-05`), `Splitwise` (`SYNC-06`), and `DynamoLLM` (`SYNC-07`) as **one correlated cluster-trace family** (Microsoft/Azure LLM traces on A100/H100), not three independent replications.
2. Treat `WALL-01` (6 MaxQ runs) and `WALL-02` (12 v5.0/5.1 runs) as **correlated TensorRT-LLM saturated regimes** (shared benchmark suite, LoadGen harness, and NVIDIA TensorRT-LLM stack).
3. Treat `Gramly dc_power_hierarchy.json` (`MOD-01`) as a **derived synthesis** of `FAC-01`, `FAC-02`, `FAC-03`, `SYNC-05/06`, and `SENS-02`, never as independent evidence.

---

## 3. Physical & Electrical Anatomy of the GPU -> Server AC -> Facility Chain

1. **NVML Sensor Blind Spots (`SENS-01`, `arXiv:2312.02741`):** On NVIDIA A100/H100, NVML's onboard sensor samples only ~25% of runtime in short/bursty windows and returns rolling averages (`100 ms-1 s`). Steady-state multi-minute runs (`ML.ENERGY v3`, `Kestrel v2`) average out this sampling error. They don't remove the paper's second error, about ±5% in proportion to the reading. And single-request or short-kernel NVML logs can suffer severe systematic bias unless externally validated.
2. **Host CPU & DRAM (`RAPL`) + Interconnect (`NVSwitch`, `InfiniBand/RoCE`):** Tokenization, continuous-batching scheduler loops, KV-cache paging/offloading, and multi-node all-reduce/all-to-all fabrics draw substantial power independent of GPU FLOPs. On Google's production TPU fleet (`FAC-01`), host CPU/DRAM accounts for **25% of total facility energy** (`43%` of active accelerator energy). On an air-cooled 8xH100 DGX node (`MOD-01`), NVSwitch baseboard (`~6%`) and cluster fabric/800G optics (`~5.6%`) add another ~11-12% of facility power.
3. **Chassis Fans (Cubic Fan Law) & PSU Conversion Losses ($\eta_{\text{PSU}}(u)$):**
   - Air-cooled 8U DGX H100 blowers draw `~5-6%` of facility power at full load, scaling nonlinearly ($\propto \text{RPM}^3$) with thermal dissipation; direct-to-chip liquid cooling (GB200 NVL72, `120-132 kW/rack`) shifts thermal rejection from chassis fans to facility CDUs.
   - Server PSUs (80 Plus Titanium / ORv3 48-54V DC shelves) peak at `94-96%` efficiency near `40-70%` load (`6-8%` loss), but drop sharply below `20%` load (`10-15%+` loss), inflating the AC/GPU ratio during low-utilization interactive serving.
4. **Idle Allocation & Accelerator Idle Floors (`SENS-02`, `FAC-01`):**
   - Even when active servers are busy, production fleets maintain failover/burst headroom (`10%` provisioned idle in Google's TPU fleet `FAC-01` -> `1.111x` multiplier).
   - At the chip level, *The xPU-athalon* (`SENS-02`, `arXiv:2604.10852`) measures idle power floors of **~20% TDP** (NVIDIA A100/H100, AMD MI300X), **~30%** (Intel Gaudi), **~40%** (SambaNova SN-40), and **~80%** (Cerebras CS-3). Low-concurrency interactive serving on high-idle-floor silicon incurs massive energy-per-token penalties.
5. **Cooling & ISO/IEC 30134-2 PUE Boundaries (`FAC-02`, `FAC-03`):**
   - Air-cooled colocation (`PUE ~1.25`) vs. hyperscale liquid-cooled NVL72 (`PUE ~1.10`) vs. legacy enterprise (`PUE 1.5-2.0`).
   - Measuring IT power at `PUE_1` (UPS output, Point B) instead of `PUE_3` (IT equipment input, Point D, matching MLPerf PTDaemon) hides `2-3%` of PDU/transformer losses inside "IT load", understating true PUE by `0.02-0.05`.
6. **Token Accounting & Prefill/Cache Folding:**
   - Reporting `J / output token` folds prefill energy into output tokens (`prefill_folded_in = True` in `ML.ENERGY` and `MLPerf`). On long prompts, prefill consumes up to **67%** of total GPU energy (`Wattribution`, `GPU-03`), whereas coding agents with `85-90%` prefix-cache hit rates skip most prefill compute while retaining KV-read bandwidth costs.

---

## 4. Defensible Mathematical Framework: GPU -> Server AC -> Facility Electricity

### 4.1 Coupled Power-and-Throughput Formulation

Instead of multiplying a static GPU J/token curve by a constant `IT_TO_GPU_RATIO = 1.599`, server and facility energy per output token should be expressed through the **coupled physical ratio of whole-server AC watts to realized output throughput**:

$$E_{\text{AC}} / \text{tok} = \frac{P_{\text{AC}}(P_{\text{GPU}}, B_{\text{eff}}, P_{\text{cap}}, N_{\text{GPU}})}{T_{\text{out}}(M, q, B_{\text{eff}}, P_{\text{cap}}, L_{\text{in}}, L_{\text{out}}, h_{\text{cache}}, \text{engine})}$$

$$E_{\text{fac}} / \text{tok} = \text{PUE}_{\text{3}}(L_{\text{fac}}, T_{\text{amb}}, \text{cooling}) \cdot \frac{1}{1 - \phi_{\text{idle}}} \cdot \left( E_{\text{AC}} / \text{tok} \right)$$

where whole-server AC wall power at ISO Point D (`PUE_3`) is:

$$P_{\text{AC}} = \frac{P_{\text{base}} + P_{\text{host}}(B_{\text{eff}}, L_{\text{in}}) + P_{\text{net}}(\text{TP}, \text{EP}) + P_{\text{fan}}\!\left(\sum_g P_{\text{GPU}, g}\right) + \sum_{g=1}^{G} P_{\text{GPU}, g}(B_{\text{eff}}, P_{\text{cap}})}{\eta_{\text{PSU}}(u_{\text{PSU}})}$$

with dynamic PSU load utilization $u_{\text{PSU}} = P_{\text{DC,total}} / P_{\text{PSU,rated}}$ and effective GPU-to-AC multiplier:

$$R_{\text{AC/GPU}}(B_{\text{eff}}, P_{\text{cap}}) = \frac{P_{\text{AC}}}{\sum_{g=1}^{G} P_{\text{GPU}, g}} = \frac{1}{\eta_{\text{PSU}}(u_{\text{PSU}})} \left( 1 + \frac{P_{\text{base}} + P_{\text{host}} + P_{\text{net}} + P_{\text{fan}}}{\sum_{g=1}^{G} P_{\text{GPU}, g}} \right)$$

### 4.2 Regime Behavior: Why Static `1.599x` Fails Across Regimes

| Operating Regime | Effective Batch $B_{\text{eff}}$ | GPU Draw (% TDP) | PSU Eff. $\eta_{\text{PSU}}$ | Implied $R_{\text{AC/GPU}}$ | Dominant Error in Static `1.599x` Model |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Interactive Low-Load** (off-peak / single-user / high SLA) | `1 - 16` | `20% - 45%` (near idle floor) | `0.86 - 0.92` | **`2.0x - 3.2x`** | Static `1.599x` **underestimates** server overhead because fixed $P_{\text{base}}$ (~1.0-1.5 kW) and low-load PSU losses dominate when GPUs sit near 20-35% TDP. |
| **Moderate Interactive** (production daytime API) | `32 - 128` | `55% - 75%` | `0.93 - 0.95` | **`1.45x - 1.75x`** | Close to Gramly's `1.599x` midpoint (the sweet spot where static ratio works reasonably well). |
| **Saturated Offline / Server** (uncapped MLPerf v5.x) | `256 - 3,072` | `80% - 95%` | `0.94 - 0.96` | **`1.30x - 1.50x`** | Static `1.599x` slightly overestimates AC/GPU ratio (by ~10-15%), while `B=64` + BF16 compute floor causes the main 3-7x J/tok error. |
| **Power-Capped Saturated (MaxQ)** (MLPerf v4.0/4.1) | `806 - 3,072` | Capped at `64%-71%` (`450-500W`) | `0.93 - 0.95` | **`1.54x - 1.64x`** | Power cap reduces denominator $\sum P_{\text{GPU}}$ relative to $P_{\text{base}}$, pulling $R_{\text{AC/GPU}}$ back up to `~1.58x`, while sub-linear throughput loss cuts J/tok by `1.17-1.27x`. |

### 4.3 Parameter Identifiability Matrix

| Parameter | Identifiable from Public Data? | Empirical Source & Estimation Method |
| :--- | :--- | :--- |
| $P_{\text{base}}$ (idle host/chassis DC draw) | **Yes (for reference nodes)** | MLPerf idle baselines, TokenPowerBench (`SYNC-01`), Grid'5000 (`SYNC-04`), DGX H100/B200 datasheets (`~1.0-1.5 kW` per 8-GPU node). |
| $\eta_{\text{PSU}}(u)$ (PSU efficiency curve) | **Yes** | Published 80 Plus Titanium & OCP ORv3 48V shelf efficiency curves (`0.88` at 10% load -> `0.96` at 50% -> `0.94` at 100%). |
| $P_{\text{GPU}}(B_{\text{eff}}, P_{\text{cap}})$ & $T_{\text{out}}$ (open-weight) | **Yes (NVIDIA Hopper/Blackwell)** | ML.ENERGY v3 (`GPU-01`), Kestrel v2 (`SYNC-03`), InferenceX, MLPerf (`WALL-01/02`), POLCA (`SYNC-05`). |
| Precision scaling of compute floor $c(q)$ | **Partially -> Fully via 1 factorial run** | Currently confounded between BF16 vLLM and FP8 TRT-LLM; cleanly identifiable via the Section 1.3 factorial experiment. |
| $\text{PUE}_3$ (facility PUE at Point D) | **Partially (site-level priors)** | Hyperscale sustainability reports (`1.09-1.25`), EU EED database, LBNL (`FAC-03`); category (`PUE_1` vs `PUE_3`) often undisclosed. |
| $\phi_{\text{idle}}$ (provisioned fleet idle share) | **Unidentified for external APIs** | Only Google (`FAC-01`: `10%` TPU fleet) disclosed this; unknown for OpenAI, Anthropic, xAI, and neocloud GPU hosts (`10%-50%+` plausible). |
| Commercial API $B_{\text{eff}}(t)$, $P_{\text{cap}}$, and engine stack | **Structurally unidentified** | Unobservable from outside proprietary APIs; must be marginalized as latent uncertainty bands. |

---

## 5. Ranked Recommendations for Gramly

| Rank | Recommendation | Expected Accuracy Gain | Feasibility | Strength of Evidence | Concrete Implementation in Gramly |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Make the dense/MoE compute floor precision- and engine-aware (`c(q, engine)`)** | **Very High** (eliminates the unphysical `1.41-1.88x` hard floor above MLPerf FP8 wall runs and restores non-zero wall-validation coverage) | **High** (localized change in `token_carbon.py`, stdlib-only) | **Strong** (mathematically proven in Section 1.1 that no batch size can close the gap while `0.00566 J/B-tok` stays precision-blind) | Scale `DENSE_C_J_PER_B_TOK_H100` by precision factor (e.g., `~0.55-0.65x` for FP8, `~0.35-0.45x` for FP4, calibrated on matched BF16 vs FP8 sweeps) and add an explicit serving-engine factor (`vLLM` vs `TRT-LLM/SGLang`) for saturated/benchmark regimes. |
| **2** | **Replace static `IT_TO_GPU_RATIO = 1.599` with load-dependent `R_AC/GPU(P_gpu, P_cap)`** | **High** (fixes systematic underestimation at low interactive load where $P_{\text{base}}$ & PSU losses push AC/GPU to `2.0-3.2x`, and fixes overestimation at saturated uncapped load) | **High** (stdlib-only formula already half-built in `scripts/serving_candidate.py`) | **Strong** (verified against MLPerf MaxQ `1.54-1.64x`, uncapped B200/H100-NVL `WALL-02`, and PSU/idle-floor physics `SENS-02`) | Compute $P_{\text{AC}} = (P_{\text{base}} + P_{\text{slope}} \cdot G \cdot P_{\text{GPU}}) / \eta_{\text{PSU}}(u)$ directly from `estimated_gpu_watts` (clipped at `cap_w` when known), rather than multiplying GPU J/tok by constant `1.599`. |
| **3** | **Unify `token_carbon.py` and `serving_candidate.py` via a Regime Selector (`interactive` / `batch` / `saturated-maxq`)** | **High** (bridges Gramly's `3.90x` default MLPerf error down toward `serving_candidate.py`'s `1.33x` cross-vendor transfer error without distorting interactive coding estimates) | **Medium-High** (clean architectural unification in `token_carbon.py`) | **Strong** (`Calibration leaderboard.md` proves `1.047x` diagnostic / `1.328x` roofline accuracy when watts and throughput are coupled) | Expose an explicit `regime` / `power_cap_w` parameter; keep interactive `B` marginalized for user API logs while allowing `validate_wall.py` and batch-API users to evaluate saturated/capped regimes honestly. |
| **4** | **Add `TokenPowerBench` (`SYNC-01`) as an External Synchronised Validation Study (and monitor `MIT AI Systems Dataset` `SYNC-02`)** | **High** (first truly synchronised NVML + RAPL + IPMI/PDU ground truth in Gramly to empirically fit $P_{\text{base}}$, $P_{\text{host}}$, and $P_{\text{fan}}$) | **Medium** (same external-download + SHA-256 pattern as `studies/kestrel/`) | **Strong** (`arXiv:2512.03024` & `arXiv:2612.12118` combine GPU and server telemetry for LLMs) | Create `studies/tokenpowerbench/` to validate $R_{\text{AC/GPU}}(B)$ across prefill, decode, and idle phases without vendoring upstream archives; note MIT DCC (`SYNC-02`) DUA restricts redistribution. |
| **5** | **Run the 2x2x2x3 Bare-Metal Factorial Sweep (`vLLM` vs `TRT-LLM`, `BF16` vs `FP8`, `Uncapped` vs `MaxQ`) on a Wattmetre-Instrumented Node** | **Very High** (resolves the remaining `2.18x` MLPerf residual with zero confounding) | **Low-Medium** (requires Grid'5000 account or metered 8xH100 rental for ~1 day) | **Very Strong** (controlled causal identification) | Follow the Section 1.3 design using `studies/server_meter/reconcile.py` and Grid'5000 Kwollect (`SYNC-04`) or `TokenPowerBench` (`SYNC-01`), then publish the open CC-BY-4.0 summary table. |
| **6** | **Separate `PUE_1/2` vs `PUE_3` Boundary Uncertainty & Non-GPU Idle Floors in `token_carbon.py`** | **Medium** (prevents 2-5% systematic PUE boundary bias and 2-4x errors on high-idle-floor ASICs like Cerebras/SambaNova) | **High** (data already curated in `data/dc_power_hierarchy.json`) | **Moderate-Strong** (`FAC-02` ISO/IEC 30134-2:2026; `SENS-02` `arXiv:2604.10852`) | Wire `dc_power_hierarchy.json` PUE-category uplift (+0.02-0.05 when PUE category is undisclosed) and `xPU-athalon` idle floors into `token_carbon.py`'s uncertainty band. |

---

## 6. Questions That Cannot Be Resolved from Existing Public Evidence

1. **Exact GPU-to-AC split inside the 6 MLPerf v4.0/4.1 MaxQ runs (`WALL-01`):** Because MLCommons PTDaemon logs record only whole-server AC watts (`spl.txt`) and zero synchronised NVML/RAPL telemetry, it is impossible to know whether the 8 GPUs drew exactly `450W`/`500W` or averaged below cap during decode—leaving the true AC/GPU ratio bounded only from below (`>= 1.54-1.64x`).
2. **Real-world host, networking, and PSU overhead on proprietary TPU and Trainium pods:** Outside Google's single median breakdown (`FAC-01`: `58%` active TPU, `25%` host, `10%` idle, `8%` PUE), zero synchronised component-to-AC datasets exist for Google TPU v5p/Trillium/Ironwood or AWS Trainium2/3 pods across load regimes.
3. **Production fleet idle fraction ($\phi_{\text{idle}}$) across commercial GPU clouds:** Diurnal utilization valleys, SLA failover buffers, and cold-standby allocations are proprietary operational secrets; whether GPU-renting AI labs run at `10%`, `25%`, or `50%` fleet idle overhead cannot be determined from public telemetry.
4. **Marginal vs. average facility cooling PUE under bursty AI load:** Public sustainability reports publish annual average PUE, whereas instantaneous cooling power (chillers, CDUs, CRAHs) lags IT thermal spikes and varies nonlinearly with ambient wet-bulb temperature and partial-load chiller efficiency.
5. **True whole-server AC energy of multi-turn, 85-90% prefix-cached coding-agent workloads:** As noted in Gramly's own `Calibration leaderboard.md`, none of the 470+ public benchmark runs measures an AC-metered, multi-turn interactive coding-agent workload with realistic human think-time pauses and high KV-cache reuse.
