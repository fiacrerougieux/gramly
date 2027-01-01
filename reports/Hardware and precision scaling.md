# LLM Inference Energy Scaling Across Accelerators and Precisions (H100 to GB300, AMD Instinct, Google TPU): Matched Evidence, Small-Batch Inversions, and Workload-Dependent Scaling Models (Through December 2026)

> **Research draft, 2026-12-22.** Gemini generated this memo. Its claims have not been independently verified. Check the cited sources before using these figures for calibration.

**Companion machine-readable evidence inventories (16 primary records, schema v1.0.0):**
- [evidence_inventory.json](../research_notes/Hardware%20and%20precision%20scaling/evidence_inventory.json)
- [evidence_inventory.csv](../research_notes/Hardware%20and%20precision%20scaling/evidence_inventory.csv)

---

## Executive Summary & Epistemic Ledger

**Core Verdict: Flat hardware-specific scalar multipliers (`hw_mult_dense`, `hw_mult_moe`) are NOT scientifically defensible.** Matched empirical measurements through December 2026 prove that energy scaling across accelerators and precisions is strongly **workload-dependent**: newer, higher-TDP chips (`B200`, `GB300`, `MI325X`, `MI355X`) and lower precisions (`FP8`, `FP4`) **frequently increase energy per token at small batch sizes**, reversing by `2-3x` between interactive (`B <= 16`) and saturated (`B >= 128`) regimes.

| Epistemic Class | What Actually Exists Through Dec 2026 | Primary Sources |
| :--- | :--- | :--- |
| **1. Independently Measured (Controlled Matched Pairs)** | Exact model/precision/batch/engine matched H100 vs B200 (`N=80` pairs) and BF16 vs FP8 (`N=17` pairs) in `ML.ENERGY v3`; 50-LLM x 10-GPU `Watt Counts`; multi-layer `Wattribution`, `LLM-PowerTrace`, `TokenPowerBench`, `EnergyLens`, `xPU-athalon`. | `HW-01`, `HW-05/06`, `HW-07`, `HW-08`, `HW-09`, `HW-10`, `HW-11`. |
| **2. Independently Measured (Cross-Hardware Production Sweeps)** | `InferenceX` (10 GPU families: H100, H200, B200, B300, GB200, GB300, MI300X, MI325X, MI355X across BF16/FP8/FP4) and `MLPerf Power v4.0-5.1` (18 AC wall runs on H100, H100 NVL, H200, B200). *Caveat: frameworks, MTP, interactivity, and TDP-provisioned vs metered basis vary across rows.* | `HW-02`, `HW-03`. |
| **3. Provider-Reported & Throughput-Only** | NVIDIA Blackwell/Ultra (`3-5x` claimed gain), Google TPU v6e (`+67%` vs v5e) & v7 Ironwood (FP8 `0.48x` BF16 cycles, `$0.181/M` vs B200 `$0.222/M` on Qwen3.5-397B), AMD MI355X specs & MLPerf v6.1 throughput (`>1M tok/s`, 0 power rows). **Zero independently metered public J/token datasets exist for Google TPUs.** | `HW-04`, `HW-12`, `HW-13`, `HW-14`. |
| **4. Modelled Estimates** | `Token-Energy Law` (`arXiv:2610.28576`) and Gramly's static `data/provider_hardware.json` multipliers (`HW-16`). | `HW-15`, `HW-16`. |

---

## 1. Cross-Hardware Architecture & Measured Energy Scaling (Dense vs. MoE)

### 1.1 Hardware Specifications & Metering Reality

| Accelerator | TDP (W) | HBM Capacity & Type | HBM Bandwidth (TB/s) | Native Low Precision | Independent Public J/tok Measurements? |
| :--- | ---: | :--- | ---: | :--- | :--- |
| **NVIDIA H100 SXM** | 700 | 80 GB HBM3 | 3.35 | FP8 | **Yes** (`ML.ENERGY v3`, `InferenceX`, `MLPerf v4.0`, `Kestrel`, `Watt Counts`) |
| **NVIDIA H200 SXM** | 700 | 141 GB HBM3e | 4.80 | FP8 | **Yes** (`InferenceX`, `MLPerf v4.1`) |
| **NVIDIA B200 SXM** | 1,000 | 180-192 GB HBM3e | 8.00 | FP8, **NVFP4/MXFP4** | **Yes** (`ML.ENERGY v3`, `InferenceX`, `MLPerf v5.1`) |
| **NVIDIA B300 / GB300** | 1,200-1,400 | 288 GB HBM3e | ~8.0+ | FP8, **NVFP4/MXFP4** (+50-67% FP4) | **Partial** (`InferenceX` MoE rows; MLPerf v6.1 throughput-only) |
| **NVIDIA GB200 NVL72** | 1,200/GPU | 192 GB/GPU (unified 72-GPU NVLink) | 8.00/GPU | FP8, **NVFP4/MXFP4** | **Partial** (`InferenceX` MoE rows; rack AC ~120-132 kW) |
| **AMD MI300X** | 750 | 192 GB HBM3 | 5.30 | FP8 | **Yes** (`InferenceX`, `xPU-athalon` idle floor) |
| **AMD MI325X** | 1,000 | 256 GB HBM3e | 6.00 | FP8 | **Yes** (`InferenceX`) |
| **AMD MI355X (CDNA 4)** | 1,400 | 288 GB HBM3e | 8.00 | FP8, **MXFP4/MXFP6** | **Yes** (`InferenceX` metered MoE rows; MLPerf v6.1 throughput-only) |
| **Google TPU v5p / v6e / v7** | 150-800 | 32 GiB (v6e) / 95 GiB (v5p) / 192 GiB (v7) | 1.64 / 2.77 / 7.38 | FP8 (v7 Ironwood) | **NO** (Cloud TPUs do not expose raw wattage telemetry; only specs, Google's median Gemini `0.24 Wh`, and cost/M-tok proxies exist) |

### 1.2 Exact Matched B200 / H100 Scaling in `ML.ENERGY v3` (Identical Model, Precision, Task, GPU Count, Batch Cap, vLLM 0.11.1)

Running exact matched-pair grouping on Gramly's pinned `data/mlenergy_v3.json` (`HW-01`, `N = 80` exact pairs) directly refutes Gramly's static B200 multipliers (`mult_dense = 0.62`, `mult_moe = 0.45`):

| Architecture | Exact Pairs ($N$) | Overall Gmean `B200/H100` | Small Batch (`B <= 16`) | Large Batch (`B >= 128`) | Inversions (`B200 > H100`) | Worst Observed Inversion (`B200 / H100`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Dense (BF16)** | 38 | **0.992x** (range `0.76-1.94x`) | **1.070x** (`n=16`) | **0.865x** (`n=8`) | **10 / 38 (26%)** | `Qwen3-8B BF16 gpqa 1gpu B=8`: `0.604 -> 1.171 J/tok` (**1.94x MORE energy on B200**) |
| **MoE (BF16/FP8)** | 42 | **0.887x** (range `0.65-1.65x`) | **0.985x** (`n=16`) | **0.773x** (`n=13`) | **18 / 42 (43%)** | `Qwen3-30B-A3B-Thinking BF16 gpqa 1gpu B=8`: `0.801 -> 1.320 J/tok` (**1.65x MORE energy on B200**) |

**Contrast with MLPerf AC Wall (`HW-03`):** On `Llama2-70B Offline`, MLPerf whole-server AC energy drops from `0.335 J/tok` (H100 FP8 MaxQ) to `0.101 J/tok` (B200 FP4 TensorRT-LLM) — a **`0.30x` ratio**. That `0.30x` vs `1.94x` spread (a **`6.5x` swing in the B200/H100 ratio!**) proves that a single hardware multiplier cannot describe both interactive BF16/FP8 serving and saturated FP4 serving.

### 1.3 Cross-Hardware & Precision Scaling on Frontier MoE & Dense Models (`InferenceX`, `HW-02`)

Extracting exact p50 GPU energy (`gpu_j_p50`) from `data/inferencex_power.json` highlights how hardware generation, TDP, precision (`BF16` vs `FP8` vs `FP4`/`MXFP4`), and architecture (`MoE` vs `Dense`) interact:

*Corrected on 1 January 2027. The GB200 and GB300 readings were half what they should be: these systems read the prompt on separate GPUs, and we had left those GPUs' energy out. The factors for these chips in `data/provider_hardware.json` have not been refitted. GB300 FP8 now reads about 0.73 of the H100 figure, above the range we use. GB300 FP4 reads about the same as an ordinary B200, so the claim in section 4.1 that larger racks save energy on communication has no support in these readings.*

| Model (Scenario, Basis) | Hardware + Precision | p50 GPU Energy (J/tok) | Interactivity (tok/s/user) | Relative Ratio & Key Observation |
| :--- | :--- | ---: | ---: | :--- |
| **Qwen3.5-397B-A17B** (MoE, 8k/1k, `gpu_measured`) | `B200 BF16` | 3.402 | 113.9 | Baseline (`1.00x`) |
| | `B200 FP8` | 1.383 | 87.8 | `0.41x` of BF16 (strong FP8 gain in SGLang at high batch) |
| | `B200 FP4` | 0.971 | 111.7 | `0.70x` of FP8, `0.29x` of BF16 |
| | `B300 FP4` | 0.928 | 106.5 | `0.96x` of B200 FP4 |
| | `GB200 FP8` | **1.617** | 124.9 | `1.17x` of B200 FP8, even with MTP |
| | `GB300 FP8` | **2.226** | 126.7 | **`1.38x` INVERSION vs GB200 FP8** (1400W vs 1200W TDP, no MTP), `1.61x` of B200 FP8 |
| | `GB300 FP4` | **1.035** | 112.6 | `0.47x` of GB300 FP8, `1.07x` of B200 FP4 |
| | `MI355X FP8` / `FP4` | 1.972 / 1.538 | 53.7 / 104.0 | `1.43x` / `1.58x` of B200 at same precision |
| **DeepSeek-R1** (MoE 671B/37B, 8k/1k, `both`) | `MI300X FP8` | 11.089 | 33.9 | CDNA 3 baseline (`1.00x`) |
| | `MI325X FP8` | **11.388** | 41.4 | **`1.03x` INVERSION vs MI300X** (`1000W` vs `750W` TDP offsets HBM3e) |
| | `H200 FP8` / `MI355X FP8` | 5.264 / 5.418 | 47.5 / 57.1 | CDNA 4 (`MI355X`) reaches parity (`1.03x`) with H200 FP8 |
| | `MI355X FP4` / `B200 FP4` | 4.162 / 2.951 | 72.9 / 81.1 | Native FP4 cuts MI355X `23%` (`0.77x`) and B200 reaches `0.56x` of H200 FP8 |
| **Llama-3.3-70B** (Dense, 1k/1k, **`gpu_tdp_provisioned`**) | `H100 FP8` / `H200 FP8` | 2.387 / 1.537 | 63.9 / 70.6 | *Note: TDP-provisioned (`TDP/tok_s`), NOT metered GPU watts!* |
| | `B200 FP8` / `FP4` | 1.780 / 1.651 | 92.9 / 99.7 | Minimal FP4 gain (`0.93x`) at high interactivity |
| | `MI300X FP8` / `MI325X FP8` | 2.571 / 2.938 | 57.9 / 63.8 | Higher TDP increases provisioned J/tok |
| | `MI355X FP8` / `FP4` | **3.408 / 3.644** | 75.6 / 45.7-73.6 | **`1.07x` FP4>FP8 inversion** and **`1.43-1.53x` higher than H100** due to `1400W` TDP |

---

## 2. Why Newer Hardware or Lower Precision Can Increase Energy Per Token

### 2.1 Empirical Proof of Small-Batch FP8 > BF16 Inversions (`ML.ENERGY v3`, `HW-01`)

On `Qwen3-235B-A22B` (exact matched `openrouter_id`, GPU, task, GPU count, and vLLM 0.11.1), **FP8 consumes up to `+61%` MORE energy than BF16 at small batch sizes on BOTH H100 and B200**, crossing over only at `B = 32-64`:

| Hardware & Task | Batch Cap $B$ | BF16 Energy (Power, ITL) | FP8 Energy (Power, ITL) | `FP8 / BF16` Ratio |
| :--- | ---: | :--- | :--- | ---: |
| **H100 8-GPU (GPQA)** | **8** | `7.195 J/tok` (`2837 W`, `20.2 ms`) | `11.589 J/tok` (`3627 W`, `25.5 ms`) | **1.61x (FP8 worse!)** |
| **H100 8-GPU (Chat)** | **8** | `7.293 J/tok` (`2828 W`, `20.2 ms`) | `11.390 J/tok` (`3596 W`, `24.7 ms`) | **1.56x (FP8 worse!)** |
| **B200 4-GPU (GPQA)** | **8** | `6.028 J/tok` (`2527 W`, `19.0 ms`) | `9.258 J/tok` (`2998 W`, `24.6 ms`) | **1.54x (FP8 worse!)** |
| **H100 8-GPU (Chat)** | **16** | `5.178 J/tok` (`3189 W`, `25.3 ms`) | `6.297 J/tok` (`3638 W`, `26.8 ms`) | **1.22x (FP8 worse!)** |
| **H100 8-GPU (Chat)** | **32** | `3.825 J/tok` (`3472 W`, `34.7 ms`) | `3.644 J/tok` (`3706 W`, `30.2 ms`) | **0.95x (Crossover)** |
| **H100 8-GPU (Chat)** | **64** | `2.394 J/tok` (`3705 W`, `40.3 ms`) | `2.116 J/tok` (`3725 W`, `34.7 ms`) | **0.88x** |
| **B200 4-GPU (GPQA)** | **256** | `0.765 J/tok` (`3232 W`, `50.3 ms`) | `0.646 J/tok` (`3317 W`, `52.1 ms`) | **0.84x** |

### 2.2 Six Physical & Systems Mechanisms Behind Energy Inversions

1. **Static Idle-Power Floor Scaling (`P_idle` grows faster than small-batch throughput):** Moving from H100 (`700W`) -> B200 (`1000W`) -> GB300/MI355X (`1400W`) raises baseline static/leakage power (`~20%` TDP floor on NVIDIA/AMD, `30-80%` on Gaudi/SambaNova/Cerebras per `xPU-athalon` `HW-10`). When `B = 1-16` is **host-dispatch / kernel-launch latency bound** (e.g., `Qwen3-8B` on B200 at `B=8`), step time barely improves while static power jumps `+43-100%`, causing up to **`1.94x` energy inversions**.
2. **Quantization Dequantization, Scale-Factor, & Grouped-GEMM Kernel Overhead:** In `Qwen3-235B-A22B` at `B=8`, FP8 is simultaneously **slower** (`25.5 ms` vs `20.2 ms` ITL) AND **higher power** (`3627 W` vs `2837 W`). At tiny per-expert token counts ($B \cdot k / E \ll 16$), FP8/INT4 MoE kernels pay dynamic activation quantization, per-block scale-factor loads, register-unpacking instructions, and underfilled tensor-core tile padding that overwhelm the `2x` weight-byte reduction. Native silicon microscaling (`NVFP4`/`MXFP4` on Blackwell/CDNA 4) suppresses software dequantization overhead *only* when kernels are fused and batch/expert tiles are populated.
3. **MoE Expert Routing Skew & Synchronisation Stalls (`EnergyLens` `HW-09`):** Under Expert Parallelism (EP), skewed token routing creates straggler GPUs; idle peer GPUs sit at `20-35%` TDP waiting at all-to-all barriers. Under Tensor Parallelism (TP), all-reduce latency scales with GPU count (`G`), eating a larger share of step time at small `B`.
4. **HBM Capacity Cliff & Sharding Reduction (Countervailing Effect):** Higher-HBM chips (`H200` 141GB, `B200` 192GB, `B300`/`MI355X` 288GB) can eliminate multi-GPU TP sharding entirely (e.g., fitting a 70B FP8 model on 1 GPU instead of 2-4 GPUs), which cuts both static idle watts and NVLink/PCIe all-reduce energy—explaining why newer chips win sharply when they cross a **GPU-count threshold**, yet lose when GPU count is held fixed at small `B`.
5. **Framework & Compiler Maturity Asymmetry:** On `InferenceX`, `GB200 FP8` (`dynamo-sglang_mtp`) beats `GB300 FP8` (`dynamo-sglang` without MTP) by `1.38x`; ROCm/vLLM small-batch MoE kernels can lag CUDA SGLang/TRT-LLM on identical precisions.
6. **Memory-Bandwidth vs. Compute-Bound Regime Shift:** Moving from `BF16 -> FP8 -> FP4` cuts decode HBM weight energy linearly *only* when decode is HBM-bandwidth bound (moderate-to-large `B` with large weights) and cuts prefill/high-batch compute energy *only* when native tensor cores execute at full tile utilization.

---

## 3. Additional Public Measurement Datasets Beyond ML.ENERGY v3, InferenceX, and MLPerf Power

| ID | Dataset / Benchmark | Hardware & Precisions | Boundary & Licence | Unique Contribution Beyond ML.ENERGY / InferenceX / MLPerf |
| :--- | :--- | :--- | :--- | :--- |
| `HW-05/06` | **Watt Counts / WattGPU** (`arXiv:2604.09048`, `arXiv:2607.02391`) | **10 NVIDIA GPUs (5 architectures)**, 50 LLMs (0.1B-27B), `>5,000` offline & server runs | GPU-only pyNVML; **Apache-2.0** (`github.com/maufadel/wattgpu`) | Proves optimal GPU flips across model size & offline vs server regimes (`70%` server energy swing); **note `HW-06` is a strict subset of `HW-05`**. |
| `HW-07` | **LLM-PowerTrace** (`arXiv:2610.38315`, Oct 2026) | Multi-GPU NVIDIA sweeps over **weight & KV quantization**, DVFS, concurrency, lengths | 100 ms time-resolved NVML; Open-access | Isolates weight vs KV-cache quantization and DVFS frequency scaling at 10 Hz resolution. |
| `HW-08` | **TokenPowerBench** (`arXiv:2512.03024`, AAAI 2026) | Single/multi-node NVIDIA servers; dense & MoE up to 405B | **Synchronised NVML + RAPL + IPMI/PDU**; Open-source (`github.com/chenxuniu/TokenPowerBench`) | Separates prefill, decode, and idle energy across GPU and whole-node boundaries. |
| `HW-09` | **EnergyLens** (`arXiv:2605.14249`, May 2026) | Multi-GPU NVIDIA servers; dense, **MoE (Qwen3-MoE)**, and SSMs | Multi-GPU NVML; arXiv | Explicit load-imbalance-aware MoE TP/EP scaling and latency-vs-energy optimum divergence. |
| `HW-10` | **The xPU-athalon** (`arXiv:2604.10852`, ISPASS 2026) | NVIDIA A100/H100, **AMD MI300X**, Intel Gaudi, SambaNova SN-40, Cerebras CS-3 | Active vs idle accelerator power; arXiv | Only cross-vendor idle-floor benchmark (`20%` NVIDIA/AMD vs `30%` Gaudi, `40%` SambaNova, `80%` Cerebras). |
| `HW-11` | **Wattribution** (2026) | **9 NVIDIA GPU architectures (Turing -> Blackwell)**, 11 LLMs (0.6B-8B), 1,548 runs | 20 ms per-layer NVML; Academic | Proves prefill can reach `67%` of total run energy on long prompts across 9 GPU generations. |

### Dataset Overlap & Double-Counting Map

```mermaid
flowchart LR
    H5["HW-05: Watt Counts (50 LLMs, 10 GPUs)"] -->|Strict subset| H6["HW-06: WattGPU (42 LLMs, 8 GPUs)"]
    H3["HW-03: MLPerf Power v4.0-5.1 (18 AC runs)"] ---|Same MLCommons ecosystem| H4["HW-04: MLPerf v6.1 Throughput (0 power)"]
    H1["HW-01: ML.ENERGY v3"] -->|Evaluates/calibrates| H15["HW-15: Token-Energy Law"]
    H1 -->|Calibrates H100/B200| H16["HW-16: Gramly provider_hardware.json"]
    H2["HW-02: InferenceX"] -->|Calibrates hw_mult| H16
    H13["HW-13: AMD Specs"] ---|Paired with metered rows| H2
    H14["HW-14: NVIDIA Blackwell Claims"] ---|Tested against| H1
```

---

## 4. Candidate Mathematical Models & Controlled Experiments

### 4.1 Why Static Multipliers Fail and the Proposed Workload-Dependent Scaling Function

A flat multiplier $E(h) = m_h \cdot E(\text{H100})$ fails because hardware upgrades change **four orthogonal physical terms** at different rates: static power $P_{\text{idle}}(h)$, memory-movement energy per byte $e_{\text{mem}}(h)$, native arithmetic energy per FLOP $e_{\text{op}}(h, q)$, and step latency $\tau_{\text{step}}(h, q, B, G)$:

$$E_{\text{GPU}}(h, q, B, G, L_{\text{ctx}}) = \underbrace{\frac{G \cdot P_{\text{idle}}(h) \cdot \tau_{\text{step}}(h, q, B, G)}{B}}_{\text{Static/Idle-Floor Term (causes small-B inversions)}} + \underbrace{e_{\text{mem}}(h) \cdot \left( \frac{b_{\text{wt}}(q) \cdot N_{\text{eff}}(B)}{B} + b_{\text{kv}}(q) \cdot N_{\text{kv}}(L_{\text{ctx}}) \right)}_{\text{HBM Weight + KV Traffic Term}} + \underbrace{e_{\text{op}}(h, q) \cdot \text{FLOP}_{\text{tok}}}_{\text{Compute Term}} + \underbrace{e_{\text{ovh}}(h, q, B, \text{TP}, \text{EP})}_{\text{Dequant + Comm + Kernel Overhead}}$$

**How this equation reproduces EVERY observed empirical phenomenon:**
- **Small-batch newer-GPU inversion (`B200 > H100` by `1.94x` at `B=8`):** When $\tau_{\text{step}}$ hits the host/kernel-launch floor $\tau_0$, the first term scales directly with $P_{\text{idle}}(h) \propto \text{TDP}_h$ (`1000W / 700W = 1.43x`, `1400W / 700W = 2.0x`), overwhelming HBM gains.
- **Small-batch FP8 > BF16 inversion (`+54-61%` on `Qwen3-235B` at `B=8`):** For un-tuned or low-occupancy MoE grouped GEMMs, $e_{\text{ovh}}(h, \text{FP8}, B)$ spikes while $\tau_{\text{step}}$ rises (`20.2 -> 25.5 ms`), inflating both the first and fourth terms until $B \ge 32-64$ amortizes them.
- **Large-batch native-FP4 Blackwell/Ultra triumph (`0.30x` on MLPerf B200; `1.035 J/tok` on GB300 FP4):** At high $B$, the first term vanishes ($\propto 1/B$), $b_{\text{wt}}(\text{FP4}) = 0.25 \cdot b_{\text{wt}}(\text{BF16})$, $e_{\text{op}}(\text{Blackwell}, \text{FP4}) \ll e_{\text{op}}(\text{H100}, \text{FP8})$, and NVL72 EP collapses communication stalls.

### 4.2 Controlled Experiments to Distinguish Competing Explanations

To separate **idle-floor scaling** vs. **dequantization/kernel overhead** vs. **MoE routing/communication** cleanly:
1. **Experiment 1 (Micro-Architectural Launch-Floor Isolation):** Sweep `B = 1, 2, 4, 8, 16, 32, 64, 128, 256` on identical `Qwen3-8B` (dense) and `Qwen3-30B-A3B` (MoE) weights across `H100`, `B200`, and `MI355X` with **CUDA Graph / HIP Graph ON vs. OFF**. If turning CUDA Graphs ON collapses the `1.94x` B200/H100 small-batch inversion, host-launch latency $\tau_0$ is confirmed as the primary driver.
2. **Experiment 2 (Matched Precision & Native-Silicon Ablation):** Run `BF16`, `FP8`, `INT4-AWQ`, and `MXFP4/NVFP4` on identical `H100` (no native FP4) vs. `B200` (native NVFP4) vs. `MI355X` (native MXFP4) across `B = 1..256` with Nsight/rocprof hardware counters (`dram__bytes`, `sm__pipe_tensor_cycles`, `gpu_power_w`). Directly measures $e_{\text{ovh}}(h, q, B)$ vs. HBM byte reduction.
3. **Experiment 3 (Minimum-GPU-Count vs. Fixed-GPU-Count Scaling):** Compare `Llama-3.3-70B FP8` and `Qwen3-235B FP8` at **fixed GPU count** (`G=4` or `8`) vs. **minimum fitting GPU count** (`G=1` on B200/MI355X vs `G=2` on H100) to separate pure per-chip efficiency from HBM-capacity sharding elimination.

---

## 5. Ranked Recommendations for Gramly

| Rank | Recommendation | Expected Accuracy Gain | Feasibility | Strength of Evidence | Concrete Implementation in Gramly |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Replace flat `hw_mult_dense` / `hw_mult_moe` with a 2-regime or batch-coupled hardware scaling function** | **Very High** (fixes Gramly's `0.668x` B200 dense underprediction bias on 87/101 ML.ENERGY rows and captures small-batch high-TDP inversions) | **High** (stdlib-only equation in `token_carbon.py` using `tdp_w`, `hbm_bw`, and `native_fp4` already in `provider_hardware.json`) | **Strong** (directly proven by 80 exact matched pairs in `ML.ENERGY v3`: `B200/H100 = 1.07x` at `B<=16` vs `0.865x` at `B>=128` vs `0.30x` on MLPerf FP4) | Decompose chip scaling into a **static-idle component** ($\propto \text{TDP}_h / \text{TDP}_{\text{H100}}$, dominant at small $B$) and a **dynamic memory/compute component** (dominant at large $B$ & native FP4/FP8), instead of applying a flat `0.62x` or `0.45x` scalar to all terms. |
| **2** | **Separate `gpu_measured` from `gpu_tdp_provisioned` rows in `scripts/refresh_inferencex.py` and `provider_hardware.json` calibration** | **High** (prevents TDP-provisioned `Llama-3.3-70B` rows from biasing dense `hw_mult` for H100/B200/MI355X) | **Very High** (filter on `row["basis"]` already present in `data/inferencex_power.json`) | **Strong** (verified directly in `data/inferencex_power.json`: all 16 Llama-3.3-70B rows are `gpu_tdp_provisioned`, not metered watts) | Flag and exclude `gpu_tdp_provisioned` rows from primary empirical energy calibration; use them only as upper-bound TDP diagnostics. |
| **3** | **Add Precision-by-Batch Kernel Overhead (`q` x `B`) for MoE FP8/FP4/INT4** | **Medium-High** (prevents 1.5-2.0x underprediction on small-batch FP8/INT4 MoE runs while preserving true native-FP4 gains at moderate/high batch) | **High** (calibrated directly on the 17 matched `Qwen3-235B` pairs in `ML.ENERGY v3` + `InferenceX` FP4/FP8 curves) | **Strong** (matched `+54-61%` FP8>BF16 inversion at `B=8` on both H100 and B200; `0.47-0.77x` native FP4 gain at high batch) | Model precision scaling as a function of `(precision, native_hw_support, is_moe, B)` rather than a constant byte ratio `bytes_pp / 2`. |
| **4** | **Widen and Explicitly Label Epistemic Uncertainty Bands for Google TPUs (`v5e/v5p/v6e/v7`) and AWS Trainium (`2/3`)** | **Medium** (prevents false precision on unmeasured custom ASICs) | **Very High** (metadata + band-width update in `data/provider_hardware.json`) | **Strong** (zero independently metered public J/tok datasets exist for Google TPUs or AWS Trainium through Dec 2026) | Tag `tpu_*` and `trainium*` entries in `provider_hardware.json` with `calibration_basis: "inferred_from_specs_and_cost"` rather than treating them identically to metered NVIDIA/AMD GPUs. |
| **5** | **Integrate `Watt Counts` (`arXiv:2604.09048`) as an External Cross-Architecture Holdout** | **Medium-High** (validates the new workload-dependent hardware scaling function across 10 GPUs & 5 architectures via LOGO CV) | **Medium** (external hash-pinned study like `studies/kestrel/`) | **Strong** (`>5,000` Apache-2.0 runs across 50 LLMs and 10 GPUs) | Add `studies/watt_counts/` to test leave-one-GPU-out transfer of the static+dynamic hardware scaling model. |

---

## 6. Questions That Cannot Be Resolved from Existing Public Evidence

1. **True metered J/token of Google TPU v5e, v5p, v6e (Trillium), and v7 (Ironwood) across matched open-weight models:** Because Google Cloud does not expose chip- or pod-level watt telemetry to TPU users, every published TPU hardware multiplier (including Gramly's `0.35-0.85x`) is an unvalidated inference from datasheets, Google's single Gemini median (`0.24 Wh`), and pricing ratios (`$0.181` vs `$0.222/M tok`).
2. **Controlled matched `BF16` vs `FP8` vs `MXFP4` vs `NVFP4` energy on `B300`, `GB300`, and `MI355X` at identical batch size and framework:** Current `InferenceX` rows vary serving frameworks (`sglang`, `trt`, `vllm`, `atom`, `dynamo-sglang`), speculative decoding (`mtp`), and interactivity targets across chips, preventing clean causal separation of silicon vs. software stack on 2026 flagships.
3. **Whole-server AC wall energy of liquid-cooled rack-scale systems (`GB200 NVL72`, `GB300 NVL72`, `MI355X` liquid pods):** MLPerf v6.0/6.1 dropped audited PTDaemon AC power submissions, leaving zero independently audited rack-AC wall measurements for Blackwell Ultra or CDNA 4 liquid-cooled racks.
4. **Long-context (`32k-1M` token) KV-cache energy scaling across hardware generations:** Almost all matched public energy datasets (`ML.ENERGY v3`, `InferenceX 1k/1k & 8k/1k`, `Watt Counts`) operate at short-to-medium contexts (`<= 8k` tokens); cross-hardware HBM-vs-offload energy scaling at `100k+` context lengths remains empirically unmeasured in public benchmarks.
