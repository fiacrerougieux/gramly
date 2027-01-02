# Non-GPU AI Inference Accelerators: Power and Energy per Token

*Research synthesis for `grams-per-token` (checked 2026-12-08). Covers **Groq (LPU v1 / Groq 3 LPX)**, **Cerebras (CS-3 / WSE-3)**, **SambaNova (SN40L / SN50 RDU)**, and **Tenstorrent (Wormhole / Blackhole Galaxy)** compared against audited NVIDIA H100 and B200 GPU baselines.*

> **Note on provenance:** Unlike NVIDIA H100/H200/B200 and AMD MI300X/MI355X (which have audited MLPerf Power, ML.ENERGY v3, and SemiAnalysis InferenceX batched power sweeps), **none of the four custom silicon vendors below has published audited, whole-node wall-power vs. aggregate-throughput curves across batch sizes**. This report derives physics-bounded `J/token` ranges from peer-reviewed power measurements (`arXiv:2604.10852`, `arXiv:2405.07518`), vendor hardware power specs, SemiAnalysis cluster models, and Tenstorrent's open-source `tt-metal` batch-32 benchmarks, and documents the resulting vendor-specific Tier-5 proxy bands in [`data/provider_hardware.json`](../data/provider_hardware.json).

---

## 1. Executive Summary: Why High `tok/s/user` Does Not Imply Low `J/token`

Every vendor blog claiming SRAM or dataflow silicon uses "10x less energy per token" compares its peak low-batch speed against an **unbatched (`B = 1`) GPU**. In production cloud APIs, energy per output token is governed by full cluster power divided by **aggregate** throughput across all concurrent users:

```text
J/token = Full Cluster IT Power (W) / Aggregate Throughput (tok/s across all concurrent users)
```

Three structural effects dominate non-GPU inference energy:

1. **Multi-chip SRAM sprawl:** On-chip SRAM eliminates off-chip HBM energy per weight read, but SRAM density is ~300-500x lower per chip than HBM. Holding a 70B+ model in SRAM forces weights across hundreds of chips (Groq LPU v1: ~576 chips / ~230 kW) or multiple wafer-scale chassis (Cerebras CS-3: 2-4 wafers / 46-92 kW), multiplying fixed cluster power.
2. **High idle power floors (`arXiv:2604.10852`):** In *The xPU-athalon: Quantifying the Competition of AI Acceleration* (Golden, Wu, Wei, Brooks; Harvard & Meta, ISPASS 2026), power traces showed that Cerebras, SambaNova and Gaudi idle at a share of TDP **10 to 60 percentage points higher** than NVIDIA/AMD GPUs:
   - **Cerebras CS-3:** idles at **~80% of peak TDP** (~18-20 kW continuously), vs. ~20% on H100/MI300X.
   - **SambaNova SN30 (the generation before SN40L):** idles at **~40% of TDP** and draws **~75% of TDP during decode** (vs. 50-60% on H100).
   - **Intel Gaudi (first generation):** idles at **~30% of TDP**.
   - **Tenstorrent Blackhole p150:** idles at **75 W / 300 W (25% TDP)**, much closer to GPU power gating.
3. **Low-batch interactivity vs. high-batch throughput:** Pure-SRAM and dataflow engines excel at **`B = 1` latency** (`arXiv:2604.10852` Fig. 7 measured Llama 3.1 8B low-batch latency at `22.9%` of H100 on Cerebras CS-3, `30.0%` on Groq, and `48.6%` on SambaNova SN-40). However, production GPU APIs batch 16-256 concurrent users (`B = 64` single-node, or `B = 4096` in large-EP MoE fleets), amortizing HBM weight reads by 16-64x.

**Result:** Against a well-batched H100 (`B = 64`) or B200 baseline, **none of the four has public evidence of beating batched GPUs by more than ~1.5-2x on `J/token`**, while at their typical low-batch, interactivity-first cloud operating points, **real-world `J/token` ranges from ~1.4x to 20x+ above batched H100**.

---

## 2. Master Quantitative Comparison

GPU baselines below are computed directly from `token_carbon.py` at 500 uncached input / 500 output tokens, IT + 11% idle overhead (`PUE = 1.0`), `single_node` (`B = 64`) unless noted.

| Hardware | Cluster IT Power | Idle Power (% TDP) | Model & Config | Aggregate Throughput | Implied IT J/token | Ratio vs. Batched H100 (`B=64`) | Evidence Basis |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM** (ref) | ~9.8 kW / 8-GPU node | ~20% | Llama 3.1 8B FP16 (`B=64`) | ~61,000 tok/s | **0.16** `[0.09-0.43]` | `1.00x` | ML.ENERGY v3 calibrated |
| **NVIDIA H100 SXM** (ref) | ~9.8 kW / 8-GPU node | ~20% | Llama 3.3 70B FP8 (`B=64`) | ~9,300 tok/s | **1.05** `[0.67-2.31]` | `1.00x` | ML.ENERGY v3 calibrated |
| **NVIDIA B200** (ref) | ~11.2 kW / 8-GPU node | ~20% | Llama 3.3 70B FP8 (`B=64`) | ~17,200 tok/s | **0.65** `[0.38-1.47]` | `0.62x` | ML.ENERGY v3 / InferenceX |
| **NVIDIA H100 / B200** (ref) | 8-GPU / large-EP | ~20% | DeepSeek-R1 671B FP8 | `B=64` / `B=4096` | **9.28 / 4.18** (`1.24 / 0.56` EP) | `1.00x` | InferenceX / DeepSeek EP144 |
| **Groq LPU v1 (14nm)** | **~230 kW** (576 chips, 8 racks, 144 CPUs) | High (deterministic clock) | Llama 70B (`B=1` -> `B=32` ceiling) | ~300 (`B=1`) to ~9,600 (`B=32` ceil) | **~767** (`B=1`) -> **~24** (`B=32`) | **~23x+** (`B=32`) | SemiAnalysis cluster model; no Groq rack kW |
| **Groq 3 LPX (4nm, 2026)** | Undisclosed (256 LPUs, 128 GB SRAM) | Undisclosed | Disaggregated decode w/ Vera Rubin | Up to 3,431 tok/s/u (reasoning) | **Unverifiable** (no kW published) | Unknown | NVIDIA GTC 2026 marketing only |
| **Cerebras CS-3 (WSE-3)** | **~23 kW**/sys (15 kW wafer; 8-node 240 kW) | **~80% TDP** (~18-20 kW) | Llama 3.1 8B (1 wafer, `B=1` -> `B=32` ceil) | 1,800 (`B=1`) -> ~57.6k (`B=32` ceil) | **12.8** (`B=1`) -> **~0.40** (`B=32`) | **~2.5x-80x** (vs 8B H100 `0.16 J`) | Vendor kW + `arXiv:2604.10852` idle |
| **Cerebras CS-3 (WSE-3)** | **46-92 kW** (2-4 wafers) or 23 kW (MemoryX) | **~80% TDP** | Llama 3.1/3.3 70B (`B=1` -> `B=32` ceil) | 450-2,100 (`B=1`) | **11-51** (1 wafer `B=1`); **~1.4-44** (4 wafers) | **~1.3x-42x** | Vendor spec; no batch-kW curve |
| **SambaNova SN40L (5nm)** | **~10 kW** avg (7-14.5 kW, 16 RDUs, air) | **~40% TDP** (~75% decode), read on SN30 | Llama 3.1 70B BF16 (`B=1` -> batched est.) | ~500 (`B=1`) -> ~5k-10k (est.) | **~20** (`B=1`) -> **~1.0-2.0** (batched) | **~0.9x-19x** | Vendor rack kW + `arXiv:2405.07518`, `2604.10852` |
| **SambaNova SN40L (5nm)** | **~10 kW** avg (16 RDUs, 1 TB HBM + 24 TB DDR) | **~40% TDP** | DeepSeek-R1 671B (`B=1` -> batched est.) | ~200-250 (`B=1`) -> ~3k-6k (est.) | **~40-50** (`B=1`) -> **~1.7-3.3** (batched) | **~0.2x-5x** vs `B=64` H100 (`9.28 J`) | Vendor rack kW; aggregate batch unverified |
| **Tenstorrent Wormhole Galaxy** | **6-10 kW** avg (~8 kW mid, 12 kW peak, 32 WH) | Low-moderate | Llama 3.3 70B (`TP=32`, **`B=32`**) | **2,268.8 tok/s** (`72.5 tok/s/u`) | **3.53** `[2.64-4.41]` | **~3.4x** H100 FP8 / `2.4x` FP16 | **Open `tt-metal` + official 6U spec** |
| **Tenstorrent Blackhole Galaxy** | **8-10 kW** avg (12 kW peak, 32 BH, 1 TB GDDR6) | **~25% TDP** (p150: 75/300 W) | Llama 70B (**`B=32`**) | **4,000-5,000 tok/s** (`125-150 tok/s/u`) | **2.00** `[1.60-3.00]` | **~1.9x** H100 FP8 / `3.1x` B200 | Vendor batch-32 + official 6U spec |
| **Tenstorrent BH Supercluster** | **128-160 kW** avg (16x Galaxy, 512 BH chips) | ~25% TDP | DeepSeek-R1 671B Blitz (`B=32`, 100k ctx) | **11,200+ tok/s** (`350+ tok/s/u`) | **12.9** `[11.4-17.1]` | **~1.4x** H100 `B=64` / `~10x` EP | Vendor Blitz spec (latency-optimized) |

---

## 3. Per-Vendor Technical Breakdown

### 3.1 Groq (LPU v1 14nm -> NVIDIA Groq 3 LPX 4nm)
- **Silicon & Power:**
  - **LPU v1 (14nm):** 230 MB on-chip SRAM, zero external HBM/DRAM. Individual GroqCard PCIe cards carry a **~275 W TDP** (185 W typical, up to 375 W peak spec). An 8-chip 4U GroqNode draws **~3.2 kW** (~400 W/chip including host CPU and chassis).
  - **Multi-Rack Footprint:** Holding Llama 70B (FP8 weights ~70 GB + KV cache) in 230 MB/chip SRAM required **~576 chips** (8 racks x 9 servers x 8 chips + 144 host CPUs + 144 TB system RAM), estimated at **~230 kW** total IT power by SemiAnalysis (*Groq Inference Tokenomics: Speed, But At What Cost?*, Feb 2024).
  - **NVIDIA Groq 3 LPX (4nm, 2026):** Following NVIDIA's licensing deal with Groq, NVIDIA introduced the liquid-cooled **Groq 3 LPX** rack (256 LPUs x 500 MB SRAM = **128 GB SRAM/rack**, 40 PB/s SRAM bandwidth, 315 PFLOPS FP8), intended as a disaggregated decode co-processor alongside Vera Rubin GPUs. NVIDIA did not publish an itemized rack kW or per-LPU TDP figure at GTC 2026 (quoting only a combined Rubin + LPX "up to 35x throughput/MW" claim).
- **Energy Assessment:**
  - Frequently repeated blog estimates of "1-3 J/token" ignore the multi-rack chip count required to hold 70B+ models. At 230 kW, a 576-chip LPU v1 cluster at `B = 1` (~300 tok/s) burns ~767 J/tok; even at an aggressive `B = 32` concurrency ceiling (~9,600 aggregate tok/s), `230,000 / 9,600 = 24.0 J/tok` (~23x batched H100 FP8). Breaking even with H100 FP8 (`1.05 J/tok`) would require ~220,000 aggregate tok/s, incompatible with 230 MB/chip SRAM KV limits.
  - On small models (8B) at low batch, far fewer chips are needed (`arXiv:2604.10852` measured 30.0% of H100 latency on Llama 3.1 8B), and 4nm Groq 3 LPX halves chip count per GB of SRAM.
- **Model Band (`data/provider_hardware.json`):** **`[0.80, 2.50, 10.00]x H100`** (`lo` covers small models / future 4nm Groq 3 LPX at high utilization; `mid` reflects multi-chip SRAM power overhead; `hi` captures 14nm LPU v1 multi-rack sprawl on 70B+ models at low-to-moderate batch).

### 3.2 Cerebras (CS-3 / WSE-3, 5nm)
- **Silicon & Power:**
  - **WSE-3 Wafer:** 5nm monolithic wafer with 4 trillion transistors, 900,000 AI cores, **44 GB on-chip SRAM** (21 PB/s internal bandwidth), drawing **~15 kW** on the wafer alone.
  - **CS-3 System:** 15U water-cooled chassis rated at **~23 kW typical** (23-25 kW active; 12 x 3.3 kW = 39.6 kW N+1 redundant PSU shelf). An 8-node CS-3 inference cluster draws **~240 kW** (~30 kW/node including MemoryX/SwarmX/networking).
  - **Idle Power Floor:** `arXiv:2604.10852` measured CS-3 idling at **~80% of peak power (~18-20 kW)**, compared to ~20% for NVIDIA H100 / AMD MI300X. Under-utilized wafers pay an immediate energy penalty.
- **Energy Assessment:**
  - **Llama 3.1 8B** fits on a single WSE-3 (16 GB FP16 < 44 GB SRAM): at `B = 1` (~1,800 tok/s), `23,000 / 1,800 = 12.8 J/tok`. Even an idealized `B = 32` ceiling with zero per-user slowdown (~57,600 tok/s) gives `~0.40 J/tok` — still 2.5x batched H100 8B (`0.16 J/tok`) and 4x B200 (`0.10 J/tok`).
  - **Llama 3.1/3.3 70B** exceeds 44 GB SRAM and shards across 2-4 CS-3 wafers (46-92 kW) or streams from MemoryX. Launch speed (450 tok/s) to speculative-decoded peak (2,100 tok/s) yields **11-51 J/tok** at `B = 1` on one chassis (or **44 J/tok** across 4 wafers at 92 kW), approaching ~1.4-2.7 J/tok only if batched to `B = 16-32` at near-100% utilization.
  - **Strengths:** Best measured low-batch latency (`22.9%` of H100 on Llama 8B in `arXiv:2604.10852`) and lowest inter-core communication energy (all on-wafer).
- **Model Band (`data/provider_hardware.json`):** **`[0.90, 2.50, 8.00]x H100`** (`lo` covers near-100% utilized batched/disaggregated decode; `mid` reflects 23 kW/wafer + 80% idle floor at moderate concurrency; `hi` captures low-batch interactive serving or partial utilization).

### 3.3 SambaNova (SN40L 5nm & SN50 2026)
- **Silicon & Power:**
  - **SN40L RDU (TSMC 5nm CoWoS):** **500 W TDP per socket** (`arXiv:2405.07518`), with a 3-tier memory hierarchy: 520 MiB on-chip SRAM + **64 GB HBM** + up to **1.5 TB DDR** per socket.
  - **SambaRack SN40L-16:** 16-socket **air-cooled** rack drawing **~10 kW typical** (7-14.5 kW range; ~625 W/socket system-level including host CPUs, 1 TB HBM, and 24 TB DDR).
  - **Idle & Decode Power (`arXiv:2604.10852`):** No reading for SN40L. The older SN30 idles at **~40% of TDP** and draws **~75% of TDP during decode** (higher relative decode draw than H100's 50-60%, but half Cerebras's idle fraction).
  - **SN50 (announced early 2026):** 16-socket air-cooled rack averages **~20 kW**, targeting ~895 tok/s/u on Llama 3.3 70B.
- **Energy Assessment:**
  - **Best weight capacity per kW of the four:** One **10 kW** SN40L-16 rack holds **1 TB HBM + 24 TB DDR**, fitting Llama 70B BF16, Llama 405B BF16, and full non-distilled DeepSeek-R1 671B without multi-rack SRAM sprawl.
  - At `B = 1`, `10 kW` gives **~20 J/tok** on Llama 70B (~500 tok/s), **~83 J/tok** on Llama 405B (~120 tok/s), and **~44 J/tok** on DeepSeek-R1 (~225 tok/s). If SambaCloud sustains `B = 16-32` concurrency (~5k-10k tok/s on 70B; ~3k-6k tok/s on R1), energy drops to **~1.0-2.0 J/tok (70B)** and **~1.7-3.3 J/tok (R1)** — competitive with single-node H100/B200. Because SambaNova has not published audited batch-vs-power tables, actual production placement between those regimes remains uncertain.
- **Model Band (`data/provider_hardware.json`):** **`[0.60, 1.40, 5.00]x H100`** (`lo` reflects a well-batched 10 kW rack hosting large models in HBM; `mid` accounts for moderate batching plus 40% idle / 75% decode TDP; `hi` covers low-batch interactive serving).

### 3.4 Tenstorrent (Wormhole & Blackhole Galaxy)
- **Silicon & Power (highest public transparency of the four):**
  - **PCIe cards:** Wormhole **n150** (1 ASIC, 12 GB GDDR6) = **160 W TDP**; **n300** (2 ASICs, 24 GB GDDR6) = **300 W TDP**; **Blackhole p150** (1 ASIC, 32 GB GDDR6, 180 MB SRAM, 512 GB/s) = **300 W TDP, 75 W idle (25% TDP)**.
  - **Galaxy 6U Air-Cooled Server (32 ASICs + 1x 280 W AMD EPYC host, 4x 4 kW 3+1 PSUs):** **8-10 kW average** (Wormhole Galaxy also cited at **6-8 kW**), **12 kW peak** (14.5 kW configurable ceiling). Blackhole Galaxy provides 6.2 GB total SRAM + 1 TB GDDR6 (16 TB/s) + direct 400GbE mesh without external switches. Cirrascale Cloud deployed Galaxy Blackhole nodes in San Diego in May 2026.
- **Energy Assessment (only vendor with open batch-32 benchmarks):**
  - **Wormhole Galaxy — Llama 3.3 70B (`TP=32, B=32`, open `tenstorrent/tt-metal`):** `2,268.8 tok/s` total (`72.5 tok/s/u`, 53 ms TTFT) at `~8 kW` (6-10 kW) -> **3.53 J/tok** (`2.64-4.41 J/tok`) = **~3.4x H100 FP8 / ~2.4x H100 FP16**.
  - **Blackhole Galaxy — Llama 70B (`B=32`):** `4,000-5,000 tok/s` (`125-150 tok/s/u`) at `~9 kW` (8-12 kW) -> **2.00 J/tok** (`1.60-3.00 J/tok`) = **~1.9x H100 FP8 / ~3.1x B200 FP8**.
  - **16x Blackhole Galaxy Supercluster — DeepSeek-R1-0528 671B Blitz Mode (`B=32`, 100k context):** 512 chips (`128-160 kW` avg) at `11,200+ tok/s` (`350+ tok/s/u`) -> **12.9 J/tok** (`11.4-17.1 J/tok`), trading 16 servers of power for sub-4s TTFT and 350+ tok/s/u at 100k context.
  - Independent EPCC (University of Edinburgh) measurements on Wormhole n300 confirm favorable energy-to-solution vs. x86 CPUs on HPC kernels, though single-card LLM decode is limited by 512 GB/s GDDR6 bandwidth (vs. 3,350 GB/s HBM3 on H100).
- **Model Band (`data/provider_hardware.json`):** **`[1.20, 2.00, 3.80]x H100`** (tightest of the four because batch-32 aggregate throughput and 6U server power are both publicly documented; spans Blackhole Galaxy `~1.5-2.9x` to Wormhole Galaxy `~3.4x` H100 FP8).

---

## 4. What Disclosure Is Needed to Upgrade These from Tier 5 to Tier 1

To replace the Tier-5 proxy bands in `token_carbon.py` with empirical Tier-1/Tier-2 curves (matching NVIDIA/AMD coverage), each vendor or an independent benchmark body (MLCommons MLPerf Power, ML.ENERGY, or InferenceX) needs to publish **three numbers together for the same run**:

1. **Whole-system AC/IT wall power (W)** for the exact cluster size holding the model (including host CPUs, memory drawers, networking, and idle baseline between requests).
2. **Aggregate output throughput (`tok/s` across all concurrent requests)** alongside **concurrency / batch size (`B`)** and **prompt/output lengths** (e.g., `1k/1k` and `8k/1k`).
3. **Model precision** (`FP16`, `FP8`, `BFP8`, `BF4/FP4`) and whether **speculative decoding** or **disaggregated GPU prefill** was used (and if so, the prefill GPU cluster's power share).

---

## 5. Sources

1. Golden, A., Wu, C.-J., Wei, G.-Y., & Brooks, D. (2026). *The xPU-athalon: Quantifying the Competition of AI Acceleration*. ISPASS 2026 (`arXiv:2604.10852`).
2. Prabhakar, R. et al. (2024). *SambaNova SN40L: Scaling the AI Memory Wall with Dataflow and Composition of Experts*. (`arXiv:2405.07518`).
3. Patel, D., & Nishball, D. (2024). *Groq Inference Tokenomics: Speed, But At What Cost?* SemiAnalysis.
4. *Evaluating Inference Compute for Generative AI: A Framework for Enterprise Workloads* (Oct 2026, `arXiv:2610.07094`).
5. Tenstorrent `tt-metal` open-source benchmark matrices (`github.com/tenstorrent/tt-metal`) and Tenstorrent Galaxy Wormhole/Blackhole 6U Server hardware documentation (`tenstorrent.com/hardware/galaxy`).
6. Cirrascale Cloud Services / Tenstorrent Galaxy Blackhole deployment announcement (May 2026, BusinessWire).
7. Cerebras CS-3 / WSE-3 system specifications (`cerebras.ai/systems`) and inference release benchmarks.
8. SambaNova SN40L / SN50 SambaRack power & throughput disclosures (`sambanova.ai`).
9. NVIDIA GTC 2026 Vera Rubin + Groq 3 LPX rack architecture announcements (`nvidia.com`).
