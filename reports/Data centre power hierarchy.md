# Hierarchical Structure and Power Flow of Modern AI Data Centres

> **Research draft, 2026-12-20.** Gemini generated this memo. Its claims have not been independently verified. Treat the watt budgets as illustrative scenarios. See the [current hierarchy](../data/dc_power_hierarchy.json) for the implemented assumptions.

*Deep-research architectural reference for `grams-per-token` (Gramly). Maps the physical, spatial, electrical, thermal, and silicon hierarchy of AI inference infrastructure from the utility grid down to individual transistors, quantifies where power is drawn and lost at every layer, reconciles the hierarchy against Gramly's current accounting model, and defines a schema for interactive visual power maps.*

> [!IMPORTANT]
> **Key structural finding:** Out of **1,000 W** drawn at the utility meter of a typical air-cooled 8-GPU colocation cluster (`DGX H100`, PUE 1.25), only **~377 W (~38%)** reaches the GPU silicon packages, and roughly **~170 W (~17%)** powers the Tensor Core and Streaming Multiprocessor compute logic itself. Moving to a direct-liquid-cooled, rack-scale AI factory (`GB200 NVL72`, PUE 1.12) lifts active silicon share to **~481 W (~48%)** before architectural FLOP/W gains. Over half of all electricity entering an AI data centre is spent on cooling, power conversion, networking, host orchestration, and moving bits across copper, optics, and memory rather than doing arithmetic.

---

## 1. The 8-Tier Physical and Spatial Hierarchy

An AI data centre is a nested physical tree spanning **nine orders of magnitude in power** (from `~100 MW` at a hyperscale campus substation down to `~0.2 pJ` per FP8 multiply-accumulate inside a 4nm transistor) and **eight distinct engineering layers**:

```mermaid
flowchart TD
    L0["L0: Utility Grid & Generation (115-500 kV AC / BTM Gas)"]
    L1["L1: Campus & Substation (10-300+ MW, MV 13.8-34.5 kV)"]
    L2["L2: Building Facility Plant (Electrical UPS/PDU + Cooling Chillers/CDUs)"]
    L3["L3: Data Hall / AI Cluster / Scalable Unit (1-10 MW, Leaf/Spine Fabric & Storage)"]
    L4["L4: Rack / Cabinet (40 kW Air H100 -> 120-132 kW Liquid GB200 NVL72)"]
    L5["L5: Server Node / Compute Tray (5.4 kW 1U Tray or 10.2 kW 8U/10U Node)"]
    L6["L6: Accelerator Module / Package (700-1,400 W GPU/TPU + VRM + HBM Stacks)"]
    L7["L7: Silicon Die & Subsystems (Tensor Cores, On-Die SRAM, HBM PHYs, SerDes)"]

    L0 --> L1
    L1 --> L2
    L2 --> L3
    L3 --> L4
    L4 --> L5
    L5 --> L6
    L6 --> L7
```

### Summary of All Eight Layers

| Tier | Physical Unit | Typical Power Scale | Primary Components | Dominant Power Role |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | **Grid & Generation** | 100 MW - GW | Utility transmission (115-500 kV), regional generation mix, or behind-the-meter (BTM) gas turbines / batteries | Determines carbon intensity (`gCO2e/kWh`); T&D losses (~4-8% upstream, excluded from facility PUE) |
| **L1** | **Campus & Substation** | 10 MW - 300+ MW | Main HV/MV step-down transformers (to 13.8-34.5 kV), MV switchgear, backup diesel/gas gensets | Voltage transformation (0.5-1.5% loss) and campus distribution (0.2-1.0% loss) |
| **L2** | **Facility Mechanical & Electrical Plant** | 5 MW - 100 MW / hall | Unit substations (to 480V/415V), MW-scale UPS, main switchboards, chillers, cooling towers, pumps, CRAHs, in-row CDUs, lighting/BMS | **PUE overhead** (10-35% of total utility draw): removes 100% of IT + electrical waste heat |
| **L3** | **Data Hall / Cluster / Scalable Unit (SU)** | 1.2 MW - 20 MW | Compute rack rows, scale-out Leaf/Spine/Super-Spine switches (InfiniBand NDR/XDR, Ethernet, or Google OCS), 800G OSFP optics, parallel checkpoint storage, UFM/Slurm/Mission Control management racks | East-west collective communication fabric (~5-10% of IT load) + fleet standby/failover headroom (~10% temporal overhead) |
| **L4** | **Rack / Cabinet (42U-52U)** | 30-45 kW (air) / 120-132 kW (liquid) | Rack PDU or ORv3 centralized power shelves (48-54V DC busbar), battery backup units (BBUs), coolant manifolds, in-rack NVLink switch trays (9x in NVL72), top-of-rack (ToR) management switches | Rack-level AC-to-DC rectification (3-5% in ORv3), intra-rack scale-up switching (~9-10% in NVL72), manifold plumbing |
| **L5** | **Server Node / Compute Tray** | 5.4 kW (GB200 1U) / 10.2 kW (DGX H100) | Host CPUs (2x Xeon/EPYC or 2x Grace), system DRAM (DDR5/LPDDR5X), PCIe switches, ConnectX-7/8 or BlueField-3 NICs, NVMe drives, BMC, internal fans (air) or cold-plate loops (liquid), server PSUs (air) | Tokenization, KV-cache & batch orchestration, I/O, chassis airflow (5-10% of node in air-cooled), and node-level PSU losses (8-12% in air-cooled) |
| **L6** | **Accelerator Module (GPU / TPU / XPU)** | 450 W - 1,400 W / chip | Multi-stage intermediate & Point-of-Load (PoL) VRMs / Vertical Power Delivery (48V -> 12V -> ~0.8V at 1,000-1,500 A), PCB/substrate, 2.5D CoWoS interposer, compute die(s), 6-8 HBM3/3e stacks | **VRM & PDN delivery losses burn ~12-18% of module input power** before electrons reach transistors |
| **L7** | **Silicon Die & Microarchitecture** | 300 W - 1,000 W active silicon | Streaming Multiprocessors (SMs) / Tensor Cores, register files & L1/L2/TMEM SRAM, HBM memory controllers & PHYs, NVLink/ICI SerDes, static transistor leakage | Actual arithmetic + data movement. Compute vs. HBM share shifts sharply between prefill (compute-bound) and decode (memory-bound) |

---

## 2. Electrical Conversion Cascade & Metering Boundaries (ISO/IEC 30134-2)

Electricity undergoes **six to seven physical voltage conversions** between the utility transmission line and a GPU transistor operating at `~0.8 V`. Every stage sheds heat that the cooling plant must also remove (compounding electrical losses by the cooling multiplier).

Crucially, **where you place the meter changes the number you get**. ISO/IEC 30134-2 defines three PUE measurement categories (`PUE_1`, `PUE_2`, `PUE_3`), while software telemetry (`nvidia-smi` / NVML) sits even deeper inside the server:

```mermaid
flowchart TD
    GRID["Utility Grid (115-500 kV AC)"] --> PT_A["POINT A: Utility Meter (Total Facility Energy E_DC)"]
    PT_A --> TX1["Substation & MV Switchgear (-0.7% to -2.5%)"]
    TX1 --> SPLIT{"Main Facility Split"}

    SPLIT --> COOL["Cooling Plant: Chillers, Towers, CRAHs, Pumps, CDUs (6% to 25% of facility)"]
    SPLIT --> MISC["Building Misc: Lighting, Security, BMS (0.7% to 2%)"]
    SPLIT --> UPS["UPS System: Double-Conv (-3 to -6%) or Eco-Mode (-0.5 to -1.5%)"]

    UPS --> PT_B["POINT B: PUE Category 1 Boundary (UPS Output)"]
    PT_B --> PDU["Floor PDU / Step-Down Transformer (-1.5% to -3.0%; bypassed in 415V direct)"]
    PDU --> PT_C["POINT C: PUE Category 2 Boundary (PDU Output)"]
    PT_C --> RPDU["Rack PDU / Busway / Whips (-0.5% to -1.0%)"]
    RPDU --> PT_D["POINT D: PUE Category 3 Boundary (IT Input / Wall Plug)"]

    PT_D --> NET["Cluster Network & Storage: Leaf/Spine Switches, 800G Optics, Mgmt"]
    PT_D --> PSU["Rack Power Shelf ORv3 (-3 to -5%) or Server PSU (-8 to -12%)"]
    PSU --> BUS["DC Distribution: 48-54V Busbar (-1 to -2%) or 12V Chassis Rail"]

    BUS --> HOST["Host Subsystems: CPUs, DRAM, NVSwitch, NICs, NVMe, Chassis Fans"]
    BUS --> NVML["SOFTWARE TELEMETRY BOUNDARY: nvidia-smi / NVML (GPU Module Input)"]
    NVML --> VRM["Intermediate + PoL/VPD VRMs: 48V -> 12V -> 0.8V (-12% to -18%)"]
    VRM --> SIL["Active GPU Silicon: Tensor Cores + HBM3/3e + SRAM + NVLink SerDes"]
```

### Cumulative Loss Table (Wall to Transistor)

| Stage | Voltage Transition | Typical Efficiency | Typical Loss | Notes & 2025-2026 Engineering Shift |
| :--- | :--- | :--- | :--- | :--- |
| **1. Utility & Unit Transformers** | 115-500 kV -> 13.8-34.5 kV -> 480V/415V AC | 98.5% - 99.5% | 0.5% - 1.5% | Magnetic core + $I^2R$ winding losses |
| **2. MV Distribution & Switchgear** | 13.8-34.5 kV campus duct banks | 99.0% - 99.8% | 0.2% - 1.0% | Resistive losses over campus distance |
| **3. UPS (Double-Conversion vs. Eco)** | 480V AC -> DC -> 480V AC | 94.0% - 97.0% (std) / 98.5% - 99.4% (eco) | 0.6% - 6.0% | 2N redundancy at 20-30% load drops efficiency toward 88-92% |
| **4. Floor PDU / Step-Down** | 480V -> 208V AC (legacy) | 97.0% - 98.5% | 1.5% - 3.0% | **Bypassed** in modern 415V/380V direct-to-rack AI halls |
| **5. Rack PDU & Whips** | 415V/208V AC to shelves | 99.0% - 99.5% | 0.5% - 1.0% | Higher voltage cuts current and $I^2R$ copper heating |
| **6. AC-to-DC Rectifier (PSU / ORv3 Shelf)** | 415V/240V AC -> 48-54V DC (or 12V) | 95.0% - 97.0% (ORv3) / 88% - 92% (node PSU) | 3.0% - 12.0% | Centralized Titanium ORv3 shelves halve conversion loss vs. node PSUs |
| **7. In-Rack DC Busbar & Connectors** | 48-54V DC @ 2,500 A (120 kW rack) | 98.0% - 99.0% | 1.0% - 2.0% | 48V cuts $I^2R$ loss $16\times$ vs. 12V; next-gen moving to $\pm 400$V / 800V HVDC |
| **8. On-Board Intermediate + PoL / VPD VRM** | 48-54V DC -> 12V/5V -> 0.7-0.8V DC @ 1,000-1,500 A | 82.0% - 88.0% combined | 12.0% - 18.0% | 60:1 step-down burns **150-230 W per 1,000 W GPU**; driving Vertical Power Delivery (VPD) directly beneath the package |

> [!NOTE]
> **Why `nvidia-smi` undercounts by 1.35x to 1.86x (and PUE adds more on top):** Software telemetry (`nvidia-smi` / NVML / DCGM) measures **board-level GPU module power** (including the on-module VRM losses inside Stage 8), but completely misses Stages 1-7 plus host CPUs, DRAM, NVSwitches, NICs, NVMe drives, chassis fans, and cluster switches. Conversely, MLPerf Inference Power measures **Point D** (whole-server AC wall draw at the receptacle), which captures Stages 6-8 and host components, but still sits downstream of cluster networking, facility cooling, and Stages 1-5.

---

## 3. End-to-End Watt Budgets: Following 1,000 W from Utility Meter to Transistors

To compare architectures cleanly on an identical normalized basis, the table below traces **1,000 W entering the utility meter (Point A)** under active steady-state inference load across two dominant GPU facility archetypes:

- **Archetype A (Air-Cooled Colocation H100 Cluster):** 8x H100 SXM5 nodes (`~10.2 kW` max / `~9.3 kW` active inference wall draw), 4 nodes/rack (`~37-41 kW/rack`), traditional air-cooled hall (`PUE = 1.25`).
- **Archetype B (Liquid-Cooled Hyperscale GB200 NVL72 AI Factory):** 72x Blackwell GPUs + 36x Grace CPUs + 9x NVLink 5 switch trays per rack (`~120-132 kW/rack`), direct-to-chip liquid cooling (`~115 kW` liquid + `~15 kW` residual air), ORv3 48-54V centralized shelves, warm-water free cooling (`PUE = 1.12`).

| Hierarchy Level & Component | Archetype A: Air-Cooled H100 (`PUE 1.25`) | Share of Facility | Archetype B: Liquid GB200 NVL72 (`PUE 1.12`) | Share of Facility | Structural Mechanism |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **L1-L2: FACILITY OVERHEAD (NON-IT)** | **200 W** | **20.0%** | **107 W** | **10.7%** | **Captured in PUE numerator** |
| - Cooling Plant (Chillers, Towers, CRAHs, Pumps, CDUs) | 135 W | 13.5% | 62 W | 6.2% | Warm liquid loops unlock free cooling and cut chiller compressor runtime |
| - Facility Electrical Losses (Tx, MV, UPS, PDU, Whips) | 55 W | 5.5% | 38 W | 3.8% | 415V direct + eco-mode UPS removes floor step-down PDUs |
| - Building Misc (Lighting, Security, BMS) | 10 W | 1.0% | 7 W | 0.7% | Fixed building overhead diluted by 3x higher rack power density |
| **L3: CLUSTER FABRIC & SHARED IT** | **56 W** | **5.6%** | **80 W** | **8.0%** | **Often omitted in single-node benchmarks** |
| - Scale-Out Network (Leaf/Spine Switches + 800G OSFP Optics) + Storage/Mgmt | 56 W | 5.6% | 80 W | 8.0% | 400G/GPU NDR (~30-50 W/GPU) scaling to 800G/GPU XDR (~100-200 W/GPU total fabric) |
| **L4-L5: RACK & SERVER CHASSIS OVERHEAD** | **306 W** | **30.6%** | **247 W** | **24.7%** | **Node-level host & conversion tax** |
| - AC-to-DC Conversion (Node PSUs vs. ORv3 Power Shelves + Busbar) | 60 W | 6.0% | 37 W | 3.7% | Centralized Titanium 48V shelves halve rectification losses |
| - Internal Chassis / Tray Cooling Fans | 52 W | 5.2% | 24 W | 2.4% | Cold plates eliminate most high-CFM chassis fans; residual air cools optics/PSUs |
| - Host CPUs, System DRAM, NICs, NVMe, Motherboard/BMC | 134 W | 13.4% | 114 W | 11.4% | Dual Xeon + DDR5 (DGX) vs. tighter Grace LPDDR5X per GPU (GB200) |
| - Scale-Up Intra-Node / Intra-Rack Switch Fabric (NVSwitch) | 60 W | 6.0% | 72 W | 7.2% | 4x NVSwitch baseboard (~1 kW/node) vs. 9x NVLink 5 trays (~10-12 kW/rack) |
| **L6: ACCELERATOR MODULE POWER (`nvidia-smi` boundary)** | **438 W** | **43.8%** | **566 W** | **56.6%** | **Measured at GPU board input** |
| - On-Board GPU Voltage Regulators & PDN (48V -> 12V -> 0.8V) | 61 W | 6.1% | 85 W | 8.5% | ~14-15% loss at 1,000-1,500 A core current |
| **L7: ACTIVE SILICON PACKAGE (GPU DIES + HBM)** | **377 W** | **37.7%** | **481 W** | **48.1%** | **Actual transistor-level work** |
| - Compute Logic & Tensor Cores (SMs, FP8/FP4/BF16 ALUs) | 170 W | 17.0% | 216 W | 21.6% | Peaks during prefill / large-batch GEMMs (~45% of silicon) |
| - HBM3 / HBM3e Stacks + Memory Controllers & PHYs | 102 W | 10.2% | 135 W | 13.5% | Dominates decode phase (~27-28% of silicon; 8 TB/s on B200) |
| - On-Die SRAM (Registers, L1/Shared, L2 Cache, TMEM) | 49 W | 4.9% | 58 W | 5.8% | High-frequency cache toggles (~12-13% of silicon) |
| - Interconnect SerDes (NVLink / NV-HBI / PCIe) + Static Leakage | 56 W | 5.6% | 72 W | 7.2% | Scales with 1.8 TB/s NVLink 5 & dual-die 10 TB/s bridge (~15%) |
| **TOTAL UTILITY METER DRAW (POINT A)** | **1,000 W** | **100.0%** | **1,000 W** | **100.0%** | **Exact conservation check: 100.0%** |

> [!TIP]
> **Temporal / Fleet Provisioning Layer (Not Shown in the Active-Rack Snapshot Above):** Real production serving fleets cannot run at 100% continuous utilization. Google's August 2025 Gemini fleet measurement (Elsworth et al., `arXiv:2508.15734`) measured **10% of total fleet energy** consumed by provisioned idle / standby capacity kept warm for traffic spikes and failover, alongside **58% active TPU accelerators**, **25% host CPU & DRAM**, and **8% data centre PUE overhead** (0.24 Wh median prompt). Adding a ~10% fleet idle overhead scales the *effective* utility energy per useful token up by `~1.11x`.

---

## 4. Architecture Comparison: NVIDIA SuperPOD vs. Google TPU Pod vs. Non-GPU Silicon

Different hardware ecosystems make radically different structural trade-offs across tiers L3 to L7:

| Dimension | NVIDIA DGX H100 SuperPOD | NVIDIA GB200 NVL72 SuperPOD | Google TPU v5p / Trillium / Ironwood Pod | Non-GPU Alternatives (Groq / Cerebras / SambaNova / Tenstorrent) |
| :--- | :--- | :--- | :--- | :--- |
| **L3 Scaling Unit** | 1 SU = 32 nodes (256 GPUs, ~8 compute racks + net/mgmt) | 1 SU = 8 NVL72 racks (576 GPUs, **~1.2 MW TDP**) | 64-chip 4x4x4 "Cubes" scaled via **Optical Circuit Switches (OCS)** to 8,960-9,216 chips | Groq LPU v1: 8 racks (576 chips, ~230 kW for 70B); Cerebras: 8x CS-3 cluster (~240 kW); SambaNova SN40L-16: 1 rack (~10 kW); Tenstorrent Galaxy: 6U chassis (~8-10 kW) |
| **L3 Scale-Out Network** | Fat-tree InfiniBand NDR (400G/GPU; QM9700 switches 0.64-1.72 kW each) | InfiniBand NDR/XDR (400-800G/GPU; 14-17 W per 800G OSFP module) | **MEMS micro-mirror OCS** (passive light-path switching, near-zero packet switching energy) | Direct chip-to-chip mesh (Tenstorrent 400GbE, Groq deterministic links) or SwarmX/MemoryX fabric (Cerebras) |
| **L4 Rack Power & Delivery** | ~40-41 kW/rack (4x 8U nodes), AC whips to node PSUs | **~120-132 kW sustained** (~192 kW peak EDP), ORv3 48-54V DC busbar | High-density liquid racks moving from 48V DC toward **$\pm 400$V / 800V HVDC** (500 kW-1 MW roadmap) | Cerebras CS-3: 15U water-cooled **~23 kW/chassis** (15 kW wafer); SambaNova SN40L-16: **~10 kW air-cooled**; Tenstorrent Galaxy: **8-10 kW avg / 12 kW peak air** |
| **L4/L2 Cooling Mode** | Air-cooled (CRAHs + high-CFM server fans) | Hybrid Direct-to-Chip Liquid (~115 kW liquid, ~15 kW air) + CDU | Mandatory Direct-to-Chip Liquid Cooling (OCP *Project Deschutes* CDU, $N+1$) | Cerebras: closed-loop water; Groq 3 LPX: liquid; SambaNova SN40L & Tenstorrent Galaxy: air-cooled |
| **L5 Host-to-Accelerator Ratio** | High: 2x Xeon 8480C + DDR5 per 8 GPUs (`IT/GPU ~1.5-1.7x`) | Medium: 1x Grace CPU per 2 Blackwell GPUs (`IT/GPU ~1.4-1.5x`) | Low: Custom host trays (Axion/x86) feeding TPU cubes (**measured `1.43x`** in Elsworth et al. 2025) | Varies wildly: Groq LPU v1 needs 144 host CPUs across 8 racks; Tenstorrent Galaxy uses 1x 280 W EPYC for 32 ASICs |
| **L6 Idle Power Floor** | ~20% of TDP (~140 W/GPU) | ~20% of TDP | Aggressive fleet power management; ~10% fleet idle share | **Critical differentiator (`arXiv:2604.10852`):** Cerebras **~80% TDP idle (~18-20 kW)**; SambaNova **~40% TDP**; Tenstorrent Blackhole **~25% TDP (75/300 W)** |
| **L7 Memory Architecture** | 80 GB HBM3 (3.35 TB/s) + 50-60 MB L2 SRAM | 192 GB HBM3e (8.0 TB/s) + L2/TMEM SRAM | HBM2e/HBM3/HBM3e + large on-chip VMEM SRAM | Groq & Cerebras: **on-chip SRAM only** (230 MB/chip or 44 GB/wafer); SambaNova: 3-tier SRAM + HBM + 24 TB DDR; Tenstorrent: GDDR6 + SRAM |

---

## 5. Physics of the Bottom Layer (L7): Why Power Shifts by Inference Phase

At the silicon level, energy consumption is governed by **data movement distance**, not arithmetic complexity. On modern 4nm/5nm accelerators:

| Operation / Data Path | Approximate Energy Cost | Relative Cost vs. 1 FP8 MAC | Where It Dominates in LLM Serving |
| :--- | :--- | ---: | :--- |
| **FP8 Multiply-Accumulate (MAC)** | `~0.1 - 0.5 pJ / op` | `1x` | Prefill matrix multiplies & high-batch GEMMs |
| **On-Die SRAM Read (Registers / L1 / L2)** | `~2 - 5 pJ / word` (`~0.5 - 1 pJ/bit`) | `~10 - 25x` | Activations, attention tiles (FlashAttention), KV blocks in cache |
| **HBM3 / HBM3e Memory Access (2.5D CoWoS)** | `~1.7 - 3.4 pJ / bit` (`~15 - 30 pJ / byte`) | `~75 - 150x` | **Autoregressive decode** (streaming model weights + KV cache every token) |
| **Intra-Node / Rack Copper (NVLink 4/5)** | `~5 - 10 pJ / bit` (`~40 - 80 pJ / byte`) | `~200 - 400x` | Tensor-parallel all-reduce across 8 GPUs or NVL72 domain |
| **Scale-Out Cluster Optics (800G OSFP)** | `~15 - 20 pJ / bit` (`~120 - 160 pJ / byte`) | `~600 - 800x` | Cross-rack pipeline / expert parallelism (large-EP MoE all-to-all) |

### Operational Consequence: The Prefill vs. Decode Split (Patel et al., ISCA 2024)

1. **Prefill Phase (Prompt Processing):** Highly parallel, high arithmetic intensity, **compute-bound**. GPUs surge to **90-100% of TDP** (`630-700 W` on H100). Tensor Cores draw ~50%+ of silicon power. Throttling power causes immediate TTFT latency spikes.
2. **Decode Phase (Token Generation):** Sequential, low arithmetic intensity at small-to-medium batch, **HBM bandwidth-bound**. GPUs run at **50-70% of TDP** (`350-500 W` on H100) because execution units stall waiting on HBM weight and KV reads. Because host CPUs, fans, networking, and facility overhead stay largely fixed, **non-GPU overhead rises as a fraction of total wall power during decode** (`IT/GPU` ratio climbs from `~1.4x` at peak prefill toward `~1.7-2.0x` at low-batch decode). Power-capping decode GPUs by up to ~50% barely degrades latency, motivating disaggregated prefill/decode serving (*Splitwise* / *POLCA*).

---

## 6. How This Hierarchy Maps onto Gramly (`token_carbon.py`)

Mapping the 8 physical layers directly against Gramly's current code ([token_carbon.py](../token_carbon.py), [METHODOLOGY.md](../METHODOLOGY.md), [data/provider_hardware.json](../data/provider_hardware.json)) clarifies exactly **what is modelled explicitly, what is bundled, and where known structural gaps sit**:

| Physical Layer | How Gramly Models It Today | Exact Code / Constant Reference | Known Accounting Gap or Simplification |
| :--- | :--- | :--- | :--- |
| **L0: Utility Grid & BTM** | Explicit 51-zone lifecycle intensity + live grid APIs + zone-scoped BTM gas blends | `grid.intensity()`, `blend_zone_intensity()`, `data/annual_intensity.json`, `data/provider_zones.json` | Excludes upstream grid T&D losses (`td_losses == "excluded"`), documented per ISO/IEC 21031 & ITU-T L.1801 |
| **L1-L2: Facility Plant (Cooling + Electrical)** | Explicit per-provider fleet PUE or facility-class PUE band (`1.06-1.54`) | `provider_pue_band()`, `PUE_CLASS_BANDS` (`hyperscaler` 1.12, `ai_factory` 1.18, `neocloud_colo` 1.25, `retail_colo` 1.45) | **Cat 1/2 vs. Cat 3 gap:** Provider PUEs are typically `PUE_1`/`PUE_2` (UPS/PDU output), whereas IT energy is modelled at server input (`PUE_3`), omitting ~2-4% floor PDU/whip losses. Cooling vs. electrical sub-split is not yet itemized in output JSON. |
| **L3: Cluster Network, Storage & Fleet Idle** | Fleet idle modelled explicitly (`IDLE_OVERHEAD_MID = 1.11`, matching Google's 10% share); scale-out network/storage **partially folded** into server slope or excluded | `IDLE_OVERHEAD_MID`, `INFRA_EMBODIED_UPLIFT_BAND = (1.25, 1.325, 1.40)` (embodied only) | Operational electricity of external leaf/spine InfiniBand switches, 800G optics, and shared checkpoint storage (~5-8% of facility power) is **not separated** from the node-level multiplier. |
| **L4-L5: Rack & Server Host Overhead** | Explicit linear base-plus-slope whole-server model derived from TDP: `P_node = 150 W/GPU + 1.35 * P_gpu` (`1.60x` on H100, `1.52x` on B200; TPU fixed at measured `1.43x`) | `SERVER_BASE_W_PER_GPU_BAND = (100, 150, 200)`, `SERVER_GPU_SLOPE_BAND = (1.20, 1.35, 1.45)`, `it_to_gpu_band()` | Aggregates PSU losses, chassis fans, host CPUs, DRAM, NVSwitches, and NICs into one node multiplier. Does not distinguish air-cooled 8U nodes (`~10%` PSU + `~7%` fans) from ORv3 liquid-cooled NVL72 racks (`~4%` shelf + `~2%` fans) in the `it_to_gpu` slope. |
| **L6-L7: GPU Module, VRM & Silicon** | Empirical GPU-module energy (`estimate_it_energy()` from InferenceX, ML.ENERGY v3, and physics-based FLOP prefill + HBM weight/KV decode laws) + hardware multipliers | `data/inferencex_power.json`, `data/mlenergy_v3.json`, `data/provider_hardware.json`, `KV_BETA_J_PER_GB` | Because ML.ENERGY measures `nvidia-smi` (Point L6), on-board VRM losses (~14-15%) are **already inside** the GPU energy term. Sub-package split (Tensor Cores vs. HBM vs. SRAM vs. SerDes) is implicit in the prefill/decode equations rather than broken out per subsystem. |

> [!NOTE]
> **Cross-check with Google Aug 2025 (`reports/Model validation.md` §6):** On a 70B dense prompt at Google PUE `1.09`, Gramly's component shares are **51.7% accelerator / 31.0% host / 9.1% provisioned idle / 8.3% facility PUE** (`0.245 Wh`), closely tracking Google's measured TPU fleet shares of **58.0% / 25.0% / 10.0% / 8.0%** (`0.24 Wh`). The 6-point shift between accelerator and host is physically explained by TPU trays carrying less host CPU/DRAM per chip than 8-GPU x86 servers.

---

## 7. Blueprint for an Interactive Data Centre Power & Structure Map

To turn this research directly into a user-facing feature in Gramly (`docs/` web calculator and `app/` dashboard), the hierarchy maps cleanly onto a single tree-structured JSON dataset (`data/dc_power_hierarchy.json`) that can drive:

1. **Interactive Zoomable Treemap / Sunburst / Sankey:** Click any layer (Campus -> Facility -> Hall/Cluster -> Rack -> Server Tray -> GPU Module -> Silicon Die) to drill down and inspect exact Watts, `% of utility meter`, `% of parent`, voltage level, cooling medium (`air` vs. `liquid`), and metering boundary (`PUE_1`, `PUE_2`, `PUE_3`, `NVML`).
2. **Architecture & Phase Switcher:** Toggle live between **Air-Cooled H100 (`PUE 1.25`)**, **Liquid GB200 NVL72 (`PUE 1.12`)**, and **Google TPU Pod (`PUE 1.09`)**, and slide between **Prefill (Compute-Bound)**, **Batched Inference**, **Low-Batch Decode (Memory-Bound)**, and **Idle / Standby** to watch power percentages shift across every node in the tree.
3. **Live Request Overlay:** Take any user's actual Gramly request estimate (`Wh` and `gCO2e`) and project those exact milliwatt-hours / milligrams down through the 8-tier tree so a developer can literally see *"how many milligrams went to the cooling towers, how many to the UPS & VRMs, how many to the host CPU, how many to HBM weight streaming, and how many to Tensor Core math."*

### Proposed Machine-Readable Node Schema

```json
{
  "schema_version": "1.0.0",
  "archetype_id": "gb200_nvl72_hyperscale",
  "label": "NVIDIA GB200 NVL72 AI Factory (Liquid-Cooled, PUE 1.12)",
  "reference_rack_kw": 125.0,
  "pue": 1.12,
  "tree": {
    "id": "utility_meter",
    "tier": "L0_L1",
    "label": "Utility Service Entrance (Point A)",
    "voltage": "115-500 kV AC -> 13.8-34.5 kV MV",
    "meter_boundary": "ISO_30134_2_EDC",
    "share_of_facility_active": 1.0,
    "children": [
      {
        "id": "facility_overhead",
        "tier": "L2",
        "label": "Facility Plant (Cooling + Electrical + Misc)",
        "share_of_facility_active": 0.107,
        "children": [
          { "id": "cooling_plant", "label": "Cooling Plant (Chillers, Towers, CDUs, CRAHs)", "share_of_facility_active": 0.062, "cooling_medium": "water_plus_air" },
          { "id": "electrical_losses", "label": "Facility Electrical Losses (Tx, MV, UPS, Busway)", "share_of_facility_active": 0.038, "voltage": "34.5 kV -> 415 V AC" },
          { "id": "building_misc", "label": "Lighting, BMS & Security", "share_of_facility_active": 0.007 }
        ]
      },
      {
        "id": "it_equipment",
        "tier": "L3_L7",
        "label": "IT Equipment Input (Point D / PUE Cat 3)",
        "meter_boundary": "ISO_30134_2_PUE3",
        "share_of_facility_active": 0.893,
        "children": [
          { "id": "cluster_fabric", "tier": "L3", "label": "Scale-Out Network & Storage (Leaf/Spine, 800G Optics, Mgmt)", "share_of_facility_active": 0.080 },
          {
            "id": "nvl72_rack",
            "tier": "L4",
            "label": "GB200 NVL72 Rack (18 Compute + 9 Switch Trays)",
            "voltage": "415 V AC -> 48-54 V DC Busbar",
            "share_of_facility_active": 0.813,
            "children": [
              { "id": "power_shelves", "tier": "L4", "label": "ORv3 Power Shelves & 48V Busbar Losses", "share_of_facility_active": 0.037 },
              { "id": "rack_air_aux", "tier": "L4", "label": "Rack Aux & Residual Air Fans", "share_of_facility_active": 0.024 },
              { "id": "nvlink_switches", "tier": "L4", "label": "9x NVLink 5 Switch Trays", "share_of_facility_active": 0.072 },
              { "id": "host_subsystems", "tier": "L5", "label": "36x Grace CPUs, LPDDR5X, NICs, NVMe", "share_of_facility_active": 0.114 },
              {
                "id": "gpu_modules",
                "tier": "L6",
                "label": "72x Blackwell GPU Modules (NVML Boundary)",
                "meter_boundary": "NVML_BOARD_POWER",
                "voltage": "48-54 V -> 12 V -> 0.8 V DC",
                "share_of_facility_active": 0.566,
                "children": [
                  { "id": "gpu_vrm_pdn", "tier": "L6", "label": "On-Board Multi-Stage / VPD VRMs & PDN Losses", "share_of_facility_active": 0.085 },
                  {
                    "id": "gpu_silicon",
                    "tier": "L7",
                    "label": "Active Dual-Die Silicon Package + HBM3e",
                    "voltage": "~0.75-0.85 V DC @ 1,250-1,500 A",
                    "share_of_facility_active": 0.481,
                    "children": [
                      { "id": "tensor_compute", "tier": "L7", "label": "Tensor Cores & SM Compute Logic", "share_of_facility_active": 0.216 },
                      { "id": "hbm3e_memory", "tier": "L7", "label": "HBM3e Stacks (192 GB) & Memory PHYs", "share_of_facility_active": 0.135 },
                      { "id": "on_die_sram", "tier": "L7", "label": "On-Die SRAM (Registers, L1, L2, TMEM)", "share_of_facility_active": 0.058 },
                      { "id": "serdes_leakage", "tier": "L7", "label": "NVLink 5 / NV-HBI SerDes & Static Leakage", "share_of_facility_active": 0.072 }
                    ]
                  }
                ]
              }
            ]
          }
        ]
      }
    ]
  }
}
```

---

## 8. Primary Sources & Citations

1. **Facility & National Power Structure:** Shehabi, A. et al. (2024), *2024 United States Data Center Energy Usage Report*, Lawrence Berkeley National Laboratory (LBNL-2001637); Uptime Institute Global Data Center Survey benchmarks; ASHRAE TC 9.9 thermal guidelines; ISO/IEC 30134-2:2026 (PUE Categories 1-3 electrical boundaries).
2. **Fleet-Scale Full-Stack Energy Breakdown:** Elsworth, C., Patterson, D. et al. (Aug 2025), *Measuring the environmental impact of delivering AI at Google Scale*, Google (`arXiv:2508.15734` — 58% active accelerator / 25% host / 10% idle / 8% PUE).
3. **NVIDIA Rack & Node Specifications:** NVIDIA DGX H100 Datasheet & User Guide (`10.2 kW`, 6x 3.3 kW PSUs, 8x 700 W H100 SXM5, 2x Xeon 8480C, 4x NVSwitch); NVIDIA DGX SuperPOD H100 & GB200 Reference Architectures (`120-132 kW` nominal / `~192 kW` peak EDP per NVL72 rack, 18 compute trays, 9 NVLink switch trays, 1.2 MW per 8-rack SU); OCP Open Rack v3 (ORv3) 48-54V DC busbar specifications; NVIDIA Quantum-2 QM9700 / Quantum-X800 & 800G OSFP transceiver power specs (`14-17 W/module`).
4. **Google TPU Pod & OCS Architecture:** Google Cloud TPU v5p / Trillium / Ironwood Hot Chips & architectural disclosures (4x4x4 64-chip cubes, MEMS Optical Circuit Switches, OCP *Project Deschutes* CDU, 48V to $\pm 400$V HVDC rack roadmap).
5. **Server & Phase-Level Power Characterization:** Patel, P., Choukse, E., Bianchini, R. et al. (2024), *Characterizing Power Management Opportunities for LLMs in the Cloud* & *Splitwise* (ISCA 2024); MLCommons MLPerf Inference Power v5.0 & v5.1 ([data/mlperf_power.json](../data/mlperf_power.json)); Chung et al. (2025), *The ML.ENERGY Benchmark* (`arXiv:2505.06371`); *TokenPowerBench* (`arXiv:2512.03024`); *DynamoLLM*.
6. **Non-GPU Accelerator Power & Idle Floors:** Golden, Wu, Wei, Brooks (ISPASS 2026), *The xPU-athalon* (`arXiv:2604.10852`), synthesized in [reports/Non-GPU accelerators.md](./Non-GPU%20accelerators.md).
7. **On-Package & Silicon Energy Physics:** H100/H200 power-capping & Blackwell microbenchmarking papers (arXiv 2024-2026); 4nm/5nm FP8 MAC vs. SRAM vs. HBM3 vs. NVLink vs. 800G optical energy-per-bit analyses.
