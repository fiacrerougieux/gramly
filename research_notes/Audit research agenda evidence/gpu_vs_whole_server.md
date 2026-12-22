# GPU-only energy vs whole-server and facility electricity for LLM inference: published ratios and measurement protocol

Scope note: research done 13 Dec 2026, limited to about 16 search/fetch calls. Items marked (pre-2024) may be dated. Where I could not open a primary source, the claim is in Gaps rather than Cited Findings.

## 1. Published measurements of the node/server power to GPU (accelerator) power ratio for inference

### Takeaway
Published inference measurements put accelerators at about 50-60% of server/IT power. That implies a server/GPU multiplier of about 1.7-2.0 at the IT level, before PUE (Microsoft DGX-A100, about 50-60%; a 2026 Blackwell PCIe server, about 56-60%). Google's fleet-wide Gemini accounting (TPUs) is the outlier: accelerators are 58% of the total including idle capacity and PUE, which is about 1.4x accelerator energy for active host CPU/DRAM alone and 1.7x for the whole stack. Single-GPU workstations show much higher GPU shares (79-93%), so the ratio depends heavily on the platform.

### Cited Findings
**Google Gemini per-prompt paper (Elsner et al., arXiv 2508.15734, Aug 2025, May 2025 data, TPU fleet)**
- Median Gemini Apps text prompt under the "comprehensive" method: 0.24 Wh in total. That is 0.14 Wh active AI accelerators (58%), 0.06 Wh active host CPU and DRAM (25%), 0.02 Wh idle machines (10%) and 0.02 Wh data-centre overhead (8%). Shares sum to 101% from rounding. — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- The "narrow"/existing method (active accelerator only, top 10% most efficient data centres, mimicking a highly utilised benchmark) gives 0.10 Wh. Comprehensive/narrow is 2.4x. Accelerator-only measurement misses about 42% of the comprehensive total. — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- Implied ratios from the comprehensive column: (accelerator + host)/accelerator = 0.20/0.14 ≈ 1.43. Adding idle machines gives 0.22/0.14 ≈ 1.57. Adding PUE overhead gives 0.24/0.14 ≈ 1.71. These are my arithmetic on rounded figures. — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- Method: tray-level host and accelerator power measured at the power supply, with hourly average power combined with per-machine time allocated to each model. Idle time is tracked separately and energy is divided by daily prompt count. Fleet PUE of 1.09 cited. No finer sampling interval stated. — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1); [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference)
- Google reports a 33x reduction (97%) in energy per median prompt over 12 months. The figures are not independently verified. — [TechRadar summary](https://www.techradar.com/pro/today-i-learned-a-single-google-gemini-query-uses-about-five-drops-of-water-but-thats-not-the-whole-truth)

**Patel et al., "Characterizing Power Management Opportunities for LLMs in the Cloud" (Microsoft Azure/UW, ASPLOS 2024; arXiv 2308.12908, 2023, possibly dated)**
- DGX-A100 (8x A100, dual-socket AMD Rome): "GPUs make around 50% of the server power" (provisioned-power breakdown, their Fig. 2). — [arXiv 2308.12908](https://arxiv.org/pdf/2308.12908.pdf)
- Production cluster: "GPU power constitutes on average 60% of server-level power consumption". Peak server power is highly correlated with peak GPU power, and peak power stays largely unchanged over time because servers are heavily utilised. Implied server/GPU multiplier is about 1.67. — [arXiv 2308.12908](https://arxiv.org/pdf/2308.12908.pdf)
- Production inference clusters reached peak power utilisation of 79% of provisioned power (training: 97%). Maximum power swing in 2 s was 9% for inference vs 37.5% for training. Inference shows a diurnal pattern. — [arXiv 2308.12908](https://arxiv.org/pdf/2308.12908.pdf); about 21% headroom per [ASPLOS version](https://par.nsf.gov/servlets/purl/10505206)
- GPU telemetry: DCGM at a 100 ms interval. GPU idle is about 20% of TDP (seen at training iteration boundaries). Inference experiments ran a constant stream of requests with no idle time (worst-case power). — [arXiv 2308.12908](https://arxiv.org/pdf/2308.12908.pdf)
- Prompt (prefill) phase is spiky and high power. Token (decode) phase is stable and lower power, and decode dominates request time. — [arXiv 2308.12908](https://arxiv.org/pdf/2308.12908.pdf)

**2026 Blackwell server profiling, "Where Does the Energy Go? Profiling LLM Agent Inference on Blackwell GPUs" (arXiv 2609.29707)**
- Hardware: 2x RTX PRO 6000 Blackwell Server Edition (up to 600 W each), 2x Xeon Platinum 8558 (330 W TDP each), 256 GB DDR5, vLLM 0.19.1, Qwen3.8-27B BF16. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1)
- Agentic coding (SWE-bench) v1: system 1,406 W. GPU 785 W (55.9%), CPU 333 W (23.7%), DRAM 14 W (1.0%), other 274 W (19.5%: fans, PSU loss, NIC, storage, as a residual). Server/GPU ≈ 1.79. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1). A search-engine snippet of another version gave GPU 643 W of 1,245 W (51.6%) and an abstract range in which GPU-only telemetry misses 48.4-80.1% of system energy. These conflict with the v1 HTML, so check the version before citing. — [arXiv 2609.29707](https://arxiv.org/pdf/2609.29707)
- Continuous-serving sweep (req/s → GPU W / system W / GPU share): 1 → 662/1,185 (55.9%); 2 → 756/1,265 (59.8%); 4 → 792/1,327 (59.7%); 8 → 800/1,354 (59.1%); 16 → 802/1,375 (58.3%). Server/GPU stays at about 1.67-1.79 across load. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1)
- Math reasoning: GPU is 58.8% of system energy, CPU about 23.5%, DRAM about 0.9%, other about 16.7%. Thinking mode on or off did not change the shares. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1)

**NVIDIA GTC 2024 talk S62419 (Alan Gray, "Energy and Power Efficiency for Applications on the Latest NVIDIA Technology")**
- DGX-A100 full-server measurement (total server PSU power minus GPU power), on HPC apps (GROMACS, PRACE QCD), not LLMs: "Non-GPU power draw is higher than GPU power draw, and is largely constant with decreasing GPU clock". Lowering GPU clocks saved about 25-30% of GPU-only energy, but total-server savings were smaller and depended on the app. — [NVIDIA GTC24 deck](https://developer-blogs.nvidia.com/wp-content/uploads/2024/10/Energy-Efficiency-GTC.pdf)
- The same deck measured TRT-LLM Llama2-13B inference GPU energy on 1x H100 only. Its stated caveat: "this is only GPU. Other non-GPU power/energy usage must also be factored in." — [NVIDIA GTC24 deck](https://developer-blogs.nvidia.com/wp-content/uploads/2024/10/Energy-Efficiency-GTC.pdf)

**Single-GPU workstation contrast: "Watt Counts" (arXiv 2604.09048, 2026)**
- 1x RTX 4090 bare-metal, NVML for GPU, RAPL for CPU/DRAM (wall power not included): GPU is 78.7-92.5% of measured energy, CPU about 7-17%, DRAM about 0.5-5%. — [arXiv 2604.09048](https://arxiv.org/pdf/2604.09048). It counts only components (no PSU loss, fans or board), so it overstates the GPU share relative to the wall.

**8x H100 HGX node (training, but the closest whole-node H100 wall data): Latif et al., IEEE Access 2025 (LBL/Koomey)**
- Node measured at rack PDUs (208 V, 3-phase) through DCIM at 1-minute intervals. Maximum observed 8.4 kW under GPU+CPU burn vs the 10.2 kW manufacturer rating (18% lower). Llama2-13B fine-tuning median 7.92 kW at 93% average GPU utilisation. ResNet median 4.68-6.26 kW depending on batch size. — [LBL / IEEE Access](https://eta-publications.lbl.gov/sites/default/files/2026-07/single-node_power_demand_during_ai_training.pdf)
- Cites prior work finding GPUs are about 70% of node power in training (V100/A100 era). — [LBL / IEEE Access](https://eta-publications.lbl.gov/sites/default/files/2026-07/single-node_power_demand_during_ai_training.pdf)

**ML.ENERGY / Zeus line of work**
- "Where Do the Joules Go?" (arXiv 2601.22076, 2026; H100 and B200, vLLM) measures GPU energy only via Zeus. It justifies this with "AI accelerators account for 50-70% of datacenter power/energy" and explicitly does not include idle-machine overhead. Best case reported is about 0.4 J/token for Qwen3-235B-A22B FP8 on 4x B200. — [arXiv 2601.22076v2](https://arxiv.org/html/2601.22076v2)

### Inferences
- A server/GPU IT multiplier of about 1.6-1.8 for 8-GPU or 2-GPU data-centre servers at moderate-to-high load is supported by 2 independent sources (Microsoft production 60% → 1.67x; Blackwell 2026 56-60% → 1.67-1.79x). Google's TPU active-host figure (1.43x) is lower, likely because TPU trays have relatively less host per accelerator and fleet batching is high.
- Microsoft's "50% of server power" figure is a provisioned/TDP breakdown, which implies 2.0x. Measured operating shares (60%) are higher because GPUs reach or exceed TDP while CPUs do not.
- The idle-capacity and PUE layers are separate multipliers. In Google's data they add about 0.14x and 0.14x of accelerator energy. A model that applies one "server multiplier" from benchmark GPU readings and then PUE omits the idle/reserve layer unless the multiplier is meant to include it.
- Single-GPU workstation figures (≥79% GPU) should not be used for cloud servers.

### Gaps
- No primary source found with simultaneous wall-meter plus NVML measurement on an 8x H100/H200/B200 DGX/HGX during LLM inference across a utilisation sweep. This is the key missing dataset.
- Splitwise (ISCA 2024) and DynamoLLM (arXiv 2408.00741) were located but not opened in full. Search results indicate they model GPU power (DGX-A100/H100, power-capped token machines at 50% per GPU) and report service-level energy savings (DynamoLLM: 53% energy). I did not confirm that either reports a server/GPU ratio. — [Splitwise](https://arxiv.org/html/2311.18677v2), [DynamoLLM](https://pdf.arxiv.org/pdf/2408.00741)
- Samsi et al. 2023 ("From Words to Watts", MIT LL, V100/A100, LLaMA) and Luccioni et al. 2024 ("Power Hungry Processing", CodeCarbon) were not fetched in this session. From background knowledge, which needs verification: Samsi used GPU-only nvidia-smi readings, and Luccioni used CodeCarbon, which adds modelled CPU (TDP-based) and RAM energy rather than measured wall power. Neither is likely to give a measured server/GPU ratio.
- Meta inference-specific ratios: none found.

## 2. How the ratio changes with utilisation, batch size, idle provisioned capacity, CPU/memory/network/cooling

### Takeaway
Non-GPU server power is close to a fixed baseline: it barely moves with GPU clock or request rate. GPU power rises with batch size and load, then saturates. So the server/GPU ratio is highest at low utilisation and falls towards about 1.6-1.7x at saturation. Per token, both ratios shrink as throughput rises, but idle and reserved capacity add a fleet-level term that benchmarks never see.

### Cited Findings
- Non-GPU power on DGX-A100 is "largely constant" as GPU clocks fall, so GPU-only energy savings overstate whole-server savings. — [NVIDIA GTC24](https://developer-blogs.nvidia.com/wp-content/uploads/2024/10/Energy-Efficiency-GTC.pdf)
- Blackwell server: going from 1 to 16 req/s raised GPU power from 662 W to 802 W (+21%) and system power from 1,185 W to 1,375 W (+16%). GPU power "largely plateaus by 4 requests per second". CPU share fell from about 29% to 25%. Non-GPU power "varies only modestly" across GPU power caps. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1)
- GPU power rises with batch size because more compute and memory circuitry is active (B200, normalised to TDP). — [arXiv 2601.22076v2](https://arxiv.org/html/2601.22076v2). A 2026 analytical paper cites a GPU serving a single request at about 43% of TDP vs about 86% of TDP at large batch. — [arXiv 2603.17280](https://arxiv.org/html/2603.17280v1) (search snippet only, not verified in full text)
- GPU idle is about 20% of TDP on A100. — [Patel et al. 2023](https://arxiv.org/pdf/2308.12908.pdf)
- Training batch size: on 8x H100, a larger batch (ResNet, 512 → 4096) raised node power by about 1 kW but used only about 25% of the total energy, because training finished faster. This is a utilisation-versus-energy trade-off that also applies to inference batching. — [LBL / IEEE Access](https://eta-publications.lbl.gov/sites/default/files/2026-07/single-node_power_demand_during_ai_training.pdf)
- Idle provisioned capacity: Google counts idle machines reserved for reliability and latency as 10% of per-prompt energy (0.02 of 0.24 Wh). — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- Inference clusters peak at 79% of provisioned power and show diurnal load, so average utilisation is well below peak. — [Patel et al.](https://arxiv.org/pdf/2308.12908.pdf)
- DRAM (RAPL) is about 1% of system power on a Blackwell server and 0.5-5% on a 4090 box. CPU is 23-29% on the dual-Xeon server. Fans, PSU loss and the rest come to 12-20%. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1); [arXiv 2604.09048](https://arxiv.org/pdf/2604.09048)
- Multi-node interconnect energy should be metered separately. The LBL paper flags this as unmeasured. — [LBL / IEEE Access](https://eta-publications.lbl.gov/sites/default/files/2026-07/single-node_power_demand_during_ai_training.pdf)

### Inferences
- A good model is P_server(u) ≈ P_base + k·P_GPU(u), not a constant multiplier. Here P_base is the idle CPU/fans/PSU/NIC power and is roughly constant. With a constant multiplier, low-utilisation servers are under-counted and saturated ones over-counted.
- In the Blackwell sweep, the incremental system watts per incremental GPU watt from 1 to 16 req/s is (1,375 − 1,185)/(802 − 662) ≈ 1.36. That is well below the average ratio of about 1.7-1.8, which is consistent with a large fixed baseline.
- Fan/cooling power inside the server rises with GPU temperature. Facility cooling sits in PUE. Liquid-cooled racks move some cooling energy from server fans to the facility (CDUs/chillers), which shifts where the overhead appears.

### Gaps
- No measured idle wall power for a DGX/HGX H100 or B200 found in this session. The commonly quoted DGX H100 rating (10.2 kW max) is confirmed in the LBL paper, but idle draw is not.
- Network switch power per server (top-of-rack, spine) for inference was not found.

## 3. Accuracy of NVML/nvidia-smi, DCGM, RAPL, IPMI/BMC, PDU and wall meters

### Takeaway
On A100/H100, NVML power readings sample only about 25% of runtime (a 25 ms boxcar in each 100 ms period), so short or phase-varying inference kernels can be badly mis-measured. The cumulative energy counter and longer runs mitigate this. RAPL is modelled (CPU package/DRAM only, and DRAM is often missing on AMD). IPMI/BMC can alias but has agreed with PDUs to about 2.5% on CPU nodes. A SPEC PTDaemon-certified AC analyser at the wall is the reference instrument.

### Cited Findings
- NVML/nvidia-smi on A100 and H100 samples only about 25% of runtime: about a 25 ms averaging window in each 100 ms update period (RTX 3090: 100/100 ms). The window phase is set at boot and cannot be synchronised by the user. Following the authors' practices reduced energy error against an external meter by 35% on average and up to 65%. — [Yang et al., arXiv 2312.02741](https://arxiv.org/html/2312.02741v3) (Dec 2023, possibly dated; check behaviour on newer drivers and B200)
- On H100 with driver 535, nvidia-smi exposes `power.draw` (1 s average) and `power.draw.instant`. A forum thread asks whether NVML exposes the same distinction, and I found no authoritative NVIDIA answer. — [NVIDIA forum](https://forums.developer.nvidia.com/t/nvmldevicegetpowerusage-sampling-rate/276517)
- NVML update rate is about 14.5 Hz on A100 per one study; an RWTH poster gives a 10 Hz maximum. — [arXiv 2211.07260](https://arxiv.org/pdf/2211.07260) (pre-2024); [RWTH](https://publications.rwth-aachen.de/record/959647/files/959647.pdf)
- Reading GPU sensors can itself perturb the load (clock throttling observed when sensor reading starts). — [RWTH poster](https://publications.rwth-aachen.de/record/959647/files/959647.pdf)
- IPMI on Dell servers showed severe aliasing despite a documented 1% accuracy (Hackenberg et al., as cited). Platform sensors have limited accuracy and sample rate. — [RWTH poster](https://publications.rwth-aachen.de/record/959647/files/959647.pdf)
- A PDU/IPMI comparison on AMD EPYC nodes found a mean ratio of 1.025, within the PDU's ±3% accuracy. — [CERN talk](https://indico.cern.ch/event/1508924/contributions/6349546/attachments/3008721/5304145/Power%20and%20HEPSCORE%20measurements%20talk.pdf)
- RAPL is model-based, with typical accuracy of ±5-10% against external meters (secondary course material, not a primary study). RAPL DRAM domains are available on Intel but typically absent on AMD. — [EU HPC power-monitoring course](https://power-monitoring-e38d4d.pages.code.europa.eu/episodes/PowerMonitoring-1-PowerMonitoringSystems.html); [CERN HEPiX 2026](https://indico.cern.ch/event/1708318/contributions/7185021/attachments/3324707/5953607/RAPL_HEPiX_Aug2026_v2.pdf)
- On a Blackwell server, RAPL CPU package power and the IPMI CPU rail agreed within 0.1-0.6%. There was no external AC meter validation. IPMI was sampled at 1 Hz, NVML and RAPL at 10 Hz. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1)
- Full-system power needs the BMC or an external meter. Cloud tenants usually see only NVML. — [arXiv 2609.29707](https://arxiv.org/pdf/2609.29707)
- TokenPowerBench treats NVML/DCGM/RAPL as component-level sources and IPMI/Redfish/rack PDUs as coarse-grained wall power. — [arXiv 2512.03024](https://arxiv.org/pdf/2512.03024)
- DCIM/PDU data (LBL) was reported at 1-minute intervals (15-minute for some runs). That suits energy totals but not transients. — [LBL / IEEE Access](https://eta-publications.lbl.gov/sites/default/files/2026-07/single-node_power_demand_during_ai_training.pdf)
- SPEC's 2024 PTDaemon update added detection and invalidation of high current crest-factor readings, noting that ML workloads tend to cause high crest factors, and improved Yokogawa WT33x accuracy handling. — [SPEC PTDaemon update](https://www.spec.org/pressreleases/2024/20240222-ptdaemon-update/)

### Inferences
- For energy over runs of minutes, use the NVML total-energy counter (`nvmlDeviceGetTotalEnergyConsumption`) rather than integrating `power.draw` samples. This is consistent with Zeus practice, but its accuracy against a meter on H100/B200 was not verified here.
- Prefill bursts (tens of ms) fall inside NVML's 75% blind time. Decode-heavy steady serving is less affected. Error is therefore workload-dependent, not a constant bias.
- BMC/Redfish readings are acceptable for slow averages (1 s or longer), but should be calibrated once against a certified wall analyser per server model.

### Gaps
- No published NVML-vs-wall calibration for H100/H200/B200 under LLM serving was found. Dedicated accuracy data for DCGM and BMC on DGX H100 is also missing.
- NVIDIA's official NVML accuracy specification (often quoted as ±5% of TDP) was not confirmed from an NVIDIA document in this session.

## 4. A good experimental protocol, and existing protocols (MLPerf Power, SPECpower, Green500/EEHPC)

### Takeaway
MLPerf Inference Power already defines the core: AC wall power through a SPEC PTDaemon-certified analyser, fixed measurement ranges, and measurement over the active workload window. The audit's question needs a protocol that adds simultaneous in-band GPU/CPU telemetry, an idle baseline, and a load sweep (SPECpower-style graduated load levels).

### Cited Findings
- MLPerf Inference Power: the analyser must be SPEC PTDaemon-certified (most submitters use Yokogawa). Current is measured in series and voltage in parallel on the system's AC input. A ranging run in auto mode finds ranges, then the scored run uses fixed ranges (auto mode is not allowed in testing runs). — [MLCommons power docs](https://docs.mlcommons.org/inference/power); [MLCommons CK tutorial](https://github.com/mlcommons/ck/blob/master/docs/tutorials/mlperf-inference-power-measurement.md)
- In MLPerf Power, a Director machine talks to the analyser through PTDaemon. Measurement covers the active portion of the workload. Scales from microwatts to megawatts. — [MLPerf Power paper, arXiv 2410.12032](https://arxiv.org/pdf/2410.12032)
- High crest-factor current is a known ML-workload problem, handled by PTDaemon invalidation since 2024. — [SPEC](https://www.spec.org/pressreleases/2024/20240222-ptdaemon-update/)
- Practices from the NVML paper: repeat runs, run long enough to cover many 100 ms windows, and phase-shift or delay starts so that the 25 ms sampling window does not systematically miss kernel phases. These cut error by 35% on average. — [arXiv 2312.02741](https://arxiv.org/html/2312.02741v3)
- Example multi-source setup: NVML at 10 Hz, RAPL at 10 Hz, IPMI at 1 Hz, sweep request rates 1-16 req/s, other power as a residual. — [arXiv 2609.29707v1](https://arxiv.org/html/2609.29707v1)

### Inferences (proposed protocol, synthesised from the above)
1. **System under test:** at least one 8-GPU HGX/DGX (H100/H200/B200) plus one cloud-typical 1-2 GPU PCIe server. Record CPU, DIMM count, NICs, fans and PSU configuration, and firmware and driver versions.
2. **Instruments, all time-synchronised (NTP/PTP):** (a) a SPEC PTDaemon-certified AC analyser on each PSU feed, or a revenue-grade metered PDU of ±1% or better, at 1 Hz or faster for energy, plus a 10 Hz or faster trace for prefill transients; (b) NVML total-energy counter and power at 10-20 Hz per GPU, plus DCGM field logs at 100 ms; (c) RAPL package/DRAM (Intel) or AMD equivalents; (d) BMC/Redfish total and rails at 1 Hz, for cross-checking the low-cost path that providers can actually deploy.
3. **Baselines:** (i) OS idle with GPUs at idle; (ii) model loaded, KV cache allocated, no requests ("hot idle", which is what reserved serving capacity draws); (iii) GPU burn at maximum. Each held for 10 minutes or more after thermal stabilisation.
4. **Load sweep:** open-loop Poisson arrivals at 0, 5, 10, 25, 50, 75 and 100% of the maximum SLO-compliant throughput (SPECpower-style graduated levels). Also sweep fixed batch sizes (1, 8, 32, 128, max) and at least 3 input/output length mixes (prefill-heavy, decode-heavy, agentic long-context). Use 2 or more model sizes and TP degrees.
5. **Duration and repeats:** 10 minutes or more steady state per point, after warm-up. 3 or more repeats, with randomised order and start offsets to break NVML window aliasing.
6. **Analysis:** report the ratio R(u) = E_wall/E_GPU per load point. Fit P_wall = a + b·P_GPU and report a (W) and b with CIs. Report energy per output token and per request, both GPU-only and wall. Give the idle/hot-idle share separately so that fleet utilisation can be applied as a separate factor. Then apply PUE as a separate, cited multiplier.
7. **Report:** instrument model, accuracy class, calibration date, sampling rates, crest-factor handling, ambient/inlet temperature, cooling type (air or liquid; if liquid, whether pump/CDU power is inside the meter boundary), and raw time series.

### Gaps
- Not fetched in this session, so these need verification from primary documents before the writer cites them. From background knowledge: SPECpower_ssj2008 measures at 11 load levels (100% down to active idle in 10% steps) with a PTDaemon analyser and temperature sensor. The Green500/EEHPC methodology defines quality Levels 1-3 that differ in the fraction of the machine metered, whether the full run or only part of it is covered, and whether the subsystems included (for example the interconnect) are measured. Level 3 requires the full system and full run, measured with integrated energy meters.
- MLPerf's analyser sampling-rate requirement and accepted accuracy class were not confirmed.

## 5. Typical PUE and operator reporting (2025-2026)

### Takeaway
Hyperscaler fleet PUE is about 1.08-1.17. Google reports 1.09 (2025), Microsoft 1.17 (FY2025, owned data centres) or 1.12 (2024, different scope), AWS 1.14-1.15 (2024). Meta's 2025-2026 value was not confirmed, and CoreWeave publishes no PUE/ESG data. Scope (owned vs leased, design vs measured, trailing 12 months vs annual) varies between operators.

### Cited Findings
- Google fleet-wide trailing PUE of 1.09 for 2025. The 2026 environmental report (covering 2025) was published 30 June 2026. — [Google data centers](https://www.datacenters.google/operating-sustainably); [Google 2026 Environmental Report blog](https://blog.google/company-news/outreach-and-initiatives/sustainability/2026-environmental-report/)
- The Gemini paper used fleet PUE 1.09 and a campus-level PUE. Data-centre overhead was 8% of per-prompt energy. — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- Microsoft: 1.17 average (FY2025, fully owned data centres) according to Trellis/ComputerWeekly. A 2024 fleet PUE of 1.12 appears in the ICEF roadmap, so scope and year differ. — [Trellis](https://trellis.net/article/ai-threatens-big-tech-clean-energy-agenda/); [ComputerWeekly](https://www.computerweekly.com/opinion/AI-energy-and-the-new-rules-of-cloud-sustainability-competition); [ICEF 2025](https://icef.go.jp/wp-content/themes/icef_new/pdf/roadmap/2025/14_CHAPTER%20%E2%85%A5%20%E2%80%93%20%20Text%20Box%20INDUSTRY%20INITIATIVES.pdf)
- AWS: 1.15 global fleet for 2024 (ICEF), or 1.14 (Trellis). Amazon did not disclose total electricity in its 2025 report. — [ICEF](https://icef.go.jp/wp-content/themes/icef_new/pdf/roadmap/2025/14_CHAPTER%20%E2%85%A5%20%E2%80%93%20%20Text%20Box%20INDUSTRY%20INITIATIVES.pdf); [Trellis](https://trellis.net/article/ai-threatens-big-tech-clean-energy-agenda/)
- Meta: Koomey's comparison ranks Meta lowest on combined PUE and WUE among the top-20 operators. No specific 2025-2026 number was found in this session. Meta's 2026 report was expected later in 2026 as of July. — [Koomey blog](https://www.koomey.com/koomey_blog/reviewing-fleet-average-onsite-water-and-infrastructure-energy-efficiency-for-the-top-twenty-global-data-center-operators/); [Axios](https://axios.com/2026/07/10/ai-big-tech-transparency-electricity-water-use)
- CoreWeave publishes no ESG data. — [Computing.co.uk 2026](https://www.computing.co.uk/research/2026/ai-cloud-boom-who-is-counting-the-cost)
- Google's electricity use grew 37% in 2025. — [DCD](https://www.datacenterdynamics.com/en/news/googles-electricity-use-grew-37-percent-in-2025-largest-annual-rise-to-date/)

### Inferences
- For a carbon estimator, PUE should be provider-specific and dated. For neoclouds and colocation without disclosure, use a range (for example 1.2-1.5, the industry average range; not sourced here, see Gaps) rather than hyperscaler values.
- Because PUE ≈ 1.1 contributes far less than the server/GPU step (about 1.4-1.8x) and the idle-capacity step (about 1.1-1.3x), the audit is right to prioritise measuring the server multiplier.

### Gaps
- Meta's exact fleet PUE for 2024-2025 and AWS's 2025 PUE were not confirmed from primary reports.
- An industry-average PUE (for example the Uptime Institute survey, about 1.5-1.6) was not fetched.
- CoreWeave, Lambda, Nebius and Oracle AI-cluster PUE values were not found.
