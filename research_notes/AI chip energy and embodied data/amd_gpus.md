# AMD Instinct GPUs: inference energy, power and embodied carbon (as of 10 Dec 2026)

Scope: MI300X, MI325X, MI355X (and MI350X), MI450-series / MI455X in the Helios rack. Research done 10 Dec 2026. Vendor claims are labelled "AMD claim". Figures marked "derived" were computed in these notes, not by the source.

> **Correction, 24 December 2026.** AMD data is not limited to provisioned power. `data/inferencex_power.json` has 19 AMD rows built from measured GPU power. They cover the GPUs only. No whole-server reading for an AMD data-centre GPU was found.

## 1. Measured energy per output token (MI300X / MI325X / MI355X / MI450)

### Takeaway
No AMD part has a published, directly measured joules-per-token figure from MLPerf Power or ML.ENERGY. The only usable per-token energy data is InferenceX. It gives tokens/s per MW of provisioned all-in power, which converts to J/token. On Llama 3.3 70B FP8 at 8k/1k, this works out to about 0.47 J/token for MI355X and 0.76 J/token for MI300X at roughly 36 tok/s/user. B200 comes in at about 0.26 J/token on the same basis. Nothing is published for MI450/MI455X.

### Cited Findings
- InferenceX, Llama 3.3 70B, 8k/1k, fp8. The page says the values are "interpolated from real benchmark data". It gives no data date (footer © 2026) and no framework. MI300X vs MI355X — [InferenceX MI300X vs MI355X](https://inferencex.semianalysis.com/compare/llama-3-3-70b-mi300x-vs-mi355x)
  - 36 tok/s/user: MI300X 1,823 tok/s/chip and 1,311,463 tok/s/MW; MI355X 4,443 tok/s/chip and 2,125,962 tok/s/MW
  - 58 tok/s/user: MI300X 1,144 tok/s/chip and 823,315 tok/s/MW; MI355X 2,735 tok/s/chip and 1,308,691 tok/s/MW
  - 80 tok/s/user: MI300X 679 tok/s/chip and 488,526 tok/s/MW; MI355X 1,225 tok/s/chip and 586,278 tok/s/MW
  - $/M tokens at 36 tok/s/user: MI300X $0.14, MI355X $0.094
- InferenceX, Llama 3.3 70B fp8, B200 vs MI355X — [InferenceX B200 vs MI355X](https://inferencex.semianalysis.com/compare/llama-3-3-70b-b200-vs-mi355x)
  - 37 tok/s/user: B200 6,594 tok/s/chip and 3,855,848 tok/s/MW; MI355X 4,326 tok/s/chip and 2,069,965 tok/s/MW
  - 61 tok/s/user: B200 4,854 and 2,838,777; MI355X 2,613 and 1,250,014
  - 85 tok/s/user: B200 3,538 and 2,068,956; MI355X 1,060 and 507,051
- Other InferenceX model pairs, B200 vs MI355X (from search snippets, not opened in full):
  - Kimi K2.x 1T at about 38 tok/s/user: B200 about 7.04M tok/s/MW, MI355X about 1.92M tok/s/MW — [InferenceX Kimi](https://inferencex.semianalysis.com/compare/kimi-k26-b200-vs-mi355x)
  - MiniMax M2.x at about 37 tok/s/user: B200 about 6.1M, MI355X about 2.56M tok/s/MW — [InferenceX MiniMax](https://inferencex.semianalysis.com/compare/minimax-m27-b200-vs-mi355x)
  - GLM 5.3 744B at about 203 tok/s/user: B200 about 2.47M, MI355X about 2.02M tok/s/MW, with per-chip throughput tied (4,221 vs 4,223 tok/s) — [InferenceX GLM 5.3](https://inferencex.semianalysis.com/compare/glm-5-3-b200-vs-mi355x)
  - InferenceX caveat: comparing disaggregated and aggregated configs on J/token is "not apples-to-apples". Disaggregated results are reported per decode or prefill chip.
- SemiAnalysis InferenceX v2: "Nvidia GPUs also dominate when it comes to energy efficiency, with much lower all-in provisioned picoJoules of energy per token across all workloads" — [SemiAnalysis InferenceX v2](https://newsletter.semianalysis.com/p/inferencex-v2-nvidia-blackwell-vs)
- MLPerf Inference: AMD's v6.0 round (April 2026) was entirely MI355X and passed 1M tok/s on Llama 2 70B (Server and Offline) and GPT-OSS-120B (Offline). It also included a heterogeneous MI300X+MI325X+MI355X entry. These are throughput results, not power results — [AMD MLPerf 6.0 blog](https://amd.com/en/blogs/2026/amd-delivers-breakthrough-mlperf-inference-6-0-results.html); [ROCm v6.0 tech dive](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-inference-v6.0/README.html)
- MLPerf Inference v6.1: AMD submitted MI355X, MI350X and a new MI350P PCIe card across six model families. It claims 95% scale efficiency at 72 GPUs on GPT-OSS-120B (AMD claim, throughput only) — [AMD MLPerf 6.1 blog](https://www.amd.com/en/blogs/2026/amd-delivers-its-broadest-mlperf-inference-6-1-submission.html)
- MLPerf Power participation is sparse. In v5.1 there were only two power submissions (Lenovo data centre and GATEOverflow edge), and neither was AMD — [HPCwire, Sep 2025](https://www.hpcwire.com/aiwire/2025/09/09/mlcommons-releases-new-mlperf-inference-v5-1-benchmark-results/)
- ML.ENERGY: the leaderboard's `gpu` column is documented as an "NVIDIA GPU model name", and measurement uses Zeus. I found no AMD entries — [ML.ENERGY leaderboard docs](https://huggingface.co/spaces/ml-energy/leaderboard/blob/main/docs/leaderboard.md); [ML.ENERGY Benchmark paper](https://arxiv.org/abs/2505.06371)
- AMD claims, not energy figures:
  - MI355X up to 1.3x B200 throughput on Llama 3.1 405B (vLLM) and 1.2x on DeepSeek R1 (SGLang) — [AMD MI350 blog](https://www.amd.com/en/blogs/2025/amd-instinct-mi350-series-game-changer.html)
  - June 2026 DeepSeek post citing InferenceX for "leading per-GPU throughput" — [AMD DeepSeek MI355X](https://amd.com/en/developer/resources/technical-articles/2026/amd-instinct-mi355x-gpu-sets-a-new-bar-for-deepseek-inference.html)

### Inferences
- Conversion: J/token = 1e6 / (tok/s/MW). All J/token values below are derived.
  - Llama 3.3 70B fp8 8k/1k, MI300X: 0.76 (36 tok/s/user), 1.21 (58), 2.05 (80)
  - Same model, MI355X: 0.47 (36), 0.76 (58), 1.71 (80). The B200-comparison page gives 0.48, 0.80 and 1.97 at 37, 61 and 85 tok/s/user.
  - Same model, B200: 0.26 (37), 0.35 (61), 0.48 (85)
  - Kimi 1T at about 38 tok/s/user: MI355X about 0.52 J/token, B200 about 0.14
- Implied provisioned all-in power per GPU, derived as (tok/s/chip ÷ tok/s/MW) × 1e6. The figures are consistent across pages:
  - MI300X ≈ 1,390 W
  - MI355X ≈ 2,090 W
  - B200 ≈ 1,710 W
  - These are facility-level "all-in" provisioned figures (GPU, host, network, cooling/PUE), not board power. Before mixing them with board-TDP-based estimates, check that the estimator's InferenceX ingest already uses this basis.
- MI355X roughly halves J/token against MI300X at low interactivity (about 1.6x better at 36 tok/s/user). The gap shrinks at high interactivity (about 1.2x at 80 tok/s/user).
- Against B200, MI355X is 1.8x to 4x worse on J/token for most models. GLM 5.3 is the exception, at about 1.2x.
- MI325X: I found no InferenceX comparison page in this session. Interpolating between MI300X and MI355X is a weak option; better to read the InferenceX MI325X sweep directly if the estimator already has it.

### Gaps
- No measured J/token from MLPerf Power for any AMD Instinct part as of Dec 2026. I did not query the MLCommons results database directly, so an AMD power entry in v6.0 or v6.1 cannot be fully excluded.
- No MI450/MI455X energy-per-token data, measured or vendor-claimed.
- InferenceX pages give no data date or framework version. Values are interpolated.

## 2. TDP / board power and rack power; availability

### Takeaway
Board power is official for the earlier parts: MI300X 750 W, MI325X 1,000 W, MI350X 1,000 W (air), MI355X 1,400 W (direct liquid cooling).

AMD has not published a TDP for MI455X. The Register reports it at more than 3x MI300X power, which implies at least about 2.25 kW (derived). The only Helios rack power figure is a Schneider Electric reference design for racks of up to 246 kW.

Timing: Helios/MI455X launched at Advancing AI in July 2026. Oracle (Q3 2026), OpenAI (H2 2026) and Azure (H2 2026, unconfirmed) are ramping deployments, and Anthropic's first 1 GW is due H1 2027.

### Cited Findings
- MI300X: 750 W and up to 2.6 PFLOPS dense FP8 — [The Register, 20 Aug 2026](https://www.theregister.com/systems/2026/08/20/amd-inches-closer-to-its-goal-of-making-ai-suck-less-energy-5289990)
- MI325X: 1,000 W board power; MI355X: 1,400 W; the 8-GPU MI355X platform is direct liquid cooled — [Featherless blog, 4 Dec 2026](https://featherless.ai/blog/rocm-vs-cuda-mi325x-mi355x)
- MI350X is 1,000 W and air-cooled; MI355X is 1,400 W typical board power with DLC. AMD's MI355X datasheet ties 1,400 W to the liquid-cooled option. An air-cooled MI355X option exists at lower power, but I did not find its exact wattage — [AMD MI355X product page](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html); [AMD MI355X brochure (PDF)](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi355x-gpu-brochure.pdf); [The Register, 12 Jun 2025](https://www.theregister.com/2025/06/12/amd_mi355x/)
- Rack density: liquid-cooled MI355X racks hold up to 128 GPUs; air-cooled solutions top out at 64 GPUs — [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/amd-announces-mi350x-and-mi355x-ai-gpus-claims-up-to-4x-generational-gain-up-to-35x-faster-inference-performance)
- MI455X (the Helios GPU), per ITPro on 23 Jul 2026 (Advancing AI 2026) — [ITPro](https://www.itpro.com/uk/infrastructure/amd-advancing-ai-2026-helios-on-the-rise-with-launch-of-new-instinct-gpus)
  - 40 PFLOPS FP4, 23.3 TB/s memory bandwidth, and "423GB" HBM4 (likely a typo for 432 GB)
  - Helios rack: 72 GPUs, 260 TB/s scale-up, 6th-gen EPYC (96 cores)
  - AMD claim vs Vera Rubin NVL72: +15% AI compute, +50% memory, +50% scale-out bandwidth
  - MI455X "launched"; Helios "rolling off the production line". No TDP given.
- 432 GB HBM4 per MI455X; 31 TB HBM4 per Helios rack — [StorageReview](https://www.storagereview.com/ja/news/amd-mi455x-and-helios-432gb-hbm4-72-gpu-racks-and-a-real-answer-to-vera-rubin); [AMD Helios page](https://www.amd.com/en/products/rackscale-solutions/helios.html)
- MI455X power is ">3x" MI300X (no wattage stated), with 7.7x to 15.4x the FP performance and 2.25x the HBM of MI300X. AMD's goal-progress claim is that 2026 systems are 4x more efficient than 2024, and that two Helios racks do work that took 570 racks in 2024 (AMD assumptions) — [The Register, 20 Aug 2026](https://www.theregister.com/systems/2026/08/20/amd-inches-closer-to-its-goal-of-making-ai-suck-less-energy-5289990)
- Rack power: Schneider Electric and AMD's Helios reference design targets direct-liquid-cooled racks of up to 246 kW and clusters of up to 10.4 MW IT. Data Center Frontier said AMD had not disclosed MI450 TDP — [Data Center Frontier](https://www.datacenterfrontier.com/machine-learning/news/55399746/amd-helios-takes-ai-infrastructure-fight-to-rack-scale); [ABI Research on Advancing AI 2026 / Schneider](https://www.abiresearch.com/market-research/insight/7788238-advancing-ai-2026-amd-and-schneider-electr?hsLang=en)
- Helios is built on Meta's 2025 OCP Open Rack Wide (ORW) design — [AMD blog, Oct 2025](https://amd.com/en/blogs/2025/amd-helios-ai-rack-built-on-metas-2025-ocp-design.html)

### Inferences
- MI455X board power: at least about 2.25 kW (3 × 750 W, derived from The Register's ">3x"). This is a lower bound, not a spec.
- Helios rack: 72 × ~2.3 kW = ~165 kW for GPUs alone. Adding the CPU, NIC, switch and power-conversion overhead makes the 246 kW Schneider envelope plausible as a provisioning ceiling. Using ~200–246 kW per 72-GPU rack (about 2.8–3.4 kW all-in per GPU) is defensible but derived.
- Compared with InferenceX's implied all-in ~2.09 kW per MI355X, an MI455X all-in figure of about 3–3.4 kW is a reasonable placeholder until measurements exist.

### Gaps
- No official MI455X / MI450X TBP from AMD found. The AMD Helios MI455X PDF and the CDNA 5 whitepaper timed out on fetch: [Helios MI455X PDF](https://www.amd.com/content/dam/amd/en/documents/products/accelerators/instinct/amd-instinct-helios-mi455x.pdf), [CDNA 5 whitepaper](https://www.amd.com/content/dam/amd/en/documents/products/technologies/cdna/amd-cdna5-whitepaper.pdf). These should be checked.
- MI450X (the non-rack / 8-GPU variant) specs and status were not found.
- Exact wattage of the air-cooled MI355X configuration was not found.

## 3. AMD product carbon footprints / LCAs and defensible proxies

### Takeaway
AMD has published no product carbon footprint (PCF) or LCA for any Instinct accelerator, Instinct platform or Helios rack. It describes a cradle-to-gate PCF methodology but publishes no per-product figures. Its sustainability reporting covers efficiency goals (38x vs the 30x25 target; 20x rack-level by 2030) and corporate totals.

The most defensible proxy is NVIDIA's HGX B200 PCF: 2,274 kg CO2e per 8-GPU baseboard, about 284 kg per GPU. HBM accounts for 49% of that, so the proxy can be scaled by HBM capacity. A small silicon-area uplift for MI300-class parts follows from TechInsights.

### Cited Findings
- AMD's PCF methodology is "cradle to gate" (raw materials, manufacturing, transport). The page lists no per-product values — [AMD environmental sustainability](https://www.amd.com/en/corporate/corporate-responsibility/environmental-sustainability.html); [AMD data-center sustainability](https://www.amd.com/en/corporate/corporate-responsibility/data-center-sustainability.html)
- AMD chiplet avoided-emissions claim: about 132,000 t CO2e avoided in 2023 through 4th Gen EPYC chiplets (wafer avoidance). This is not a PCF — [AMD partner article](https://www.amd.com/en/partner/browse-by-resource/partner-insights-articles/advancing-technology-sustaining-future.html)
- 30x25 outcome: 38.5x node-level energy-efficiency gain for AI training and HPC, 2020–2025 (AMD claim), attributed to MI350 Series and 5th Gen EPYC — [AMD 30x25 blog, Jun 2025](https://www.amd.com/en/blogs/2025/amd-surpasses-30x25-goal-sets-ambitious-new-20x-rack-scale-energy-efficiency-target-for-ai-systems-by-2030.html); [AMD 2024-25 CR Report blog](https://www.amd.com/en/blogs/2025/amd-launches-2024-25-corporate-responsibility-report.html)
- Interim figure: about 28.3x in 2024 with MI300X plus EPYC 9575F — [AMD 30x25 update 2024](https://www.amd.com/en/blogs/2024/accelerating-energy-efficiency-our-latest-30x25-u.html)
- New goal: 20x rack-level AI energy efficiency, 2024–2030, using an MI300X-based 2024 rack as baseline — [AMD 30x25 blog](https://www.amd.com/en/blogs/2025/amd-surpasses-30x25-goal-sets-ambitious-new-20x-rack-scale-energy-efficiency-target-for-ai-systems-by-2030.html). Progress per AMD: about 4x by 2026 — [The Register, 20 Aug 2026](https://www.theregister.com/systems/2026/08/20/amd-inches-closer-to-its-goal-of-making-ai-suck-less-energy-5289990)
- AMD 2025-26 Corporate Responsibility Report (18 Aug 2026) — [AMD newsroom](https://newsroom.amd.com/news/scaling-impact-2025-26-corporate-responsibility-report/)
  - 38x AI/HPC node efficiency, 2020–2025
  - 30% cut in operational GHG, 2020–2025
  - Renewable electricity up from 22% to 58%
  - 82% of manufacturing suppliers sourcing renewable energy
  - Product takeback of more than 768,000 units (more than 91 t) in 2025
  - The press page has no product-level or per-product Scope 3 data. Corporate Scope 1/2/3 totals are in the CR data tables — [AMD CR data tables](https://www.amd.com/en/corporate/corporate-responsibility/cr-data-tables.html) (not extracted this session).
- TechInsights (5 Aug 2025), integrated-circuit manufacturing only, both parts at 192 GB — [TechInsights](https://www.techinsights.com/zh-tw/node/60199)
  - Silicon area: MI300X over 40 cm², Blackwell just under 20 cm²
  - Blackwell's IC manufacturing CO2e is about 20% lower than MI300X's
  - MI300X carbon intensity per cm² is about half of Blackwell's
  - Scope 2 share: 54% (MI300X) vs 59% (Blackwell)
  - Method: 90% fab utilisation, Murphy yield model, location-based Scope 2
  - No absolute kg CO2e given
- NVIDIA HGX B200 PCF (WSP, ISO 14067, more than 90% primary supplier data by weight) — [NVIDIA HGX B200 PCF Summary (PDF)](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf); [NVIDIA dev blog](https://developer.nvidia.com/blog/nvidia-hgx-b200-reduces-embodied-carbon-emissions-intensity)
  - 2,274 kg CO2e cradle-to-gate per 8-GPU baseboard
  - Materials/components 94%; HBM 49%, ICs 28%, thermal 12%
  - Assembly 5.6%, transport 0.3%
  - Embodied intensity: 0.66 gCO2e/exaflop for HGX H100 vs 0.50 for HGX B200
- An HGX H100 PCF summary also exists — [NVIDIA HGX H100 PCF Summary (PDF)](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf) (value not re-verified this session).

### Inferences
These are proxy estimates derived here. Label them as estimates in the estimator.
- Per-GPU B200 proxy: 2,274 / 8 ≈ 284 kg CO2e, including a 1/8 share of the baseboard, thermal parts and so on. HBM share ≈ 139 kg for 192 GB (≈ 0.72 kg/GB HBM3e); non-HBM ≈ 145 kg.
- HBM-scaled AMD estimates (non-HBM 145 kg + 0.72 kg/GB × HBM):
  - MI300X (192 GB): ≈ 284 kg. Adding about 25% to the IC portion for its larger silicon area (TechInsights: Blackwell ≈ 20% lower) gives ≈ 300 kg.
  - MI325X (256 GB): ≈ 330 kg
  - MI355X (288 GB, per the [AMD MI355X page](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)): ≈ 355 kg
  - MI455X (432 GB HBM4): ≈ 460 kg before any uplift for HBM4 or the larger 2-nm/3-nm compute die. A ±30% band is appropriate.
- Helios rack: 72 × ~460 kg ≈ 33 t CO2e for the GPUs alone. This excludes the EPYC CPUs, NICs, switches and rack hardware.
- Per-kg-of-HBM scaling assumes HBM3E and HBM4 have similar kg CO2e/GB. HBM4 with a logic base die may be higher. This is a known weakness.

### Gaps
- No AMD Instinct PCF, platform LCA or per-product Scope 3 exists in public sources found.
- AMD's corporate Scope 3 totals (CR data tables) were not extracted.
- No independent absolute kg CO2e for MI300X; TechInsights gives relative values only.

## 4. Who serves inference on AMD at scale

### Takeaway
Large AMD inference deployments are confirmed at:
- Oracle OCI: MI355X GA in zettascale clusters of up to 131,072 GPUs; 50,000 MI450 from Q3 2026
- OpenAI: 6 GW multi-generation deal; the first 1 GW of MI450/Helios comes online from H2 2026 via partners
- Microsoft Azure: MI300X historically; Helios/MI455X announced for H2 2026, launch date unconfirmed
- Meta: validating Helios
- Anthropic: up to 2 GW of MI450 from H1 2027

Neoclouds on AMD include Vultr (MI355X), Crusoe (MI355X inference), TensorWave (Helios) and Featherless (MI325X). Featherless is an OpenRouter provider, but I did not confirm OpenRouter listings directly.

### Cited Findings
- Oracle: zettascale clusters of up to 131,072 MI355X GPUs (June 2025), later confirmed GA — [Oracle press release, 12 Jun 2025](https://www.oracle.com/news/announcement/oracle-and-amd-collaborate-to-help-customers-deliver-breakthrough-performance-for-large-scale-ai-and-agentic-workloads-2025-06-12/)
- Oracle: will be "the first hyperscaler to offer a publicly available AI supercluster powered by 50,000 AMD Instinct MI450 Series GPUs", beginning calendar Q3 2026, on Helios 72-GPU liquid-cooled racks — [Oracle press release, 14 Oct 2025](https://www.oracle.com/uk/news/announcement/ai-world-oracle-and-amd-expand-partnership-to-help-customers-achieve-next-generation-ai-scale-2025-10-14/)
- OpenAI: 6 GW multi-generation agreement (Oct 2025), first 1 GW of MI450 from H2 2026 — [TechCrunch, 6 Oct 2025](https://techcrunch.com/2025/10/06/amd-to-supply-6gw-of-compute-capacity-to-openai-in-chip-deal-worth-tens-of-billions). The 2026 update says OpenAI expects to bring Helios online "through multiple deployment partners" in H2 2026, accelerating through 2027 — [AMD newsroom, Advancing AI 2026 OpenAI update](https://newsroom.amd.com/news/aai-2026-openai-update/)
- Microsoft Azure: will deploy Helios with MI455X and EPYC "Venice" for inference on frontier models, Azure AI services and customer apps. One report names ND MI455X v7 VMs for H2 2026; others say Microsoft has given no date or regions — [AMD blog](https://www.amd.com/en/blogs/2025/Microsoft-Azure-Expanding-AI-Infra-Choice-with-AMD-Helios.html); [Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/microsoft-will-deploy-amds-helios-rack-scale-ai-accelerator-at-scale-on-azure-radeon-instinct-mi455x-and-epyc-venice-power-will-be-available-through-redmonds-cloud-infrastructure); [TechWire Asia, Jul 2026](https://techwireasia.com/2026/07/microsoft-deploys-amd-helios-ai-systems-azure/)
- Helios deployers or pledgers named at Advancing AI 2026: OpenAI, Meta, Oracle, Microsoft, Dell, HPE, Lenovo, Bull, Cisco, TensorWave — [ITPro, 23 Jul 2026](https://www.itpro.com/uk/infrastructure/amd-advancing-ai-2026-helios-on-the-rise-with-launch-of-new-instinct-gpus)
- Meta is validating Helios and 6th-gen EPYC. I found no Meta GW-scale deal. Anthropic has committed to up to 2 GW of MI450/Helios, first GW starting H1 2027 (from search result summaries of the [AMD Helios page](https://www.amd.com/en/products/rackscale-solutions/helios.html) / [Data Center Frontier](https://www.datacenterfrontier.com/machine-learning/news/55399746/amd-helios-takes-ai-infrastructure-fight-to-rack-scale); not opened in full — verify).
- Vultr: among the first clouds to offer MI355X — [AMD MI350 blog / partner quotes](https://www.amd.com/en/corporate/events/advancing-ai/2025/partner-quotes-2025.html)
- Crusoe: an Advancing AI session on serverless inference at scale on AMD — [AMD session catalog](https://www.amd.com/en/corporate/events/advancing-ai/sessions-catalog/accelerating-inference-at-scale--crusoes-experience-with-amd.html)
- Featherless.ai: runs MI325X (dedicated 8x MI325X nodes at $15,000/month; GLM 5.3 on 4x MI325X; Kimi K3 on 8–12 MI325X) alongside NVIDIA B300/B200/H100. AMD share not given — [Featherless, 4 Dec 2026](https://featherless.ai/blog/rocm-vs-cuda-mi325x-mi355x)

### Inferences
- For OpenRouter routing, Featherless is the clearest AMD-serving provider, but only partly on AMD. Most OpenRouter providers on AMD are likely on Oracle, Vultr, Crusoe or TensorWave capacity. I found no source that maps specific OpenRouter endpoints to AMD hardware.
- OpenAI and Microsoft AMD capacity is mostly 2026–2027 ramp. In Dec 2026 the AMD share of their served tokens is probably small, but it is not disclosed.

### Gaps
- No OpenRouter provider-to-hardware mapping for AMD found. Checking Featherless, DeepInfra, Lambda and others' hardware disclosures is still needed.
- No disclosed volumes of MI455X actually in service at Oracle, Azure or OpenAI as of Dec 2026.
- TensorWave and Vultr fleet sizes were not retrieved.
