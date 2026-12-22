# Embodied (manufacturing) carbon and lifetime for Google TPUs (v4 to Ironwood), with NVIDIA and HBM cross-checks — as of 10 Dec 2026

Scope: per-chip cradle-to-gate and cradle-to-grave kg CO2e, the system boundary behind each figure, CCI values, and the lifetime assumptions needed to spread manufacturing emissions across requests. The project currently uses v4 693, v5e 402, v5p 1,101 and v6e 692 kg (all-in, 6-yr life) in `data/provider_hardware.json` (`embodied_includes_host_and_dc: true`, `server_embodied_kg: 0`). Ironwood is not modelled.

## Q1. Are the arXiv 2502.01671 figures and boundaries right? What is included, how does embodied split against operational, and what are the CCI values?

### Takeaway
The four project values are correct, and the paper also gives v4i at 386 kg. They are **cradle-to-grave embodied** values per TPU chip over a 6-year life. Each one is a machine total divided by its chips: the chip's own manufacture and transport, plus that chip's share of the host CPU tray and of data-centre construction. They **exclude rack, shelf, network equipment and auxiliary storage/compute**. Under market-based accounting embodied is about 20–26% of lifetime emissions; under location-based accounting it is about 9–11%. Only one arXiv version exists (v1, 1 Feb 2025).

### Cited Findings
- **Versions and authors:** arXiv 2502.01671 has one version, v1, submitted 1 Feb 2025 by Schneider, Xu, Benecke, Patterson, Huang, Ranganathan and Elsworth (Google). There is no v2 as of Dec 2026. The abstract says "CCI improves 3x from TPU v4i to TPU v6e". — [arXiv abs](https://arxiv.org/abs/2502.01671)
- **Embodied totals and breakdown, kg CO2e per chip over 6 years:**

  | | v4i | v5e | v6e (Trillium) | v4 | v5p |
  |---|---|---|---|---|---|
  | Embodied total | 386 | 402 | 692 | 693 | 1,101 |
  | – TPU mfg + transport | 208 | 238 | 323 | 366 | 585 |
  | – CPU/host mfg + transport (per-chip share) | 119 | 106 | 260 | 210 | 299 |
  | – DC construction (per-chip share) | 59 | 59 | 109 | 117 | 218 |
  | Operational, market-based / location-based | 1,166 / 3,137 | 1,154 / 3,104 | 2,141 / 5,759 | 2,301 / 6,187 | 4,288 / 11,532 |

  The components sum exactly to the totals (for example v6e: 323 + 260 + 109 = 692). — [arXiv 2502.01671 HTML, Table/§results](https://arxiv.org/html/2502.01671v1)
- **CCI, gCO2e per 10^18 FLOP (EFLOP), 2023 fleet data:**

  | | v4i | v5e | v6e | v4 | v5p |
  |---|---|---|---|---|---|
  | Embodied | 114 | 103 | 38 | 79 | 58 |
  | Operational, market-based / location-based | 346 / 929 | 295 / 793 | 118 / 316 | 263 / 709 | 225 / 605 |

  — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1)
- **Specs and measured power (Table 1):** v6e peak 918 BF16 TFLOP/s, 32 GiB HBM, mean 2,173 W per machine and 153 W per TPU excluding host, 0.86 kWh per EFLOP. v5e: 197 TFLOP/s, 16 GiB HBM2E, 66 W/TPU. v5p: 459 TFLOP/s, 96 GiB HBM2E, 331 W/TPU. v4: 275 TFLOP/s, 32 GiB, 164 W/TPU. — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1)
- **Functional unit and boundary:** "one AI computer" is one or more accelerator trays plus one host tray. Rack, shelf, network equipment and auxiliary compute/storage are excluded. Included: DC cooling overhead (PUE 1.10), DC construction (amortised over 20 years, under 5% of lifecycle), Scope 1 (backup fuel, refrigerant leakage), transport and end-of-life. A recycling credit of up to 4% of embodied is mentioned but not claimed. Per-chip values include the full machine, CPU included. Versatile servers hold 8 TPUs and performance servers hold 4. — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1)
- **Lifetime:** 6 years for AI machines. — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1)
- **Electricity factors:** Google 2023 location-based 366 gCO2e/kWh, market-based 135, 24/7 hourly CFE-matched 212. — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1)
- **Memory share:** TPU HBM plus host DRAM average about 38% of manufacturing emissions. v5p HBM emissions rose 95% over v4 while HBM capacity tripled. — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1)
- **LCA tooling:** ISO 14040/14044, GHG Protocol and IPCC AR5 GWP100. Fab modelled with imec.netzero plus proprietary back-end and packaging parameters. Other parts modelled in LCA for Experts with Sphera and ecoinvent data. Chips and PCBAs are shipped by air freight. — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1)
- **Operational share:** Google's companion blog (6 Feb 2025) says "operational electricity emissions comprise the vast majority (70%+) of a Google TPU's lifetime emissions", with "a 3x improvement in the CCI of our TPU chips over 4 years, from TPU v4 to Trillium". — [Google Cloud blog, Patterson & Ranganathan, 6 Feb 2025](https://cloud.google.com/blog/topics/sustainability/tpus-improved-carbon-efficiency-of-ai-workloads-by-3x)
- **Journal version:** The method was later published as an August 2025 technical report in IEEE, *An Introduction to Life-Cycle Emissions of Artificial Intelligence Hardware*, which introduces propensity-score weighting for duty cycle. Google's 2026 posts cite it as the CCI definition. — [IEEE Xplore 11097303](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=11097303); [Google Cloud Ironwood blog](https://cloud.google.com/blog/topics/systems/ironwood-tpus-deliver-37x-carbon-efficiency-gains)

### Inferences
- **Embodied share of lifetime, derived from the table:** market-based about 25% (v4i), 26% (v5e), 24% (v6e), 23% (v4) and 20% (v5p). Location-based about 9–11%.
- **Per-chip amortisation rates over 6 years (52,596 h):** v5e about 7.6 g CO2e per chip-hour, v6e about 13.2, v4 about 13.2, v5p about 20.9. These are allocated-time rates, not utilised-FLOP rates.
- **Implied lifetime utilised compute:** embodied kg ÷ embodied CCI. For v5p, 1,101,000 g ÷ 58 = about 19,000 EFLOP over 6 years, about 100 TFLOP/s sustained, or about 22% of the 459 TFLOP/s peak. For v6e, 692,000 ÷ 38 = about 18,200 EFLOP, about 96 TFLOP/s, or about 10% of the 918 TFLOP/s peak. These utilisation levels are embedded in the CCI figures. If the estimator uses CCI directly, it inherits Google's fleet utilisation. If it uses kg ÷ lifetime × allocated seconds, it does not.
- **Host double-counting:** about 15–38% of each per-chip figure is host CPU tray, so adding `SERVER_EMBODIED_KG` on top would double-count. The current `server_embodied_kg: 0` is correct.
- **Rack and network:** rack, shelf and network are genuinely outside Google's boundary. A small network/rack uplift is defensible for TPUs, but `embodied_includes_host_and_dc: true` currently skips the whole `INFRA_EMBODIED_UPLIFT_BAND` (1.25–1.40). That band also covers DC building and would double-count it. If an uplift is wanted, it should be a smaller network/rack-only factor; no source for its size was found.
- **Machine-level v6e embodied:** about 692 × 8 = about 5.5 t, assuming an 8-chip versatile machine.

### Gaps
- Per-component LCA detail (HBM vs logic die vs PCB within "TPU mfg") is only in Figure 4, which is an image. It was not extracted.
- I could not access the IEEE Micro (Aug 2025) full text, so I could not check whether its per-chip values differ from arXiv v1.
- Trillium's HBM type is listed as "N.A." in the paper.

## Q2. Has Google published an LCA or CCI for Ironwood? Which chip is the "3.7x vs v5p" claim about? Is there an updated paper?

### Takeaway
Yes, but only as CCI ratios and shares, not kg per chip. "3.7x better CCI than TPU v5p" refers to **Ironwood (TPU v7)**. It compares performance-optimised TPU against performance-optimised TPU, using January 2026 fleet data and Google's 2024 carbon intensity. The 2026 Environmental Report (June 2026) repeats it and shows the numbers only as a chart. A June 2026 IEEE Micro paper (arXiv 2606.15870) adds that Ironwood's embodied CCI is about 3.8x better than v5p's, and states that Ironwood's **absolute embodied CO2e is higher than v5p's**. No Ironwood kg figure is published.

### Cited Findings
- **The claim:** "approximately 3.7x improvement in Compute Carbon Intensity (CCI) compared to TPU v5p", described as "the previous generation of performance-optimized TPUs". It builds on a 1.2x CCI gain from v4 to v5p. Data were "measured in January 2026". "Fleetwide measurements demonstrate a 5x improvement in utilized FLOPs across generations, from TPU v5p to Ironwood." — [Google Cloud blog, Huang & Patterson, Apr 2026](https://cloud.google.com/blog/topics/systems/ironwood-tpus-deliver-37x-carbon-efficiency-gains)
  - The date is 7 April 2026 per the English page fetch. A search snippet of the Japanese version said 20 April 2026.
- **Updated CCI for versatile TPUs (January 2026 data):** "TPU v5e achieved a 43% reduction in total CCI over 15 months, dropping to 228 gCO2e/EFLOP… driven by a 72% increase in average utilization." "Trillium saw a 20% reduction in total CCI… to 125 gCO2e/EFLOP." These are market-based totals. — [Google Cloud blog, Apr 2026](https://cloud.google.com/blog/topics/systems/ironwood-tpus-deliver-37x-carbon-efficiency-gains)
- **Updated method:** January 2026 snapshot, one-month fleet power sample, **Google 2024** fleet carbon intensity (the 2025 paper used 2023), and DC construction from Google's 2024 footprint. The functional unit and exclusions are unchanged: one AI computer, with rack, shelf, network and auxiliary compute/storage excluded. Duty cycles are balanced with propensity-score weighting. — [Google Cloud blog](https://cloud.google.com/blog/topics/systems/ironwood-tpus-deliver-37x-carbon-efficiency-gains); [Google 2026 Environmental Report, endnotes 26–27](https://sustainability.google/reports/google-2026-environmental-report/)
- **IEEE Micro / arXiv 2606.15870** (Jouppi, Lakshmanamurthy, Young, Patterson; submitted 14 June 2026, IEEE Micro Jul/Aug 2026):
  - "TPU v5p is 1.1x better for operational and overall CCI than TPU v4, and 1.3x for embodied CCI. Ironwood has a much bigger operational jump of ~3.7x… and ~3.8x for embodied."
  - "Embodied emissions are amortized over six year lifetimes for all TPUs. While the absolute embodied CO2e is higher for Ironwood vs TPU v5p and higher for TPU v5p vs TPU v4, the… CCI is lower because the newer TPUs are so much faster."
  - "Operational CCI is ~75% of overall CCI for all three TPUs" (market-based).
  - Location-based "would raise operational CCI to 793, 712, and 195 gCO2e/EFLOP" (v4, v5p, Ironwood), and "Ironwood's embodied CCI would drop from ~23% to ~8% of total emissions."
  - "TPU v5p's CCI is 265✕10^-18 gCO2e" per FLOP, that is 265 gCO2e/EFLOP market-based in the 2026 update.

  — [arXiv 2606.15870](https://arxiv.org/abs/2606.15870) (PDF text extracted locally)
- **Ironwood specs from the same paper (Table 1):** 2,307 BF16 / 4,614 FP8 peak TFLOPS, 8 stacks of HBM3E with 192 GiB at 7,300 GB/s, 4 TPUs per CPU host, 9,216-chip pod, liquid cooled. Relative pod TFLOPS/W (TDP) is 29.3 vs 5.2 for v5p. — [arXiv 2606.15870](https://arxiv.org/abs/2606.15870)
- **Error in the paper:** it says ~3.14e23 FLOP × 265e-18 g = "~83 million metric tons" for GPT-3 training. The product is 8.3e7 g, about **83 t**. Do not cite that sentence. — [arXiv 2606.15870](https://arxiv.org/abs/2606.15870)
- **2026 Environmental Report** (11th report, published June 2026, covering 2025):
  - "We've since updated that analysis and included Ironwood, which demonstrated an approximately 3.7x improvement in Compute Carbon Intensity compared to TPU v5p, the previous generation of performance-optimized TPUs (Figure 3)."
  - Figure 3 is a stacked chart of v4i, v5e, Trillium, v4, v5p and Ironwood. Its layers are manufacturing, DC construction, transportation and energy (direct and indirect). The values are in the graphic only.
  - The report also says Ironwood is "nearly 30 times more power efficient than our first Cloud TPU from 2018" and has "double the performance-per-watt" of Trillium. TPU 8t/8i give "up to two times better performance-per-watt over Ironwood".

  — [Google 2026 Environmental Report PDF](https://sustainability.google/files/1699a2e19277e478b38a659f00cb38398a836e8c/download-1699a2e1.pdf)

### Inferences
- **Ironwood CCI (derived, medium confidence):**
  - Location-based: operational 195 plus embodied E, with E = 8% of the total, gives E ≈ 17 gCO2e/EFLOP.
  - Cross-check: v5p total 265 ÷ 3.7 ≈ 72 market-based total, and 23% of 72 ≈ 16.5.
  - So Ironwood is about **17 embodied plus about 55 operational, about 72 gCO2e/EFLOP total (market-based)**, and v5p's embodied is about 63–66 in the 2026 data.
- **Ironwood kg per chip (rough):** if utilised FLOPs per chip are about 5x v5p (blog) and embodied CCI is about 3.8x lower (paper), embodied kg ≈ v5p × 5/3.8 ≈ 1,101 × 1.3 ≈ **1,450 kg per chip, all-in**, on the same boundary and 6-yr life. The range is roughly 1,200–1,700 kg, because the 2026 v5p embodied value and the meaning of "5x utilized FLOPs" (rate vs lifetime total) are uncertain. This agrees with the paper's statement that Ironwood's absolute embodied CO2e is above v5p's. Ironwood also has 2x v5p's HBM (192 vs 96 GiB). It is an estimate, not a Google figure.
  - In estimator terms that is about 27 g CO2e per chip-hour over 6 years.
- **What the 3.7x compares:** Ironwood vs v5p, not vs Trillium. Trillium's own 2026 total is 125 gCO2e/EFLOP, so Ironwood (about 72) is roughly 1.7x better than Trillium on CCI under these fleet conditions.
- **Data vintages:** the 2026 updates use different data (Jan 2026 utilisation, 2024 carbon intensity) from the 2025 paper (2023 data). The 2025 per-chip kg values are still the only published absolute embodied numbers. Mixing 2025 kg values with 2026 CCI values is a data-vintage mismatch.

### Gaps
- No per-chip kg CO2e for Ironwood, Trillium (updated) or TPU 8t/8i has been published. The Figure 3 bar values in the Environmental Report and Figure 6 in 2606.15870 are images; I did not read numeric values off them.
- No updated arXiv version of 2502.01671 exists. The IEEE Micro (Aug 2025) version was not readable.
- TPU 8t/8i (announced 2026) have no LCA or CCI data.

## Q3. What do NVIDIA H100/B200 (ISO 14067 PCFs) and HBM per GB show as a cross-check?

### Takeaway
NVIDIA's PCFs are **cradle-to-gate, baseboard only**. They exclude host, rack, DC, use and end-of-life. Per GPU: H100 is 164 kg and B200 is 284 kg. HBM is about 0.78–0.85 kg CO2e/GB from those PCFs. Google's "TPU mfg + transport" component (208–585 kg) is the like-for-like comparison, not the all-in totals. No GB300, B300 or Rubin absolute PCF has been published.

### Cited Findings
- **HGX H100 baseboard (8 GPUs, 640 GB HBM3):** 1,312 kg CO2e cradle-to-gate. HBM 42% (546 kg), ICs 25%, thermal 18%, assembly 8.6%, transport 0.4%. Primary data covers more than 92% of the product by weight. — [NVIDIA HGX H100 PCF Summary](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf)
- **HGX B200 baseboard (8 GPUs × 180 GB HBM3E):** 2,274 kg CO2e cradle-to-gate. Memory 1,123 kg (49%), ICs 643 kg (28%), thermal 267 kg (12%), electromechanical 47, PCB 26, assembly 5.6%, transport 0.3%. Use and end-of-life are "intentionally" excluded. ISO 14067, done by WSP, using imec.netzero, ecoinvent 3.10 and Sphera 2024 databases. The file's metadata date is July 2025. — [NVIDIA HGX B200 PCF Summary](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf)
- **NVIDIA embodied intensity:** 0.66 gCO2e/EFLOP (H100) falling to 0.50 (B200), FP16 basis, a 24% drop. — [NVIDIA developer blog](https://developer.nvidia.com/blog/nvidia-hgx-b200-reduces-embodied-carbon-emissions-intensity)
  - Note: NVIDIA's metric divides by **peak** FLOPs. It is not comparable to Google's CCI, which divides by **utilised** FLOPs over the lifetime and includes host and DC.
- **GB300 board:** NVIDIA says its cradle-to-gate PCF uses 91% primary data and came in 77% below a spend-based estimate. **No absolute kg is given.** ICs plus memory are 55–82% of data-centre product footprints. — [NVIDIA AI-assisted PCF case study, ©2026](https://www.nvidia.com/en-us/case-studies/ai-assisted-product-carbon-footprint/)
- **Other HBM estimates:** EcoServe uses about 0.24 kg CO2e/GB for HBM3e and 0.28 for HBM2, about 3x lower than the NVIDIA PCF-implied value. — [EcoServe arXiv 2502.05043](https://arxiv.org/pdf/2502.05043)

### Inferences
- **HBM intensity from the PCFs:** B200 1,123 kg ÷ 1,440 GB ≈ **0.78 kg/GB**. H100 546 ÷ 640 ≈ **0.85 kg/GB**. The "Memory" category may include small non-HBM memory.
- **Ironwood HBM at the same intensity:** 192 GiB (about 206 GB) × 0.78 gives about 160 kg for HBM alone. v5p's 96 GiB gives about 80 kg.
- **Like-for-like with NVIDIA:** Google's TPU-only manufacturing plus transport is v5e 238, v6e 323, v5p 585 kg. These are cradle-to-grave and include end-of-life (small). They sit in the same range as H100 (164) and B200 (284) per GPU, with v5p higher.
- **All-in comparison:** Google's all-in per-chip values are about 1.7–2.1x the chip-only component, because of host and DC.

### Gaps
- No public PCF exists for GB200, GB300, B300, Rubin or AMD Instinct. No primary-data HBM LCA from SK hynix, Samsung or Micron was found.

## Q4. How does Google account for server and accelerator useful life (6 years), and did anything change in 2025–2026?

### Takeaway
The 6-year life is consistent across sources. Alphabet depreciates servers and network equipment over 6 years: it moved from 4 to 6 years in January 2023 and did not change this in the FY2025 10-K. Google's LCA papers and the 2026 Environmental Report also use 6 years. I found no 2026 change.

### Cited Findings
- **Alphabet 10-K history:**
  - FY2021: servers moved from 3 to 4 years, certain network equipment from 3 to 5 years.
  - January 2023: servers and certain network equipment moved to 6 years, with about $3.4B lower 2023 depreciation.
  - FY2024 and FY2025 10-Ks still state 6 years.

  — [Alphabet FY2025 10-K](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm); [FY2023 10-K](https://www.sec.gov/Archives/edgar/data/1652044/000165204424000022/goog-20231231.htm); [FY2021 10-K](https://www.sec.gov/Archives/edgar/data/1652044/000165204422000019/goog-20211231.htm); [DCD on the 2023 change](https://datacenterdynamics.com/en/news/google-increases-server-life-to-six-years-will-save-billions-of-dollars)
  - These 10-K details come from search-result summaries. I did not open the 10-K text itself.
- **LCA lifetimes:** the 2025 paper uses a 6-year life for AI machines. The 2026 paper (2606.15870) amortises embodied emissions "over six year lifetimes for all TPUs". — [arXiv 2502.01671](https://arxiv.org/html/2502.01671v1); [arXiv 2606.15870](https://arxiv.org/abs/2606.15870)
- **2026 Environmental Report:**
  - Its avoided-emissions calculations use "an assumed six-year machine lifespan" (endnotes 151 and 153).
  - Its Fleet Deployment Sustainability programme, which harvests and reuses parts and pools capacity, avoided about 1.5 MtCO2e in 2025. Those figures are not independently verified.
  - Scope 3 Category 2 (capital goods) plus Category 11 was 7,634,000 tCO2e, 53% of ambition-based emissions.

  — [Google 2026 Environmental Report PDF](https://sustainability.google/files/1699a2e19277e478b38a659f00cb38398a836e8c/download-1699a2e1.pdf)

### Inferences
- Six years is an **accounting/LCA convention**, not a measured TPU retirement age. Component harvesting may extend effective life for parts. Rapid generation turnover may shorten frontier-serving life for chips, though older TPUs (v5e, v4) stay in fleet service. A 4–6-year band, as in `LIFETIME_YEARS_BAND`, remains reasonable for sensitivity. For Google, 6 years matches all of Google's own sources.
- **Per-request amortisation:** g per request = (kg_chip × 1000 / (6 × 8,766 × 3,600 s)) × chip-seconds allocated to the request. For v6e that is about 3.66 mg per chip-second. If Google's CCI is used instead, embodied per request = embodied CCI × utilised FLOPs. For v6e that is 38 g per EFLOP under 2023 data; for Ironwood it is about 17 g/EFLOP (derived).

### Gaps
- No public measured retirement-age data for TPU generations was found. The 10-K figures were confirmed via search summaries, not direct reading of the filings.
