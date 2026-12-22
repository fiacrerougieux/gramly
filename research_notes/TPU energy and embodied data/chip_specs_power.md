# Google TPU hardware specs and power: v4, v5e, v5p, v6e (Trillium), TPU7x (Ironwood), and TPU 8t/8i

Current as of 10 December 2026. "Official" means Google docs, blog posts or Google-authored Hot Chips slides. Anything else is labelled third-party or estimate.

## Summary spec table (per chip unless stated)

| Gen | Availability | HBM (capacity / BW) | Peak compute | Chip power | Chips per host / VM | Host vCPU / RAM | Pod size and topology | ICI per chip | Cooling |
|---|---|---|---|---|---|---|---|---|---|
| v4 | ISCA 2023 paper; Cloud GA 2022 (date not re-verified here) | 32 GiB HBM2 / 1,200 GB/s | 275 TFLOPS BF16 or INT8 | **Official, measured: 90 W min / 170 W mean / 192 W max** | 4 (slice v4-8 = 4 chips); host not stated in docs | not stated in docs | 4,096 chips, 3D torus/mesh with OCS, 64 racks; 1.1 EF/pod | 6 links; PCIe Gen3 x16 host | not stated in sources fetched |
| v5e | 2023 | 16 GiB / 819 GB/s | 197 TFLOPS BF16; 393 TOPS INT8 | Not published | 8 per host (VMs of 1/4/8 chips) | 8-chip VM: 224 vCPU / 384 GB; host DRAM 512 GiB | 256 chips, 2D torus; 50.63 PF BF16/pod | 400 GB/s bidir, 4 ports | not stated |
| v5p | Dec 2023 (not re-verified) | 96 GiB physical (95 usable) / 2,765 GB/s | 459 TFLOPS BF16 (docs also list 459 for FP8) | Not published | 4 per host/VM (ct5p-hightpu-4t) | 208 vCPU / 448 GB | 8,960 chips (140 cubes, 2,240 hosts), 3D torus; cube = 64 chips / 16 hosts | 1,200 GB/s bidir | not stated |
| v6e Trillium | Announced May 2024; GA 11 Dec 2024 | 32 GB (31.25 GiB usable) / 1,638 GB/s | 918 TFLOPS BF16; 1,836 TOPS INT8 | Not published | 8 per host (VMs 1/4/8) | 8-chip VM: 360 vCPU / 1,440 GB; host DRAM 1,536 GiB | 256 chips, 2D torus; 234.9 PF/pod | 800 GB/s bidir, 4 ports; PCIe Gen5 x8 | not stated |
| TPU7x Ironwood | Announced 9 Apr 2025; "GA in coming weeks" on 6 Nov 2025; now listed as available | 192 GiB HBM3E (8 stacks, 2 chiplets x 96 GiB) / 7,380 GB/s (7.37 TB/s) | 2,307 TFLOPS BF16; 4,614 TFLOPS FP8 | **Not published by Google.** Third-party estimates range from ~600 W to ~1 kW (low confidence) | 4 per tray, 4 per VM (tpu7x-standard-4t) | 224 vCPU / 960 GB; CPU model not stated | 256 or 9,216 chips (144 cubes), 3D torus + OCS; 42.5 EF FP8/pod; 1.77 PB HBM/pod | 1,200 GB/s bidir (6 links x 200 GB/s) | Liquid (3rd gen liquid cooling) |
| TPU 8t | Announced 22 Apr 2026; not GA as of latest sources | 216 GB HBM3e / 6,528 GB/s | 12.6 PFLOPS FP4 (FP8/BF16 not stated) | Not published; "up to 2x perf/W vs Ironwood" | 4 per tray | Arm Axion host | 9,600-chip superpod (300 racks), 3D torus; 121 EF FP4; Virgo fabric 134k+ chips | 2x Ironwood (absolute not stated) | Liquid (plus liquid-cooled optics) |
| TPU 8i | Announced 22 Apr 2026; not GA as of latest sources | 288 GB / 8,601 GB/s; 384 MB on-chip SRAM | 10.1 PFLOPS FP4 | Not published; "up to 2x perf/W vs Ironwood" | 4 per tray | Arm Axion host, "2-to-1" ratio (direction unclear) | 1,152 connected / 1,024 active chips, Boardfly topology | not stated | not stated |

## What power figures has Google officially published per TPU chip, and what do credible third parties estimate?

### Takeaway
TPU v4 is the only generation in scope with an official per-chip watt figure: 90 W min, 170 W mean and 192 W max, all measured. For v5e, v5p, v6e, Ironwood and TPU 8, Google publishes only relative perf/W claims and pod-level power, never chip watts. Third-party chip TDP figures for Ironwood disagree widely (~600 W to ~1 kW) and none is well sourced. The best-sourced third-party number is SemiAnalysis's planning figure of 1.207 kW all-in provisioned power per TPU v7 chip, which is a system figure, not a TDP.

### Cited Findings
- **TPU v4 (official):** power is 90 W min, 170 W mean and 192 W max (measured). Peak is 275 TFLOPS BF16/INT8 and HBM is 32 GiB HBM2 at 1,200 GB/s. Pod: 4,096 chips, 1.1 EF, all-reduce 1.1 PB/s, bisection 24 TB/s. Host interface is PCIe Gen3 x16 with 6 ICI links — [Cloud TPU v4 docs](https://docs.cloud.google.com/tpu/docs/v4)
- **v5e, v5p, v6e, TPU7x (official):** the Cloud TPU docs give no power figure for any of these — [v5e](https://docs.cloud.google.com/tpu/docs/v5e), [v5p](https://docs.cloud.google.com/tpu/docs/v5p), [v6e](https://docs.cloud.google.com/tpu/docs/v6e), [TPU7x](https://docs.cloud.google.com/tpu/docs/tpu7x)
- **Trillium vs v5e (official, relative):** "over 67% more energy-efficient than TPU v5e" and 4.7x peak compute per chip vs v5e. GA was 11 Dec 2024 — [Google Cloud blog, Introducing Trillium](https://cloud.google.com/blog/products/compute/introducing-trillium-6th-gen-tpus); [Trillium GA blog](https://cloud.google.com/blog/products/compute/trillium-tpu-is-ga/); [DCD](https://www.datacenterdynamics.com/en/news/google-makes-6th-generation-tpus-generally-available)
- **Ironwood (official, relative):** 2x perf/W vs Trillium, and "nearly 30x more power efficient" than the first Cloud TPU of 2018 (TPU v2 is the baseline in the blog's figure) — [Google blog, Ironwood, 9 Apr 2025](https://blog.google/products/google-cloud/ironwood-tpu-age-of-inference/)
- **Ironwood vs TPU v4:** perf/W is "close to 6x" according to ServeTheHome's Hot Chips 2025 coverage. The Next Platform cites a 29.3x perf/W gain vs TPU v2 — [ServeTheHome](https://www.servethehome.com/google-ironwood-tpu-swings-for-reasoning-model-leadership-at-hot-chips-2025/); [The Next Platform](https://www.nextplatform.com/2025/04/09/with-ironwood-tpu-google-pushes-the-ai-accelerator-to-the-floor/)
- **Ironwood pod power (official, approximate):** the 9,216-chip pod's ICI network "spans nearly 10 MW" — [Google blog](https://blog.google/products/google-cloud/ironwood-tpu-age-of-inference/). The Next Platform's author calls 10 MW for the largest pod "reasonable" — [The Next Platform](https://www.nextplatform.com/2025/04/09/with-ironwood-tpu-google-pushes-the-ai-accelerator-to-the-floor/)
- **TPU v7 (third-party planning figure):** SemiAnalysis's Datacenter Industry Model uses 1.207 kW all-in provisioned power per chip, against 2.12 kW per GPU for GB300 NVL72. This covers deployed systems and is not a chip TDP — [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/hardware/tpu-v7-ironwood-vs-gb300-nvl72-agentx-results) (as summarized in search results; page not fetched in full)
- **Ironwood chip TDP (third-party, low confidence):** estimates of ~600 W, 850–1,000 W, 700 W–1 kW and "~1,000 W (est.)" appear on aggregator or blog sites. Several of them say Google has not disclosed TDP — e.g. [Introl](https://introl.com/blog/google-tpu-architecture-complete-guide-7-generations), [aiwiki](https://aiwiki.ai/wiki/tpu_ironwood), [mlq.ai](https://mlq.ai/academy/custom-ai-silicon-asics-and-accelerators/google-tpu-from-v1-to-ironwood/)
- **v5p and v6e TDP (third-party, conflicting):** one site gives "~250–300 W" for v5p and "~120–200 W" for v6e, while another says Trillium "runs at 300 W TDP". Neither traces to Google or to a strong analyst source — search-result aggregators ([thundercompute](https://www.thundercompute.com/blog/tpu-vs-gpu-for-ai), [mlq.ai](https://mlq.ai/academy/custom-ai-silicon-asics-and-accelerators/google-tpu-from-v1-to-ironwood/))
- **The Next Platform's spec table:** the author says he derived chip watts for recent TPUs from a Google perf/W chart. The values sit only in an image table (estimates in red italics) and could not be extracted — [The Next Platform](https://www.nextplatform.com/2025/04/09/with-ironwood-tpu-google-pushes-the-ai-accelerator-to-the-floor/)

### Inferences
- An approximate Ironwood chip power can be derived from Google's own numbers. 10 MW / 9,216 chips ≈ 1.085 kW per chip at pod level. That figure likely includes hosts, networking/OCS and possibly cooling, so chip-only power is plausibly well below 1 kW. This is consistent with SemiAnalysis's 1.207 kW all-in provisioned figure.
- Relative perf/W claims can be chained to bracket chip power, but they mix datatypes, so treat any result as an estimate. Example: Ironwood is about 6x the perf/W of v4, and its peak is 4,614 FP8 TFLOPS against v4's 275 INT8/BF16 (16.8x). That implies roughly 16.8 / 6 ≈ 2.8x v4 power, i.e. ~480–540 W against v4's 170–192 W. This is a rough derivation, not a published number.
- For an estimator, a reasonable approach is official v4 measured watts, then derived or third-party ranges for later generations, each labelled as an estimate.

### Gaps
- No official per-chip watts for v5e, v5p, v6e, Ironwood or TPU 8. The Next Platform's table values (image) and SemiAnalysis's paywalled TDP figures were not retrievable.
- Jorge Padilla's Hot Chips 2025 cooling tutorial (Google) was not fetched, and may contain rack-level kW numbers.

## Ironwood (TPU v7 / TPU7x): availability, HBM, bandwidth, FP8, power, perf/W, Hot Chips 2025

### Takeaway
Ironwood was announced on 9 Apr 2025 at Cloud Next '25. On 6 Nov 2025 Google said it would be GA "in the coming weeks", and the Cloud docs now list TPU7x as the latest available TPU. Specs per chip: 192 GiB HBM3E (8 stacks) at 7.37 TB/s, 4,614 TFLOPS FP8 and 2,307 TFLOPS BF16. It is liquid-cooled, with 4 chips per tray, 64 per rack and up to 9,216 per superpod (~10 MW). Google claims 2x perf/W vs Trillium. No chip TDP is published.

### Cited Findings
- **Per-chip specs:** 2,307 TFLOPS BF16, 4,614 TFLOPS FP8, 192 GiB HBM (2 chiplets x 96 GiB) and 7,380 GB/s. It has 2 TensorCores and 4 SparseCores per chip, ICI is 1,200 GB/s bidirectional (6 links x 200 GB/s) and DCN is 100 Gbps per chip — [Cloud TPU7x docs](https://docs.cloud.google.com/tpu/docs/tpu7x)
- **VM:** tpu7x-standard-4t has 4 chips, 224 vCPUs, 960 GB RAM and 2 NUMA nodes. Pod is up to 9,216 chips (144 cubes of 4x4x4), 3D torus. The docs say nothing about power or cooling — [Cloud TPU7x docs](https://docs.cloud.google.com/tpu/docs/tpu7x)
- **Launch claims:** 4,614 TFLOPS peak and 192 GB HBM (6x Trillium). Bandwidth is 7.37 TB/s (4.5x Trillium) and ICI 1.2 TB/s (1.5x Trillium). Pods come in 256 and 9,216 chips; the 9,216 pod gives 42.5 EF and spans "nearly 10 MW". Perf/W is 2x Trillium and "nearly 30x" the first Cloud TPU. Liquid cooling "can sustain up to 2x the performance of standard air cooling" — [Google blog, 9 Apr 2025](https://blog.google/products/google-cloud/ironwood-tpu-age-of-inference/)
- **GA timing:** the 6 Nov 2025 announcement said "Ironwood... will be generally available in the coming weeks". It claimed 10x peak performance vs v5p and >4x per-chip performance vs v6e for both training and inference — [Google Cloud blog, Ironwood and Axion VMs](https://cloud.google.com/blog/products/compute/ironwood-tpus-and-new-axion-based-vms-for-your-ai-workloads/); [Constellation Research](https://www.constellationr.com/blog-news/insights/google-clouds-ironwood-ready-general-availability)
- **Hot Chips 2025** (Jouppi and Lakshmanamurthy, 26 Aug 2025; Google slides): first dual compute-die TPU, 4,614 TFLOPS FP8, 8 stacks of HBM3E at 7.3 TB/s and 192 GiB. It has 1.2 TBps of I/O to scale up gluelessly to 9,216 chips, with 1.77 PB of shared HBM per superpod and 42.5 EF FP8. Other points from the slides:
  - "2x perf/W over previous generation"
  - "3rd generation of liquid cooling infrastructure"
  - DVFS for perf/W
  - "4 Ironwood TPUs per tray"
  - copper intra-rack links and optical (OCS) inter-rack ICI
  - an "MW Scale Load Swing" slide: MW-scale swings in seconds or milliseconds during pretraining, smoothed by HW/SW power shaping ("Project Smoothie")
  - no per-chip watts
  — [Hot Chips 2025 slides, Google Ironwood](https://hc2025.hotchips.org/assets/program/conference/day2/61_Google_Ironwood-Final.pdf)
- **Racks and hosts:** 16 trays (64 TPUs) per rack, connected to "16 CPU host racks". The tray is liquid-cooled, cold-plate cooling uses multiple loops, and the 9,216 pod (instead of 8,192) includes spare racks for RAS — [ServeTheHome, Hot Chips 2025](https://www.servethehome.com/google-ironwood-tpu-swings-for-reasoning-model-leadership-at-hot-chips-2025/)
- **Rack power:** one secondary Hot Chips write-up says more than 100 kW per rack, and Google's Hot Chips rack tutorial describes 416 V AC input with AC/DC rectifiers, rack-level power capping, and "baseline TDP and High TDP modes" — [Hot Chips 2025 rack tutorial](https://www.hc2025.hotchips.org/assets/program/tutorials/HC2025.T1DCRacks.S7.Pankaj.pdf); [wccftech](https://wccftech.com/google-next-gen-ironwood-tpu-superpod-9216-chips-192gb-hbm-4614-tflops-per-chip/) (search-summary level only; the >100 kW figure is single-source and unverified)
- **Vs TPU v5p:** 2x HBM capacity, 2.7x bandwidth and 12% more ICI bandwidth. The Next Platform calls TPU v7 the first TPU with FP8 in the MXUs — [The Next Platform](https://www.nextplatform.com/2025/04/09/with-ironwood-tpu-google-pushes-the-ai-accelerator-to-the-floor/). Note that the Cloud v5p docs nonetheless list a 459 TFLOPS "FP8" figure, equal to BF16, which suggests no native FP8 speedup on v5p — [v5p docs](https://docs.cloud.google.com/tpu/docs/v5p)

### Inferences
- If the >100 kW per rack figure is correct for 64 chips, it implies ≤ ~1.5 kW per chip including tray overhead, excluding the separate host racks. This matches the order of magnitude of the ~1.08 kW/chip derived from 10 MW / 9,216.
- The existence of "High TDP mode" means Ironwood chip power is configurable, so a single TDP number may not exist even internally.

### Gaps
- No official Ironwood chip TDP or rack kW; the exact GA date (late Nov/Dec 2025) was not confirmed from a Google primary source.
- No FP4 or INT8 figure is listed for Ironwood.

## Host overhead: TPUs per host VM, host CPU type, and ratio of system IT power to accelerator power

### Takeaway
Chips per host are 4 for v4, v5p and Ironwood (3D-torus training parts) and 8 for v5e and v6e (2D-torus serving parts). Docs give vCPU and RAM counts but never the CPU model, except that TPU 8 hosts are explicitly Arm Axion. The best official handle on host overhead is Google's Aug 2025 Gemini energy paper. For the median prompt, host CPU and DRAM use 0.06 Wh against 0.14 Wh for accelerators (≈0.43x accelerator energy). Including idle capacity and PUE overhead, the total is ≈1.71x accelerator energy.

### Cited Findings
- **v5e:** 8 chips per host. The 8-chip VM has 224 vCPU and 384 GB RAM, host DRAM is 512 GiB and the NIC is 2 x 100 Gbps — [v5e docs](https://docs.cloud.google.com/tpu/docs/v5e)
- **v6e:** 8 chips per host. The 8-chip VM has 360 vCPU and 1,440 GB RAM, host DRAM is 1,536 GiB, the NIC is 4 x 200 Gbps and each chip has a PCIe Gen5 x8 link — [v6e docs](https://docs.cloud.google.com/tpu/docs/v6e)
- **v5p:** 4 chips per host. The VM has 208 vCPU and 448 GB RAM and the NIC is 200 Gbps per host. A cube is 64 chips on 16 hosts — [v5p docs](https://docs.cloud.google.com/tpu/docs/v5p)
- **TPU7x:** 4 chips per VM with 224 vCPU and 960 GB RAM; the CPU model is not stated — [TPU7x docs](https://docs.cloud.google.com/tpu/docs/tpu7x). Hosts sit in separate CPU host racks (16 host racks per TPU rack, as reported) — [ServeTheHome](https://www.servethehome.com/google-ironwood-tpu-swings-for-reasoning-model-leadership-at-hot-chips-2025/)
- **TPU 8t/8i:** Arm Axion hosts. For 8i the Axion-to-TPU ratio is stated as "2-to-1", direction unclear — [Google Cloud TPU 8 deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive); [ServeTheHome, Hot Chips 2026](https://www.servethehome.com/googles-tpuv8s-for-training-and-inference-at-hot-chips-2026/)
- **v4:** a v4-8 slice is 4 chips, i.e. 4 chips per host. The docs give no host CPU or RAM — [v4 docs](https://docs.cloud.google.com/tpu/docs/v4)
- **Gemini Apps energy (Google, May 2025 data, arXiv 2508.15734):** median text prompt is 0.24 Wh. That splits into active AI accelerator 0.14 Wh, active CPU and DRAM 0.06 Wh, idle machines 0.02 Wh and overhead (PUE) 0.02 Wh. The paper does not say which TPU generations were measured — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1); [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference)
- **Press percentages are inconsistent.** MIT Technology Review reports 58% accelerator, 25% host CPU/DRAM, 10% idle and 8% overhead; TechRadar reports 58/24/18 — [MIT Technology Review](https://www.technologyreview.com/2025/08/21/1122288/google.gemini.ai.energy/); [TechRadar](https://www.techradar.com/pro/today-i-learned-a-single-google-gemini-query-uses-about-five-drops-of-water-but-thats-not-the-whole-truth). The rounded Wh values give 58/25/8/8, so the Wh figures from the paper are the ones to use.

### Inferences
- Multipliers derived from the paper (Google fleet, serving, measured): active host CPU+DRAM ≈ 0.43x accelerator energy, active IT (accel + host) ≈ 1.43x accelerator, and all-in including idle and PUE ≈ 1.71x. These are per-energy ratios under real utilisation, not nameplate power ratios.
- The 8-chip-per-host serving parts (v5e/v6e) likely have lower host power per chip than the 4-chip-per-host parts (v5p/Ironwood). No source quantifies this.

### Gaps
- Host CPU models for v4–Ironwood are not in the Cloud docs. Third-party claims (e.g. AMD EPYC hosts) were not verified in this pass.
- No official host power in watts per host.

## Is there a TPU v8 or newer announced by Dec 2026?

### Takeaway
Yes. Google announced the eighth generation as two chips, TPU 8t (training) and TPU 8i (inference/serving), at Cloud Next on 22 Apr 2026, and presented them at Hot Chips 2026. As of the latest sources (Oct–Nov 2026) they are "coming soon" and not on the public price list. Ironwood remains the newest GA TPU. Google claims up to 2x perf/W vs Ironwood for both, but publishes no chip watts.

### Cited Findings
- **TPU 8t:** 12.6 PFLOPS FP4, 216 GB HBM3e at 6,528 GB/s and 128 MB on-chip SRAM. Superpod is 9,600 chips in a 3D torus (121 EF FP4, ~2 PB HBM); the Virgo fabric reaches 134,000+ chips and 47 Pb/s bisection bandwidth.
- **TPU 8i:** 10.1 PFLOPS FP4, 288 GB at 8,601 GB/s and 384 MB SRAM. Up to 1,152 chips are connected (1,024 active) in a Boardfly topology with a 7-hop maximum diameter.
- **Both:** Axion hosts; up to 2x perf/W vs Ironwood; 8t up to 2.7x perf/$ for training; 8i up to 80% better perf/$ for inference. Neither FP8/BF16 figures nor power or cooling details are stated.
- Source for the three points above, dated 23 Apr 2026 — [Google Cloud blog, TPU 8 deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)
- **Announcement:** 22 Apr 2026, with GA promised "later this year" — [Google blog, eighth-generation TPUs](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/eighth-generation-tpu-agentic-era/); [DCD](https://www.datacenterdynamics.com/en/news/google-unveils-eighth-generation-tpus-two-dedicated-training-and-inference-chips/)
- **Hot Chips 2026:** 4 chips per tray and 300 racks per 8t superpod. The 8t has 6 HBM stacks and the 8i 8 stacks. Optics are liquid-cooled (previously air-cooled), and perf/W is ~2x Ironwood — [ServeTheHome, Hot Chips 2026](https://www.servethehome.com/googles-tpuv8s-for-training-and-inference-at-hot-chips-2026/)
- **Pod compute for 8i:** 11.6 EF, reported as FP8 by heise and Gigazine — [heise](https://heise.de/-11270454); [Gigazine](https://gigazine.net/gsc_news/en/20260423-google-tpu-8t-8i)
- **GA status:** a Nov 2026 pricing analysis found no TPU 8 SKUs on the public price sheet. One unverified report says customer GA targets late 2027 — [Vitna](https://vitna.ai/posts/google-tpu-pricing); [tech-insider](https://tech-insider.org/google-tpu-8t-8i-broadcom-mediatek-nvidia-2026/) (both third-party; treat with caution)
- **Codenames:** "Sunfish" (8t) and "Zebrafish" (8i) are unconfirmed by Google — [StorageReview](https://www.storagereview.com/news/google-announces-tpu-v8t-sunfish-and-tpu-v8i-zebrafish)

### Inferences
- If both 8t and 8i deliver ~2x Ironwood perf/W at roughly 2.7x Ironwood FP8 peak (12.6 PF FP4 is 2.7x Ironwood's 4.6 PF FP8), chip power would rise further. That comparison is not iso-precision, so this is speculative.

### Gaps
- No GA date and no chip power for TPU 8t or 8i; no FP8/BF16 peaks published.
- Nothing found on a ninth generation.
