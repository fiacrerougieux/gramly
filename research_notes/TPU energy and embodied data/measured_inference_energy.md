# Measured or derivable inference energy per output token on Google TPUs (v5e, v5p, v6e Trillium, v7 Ironwood)

Research date: 10 December 2026. Scope: public, citable numbers that let an estimator compute J/output-token on TPUs relative to an H100 SXM whole-node IT baseline.

**Bottom line up front:** No public source gives **measured** TPU power alongside tokens/s for LLM serving. There is no MLPerf TPU power result, no ML.ENERGY TPU entry, and no Google per-accelerator energy figure. What can be cited is:
- (a) throughput-only TPU figures (MLPerf non-LLM; Google and JetStream marketing; the SemiAnalysis Ironwood preview);
- (b) "all-in provisioned" power planning figures for Ironwood, from a page marked "Unofficial Deployment";
- (c) vendor peak-perf/W ratios across generations;
- (d) Google's fleet-level Gemini per-prompt energy split, which has no token counts.

Any J/token multiplier for TPUs is therefore a derivation, not a measurement.

## 1. MLPerf Inference submissions on TPUs, and whether any include power

### Takeaway
Google has never submitted a TPU result in MLPerf Inference on any Llama, Mixtral or DeepSeek benchmark. Its only closed-division TPU entries are GPT-J on v5e (v4.0) and SDXL on v5e, v6e and Trillium (v4.1, v5.0). None of them include power. From v5.1 onward, Google's inference submissions are NVIDIA-only. Ironwood appears only in MLPerf **Training** v6.1.

### Cited Findings
- I listed the GitHub results repos for each round (mlcommons/inference_results_vX.Y, closed/Google/results). The TPU systems found are:
  - **v4.0:** `tpu_v5e_x4`, benchmark `gptj-99` only — [inference_results_v4.0](https://github.com/mlcommons/inference_results_v4.0/tree/main/closed/Google/results)
  - **v4.1:** `tpu_v5e_x4_flax` and `tpu_v6_x4_flax`, both `stable-diffusion-xl` only — [inference_results_v4.1](https://github.com/mlcommons/inference_results_v4.1/tree/main/closed/Google/results)
  - **v5.0:** `trillium_x4_flax`, `stable-diffusion-xl` only — [inference_results_v5.0](https://github.com/mlcommons/inference_results_v5.0/tree/main/closed/Google/results)
  - **v5.1 and v6.0:** Google's closed systems are only B200, H200 and GB200 NVL72 (TRT) — [v5.1](https://github.com/mlcommons/inference_results_v5.1/tree/main/closed/Google/systems), [v6.0](https://github.com/mlcommons/inference_results_v6.0/tree/main/closed/Google/systems)
  - **v6.1:** Google's systems are B200, B300, GB200 NVL72 and GB300 NVL72 only. There is no TPU. The open division contains no Google or TPU directory in any round from v4.0 to v6.1 — [v6.1](https://github.com/mlcommons/inference_results_v6.1/tree/main/closed/Google/systems)
- **TPU v5e-4, GPT-J-99, MLPerf Inference v4.0 (March 2024):**
  - Offline: 10.1502 samples/s. Server: 7.25 scheduled samples/s. Both VALID.
  - System: 4x TPU v5e (16 GB HBM2 each), 1x AMD EPYC 7B13 (56 cores), 192 GB host RAM, Saxml framework.
  - There is no power or MaxQ entry. Google's MaxQ entry that round was an NVIDIA `H100-SXM-80GBx8_TRT_MaxQ`.
  - Source: [v4.0 summary](https://github.com/mlcommons/inference_results_v4.0/blob/main/closed/Google/results/tpu_v5e_x4/gptj-99/offline/performance/run_1/mlperf_log_summary.txt), [system JSON](https://github.com/mlcommons/inference_results_v4.0/blob/main/closed/Google/systems/tpu_v5e_x4.json)
- **Trillium on MLPerf 5.0 SDXL (Google's claims):**
  - 3.5x queries/s vs TPU v5e's last submission.
  - +12% vs its own MLPerf 4.1 submission.
  - Source: [Google Cloud blog, 10 May 2025](https://cloud.google.com/blog/products/compute/ai-hypercomputer-inference-updates-for-google-cloud-tpu-and-gpu)
- The Next Platform says a Trillium v6e "generated about 800 tokens per second on a Llama 2 70B model on the MLPerf inference test" — [Next Platform, 17 Sep 2025](https://www.nextplatform.com/ai/2025/09/17/google-shows-off-its-inference-scale-and-prowess/1642358). **This is contradicted by the MLCommons results repos.** No Google TPU Llama-2-70B entry exists in v4.0 to v6.1, so the figure should not be treated as an MLPerf result.
- Press reports say Google did not submit Ironwood to MLPerf Inference v6.0. Its last TPU inference entry was Trillium in v5.0 (April 2025), and it skipped v5.1 — [Tae Kim Substack](https://taekim.substack.com/p/did-google-chicken-out-on-the-gold). The repo listing above confirms this.
- Ironwood's MLPerf presence is Training v6.1 only (training, not inference) — [Google blog](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/training-performance-benchmarks-tpus/)

### Inferences
- MLPerf offers **zero** TPU LLM throughput and **zero** TPU power data. It cannot anchor any TPU J/token figure.
- The v5e GPT-J number (6B, 2024 software stack) is too old and small to be relevant to modern serving.

### Gaps
- Per-chip MLPerf throughput for TPUs on Llama-2-70B, Llama-3.1-405B/8B, Mixtral or DeepSeek-R1 does not exist.
- The MLPerf Power (MaxQ) category has never had a TPU entry.

## 2. Academic or industry measurements of TPU LLM serving power with tokens/s

### Takeaway
Google's Gemini paper (arXiv 2508.15734, Aug 2025) is the only primary measurement of TPU-fleet serving energy. It reports Wh per median prompt with a component split, but no tokens per prompt, no TPU generation and no per-accelerator breakdown, so it cannot give J/token directly. I found no peer-reviewed paper that meters TPU power during LLM serving. The literature uses TDP-based estimates.

### Cited Findings
- **Gemini paper, median Gemini Apps text prompt, May 2025, comprehensive approach, total 0.24 Wh** — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1):

  | Component | Wh/prompt | Share |
  |---|---|---|
  | Active AI accelerators | 0.14 | 58% |
  | Active host CPU and DRAM | 0.06 | 25% |
  | Idle provisioned machines | 0.02 | 10% |
  | Data-centre overhead (PUE) | 0.02 | 8% |

  - The narrower "existing approach" (active accelerator energy only, top-10% most efficient data centres) gives **0.10 Wh**.
  - The paper says a **1.72x** scaling on active accelerator energy would capture the full serving environment, compared with the 2x commonly used in existing estimates.
- **Gemini paper method:**
  - The unit is "one serving AI computer": accelerator trays plus one host tray.
  - Power comes from PSU (external power supply) measurements.
  - Energy per prompt = total energy / prompt count over the same period.
  - Accelerator energy includes inter-accelerator networking within the AI computer.
  - There is no per-TPU-generation breakdown and no token count per prompt.
  - Source: [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- **Other Gemini paper claims:**
  - 33x energy reduction and 44x carbon reduction per median prompt over one year.
  - Ironwood is "30x more energy-efficient than our first publicly-available TPU" (vendor claim).
  - Source: [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference)
- **Systematic review (Springer, 2026):**
  - Estimates TPU v5e at about 10.66 tokens/J for a 7B model at batch 32, about 78% above H100.
  - The authors label it an "author-normalized E3 estimate, not directly measured", with ±15–25% uncertainty.
  - It uses a v5e TDP of 197 W (spec-sheet figure).
  - Source: [Energy efficiency of AI hardware: systematic review](https://link.springer.com/article/10.1007/s44443-026-00900-6). This comes from the search snippet; the full text was paywalled and not read.
- **Medium whitepaper (not peer-reviewed):** Gemma 2B on vLLM on one v5e chip reports energy per token computed from **rated** chip power, not metered power — [Medium](https://medium.com/@rubenszimbres/from-1-540-to-15-338-tokens-per-second-on-a-single-tpu-chip-1c5da4e77ef2)
- **Gemma TPU vs GPU paper (May/Jun 2026):**
  - Serving Gemma 4 31B on v6e-8 vs 2x H100 gives "66% higher throughput" at 4096-token inputs.
  - TTFT is 61 ms vs 1,443 ms at QPS=4.
  - The abstract reports no power or energy.
  - Source: [arXiv 2605.25645](https://arxiv.org/abs/2605.25645)
- TokenPowerBench ([arXiv 2512.03024](https://arxiv.org/pdf/2512.03024)) and the NLR facility power-profile study ([arXiv 2604.07345](https://arxiv.org/abs/2604.07345)) measure GPUs (H100) only. Neither covers TPUs.
- **Google throughput-only figures (vendor marketing, no power)** — [Google Cloud blog, 10 May 2025](https://cloud.google.com/blog/products/compute/ai-hypercomputer-inference-updates-for-google-cloud-tpu-and-gpu):
  - JetStream on Trillium vs v5e: 2.9x throughput on Llama 2 70B (v5e-8 vs Trillium 8-chip, 1024/1024) and 2.8x on Mixtral 8x7B (4-chip vs 4-chip).
  - 1,703 tok/s on Llama 3.1 405B on Trillium via Pathways multi-host (chip count not stated).
  - Customer quote: "over 3500 tokens/sec per v6e node" for 70B-class long-sequence inference.

### Inferences
- **Gemini paper as an overhead model:** the split implies that for a whole-node IT basis excluding PUE, energy ≈ accelerator × (0.14+0.06+0.02)/0.14 ≈ **1.57x** accelerator energy, including idle provisioned capacity. Excluding idle it is ≈ **1.43x**. These figures are useful as a TPU-specific host/idle overhead multiplier on top of chip-level estimates.
- The host share (25% of total, about 43% of accelerator energy) is large. That suggests TPU hosts are not negligible relative to accelerators, unlike an 8-GPU DGX where GPUs dominate.
- **Gemini J/token:** cannot be derived without tokens per median prompt. If one assumes a few hundred output tokens, 0.24 Wh = 864 J gives roughly 1–3 J/token all-in. This rests on an **unsourced assumption** about prompt length.

### Gaps
- No public metered tokens/s plus watts exists for v5e, v5p, v6e or v7. That covers chip, tray and host level, and includes JetStream, vLLM-TPU (vllm-project/tpu-inference) and SGLang-JAX.
- Google has never published the TPU generation mix behind the Gemini figures.

## 3. Public dashboards with TPU tokens/s and power

### Takeaway
A SemiAnalysis InferenceX "Official Preview" (Sep–Oct 2026) published Ironwood tokens/s/chip and an "all-in provisioned" power of 1.207 kW per chip. The power is a planning figure, not measured, and the page hosting it is labelled "Unofficial Deployment". The InferenceX GitHub repo still contains no TPU configs or results. ML.ENERGY and Artificial Analysis showed no TPU power data in my searches.

### Cited Findings
- **InferenceX GitHub repo** — [SemiAnalysisAI/InferenceX](https://github.com/SemiAnalysisAI/InferenceX):
  - README news, dated 2026/09: "Vera Rubin NVL72, TPUv7x Ironwood and RTX PRO 6000 Server are now officially supported". The hardware table shows "TPUv7x Ironwood Ghostfish ✅" (related PRs [#2277](https://github.com/SemiAnalysisAI/InferenceX/pull/2277), [#3510](https://github.com/SemiAnalysisAI/InferenceX/pull/3510)).
  - The full tree of `main` (last pushed 2026-12-10) has no file paths matching tpu, ironwood, v7x, trillium or v6e.
- **SemiAnalysis "TPU Inference Externalization Full Steam Ahead", 7 Sep 2026** — [InferenceX blog mirror](https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam), [newsletter original](https://newsletter.semianalysis.com/p/tpu-inferencex-full-steam):
  - Setup: Qwen3.5-397B FP8, 8k1k workload, native TorchTPU vLLM stack (private beta).
  - Ironwood gives **9,364 total tok/s/chip at 20 tok/s/user**, vs 8,903 on B200 and 8,925 on B300.
  - At 100 tok/s/user: about $0.181 per million tokens, vs $0.222 (B200) and $0.276 (B300).
  - No watts or energy figures are given.
  - TPU runs execute "from our fork" and will move to the public repo once TorchTPU vLLM and SGLang are open-sourced. This explains why the public repo has no TPU data.
- **"TPU v7 (Ironwood) vs GB300 NVL72: AgentX Results", 19 Oct 2026** — [inferencex.semianalysis.com](https://inferencex.semianalysis.com/hardware/tpu-v7-ironwood-vs-gb300-nvl72-agentx-results):

  | Workload | TPU v7 peak | GB300 NVL72 peak |
  |---|---|---|
  | Qwen3.5-397B FP8 | 40,363 tok/s/chip at 81 tok/s/user (one host, 32 agents) | 101,367 tok/s/GPU at 68 tok/s/user (disaggregated) |
  | Kimi K3 | 6,567 tok/s/chip | 20,143 tok/s/GPU |

  - **Power: TPU v7 is 1.207 kW all-in provisioned per chip; GB300 NVL72 is 2.12 kW per GPU** ("planning figures for deployed systems").
  - Tokens per MW, TPU v7 relative to GB300: 0.70x at Qwen peak, 0.57x at Kimi K3 peak, **1.70x at 200 tok/s/user**.
  - The page says its per-MW figures "do not use power measured in these runs."
  - **Disclaimer on the page:** "Unofficial Deployment … not affiliated with or endorsed by SemiAnalysis. Its Data may be modified or out of date." Verify against inferencex.com before relying on it.
- **Third-party Ironwood throughput (vendor or partner claims, no power):**
  - Inferact reports 709 output tok/s on 16 TPU v7 chips vs 452 on 16 GB200 for Kimi K3 with speculative decoding at low concurrency — [runtimewire](https://runtimewire.com/article/inferact-kimi-k3-tpu-megakernel-benchmark)
  - Google is reported as claiming 4,997 tok/s/chip on Ironwood, with model and config not identified in the coverage — [cryptobriefing](https://cryptobriefing.com/google-ironwood-tpu-4997-tokens-per-second/). This is a secondary source of low reliability.

### Inferences
- **Ironwood vs B200 at iso-interactivity.** The best available derivation is Ironwood at about 9.4k tok/s/chip vs B200 at about 8.9k (Qwen3.5 FP8, 20 tok/s/user). Energy per token then scales roughly with all-in provisioned power. Ironwood is 1.207 kW per chip; B200's all-in figure was not in the sources I read. If B200 all-in is about 1.6–2.0 kW, which is an **assumption**, Ironwood would be about 0.6–0.8x B200 J/token at that operating point.
- **Against GB300 NVL72 FP4 (disaggregated):** Ironwood is worse per MW at peak throughput (0.57–0.70x tokens/MW, i.e. 1.4–1.75x the J/token). It is better at high interactivity (1.7x tokens/MW, i.e. about 0.6x the J/token).
- **Translating to H100:** a ratio to H100 additionally needs an InferenceX H100-vs-B200 ratio on the same workload, which I did not retrieve. Because B200 is typically several times H100 throughput per GPU at FP8, Ironwood is plausibly well below 0.5x H100 J/token on large-MoE FP8 serving. That is an inference only, not sourced.

### Gaps
- InferenceX has no measured TPU power, and no TPU data is in the public repo or API as of 10 Dec 2026.
- I found no ML.ENERGY or Artificial Analysis TPU power data. Artificial Analysis reports provider API speed, not hardware power.
- There are no Trillium, v5e or v5p entries on any dashboard I found.

## 4. Google's published perf/W claims across generations

### Takeaway
Google publishes generation-over-generation **peak-spec** perf/W ratios:
- Trillium is ">67% more energy-efficient" than v5e.
- Ironwood is about 2x perf/W vs Trillium, using peak FP8 FLOPS per TDP watt.
- Ironwood is about 30x vs the first Cloud TPU (2018).

These are vendor marketing claims, not measured serving efficiency. Ironwood has no officially published per-chip TDP.

### Cited Findings
- Trillium is "over 67% more energy-efficient than TPU v5e", with 4.7x peak compute per chip vs v5e (vendor claim, May 2024) — [Google Cloud blog](https://cloud.google.com/blog/products/compute/introducing-trillium-6th-gen-tpus). The GA blog phrases it as "A 67% increase in energy efficiency" — [Trillium GA](https://cloud.google.com/blog/products/compute/trillium-tpu-is-ga). The Register paraphrased it as "67 percent less power", which is a different metric — [The Register, 14 May 2024](https://www.theregister.com/2024/05/14/google_tpu_trillium/).
- **Ironwood launch claims (vendor, April 2025)** — [Google blog](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/):
  - Perf/W is about 2x Trillium; the metric is "peak FP8 flops delivered per watt of thermal design power per chip package".
  - Nearly 30x more power efficient than the 2018 Cloud TPU.
  - 4,614 TFLOPS (FP8) per chip, 192 GB HBM (6x Trillium), 7.37 TB/s (4.5x Trillium).
- A 9,216-chip Ironwood pod spans "nearly 10 MW" — [Google blog](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/). The Register estimated per-chip TDP at 700 W–1 kW (estimate, not a Google spec) — [The Register, 10 Apr 2025](https://www.theregister.com/2025/04/10/googles_7thgen_ironwood_tpus_debut/).
- At Hot Chips 2025, Google claimed "2x perf/W over previous generation". A rack holds 16 trays for 64 chips, with 416 VAC input. The reviewer noted it is "unclear if this is at iso-datatype" — [ServeTheHome](https://www.servethehome.com/googles-ironwood-tpu-swings-for-reasoning-model-leadership-at-hot-chips-2025/), [Hot Chips slides](https://hc2025.hotchips.org/assets/program/conference/day2/61_Google_Ironwood-Final.pdf)
- The Springer review uses a 197 W TDP for v5e — [Springer](https://link.springer.com/article/10.1007/s44443-026-00900-6) (snippet only)

### Inferences
- **Pod power check:** 10 MW / 9,216 ≈ **1.09 kW per chip** at pod level, including networking and probably cooling. This is consistent with SemiAnalysis's 1.207 kW all-in provisioned figure.
- **Chaining vendor ratios** (peak-spec, so an upper bound on real serving gains):
  - v5e = 1.0
  - v6e ≈ 1/1.67 ≈ 0.60x v5e energy per unit work
  - v7 ≈ 0.30x v5e, i.e. 0.5x v6e
- **Caveat on the Ironwood-vs-Trillium step:** the 2x is quoted at FP8. Trillium's headline is BF16/INT8, so the comparison may not be iso-precision. Real memory-bound decode gains track HBM bandwidth per watt more closely than FLOPS/W.
- **HBM-bandwidth sanity check:** Ironwood has 4.5x Trillium's HBM bandwidth. If Ironwood draws roughly 2.5–3x Trillium's power, which is an **assumption** (Trillium per-chip power is unpublished), bandwidth per watt improves about 1.5–1.8x. That is in line with the 2x claim.

### Gaps
- Google publishes no official TDP or typical serving power for v5p, v6e or v7.
- No perf/W claim exists for v5p vs v4 or v5e that I could cite in this session.
- I did not obtain the TPU v4 ISCA 2023 paper's power figures in this session.

## 5. Best-supported J/out-token or multiplier band vs H100, per generation

### Takeaway
Nothing here is measured. The best-supported bands below combine:
- the Ironwood all-in power planning figure;
- InferenceX Ironwood-vs-B200 throughput parity on large-MoE FP8;
- vendor gen-over-gen perf/W ratios;
- Google's Gemini-paper overhead split.

The project's existing v6e, v5p and v5e bands are not contradicted by any public evidence. A new Ironwood band of roughly 0.2–0.6x H100 (whole-node IT) is defensible but low-confidence.

### Cited Findings
- **Ironwood:** throughput roughly matches B200 per chip on Qwen3.5-397B FP8 8k1k at low interactivity (9,364 vs 8,903 tok/s/chip) — [SemiAnalysis](https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam). All-in provisioned power is 1.207 kW per chip — [InferenceX AgentX page (unofficial deployment)](https://inferencex.semianalysis.com/hardware/tpu-v7-ironwood-vs-gb300-nvl72-agentx-results).
- **Generation ratios:**
  - Trillium vs v5e: >67% better energy efficiency (vendor) — [Google](https://cloud.google.com/blog/products/compute/introducing-trillium-6th-gen-tpus)
  - Trillium vs v5e throughput: 2.9x on Llama 2 70B and 2.8x on Mixtral at equal chip count (vendor, JetStream) — [Google](https://cloud.google.com/blog/products/compute/ai-hypercomputer-inference-updates-for-google-cloud-tpu-and-gpu)
  - Ironwood vs Trillium: 2x perf/W (vendor, peak FP8/TDP) — [Google](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/)
- **Host and idle overhead on TPU serving** (Gemini fleet) — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1):
  - Host CPU and DRAM is 0.06 Wh against 0.14 Wh accelerator, i.e. +43%.
  - Idle provisioned machines add +14%.

### Inferences (derivations; assumptions stated)
- **v7 Ironwood (new entry)**, suggested band **0.2–0.6x H100**, central about 0.35x:
  - Basis: Ironwood ≈ B200 throughput per chip on large MoE FP8 at about 1.2 kW all-in. B200 is commonly several times H100's FP8 MoE throughput at similar or modestly higher node power.
  - Upper end: memory-bound dense models at high interactivity, where Ironwood's FP8 advantage shrinks and the AgentX results show TPU per-MW weaker at peak.
  - Low confidence: the power is provisioned, not measured, from an unofficial mirror, and the B200-to-H100 conversion was not sourced in this session.
- **v6e Trillium:** the current 0.35–0.85 (MoE) band stays consistent.
  - Chaining from v7 with the vendor's 2x perf/W gives about 0.4–1.2x H100. The 2x is peak-spec, so realised gains are likely smaller and v6e likely sits in the upper half of that range.
  - Trillium is BF16/INT8 with no FP8 headline, so it does not benefit from FP8 MoE paths the way v7 or H100 do.
  - Suggest keeping 0.35–0.85 for MoE, with a dense-model band skewed higher, around 0.5–1.0x.
- **v5e:** vendor ratios put it at about 1.67x Trillium's energy per unit work, or about 2.9x when using JetStream throughput at roughly similar chip power, which is **unverified**.
  - From a v6e band of 0.5–0.85x, v5e ≈ 0.8–1.4x H100. That is consistent with the current 0.65–1.3.
  - The Springer estimate (v5e about 78% more tokens/J than H100 for 7B at batch 32) is a TDP-normalised outlier at small-model, low-batch conditions and should not anchor large-model serving.
- **v5p:** no public serving throughput or power data was found. The current 0.55–1.15 band remains an unanchored interpolation between v5e and v6e.
- **Whole-node IT basis:** where a TPU estimate starts from chip or accelerator-tray energy, apply the Gemini split:
  - about ×1.43 for host CPU and DRAM;
  - about ×1.57 including idle provisioned capacity;
  - ×1.72 including PUE, per the paper's own factor.

  The SemiAnalysis 1.207 kW "all-in" figure probably already includes host, network and possibly facility overhead. Do not double-apply.

### Gaps
- No metered J/token exists for any TPU generation.
- There is no InferenceX H100 vs Ironwood comparison on an identical workload in the sources I read.
- No Trillium, v5e or v5p entries exist in InferenceX.
- No official per-chip TDP exists for v5p, v6e or v7.
- Gemini tokens per prompt and fleet generation mix are unpublished.
- MLPerf TPU LLM submissions and TPU MaxQ power submissions do not exist.
