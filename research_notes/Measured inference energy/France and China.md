# Measured LLM-inference energy from France and China: what exists, what is usable (24 December 2026)

> **Status, 24 December 2026.** This search added no rows. Nothing here has been re-checked against the original pages. Contact plans are left out of this copy.

No France or China source found in this round gives measured whole-server LLM-inference power with token counts that Gramly can use today. The searches turned up two LLM-inference systems that could become usable after an email: OVHcloud's H100 server (Olala tests, GPU-only power, one load level measured) and the Tsinghua-led GCC 8-GPU NVIDIA platform (batch 8 to 128, boundary not published). Neither is non-NVIDIA, and neither is confirmed to be whole-server. The most valuable French find is not an inference dataset. It is a 2026 Grid'5000 study with raw OmegaWatt and PDU traces on the gemini (8x V100) and sirius (8x A100) nodes. It includes idle baselines and one-GPU versus eight-GPU occupancy controls, which is exactly the partial-load, whole-node, external-meter physics that is missing, although the workload is training.

## TL;DR

- **Independent systems added, usable now (AC or BMC tier, LLM inference): zero.** After an email or agreement: two systems, one H100 server at OVHcloud Gravelines (card-only as published) and one 8-GPU NVIDIA server behind the GCC/Tsinghua J/token report (boundary unknown). As auxiliary partial-load calibration (training, not inference): two Grid'5000 Lyon nodes with external wattmeters.
- **Non-NVIDIA whole-server rows: still none published.** Chinese community and vendor material on Ascend 910B/910C and Hygon DCU gives tokens/s and at most card-level power from `hy-smi` or nameplate values. The realistic routes to a first non-NVIDIA node-level row are Grid'5000 neowise (8x AMD MI50, external wattmeter) and CINES Adastra (4x MI250X per node, BMC-sourced Slurm energy), both via a French collaborator.

## Key Findings

1. **France has the instruments but not the published inference rows.** Grid'5000 Lyon exposes OmegaWatt whole-node power through Kwollect's `wattmetre_power_watt` metric, and recent papers use it. [arxiv](https://arxiv.org/pdf/2612.16925) None of the 2024 to 2026 French publications found pairs it with LLM-inference token counts.
2. **OVHcloud is the only French host found publishing load-dependent per-token figures for an LLM, and it calls one of them "measured".** The boundary is GPU power ("puissance du GPU relevée"), converted to CO2e with Boavizta factors and embodied emissions. Only one H100 load point (4 concurrent requests) is labelled measured. [llm.ovhai.com](https://llm.ovhai.com/fr/olala-mini-v1-0/)
3. **China's flagship "system-level" J/token report (GCC, July 2026) is NVIDIA-only and its boundary is unpublished.** The reported metric set includes "GPU utilisation", which suggests (but does not prove) NVML-type telemetry. [comentropy](https://www.comentropy.org/2026/post/30277) [comentropy](https://www.comentropy.org/2026/post/30277)
4. **Chinese official programmes (CAICT 中国信通院, ODCC) define Tokens/W metrics and monitor tokens/s, but no measured power rows were found.** [odcc](https://www.odcc.org.cn/news/p-1933423837209010177.html) [odcc](https://www.odcc.org.cn/news/p-2046782298952327169.html)
5. **Ascend CloudMatrix384 has strong throughput disclosures but no measured power.** The often-quoted 559 kW figure is a SemiAnalysis estimate (April 2025), not a meter reading.
6. **BMC versus external AC meter on a GPU server, with error: not found in French or Chinese sources.** The closest French evidence compares software tools against Grid'5000 wattmeters, not BMC against AC.

## France

### F1. Ettifouri, Zbakh, Tadonki, "Accessible History, Execution Strategy, and Training Energy of Recurrent Attention" (arXiv 2612.16925, MINES Paris CRI and Mohammed V University)
- **Hardware:** Grid'5000 Lyon gemini (2x Xeon E5-2698 v4, 8x V100-SXM2 32 GB) and sirius (2x EPYC 7742, 8x A100-SXM4 40 GB). Whole node reserved exclusively. [arxiv](https://arxiv.org/pdf/2612.16925)
- **Workload:** recurrent-attention (LSTMN), LSTM and Transformer *training* on WikiText-2, FP32, batch 8 to 64, sequence length 64 to 1024. **Not LLM inference.** [arxiv](https://arxiv.org/pdf/2612.16925)
- **Boundary and instrument:** OmegaWatt physical whole-node power via Kwollect (about 9,000 samples per 90 s trial), plus separate PDU-metered protocols and NVML board power. The PDU and wattmeter protocols are analysed separately, and their absolute values are not pooled. [arxiv](https://arxiv.org/pdf/2612.16925)
- **Watts (measured):** V100 node at about 835 to 886 W effective with one GPU training. A100 node at about 1,547 to 1,579 W with one GPU in buffered execution. Idle references are around 770 W on Gemini-1 and around 550 W on Gemini-2, "the cause is unknown". [arxiv](https://arxiv.org/pdf/2612.16925)
- **Load levels:** yes. Batch sweep 8 to 64, and occupancy of one versus eight concurrent single-GPU workers. With eight workers, node energy per aggregate token was 79.9 to 81.3% lower on V100 and 84.5 to 84.8% lower on A100. Aggregate throughput rose from 4,039 to 28,495 tokens/s (V100) and from 4,061 to 32,968 tokens/s (A100). [arxiv](https://arxiv.org/pdf/2612.16925)
- **Tokens:** training tokens processed, counted exactly. Example: 0.2141 J/token whole-node on V100 at L=512. [arxiv](https://arxiv.org/pdf/2612.16925)
- **Raw data:** "Online Resource 2" reproducibility archive with wattmeter, NVML and throughput records. [arxiv](https://arxiv.org/pdf/2612.16925) Licence not stated in the text read.
- **Who measured:** independent academics.
- **Does NOT report:** any LLM inference, output tokens, BMC readings, or a numeric BMC/PDU versus wattmeter error.
- **Verdict:** **not usable as an inference row. Usable now as a whole-node partial-load calibration prior** for idle share and occupancy scaling on two data-centre GPU servers. The authors are a natural collaborator because they already run this protocol.

### F2. OVHai LLM / OVHcloud, Olala mini 7A1B inference footprint (model card and product page, November 2026)
- **Hardware:** "Serveur avec un GPU H100" (server with one H100 GPU) and, per a secondary article, a server with an L4 GPU. Tests at Gravelines, November 2026. [dawnliphardt](https://www.dawnliphardt.com/6-ovhcloud-choices-that-shaped-olalas-llms/) [llm.ovhai.com](https://llm.ovhai.com/fr/olala-mini-v1-0/)
- **Model:** Olala mini 7A1B (7B total, about 1B active, BF16). [informatiquenews](https://www.informatiquenews.fr/ovhcloud-olala-modele-llm-octave-klaba-251818) [corporate.ovhcloud.com](https://corporate.ovhcloud.com/en/newsroom/news/ovh-olala-mini/)
- **Load:** 32+ concurrent requests at 12 g CO2e/Mtok (estimated), 4 concurrent at 42 g (labelled measured), 1 at a time at 140 g (estimated). The L4 row at 4 concurrent requests is 101 g "measured", but appears only in a secondary English rewrite. [dawnliphardt](https://www.dawnliphardt.com/6-ovhcloud-choices-that-shaped-olalas-llms/) [llm.ovhai.com](https://llm.ovhai.com/fr/olala-mini-v1-0/)
- **Boundary:** "puissance du GPU relevée pendant les tests" (GPU power recorded during the tests), so **card-only**. Converted with Boavizta API 2.6, French grid 0.098 kg CO2e/kWh, PUE 1.2, plus an embodied share. [llm.ovhai.com](https://llm.ovhai.com/fr/olala-mini-v1-0/) [huggingface](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B)
- **Tokens:** "per million generated tokens", so output tokens. [huggingface](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B)
- **J per output token (derived, upper bound):** 42 g/Mtok ÷ (98 g/kWh × 1.2) = 0.357 kWh/Mtok = 1.29 J/output token of GPU IT energy. This is an upper bound because the 42 g also contains embodied emissions.
- **Two or more load levels measured:** no. Only the 4-concurrency H100 point is measured. The 12 and 140 g points are estimates.
- **Raw data and licence:** none released. The model weights are Apache-2.0, but that licence does not cover the measurements. [huggingface](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/README.md)
- **Who measured:** vendor (OVHcloud), not independent.
- **Does NOT report:** watts, tokens/s on the H100, server or BMC power, idle power, or input tokens.
- **Verdict:** **card-only; needs an email.** This is still the strongest French host lead because OVH states publicly that "la charge compte davantage que le matériel" (load matters more than hardware). Primary sources are the model card on Hugging Face and the OVHai LLM page; French coverage includes Silicon.fr, "6 choix d'OVHcloud qui ont guidé la conception des LLM Olala" ("6 OVHcloud choices that guided the design of the Olala LLMs"). [silicon](https://www.silicon.fr/data-ia-1372/ovhcloud-olala-choix-231088) [llm.ovhai.com](https://llm.ovhai.com/fr/olala-mini-v1-0/)

### F3. CINES Adastra (GENCI), AMD MI250X nodes
- **What exists:** Slurm job energy in joules per job and per step, "the aggregated node consumption", with counters that "come from the Baseboard Management Controller (BMC)". Cray `pm_counters` from on-board VRMs are also available. [dci-gitlab.cines.fr](https://dci.dci-gitlab.cines.fr/webextranet/user_support/index.html) [indico.mathrice.fr](https://indico.mathrice.fr/event/668/contributions/1345/attachments/1240/1906/Energie-infra-calcul-20250327-AdastraEnergy-v2.pdf)
- **LLM data found:** only training. SaulLM-54B/141B (arXiv 2407.19584) reports a mean power per 4x MI250X node of 600 to 2,500 W and 65,480.4 kWh in total, with no inference tokens. [arxiv](https://arxiv.org/pdf/2407.19584)
- **Verdict:** **no inference rows. This is the most practical BMC-tier non-NVIDIA route** (MI250X, and MI300A per the brief) for anyone running vLLM sweeps under a GENCI allocation. Allocations need a French PI.

### F4. Software tools versus wattmeter on Grid'5000 (closest to priority c)
- arXiv 2306.08323 ("How to estimate carbon footprint when training deep learning models? A guide and review"; Bouza Heguerte of Université Paris Cité, Bugeau of LaBRI and Lannelongue of Cambridge) compares tools against wattmeters, sampling once per second on Grid'5000 Gemini-1, plus a LaBRI server and a PC. CodeCarbon reported 96% and 80% of the wattmeter energy on Grid'5000 in its two experiments, and Eco2AI 55% and 60%. The paper also reports that idle draw was "84.4% for experiment 1 and 72.9% for experiment 2" of the energy used during training. The workload is training, and BMC is not compared.
- Jay, Ostapenco, Lefèvre et al., "An experimental comparison of software-based power meters: focus on CPU and GPU" (CCGrid 2023) comes from the Lyon Avalon team, per the citation in F1. [arxiv](https://arxiv.org/pdf/2612.16925)
- arXiv 2509.22092 (Fischer, "Ground-Truthing AI Energy Consumption: Validating CodeCarbon Against External Measurements") finds dynamic CodeCarbon estimates "consistently" underestimate externally measured power, with gaps "often" above 100 W and a maximum observed draw of 534 W. [arxiv](https://arxiv.org/html/2509.22092v1) The text read did not establish whether it is French work, so it is listed here only because the brief named it.

### F5. Datasets and frameworks named in the brief
- **Boavizta BoAmps** (Hugging Face `boavizta/open_data_boamps`, GitHub `Boavizta/BoAmps`) is a JSON schema plus a collaborative repository of "field-measured" reports. [huggingface](https://huggingface.co/boavizta) [boavizta](https://boavizta.org/en/tools) [github](https://github.com/Boavizta) [github](https://github.com/Boavizta/BoAmps) CodeCarbon can emit BoAmps files. [docs.codecarbon.io](https://docs.codecarbon.io/3.2/reference/output/) The dataset contents could not be opened in this session, so it is unknown whether any rows have a wattmeter or PDU `measurementMethod` together with LLM token counts. Damien Fovet of Sopra Steria has written on LinkedIn that the team's "benchmark data will be produced at the #Boamps format" and shared on the Boavizta/Boamps Hugging Face open data, and a Green IO Paris (December 2026) talk presents "The BoAmps Open Dataset". **Verdict: needs a check or email.**
- **EcoLogits** is modelled. Its GPU energy comes from the ML.ENERGY leaderboard, and server base energy and embodied impacts come from BoaviztAPI. [arxiv](https://arxiv.org/pdf/2612.15475v1) [ecologits](https://ecologits.ai/latest/methodology/llm_inference/) No EcoLogits-owned metered validation set was found. Third-party checks are GPU or RAPL-level only; for example, the MÖVE German public-sector benchmark (arXiv 2606.13111) compared it with CodeCarbon over 31 runs and found "the median ratio of measured to estimated energy is 0.9×", with a range of 0.3x to 9.1x. **Not usable as measurement.**
- **Hugging Face AI Energy Score** reports GPU energy on H100 (secondary description). [dev](https://dev.to/soma_ai/tools-that-estimate-the-energy-carbon-and-cost-of-llm-inference-compared-december-2026-170o) Card-only; not French-measured.
- **Not checked this round:** ADEME, ARCEP, AFNOR Spec 2314 contents, Data for Good, compar:IA, Jean Zay/IDRIS and TGCC inference studies, NumPEx/Exa-SofT, PEPR IA/Cloud, LIRIS, IRIT, LORIA beyond Kwollect, CEA, and UGA.

### F6. Grid'5000 infrastructure facts relevant to a validation
Lyon "wattmeter" devices give "one measure each second, with sub-watt resolution" per Grid'5000 training material, [silecs](https://www.silecs.net/1st-grid5000-fit-school/program/monitoring-energy-consumption-in-grid5000-experiments/) and the F1 paper retained about 100 samples per second. Kwollect is described by Delamare and Nussbaum (INFOCOM Workshops 2021). [arxiv](https://arxiv.org/pdf/2612.16925) A non-French researcher still needs an active French collaborator, per the brief.

## China

### C1. GCC / Tsinghua, 《大模型系统级单位Token能耗评测》 ("System-level per-token energy evaluation of large models"), released 3 July 2026
- **Authors:** Tsinghua EE 信息能源实验室 (Information Energy Laboratory), Tsinghua Sichuan Energy Internet Research Institute, and a team at the 新型电力系统运行与控制全国重点实验室 (State Key Laboratory of New Power System Operation and Control). Linux Foundation Research and the SODA Foundation provided "open collaboration" support. The report was issued under the 全球计算联盟 (Global Computing Consortium, GCC) Open AI Infra community. [comentropy](https://www.comentropy.org/2026/post/30277) [gccorg](https://gccorg.com/article/285/549.html)
- **Hardware:** "统一的 8 卡英伟达平台" (a unified 8-GPU NVIDIA platform). [comentropy](https://www.comentropy.org/2026/post/30277) The GPU model and server are not stated in any accessible text.
- **Engine and models:** vLLM, with an SGLang comparison for DeepSeek. Eight models across text chat, code completion and multimodal image QA. [comentropy](https://www.comentropy.org/2026/post/30277) [gccorg](https://gccorg.com/article/285/549.html) [comentropy](https://www.comentropy.org/2026/post/30277)
- **Load:** batch 8 to 128, and "批处理从 8 提到 128，所有模型能耗单调下降" (energy per token falls monotonically for all models from batch 8 to 128). [comentropy](https://www.comentropy.org/2026/post/30277) So **two or more load levels: yes.**
- **Results (as reported):** at batch 128 in text, gpt-oss-120B 0.37 J/token and Qwen3.5-397B 1.07 J/token. [comentropy](https://www.comentropy.org/2026/post/30277) Gemma4-31B: text 0.35, code 0.47, multimodal 0.84 J/token. [gccorg](https://gccorg.com/article/285/549.html) MiniMax-M2.7 code: 0.86 J/token at 4,300 tok/s. Switching DeepSeek from vLLM to SGLang raised throughput 5.7x and cut J/token by 78%. [gccorg](https://gccorg.com/article/285/549.html) [comentropy](https://www.comentropy.org/2026/post/30277)
- **Boundary and instrument:** **not published in accessible text.** The metric list includes "GPU 利用率" (GPU utilisation), which suggests GPU telemetry. [comentropy](https://www.comentropy.org/2026/post/30277) [comentropy](https://www.comentropy.org/2026/post/30277) That is an inference, not a stated fact.
- **Tokens:** output-only versus input plus output not stated.
- **Raw data, licence and download:** the official GCC page offers a 「下载」 (download) button, [gccorg](https://gccorg.com/article/285/549.html) but the page blocks automated access, so the file, licence and appendix were not verified. [gccorg](https://gccorg.com/article/285/549.html)
- **Who measured:** academic-led, under an industry consortium.
- **Does NOT report (accessibly):** GPU SKU, watts, boundary, token definition, or raw rows.
- **Update, 24 December 2026:** version 1.5 (October 2026) publishes the hardware, the method and per-run figures. It reads GPU sensors only. See the [comparison](../../reports/Tsinghua%20GPU%20validation.md).
- **Verdict:** **needs an email.** Ask for the method appendix and per-batch raw rows. A related talk by Dr 周杨林 (Zhou Yanglin), 《算力能效：Token 每瓦能效排行榜重磅发布与解读》 ("Compute energy efficiency: launch and interpretation of a tokens-per-watt leaderboard"), suggests a leaderboard dataset may exist. [openaiinfra.gccorg.com](https://openaiinfra.gccorg.com/news/199.html)

### C2. Huawei CloudMatrix384 / Ascend 910C
- **Throughput (measured, vendor):** "Serving Large Language Models on Huawei CloudMatrix384" (arXiv 2506.12708) describes "an LLM inference engine optimized by Huawei and SiliconFlow together", tested on 256 Ascend 910C NPUs in one CloudMatrix384, with prefill at 6,688 tokens/s per NPU. xDeepServe (arXiv 2508.02520) reports 2,400 tokens/s per 910C chip at 50 ms TPOT on 18 Ascend 910C servers (288 dies), for 345K tokens/s in total.
- **Power:** none measured. Tom's Hardware reports, crediting a SemiAnalysis estimate from April 2025, that "all system power (including networking and storage) of the CM384 is around 559 kW". A China Research Collective Substack analysis says "Power consumption/TDP… have not been disclosed by Huawei official channels" and gives its own estimate of 350 to 500 kW.
- **Illustrative arithmetic (modelled, do not ingest):** 559,000 W ÷ (384 chips × 2,400 tok/s) ≈ 0.61 J/output token. This mixes the SemiAnalysis power estimate with throughput from a different, 144-chip configuration.
- **Verdict:** **not usable.**

### C3. Ascend 910B and Atlas 800I A2, community and vendor
- Huawei's Atlas 800I A2 documentation gives the nameplate "模组功耗：最大功耗为350W" (module power: maximum 350 W) per NPU. DeepSeek serving on Atlas 800I A2 reached "单卡吞吐达到808 Tokens/s" (808 tokens/s per card) at 100 ms latency, with no power reported. [support.huawei.com](https://support.huawei.com/enterprise/zh/doc/EDOC1100360586/bf112cc) [news.mydrivers.com](https://news.mydrivers.com/1/1048/1048394.htm)
- CSDN posts give 910B tokens/s (for example gpt-oss-20B at 14.95 to 24.57 tok/s on one 910B3). [blog.csdn.net](https://blog.csdn.net/weixin_52908342/article/details/153992729) Another post claims "平均288W vs 591W" (average 288 W versus 591 W) for 910B versus H100, with unclear provenance and card-level scope. [hwcomputing.csdn.net](https://hwcomputing.csdn.net/6ab0a966ad85947e68cb2dd9.html) [bbs.huaweicloud.cn](https://bbs.huaweicloud.cn/blogs/468907)
- **Verdict:** **not usable** (no whole-server reading, unclear instruments).

### C4. Hygon DCU (K100-AI, BW1000/BW1100), community
- A CSDN K100-AI deployment of Qwen3.8-27B reports 24.1 to 32.5 tokens/s decode at single concurrency with "单卡功耗负载 215W ~ 238W / 350W" (per-card power 215 to 238 W out of 350 W), read from device telemetry. [blog.csdn.net](https://blog.csdn.net/xieshaohu/article/details/163802436) The number of active cards per request is unclear, so J/token cannot be derived reliably.
- A Zhihu BW1100 multi-instance sweep gives peak throughput of 2,162.69 to 5,348.25 tok/s across 1, 2 and 4 instances, with no power. [zhuanlan.zhihu.com](https://zhuanlan.zhihu.com/p/2060078172977341102)
- An independent blog stress test on Hygon DCU shows `hy-smi` average power of 8 W per card at idle and 2,033.56 output tok/s under load, but no loaded power. [wangjunjian](https://wangjunjian.com/%E6%B5%B7%E5%85%89/benchmark/2025/02/25/Performance-Stress-Testing-of-the-HaiGuang-DCU-for-Large-Model-Inference.html)
- **Verdict:** **card-only at best; not usable.** These posts do show that `hy-smi` exposes per-card power, so a cooperative Hygon host could log it.

### C5. CAICT 中国信通院 and ODCC
- 《大模型词元服务性能监测报告（2026年）》 ("Large-model token service performance monitoring report 2026"): TPS and latency monitoring across DeepSeek, Qwen, GLM and Kimi providers, with an average of 78.23 tok/s in August 2026. [news.qq.com](https://news.qq.com/rain/a/20261025A091BQ00) [finance.sina.cn](https://finance.sina.cn/7x24/2026-10-25/detail-iniwmtkq3024784.d.html?vt=4) No energy.
- 《大模型推理优化关键技术及应用实践研究报告（2026年）》 ("Key technologies and practice of large-model inference optimisation 2026"): no measured energy found. [news.10jqka.com.cn](https://news.10jqka.com.cn/20260416/c676027013.shtml)
- A CAICT-linked article, 《为什么国产大模型更便宜？中美主流大模型能耗实测对比》 ("Why are Chinese models cheaper? A measured comparison of US and Chinese model energy"), is titled "实测" (measured) but says it is "根据开源数据" (based on open-source data). It gives per-million-token kWh by model class. [cww](https://www.cww.net.cn/article?id=895C40AB2C9145438442FB2A9EAB54F5) **Modelled; not usable.**
- ODCC/CAICT have launched an AI energy-efficiency evaluation proposing Tokens/W, and a draft standard 《基于Token计量的算力能力评价技术要求》 ("Technical requirements for compute capability evaluation based on token metering"). [odcc](https://www.odcc.org.cn/news/p-1933423837209010177.html) [odcc](https://www.odcc.org.cn/news/p-2060177409618767873.html) [odcc](https://www.odcc.org.cn/news/p-2046782298952327169.html) No published measured results were found.

### C6. Chinese hosts
SiliconFlow co-authored the CloudMatrix384 work, so it has access to Ascend production serving. [tomshardware](https://www.tomshardware.com/pc-components/gpus/huaweis-brute-force-ai-tactic-seems-to-be-working-cloudmatrix-384-claimed-to-outperform-nvidia-processors-running-deepseek-r1) No Chinese host (SiliconFlow, PPIO, Novita, GMI, 无问芯穹 Infinigence, Qiniu, StreamLake, Volcengine) was found publishing or returning measured energy. Most of these were **not individually checked** this round.

## Ranked table of rows and datasets

| Rank | Source | Hardware | Boundary | Load levels | J/token | Raw data / licence | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Ettifouri et al., arXiv 2612.16925 (Grid'5000 Lyon) | gemini 8x V100; sirius 8x A100 | External OmegaWatt whole-node + PDU + NVML | Yes: batch 8 to 64; 1 vs 8 workers; idle | Training tokens (e.g. 0.2141 J/token V100 node) | Online Resource 2; licence not stated | Usable now as AC-tier *partial-load calibration*, not inference |
| 2 | GCC/Tsinghua J/token report | 8-GPU NVIDIA (SKU unknown) | Not published | Yes: batch 8 to 128 | 0.35 to 2.28 J/token as reported | Download button; licence unverified | Needs email |
| 3 | OVHai LLM Olala mini | 1x H100 server (L4 secondary) | GPU power only | One measured (4 concurrent) | ≤1.29 J/output token (derived upper bound) | None | Card-only; needs email |
| 4 | CINES Adastra Slurm energy | 4x MI250X nodes | BMC node energy | n/a (no inference data) | n/a | Via allocation | Route to BMC-tier non-NVIDIA rows |
| 5 | Boavizta BoAmps open data | Mixed | Per report | Unknown | Unknown | HF dataset; licence not verified | Needs check |
| 6 | Hygon K100-AI CSDN post | 8x K100-AI | Card telemetry | Single concurrency | Not derivable | Blog | Card-only; not usable |
| 7 | CloudMatrix384 papers | 384x Ascend 910C | None measured | n/a | ≈0.61 (modelled only) | arXiv | Not usable |

## Caveats and gaps

- **"Not found" is not "does not exist".** The web_search budget ran out after 18 queries. Unchecked items: Mistral Compute, Outscale, Sesterce, LightOn, Qarnot, Clever Cloud, FlexAI, Exaion, Data4, Scaleway beyond the known methodology, Jean Zay/IDRIS, TGCC, NumPEx, PEPR, ADEME, ARCEP, AFNOR Spec 2314 contents, Data for Good, compar:IA, Cambricon, Moore Threads, Biren, Kunlun, Enflame, measured H20/H800/A800 servers, AISBench, CESI, SPEC-type submissions from Inspur/H3C/Nettrix/xFusion, Bilibili, ModelScope and Gitee.
- The GCC report and the BoAmps dataset could not be opened directly. Their boundaries and licences are unverified.
- The OVH L4 "measured" row comes only from a secondary English rewrite. The primary page and the model card show the H100 rows. [dawnliphardt](https://www.dawnliphardt.com/6-ovhcloud-choices-that-shaped-olalas-llms/) [llm.ovhai.com](https://llm.ovhai.com/fr/olala-mini-v1-0/)
- The F1 dataset is training, not inference. Its value is as a whole-node idle and occupancy prior, not as J per output token.
- No French or Chinese source compared BMC/IPMI/Redfish readings against an external AC meter on a GPU server with a stated error.
