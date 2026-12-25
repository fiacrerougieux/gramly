# Decode energy per token for extreme-sparsity MoE LLMs at realistic serving batch sizes

Scope: correcting a parametric estimator (EcoLogits GPU decode curve × active params × HW multiplier) that underpredicts extreme-sparsity MoEs such as gpt-oss-120b. Research date: 2026-12-05. "READ" = a value stated in the source. "DERIVED" = my own computation from read values. The script used for derived numbers is reproduced at the end of the Inferences in section 5.

Model shapes used below (READ from model cards/configs as commonly published; verify against HF `config.json` before hard-coding): gpt-oss-120b 116.83B total / 5.13B active, 128 experts top-4; gpt-oss-20b 20.91B / 3.61B, 32 experts top-4; Qwen3-30B-A3B 30.5B / 3.3B, 128 top-8; Qwen3-235B-A22B 235B / 22B, 128 top-8; DeepSeek-R1 671B / 37B, 256 routed top-8 (+1 shared); Kimi-K2 ~1T / 32B, 384 top-8; Llama 4 Scout 109B / 17B, 16 routed top-1 (+shared); Llama 4 Maverick 400B / 17B, 128 routed top-1 (+shared); Mixtral 8x7B 46.7B / 12.9B, 8 top-2; Mixtral 8x22B 141B / 39B, 8 top-2. Total/active figures for gpt-oss, Qwen3, Llama 4 also appear in the checkpoint table of [Yang & Armour 2026](https://arxiv.org/pdf/2610.14389) (gpt-oss-20b "21 / 3.6", gpt-oss-120b "117 / 5.1", Qwen3-235B "235 / 22", Scout "109 / 17", Maverick "400 / 17").

## 1. How many distinct experts are touched per layer per decode step (uniform vs real routing)?

### Takeaway
Uniform routing gives coverage c(B) = 1 − (1 − k/E)^B, but measured coverage on real traffic is much lower at medium batch sizes because expert popularity is skewed: on Qwen3-30B-A3B (k/E = 1/16) the measured share of expert weights touched is 29% at B=8, 55% at B=32, 69% at B=64, 86% at B=128, 93% at B=256 and ≥98% at B≥512, against 40%, 87%, 98%, ~100% for uniform. A good fit is to keep the uniform formula but replace B with an "effective independent batch" B_eff ≈ 1.44·B^0.62 (DERIVED from one model and one dataset).

### Cited Findings
- READ: Qwen3-30B-A3B (128 experts, top-8), ShareGPT, expert-weight coverage vs decode batch size: B=1 6.25%, 2 11.7%, 4 21.3%, 8 29.0%, 16 44.5%, 32 54.7%, 64 69.4%, 128 86.3%, 256 93.4%, ≥512 ≥98% — [Layered prefill paper, arXiv 2510.08055, Table 1](https://arxiv.org/html/2510.08055)
- READ: the same paper says limited activation in pure decoding "reduces memory traffic relative to dense models", and that decode energy is dominated by repeated reads of parameters from HBM — [arXiv 2510.08055](https://arxiv.org/html/2510.08055)
- READ: at batch size 8, only 53.05% (DeepSeek-V2-Lite), 46.79% (Qwen1.5-MoE) and 18.44% (DeepSeek-R1) of parameters are activated. The paper notes that "the total number of activated experts does not grow linearly, since tokens may share experts" — [MoE-CAP, arXiv 2412.07067](https://arxiv.org/html/2412.07067v6)
- READ: for Mixtral at B=64, "only about half of the experts are activated in the first layer," while deeper layers use nearly all experts. So coverage is layer-dependent, and early layers overlap more — [MoE-CAP](https://arxiv.org/html/2412.07067v6)
- READ: MoE-CAP reports that DeepSeek-R1 needs 18,901 GB/s at full activation versus 1,040 GB/s at batch size 1 — [MoE-CAP](https://arxiv.org/html/2412.07067v6)
- READ: closed-form uniform baseline: unique_uniform(B) = N·(1 − (1 − k/N)^B). Their "independence" baseline uses the empirical per-expert probabilities p_e, which captures popularity skew, with tokens routed independently — [Ranjan et al., "Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models", arXiv 2610.38981, App. G eq. 5](https://arxiv.org/pdf/2610.38981)
- READ: step-1 expert overlap between two tokens. Mixtral-8x7B: uniform 0.250, independent 0.253, empirical (consecutive tokens of the same sequence) 0.355. Qwen3-30B: 0.063 / 0.119 / 0.431. Qwen3-235B: 0.063 / 0.098 / 0.447. Kimi-K2.5: 0.021 / 0.040 / 0.296. GLM-4.7-Flash: 0.063 / 0.097 / 0.319. Qwen3.5-35B: 0.031 / 0.055 / 0.332. Qwen3-Next-80B: 0.020 / 0.036 / 0.420 — [arXiv 2610.38981, Tables 2 and 13](https://arxiv.org/pdf/2610.38981)
- READ: unique experts per layer for 4 tokens of one sequence. Qwen3-30B: uniform 29.1, independent 26.9, empirical 19.5. Kimi-K2.5: 31.0 / 30.2 / 23.3. Mixtral: 5.5 / 5.5 / 5.0 — [arXiv 2610.38981, Table 3](https://arxiv.org/pdf/2610.38981)
- READ: on H100 at batch 1, small experts (Qwen3-30B, 4.5 MB FP8 each) get partial L2 reuse (L2 hit rate 5.72% → 27.79% under speculative decoding). Mixtral's 168 MB experts get none. The MoE kernel reached only 45–49% of peak HBM bandwidth for Qwen3-30B, versus 79% for Mixtral — [arXiv 2610.38981, Table 5](https://arxiv.org/pdf/2610.38981)
- READ (real traffic, expert-parallel serving): hot experts drift from batch to batch, and mixed-domain inputs superimpose routing patterns. EPLB relies on historical statistics. The same paper says that for memory-bound decode, compute-side imbalance "is largely diluted by memory access latency" — [UltraEP, arXiv 2606.04101](https://arxiv.org/pdf/2606.04101); EPLB replicates heavy experts — [deepseek-ai/eplb](https://github.com/deepseek-ai/eplb); residual imbalance after EPLB, with +1.5–4.9% throughput from Waterfill/LPLB — [LMSYS blog 2026-06-26](https://www.lmsys.org/blog/2026-06-26-waterfill-lplb)

### Inferences
- DERIVED: uniform coverage for Qwen3-30B (p = k/E = 0.0625) is 40.3% at B=8, 64.4% at 16, 87.3% at 32 and 98.4% at 64. Measured coverage is 29.0%, 44.5%, 54.7% and 69.4%, so uniform overstates coverage by up to 1.6× at B=32–64.
- DERIVED: inverting the uniform formula on the measured points gives effective independent batches of B_eff = 5.3 (B=8), 9.1 (16), 12.3 (32), 18.3 (64), 30.8 (128) and 42.1 (256). A log-log fit gives **B_eff ≈ 1.44·B^0.621** (fit over B=2–256).
- DERIVED cross-check against MoE-CAP. DeepSeek-V2-Lite (64 routed, top-6, 2 shared) at B=8 has uniform routed coverage of 1 − (58/64)^8 = 54%, close to the measured 53% of all params. For DeepSeek-R1 at B=8, the uniform routed coverage is 22.4%, which gives ~24% of all params once dense/attention is included, versus 18.44% measured. MoE-CAP and arXiv 2510.08055 therefore agree that real coverage sits below uniform, more so for fine-grained models (large E, small k/E).
- Cross-request batching (the case that matters for serving) is governed mainly by the "independence" baseline (popularity skew), not the within-sequence temporal overlap in arXiv 2610.38981. The ShareGPT measurement includes whatever domain correlation exists in one dataset. Mixed production traffic is likely closer to uniform than a single-domain benchmark, so B_eff = 1.44·B^0.62 should be treated as a lower bound on coverage and plain uniform as an upper bound.
- Skew matters most for coarse top-1 routers with many experts (Llama 4 Maverick, 128 experts top-1). There, B·k/E stays small even at B=128, so the uniform and skewed estimates differ by more than 2× (see section 5).

### Gaps
- Only one published coverage-vs-batch curve was found (Qwen3-30B-A3B on ShareGPT). No such curve was found for gpt-oss-120b/20b, DeepSeek-R1 beyond B=8, or for production (mixed-tenant) traffic.
- No measurement was found of per-layer coverage under expert parallelism with EPLB replication. Replication raises bytes read, because replicas of hot experts are each read by the rank holding them.

## 2. Roofline: when is MoE decode memory-bound, and what are the effective bytes per token?

### Takeaway
At any realistic batch size, MoE expert FFNs in decode stay memory-bound. Each expert sees only B·k/E tokens per step, so reaching the H100 BF16 ridge (~300 FLOP/byte) needs B ≈ 300·E/k: about 9,400 for gpt-oss-120b, 4,700 for Qwen3, 9,400 for DeepSeek-R1, 38,000 for Maverick and 1,200 for Mixtral. Weight bytes per step are therefore (P_dense + c(B)·P_exp)·bytes_per_param, and per output token that is divided by B. At large B this tends to P_total/B, the same weight traffic as a dense model of the total size, while FLOPs stay proportional to P_active.

### Cited Findings
- READ: Epoch's analysis splits regimes. Prefill and large-batch decode are arithmetic-bound, where MoEs gain the full active-parameter advantage. Small-batch fast decode is bound by memory and network, where the active-parameter advantage "largely disappears". The critical batch is FLOP/s ÷ bandwidth, "around 300" for H100. Epoch's heuristic dense-equivalent size for fast short-context decoding is P_total·(active experts)^0.63/(experts)^0.44, giving ~90B for Mixtral 8x22B. It also says "4-way and 8-way sparse models are comparable to dense models with 65% and 50%" of total params — [Erdil, Epoch AI Gradient Updates, 2024-12-20](https://epoch.ai/gradient-updates/moe-vs-dense-models-inference)
- READ: the Token-Energy Law (dense models, GH200/GB300) gives GPU-board J per output token as e = c + α·q_w + β·q_KV + P_τ·τ, where q_w = M_w/(1e9·B_eff) is weight GB per useful output, q_KV is KV GB per output, and τ is seconds per output. Fitted values include GH200 Qwen2.5-7B e ≈ 0.0123 + 0.1194·q_w + 0.1801·q_KV + 139.56·τ, GH200 Qwen2.5-14B 0.0179 + 0.1190 q_w + 0.1837 q_KV + 139.07 τ, GB300 Qwen2.5-7B 0.0099 + 0.1173 q_w + 0.1915 q_KV + 198.57 τ, and GH200 TP=2 0.0144 + 0.1204 q_w + 0.1806 q_KV + 314.10 τ. Measured HBM reads match the logical active bytes within ~0.2%. Held-out errors are mostly ~0.1–2.6% — [Niu, Sencer, Zhang, Chen, arXiv 2610.28576 (Oct 2026), eqs. 1, 11–13, Tables 3–8](https://arxiv.org/pdf/2610.28576)
- READ (explicit MoE caveat in the same paper): "In routed MoE models, expert sharing depends on token assignments, so identical batch sizes and per-token activated parameter counts can imply different batch-level weight demands. Activated bytes cannot simply replace M_w and be divided by the full batch… Extending the model requires routing-aware accounting of shared dense and expert work… recalibrating the dense coefficients alone is insufficient." — [arXiv 2610.28576, §6](https://arxiv.org/pdf/2610.28576)
- READ: batch-aware routing work says decode needs a larger batch to reach a regime where experts are not memory-bound. It reports a 39% / 15% MoE-layer decode latency cut on Qwen3-30B / Qwen3-235B at B=16 by reducing the number of experts touched — [Opportunistic Expert Activation, arXiv 2511.02237](https://arxiv.org/html/2511.02237v1); XShare cuts expert activation by up to 30% via batch-level selection — [arXiv 2602.07265](https://www.arxiv.org/pdf/2602.07265)
- READ: ~3.5% of DeepSeek-R1 MoE weights are accessed per token, and SSD-offloaded experts cost ~4.9× the per-token decode energy of HBM — [arXiv 2508.06978](https://arxiv.org/html/2508.06978v1)
- READ: on Qwen3-30B at batch 1 on H100, MoE weights are 66.7% of bytes but only 33% of GPU time (Mixtral: 89.4% of bytes, 75% of time), because small-expert kernels reach 45–49% of peak HBM bandwidth — [arXiv 2610.38981, Table 5](https://arxiv.org/pdf/2610.38981)

### Inferences
- DERIVED decomposition from published totals only (no config parsing needed): the routed-expert parameter pool is P_exp = (P_tot − P_act)·E/(E − k), and the always-read part is P_dense = P_tot − P_exp, covering attention, embeddings, router and shared experts. This follows from P_act = P_dense + (k/E)·P_exp. Results: gpt-oss-120b P_exp ≈ 115.3B, P_dense ≈ 1.5B; gpt-oss-20b 19.8 / 1.1; Qwen3-30B 29.0 / 1.5; Qwen3-235B 227.2 / 7.8; DeepSeek-R1 654.5 / 16.6; Kimi-K2 988.6 / 11.4; Scout 98.1 / 10.9; Maverick 386 / 14.0; Mixtral-8x7B 45.1 / 1.6; 8x22B 136 / 5.0.
- DERIVED weight bytes per decode step: W(B) = [P_dense + c(B)·P_exp]·b, where b is bytes per param (gpt-oss experts are MXFP4, ~0.53 B/param; FP8 is 1; BF16 is 2). Per output token this is W(B)/B. A dense model reads P·b/B per token. The ratio of MoE weight traffic to what an "active-params" estimator assumes is R(B) = [P_dense + c(B)·P_exp]/P_act, which runs from 1 at B=1 up to P_tot/P_act at saturation.
- DERIVED: expert-FFN compute-bound threshold ≈ ridge·E/k, with ridge ≈ 300 FLOP/byte (BF16 H100, per Epoch) and ~2× that for FP8/FP4 on the same bandwidth. Since realistic per-replica decode batches are 16–512 (section 5), expert FFNs are memory-bound in all practical cases. Attention and dense parts can still become compute-bound or KV-bound at large B. That is why MoE J/token keeps falling with batch size longer than dense J/token does (consistent with ML.ENERGY's gpt-oss-120b result in section 3).
- Expert parallelism does not change total bytes read per step. It divides the experts across ranks, so each rank's per-step bytes are about W(B)/EP. It does add all-to-all communication time and more GPUs drawing static power, so energy rises through the P_τ·τ term. EPLB replicas add bytes when replicated hot experts are read on several ranks.

### Gaps
- No published roofline or energy fit was found that includes the c(B) term and validates it against measured MoE energy. The Token-Energy Law authors explicitly leave MoE as future work.
- No J/GB coefficient was found for H100/B200 specifically. The α ≈ 0.12 J/GB values are for GH200/GB300 dense decode.

## 3. Published measured J/token for small-active MoEs vs dense models

### Takeaway
Measured comparisons place MoE energy between "active-param" and "total-param" scaling. On B200, Qwen3-30B-A3B uses 3.56× less energy per token than dense Qwen3-32B. That is far less than the 9.7× ratio of active parameters, but much better than the ~1× ratio of total parameters. gpt-oss-120b's energy is highly batch- and memory-capacity-sensitive: unlocking larger batches on more GPUs cut its minimum energy by 68%.

### Cited Findings
- READ: on B200 (Problem Solving task), "the energy per token of 30B A3B is 3.56× lower than that of 32B, despite having a similar total number of parameters". Qwen3-235B-A22B "consumes more energy than 32B" because it needs more GPUs, but "far less than what a dense 235B model would consume". Observation 5: "MoE models consume less energy compared to dense models of similar total number of parameters, making active parameters an important property… total parameters, which affect memory requirements, still play a role" — [ML.ENERGY v3, "Where Do the Joules Go?", arXiv 2601.22076](https://arxiv.org/html/2601.22076)
- READ: gpt-oss-120b on H100 80 GB is limited to batch size 64 on 1 GPU. On 2 GPUs it reaches batch 2,048 with "68% lower minimum energy". On 1× B200 (180 GB) it fits batch 3,072 on one GPU, so a second GPU gives no energy benefit. Qwen3-235B-A22B-Thinking FP8 on 4× B200 reaches "the lowest possible energy (∼0.4 J/token)" — [arXiv 2601.22076](https://arxiv.org/html/2601.22076)
- READ: dense Qwen3-32B on 1× B200 uses 0.209 J/token (text conversation) and 0.312 J/token (problem solving) at batch 128 (search-snippet value; the exact table was not opened) — [arXiv 2601.22076 PDF](https://www.arxiv.org/pdf/2601.22076)
- READ: on an 8×H100 node at batch size 1, node power is 1.7–1.9 kW for MoE configs and 3.2 kW for dense DeepSeek-R1-Distill-Llama-70B. Energy per generated token rises with active params, from 9.8 J at 12B active to 33 J for dense 70B. Batch-1 energy per token is 6.6× higher (geometric mean; range 2.9–18.5×) than in saturated campaign runs. Across 86 checkpoints, energy correlates with token count (Spearman ρ = 0.70–0.79) more than with active parameter count (ρ = 0.28–0.52). MoE runs on the 8×H100 used TP=8 with EP enabled — [Yang & Armour, arXiv 2610.14389, App. C.1 and §4](https://arxiv.org/pdf/2610.14389)
- READ (low-quality, overhead-dominated): Wh per query for 100 output tokens on an 8×A100 node via CodeCarbon, with batch size and stack unstated. gpt-oss-20b 2.02, gpt-oss-120b 8.31, Llama-3.1-70B 9.68, Qwen3 (30B) 17.37, Gemma-3-27B 10.46. The author warns the numbers cannot be taken at face value — [Luccioni, HF blog, 2025-08-07](https://huggingface.co/blog/sasha/gpt-oss-energy)
- READ (search snippet only, source paper not identified): Qwen3-30B-A3B BF16 on 1× H100 with vLLM 0.23 measured 6.67 J per output token at B=1, 0.66 at B=16 and 0.21 at B=64 — via search summary; underlying paper unverified (possibly [arXiv 2610.28576](https://arxiv.org/pdf/2610.28576) companion or [2607.26571](https://arxiv.org/pdf/2607.26571)). Treat as unverified.
- READ: practitioner throughput on 1× H100 FP8 is ~155 tok/s for Qwen3-30B-A3B versus ~46 tok/s for Qwen3-32B (single stream) — via search summary of [Kaitchup](https://kaitchup.substack.com/p/qwen3-30b-a3b-vs-qwen3-32b-is-the)

### Inferences
- DERIVED: the ML.ENERGY Qwen3-30B-A3B result implies an energy-equivalent dense size of ~32B/3.56 ≈ 9B, about 2.7× the 3.3B active parameters. In exponent form, E_MoE/E_dense(same total) = (P_act/P_tot)^x gives x = ln 3.56/ln 9.7 ≈ 0.56. Applying this exponent to gpt-oss-120b (P_act/P_tot = 0.044) gives an equivalent dense size of ~117·0.044^0.56 ≈ 20B, about 4× its active parameters. This is one data point and should be treated as a sanity anchor, not a law.
- The measured ×2.7 (Qwen3-30B on B200, large batch) is well below the pure weight-byte ratio R(B) ≈ 7–9 from section 5 at B=64–256. That fits section 2: weights are only part of the energy (KV/attention traffic, compute, static power), and the Token-Energy Law shows the weight term is one of four additive terms. The correction should therefore be applied only to the weight-memory share of the energy, not to all of it.
- The batch-1 results from Yang & Armour suggest MoEs are cheaper at B=1, roughly in proportion to active parameters (12B active at 9.8 J vs dense 70B at 33 J, a 3.4× ratio against 5.8× in params). At B=1 there is no coverage penalty, so the residual gap is static and node power.

### Gaps
- No clean, same-hardware, same-batch J/token table was found for gpt-oss-20b, gpt-oss-120b or Mixtral against a dense model of equal active size. The ML.ENERGY leaderboard data (ml.energy/leaderboard) likely contains per-batch J/token for gpt-oss-120b and Qwen3-30B-A3B but was not pulled here. That is the best next source for fitting.
- The source of the "6.67 / 0.66 / 0.21 J/token" Qwen3-30B-A3B numbers could not be confirmed.
- The project's own InferenceX rows (gpt-oss-120b, DeepSeek-R1, Kimi-K2.5, GLM-5, Qwen3.5, MiniMax-M2.5) were not re-queried here. They should serve as the fit target for κ in section 5.

## 4. How existing estimators treat MoE

### Takeaway
EcoLogits uses active parameters for the per-GPU energy curve (fixed B=64) and total parameters only for the GPU count. That is exactly the source of the underprediction. Epoch uses 2 FLOP per active parameter. Some 2026 analytical estimators simply use total parameters. None of the estimators found models the batch-dependent coverage of experts.

### Cited Findings
- READ (EcoLogits): f_E(P_active, B) = α·e^(βB)·P_active + γ with α = 1.17e-6, β = −1.12e-2, γ = 4.05e-5, evaluated at B = 64. "The active parameter count is used to estimate the energy consumption of a single GPU". "The total parameter count is used to determine the number of required GPUs". Memory is M = 1.2·P_total·Q/8 with Q = 16, divided by 80 GB and rounded up to a power of two. E_server = E_server\GPU + #GPU·E_GPU — [EcoLogits methodology](https://ecologits.ai/latest/methodology/llm_inference/)
  - Note: the fetched page summary also contained "P_active = P_total / number of active experts" for sparse MoEs. That looks like a summarizer garble or an outdated statement and should be checked on the page. EcoLogits' model repository stores explicit active-parameter values for known models.
- DERIVED from EcoLogits: because the GPU count scales with P_total, a large MoE does get extra energy through #GPU × γ-type per-GPU overhead and the server baseline. However, the α·P_active term ignores coverage. For gpt-oss-120b at B=64, the weight bytes actually read are ~10–20× what P_active implies (section 5).
- READ (Epoch AI): "generating a token requires approximately two FLOP for every active parameter". GPT-4o is assumed to be ~100B active (¼ of a pessimistic 400B total), giving ~0.3 Wh per typical query — [Epoch AI, How much energy does ChatGPT use](https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use). Epoch's separate MoE note gives the dense-equivalent heuristic P_tot·k^0.63/E^0.44 for memory-bound fast decode — [Epoch AI MoE vs dense](https://epoch.ai/gradient-updates/moe-vs-dense-models-inference)
- READ (total-params estimator example): "From Tokens to Watt-hours" (Vartziotis et al., arXiv 2607.26571, Jul 2026) lists GPT-OSS (20B) at 62.4 mJ per output token and GPT-OSS (120B) at 374.4 mJ per output token, i.e. a linear 3.12 mJ per B params of total size, treating gpt-oss as dense. It lists MoE support as future work ("extend the estimator to quantized and mixture-of-experts models") — [arXiv 2607.26571, Table 3](https://arxiv.org/pdf/2607.26571)
- READ: the Microsoft Research throughput-based estimate gives a median of 0.34 Wh/query (IQR 0.18–0.67) for frontier-scale (>200B) models on H100 — [Microsoft Research, arXiv 2505.09598](https://microsoft.com/en-us/research/publication/energy-use-of-ai-inference-efficiency-pathways-and-test-time-compute)
- READ: MoE-CAP proposes "Sparse MBU", which uses activated rather than total parameter bytes in bandwidth utilization, with a per-layer expert-used indicator — [MoE-CAP](https://arxiv.org/html/2412.07067v6)

### Inferences
- The two existing approaches bracket the truth. "Active only" (EcoLogits, Epoch FLOP rule) is right at B≈1 and badly low at serving batches for E/k ≥ 32. "Total only" (Vartziotis et al.) is right for the weight term at saturation but ignores that FLOPs and KV scale with active parameters, so it overpredicts. ML.ENERGY's 3.56× measurement sits between the two.

### Gaps
- AI Energy Score (Hugging Face) and llm-carbon-index MoE handling were not verified in this pass. AI Energy Score measures directly, so it has no parametric MoE rule, but its batch settings were not confirmed.
- I could not verify whether EcoLogits has changed its MoE treatment after the methodology page version fetched (`/latest/`).

## 5. Recommended correction formula, defaults and uncertainty

### Takeaway
Replace P_active in the weight-memory part of the estimator with a routing-aware effective weight count, P_w(B) = P_dense + c(B)·P_exp, where c(B) = 1 − (1 − k/E)^(B_eff) and B_eff = 1.44·B^0.62 (skewed, central) or B (uniform, upper bound). Keep P_active for the compute share. Blend the two terms with a weight share s that should be fitted on the InferenceX MoE rows; a prior of s ≈ 0.25–0.35 reproduces the ML.ENERGY Qwen3-30B-A3B ratio. Default to B = 64 per replica (EcoLogits convention), with 16–256 as the uncertainty band.

### Cited Findings
- READ: EcoLogits default B = 64 — [EcoLogits](https://ecologits.ai/latest/methodology/llm_inference/)
- READ: the H100 critical batch is ~300 — [Epoch](https://epoch.ai/gradient-updates/moe-vs-dense-models-inference). gpt-oss-120b on 1× H100 is capped at B=64 by memory, while 2× H100 allows B=2,048 — [ML.ENERGY v3](https://arxiv.org/html/2601.22076)
- READ: weight-byte marginal energy is α ≈ 0.113–0.120 J per decimal GB per output (GPU board, GH200/GB300), plus a time term of 139–201 W·τ — [arXiv 2610.28576 eqs. 11–12](https://arxiv.org/pdf/2610.28576)
- READ: the Qwen3-30B coverage data used for B_eff comes from [arXiv 2510.08055 Table 1](https://arxiv.org/html/2510.08055)

### Inferences
**Recommended formula (DERIVED; my synthesis, not taken from any one source).**

```
inputs: P_tot, P_act (B params), E (routed experts), k (top-k), B (per-replica decode batch), b (bytes/param of expert weights)
P_exp   = (P_tot - P_act) * E / (E - k)          # routed-expert pool
P_dense = P_tot - P_exp                          # attention/embed/router/shared experts
B_eff   = 1.44 * B**0.62    (central; skewed real traffic, fit to Qwen3-30B ShareGPT)
        = B                 (upper bound; uniform routing)
c       = 1 - (1 - k/E)**B_eff                   # fraction of experts read per step
P_w     = P_dense + c * P_exp                    # params whose weights are read per step
R       = P_w / P_act                            # weight-traffic multiplier vs "active" assumption
P_eff   = P_act * (1 + s * (R - 1))              # feed P_eff into f_E(P, B) instead of P_act
s       = weight-memory share of decode energy at B for dense model of size P_act (fit; prior 0.3)
```

An equivalent bytes-based form, if the estimator is refactored toward the Token-Energy Law, is ΔE_tok ≈ α·(c·P_exp − (k/E)·P_exp)·b/B, plus the matching time term (P_τ·Δbytes/BW_eff). Here α ≈ 0.12 J/GB. Taking ~3.35 TB/s effective-ish H100 bandwidth gives P_τ/BW ≈ 0.04–0.05 J/GB, for a total of ≈ 0.16 J per extra GB read at the GPU board, before the server multiplier and PUE. Example (DERIVED): gpt-oss-120b, B=64, MXFP4 b ≈ 0.53. The extra expert GB per output token is (c − 0.031)·115.3·0.53/64. With uniform c = 0.98 that is ≈ 0.91 GB → ≈ 0.14 J/token extra. With skewed c ≈ 0.45 it is ≈ 0.40 GB → ≈ 0.064 J/token extra.

**Weight-traffic multiplier R(B) = (P_dense + c·P_exp)/P_act (DERIVED).** Values are listed as uniform / skewed at B = 1, 8, 32, 64, 128, 256, 512, 1024:
- gpt-oss-120b (E/k = 32): 1.0 / 1.0, 5.3 / 3.7, 14.6 / 7.6, 19.8 / 10.5, 22.4 / 13.9, 22.8 / 17.4, 22.8 / 20.3, 22.8 / 22.0. Saturates at P_tot/P_act = 22.8.
- gpt-oss-20b (E/k = 8): 1.0, 3.9 / 3.1, 5.7 / 4.7, 5.8 / 5.4, then 5.8 (saturation 5.8).
- Qwen3-30B-A3B (E/k = 16): 1.0, 4.0 / 3.0, 8.1 / 5.3, 9.1 / 6.7, 9.2 / 7.9, 9.2 / 8.8 (saturation 9.2).
- Qwen3-235B-A22B: 1.0, 4.5 / 3.3, 9.4 / 6.0, 10.5 / 7.7, 10.7 / 9.1, 10.7 / 10.1 (saturation 10.7).
- DeepSeek-R1 (E/k = 32): 1.0, 4.4 / 3.2, 11.7 / 6.2, 15.8 / 8.5, 17.8 / 11.2, 18.1 / 13.9, 18.1 / 16.2 (saturation 18.1).
- Kimi-K2 (E/k = 48): 1.0, 5.1 / 3.6, 15.5 / 7.5, 23.2 / 10.6, 29.2 / 14.6, 31.1 / 19.3, 31.2 / 24.1 (saturation 31.2).
- Llama 4 Scout (16 experts, top-1 + shared): 1.0, 3.0 / 2.3, 5.7 / 3.8, 6.3 / 4.7, 6.4 / 5.5 (saturation 6.4).
- Llama 4 Maverick (128 experts, top-1 + shared): 1.0, 2.2 / 1.7, 5.9 / 2.9, 9.8 / 4.0, 15.2 / 5.5, 20.5 / 7.6, 23.1 / 10.4, 23.5 / 13.7 (saturation 23.5). Uniform and skewed differ most here.
- Mixtral 8x7B / 8x22B (E/k = 4): 1.0, 3.3 / 2.8, 3.6 / 3.5, then 3.6 (saturation 3.6).

**Recommended defaults and uncertainty.**
- B default: 64 decode sequences per model replica (EcoLogits convention; also gpt-oss-120b's 1× H100 memory cap per ML.ENERGY). Report a band of B = 16 (latency-optimized API) to B = 256 (throughput-optimized). For large-EP DeepSeek/Kimi-class deployments, the per-replica batch is plausibly hundreds to thousands, in which case use c → 1 (saturation). That is an inference; no citable per-replica figure was found here.
- c(B): central = skewed B_eff, upper = uniform. For E/k ≤ 8 (Mixtral, gpt-oss-20b, Scout) the choice barely matters at B ≥ 32, since c ≈ 1 either way. It matters a lot for E/k ≥ 32 and for top-1 routing (gpt-oss-120b, DeepSeek, Kimi, Maverick): up to 2× at B = 64.
- s (weight share): fit on the InferenceX rows. Sanity check: with Qwen3-30B-A3B on B200 at a large batch where c ≈ 0.9–1 (R ≈ 8.5–9.2), the measured equivalent of 2.7× P_act implies s ≈ (2.7 − 1)/(R − 1) ≈ 0.21–0.23. At B = 64 skewed (R = 6.7), s ≈ 0.30. A prior of s = 0.25 ± 0.1 is defensible pending the fit.
- Resulting gpt-oss-120b P_eff at B = 64, s = 0.25: skewed (R = 10.5) gives 5.13·(1 + 0.25·9.5) ≈ 17B. Uniform (R = 19.8) gives ≈ 29B. Both bracket the ~20B anchor from the ML.ENERGY-derived exponent in section 3, so the expected correction is ≈ 3.3–5.7× over pure active-parameter scaling for gpt-oss-120b. For gpt-oss-20b, R = 5.4 gives P_eff ≈ 2.1× P_act ≈ 7.6B. For Qwen3-30B-A3B, R = 6.7 gives ≈ 2.4× ≈ 8B.
- Keep EcoLogits' total-param GPU-count logic. It captures static and idle power for the extra GPUs, which is separate from the coverage effect, so avoid double-counting it when fitting s.
- Alternative one-parameter fallback, if a single scalar is preferred: P_eff = P_act·(P_tot/P_act)^x with x ≈ 0.4–0.56 (from ML.ENERGY's 3.56× point: x = 1 − 0.56 = 0.44 in this parameterization, since P_eff/P_act = (P_tot/P_act)^0.44 ≈ 2.7 for Qwen3-30B). It is less physical: it ignores B and E/k.

Script used for derived numbers (stdlib Python; not included here): computes B_eff by inverting the uniform formula on arXiv 2510.08055 Table 1, fits B_eff = a·B^g in log space (a = 1.44, g = 0.621), then computes P_exp, P_dense and R(B) for each model.

### Gaps
- s and B_eff are fitted on at most two external data points (one coverage curve, one energy ratio). They must be re-fitted on the measured InferenceX MoE rows; DeepSeek-R1, Kimi-K2.5 and gpt-oss-120b give a spread of E/k values. A held-out check on one MoE row is recommended.
- The B_eff skew fit comes from a fine-grained model (E = 128) on a single dataset. Its transfer to top-1 routers (Llama 4) and to coarse experts (Mixtral) is unvalidated.
- The weight-share prior s is not directly measured anywhere for MoE. The Token-Energy Law coefficients would allow computing it for dense 7–14B models (weight GB/token × 0.12 vs total J/token), but that was not done here.
- Per-replica batch sizes in production (OpenAI, DeepSeek, Together, etc.) are not published in citable form.
