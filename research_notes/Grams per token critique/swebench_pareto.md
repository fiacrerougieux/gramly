# Critique: "Performance vs CO2e Pareto" study (SWE-bench Verified, mini-SWE-agent bash-only)

Scope: `reports/Performance vs CO2e Pareto.md` (hereafter REPORT), `scripts/pareto_study.py` (SCRIPT), `data/swebench_pareto_sample.json` (DATA), `reports/pareto_swe_bench.svg` (SVG). Repo HEAD commit 04609fb. "Repo says" = what the repo claims or does; "Evidence says" = external sources plus my own re-analysis of DATA (bootstrap and McNemar script, not included here, re-using `pareto_study._turn_it_wh` so energy numbers match the REPORT exactly).

## Q0. Where the data comes from and how the study is built (repo facts)

### Takeaway
Resolve flags and per-turn token usage are real public data: one leaderboard run per model, sub-sampled to 100 of 500 Verified instances. Closed models get no CO2e estimate at all, so the brief's assumption that they are estimated from guessed parameter counts is wrong. Cascades are simulated offline from the leaderboard's hidden-test `resolved` flag, which is an oracle.

### Cited Findings (repo says, with file:line)
- **Resolve rates.** These are the per-instance `resolved` booleans from swebench.com `leaderboards.json` (`per_instance_details`). They are scored with SWE-bench's hidden FAIL_TO_PASS/PASS_TO_PASS tests (SCRIPT:46-49, 355-392).
- **Token counts.** Per-turn `usage` blocks come from each trajectory in `s3://swe-bench-submissions/bash-only/<folder>/trajs/<iid>/<iid>.traj.json` (SCRIPT:303-349). Cached tokens are taken from `prompt_tokens_details.cached_tokens`, `prompt_cache_hit_tokens` or `cache_read_input_tokens`. If none is present, the run is flagged and the cache is set to 0 (SCRIPT:280-300, 332-339).
- **Sampling.** The 100 instances are an even-stride systematic sample over the sorted instance IDs (SCRIPT:368-370; DATA `_meta.sampling_method`). It is called "stratified", but it is only implicitly stratified by repo, not by difficulty.
- **Runs per model.** One leaderboard run per model, with no repeats.
- **Harness versions differ.** Eight runs use mini-SWE-agent v2.0.0 (Feb 2026 folders). Five use v1.17.x (Nov–Dec 2025): MiniMax M2, DeepSeek V3.2 Reasoner, Devstral Small 2, GLM 4.6 and Devstral 2 (SCRIPT:61-220, folder names).
- **Closed models.** No CO2e is computed for the 5 closed anchors (Claude 4.5 Opus, Claude 4.5 Sonnet, Gemini 3 Flash, GPT 5.2, GPT 5 mini). Only tokens and cost are reported (SCRIPT:52-54, 1134; REPORT:18, 84).
- **Energy model.** Every turn goes through `token_carbon.estimate_it_energy()` on a standardized H200 at fixed PUE 1.2 and the US-PJM grid at 415.5 g/kWh (SCRIPT:449-483, 671-703). The lo–hi band combines the IT-energy, PUE and grid bands in log-quadrature (SCRIPT:517-538). It covers estimator uncertainty only, not task-sampling or run-to-run variance.
- **Cascades.** For each instance: if Stage 1 `resolved`, pay Stage 1 only; otherwise pay Stage 1 plus Stage 2 and take Stage 2's `resolved` (SCRIPT:773-827).
- **Cascade framing.** The REPORT calls the cascades "zero synthetic assumptions" (REPORT:65; SCRIPT:1154). The caveat section calls the gate an "oracle" but argues it is "realistic for software engineering" (REPORT:85; SCRIPT:1184).
- **Hard-coded headline values.** Several headline numbers are string literals, not computed values: "Kimi K2.5 (`34.45 g/solved`) and GLM 5 (`40.00 g/solved`)" (SCRIPT:1051-1052) and "`+11 pp`" and "`-44.5%`" (SCRIPT:1069-1070). They match the current tables but will silently go stale if DATA or the estimator changes.
- **Stale comments.** SCRIPT:230-231 comments say PJM is ~347 g/kWh and FI ~72 g/kWh. The REPORT uses 415.5 and 57.5. This is cosmetic, but it shows the code and the prose drift apart.
- **Kimi K2.5 precision.** Kimi K2.5 and K2 Thinking use `default_quant: 4`, described as "native INT4/FP4" (SCRIPT:93-94, 119-120), on a "standardized H200" (SCRIPT:671). Hopper H200 has no FP4 tensor cores. INT4 weight-only is plausible, but the H200 standardization is not like-for-like across models (my inference; not checked against the token_carbon internals).

### Inferences
- The study is reproducible from public artifacts, which is a real strength. It is still a re-analysis of single, heterogeneous leaderboard runs, not a controlled experiment.

### Gaps
- I did not audit `token_carbon.estimate_it_energy()` itself; other researchers cover the calibration.

## Q1. SWE-bench Verified's known problems, and what they do to a carbon Pareto

### Takeaway
By late 2026, Verified is contaminated, saturated and partly mis-specified. OpenAI stopped reporting it in Feb 2026 and recommends SWE-bench Pro. The y-axis of this Pareto therefore mixes memorization with ability. The study also defines the x-axis as gCO2e per *solved* task, so a contaminated model looks "greener" as well as "better", because memorized solutions likely take fewer turns and tokens.

### Cited Findings (evidence says)
- **OpenAI (23 Feb 2026), "Why we no longer evaluate SWE-bench Verified."**
  - OpenAI stopped reporting Verified and recommends that others stop too, reporting SWE-bench Pro instead.
  - It audited 138 problems that o3 did not consistently solve over 64 runs; 59.4% had material test or spec issues (35.5% "narrow" tests, 18.8% "wide" tests).
  - All frontier models tested could reproduce gold patches or verbatim problem text for some tasks. Examples: GPT-5.2 on django__django-11451, Claude Opus 4.5 on astropy__astropy-13236, Gemini 3 Flash on django__django-11099. In django__django-14725 (one of the repo's 100 sampled IDs), GPT-5.2's chain of thought referenced later Django release notes.
  - SOTA moved only from 74.9% to 80.9% in 6 months.
  - [OpenAI](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
- **"The SWE-Bench Illusion" (Liang, Garg, Moghaddam; Purdue/Microsoft).** Given only the issue text, with no repository access, models identify the buggy file path with up to 76% accuracy on SWE-bench. On repos outside SWE-bench they reach at most 53%. The authors read this as memorization or contamination. [arXiv 2506.12286](https://arxiv.org/abs/2506.12286v4)
- **UTBoost (ACL 2025).** Insufficient tests let incorrect patches pass. On Verified, 79 patches previously marked correct were wrong, and corrections changed 24.4% of leaderboard rankings. Erroneous patches cluster in django and sympy, which are 82.6% of erroneous Verified patches. Django and sympy are also 46 + 15 of the repo's 100 sampled IDs (count from DATA `sample_ids`). [arXiv 2506.09289](https://arxiv.org/abs/2506.09289); [ACL Anthology](https://aclanthology.org/2025.acl-long.189)
- **SWE-rebench (Nebius, NeurIPS 2025 D&B).** It continuously mines fresh GitHub tasks: 21,336 tasks from 3,468 repos. Comparing results against Verified suggests some models' Verified scores are inflated by contamination. [arXiv 2505.20411](https://arxiv.org/abs/2505.20411); leaderboard at swe-rebench.com
- **SWE-bench Pro (Scale).** At launch, top models scored about 23% on the Pro public set versus 70%+ on Verified. [Scale blog](https://scale.com/blog/swe-bench-pro); [leaderboard](https://labs.scale.com/leaderboard/swe_bench_pro_public)
- **Aggregator figures.** 2026 Pro and rebench leader figures come from aggregators that conflict with one another (BenchLM, llm-stats, aiweekly). I treat them as unreliable and do not use them. [BenchLM](https://benchlm.ai/benchmarks/swe-bench-pro); [aiweekly](https://aiweekly.co/alerts/swe-rebench-puts-gpt-55-first-on-clean-coding-leaderboard)

### Inferences
- **The y-axis is compressed.** All the frontier anchors sit at exactly 73% on the 100-task sample (REPORT:41-44). That is consistent with saturation and noise, not with real capability differences.
- **Contamination biases the carbon axis.** Contamination likely differs by model and training-data vintage (Chinese open-weight labs vs US closed labs; Nov 2025 vs Feb 2026 releases). A model that recalls the fix spends fewer turns and output tokens, so contamination lowers g/solved as well as raising resolve%. Both biases push the same model toward the frontier.
- **Untestable within this dataset.** Verified-only data cannot separate memorization-driven token efficiency from genuine efficiency. A defensible study would replicate the frontier on SWE-rebench or SWE-bench Pro.
- **Flawed tests feed the cascade gate.** Narrow or wide tests and UTBoost-style false passes hit both the resolve axis and the cascade gate (Q4). A "resolved" flag can be a false pass, and a correct patch can be marked failed.

### Gaps
- I found no per-model contamination scores for the 10 open-weight models specifically.
- No public mini-SWE-agent bash-only leaderboard for SWE-bench Pro or rebench was found that covers these same 15 models, so a Pro replication cannot be done for free.

## Q2. Is mini-SWE-agent bash-only leaderboard data suitable for tokens and carbon?

### Takeaway
Partly. It gives one consistent minimal harness and per-turn usage logs, which is unusually good for public data. But token telemetry is provider-dependent: cache and reasoning fields are sometimes missing or zero. Runs span two harness versions, and each model has only one stochastic run. Several of the study's causal claims rest on telemetry artifacts.

### Cited Findings
- **Repo: missing or odd telemetry.**
  - Three open runs (Devstral Small 2, Devstral 2, Kimi K2 Thinking) omit `cached_tokens` and are treated as 0% cache (REPORT:33).
  - Under inferred prefix caching, Devstral Small 2 drops from 35.29 to 3.81 g/solved, 9.3x (REPORT:33). The frontier membership flips (REPORT:12).
  - MiniMax M2 logs 0.0% cache hits versus 94.8% for M2.5 on the same 230B/10B architecture (REPORT:26 vs 22).
  - Kimi K2 Thinking, a reasoning model, logs 0.0k reasoning tokens (REPORT:27), as do GLM 4.6 and both Devstrals.
- **Repo: the cache attribution confounds harness version.** MiniMax M2 ran on mini v1.17.0 (`20251124_mini-v1.17.0_minimax-m2`) and M2.5 on v2.0.0 (`20260217_mini-v2.0.0_minimax-2-5-high`) (SCRIPT:61, 126). The REPORT nonetheless says the difference shows "how strongly prompt-cache behaviour and reasoning brevity govern agent carbon" (REPORT:33). It may instead reflect the harness version (prompt-cache directives), the provider, or usage-field reporting.
- **Evidence: token use is highly stochastic.** Bai et al. (2026) analysed SWE-bench Verified trajectories of eight frontier LLMs. Repeated runs on the same task can differ by up to 30x in total tokens. Input tokens, not output tokens, dominate cost. Higher token use does not reliably raise accuracy. Models predict their own token use poorly (r ≤ 0.39). [arXiv 2604.22750](https://arxiv.org/abs/2604.22750)
- **Evidence: harness version matters.** The swebench.com Verified leaderboard ties each entry to the mini-SWE-agent version used. [swebench.com/verified](https://swebench.com/verified)
- **Evidence: cost comes through LiteLLM.** mini-SWE-agent is built on LiteLLM, and its default config has `cost_limit: 3.0` with `LimitsExceeded`. [LiteLLM docs](https://docs.litellm.ai/docs/projects/mini-swe-agent.md); [swebench.com GPT-5 post](https://www.swebench.com/post-250808-gpt5.html)
- **Evidence: costs are LiteLLM price-table estimates, not invoices.** The repo itself had to impute cost for Mistral runs that logged `cost: null` (REPORT:57; SCRIPT:236-239).
- **Evidence: the step/cost cap truncates runs.** Cost-capped runs end in `LimitsExceeded`. Unresolved, cap-hitting runs therefore have censored token counts, which affects the escalation-cost accounting (my inference from the config above).
- **Evidence: the system-energy gap.** In a Blackwell agent-energy profiling study, GPU-only telemetry missed 41–45% of system energy. Sequential agent workloads used 63x more system energy per output token than saturated serving, because of no batching, context growth across turns, and tool-call idle time. [arXiv 2609.29707](https://arxiv.org/abs/2609.29707)
- **Evidence: the agent framework drives energy.** SWEnergy measured four agent frameworks, including Mini SWE Agent, with small models on SWE-bench Verified Mini. Framework architecture was the main energy driver, and near-zero resolution meant much of the energy went to unproductive loops. [arXiv 2512.09543](https://arxiv.org/abs/2512.09543v1)

### Inferences
- **One run per model is not enough.** Per-task token means are not "well-converged" from one run per model (REPORT:82). With up to 30x per-task run-to-run variance, between-run variance is unmeasured. My bootstrap over the 100 tasks captures only task-sampling variance (Q6).
- **A min-clamp can corrupt Anthropic-native counts.** If any closed-model trajectory logged Anthropic-native `input_tokens` (which exclude cache reads) together with `cache_read_input_tokens`, the `min(c_tok, p_tok)` clamp (SCRIPT:300) would corrupt the cache share. The reported 94.8–96.5% Claude cache rates suggest LiteLLM normalized these to OpenAI-style `prompt_tokens`, but I did not verify this.
- **Missing reasoning tokens bias carbon downward.** If a provider bills reasoning inside `completion_tokens` without a `reasoning_tokens` breakdown, total output is still counted correctly. If reasoning is streamed separately and excluded from `completion_tokens`, energy is undercounted. The 0.0k reasoning figures for Kimi K2 Thinking deserve a manual trajectory check.
- **The energy model omits sandbox overhead.** The per-turn replay has no idle or tool-wait time and no sandbox CPU or container energy. SWEnergy and arXiv 2609.29707 suggest these are material for agents.

### Gaps
- I could not find official mini-SWE-agent documentation stating whether `prompt_tokens` includes cached tokens across all LiteLLM providers. The mini-swe-agent docs page was not retrieved; swebench.com/bash-only.html returned 404.

## Q3. How defensible is estimating closed-model energy from guessed parameter counts?

### Takeaway
Repo says: it is not done. The REPORT explicitly withholds closed-model CO2e (REPORT:84), which is the defensible choice. Evidence says closed-model parameter estimates carry factor-of-3 to factor-of-10 uncertainty at best, so a closed-model carbon point would be meaningless on this Pareto. But the REPORT still ranks open cascades against closed models on accuracy (REPORT:14) and on cost (REPORT:41-55), which is a partial comparison.

### Cited Findings
- **Epoch AI estimates.** In Dec 2024, Epoch estimated GPT-4o at about 200B parameters and Claude 3.5 Sonnet at about 400B, explicitly flagged as "rather uncertain". [Epoch AI](https://epoch.ai/gradient-updates/frontier-language-models-have-become-much-smaller); [The Decoder summary](https://the-decoder.com/large-language-models-arent-so-large-anymore-ai-analysts-estimate/)
- **Epoch AI confidence tiers.** "Confident" records are accurate within about 3x and "Likely" within about 10x. [Epoch AI data](https://epoch.ai/data/large-scale-ai-models)
- **Third-party regression estimates.** These claim about 9.7T parameters for GPT-5.5 and 5.3T for Claude Opus 4.6, from regressions of benchmark scores on parameter counts, and critics call them very suspect. Disputed estimates in this range span more than an order of magnitude against Epoch-style figures. [LessWrong/gwern archive](https://gwern.net/doc/www/www.greaterwrong.com/ccc4495905f1cc2c878606a1ec05bf7bddd9a8b3.html)
- **Google's own figure.** Google reports a median Gemini Apps text prompt at 0.24 Wh and 0.03 gCO2e full-stack, or 0.10 Wh counting accelerators only. It is not third-party verified and covers chat prompts, not agentic coding. [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference); [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- **"How Hungry is AI?"** (Jegham et al.) estimates closed-model energy from API latency and throughput plus assumed hardware and PUE/WUE/carbon factors. Its headline figures changed across versions, from more than 33 Wh to more than 29 Wh per long prompt for the most energy-intensive models. This illustrates how unstable inference-from-API methods are. [arXiv 2505.09598](https://arxiv.org/abs/2505.09598v6)

### Inferences
- **The headline claim spans incommensurable axes.** The claim that the cascade "beat[s] every single model including Claude 4.5 Opus, Gemini 3 Flash, and GPT 5.2" (REPORT:14) compares an oracle-gated two-model ensemble with single closed-model runs, on accuracy only. Carbon for the closed side is unknown. It should not appear in a Pareto headline.
- **A token-based closed-model comparison would be defensible.** Claude 4.5 Opus solves the same 73% in 33.4 turns with 10.3k output tokens, versus 62.4 turns and 11.9k for MiniMax M2.5 (REPORT:41-42). Closed models are therefore not obviously less token-efficient. With order-of-magnitude parameter uncertainty, the carbon ranking between open and closed is genuinely undetermined. A defensible extension would report "break-even active-parameter" thresholds, not point estimates.

### Gaps
- I found no reliable public estimate of active parameter count for Claude 4.5 Opus, GPT-5.2 or Gemini 3 Flash.

## Q4. Cascades: do realistic cascades need a verifier, and does the repo assume an oracle?

### Takeaway
Yes, the repo assumes an oracle. The escalation signal is SWE-bench's `resolved` flag, which comes from hidden FAIL_TO_PASS tests the agent never sees at inference time. The cascade-routing literature identifies post-hoc quality estimation as *the* critical factor for cascades. Software-engineering verifiers are known to be noisy. Under even a moderately imperfect verifier, the headline cascades stop extending the frontier in my re-analysis.

### Cited Findings
- **Repo: the gate is oracle-gated, despite the framing.**
  - SCRIPT:798 gates escalation on `m1[iid]["resolved"]`, the leaderboard's hidden-test result.
  - The REPORT says "if the repository's unit tests pass, stop" with "zero synthetic assumptions" (REPORT:65). In SWE-bench, the tests that determine `resolved` are held out from the agent. A deployed cascade would only have the repo's existing tests, agent-written reproduction tests, or an LLM judge.
  - The REPORT's own caveat calls it an "oracle gate" (REPORT:85), which contradicts REPORT:65.
- **Repo: pairs were hand-picked after seeing results.** Nine pairs were chosen (SCRIPT:774-784), and the headline reports the max (SCRIPT:1027). My re-analysis found that Devstral 24B -> MiniMax M2.5 (80%) is the maximum two-model union over all 90 ordered pairs. So the headline is the best-case oracle union of the best pair: a winner's-curse selection on the same 100 tasks.
- **Re-analysis: oracle cascade = union coverage (pass@2 with an oracle picker).**
  - Devstral 24B solves 58, MiniMax M2.5 solves 73, both solve 51, union = 80.
  - MiniMax M2.5 -> GLM 5: 73, 65, both 62, union 76.
  - Successes are strongly correlated: 62 joint versus 47 expected under independence. Most of the "gain" is the handful of tasks only the second model solves.
  - The union of all 10 open models is 86/100.
  - No same-model pass@2 baseline (MiniMax run twice) is given, though that is the natural control.
- **Re-analysis: imperfect-verifier sensitivity.** I simulated a verifier that escalates true failures with probability TPR and false-alarms on true successes with probability FPR. On a false alarm, the Stage 2 result replaces Stage 1. I used the repo's own per-instance energies with 500 Monte Carlo replicates.

  | Cascade | Verifier | Resolve rate | g/solved |
  | :--- | :--- | :---: | :---: |
  | MiniMax M2.5 -> GLM 5 | oracle | 76.0% | 22.2 |
  | MiniMax M2.5 -> GLM 5 | TPR 0.9 / FPR 0.1 | 74.6% | 24.1 |
  | MiniMax M2.5 -> GLM 5 | TPR 0.8 / FPR 0.2 | 73.3% | 26.1 |
  | MiniMax M2.5 -> GLM 5 | TPR 0.7 / FPR 0.3 | 71.8% | 28.3 |
  | Devstral 24B -> MiniMax M2.5 | oracle | 80.0% | 32.0 |
  | Devstral 24B -> MiniMax M2.5 | TPR 0.9 / FPR 0.1 | 77.1% | 33.1 |
  | Devstral 24B -> MiniMax M2.5 | TPR 0.8 / FPR 0.2 | 74.4% | 34.3 |
  | Devstral 24B -> MiniMax M2.5 | TPR 0.7 / FPR 0.3 | 71.3% | 35.7 |

  For comparison, MiniMax M2.5 alone is 73% at 13.2 g/solved. At TPR 0.8 / FPR 0.2, both headline cascades are statistically indistinguishable from MiniMax alone in accuracy, at 2–2.6x its carbon. In other words, they are dominated. Verifier inference energy was not even charged.
- **Evidence: quality estimation is the decisive factor.** Dekoninck, Baader and Vechev, "A Unified Approach to Routing and Cascading for LLMs", say good quality estimators are "the critical factor for the success of model selection paradigms" and that post-hoc quality estimation is critical for cascading. [arXiv 2410.10347](https://arxiv.org/abs/2410.10347)
- **Evidence: realistic cascades use learned or noisy gates.** FrugalGPT uses a learned DistilBERT scorer with a threshold. AutoMix uses few-shot self-verification plus a POMDP meta-verifier, specifically because the verifier is noisy. [AutoMix arXiv 2310.12963](https://arxiv.org/pdf/2310.12963); [Stanford review of routing vs cascades](https://web.stanford.edu/~shuhuiq/blog/review-routing-cascades.html)
- **Evidence: SWE verifiers are weak.** In R2E-Gym, test-based verifiers "suffer from low distinguishability" and execution-free verifiers are "biased and often rely on stylistic features". Each alone saturates around 42–43%, and a hybrid reaches 51% on Verified. Verifier error is large in exactly this domain. [R2E-Gym arXiv 2504.07164](https://arxiv.org/abs/2504.07164v1); [project page](https://r2e-gym.github.io)
- **Evidence: hidden tests are themselves noisy.** UTBoost (79 false passes on Verified) and OpenAI (59.4% of audited hard problems with flawed tests) show the gate is not truly "objective". [UTBoost](https://arxiv.org/abs/2506.09289); [OpenAI](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)

### Inferences
- **Cascade claims are upper bounds.** The "extend the Pareto frontier past every single model" claim (REPORT:14; SVG frontier curve) should be relabelled as an oracle upper bound. A realistic cascade would also pay for:
  - verifier inference energy;
  - test-execution energy;
  - possible context hand-off;
  - the asymmetric harm of false "pass" signals, which ship wrong patches.
- **Some headline cascades are not cascades in the cost-saving sense.** Devstral 24B -> MiniMax M2.5 puts the higher-carbon-per-task, weaker model first (20.47 vs 9.65 g/task, REPORT:22, 29), which is contrary to cascade logic. It is +141.8% g/solved versus MiniMax alone (REPORT:69). It is an ensemble that buys 7 pp of oracle-selected accuracy.

### Gaps
- I could not find a published false-positive or false-negative rate for agent-written or repo-existing tests as a proxy for SWE-bench hidden tests on Verified. The TPR/FPR grid above is illustrative, not empirically calibrated.

## Q5. Related work on energy/accuracy trade-offs for coding agents and LLM benchmarks

### Takeaway
There is a growing literature, and its common finding is that agent energy is dominated by input/context growth, framework design, and non-GPU and idle overheads. Those are factors a per-token, GPU-only replay at standardized H200 under-represents. No published work found reports a measured carbon Pareto across open models on SWE-bench Verified that could validate these numbers.

### Cited Findings
- **Jegham et al., "How Hungry is AI?"** Energy, water and carbon for 30 models, from API performance data plus infrastructure multipliers. It finds a more than 65x spread between the most and least efficient systems per long prompt (v6). [arXiv 2505.09598](https://arxiv.org/abs/2505.09598v6)
- **Bai et al. 2026 (NeurIPS 2026 listing).** Agentic coding uses about 1000x more tokens than code chat. Kimi-K2 and Claude-Sonnet-4.5 use more than 1.5M more tokens on average than GPT-5 on the same tasks. Input tokens dominate. [arXiv 2604.22750](https://arxiv.org/abs/2604.22750); [NeurIPS](https://neurips.cc/virtual/2026/170688)
- **SWEnergy.** Energy of four SWE agent frameworks with small models on SWE-bench Verified Mini. The framework is the dominant driver. [arXiv 2512.09543](https://arxiv.org/abs/2512.09543v1)
- **"Where Does the Energy Go?"** Agent workloads use 63x the system energy per output token of saturated serving, and GPU-only telemetry misses 41–45% of system energy. Thinking mode adds 21–75% tokens at the same per-token energy. [arXiv 2609.29707](https://arxiv.org/abs/2609.29707)
- **"Toward Sustainable Agentic AI".** Carbon trade-offs of self-refinement versus tool-augmented coding on 50 SWE-bench Lite instances, using per-output-token electricity estimates. Only abstract-level detail was retrieved. [arXiv 2611.12128](https://arxiv.org/pdf/2611.12128)
- **Librarian.** Up to 25% per-episode GPU energy reduction on SWE-bench Verified for multi-agent systems by cutting redundant output tokens. Only abstract-level detail was retrieved. [arXiv 2605.27787](https://arxiv.org/pdf/2605.27787)
- **Google (Aug 2025).** Full-stack (0.24 Wh) versus accelerator-only (0.10 Wh) per median prompt: a 2.4x scope factor. [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)

### Inferences
- **Batching assumptions drive absolute values.** Absolute g/solved values (13–201 g) depend heavily on the batching and concurrency assumptions inside `token_carbon`. Real agent serving at low batch could be several-fold higher (the 63x agent-vs-serving gap). Relative rankings are more robust than absolutes if all models are treated alike, but MiniMax (Tier-1 measured) and Devstral (Tier-4 dense fit) come from different calibration tiers (REPORT:22-31), so errors are not shared.

### Gaps
- I did not retrieve the full text of 2611.12128 or 2605.27787. Their per-task Wh numbers are unverified here.
- I found no AI Energy Score (Hugging Face) entries for agentic coding tasks.

## Q6. Do the frontier's conclusions survive the uncertainty bands?

### Takeaway
Mixed.
- **Survives:** "MiniMax M2.5 has the lowest g/solved among the 10 open models". It held in 100% of 2,000 task-bootstrap resamples, though only under the repo's energy model.
- **Does not survive:**
  - most accuracy orderings among the ≥65% models;
  - the "frontier" cascades, under a realistic verifier;
  - the open-vs-closed comparisons;
  - Devstral-related frontier claims, under cache-telemetry uncertainty.

### Cited Findings (re-analysis of DATA; repo energy model unchanged)
- **Task-bootstrap 95% CIs (2,000 resamples over the 100 tasks).** These are sampling only. They exclude estimator bands and run-to-run variance.

  | Model | g/solved 95% CI | Resolve-rate 95% CI |
  | :--- | :---: | :---: |
  | MiniMax M2.5 | [10.0, 18.2] | [64, 82]% |
  | Kimi K2.5 | [25.7, 46.8] | [55, 74]% |
  | GLM 5 | [31.2, 51.2] | [56, 75]% |
  | DeepSeek V3.2 | [83.2, 124.3] | [58, 77]% |
  | Devstral Small 2 | [23.4, 52.4] | [48, 67]% |
  | GLM 4.6 | [18.5, 43.5] | [42, 62]% |
  | Devstral 2 | [142.6, 294.5] | [42, 62]% |

  Resolve-rate CIs overlap heavily for all models ≥58%.
- **Paired exact McNemar tests, MiniMax M2.5 vs each model** ("only" = tasks one model solves and the other does not):

  | Comparison | MiniMax-only | Other-only | p |
  | :--- | :---: | :---: | :---: |
  | vs GLM 5 | 11 | 3 | 0.057 |
  | vs Kimi K2.5 | 11 | 3 | 0.057 |
  | vs DeepSeek V3.2 | 10 | 4 | 0.18 |
  | vs Claude 4.5 Sonnet | 10 | 3 | 0.09 |
  | vs Claude 4.5 Opus | 6 | 6 | 1.0 |
  | vs Gemini 3 Flash | 6 | 6 | 1.0 |
  | vs GPT 5.2 | 5 | 5 | 1.0 |
  | vs GPT 5 mini | 18 | 3 | 0.001 |
  | vs Devstral Small 2 | 22 | 7 | 0.008 |
  | vs GLM 4.6 | 23 | 2 | <0.001 |
  | vs Devstral 2 | 26 | 5 | <0.001 |

  MiniMax's accuracy edge over the other ≥65% open models is not significant at α = 0.05.
- **Sample vs full-500 gaps.** GLM 5 is 65% on the sample versus 72.8% on the full 500 (REPORT:24), a 7.8 pp sampling shift. On the full 500, GLM 5 (72.8%) and Kimi K2.5 (70.8%) sit much closer to MiniMax (75.8%). The Pareto is computed on sample percentages (SCRIPT:763-767), so frontier membership depends on which 100 tasks were drawn.
- **Estimator bands overlap.** The REPORT's g/task bands for MiniMax (6.28–17.02) and Kimi K2.5 (14.17–44.97) overlap (REPORT:22, 25). The g/solved "frontier" ignores these bands entirely (SCRIPT:541-562 uses mid values only). The SVG draws them as faint whiskers (SCRIPT:955-962) but does not use them for dominance.
- **The cache assumption flips the frontier.** The single-model frontier changes from {MiniMax} to {MiniMax, Devstral 24B} (REPORT:12, 33). A modelling choice moves Devstral 24B by 9.3x, larger than nearly all between-model gaps.
- **The headline is also sensitive to N.** "Binomial SE ~4–5 pp" is acknowledged (REPORT:82), but no paired test or CI is propagated into the frontier or the headline ratios ("15.2x", "7.6x", "11.2x").

### Inferences
- **What is defensible:** MiniMax M2.5 (10B active) is likely the lowest-carbon open option per solved Verified task under a common hardware assumption. Large ratios driven by active parameters (10B vs 37–123B) and reasoning verbosity (DeepSeek Reasoner 46k reasoning tokens) are big enough to survive sampling noise.
- **What is not defensible:**
  - precise ratios (15.2x, 7.6x, 11.2x) without CIs;
  - "frontier" status for anything that depends on cache telemetry (Devstral, Kimi K2 Thinking, MiniMax M2);
  - cascades "extending the frontier", which is an oracle artifact;
  - any accuracy ranking among the 65–73% cluster;
  - the "beats every closed model" claim, a 7 pp oracle-union gain on N=100 tested against single closed runs.
- **Recommended fixes:**
  1. Report paired bootstrap CIs for both axes, and a "probabilistic frontier" (share of resamples in which each point is non-dominated).
  2. Use the full 500 instances (the data is public; only bandwidth is needed).
  3. Report cascades as oracle upper bounds, with a TPR/FPR sensitivity curve and verifier energy charged.
  4. Add a same-model pass@2 baseline.
  5. Flag harness-version confounds.
  6. Replicate on SWE-rebench or SWE-bench Pro.
  7. Replace the hard-coded literals at SCRIPT:1051-1052 and 1069-1070.

### Gaps
- Run-to-run variance per model cannot be estimated, because the leaderboard has one run per model. Bai et al.'s up-to-30x per-task variance suggests it could be large.
- I did not combine estimator bands with sampling uncertainty in one Monte Carlo. Doing so needs per-turn lo/hi correlation assumptions from `token_carbon` that I did not audit.
