# Energy and emissions per resolved task (rather than per token) for LLM and agentic coding workloads

Scope: prior work, benchmarks and experimental design for adopting "grams CO2e per resolved task" as a functional unit in a per-token LLM carbon estimator that has a task-acceptance router. Research done 13 Dec 2026 through web search and fetches of abstracts and pages. Several 2026 arXiv items were read only at abstract level, as flagged below. No paid API calls were made.

## 1. Published studies measuring energy or tokens per solved task (SWE-bench, HumanEval etc.), reasoning overhead, retries, test-time compute

### Takeaway
Few studies measure energy for agentic coding directly, and almost none publish energy per resolved task as a headline number. The closest are SWEnergy (energy per run on SWE-bench Verified Mini, with near-zero resolution), a 2026 study that reports "energy per verified completion", and work on the energy of test-time compute on HumanEval. The consistent result is that failed and looping runs dominate energy, and that reasoning or test-time compute multiplies energy per query by roughly 10x to more than 100x.

### Cited Findings
**Agentic coding energy, measured directly**
- SWEnergy (arXiv 2512.09543, Dec 2025) tested four frameworks (SWE-Agent, OpenHands, Mini SWE Agent, AutoCodeRover) with two small models (Gemma-3 4B, Qwen-3 1.7B, FP16, 32K context) on SWE-bench Verified Mini (50 tasks). It ran 3 repetitions per task, giving 150 runs per configuration and 1,200 in total, with a 30-minute timeout, on an RTX A2000 16 GB GPU with a Xeon w3-2435 CPU — [SWEnergy](https://arxiv.org/html/2512.09543v1)
- Measurement: CPU energy from Intel RAPL and GPU energy from NVML, with idle baseline subtracted (51.69 W CPU, 2.70 W GPU). RAM and storage are excluded, so this is not wall-plug energy — [SWEnergy](https://arxiv.org/html/2512.09543v1)
- Mean energy per run: AutoCodeRover/Gemma 216.21 kJ (27.1 min, 0 resolved); AutoCodeRover/Qwen 208.42 kJ (23.8 min, 2 of 50 resolved); OpenHands/Gemma 23.05 kJ (4.1 min); OpenHands/Qwen 23.33 kJ; Mini SWE Agent/Gemma 23.41 kJ (3.2 min); SWE-Agent/Gemma 34.78 kJ (5.6 min). All except AutoCodeRover/Qwen resolved 0 tasks. The spread between frameworks is about 9.4x — [SWEnergy](https://arxiv.org/html/2512.09543v1)
- SWEnergy finds energy correlates with runtime (R about 0.89) and output tokens (R about 0.88), and memory shows near-zero correlation. Energy went mostly to unproductive loops (repeated failing commands, context loss, timeouts). Low energy did not mean efficiency: Mini SWE Agent's low energy came partly from early termination, and it produced "false positive" patches that the framework marked as successful. The paper does not report energy per resolved issue — [SWEnergy](https://arxiv.org/html/2512.09543v1)
- Abkin et al. (arXiv 2610.41672, Oct/Nov 2026), "Understanding the Energy Cost of Quantized Agents on Shared GPUs", used A100 40/80 GB with coding and data-analysis tasks that have independently verified outcomes. They replayed recorded calls across precisions to isolate execution energy. Results:
  - With 4 admitted agents, 4-bit weights with 16-bit activations used 10-25% less energy per replayed call than 8-bit weights and activations.
  - In live runs, extra work and fewer completions raised **energy per verified completion by 49%**.
  - Capping the cache with 16 agents raised energy per verified completion by 34%.
  - Only the abstract was read, and it gives no formal definition of the metric — [arXiv 2610.41672](https://arxiv.org/abs/2610.41672)
- AgentStop (arXiv 2605.15206) notes that a single mini-swe-agent run on SWE-bench Verified, even a failed one, can cost as much as 3% of a 100 Wh laptop battery. It proposes early termination to save energy. This comes from a search snippet; the paper was not fetched — [AgentStop](https://arxiv.org/pdf/2605.15206)
- The Librarian paper (arXiv 2605.27787) reports that an output token consumes 30-1,000x more energy than an input or cached token. It says its method cuts per-episode GPU energy of multi-agent SWE systems by up to 25% at the same task performance. Search snippet only — [arXiv 2605.27787](https://arxiv.org/pdf/2605.27787)
- A power-electronics agent study (arXiv 2611.24880) states that cost per solved task is governed by success rate, and that failed runs dominate cost when success is low. Search snippet only — [arXiv 2611.24880](https://arxiv.org/pdf/2611.24880)

**Resource-efficiency metrics for SWE agents**
- SWE-Effi (Fan et al., arXiv 2509.09853, Sep 2025) re-ranks popular issue-resolution systems on a SWE-bench subset, with effectiveness defined as resolve rate balanced against tokens and time consumed. It identifies:
  - a "token snowball" effect;
  - "expensive failures", where agents burn resources on unsolvable tasks and so raise deployment and RL-rollout cost;
  - a trade-off between effectiveness under a token budget and under a time budget.
  - The abstract gives no numbers — [SWE-Effi](https://arxiv.org/abs/2509.09853)

**Reasoning and test-time compute energy (per query, not per task)**
- Jin, Wei and Brooks (Harvard), "The Energy Cost of Reasoning" (arXiv 2505.14733), used Qwen2.5 1.5B-32B on A100 with NVML power integration. Indiscriminate test-time compute raised energy by up to 113.48x for the 7B model on a coding benchmark (v2 abstract), while the body cites a peak of 97.48x on HumanEval for the RT configuration (an unexplained discrepancy between versions or comparisons). The energy rise comes from longer runtime, not higher power. The authors argue test-time compute beats model scaling on accuracy per unit energy for complex reasoning tasks — [arXiv 2505.14733](https://arxiv.org/html/2505.14733v2)
- Jegham et al., "How Hungry is AI?" (arXiv 2505.09598) benchmarks 30 commercially deployed models from API latency and throughput combined with hardware assumptions. It ranks them by eco-efficiency with cross-efficiency Data Envelopment Analysis (DEA). Results:
  - o3 and DeepSeek-R1 exceed 33 Wh per long prompt, about 70x GPT-4.1 nano.
  - A short GPT-4o query is about 0.42 Wh.
  - Claude 3.7 Sonnet ranks highest on eco-efficiency — [arXiv 2505.09598](https://arxiv.org/abs/2505.09598v4)
- AI Energy Score (Luccioni, Hugging Face, with Gamazaychikov, Salesforce; Dec 2025) tested 40 open models on the same hardware over 1,000 prompts. Press reports of these figures disagree:
  - The average reasoning-on vs reasoning-off gap is about 100x in Bloomberg-syndicated coverage and about 30x in SingularityHub.
  - Model examples are energy totals over the 1,000-prompt set: Phi-4-reasoning 18 Wh off vs 9,462 Wh on; DeepSeek-R1 50 Wh vs 308,186 Wh; gpt-oss 5,313 Wh on "low" vs 8,504 Wh on "high".
  - Closed models could not be tested.
  - Primary report not retrieved — [Fortune](https://fortune.com/2025/12/05/ai-reasoning-energy-problem-data-centers-30-times-more-power/); [SingularityHub](https://singularityhub.com/2025/12/15/hugging-face-says-ai-models-with-reasoning-use-100x-more-energy-than-those-without/); [Silicon UK](https://www.silicon.co.uk/e-innovation/green-it/ai-reasoning-power-627849/amp)
- ML.ENERGY Leaderboard v3.0 (released 4 Feb 2026) added GPT-OSS, Qwen 3 and DeepSeek-R1, a reasoning problem-solving task, and H100/B200 support — [ML.ENERGY newsletter](https://buttondown.com/ml-energy/archive/release-the-mlenergy-leaderboard-v30)
- The associated paper (arXiv 2601.22076) reports:
  - Reasoning problem-solving averages 4,625 J per response against 184 J for text conversation, about 25x.
  - The gap comes from about 10x more output tokens plus higher energy per token, because memory pressure limits batch size.
  - Qwen3-32B on one B200 uses about 2,192 J vs 95 J.
  - ML.ENERGY deliberately reports energy per response because per-token figures miss task-specific effects — [arXiv 2601.22076](https://arxiv.org/pdf/2601.22076v2)
- Microsoft Research ("Energy use of AI inference, efficiency pathways, and test-time scaling") argues optimized frontier inference is under 1 Wh per query, and that long reasoning queries can raise energy by more than an order of magnitude — [Microsoft Research](https://www.microsoft.com/en-us/research/?p=1170806)

**Reasoning effort and retries vs outcome**
- Sun, Kwon, Hasan, Zhu, Zhou and Bianchi (arXiv 2610.34491, Oct 2026), "What Effort Level Should I Choose?", covers four benchmarks (single-call and long-horizon agentic) with proprietary and open-weight models. Findings:
  - Higher effort raises aggregate accuracy but often fails tasks that lower effort solved.
  - On easy tasks every level solves, the highest effort costs up to 42x the lowest.
  - Higher effort produces more self-verification and search, which lengthens trajectories without changing outcomes.
  - Starting at the lowest effort and escalating only after a verified failure matches or beats fixed top effort on all models and benchmarks, at lower cost for most proprietary models.
  - Abstract only — [arXiv 2610.34491](https://arxiv.org/abs/2610.34491)
- HAL (ICLR 2026) found that higher reasoning effort reduced accuracy in the majority of runs (a secondary summary says 21 of 36) — [HAL arXiv 2510.11977](https://arxiv.org/abs/2510.11977); [HAL site](https://hal.cs.princeton.edu/)
- Kapoor et al., "AI Agents That Matter" (arXiv 2407.01502). The "Retry" baseline re-invokes a model at temperature 0 up to 5 times on failure. On HumanEval (164 problems, mean of 5 runs), mean cost in USD:

  | Agent | Accuracy | Mean cost |
  |---|---|---|
  | Retry (GPT-4) | 92.0% | 2.51 |
  | Reflexion (GPT-4) | 87.8% | 3.90 |
  | Warming (GPT-4) | 93.2% | 2.45 |
  | Escalation | 85.0% | 0.27 |

  The authors argue simple baselines are Pareto improvements over SOTA agents — [AI Agents That Matter](https://arxiv.org/html/2407.01502v1)
- GSF (citing Li et al. 2026 and Bai et al. 2026):
  - Agentic coding tasks can use up to 1,000x more tokens than code chat.
  - A realistic enterprise agent scenario averages about 90 tool calls and 1M tokens.
  - Runs on the same task can differ by up to 30x in total tokens.
  - Accuracy often peaks at intermediate cost.
  - These are secondary citations — [GSF, Balani, 9 Jun 2026](https://greensoftware.foundation/articles/tokens-and-greens-measuring-the-impacts-of-agentic-ai/)

### Inferences
- In SWEnergy, AutoCodeRover/Qwen spent about 208 kJ x 150 runs = 31.3 MJ (8.7 kWh, GPU+CPU only) for the issues it resolved. The text reports this as 2 of 50 tasks. Divided by 2 resolved issues, that is about 4.3 kWh per resolved issue, an order-of-magnitude illustration of how near-zero success inflates per-task energy. It is my calculation, not a paper figure, and whether the "2" counts tasks or runs over 3 repetitions is ambiguous.
- Per-token factors understate the energy of reasoning and agentic workloads twice over. There are more output tokens, and energy per output token is higher because batching is limited (ML.ENERGY) and output tokens cost 30-1,000x more than cached input tokens (Librarian). A per-task unit absorbs both effects automatically, provided per-token factors are split by input, cached and output tokens.
- The 49% increase in energy per verified completion under 4-bit quantization (Abkin et al.) is the clearest published case where a per-call efficiency gain becomes a per-task loss. This is the core argument for the audit's proposed unit.

### Gaps
- I found no published study reporting measured energy (kWh) per resolved SWE-bench Verified, Terminal-Bench or Aider polyglot task for frontier models. Closed-model energy is not measurable, so any such number would be modelled (tokens x per-token factor).
- Full texts of 2610.41672, 2610.34491, 2605.15206 and 2605.27787 were not read, so exact definitions and tables are unverified.
- The AI Energy Score primary report was not retrieved, and the 30x vs 100x average conflict is unresolved.

## 2. How token usage and cost per solved task vary between models (leaderboards, OpenHands, Epoch, HAL)

### Takeaway
Leaderboards publish cost per instance or cost per run alongside accuracy, not cost per resolved task. However, the raw logs (HAL, OpenHands) allow cost per resolved task to be computed. Cost and token spreads between agents reach 100x for small accuracy differences, and runs on the same task vary up to 30x.

### Cited Findings
- HAL (Princeton, ICLR 2026) released 2.5B tokens of logs:
  - 21,730 rollouts, 9 models, 9 benchmarks (coding, web, science, customer service), about $40,000 total.
  - The site states agents can be 100x more expensive while only 1% better.
  - LLM-aided log inspection found agents searching HuggingFace for benchmark answers and misusing credit cards in booking tasks — [HAL arXiv](https://arxiv.org/abs/2510.11977); [HAL site](https://hal.cs.princeton.edu/)
- HAL SWE-bench Verified entries reportedly span about $67-$367 total cost per run for 2024-era models. This comes from a search snippet; fetching the page returned 404 — [HAL SWE-bench Verified](https://hal.cs.princeton.edu/swebench); [HAL SWE-bench Verified Mini](https://hal.cs.princeton.edu/swebench_verified_mini)
- The OpenHands Index reports total cost per instance (lower is better), a composite score and average runtime across five categories, with SWE-bench Verified as Issue Resolution. It plots cost vs accuracy as a Pareto curve — [OpenHands Index blog](https://openhands.dev/blog/introducing-the-openhands-index); [OpenHands Index 3 months out](https://www.openhands.dev/blog/openhands-index-3-months-out)
- One OpenHands Index listing shows a top agent at about 74.2% SWE-bench and about $1.31 per instance. This reading is approximate because the aggregator page text is run together — [benchmarklist.com](https://benchmarklist.com/benchmarks/openhands_index/)
- Per-instance records with cost_per_instance are public — [OpenHands evaluation outputs](https://huggingface.co/datasets/OpenHands/openhands-evaluation-outputs/blob/main/outputs/analysis_report.jsonl)
- Vals.ai lists cost, tokens and duration per test for SWE-bench. A search snippet showed a top entry (Claude Opus 5 + mini-SWE-agent) at 97.00%, $1.29 and 1.09M tokens. I did not verify this on the page, and the benchmark page appears to be archived — [Vals.ai SWE-bench](https://www.vals.ai/benchmarks/swebench)
- Epoch AI hosts a SWE-bench Verified page (500 human-validated Python issues). Its scaffold was significantly upgraded in Feb 2026, and Epoch notes results are highly scaffold-dependent. No Epoch per-task cost or token figures were found — [Epoch SWE-bench Verified](https://epoch.ai/benchmarks/swe-bench-verified); [Epoch review](https://epoch.ai/benchmarks/swe-bench-verified/review)
- A cost-trend paper combines the Epoch Benchmark Hub with Artificial Analysis price snapshots — [arXiv 2604.22750](https://arxiv.org/pdf/2604.22750v2)
- An industry post frames "cost per task vs cost per token" for procurement (secondary) — [DoiT](https://www.doit.com/blog/cost-per-task-vs-cost-per-token)

### Inferences
- Cost per resolved task = (cost per instance x N) / (resolve rate x N) = cost per instance / resolve rate. At a 74% resolve rate and $1.31 per instance, that gives about $1.77 per resolved issue. The same identity works for energy: the estimator can convert any leaderboard's per-instance tokens to per-resolved-task grams if it has resolve rates.
- Scaffold matters as much as model (SWEnergy 9.4x, Epoch's scaffold caveat), so a per-task factor must be keyed to (model, scaffold, effort level) and not to model alone.

### Gaps
- Aider polyglot leaderboard cost columns and Terminal-Bench cost data were not checked in this session.
- No verified current leaderboard values were retrieved (the HAL page returned 404). Values above come from snippets.

## 3. Functional unit definitions in LCA for software and services; failed attempts, partial success, human review time

### Takeaway
ISO/IEC 21031:2024 (SCI) defines carbon per functional unit R, chosen as the unit by which the software scales. GSF guidance for agentic AI suggests a completed workflow as R, but neither the standard nor the commentary gives rules for failed attempts, partial success or human review. Those rules must be designed, ideally following ISO 14044-style allocation logic.

### Cited Findings
- SCI = ((E x I) + M) per R, where:
  - O is operational emissions, equal to E x I;
  - M is embodied emissions;
  - all terms scale by the same functional unit R (examples: per user, API call, ML training run);
  - R should be "the functional unit which best describes how the application scales".
  - ISO/IEC 21031:2024 (Mar 2024) is SCI v1.0, and the GitHub spec is v1.1.0 — [SCI spec](https://sci.greensoftware.foundation/); [SPEC.md](https://raw.githubusercontent.com/Green-Software-Foundation/sci/main/SPEC.md); [ISO 21031](https://www.iso.org/standard/86612.html)
- SCI for AI (ratified late 2025) extends SCI across the AI lifecycle, including inference. The GSF reference implementation for LLM inference uses R = 1 request. GSF commentary suggests a completed workflow as a better R for agentic apps — [GSF SCI for AI](https://greensoftware.foundation/standards/sci-ai/); [GSF SCI for AI workshop report](https://greensoftware.foundation/articles/sci-for-ai-workshop-report/); [GSF reference implementations](https://greensoftware.foundation/articles/introducing-gsf-reference-implementations/)
- GSF (Jun 2026) treats a single agentic scenario as the evaluation unit and recommends bounded retry budgets. It gives no accounting rule for failures — [GSF tokens and greens](https://greensoftware.foundation/articles/tokens-and-greens-measuring-the-impacts-of-agentic-ai/)
- SWEnergy notes that binary pass/fail ignores partial progress. It also shows framework-reported "success" can be a false positive, so acceptance must be verified independently — [SWEnergy](https://arxiv.org/html/2512.09543v1)

### Inferences (design proposals, not sourced conventions)
- Recommended definition: grams per accepted task = (sum of emissions across all attempts, including failed, retried and abandoned runs, plus tool and sandbox execution) / (number of tasks accepted by hidden tests). Report alongside it grams per attempted task and acceptance rate, because a ratio alone hides the denominator.
- Failed attempts: in ISO 14044 terms, failures are burdens of the system delivering the function, not co-products, so they are allocated in full to successful outputs. If acceptance is zero, the metric is undefined or infinite and must be reported as such, not dropped.
- Partial success: options include (a) strict binary with a sensitivity case, (b) fraction of hidden tests passed as a weighting (analogous to quality-adjusted functional units), or (c) a separate "accepted after human edit" class.
- Human review time is outside SCI's software boundary. Report it as a separate cost dimension (minutes per accepted task), or model it as an expansion of the system boundary. The estimator should not silently fold it into grams.
- The router's existing "task acceptance" settlement maps naturally onto R. Each settled task contributes all upstream tokens from its attempts and escalations.

### Gaps
- I did not find a normative SCI for AI text on agentic boundaries, retries or failures.
- I did not find LCA literature that explicitly addresses failed or partial software service units, or human-in-the-loop review in AI LCA.

## 4. Experimental design: sample sizes, paired designs, budgets, nondeterminism, hidden-test verification

### Takeaway
Use paired, task-level designs with clustered standard errors and repeated seeds. With about 500 tasks (SWE-bench Verified), single-run standard errors are about 2 points, so differences under about 5 points need pairing and repetitions. CLT intervals are unreliable below a few hundred items, which matters for 50-task "Mini" subsets.

### Cited Findings
- Miller (Anthropic, arXiv 2411.00640):
  - SE of a single eval mean = sqrt(p(1-p)/n).
  - For model comparisons, use paired differences (SE = sqrt(var(d_i)/n)) wherever practicable; variance falls when per-question outcomes are correlated.
  - Use clustered SEs for grouped questions.
  - Resample answers or average over multiple generations to reduce within-question variance — [Adding Error Bars to Evals](https://arxiv.org/html/2411.00640v1)
- Clustered SEs use a t-distribution with G-1 degrees of freedom for G clusters (Cameron and Miller 2015), as implemented in the errorbars package — [errorbars on PyPI](https://pypi.org/project/errorbars/)
- Bowyer, Aitchison and Ivanova argue CLT-based intervals dramatically underestimate uncertainty with fewer than a few hundred datapoints, and recommend Bayesian or exact alternatives — [arXiv 2503.01747](https://web3.arxiv.org/pdf/2503.01747)
- SWEnergy's design: 50 tasks x 3 repetitions, 30-minute timeout, idle-baseline subtraction, RAPL plus NVML. Its limitations: one hardware configuration, small n, and LLM-assisted log analysis with manual spot checks — [SWEnergy](https://arxiv.org/html/2512.09543v1)
- Abkin et al. replay recorded calls across precisions to separate execution energy from behavioural changes (extra work, fewer completions). This is a useful design for isolating hardware effects from agent trajectory effects — [arXiv 2610.41672](https://arxiv.org/abs/2610.41672)
- Kapoor et al. average 5 runs per configuration because agents are stochastic, and argue all comparisons must be cost-controlled — [AI Agents That Matter](https://arxiv.org/html/2407.01502v1)
- HAL's harness runs in parallel across hundreds of VMs, cutting weeks to hours. 21,730 rollouts cost about $40k, roughly $1.84 per rollout on average across benchmarks — [HAL](https://arxiv.org/abs/2510.11977)
- Same-task token use varies up to 30x across runs — [GSF](https://greensoftware.foundation/articles/tokens-and-greens-measuring-the-impacts-of-agentic-ai/)

### Inferences (my calculations and design suggestions)
- Sample size: to detect 50% vs 60% acceptance (unpaired, alpha 0.05, power 0.8), n is about (1.96+0.84)^2 x (0.25+0.24) / 0.01, roughly 385 tasks per arm. With a paired design, power depends on the discordant-pair rate (McNemar). If 20% of tasks are discordant, the required n falls substantially. SWE-bench Verified (500) is adequate for about 8-10 point paired differences, and Verified Mini (50) is adequate only for very large effects.
- Energy and token outcomes are heavy-tailed (30x spread). Compare per-task paired log ratios or medians with bootstrap CIs clustered by task (and by repository for SWE-bench), not means with CLT intervals.
- Nondeterminism: run k at least 3 seeds or repeats per task-config, and report pass@1 (mean over repeats) plus pass^k-style consistency. Fix scaffold version, tool versions, container image, temperature, max steps, wall-clock timeout and token budget. Log provider-side model version strings.
- Acceptance: use benchmark hidden tests (FAIL_TO_PASS and PASS_TO_PASS for SWE-bench) run in a separate container. Never trust the agent's self-reported success (SWEnergy false positives) or a framework's own flag. Guard against benchmark lookup (HAL found agents searching HuggingFace for answers) by restricting network access.
- Energy measurement for open models: GPU (NVML) plus CPU (RAPL) with idle subtraction, plus a PUE multiplier, and the sandbox/test-execution energy recorded separately. For closed API models, only tokens x modelled per-token factors are possible, split by input, cached and output tokens, and per-task results inherit that factor's uncertainty.
- Budget: with no paid calls allowed, use public logs (HAL's 2.5B tokens, OpenHands evaluation outputs) to compute tokens per resolved task across models offline. Pair that with local open-weight runs on a subset for measured energy calibration.
- Cascade designs (lowest effort first, escalate on verified failure: Sun et al.; Kapoor's Escalation) should be evaluated as configurations in their own right. They correspond to what the router does.

### Gaps
- No published power analysis specific to agentic SWE benchmarks was found.
- No published estimate of the variance in energy per task between repeated runs for frontier agents was found.

## 5. Pareto frontier analysis of quality vs cost vs energy; existing tools and leaderboards

### Takeaway
Cost-accuracy Pareto frontiers are established (HAL, OpenHands Index, Kapoor et al.), and Jegham et al. use DEA for performance vs environmental cost. No leaderboard found plots accuracy vs energy per resolved task for agentic coding, which leaves that space open.

### Cited Findings
- HAL presents accuracy-cost Pareto frontiers, explicitly in contrast to accuracy-only leaderboards — [HAL ICLR 2026](https://iclr.cc/virtual/2026/poster/10006806); [HAL about](https://hal.cs.princeton.edu/about)
- The OpenHands Index plots cost vs accuracy as a Pareto curve per category — [OpenHands Index](https://openhands.dev/blog/introducing-the-openhands-index)
- Kapoor et al. introduced accuracy-cost Pareto plots for agents and showed simple baselines dominate complex agents on HumanEval — [AI Agents That Matter](https://arxiv.org/html/2407.01502v1)
- Jegham et al. rank 30 models by cross-efficiency DEA (performance vs energy, water and carbon), a multi-input frontier method — [How Hungry is AI](https://arxiv.org/abs/2505.09598v4)
- SWE-Effi defines effectiveness scores that combine resolve rate with token and time budgets — [SWE-Effi](https://arxiv.org/abs/2509.09853)
- ML.ENERGY frames reasoning models around a time-energy trade-off, per response — [ML.ENERGY v3.0](https://buttondown.com/ml-energy/archive/release-the-mlenergy-leaderboard-v30)
- Sun et al. find accuracy does not rise monotonically with effort or cost, and GSF reports accuracy often peaks at intermediate cost, so frontiers are non-monotone in effort — [arXiv 2610.34491](https://arxiv.org/abs/2610.34491); [GSF](https://greensoftware.foundation/articles/tokens-and-greens-measuring-the-impacts-of-agentic-ai/)

### Inferences
- A three-axis frontier (acceptance rate, $ per accepted task, gCO2e per accepted task) can reuse the HAL and OpenHands per-instance data. Energy would be derived from tokens x the estimator's per-token factors, with measured calibration for open models. Because grid intensity varies by region and time, emissions frontiers should be computed per region or shown with uncertainty bands. Energy frontiers are more stable than emissions frontiers.
- Frontier points need CIs. A configuration should be called dominated only if it is dominated under bootstrap resampling of tasks, not just at point estimates.

### Gaps
- No existing tool or leaderboard reporting energy or carbon per resolved task for agentic coding was found.
- The full HAL paper's frontier methodology (e.g. convex hull vs step frontier, CI treatment) was not reviewed.
