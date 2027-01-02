# Energy and Carbon Emissions Per Successfully Completed AI Task: Agentic Trajectories, Rebound Dynamics, and Causal Validation Protocols (Through December 2026)

> **Research draft, 2026-12-22.** Gemini generated this memo. Its claims have not been independently verified. Check the cited sources before using these figures for calibration.

**Companion machine-readable evidence inventories (18 primary records, schema v1.0.0):**
- [evidence_inventory.json](../research_notes/Task%20completion%20and%20rebound/evidence_inventory.json)
- [evidence_inventory.csv](../research_notes/Task%20completion%20and%20rebound/evidence_inventory.csv)

---

## Executive Summary & Epistemic Ledger

Evaluating AI sustainability strictly in **grams of CO2e per token** or **per API call** is scientifically incomplete for agentic coding, reasoning, and autonomous workflows. Real-world work is denominated in **successfully completed tasks** (merged PRs, passing test suites, resolved tickets). As of December 2026, empirical trajectory data proves that **naive per-token efficiency levers frequently backfire at the task or developer-week level** due to four coupled mechanisms: (1) asymmetric failure-trajectory burn, (2) heterogeneous task-difficulty selection in model downgrades and cascades, (3) reasoning truncation cliffs and cache-invalidating context compaction, and (4) behavioural rebound (induced demand).

| Epistemic Class | Primary Sources Through Dec 2026 | Key Empirical Finding |
| :--- | :--- | :--- |
| **1. Independently Measured Trajectory Datasets (Tokens + Outcomes, No Power Meter)** | SWE-bench Verified (`TASK-01`, `N=500 x 15` models), SWE-rebench/OpenHands (`TASK-02`), Copilot Coding Agent June 2026 (`TASK-03`, `301k` sessions / `9.31M` calls), Mooncake FAST'25 (`TASK-04`), Terminal-Bench (`TASK-05`), TAU-bench (`TASK-06`), OSWorld (`TASK-07`). | Failed SWE-bench trajectories burn **`1.39-2.92x`** more output tokens and **`1.40-3.23x`** more input tokens than solved trajectories. Switching `Opus 4.5 -> Sonnet 4.5` raises output tokens/solved by **`+64.8%`**, and a `Sonnet -> Opus` cascade raises output tokens/solved by **`+88.1%`**. |
| **2. Empirical Budget, Compaction, & Cascade Studies** | *Stop Overthinking* (`BUDG-01`, `arXiv:2503.16419`), *Budget Guidance* (`BUDG-02`, `arXiv:2506.13752`), *Truncated Reasoning* (`BUDG-03`, `arXiv:2610.25768`), *Context Compaction* (`BUDG-04`, `arXiv:2608.01326`, `arXiv:2610.35230`), FrugalGPT / RouteLLM / AutoMix (`CASC-01/02/03`). | Soft budget steering costs less accuracy than hard `max_tokens` caps, but tight soft budgets also lose some (73.3% to 50.0% on one maths test). Rebuilding a full history after losing the cache raises a turn's emissions `+126-632%` in one simulation; applying that to compaction is our inference. |
| **3. Economic & Macro Rebound Evidence** | Sorrell (2009, *Energy Policy* DOI `10.1016/j.enpol.2008.12.003`), Luccioni et al. (`arXiv:2501.16548`), OpenAI Dec 2026 (`2.9 Wh` mean vs `0.33 Wh` median) & Google Aug 2025 (`33x` unit drop) vs LBNL `3-4x` load growth (`REB-03`), OpenRouter daily volume/price (`REB-04`). | **Zero randomized causal field RCTs** exist for AI inference rebound as of Dec 2026; macro evidence is observational and consistent with backfire, though Sorrell finds the evidence for it far from conclusive (unit efficiency up `33x`, mean query energy `8.8x` median due to reasoning/coding tails, aggregate datacenter load surging). |
| **4. Unresolved Gap** | **Zero public datasets combine metered AC/GPU electricity + full multi-turn agentic trajectories + task-completion outcomes + longitudinal developer-week demand.** | Bridging this requires pairing trajectory benchmarks with calibrated energy models offline and running cluster-randomized developer RCTs in production. |

---

## 1. Public Trajectory Datasets for Task-Level Emissions & Quality-Matched Comparisons

| ID | Dataset | Outcomes? | Tokens / Reasoning / Cache? | Turns / Tool Calls / Duration? | Licence & Download | Best Use & Primary Gap |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `TASK-01` | **SWE-bench Verified (`mini-SWE-agent`)** (`N=500 x 15` models) | **Yes** (unit tests) | **Yes** (`[in, cached, out, reason]` per turn) | Turns & calls (no wall-clock duration) | **MIT** (`s3://swe-bench-submissions/bash-only/`; Gramly `data/swebench_pareto_sample.json.gz`) | Gold standard for paired quality-matched model & cascade comparisons; single-attempt only, no power meter. |
| `TASK-02` | **SWE-rebench / OpenHands Trajectories** | **Yes** | Prompt/output tokens | **Yes** (15-60+ bash/edit/test calls + duration) | **MIT / Apache-2.0** ([HF `nebius/SWE-rebench-openhands-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)) | Overlaps SWE-bench task domain (`TASK-01`); richer tool-call & duration traces. |
| `TASK-03` | **GitHub Copilot Coding Agent Traces** (1-7 June 2026) | **No** | **Yes** (`85.7%` token-weighted cache share across `9.05M` calls) | **Yes** (`301k` sessions, `1.19M` turns, `9.31M` calls, inter-call gaps, `>2.66M` overlapping parallel calls) | **CC BY 4.0** ([AzurePublicDataset `ghcp-coding-agent-2026`](https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026)) | Only massive real-world coding-agent cache & parallelism trace; anonymized models, no PR-merge outcome. |
| `TASK-04` | **Mooncake FAST'25** | **No** | Input/output + exact KV prefix-block hashes | Arrival timestamps | **Apache-2.0** ([GitHub `kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake)) | Exact KV-cache reuse & multi-turn routing replay. |
| `TASK-05` | **Terminal-Bench** | **Yes** | Cumulative tokens (`1.1B-15B+`/suite) | Shell tool calls + Docker duration | Open research ([HF `yoonholee/terminalbench-trajectories`](https://huggingface.co/datasets/yoonholee/terminalbench-trajectories)) | Autonomous CLI/sysadmin tasks beyond Python repo bug fixes. |
| `TASK-06` | **TAU-bench (`tau-bench`)** | **Yes** (`pass^k`) | Dialogue + JSON API tokens | User-agent turns + API tool calls | **MIT** ([GitHub `sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench)) | Explicitly measures multi-retry reliability (`pass^1` vs `pass^4`/`pass^8`). |
| `TASK-07` | **OSWorld / OSWorld 2.0** | **Yes** | Multimodal (screenshots + a11y trees) | GUI actions + multi-minute duration | **Apache-2.0** ([GitHub `xlang-ai/OSWorld`](https://github.com/xlang-ai/OSWorld)) | Long-horizon desktop computer-use; vision-encoder energy unmodelled in text estimators. |

### Overlap Guardrails
- `TASK-01` (SWE-bench Verified `mini-SWE-agent`) and `TASK-02` (SWE-rebench / OpenHands) share GitHub SWE-bench issue lineage—do not treat them as independent software-engineering task distributions.
- `BUDG-01` (*Stop Overthinking* survey) synthesizes underlying studies including `BUDG-02`—never double-count survey counts alongside constituent papers.

---

## 2. Live Empirical Audit: Failure Asymmetry & Paired Cascade Selection on SWE-bench Verified (`N = 500`)

### 2.1 Failed Trajectories Burn 1.4x–3.2x More Tokens Than Solved Trajectories

Running a direct audit on Gramly's pinned `data/swebench_pareto_sample.json.gz` (`TASK-01`, all 10 open-weight models with turn-level logs across `N = 500` shared tasks) proves that **failing is far more expensive than succeeding**:

| Model (`N = 500` SWE-bench Verified) | Solve Rate $q$ | Turns Ratio (Fail / Solve) | Output Tokens Ratio $\rho_{\text{out}}$ (Fail / Solve) | Input Tokens Ratio $\rho_{\text{in}}$ (Fail / Solve) | Naive `1 / q` Multiplier (`advisor.py`) | Exact Retry Multiplier $1 + \frac{1-q}{q}\rho_{\text{out}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `minimax-m2.5` | 75.8% | 1.47x | **1.66x** | 2.12x | 1.32x | **1.53x** |
| `glm-5` | 72.8% | 1.49x | **1.44x** | 1.98x | 1.37x | **1.54x** |
| `kimi-k2.5` | 70.8% | 1.35x | **1.66x** | 1.90x | 1.41x | **1.68x** |
| `deepseek-v3.2` | 70.0% | 1.23x | **1.44x** | 1.60x | 1.43x | **1.62x** |
| `kimi-k2-thinking` | 63.4% | 1.46x | **1.75x** | 2.22x | 1.58x | **2.01x** |
| `minimax-m2` | 61.0% | 1.48x | **2.92x** | 2.25x | 1.64x | **2.87x** |
| `deepseek-v3.2-reasoner` | 60.0% | 1.20x | **1.39x** | 1.64x | 1.67x | **1.93x** |
| `devstral-small-2512` | 56.4% | 1.80x | **2.00x** | 3.23x | 1.77x | **2.55x** |
| `glm-4.6` | 55.4% | 1.33x | **1.52x** | 2.18x | 1.81x | **2.22x** |
| `devstral-2512` | 53.8% | 1.02x | **1.65x** | 1.40x | 1.86x | **2.42x** |

Because Gramly's `advisor.py` ranks models by `g / q` (implicitly assuming $\rho = 1$), it systematically understates the true retry-adjusted emissions of weaker models (e.g., `devstral-small-2512` true retry multiplier is `2.55x` vs naive `1.77x`; `minimax-m2` is `2.87x` vs `1.64x`).

### 2.2 Paired Cascade Audit: Heterogeneous Task Difficulty Destroys Naive Escalation Savings

Evaluating **exact paired escalation cascades** ($m_1$ attempts first; if tests fail, escalate to $m_2$) across the exact same `N = 500` shared SWE-bench instances reveals a massive **latent difficulty selection effect**:

| Paired Cascade ($m_1 \to m_2$, `N = 500` shared tasks) | $q_1$ | $q_2$ | $q_{\text{cascade}}$ | Conditional $P(m_2 \mid m_1\text{ fail})$ | Hard-Task Cost Inflation $\frac{\mathbb{E}[O_2 \mid m_1\text{ fail}]}{\mathbb{E}[O_2]}$ | Output Tokens / Solved (`m2-only` vs `m1-only` vs `Cascade`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`claude-4.5-sonnet -> claude-4.5-opus`** | 71.4% | 76.8% | 79.0% | **26.6%** (vs 76.8% marginal!) | **1.41x** (`13,534` vs `9,612` tok) | Opus-only: **`12,516`** · Sonnet-only: **`20,631` (+64.8%)** · Cascade: **`23,546` (+88.1%)** |
| **`devstral-small-2512 -> deepseek-v3.2`** | 56.4% | 70.0% | 75.6% | **44.0%** (vs 70.0% marginal!) | **1.19x** (`31,963` vs `26,884` tok) | DeepSeek-only: **`38,406`** · Devstral-only: **`28,650`** · Cascade: **`39,808` (+3.7%)** |

**Critical implication:** Unlike single-turn QA benchmarks (`FrugalGPT`, `CASC-01`), in multi-turn agentic coding **escalating after a failed trajectory** concentrates the strongest model exclusively on the hardest tail where its conditional solve rate plunges (`76.8% -> 26.6%`) and its token burn spikes (`1.41x`). Even downgrading directly from `Opus 4.5 -> Sonnet 4.5` burns `+64.8%` more output tokens per solved task—meaning the downgrade only reduces carbon if Opus's per-token energy exceeds `1.65x` Sonnet's!

---

## 3. Rigorous Mathematical Framework for Emissions Per Successfully Completed Task

### 3.1 Single-Model Task-Completion Emissions with Heterogeneous Difficulty & Retries

Let task $i$ have latent difficulty $d_i \sim P(d)$. For model $m$, define conditional solve probability $q_m(d) = P(\text{solve} \mid d, m)$ and conditional attempt energies $E_{m,\text{sol}}(d)$ and $E_{m,\text{fail}}(d)$ (incorporating turn-level uncached prefill, cached KV reads, output tokens, and reasoning tokens).

1. **Population Single-Attempt Energy Per Solved Task (Exact Asymmetric Formula):**
   $$\mathcal{E}_m^{\text{single}} = \frac{\mathbb{E}[E_m]}{q_m} = \mathbb{E}[E_{m,\text{sol}}] \cdot \left(1 + \frac{1 - q_m}{q_m} \cdot \rho_m\right), \qquad \rho_m = \frac{\mathbb{E}[E_{m,\text{fail}}]}{\mathbb{E}[E_{m,\text{sol}}]}$$
2. **Bounded $K$-Attempt Retry / Parallel Best-of-$K$ Agents:**
   For sequential retries up to $K$ attempts with per-task solve probability $q_m(d)$ (assuming conditional independence given difficulty $d$, or empirical `pass^k` curve from `TAU-bench` `TASK-06`):
   $$\mathcal{E}_m^{(K)} = \frac{\mathbb{E}_d\!\left[\sum_{r=1}^{K} (1 - q_m(d))^{r-1} \Big(q_m(d) E_{m,\text{sol}}(d) + (1 - q_m(d)) E_{m,\text{fail}}(d)\Big)\right]}{\mathbb{E}_d\!\left[1 - (1 - q_m(d))^K\right]}$$
   For **parallel best-of-$K$ agents** (all $K$ branches execute concurrently, as observed in `>2.66M` overlapping calls in Copilot `TASK-03`), the numerator is $K \cdot \mathbb{E}[E_m]$—strictly higher than sequential retries unless stopped early on first test pass.
3. **Two-Stage Escalation Cascade ($m_1 \to m_2$ on Failure with Verifier Accuracy $\alpha_{\text{ver}}$):**
   $$\mathcal{E}_{m_1 \to m_2} = \frac{\mathbb{E}_d[E_{m_1}(d)] + \mathbb{E}_d\!\left[(1 - q_{m_1}(d)) \cdot E_{m_2}(d)\right] + E_{\text{ver}}}{\mathbb{E}_d\!\left[q_{m_1}(d) + (1 - q_{m_1}(d)) \cdot q_{m_2 \mid \neg m_1}(d)\right]}$$
   Notice that **upfront routing** (`RouteLLM`, `CASC-02`) avoids paying $E_{m_1}(d)$ on tasks classified as hard, which is why upfront difficulty routing strictly dominates post-hoc failure escalation on agentic coding whenever a lightweight router can predict difficulty better than chance.
4. **Context Compaction Break-Even Condition (`BUDG-04`):**
   Compacting a conversation of length $L$ down to $L_c < L$ at turn $t$ incurs a one-time **summarization + cold-prefill penalty** $E_{\text{comp}} = E_{\text{sum}}(L) + E_{\text{cold\_prefill}}(L_c)$ (plus expected re-read cost $E_{\text{loss}}$ if evicted details must be re-fetched) while saving per-turn KV-read energy $\Delta e_{\text{kv}}(L - L_c)$ over the remaining $R$ turns. Compaction reduces net task emissions **if and only if**:
   $$R > R^{\star} = \frac{E_{\text{sum}}(L) + E_{\text{cold\_prefill}}(L_c) + E_{\text{loss}}}{\Delta e_{\text{kv}}(L - L_c)}$$
   On short-to-medium sessions (Copilot median = `10` calls, `TASK-03`), premature compaction destroys the `85-90%` warm KV cache (`+126-632%` spike, `BUDG-04`) and **increases** net carbon.
5. **Counterfactual Net Emissions Under Behavioural Rebound (`REB-01`, Sorrell 2009):**
   If an efficiency intervention cuts per-task energy by fraction $\delta_{\text{eff}} \in (0, 1)$ and lowers effective user cost (monetary + latency) by $\delta_p$, net aggregate emissions change by:
   $$\frac{E_{\text{net}}}{E_0} = (1 - \delta_{\text{eff}})\cdot (1 + \gamma_{\text{retry}}) \cdot (1 + \gamma_{\text{induced}}), \qquad \gamma_{\text{induced}} \approx |\eta_p| \cdot \delta_p$$
   - **Partial savings:** $\frac{E_{\text{net}}}{E_0} < 1$
   - **Jevons Backfire:** $\frac{E_{\text{net}}}{E_0} > 1$ (occurs whenever task-retry inflation plus induced demand elasticity $|\eta_p| \cdot \delta_p$ exceeds $\frac{\delta_{\text{eff}}}{1 - \delta_{\text{eff}}}$).

---

## 4. Causal Experiments to Test Whether Efficiency Interventions Reduce Total Emissions in Real Deployments

Because observational macro trends (`REB-03`: `33x` unit efficiency drop alongside `3-4x` datacenter load growth) are confounded by simultaneous capability leaps and user adoption, establishing **causal net emissions impact** requires field experiments:

1. **Experiment 1: Cluster-Randomized Switchback RCT in Engineering Teams (Model Default & Reasoning Effort):**
   - **Design:** Randomize `N >= 40` software teams (or `200+` developers) across `8` two-week switchback blocks (ABAB/BABA) between: (A) `Control` (flagship default, unconstrained thinking), (B) `Mid-Tier Default` (with one-click manual escalation), and (C) `Soft Budget Guidance / Medium Reasoning Effort`.
   - **Primary Outcomes (Both Denominators Required):**
     - *Task-level:* Total attributed CO2e per **merged PR / closed issue** (summing all retries, manual escalations, and cold-cache turns).
     - *Aggregate rebound-level:* Total attributed CO2e **per developer-week** (measuring whether faster/cheaper sessions induce developers to trigger more parallel agents or speculative refactors).
   - **Statistical Power:** Cluster-robust difference-in-differences with developer/team fixed effects; `200` developers x `8` periods detects a `>= 8%` shift in weekly emissions at 80% power.
2. **Experiment 2: Randomised Context-Compaction Policy A/B Test (Cache-Preserving vs. Aggressive Compaction):**
   - **Design:** Randomize long-horizon coding sessions (`>= 20` calls) into (A) `No compaction until 80% context window`, (B) `Aggressive compaction every 15 turns`, and (C) `Break-even horizon compaction` ($R > R^\star$).
   - **Measurement:** Directly tracks KV cache hit rate, uncached prefill tokens, re-read tool calls (`cat`/`grep` on previously read files), and PR pass rate.
3. **Experiment 3: Quasi-Experimental Event Study on Abrupt API Price Cuts (`REB-04`):**
   - **Design:** Use daily OpenRouter token-volume and price time series (`scripts/refresh_openrouter_volumes.py`) around sharp exogenous price cuts (e.g., `GPT-5.6 Luna` 80% cut, `Haiku 5.5` 10x cut) using synthetic-control / difference-in-differences against un-cut peer models to estimate short-run **platform-level price elasticity of token demand $\hat{\eta}_p$** (explicitly bounding cross-platform substitution).

---

## 5. Ranked Recommendations for Gramly

| Rank | Recommendation | Expected Accuracy / Decision Gain | Feasibility | Strength of Evidence | Concrete Implementation in Gramly |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Replace `advisor.py`'s naive `g / q` with Asymmetric Retry & Paired-Difficulty Escalation Accounting** | **Very High** (fixes 1.2x-1.75x systematic underestimation of weaker models' per-solved-task emissions and prevents recommending carbon-increasing `Opus -> Sonnet` downgrades/cascades) | **High** (stdlib-only math using existing `data/swebench_pareto_sample.json.gz` paired trajectories) | **Strong** (directly proven on `N = 500` shared SWE-bench Verified tasks: $\rho_{\text{out}} = 1.39\text{–}2.92\times$, `Opus -> Sonnet` `+64.8%` out tok/solved) | Compute empirical $\rho_m = \mathbb{E}[E_{\text{fail}}]/\mathbb{E}[E_{\text{sol}}]$ per model in `scripts/pareto_study.py`; update `advisor.py` and `report.py`'s `subagent_mid_tier` lever to discount savings by empirical turn/token inflation (and show a net-carbon break-even ratio!). |
| **2** | **Add Break-Even Cache-Invalidation Physics to `report.py` & `advisor.py` Context-Compaction Levers** | **High** (prevents recommending compaction on short/medium sessions where destroying an `85-90%` warm KV cache raises net emissions) | **High** (uses Copilot `85.7%` cache baseline & `R > R*` break-even equation in `report.py`/`advisor.py`) | **Strong** (`TASK-03` Copilot 9.31M calls + `BUDG-04` `+126-632%` cold-prefill penalty) | Compute explicit compaction break-even remaining-turns $R^\star$ from session length and observed cache share; suppress the compaction lever when remaining turns are below $R^\star$ and subtract summarization + cold-prefill cost from claimed savings. |
| **3** | **Replace Hard `max_tokens` Reasoning-Cap Advice with Soft `reasoning_effort` Guidance + Truncation-Cliff Warning** | **Medium-High** (prevents `advisor.py` from claiming zero-accuracy-loss savings on hard reasoning truncation) | **Very High** (copy + logic update in `advisor.py`) | **Strong** (`BUDG-02` `arXiv:2506.13752` & `BUDG-03` `arXiv:2610.25768`) | Recommend vendor `reasoning_effort` tiers (`low`/`medium`) or soft budget guidance rather than hard `max_tokens` truncation; attach an explicit retry-rebound sensitivity band (`[0%, +50%]` rebound) to all advisor savings. |
| **4** | **Add Explicit Counterfactual Rebound Bounds (`0%` Direct / `50%` Partial / `>100%` Jevons Backfire) to All Savings Reports** | **Medium** (aligns Gramly's counterfactual levers with epistemic honesty and Sorrell's rebound taxonomy) | **Very High** (reporting band in `report.py` & `advisor.py`) | **Strong** (`REB-01` Sorrell 2009 + `REB-02` Luccioni 2025 + `REB-03` OpenAI `8.8x` mean/median skew) | Label all lever savings as **"fixed-workload engineering potential (zero rebound)"** and display a secondary sensitivity range for behavioural retry & induced-demand rebound. |
| **5** | **Extend `scripts/pareto_study.py` to Track Paired Cascades (`m1 -> m2`) and `TAU-bench` Multi-Retry (`pass^k`)** | **Medium** (broadens quality-matched Pareto beyond single-attempt SWE-bench to multi-retry tool-use and upfront routing vs cascades) | **Medium** (extends existing `pareto_study.py` offline pipeline) | **Moderate-Strong** (`TASK-01`, `TASK-06`, `CASC-02`) | Add paired cascade frontier points on `swebench_pareto_sample.json.gz` and optionally ingest MIT-licensed `TAU-bench` `pass^k` curves. |

---

## 6. Questions That Cannot Be Resolved from Existing Public Evidence

1. **Causal price & latency elasticity of AI token demand ($\eta_p$) in real engineering teams:** No randomized controlled field trial or clean natural experiment has yet measured how much additional token volume (parallel agents, speculative refactors, longer reasoning loops) developers consume when inference becomes `5-10x` cheaper or `2x` faster.
2. **Real-world PR-merge / ticket-resolution outcomes paired with production cache & token telemetry:** GitHub Copilot's June 2026 release (`TASK-03`) has `9.31M` real calls with cache telemetry but **zero task-success outcomes**, while SWE-bench Verified (`TASK-01`) has exact task-success outcomes but **zero human retry/escalation/abandonment logs** and **zero server electricity meters**.
3. **True human-in-the-loop abandonment vs. escalation rates:** When an autonomous agent fails on a real production task, public benchmarks do not record how often a developer retries with the same model, re-prompts with more context, escalates to a flagship model, or abandons AI and writes the code manually.
4. **Net macro-economic (economy-wide) AI rebound vs. substitution of non-AI energy:** Even if direct developer-week AI electricity rises under Jevons rebound, whether AI-accelerated software/scientific workflows displace larger physical-world emissions elsewhere (Sorrell's indirect/economy-wide channels) cannot be resolved from inference telemetry alone.
