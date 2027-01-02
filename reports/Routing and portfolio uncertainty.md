# Statistically Defensible Carbon-Aware Routing and Correlated Portfolio Emissions Under Deep Uncertainty (Through December 2026)

> **Research draft, 2026-12-22.** Gemini generated this memo. Its claims have not been independently verified. Check the cited sources before using these figures for calibration.

**Companion machine-readable evidence inventories (18 primary records, schema v1.0.0):**
- [evidence_inventory.json](../research_notes/Routing%20and%20portfolio%20uncertainty/evidence_inventory.json)
- [evidence_inventory.csv](../research_notes/Routing%20and%20portfolio%20uncertainty/evidence_inventory.csv)

---

## Executive Summary & Epistemic Ledger

When endpoint energy, hardware, deployment region, grid intensity, and serving concurrency are simultaneously uncertain and correlated, naive point-estimate routing—and even pairwise symmetric-lognormal approximations like Gramly's current `router.py`—can issue **overconfident, economically absurd, or miscalibrated routing decisions**.

| Epistemic Class | Primary Sources Through Dec 2026 | Core Finding for Carbon-Aware Routing |
| :--- | :--- | :--- |
| **1. Theoretical & Statistical Foundations** | Gneiting & Raftery (2007, DOI `10.1198/016214506000001437`), Henriksson et al. (2015, DOI `10.1021/acs.est.5b04634`), Troffaes (`arXiv:1807.03705`), Halpern & Leung (`arXiv:1210.4853`), Iskandar et al. (`arXiv:2607.06570`), IPCC 2019 Vol. 1 Ch. 3 (`PORT-01`). | Comparative environmental ranking requires **dependent (shared) sampling**; severe prior ambiguity (unknown zone weights) requires **credal sets / E-admissibility / minimax regret**; calibration requires **strictly proper scoring rules** (Brier, Log, CRPS). |
| **2. Repo & Carbon-Routing Empirical Audits** | Gramly 17-model / 97-endpoint OpenRouter audit (`ROUT-01`), `arXiv:2608.06188` (`32x` concurrency swing), `arXiv:2602.19310` (contract reshuffling), `arXiv:2610.35230` (`+126-632%` cold-cache penalty, simulated), `GAR/GAR-PD` (`CARB-01`). | Under exact discrete-zone MC, **16/17** OpenRouter models abstain (and **17/17** under credal sets). The two pairwise "winners" in `router.py` carry implicit abatement costs of **\$13,936/tCO2e** (`mistral-nemo`) and **\$52,500/tCO2e** (`gemma-3-12b-it`). |
| **3. Public Validation Datasets** | OpenRouter snapshot (`ROUT-01`), UK NESO CC BY 4.0 (`GRID-01`), U.S. EIA-930 Public Domain (`GRID-02`), ENTSO-E / Fraunhofer Energy-Charts (`GRID-03`), Google CFE (`GRID-04`), Copilot Coding Agent traces (`TRACE-01`), Mooncake FAST'25 (`TRACE-02`), ML.ENERGY/MLPerf/Kestrel (`VAL-01`). | Combining open hourly grid traces + real multi-turn coding traces + clustered energy measurements enables fully offline, reproducible validation of joint routing, cache stickiness, and portfolio aggregation. |

---

## 1. Cross-Disciplinary Literature Synthesis

1. **Comparative LCA & Dependent Sampling (`STAT-02`, Henriksson et al., ES&T 2015):** In comparative environmental assessments, drawing independent Monte Carlo samples for alternatives A and B destroys statistical discriminability because shared background uncertainty (model architecture, base emission factors, hardware benchmarks) enters both sides twice. **Common Random Numbers (CRN)**—drawing shared latent factors once per Monte Carlo iteration and applying them jointly across all endpoints—cancels common epistemic variance exactly.
2. **Bayesian Decision Theory, Expected Regret, & Imprecise Probabilities (`DEC-01`, `DEC-02`, `DEC-03`):**
   - Standard Bayesian routing minimizes expected carbon $\mathbb{E}[E_k]$ or expected regret $R(k) = \mathbb{E}[E_k - \min_j E_j]$ under a single prior $p$.
   - When providers disclose only a candidate set of regions (e.g., `@US` or `{us-east-1, eu-west-1}`) with **no traffic-share distribution**, imposing a uniform or capacity-weighted prior invents precision. Imprecise-probability theory (`Troffaes`, `arXiv:1807.03705`; `Halpern & Leung`, `arXiv:1210.4853`; `Iskandar et al.`, `arXiv:2607.06570`) represents the unknown weights as a **credal set** $\mathcal{W}_k$ (the probability simplex over candidate zones) and evaluates **lower optimality probability** $\underline{P}(k \text{ optimal}) = \inf_{w \in \mathcal{W}} P_w(E_k = \min_j E_j)$, **E-admissibility** (the set of endpoints optimal under *at least one* plausible prior), and **credal EVPI envelopes**.
3. **Carbon-Aware Computing & LLM-Specific Constraints (`CARB-01` to `CARB-04`):**
   - **Constrained online routing (`GAR-PD`, `CARB-01`):** Formulates rolling carbon-budget routing as online primal-dual optimization with $O(\sqrt{T})$ regret subject to accuracy and $p_{95}$ latency SLOs.
   - **Concurrency dominance (`arXiv:2608.06188`, `CARB-02`):** Unobserved serving concurrency swings J/token up to `32x`, easily dominating `2-5x` regional grid-intensity gaps.
   - **Cache stickiness (`arXiv:2610.35230`, `CARB-04`):** Switching providers mid-conversation forfeits warm KV prefix caches, increasing turn emissions `+126%` to `+632%`.
   - **Attributional vs. consequential (`arXiv:2602.19310`, `CARB-03`):** That paper models companies renting cleaner data centres, and finds limited system-wide savings because power contracts are reshuffled. We make a similar argument for API routing, which the paper doesn't test: steering requests to a cleaner endpoint can displace other customers onto dirtier capacity. API routing is therefore a **Scope 2 attribution / disclosure demand signal**, not guaranteed short-run physical abatement.

---

## 2. Practical Mathematical Framework for Joint Probabilistic Routing

### 2.1 Factorized Shared-vs-Unshared Generative Model (Exact Discrete-Zone Mixture)

For a single model $m$ served by $K$ candidate endpoints $k \in \{1, \dots, K\}$, replace Gramly's symmetric lognormal `erf()` approximation with a **factorized Monte Carlo draw** ($S = 2,000\text{–}5,000$ draws, stdlib-only, `<5 ms` per model):

$$E_k^{(s)} = \underbrace{E_{\text{model}}^{(s)}}_{\text{Shared across all } k} \cdot \underbrace{m_{\text{hw}, k}^{(s)} \cdot m_{\text{prec}, k}^{(s)}}_{\text{Shared iff same HW / prec}} \cdot \underbrace{u_{\text{batch}, k}^{(s)} \cdot \text{PUE}_k^{(s)}}_{\text{Endpoint-specific (unless same host)}} \cdot \underbrace{I_{z_k^{(s)}}^{(s)}}_{\text{Exact discrete zone draw } z_k^{(s)} \sim w_k}$$

**Why this fixes three bugs in current `router.py`:**
1. **Exact discrete location mixtures:** Multi-region endpoints (e.g., France `40 g/kWh` vs Germany `350 g/kWh`) have **bimodal/multimodal** carbon distributions, not symmetric lognormals. Exact discrete sampling flips `google/gemma-3-12b-it` (`nextbit/int4`) from `P = 0.859` (confident winner) to **`0.735` (abstain)**, diverging by up to `15.9` percentage points (`openai/gpt-oss-20b`: `0.860` vs `0.700`).
2. **Partial shared-error cancellation:** In current `router.py`, `62 / 80` (`77.5%`) of endpoint pairs fail the binary `same_it` flag and receive *zero* shared-error cancellation. Factorized draws cancel $E_{\text{model}}^{(s)}$ across **100%** of pairs and cancel $m_{\text{hw}}^{(s)}$ whenever two endpoints share a chip family even at different quantizations.
3. **Joint optimality instead of pairwise `min P(A < B)`:** Pairwise `min_{j != k} P(E_k < E_j)` systematically overstates the probability that endpoint $k$ is truly the global best among $K$ endpoints (e.g., on `mistral-nemo`, pairwise `P = 0.86+` while true joint optimality $P(E_k = \min_j E_j) = 0.677$; on `gemma-3-12b-it`, joint optimality is only `0.407`).

### 2.2 Decision Metrics: Expected Regret, EVPI, Credal Abstention, and Economic Constraints

From the $S$ joint draws $\{E_1^{(s)}, \dots, E_K^{(s)}\}_{s=1}^S$:

1. **Joint Optimality Probability:**
   $$p_k^{\star} = \frac{1}{S} \sum_{s=1}^S \mathbf{1}\!\left[E_k^{(s)} = \min_{j} E_j^{(s)}\right]$$
2. **Expected Carbon Regret of Picking Endpoint $k$:**
   $$R(k) = \frac{1}{S} \sum_{s=1}^S \left(E_k^{(s)} - \min_{j} E_j^{(s)}\right)$$
   - The **Expected Value of Perfect Information (EVPI)**—the exact attributed carbon saved by full provider disclosure—is $\text{EVPI} = \min_k R(k)$ (ranging from `13.3%` on `mistral-nemo` to `81.1%` on `gpt-oss-120b` and `252 mg/req` on `glm-5` on the pinned snapshot).
   - **Expected Value of Partial Information (EVSI / EVPPI)** for disclosing a *single* attribute (e.g., region only, or hardware only) is computed via nested/regression conditioning $\text{EVPPI}(\theta) = \min_k \mathbb{E}[E_k] - \mathbb{E}_\theta[\min_k \mathbb{E}[E_k \mid \theta]]$, directly ranking which disclosure item is most valuable per model.
3. **Credal Abstention Rule (No Invented Zone Prior):**
   Evaluate $p_k^{\star}(w)$ across the extreme vertices of each undisclosed endpoint's zone simplex $\mathcal{W}_k$ (trivial: put `100%` weight on the dirtiest zone of $k$ and `100%` on the cleanest zone of competitors). Abstain (return the E-admissible tie-set) whenever:
   $$\underline{p}_k^{\star} = \inf_{w \in \mathcal{W}} p_k^{\star}(w) < \tau_{\text{conf}} \quad (\text{e.g., } \tau_{\text{conf}} = 0.85)$$
   *(Under this honest credal rule, **17/17** OpenRouter models currently abstain—quantifying why provider region/concurrency disclosure is a prerequisite for confident single-model endpoint routing.)*
4. **Economic Constraints (Implicit Carbon Abatement Cost & Carbon-Priced Objective):**
   Pure carbon routing without an economic constraint produces absurd markups on Gramly's own pinned snapshot (`ROUT-01`):

   | Model (`Router baseline audit.md`) | Full-Carbon Pick vs Cheapest | Attributed Saving (g / 1k req) | Extra Cost (\$/1k req) | **Implicit Abatement Cost (\$/tCO2e)** |
   | :--- | :--- | ---: | ---: | ---: |
   | `google/gemma-3-12b-it` | `nextbit/int4` vs `deepinfra/bf16` | `12.0 g` | `+$0.630` | **\$52,500 / tCO2e** |
   | `mistralai/mistral-nemo` | `mistral/eu` vs `io-net/fp8` | `18.8 g` | `+$0.262` | **\$13,936 / tCO2e** |
   | `z-ai/glm-5` | `siliconflow/fp8` vs `streamlake/fp8` | `608.6 g` | `+$0.840` | **\$1,380 / tCO2e** |
   | `deepseek-r1`, `llama-3.3-70b`, `qwen3.5-397b` | Full-carbon pick = cheapest | `0 g` (already cheapest) | `+$0.000` | **\$0 / tCO2e** |

   **Implementable economic decision rule:** Optimize expected **carbon-priced total cost** with a user-configurable shadow carbon price $\lambda$ (e.g., EPA Social Cost of Carbon $\lambda = \$190/\text{tCO}_2\text{e}$ or corporate internal price $\lambda = \$100\text{–}\$500/\text{tCO}_2\text{e}$) or an explicit max-cost-markup cap $(1 + \delta) \cdot C_{\min}$, plus a warm-cache switching penalty $E_{\text{cold\_prefill}}$ for multi-turn sessions (`CARB-04`):
   $$k^{\star} = \arg\min_{k \in \mathcal{A}_{\text{SLO}}} \left\{ C_k + \lambda \cdot \mathbb{E}\!\left[E_k + \mathbf{1}[k \neq k_{\text{prev}}] \cdot E_{\text{cold\_prefill}}\right] \right\}$$

---

## 3. Calibrating Routing Probabilities Under Limited, Clustered, and Biased Measurements

Empirical energy benchmarks (`VAL-01`: `452` ML.ENERGY rows, `18` MLPerf AC runs, `970` Kestrel windows) are **heavily clustered** (repeated batch/arrival sweeps on only `~25` unique models and `2-4` GPU families) and **systematically biased** (GPU-only vs AC wall, saturated vs interactive, vLLM vs TRT-LLM).

### 3.1 Strictly Proper Scoring Rules & Reliability Diagnostics (`STAT-01`)

To evaluate whether a router's predicted probabilities $\hat{p}_{ij} = P(E_i < E_j)$ and continuous predictive distributions $F_k$ are honest:
1. **Binary Pairwise Routing Calibration (Brier Score & Log Score):**
   $$\text{BS} = \frac{1}{M} \sum_{m=1}^M (\hat{p}_m - y_m)^2, \qquad \text{LogS} = -\frac{1}{M} \sum_{m=1}^M \left[y_m \log \hat{p}_m + (1 - y_m)\log(1 - \hat{p}_m)\right]$$
   Decompose Brier Score via the **Murphy decomposition** ($\text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$) to separate miscalibration from genuine lack of information.
2. **Continuous Energy Distribution Calibration (Log-space CRPS & Winkler Interval Score):**
   Evaluates both sharpness and coverage of each endpoint's predictive energy distribution $F_k$, preventing routers from cheating coverage with 100x bands.
3. **Decision-Weighted Expected Carbon Loss:**
   Score the router on realized excess carbon $E_{\hat{k}} - \min_j E_j$ on held-out pairs where true metered energy is known.

### 3.2 Grouped Validation, Effective Sample Size ($N_{\text{eff}}$), and Sample-Size Requirements

- **Effective sample size under clustering:** If $M$ total benchmark rows fall into $G$ clusters (model families or hardware platforms) of average size $\bar{n}$ with intra-cluster correlation $\rho_{\text{ICC}}$ (typically `0.5-0.8` across batch sweeps of the same model/GPU), the Kish design effect is:
  $$D_{\text{eff}} = 1 + (\bar{n} - 1)\rho_{\text{ICC}}, \qquad N_{\text{eff}} = \frac{M}{D_{\text{eff}}}$$
  On `Kestrel v2` (`M = 970`, `1` model, `54` series, $\rho_{\text{ICC}} \approx 0.7$), $N_{\text{eff}} \approx 20\text{–}40$, NOT `970`. On `ML.ENERGY v3` (`M = 452`, `22` models, $\bar{n} \approx 20.5$, $\rho_{\text{ICC}} \approx 0.6$), $N_{\text{eff}} \approx 35$.
- **Consequence for calibration:** With $N_{\text{eff}} \approx 35\text{–}50$, a 10-bin reliability diagram has standard error `±15-25` percentage points per bin! Therefore:
  1. **Always use grouped cross-validation** (Leave-One-Family-Out & Leave-One-GPU-Out) and **cluster block bootstrap** (resampling whole model families, never individual batch rows).
  2. **Limit recalibration to 1-2 parameters** (e.g., a single global temperature/variance inflation scalar $\alpha$ minimizing grouped out-of-fold Log Score or CRPS; never fit unconstrained isotonic regression on $N_{\text{eff}} < 100$).
  3. **Sample-size requirement for claiming `±5%` calibration precision at `p = 0.85`:** Requires $N_{\text{eff}} \ge \frac{1.96^2 \cdot 0.85 \cdot 0.15}{0.05^2} \approx 196$ **independent** model-hardware-provider clusters—far exceeding today's ~25 measured models. Routing probabilities should therefore be reported with **bootstrap confidence intervals on $p_k^\star$ itself** or **conservative lower bounds**.

---

## 4. Correlated Portfolio Emissions Across Thousands of Requests ($N = 10^3\text{–}10^6$)

Consider a user ledger of $N$ API calls ($i = 1, \dots, N$) to model $m$ on provider $p$. Each call's operational carbon decomposes into **shared epistemic factors** ($\theta_{\text{ep}}$: model size, hardware multiplier, site PUE, annual/hourly grid factor — correlation $\rho = 1$ across calls to the same model/provider) and **independent aleatoric factors** ($\varepsilon_{\text{al}, i}$: per-call batch size, queueing jitter, minor token/cache noise — independent across calls):

$$E_{\text{portfolio}} = \sum_{i=1}^N E_i = \exp(Z_{\text{ep}}) \sum_{i=1}^N \mu_i \exp(Z_{\text{al}, i}), \qquad Z_{\text{ep}} \sim \mathcal{N}(0, \sigma_{\text{ep}}^2), \quad Z_{\text{al}, i} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{al}}^2)$$

### 4.1 Exact Analytical & Monte Carlo Results (Why `report.py:_add()` Fails Both Ways)

By the Law of Large Numbers, as $N$ grows, the aleatoric sum concentrates tightly around its **mean** (NOT its median!):

$$\frac{1}{N} \sum_{i=1}^N \exp(Z_{\text{al}, i}) \xrightarrow{N \to \infty} \exp\!\left(\tfrac{1}{2}\sigma_{\text{al}}^2\right), \qquad \text{CV}_{\text{al}} = \sqrt{\frac{\exp(\sigma_{\text{al}}^2) - 1}{N}}$$

Therefore, for large $N$, the portfolio total $E_{\text{portfolio}}$ is itself approximately **lognormal** with:
- **Exact portfolio expected value (mean):** $\mathbb{E}[E_{\text{portfolio}}] = \left(\sum_{i=1}^N \mu_i\right) \exp\!\left(\tfrac{1}{2}(\sigma_{\text{ep}}^2 + \sigma_{\text{al}}^2)\right)$
- **Exact portfolio median (P50):** $\text{Med}(E_{\text{portfolio}}) \approx \left(\sum_{i=1}^N \mu_i\right) \exp\!\left(\tfrac{1}{2}\sigma_{\text{al}}^2\right)$
- **Exact portfolio 90% CI:** $\text{Med}(E_{\text{portfolio}}) \cdot \exp\!\left(\pm 1.64485 \cdot \sqrt{\sigma_{\text{ep}}^2 + \sigma_{\text{al,sum}}^2}\right)$, where $\sigma_{\text{al,sum}}^2 = \log\!\left(1 + \frac{\sum_i \mu_i^2}{(\sum_i \mu_i)^2}\left(e^{\sigma_{\text{al}}^2} - 1\right)\right) \to 0$ as $N \to \infty$.

**Live verification (`N = 1,000` calls, $\mu_i = 1.0\text{ g}$, $\sigma_{\text{ep}} = 0.55$, $\sigma_{\text{al}} = 0.45$, 4,000 MC trials):**

| Aggregation Method | Portfolio Mean (g) | Portfolio Median (g) | 90% CI `[P5, P95]` (g) | `P95 / P5` Width | Diagnosis |
| :--- | ---: | ---: | :--- | ---: | :--- |
| **Gramly `report.py:_add()` (linear sum)** | *(not reported)* | `1,000.0` | `[310.7, 3,218.4]` | **10.36x** | **Underestimates true mean by 22.3%** (`0.777x`) AND **overstates 90% CI width by 1.64x** (treats aleatoric noise as 100% correlated). |
| **Exact Hierarchical MC / Analytic** | **1,287.2** | **1,108.1** | **`[439.4, 2,779.7]`** | **6.33x** | Properly cancels per-call aleatoric noise ($\propto 1/\sqrt{N}$) while preserving irreducible shared epistemic uncertainty ($\sigma_{\text{ep}}$) and lognormal mean skew. |

For **multi-vendor / multi-model portfolios**, group calls by `(vendor_size_family, hardware_family, provider_site)` and run a single vectorized hierarchical Monte Carlo pass ($S = 2,000$, stdlib Python, `<20 ms` for 100,000 calls using exact group-level Fenton-Wilkinson / CLT collapse for the inner aleatoric sum!).

---

## 5. Independent Validation Datasets & Overlap Guardrails

| Validation Task | Recommended Public Datasets | Licence | Reproducibility |
| :--- | :--- | :--- | :--- |
| **Multi-endpoint routing & credal abstention** | `data/openrouter_endpoints_snapshot.json` (`ROUT-01`) + `data/annual_intensity.json` + `data/google_cfe.json` (`GRID-04`) | MIT / CC BY 4.0 / Apache-2.0 | `python3 scripts/audit_router_baselines.py --verify` |
| **Dynamic hourly grid routing & forecast error** | **UK NESO** (`GRID-01`, 30-min actual + 48h forecast) + **U.S. EIA-930** (`GRID-02`, 60+ BAs) + **Fraunhofer Energy-Charts** (`GRID-03`, EU zones) | CC BY 4.0 / Public Domain | Download historical CSVs; replay 8,760-hour routing schedules offline. |
| **Multi-turn cache stickiness & portfolio aggregation** | **GitHub Copilot Coding Agent Traces** (`TRACE-01`, June 2026) + **Mooncake FAST'25** (`TRACE-02`) | CC BY 4.0 / Apache-2.0 | `python3 scripts/replay_mooncake.py` and `studies/copilot/` |
| **Grouped IT-energy calibration & reliability diagrams** | **ML.ENERGY v3** + **MLPerf Power v4.0-5.1** + **Kestrel v2** (`VAL-01`) | Apache-2.0 / DOE Notice | LOFO/LOGO grouped CV; cluster bootstrap over models/GPUs. |

**Overlap guardrail:** Never treat `ROUT-01` (offline OpenRouter snapshot) as independent of Gramly's `provider_zones.json` or `provider_hardware.json` priors, and never treat repeated batch/rate rows inside `ML.ENERGY v3` or `Kestrel v2` as independent calibration trials.

---

## 6. Ranked Recommendations for Gramly

| Rank | Recommendation | Expected Accuracy / Decision Gain | Feasibility | Strength of Evidence | Concrete Implementation in Gramly |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Replace `router.py`'s symmetric lognormal `erf()` with Factorized Discrete-Zone Monte Carlo + Joint Optimality + EVPI** | **Very High** (fixes up to 15.9 pp probability error, flips false-confident `gemma-3-12b-it` to abstain, enables partial shared-error cancellation on 100% of pairs, and quantifies exact mg-CO2e disclosure value via EVPI) | **High** (~120 lines of stdlib Python in `router.py`, `<5 ms` per model) | **Strong** (mathematically exact for discrete mixtures + Henriksson 2015 CRN + verified empirically on all 17 OpenRouter models) | Implement `simulate_endpoints_mc(n=2000, seed=0)` drawing shared `E_model`, shared `m_hw`, endpoint `PUE/batch`, and exact discrete `z ~ w_k`; compute joint `p_opt`, `expected_regret_mg`, `evpi_mg`, and credal `p_opt_lower`. |
| **2** | **Add Economic Abatement-Cost Guardrail (`--carbon-price` / `--max-cost-markup`) to `router.py`** | **Very High** (prevents recommending \$13,936–\$52,500/tCO2e switches while keeping \$0/tCO2e wins) | **Very High** (~20 lines in `router.py` using existing endpoint pricing) | **Strong** (directly proven on Gramly's own `Router baseline audit.md` Section 3 table) | Add `--carbon-price-usd-per-t` (default e.g. `None` for pure carbon, optional `$190` EPA SCC or user value) and display implied `$/tCO2e` next to every routing recommendation. |
| **3** | **Replace `report.py:_add()` Linear Sum with Hierarchical Epistemic + Aleatoric Portfolio Aggregation** | **High** (eliminates ~22% underestimation of portfolio mean and ~1.6x artificial CI inflation across multi-thousand-call ledgers) | **High** (stdlib-only closed-form CLT inner sum + outer epistemic MC in `report.py`) | **Strong** (IPCC 2019 Vol. 1 Ch. 3 Approach 2 + exact analytical proof in Section 4.1) | Separate epistemic factors (vendor size quantile, hardware, PUE, grid) from aleatoric factors (per-call batch/length); report both portfolio **mean** and **median** alongside the true correlated 90% CI. |
| **4** | **Add Grouped Out-of-Fold Proper Scoring Rules (Brier, Log Score, CRPS) & Variance-Inflation Calibration to `scripts/validate_model.py`** | **Medium-High** (ensures `router.py` and `token_carbon.py` uncertainty bands are empirically calibrated rather than hand-tuned) | **High** (stdlib-only scoring functions on existing LOFO/LOGO splits) | **Strong** (Gneiting & Raftery 2007 `STAT-01`; avoids overfitting with $N_{\text{eff}} \approx 35$) | Compute grouped out-of-fold Log Score, CRPS, and 90% coverage across `ML.ENERGY v3` + `MLPerf AC`, fitting at most 1 global variance-inflation scalar $\alpha$. |
| **5** | **Add Offline Hourly Grid-Replay Routing Benchmark (UK NESO + U.S. EIA-930 + Mooncake)** | **Medium** (validates live dynamic routing vs static annual-mean placement and quantifies cache-stickiness trade-offs over 8,760 hours) | **Medium** (new external/offline study script using CC BY 4.0 / Public Domain grid CSVs) | **Moderate-Strong** (`GRID-01`, `GRID-02`, `TRACE-02`, `CARB-04`) | Replay hourly grid traces against pinned multi-region endpoints with Mooncake session arrivals to benchmark dynamic vs static routing and `--current-provider` cache stickiness. |

---

## 7. Questions That Cannot Be Resolved from Existing Public Evidence

1. **True intra-provider regional traffic weights $w_{k,z}$ and dynamic geo-load-balancing policies:** When an OpenRouter or hyperscaler endpoint lists multiple regions without per-request region headers, external observers cannot distinguish static uniform routing from latency-based or time-of-day follow-the-moon routing; credal sets remain the only honest representation.
2. **Real-time per-endpoint serving concurrency ($B_{k}(t)$) and queueing state:** Because public APIs do not expose current batch occupancy and OpenRouter's `latency_last_30m` / `throughput_last_30m` fields are frequently `null`, the `32x` concurrency-driven J/token variance (`CARB-02`) remains unobservable at routing time.
3. **Short-run consequential marginal emissions & multi-tenant backfill on third-party APIs (`CARB-03`):** Without internal cloud cluster dispatch telemetry and grid marginal-generator data (e.g., WattTime MOER vs. average grid intensity), it is impossible to verify whether routing a single tenant's API traffic produces physical grid-level CO2e abatement versus pure Scope 2 attribution shifting.
4. **Empirical correlation between vendor-level size errors across proprietary labs:** While errors within one vendor's model ladder (Opus/Sonnet/Fable) are strongly positively correlated, the cross-vendor correlation (OpenAI vs Anthropic vs Google) cannot be measured without ground-truth proprietary parameter counts.
