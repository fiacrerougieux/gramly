# Calibrating the uncertainty ranges of an LLM inference energy and carbon estimator

Scope: methods, scoring metrics, validation datasets, precedents and router-probability calibration for an estimator that outputs low/central/high gCO2e per token from model size, hardware, PUE and grid intensity. Research done 13 Dec 2026, in 16 tool calls. Formulas marked "standard" are textbook statistics that I did not re-verify against a primary source in this session.

## 1. Which methods suit this (hierarchical Bayes, conformal, quantile regression, correlated Monte Carlo), given tens to hundreds of measurements?

### Takeaway
No published LLM energy estimator reports interval coverage. The literature reports point errors only: MAPE, maximum percent error, or a handful of comparison points. With tens to hundreds of measurements, the practical recipe has three steps. (a) Keep the physics/FLOP structure as the mean model. (b) Put a small hierarchical (partially pooled) log-scale error model on top, with separate terms for measurement, operational variability and missing knowledge. (c) Apply split-conformal or quantile recalibration on a held-out set, so coverage is guaranteed regardless of whether the Bayesian model is right. Pure quantile regression needs more data than is available.

### Cited Findings
- The closest prior work is the Probabilistic Carbon Accounting Model (PCAM, NeurIPS 2025, Zhang, Fang, Deng, Wang). It builds parameter distributions for processors, memory and storage from an aggregated carbon dataset. It reports a maximum error of 7.44%, against 108.51% for LLMCarbon. The public page reports no intervals or coverage. — [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/119541)
- LLMCO2 is a regression model for inference carbon. It is evaluated with MAPE and an "error-bound accuracy" metric, against GPU measurements averaged over repeated runs. It produces no intervals. — [LLMCO2, arXiv 2410.02950](https://arxiv.org/pdf/2410.02950)
- LLMCarbon (2023, possibly dated) is an equation-based estimator. It reports at most 8.2% difference from Google's published training footprints, which is a point check only. — [LLMCarbon, arXiv 2309.14393](https://arxiv.org/pdf/2309.14393)
- "From Tokens to Watt-hours" (Vartziotis et al., arXiv 2607.26571, Jul 2026, CC BY 4.0) is an analytical H100 GPU-level estimator. It has separate prefill and decode terms and splits energy into compute, parameter-access, KV-write and attention-read components. Its memory-traffic coefficients are fitted by "constrained least-squares fitting over a small number of parameters", explicitly because of "limited data points". It is then compared with 4 measured points from Caravaca et al. at 500 input and 500 output tokens. Errors are 27.2% (8B), 23.4% (24B), 4.7% (70B) and 26.8% (72B). The estimator excludes CPU, host memory, networking, PSU losses, cooling and PUE. — [arXiv 2607.26571](https://arxiv.org/pdf/2607.26571)
- An R-ICE prompt-level regression estimator reports about 15% average prediction error, again a point metric. — [search summary pointing to arXiv 2506.08727](https://arxiv.org/pdf/2506.08727)
- Split conformal prediction gives finite-sample, distribution-free coverage. The plain (1-α) sample quantile of calibration residuals undercovers. The fix is to use the quantile at level ⌈(1-α)(n+1)⌉/n. — [Tibshirani lecture notes](https://www.stat.berkeley.edu/~ryantibs/statlearn-s24/lectures/conformal.pdf); overview in [Angelopoulos and Bates, arXiv 2107.07511](https://arxiv.org/abs/2107.07511v6), which also covers extensions for distribution shift.
- In LCA practice, ecoinvent models unit-process uncertainty as lognormal. Its parameters come from a deterministic value, a "basic uncertainty" and pedigree-matrix scores. The lognormal is chosen partly because it is non-negative in Monte Carlo runs. — [ecoinvent support: uncertainties](https://support.ecoinvent.org/uncertainties)

### Inferences
- **Recommended model (log scale).** Write log E_obs,i = log f(x_i; θ) + b_hw[i] + b_engine[i] + b_scope[i] + ε_op,i + ε_meas,i, where f is the existing FLOP/memory/PUE formula.
  - The b terms are partially pooled random effects with half-normal priors on their SDs. They capture "missing knowledge": unknown kernel efficiency, batch policy, and the GPU-only vs node scope gap.
  - ε_op captures operational variability (batch size, context length, utilisation).
  - ε_meas captures measurement error. It is bounded by published NVML/RAPL accuracy, or set to a small fixed prior when runs are not repeated (ML.ENERGY and TokenPowerBench report no repeat runs, see section 3).
  - Carbon then multiplies in PUE and grid intensity as independent, known-range distributions. Grid intensity is an exogenous input with its own data-source uncertainty, not something fitted from energy data.
  - Fit with Stan, PyMC or numpyro. With 50–300 points and 3–5 variance components this is tractable. Use weakly informative priors so the posterior does not collapse when a group has only 1–3 points.
- **Why log scale.** Errors in the literature are multiplicative (5–27% relative), and energies span roughly 3 orders of magnitude (0.15 J/token to over 60 J/token, section 3). A lognormal error is also the LCA convention.
- **Correlated Monte Carlo.** If the team keeps forward Monte Carlo instead, the parameters that must be correlated are:
  - GPU power draw and utilisation (negatively correlated with batch size)
  - energy per token and batch size
  - PUE and season or ambient temperature
  - grid intensity and time of day
  Use a Gaussian copula on log-parameters, or sample from joint empirical rows. Independent uniform ranges overstate the spread when parameters partly cancel and understate it when they compound. The likely current failure mode is that "high" combines every worst case, which is very wide but has unknown probability.
- **Conformal as the safety net.** Take the log-ratio residuals r_i = log(E_obs/E_central) on a held-out calibration set. Set q = the ⌈(1-α)(n+1)⌉-th smallest |r_i|. The interval is [E_central·e^(-q), E_central·e^(q)].
  - With n = 40 and α = 0.2 this is the 33rd smallest of 40 residuals.
  - A better variant is locally adaptive or normalised: divide r_i by the model's predicted log-SD, so intervals widen for extrapolation (new hardware, frontier sizes). This is conformalised quantile regression (CQR) applied to the Bayesian quantiles.
  - Conformal requires exchangeability. Measurements from a new hardware generation are not exchangeable with H100 data, so calibrate per hardware family, or use group-conditional (Mondrian) conformal by hardware class.
- **Quantile regression alone** (linear or gradient boosting on log scale) needs roughly 10/α points per quantile to be stable, so a few hundred points at α = 0.1. It is feasible only as a second-stage model, and only once combined datasets reach several hundred rows.
- **Small-n trade-off summary.**
  - Hierarchical Bayes: uses structure and handles grouping, but its coverage is only as good as the model.
  - Conformal: guarantees marginal coverage, but intervals are wide when n is small, and coverage is marginal rather than conditional.
  - Correlated MC: transparent, but unvalidated unless its quantiles are checked.
  - Recommended combination: hierarchical Bayes, then a conformal or isotonic recalibration of its quantiles, evaluated by leave-one-group-out (for example leave-one-hardware-out or leave-one-model-family-out) cross-validation.

### Gaps
- I found no paper that reports empirical interval coverage for any LLM energy or carbon estimator. PCAM's full paper might; only the poster page was read.
- I found no published estimate of the NVML measurement error SD for H100 or B200 in the sources read.
- I did not read the Caravaca et al. dataset used by the 2607.26571 comparison.

## 2. Scoring metrics: coverage, interval/Winkler score, CRPS, PIT, sharpness, bias. Formulas and reporting

### Takeaway
Report empirical coverage with a binomial confidence interval at two nominal levels (for example 50% and 90%), mean interval width on log scale (sharpness), mean log-ratio bias, the interval score at the same levels, CRPS if full predictive distributions exist, and a PIT histogram. The interval score and CRPS are strictly proper, so they cannot be gamed by wide intervals.

### Cited Findings
- The interval score is strictly proper for a pair of quantiles (Gneiting and Raftery 2007, Theorem 3). The CRPS is strictly proper for all univariate predictive distributions and equals the integral of interval scores over all nominal levels. — [arXiv 2504.01781](https://arxiv.org/pdf/2504.01781)
- The 2007 work had a precursor, the 2005 University of Washington technical report 463R covering quantile and interval forecasts. — [DTIC ADA454828](https://apps.dtic.mil/sti/pdfs/ADA454828.pdf)
- ASHRAE Guideline 14 uses NMBE (bias) and CV(RMSE) as calibration criteria for building energy models. A model counts as calibrated at NMBE within ±10% and CV(RMSE) ≤ 30% for hourly data, or ±5% and ≤ 15% for monthly data. — [Burman et al. 2020 SimBuild](https://discovery-pp.ucl.ac.uk/10117731/3/Burman_2020_BPA_SimBuild_JainN.pdf); [NREL 70865](https://www.nrel.gov:443/docs/fy19osti/70865.pdf)

### Inferences (formulas are standard)
- **Empirical coverage.** Ĉ_α = (1/n) Σ 1{l_i ≤ y_i ≤ u_i}. Report it with a Wilson or Clopper-Pearson 95% CI.
  - At n = 40 and nominal 90%, the binomial SD is about 4.7 points, so coverage between about 81% and 99% is statistically consistent with calibration. Small samples cannot distinguish 85% from 90%.
  - Report lower-tail and upper-tail misses separately. Asymmetric misses reveal bias.
- **Interval (Winkler) score at central (1-α) level.** IS_α(l,u;y) = (u − l) + (2/α)(l − y)·1{y<l} + (2/α)(y − u)·1{y>u}. Lower is better. Compute it on log energy so that each model size counts equally, and average over the test points.
- **CRPS.** CRPS(F,y) = ∫ (F(z) − 1{z ≥ y})² dz = E|X − y| − ½E|X − X′|. Compute it from posterior or Monte Carlo samples with the `properscoring` or `scoringrules` packages, on log scale.
  - If only quantiles are available, use the quantile (pinball) loss averaged over levels as an approximation.
- **PIT.** u_i = F_i(y_i). A histogram of u_i should be flat.
  - A U shape means intervals are too narrow (overconfident).
  - A hump means they are too wide.
  - A slope means bias.
  - With n < 100, use 5–10 bins, or plot the empirical CDF of the PIT values against the diagonal with a Kolmogorov-Smirnov band.
- **Sharpness.** Report the mean and median of log(u/l), or equivalently the ratio high/low. Sharpness only matters subject to calibration: compare sharpness between methods only when both are calibrated.
- **Bias.** Mean log-ratio, mean(log(y/ŷ_central)), reported as a multiplicative factor e^bias. Also report median absolute log error. An NMBE- and CV(RMSE)-style pair (ASHRAE 14) gives an engineering-familiar point-accuracy summary.
- **Reporting table**, one row per held-out split (leave-one-hardware-out, leave-one-family-out, plus a dataset-shift split such as GPU-only vs node): n, coverage at 50% and 90% (with CI), mean IS_0.1, CRPS, median width ratio, bias factor, and a PIT histogram figure.

### Gaps
- I did not retrieve the Gneiting and Raftery 2007 JASA text directly. The formulas above are standard and match the cited secondary source's description, but theorem numbering comes from that secondary source.

## 3. Public measured LLM inference energy datasets for held-out validation

### Takeaway
Most public data is **GPU-only** on H100/A100/B200 with no repeat-run variance. Only Google (production, aggregate) and TokenPowerBench (node-level, via IPMI/PDU) go beyond the GPU. Validation must therefore model a "scope" offset (GPU to node to facility) explicitly. Comparing a PUE-inclusive estimate to GPU-only measurements will show a spurious bias.

### Cited Findings

| Dataset | Measured scope | Hardware | Size | Licence / availability | Caveats |
|---|---|---|---|---|---|
| **ML.ENERGY Benchmark/Leaderboard** (Chung et al., NeurIPS 2025) | GPU only, software-measured with Zeus/NVML | A100 40GB (AWS p4d), H100 80GB (AWS p5), vLLM | 40 architectures, 6 tasks (early 2025) | Code Apache-2.0 (github.com/ml-energy/benchmark, /leaderboard). Results browsable at ml.energy/leaderboard | Single runs; the checklist answers "No" on error bars because of cost. Says TDP-based estimates nearly always overestimate, by up to 4.1×. [arXiv 2505.06371](https://arxiv.org/html/2505.06371v2) |
| **"Where Do the Joules Go?"** (Chung, Wu, Ma, Chowdhury, Jan 2026, ML.ENERGY group) | GPU only | H100 and B200, vLLM 0.11.1 | 46 models, 7 tasks, 1,858 configurations | Data licence not stated in paper | Qwen3 32B on 1×B200: 0.151–0.312 J/token. Qwen3 235B-A22B FP8: about 0.4 J/token minimum. Multimodal inputs cost 1.1–15× per token. No variability statistics. [arXiv 2601.22076](https://arxiv.org/html/2601.22076v2) |
| **TokenPowerBench** (Niu et al., Dec 2025, AAAI 2026) | GPU (NVML/DCGM), CPU+DRAM (RAPL), node/rack (IPMI/PDU) | 8 nodes × 4 H100; 16 H100 for parallelism study | Llama3 1B–405B, Mistral 7B–8×22B, Qwen 8B–480B, Falcon 7B–180B; 4 engines; Alpaca and LongBench | Described as open source, but the paper text gives no repo URL or licence | GPUs over 60% of node energy; fans a few percent. About 40 J/token (405B-class, TP16) rising to 60+ J/token under high throughput. FP8 about 30% lower. 70B: 2–3× spread across batch sizes, about 3× from 2K to 10K context. No repeat runs or error bars. [arXiv 2512.03024](https://arxiv.org/html/2512.03024v1); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40535) |
| **Hugging Face AI Energy Score** | GPU energy only | H100-80GB fixed; models under about 66B on a single GPU | Many models across tasks. An earlier proposal used 1,000 samples per task (WikiText for text generation) | Optimum Benchmark tooling; leaderboard refreshed about twice a year | Star ratings are relative quintiles. The Wh values stay stable while ratings are recalibrated. [AI Energy Score](https://huggingface.github.io/AIEnergyScore); [proposal blog](https://huggingface.co/blog/sasha/energy-star-ai-proposal) |
| **Google Gemini per-prompt** (arXiv 2508.15734, Aug 2025) | Full stack: active accelerator + host + idle capacity + data-centre overhead. Also a narrower active-TPU/GPU-only figure | Google TPU/GPU production fleet, May 2025 | One aggregate statistic: median text prompt | Paper on arXiv; no per-request data | Median 0.24 Wh full-stack vs 0.10 Wh active-accelerator-only (a 2.4× scope ratio); 0.03 gCO2e; 0.26 mL water; 33× reduction in one year. Not third-party verified. [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1); [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference) |
| **Luccioni, Jernite, Strubell "Power Hungry Processing"** (FAccT 2024; arXiv Nov 2023, **possibly dated**) | Inference energy across 88 models, 10 tasks, 30 datasets | A100 systems per a secondary source (not confirmed from the primary) | 88 models | arXiv; companion HF Space sasha/CO2_inference | Mostly pre-2024 and smaller models. [arXiv 2311.16863](https://arxiv.org/abs/2311.16863) |
| **Samsi et al. "From Words to Watts"** (IEEE HPEC 2023, **possibly dated**) | GPU energy (excludes CPU, per a later citing paper) | V100 and A100, MIT SuperCloud | LLaMA (v1) sizes; Alpaca and GSM8K | arXiv / IEEE | Old hardware and models. [arXiv 2310.03003](https://arxiv.org/abs/2310.03003) |
| **Epoch AI ChatGPT estimate** (Feb 2025) | **Not a measurement.** An analytical estimate | Assumes H100, 10% utilisation, 1,500 W/GPU including overhead, 70% average draw | About 0.3 Wh per GPT-4o query (range 0.1–4 Wh); 2.5 Wh at 10k input tokens, 40 Wh at 100k | CC BY 4.0 | Use as a comparator, never as ground truth. [Epoch AI](https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use) |

- Other sources found but not read in detail: "From Prompts to Power" (arXiv 2511.05597, a measurement study with a predictive model) — [arXiv 2511.05597](https://arxiv.org/html/2511.05597); GreenBench on Apple Silicon — [arXiv 2608.28667](https://arxiv.org/pdf/2608.28667); "Energy Considerations of LLM Inference and Efficiency Optimizations" — [arXiv 2504.17674](https://arxiv.org/html/2504.17674v1).

### Inferences
- **Best held-out sets.** ML.ENERGY (the 2026 configs are the largest; 1,858 rows) is the main GPU-only validation set. TokenPowerBench is the only open set that can calibrate the GPU-to-node scope ratio. Google's 0.10 to 0.24 Wh ratio (about 2.4×) is the only public production anchor for the node-plus-idle-plus-facility uplift.
- **Hold out by group.** Hold out whole model families or hardware types, not random rows. Configurations of the same model are highly correlated, so random splits will overstate coverage.
- **Measurement variance.** No dataset gives repeat-run variance, so the measurement-error component must come from instrument specs or a small in-house repeat experiment (for example 5 repeats × 10 configs).

### Gaps
- Licences of the ML.ENERGY result data files, the TokenPowerBench data, and the AI Energy Score data were not confirmed, beyond the ML.ENERGY code being Apache-2.0.
- I found no confirmation of an "ML.ENERGY v3" dataset schema.
- I did not verify the hardware and measurement tool used by Luccioni et al. from the primary text.

## 4. Precedents: energy/LCA/carbon estimators that published calibration or coverage results

### Takeaway
Building-energy modelling (ASHRAE Guideline 14) has accepted *point*-calibration thresholds (NMBE, CV(RMSE)), not interval coverage. LCA (ecoinvent pedigree) has an expert-judgement lognormal uncertainty system that its own maintainers say still needs empirical validation. Neither field reports coverage routinely, so publishing coverage would be ahead of practice rather than catching up.

### Cited Findings
- **ecoinvent v2 pedigree.** Uncertainty factors came from expert judgement "without (documented) empirical foundation". Ciroth, Muller, Weidema and Lesage (2016, Int J LCA) proposed empirically based factors for most indicator scores but called them a first pass. They recommended keeping the ecoinvent 2 basic uncertainty factors for now. — [Springer 10.1007/s11367-013-0670-5](https://link.springer.com/content/pdf/10.1007/s11367-013-0670-5.pdf); [AAU record](https://vbn.aau.dk/en/publications/empirically-based-uncertainty-factors-for-the-pedigree-matrix-in-)
- ecoinvent acknowledges that the uncertainty model needs "continued improvement and validation, including comparisons with uncertainty estimated from empirical data". Its lognormal is parameterised by a deterministic value, a basic uncertainty and pedigree scores. — [ecoinvent support](https://support.ecoinvent.org/uncertainties)
- A later paper extended the pedigree approach beyond lognormal distributions, because always-lognormal was a recognised limitation (ecoinvent v3 distributions). — [search result record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_miscellaneous_1835593744)
- **ASHRAE Guideline 14.** Calibrated means NMBE within ±10% and CV(RMSE) ≤ 30% (hourly), or ±5% and ≤ 15% (monthly). These are criteria for hourly whole-building data, and they are stricter for 15-minute data. Burman et al. note that the criteria are deterministic and cannot reflect that many calibrated parameter sets may exist (equifinality). — [NREL 70865](https://www.nrel.gov:443/docs/fy19osti/70865.pdf); [Burman et al. 2020](https://discovery-pp.ucl.ac.uk/10117731/3/Burman_2020_BPA_SimBuild_JainN.pdf)
- Garrett and New (ASHRAE Transactions 2016) questioned whether the CV(RMSE) and NMBE metrics suit calibration and suggested alternatives. — [ORNL record](https://impact.ornl.gov/en/publications/suitability-of-ashrae-guideline-14-metrics-for-calibration/)
- A 2026 paper on open computational LCA in ICT ("All LCA models are wrong…") is relevant framing, but I did not read it. — [arXiv 2604.06290](https://arxiv.org/pdf/2604.06290)

### Inferences
- **Borrow from ecoinvent** the idea of mapping data-quality scores (scope, hardware match, recency, measured vs estimated) to log-SD inflation factors. These play the role of the "missing knowledge" component. Then do what ecoinvent has not: fit or check those factors against held-out coverage.
- **Borrow from ASHRAE 14** a simple pass/fail point-accuracy gate on held-out data (for example bias within ±10% and CV(RMSE) ≤ 30% on log scale), alongside the probabilistic scores.
- The Bayesian calibration of building energy models (Kennedy-O'Hagan style, with a model discrepancy term) is the conceptual template for separating parameter uncertainty from structural discrepancy. I did not fetch a source for it in this session.

### Gaps
- I found no energy or LCA estimator that publishes empirical prediction-interval coverage. I also did not retrieve the specific empirical pedigree factor values.

## 5. Turning a pairwise router comparison into a calibrated probability

### Takeaway
If the hierarchical model exists, the simplest calibrated quantity is the posterior probability P(E_A < E_B | data). Shared random effects (same grid, same PUE, same hardware) must be sampled jointly, so that correlated uncertainty cancels in the difference. Otherwise, fit Platt (logistic) or isotonic calibration of the existing score against held-out pairwise outcomes, and evaluate with Brier score, log loss and a reliability diagram.

### Cited Findings
- No source retrieved in this session addresses router-score calibration for energy specifically. The methods below are standard ML calibration (Platt 1999; Zadrozny and Elkan 2002; Niculescu-Mizil and Caruana 2005), which I did not re-fetch.

### Inferences
- **Bayesian difference.** Draw S joint posterior samples of (E_A, E_B) with common parameters shared. Then p = (1/S) Σ 1{E_A^(s) < E_B^(s)}. When A and B run in the same region and data centre, grid and PUE uncertainty largely cancel, and p is driven by the model and hardware terms. Treating them as independent would wrongly push p towards 0.5.
- **Platt scaling.** p = σ(a·s + b), where s is the current router score, fitted by logistic regression on held-out pairs with a measured winner. It needs only 2 parameters, so it is robust with 50–200 pairs.
- **Isotonic regression** is monotone and non-parametric, but overfits below a few hundred pairs. Prefer Platt, or beta calibration, at small n.
- **Generating pairs.** Labelled pairs can come from the validation datasets themselves. From ML.ENERGY's 1,858 configurations, pairs of (model, config) on the same hardware give "which uses less energy per token" labels. Hold out by model family to avoid leakage.
- **Evaluation.**
  - Brier score: (1/n) Σ (p_i − o_i)².
  - Log loss.
  - A reliability diagram with 5–10 bins and the expected calibration error, ECE = Σ_b (n_b/n)|acc_b − conf_b|.
  - A bootstrap CI on ECE at small n.
  - The Bayesian p should also pass this check. If it is overconfident, apply Platt on top of logit(p).
- **Practical threshold.** Route only when p > 0.8, for example. Report the empirical win rate within that bucket.

### Gaps
- I found no published example of calibrated probabilistic routing decisions based on energy or carbon. Primary sources for Platt, isotonic and beta calibration were not fetched in this session.
