# Disclosure ablation / value-of-information experiment for an LLM carbon estimator: methods and precedents

Research date: 13 Dec 2026. 23 tool calls. Where a claim comes from a search snippet and not a fetched full text, it says so.

## 1. Decision-analysis tools: EVPI, EVPPI, EVSI and how to compute them

### Takeaway
EVPPI is the measure that fits "which disclosure matters most for the decision" best. Computing it by regression on one probabilistic sample (the Strong, Oakley & Brennan GAM / Gaussian-process method) is the accepted efficient method and avoids nested Monte Carlo. The ISPOR 2020 task-force reports give good-practice steps that carry over directly to this experiment.

### Cited Findings
- Strong, Oakley & Brennan (2014, *Medical Decision Making* 34(3):311-326) give a nonparametric regression method that estimates partial EVPI for any subset of parameters from an existing probabilistic sensitivity analysis (PSA) sample, without rerunning the model. They implement it with generalized additive models (GAM) and Gaussian processes, find it more efficient than two-level (nested) Monte Carlo in case studies, and supply R code — [IDEAS/RePEc](https://ideas.repec.org/a/sae/medema/v34y2014i3p311-326.html); [White Rose preprint](https://eprints.whiterose.ac.uk/78428/1/Estimating_Multiparameter.pdf)
- Heath, Manolopoulou & Baio's review of EVPPI methods concludes that recent nonparametric-regression methods are the best way to compute EVPPI efficiently. Their review and an applied comparison found that regression and nested-MC VOI values are very close, with regression much faster (from a search summary) — [arXiv 1507.02513](https://arxiv.org/pdf/1507.02513)
- Strong et al.'s original method covered only finite-choice decisions. A 2017 extension (Jackson et al., VOI in Bayesian evidence synthesis) applies it to point-estimation problems, where the "decision" is the estimate itself and loss is squared error. EVPPI then equals the expected reduction in posterior variance — [arXiv 1703.08994](https://arxiv.org/pdf/1703.08994)
- ISPOR VOI Emerging Good Practices Task Force, Report 1 (Fenwick et al. 2020, *Value in Health* 23(2):139-150). It defines VOI concepts, gives the steps for doing and interpreting VOI, and makes good-practice recommendations — [PMC7373630 / Value in Health](https://www.ispor.org/publications/journals/value-in-health/abstract/Volume-23--Issue-2/Value-of-Information-Analysis-for-Research-Decisions-An-Introduction-Report-1-of-the-ISPOR-Value-of-Information-Analysis-Emerging-Good-Practices-Task-Force); [preprint](https://eprints.whiterose.ac.uk/158024/1/ISPOR_TF_Report_1_-_final_submitted.pdf)
- ISPOR Report 2 (Rothery et al. 2020, *Value in Health* 23(3):277-286) covers methods for four measures: EVPI, EVPPI, EVSI and the expected net benefit of sampling (ENBS). It gives eight good-practice recommendations — [preprint](https://eprints.whiterose.ac.uk/158254/1/ISPOR_TF_Report2_Final.pdf); [PubMed 32197720](https://pubmed.ncbi.nlm.nih.gov/32197720/)
- A 2025 arXiv paper treats information value as a measure of decision sensitivity. It stresses separating aleatory from epistemic uncertainty and extends EVPPI to continuous decision parameters — [arXiv 2507.08488](https://web3.arxiv.org/pdf/2507.08488)

### Inferences
- Mapping to the experiment. Each disclosure field (parameter count or active parameters, hardware type, GPU count, batch or utilization, region or grid factor, PUE, measured energy per query, token lengths) is an uncertain input θ_i. The estimator's priors for undisclosed fields are the PSA distributions. The decision is d = which provider or model to route to, with loss = gCO2e (or a weighted net benefit if quality or cost also count). Then:
  - EVPI = E_θ[max_d −loss(d,θ)] − max_d E_θ[−loss(d,θ)] is the most that any disclosure regime could be worth.
  - EVPPI(θ_i) is the value of one provider disclosing field i perfectly.
  - EVPPI over groups of fields (e.g. {hardware, batch}) captures fields that only matter together.
- One PSA sample is enough. Draw θ from the priors the estimator uses when nothing is disclosed, compute the per-option carbon, then fit a GAM or GP of the net benefit on θ_i (or on a group) to get every EVPPI. This is much cheaper than true nested MC, and it also checks "hide-one-field" ablations, because the regression conditions on each subset.
- EVSI fits when a disclosure is a noisy figure (e.g. a "median prompt" number with unknown token lengths) rather than the true parameter. Model the disclosure as a sample with a known noise level, and compute EVSI by regression on a summary statistic. ENBS would set disclosure burden against value, if a cost of disclosure can be stated.
- Two framings should both be reported. (a) Decision framing (routing): EVPPI in gCO2e avoided per query. (b) Estimation framing (reporting accuracy): EVPPI with squared-error loss, meaning expected variance reduction. The two can rank fields differently. For example, PUE moves totals a lot but rarely changes which provider wins when PUEs are similar.
- The ablation the audit proposes (hide each field from well-characterised providers and measure the error) is an empirical, frequentist counterpart of EVPPI. Run both. The empirical ablation tests whether the estimator's priors are well calibrated; EVPPI is the model-based expectation.

### Gaps
- I did not fetch the ISPOR reports in full, so the exact eight recommendations are not listed here.
- I found no precedent for applying EVPPI to disclosure policy specifically, as opposed to research prioritisation. The closest analogue is VOI for deciding which LCA inputs to measure (section 4).

## 2. Global sensitivity analysis as an alternative: Sobol, Morris, Shapley effects

### Takeaway
Variance-based global sensitivity analysis (Sobol) answers "which hidden field drives the most estimate variance". VOI answers "which hidden field changes decisions". Use Morris for cheap screening when there are many fields, Sobol when inputs are independent, and Shapley effects when inputs are correlated, as disclosure fields often are (e.g. model size and GPU count). Avoid one-at-a-time (OAT) designs.

### Cited Findings
- Saltelli et al. (2019), "Why so many published sensitivity analyses are false" (*Environmental Modelling & Software* 114:29-39). In their systematic review, 42% of highly cited papers failed to explore the input space properly, mostly because they used one-dimensional or OAT paths. The authors report a lack of standards and good practice — [arXiv 1711.11359](https://arxiv.org/pdf/1711.11359.pdf); [JRC](https://publications.jrc.ec.europa.eu/repository/handle/JRC114437)
- Owen (2014) introduced Shapley values for allocating output variance. Song, Nelson & Staum (2016) extended them to dependent inputs ("Shapley effects") and noted they get expensive when there are many inputs — [Penn State Pure](https://pure.psu.edu/en/publications/shapley-effects-for-global-sensitivity-analysis-theory-and-comput/)
- With dependent inputs, Sobol indices lose their clean split into main and interaction effects. Shapley effects avoid the Hoeffding-Sobol decomposition, and the Shapley value lies between two Sobol indices (Owen & Prieur 2017; Iooss & Prieur) — [arXiv 1707.01334](https://arxiv.org/pdf/1707.01334)
- Bootstrap and kriging-based (metamodel) algorithms exist for estimating Shapley effects. They are compared with the independent and full Sobol indices of Mara et al. (2015) and support screening — [arXiv 1801.03300](https://arxiv.org/pdf/1801.03300)
- Data-centre precedent: a study ranked the parameters behind data-centre power and energy reliability with both Morris and Sobol — [PolyU](https://research.polyu.edu.hk/en/publications/global-sensitivity-analysis-of-key-parameters-for-data-center-pow/). Another framework estimates annual PUE across 60 regions, derives CUE, and computes Sobol indices by quasi-Monte Carlo — [PMC9145178](https://pmc.ncbi.nlm.nih.gov/articles/PMC9145178)

### Inferences
- When to use which method:
  - **Morris (elementary effects):** first-pass screening of 10-30 candidate fields, at about r·(k+1) runs. Cheap, and its output is qualitative.
  - **Sobol first-order and total indices:** ranks fields by share of variance in log(gCO2e/query). Total-order minus first-order flags interactions, e.g. batch size only matters once hardware is known. Assumes independent inputs.
  - **Shapley effects:** use when priors are correlated, e.g. priors on GPU count conditioned on parameter count, or PUE correlated with region. The result sums to total variance, which makes it easy to read as "share of uncertainty due to field i". Use a GP metamodel to keep the cost down.
  - **VOI / EVPPI:** use when the question is routing correctness. Variance can be high on a field that never flips a decision.
- Analyse log(energy), not raw energy. The factors multiply (Wh ≈ active params × tokens × hardware efficiency / utilisation × PUE × grid factor), so in log space a Sobol decomposition is close to additive and easy to interpret.
- The estimator itself (EcoLogits-style) is cheap to run, so plain Saltelli/Jansen Sobol estimators with 10^4-10^5 samples are affordable. Metamodels matter less here than in health economics.

### Gaps
- I found no source that directly compares Morris with Shapley effects. The Saltelli primer is the standard reference, but I did not retrieve it.
- I found no paper that computes Sobol or Shapley indices for an LLM per-query energy estimator.

## 3. Defining decision correctness for carbon-aware routing

### Takeaway
Use expected regret (opportunity loss, in gCO2e) as the main metric. Add probability of correct selection (PCS) and a rank metric (Kendall τ or top-k agreement) as secondary metrics. The ranking-and-selection literature formalises PCS against expected opportunity cost (EOC) and argues EOC is better because it weights the size of mistakes.

### Cited Findings
- In ranking and selection, zero-one loss is 1 when the wrong system is chosen, and opportunity cost is the gap between the best mean and the chosen mean. Bayesian PCS = 1 − E[L_0-1] and EOC = E[L_oc]. Chick & Inoue (2001, *Operations Research* 49(5):732-743) give value-of-information procedures that cut either loss — [RePEc](https://econpapers.repec.org/RePEc:inm:oropre:v:49:y:2001:i:5:p:732-743); [Chick INSEAD comparison paper](https://www.insead.edu/sites/insead/files/assets/faculty-personal-site/stephen-e-chick/documents/new%20development%20in%20ranking%20and%20selection-an%20empirical%20comparison%20of%20the%20three%20main%20approaches.pdf)
- The case for EOC over PCS: being wrong 1% of the time at a $1,000 penalty costs $10 in expectation, while being wrong 99% of the time at a $1 penalty costs $0.99 — [Branke, Chick & Schmidt / WSC](https://www.informs-sim.org/wsc05papers/080.pdf) (via search summary)
- Chick & Wu (2005) give selection procedures with frequentist upper bounds on EOC — [IDEAS](https://ideas.repec.org/a/inm/oropre/v53y2005i5p867-878.html)
- Applied precedent for decision accuracy in AI energy: WattGPU+ picks the most energy-efficient GPU under an inter-token-latency limit in 78% of cases, and exceeds the limit in 0.5% of cases versus 5.7% for baselines. It reports this alongside 11.0% median error in weekly energy, so it reports both estimation error and selection correctness — [arXiv 2612.11374](https://arxiv.org/abs/2612.11374)

### Inferences
- Suggested metric set for each ablation condition (field set S hidden):
  1. **Estimation error:** median and 90th-percentile |log(est/true)| per provider-model, plus calibration (coverage of the estimator's stated interval).
  2. **Regret:** for each task or query class, E[carbon(chosen) − carbon(true best)] in gCO2e/query and as % of the best. Average over a realistic set of candidate sets (pairwise and k-way).
  3. **PCS:** share of candidate sets where the chosen option is the true best. Report it within an "indifference zone" δ (e.g. options within 10% count as ties), as in ranking and selection.
  4. **Ranking:** Kendall τ (or τ_b with ties) between the estimated and true rankings, plus top-1 and top-k agreement. τ penalises swaps among near-equal options that do not matter, so weight it or report it alongside regret.
  5. **Constraint violations,** if routing has quality or latency limits (cf. WattGPU+'s limit-exceedance rate).
- Regret under the estimator's own posterior is what EVPPI estimates. Regret against held-out true values is the empirical check, so the two link directly.
- Report a minimum disclosure set as the smallest S whose disclosure brings expected regret below a threshold (e.g. <5% of EVPI, or PCS ≥ 0.9 at δ = 10%). Find it with greedy forward selection on EVPPI of groups, then confirm it empirically.

### Gaps
- I found no literature that defines routing regret specifically for carbon-aware LLM routing. The metric design above is my inference from the ranking-and-selection literature.

## 4. Precedents for VOI or sensitivity analysis in carbon accounting, LCA, ICT and AI emissions

### Takeaway
VOI has been applied to LCA, but rarely, and the claim to be the first was made about 2019. Sensitivity analyses of AI inference energy exist but are mostly OAT on batch size. No source found does a joint global sensitivity analysis or VOI over disclosure fields, which is the gap the experiment would fill.

### Cited Findings
- VOI has been applied to LCA of uncertain emissions in making electronic tablets ("Value of information analysis for life cycle assessment: uncertain emissions in the green manufacturing of electronic tablets"). The abstract says VOI had been used in medicine, ecology and economics but not before within LCA — [UMass Boston record](https://collaborate.umb.edu/en/publications/value-of-information-analysis-for-life-cycle-assessment-uncertain/); [AMiner](https://aminer.org/pub/5c7575eaf56def9798a439bc/value-of-information-analysis-for-life-cycle-assessment-uncertain-emissions-in-the) (full text not retrieved: 403)
- A related LBL work (Herrmann, Hauschild, Sohn, McKone) treats LCA under uncertainty for decisions — [LBL record](https://eta-publications.lbl.gov/bibcite/export/ris/bibcite_reference/30310) (title and details not confirmed)
- Info-gap decision theory has been proposed for LCA decisions with only a nominal estimate — [CORE](https://core.ac.uk/download/357597879.pdf)
- "How Hungry is AI?" (Jegham et al. 2025) ran a GPT-4o sensitivity analysis on batch size only. Going from batch 4 to 8 cut per-prompt energy by about 45%, and from 8 to 16 by about 43% more. The authors say a fixed batch of 4 would have given much higher estimates. GPU counts and power-draw utilisation for H100 systems were taken from external studies (Splitwise, LPU study, LLM-Inference-Bench), not measured — [arXiv 2505.09598](https://arxiv.org/pdf/2505.09598)
- Benchmarking inference energy (NAACL 2025): 4-bit quantisation at batch 256 used about 0.33× the energy of 16-bit at batch 64 — [ACL Anthology](https://aclanthology.org/2025.naacl-long.632.pdf)
- WattGPU+ (Fadel Argerich, Fürst, Patiño-Martínez, Dec 2026). When requests are sporadic, "the idle power of the GPU, not the work per request, sets its overall energy consumption". Because EcoLogits needs batch size as an input, the authors inferred it from Little's law and measured latency. The abstract gives no PUE sensitivity analysis — [arXiv 2612.11374](https://arxiv.org/abs/2612.11374)
- Google's Gemini paper is in effect a boundary sensitivity analysis. The "narrow" accelerator-only, best-data-centre approach gives 0.10 Wh/prompt. The "comprehensive" approach gives 0.24 Wh: 0.14 accelerators, 0.06 host CPU and DRAM, 0.02 idle provisioned machines, 0.02 overhead (PUE). That is 2.4× higher, and a 1.72× multiplier over accelerator energy against the ~2× assumed in earlier estimates — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1)
- Embodied-carbon uncertainty: CarbonClarity models supply-chain and fab parameter uncertainty for computing hardware probabilistically, building on ACT — [arXiv 2507.01145](https://arxiv.org/pdf/2507.01145). An MIT thesis argues that deterministic server-carbon models hide variability, and quantifies deployment, spatiotemporal and computational factors with sensitivity analysis — [DSpace@MIT](https://dspace.mit.edu/handle/1721.1/163026)
- Uncertainty in LCA is widespread and under-treated, and it is studied mostly for inventory rather than for scope or impact assessment — [Reading review](https://centaur.reading.ac.uk/103875/1/2021.12.09_post_acceptance.pdf); [PMC6895703](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6895703/)

### Inferences
- Candidate fields for the ablation, roughly in order of likely variance share, from the findings above:
  1. Utilisation and batch size (≈2× between adjacent batch sizes, and idle power dominates at low load).
  2. Measurement boundary: idle, host and overhead, a 1.7-2.4× multiplier.
  3. Model size (active parameters) and quantisation.
  4. Hardware generation.
  5. Grid factor, especially market-based vs location-based: Google's 2024 figures are 94 vs 345 gCO2e/kWh, about 3.7×.
  6. PUE (1.09-1.2 across major providers, about 10%).

  This is a hypothesis to test, not a result.
- The grid-factor convention (market-based vs location-based) may flip routing decisions more than any hardware field. Treat it as a separate "accounting convention" factor in the analysis, distinct from physical disclosures.

### Gaps
- I found no paper applying EVPPI or Sobol/Shapley analysis to AI or LLM emissions estimators.
- I found no VOI study in ICT or data-centre carbon accounting beyond the PUE/CUE Sobol framework.

## 5. Disclosure frameworks for AI energy and the fields they require

### Takeaway
Current frameworks require only totals (EU AI Act: known or estimated energy, mainly for training, with inference "where applicable") or a formula without mandatory sub-fields (SCI for AI). The AI Energy Score uses a standardised GPU-energy benchmark, and AFNOR and ISO give qualitative guidance. None ranks fields by how much they matter. AFNOR's ranking of practices relies on expert opinion, which is exactly the gap an evidence-based ranking would fill.

### Cited Findings
- **EU AI Act Annex XI 1(e):** GPAI providers must document "known or estimated energy consumption of the model". Estimates are allowed, and the AI Office can request the documentation. The Code of Practice's Model Documentation Form asks for energy consumption in training and, where applicable, in inference. Any reasonable estimation method is allowed, so figures are not comparable across providers. There is an exemption when the provider lacks "critical information from compute or hardware provider" — [GSF SCI-for-AI / EU AI Act paper](https://greensoftware.foundation/policy/research/sci-ai-eu-ai-act/)
- Bundesnetzagentur: the Transparency Chapter's Model Documentation Form records model energy use. If energy is unknown, it can be based on information about the computational resources used — [BNetzA](https://bundesnetzagentur.de/EN/Areas/Digitalisation/AI/12_EnergyEfficiency/start.html)
- The form's items include computational resources and energy consumption — [CDT](https://cdt.org/insights/eu-ai-act-brief-pt-5-general-purpose-ai-models/). Each item is marked for downstream providers, the AI Office, or national authorities. Authority-only items are given only on a reasoned request and kept confidential, and downstream requests must be answered within 14 days — [AI Act Explorer](https://artificialintelligenceact.eu/es/ai-act-explorer/cop-transparency)
- The inference-energy element is contested. A stakeholder submission on the third draft argued that the Act concerns only compute used in development — [Bundestag lobby register submission](https://www.lobbyregister.bundestag.de/media/5d/fe/506726/Stellungnahme-Gutachten-SG2504080025.pdf) (via search summary)
- Dates: GPAI obligations apply from 2 Aug 2025. Models placed on the market before then must comply by 2 Aug 2027. A Commission report on harmonised standards is due 2 Aug 2028 — [GSF](https://greensoftware.foundation/policy/research/sci-ai-eu-ai-act/)
- **SCI for AI** (GSF, v1.0, 15 Feb 2026) extends SCI (ISO/IEC 21031:2024): SCI = (E×I + M)/R, with offsets excluded.
  - Consumer functional units: per token for LLMs, per image, per agentic workflow, and so on.
  - Provider functional units: per FLOP, per training token, per parameter.
  - No mandatory fields. The sample template lists E, I, M, functional unit, gross vs effective values, assumptions, data limitations, and verification status. Scores are self-reported — [GSF](https://greensoftware.foundation/policy/research/sci-ai-eu-ai-act/); [SCI spec](https://sci.greensoftware.foundation/)
- **AI Energy Score** (Hugging Face and partners). GPU energy in Wh is measured under a standard set-up: the precursor project used NVIDIA H100s. The leaderboard covers 166 models across 10 tasks. Stars are relative quintiles (top 20% = 5 stars) and are recalibrated at each leaderboard update. Closed models are tested in a secure Docker environment — [HF blog](https://huggingface.co/blog/sasha/announcing-ai-energy-score); [Energy Star proposal](https://huggingface.co/blog/sasha/energy-star-ai-proposal)
- **ISO/IEC TR 20226:2025** ("Environmental sustainability aspects of AI systems", SC 42, July 2025, 61 pages). It gives a life-cycle overview and proposes metrics covering workload, resource and asset use, carbon, pollution, waste, transport and location. It references ISO 14040/14044 and has a section on the EU AI Act — [ISO](https://www.iso.org/standard/86177.html); [DIN ToC](https://www.din.de/de/mitwirken/normenausschuesse/nia/veroeffentlichungen/wdc-beuth:din21:393804070/toc-3634849/download)
- **AFNOR Spec 2314** (June 2024) is voluntary and explicitly not a standard. A frugal service must show AI was needed, among other conditions, and needs a life-cycle assessment. It has 31 best-practice sheets and no numeric thresholds, and its ranking of practices relies on expert opinion — [AFNOR](https://www.afnor.org/en/news/artificial-intelligence/reference-framework-reduce-environmental-impact-ai/); [Projet Celsius (FR)](https://projetcelsius.com/ia/analyses/qu-est-ce-qu-une-ia-frugale/); [Spec PDF](https://les-enovateurs.com/association/contribution/refentiel_general_IA_frugale_AFNOR.pdf)

### Inferences
- None of these frameworks requires the sub-fields that estimators actually need: active parameters, hardware generation, utilisation or batch, boundary components, grid factor convention, or token lengths behind a per-query figure. A per-query total with no stated boundary or token count (as in Google's "median prompt") is hard for an estimator to reuse. An ablation could measure that directly by treating the boundary as a hidden field.
- An evidence-based minimum disclosure set from this experiment could feed into the 2028 harmonised-standards process and the SCI-for-AI template.

### Gaps
- I could not read the exact field labels of the Model Documentation Form: the AI Act Explorer page shows it only as images.
- I found no evidence in any framework on which fields matter most for accuracy or decisions.

## 6. Providers that publish enough to serve as ground truth

### Takeaway
No closed provider publishes enough to fix every field. Google comes closest on boundary and grid detail but hides model size, hardware, batch and token counts. Mistral gives a peer-reviewed per-response LCA. The strongest ground truth is open-weight models measured on known hardware: AI Energy Score, ML.ENERGY, and the WattGPU+ set of 60 LLMs on 8 GPUs.

### Cited Findings
- **Google Gemini (arXiv 2508.15734, May 2025 data).**
  - Disclosed:
    - Median text prompt: 0.24 Wh, 0.03 gCO2e, 0.26 mL water.
    - Component breakdown, given in section 4.
    - Fleet PUE 1.09.
    - Market-based factors: 2024 net 94 gCO2e/kWh against 345 location-based.
    - Embodied emissions included, from Schneider et al.
    - 33× efficiency gain in a year (23× from models, 1.4× from utilisation).
  - Not disclosed: model sizes, TPU generation, batch or utilisation, median token lengths, prompt counts, per-model data.
  - Other caveats:
    - The PUE used in the calculation is ambiguous (campus-level vs fleet).
    - The water figures are internally inconsistent (0.12 vs 0.15 mL for the narrow approach).
    - The data are not independently verified.
    - A median is not comparable with OpenAI's 0.34 Wh average.

  — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1); [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference); [TDS critique](https://towardsdatascience.com/is-googles-reveal-of-geminis-impact-progress-or-greenwashing/)
- **Mistral Large 2 LCA** (with Carbone 4 and ADEME, peer-reviewed by Resilio and Hubblo, covering 18 months to Jan 2025).
  - Training: 20.4 ktCO2e, 281,000 m³ water.
  - Marginal inference per 400-token Le Chat response: about 1.14 gCO2e, 45 mL water, 0.16 mg Sb-eq.
  - Training is 85.5% of GHG emissions.
  - Mistral calls it a rough estimate, citing no LLM-LCA standard and no reliable GPU LCI data.

  — [Mistral](https://mistral.ai/news/our-contribution-to-a-global-environmental-standard-for-ai); [The Decoder](https://the-decoder.com/mistral-ai-publishes-the-first-comprehensive-life-cycle-assessment-of-a-large-language-model/)
- **WattGPU+ dataset:** measurements of 60 LLMs on 8 GPUs, and weekly energy checked on semi-synthetic services replaying a week of Azure production request rates — [arXiv 2612.11374](https://arxiv.org/abs/2612.11374)
- **AI Energy Score:** measured GPU Wh for 166 open and some closed models on standard hardware — [HF](https://huggingface.co/blog/sasha/announcing-ai-energy-score)
- **EcoLogits** (reference for what an estimator assumes when fields are hidden). It fixes 16-bit quantisation, batch 64, H100 80GB, 8 GPUs per server, 1.2 kW non-GPU server power, and a 3-year lifetime. It derives GPU count from memory (1.2 × P × Q/8, rounded up to a power of 2). It uses per-provider PUE (Google 1.09, Mistral 1.16, OpenAI 1.20, Anthropic range 1.09-1.14), country-average grid mix, and latency from OpenRouter with an ML.ENERGY regression as fallback. It estimates parameter counts for closed models and reports no quantified uncertainty — [EcoLogits methodology](https://ecologits.ai/latest/methodology/llm_inference/)

### Inferences
- Suggested ground-truth design:
  - **Tier A (full truth):** open-weight models served by the research team, or taken from WattGPU+ or AI Energy Score, where every field is known. Run the full factorial or GSA ablation here.
  - **Tier B (partial truth):** Google and Mistral totals. Use them to check that the estimator's no-disclosure prior covers the published figure, and to test the boundary and grid-convention factors.
  - **Tier C:** OpenAI's 0.34 Wh average, used only as a loose check. Its methodology was not retrieved here.
- The EcoLogits defaults are a ready-made "disclosure withheld" prior for each field. The ablation can swap each default for the true value, one field or group at a time, along the lines of Sobol or Shapley analysis.
- Hosted open-weight endpoints (e.g. on cloud providers) have known parameters, but batch, utilisation and hardware are unknown unless stated. They are useful as a middle tier.

### Gaps
- I did not retrieve ML.ENERGY leaderboard specifics or OpenAI's 0.34 Wh methodology.
- I found no closed provider that discloses batch or utilisation, hardware generation, and token counts together. Real-world ground truth for those fields exists only for self-served open-weight models.
