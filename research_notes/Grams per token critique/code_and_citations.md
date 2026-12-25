# Grams-per-token: engineering quality, reproducibility and citation-integrity audit

Scope: this repository at commit `04609fb` (2026-12-06), published as https://github.com/fiacrerougieux/grams-per-token (public, live Pages site returns HTTP 200 at https://fiacrerougieux.github.io/grams-per-token/). Audit date 2026-12-07. No repo files were modified. Local paths are given as `file:line`. Test runs were done with Python 3.11.14 and Node available at `/opt/homebrew/bin/node`.

## Are there correctness bugs or unit errors (Wh vs J, g vs kg, per-token vs per-request) in the code?

### Takeaway
I found no outright unit-conversion bugs. J→Wh (/3600), Wh×gCO2e/kWh→g (/1000), and kg→g (×1000) are applied correctly and consistently, and the first-principles prefill constant checks out arithmetically. There are several modelling inconsistencies and label mismatches, though. The ML.ENERGY reference-context constant disagrees with the vendored data's own metadata (500 vs 700). Host power is modelled in two incompatible ways across tiers. The "±50%" closed-model band is really −35%/+55%. And "per token" is a whole-request footprint divided by output tokens only.

### Cited Findings
- **Units are handled correctly.** Decode J/out-tok is converted to Wh with `/3600.0` (`token_carbon.py:730`, `:735`). Host energy is `(gen_time_s/3600)*W` (Wh) (`token_carbon.py:751`). Embodied carbon is `gen_time_s/(batch*LIFETIME_S)*kg*1000` (g) (`token_carbon.py:753-754`). Usage is `i_mid [g/kWh] * e_req [Wh] / 1000` (g) (`token_carbon.py:1260`). The display converts to mWh, mg and µg/token correctly (`token_carbon.py:1099-1103`). — local code
- **The prefill constant is arithmetically correct.** `2e9 FLOP / (0.50 × 989e12 FLOP/s) × 700 W / 3600 = 7.86e-7 Wh`, matching `PREFILL_WH_PER_B_ACTIVE_BF16 = 7.9e-7` (`token_carbon.py:57-60`). 989 TFLOP/s is the H100 SXM dense BF16 peak. — local code
- **EcoLogits constants are copied correctly but are mostly unattributed in code.** The EcoLogits methodology page gives α=1.17e-6, β=−1.12e-2, γ=4.05e-5, B=64, server embodied 5700 kgCO2eq, H100 embodied 273 kgCO2eq, a 3-year lifetime, 1.2 kW non-GPU server power, and latency coefficients 6.78e-4 / 3.12e-4 / 1.94e-2. These match `token_carbon.py:37`, `:76-79` and `:638`. — [EcoLogits LLM inference methodology](https://ecologits.ai/latest/methodology/llm_inference/). Only `ALPHA/BETA/GAMMA` carry an "EcoLogits" comment (`token_carbon.py:36`). `SERVER_EMBODIED_KG`, `GPU_EMBODIED_KG`, `SERVER_NON_GPU_W` and the latency fit (`token_carbon.py:76-79`, `:638`) have no source comment.
- **Inconsistent reference context.** The code normalises dense decode to `MLENERGY_REF_CONTEXT = 500.0` tokens (`token_carbon.py:50`). The vendored ML.ENERGY file's own metadata says `"reference_chat_context_tokens": 700` (`data/mlenergy_v3.json:14`). — local code/data
- **Host power is modelled two different ways.**
  - Tier-1/2/3 rows that are GPU-only are scaled ×1.40 to reach whole-node IT (`IT_TO_GPU_RATIO_BAND = (1.30, 1.40, 1.50)`, `token_carbon.py:67`, applied in `_row_it_j` at `:561-563`).
  - Tier-4 instead adds EcoLogits-style host power `1200 W × gpus/8 / batch × gen_time` to the GPU-only two-term decode (`token_carbon.py:751`), then multiplies the whole thing, host included, by the GPU hardware multiplier (`active_mid = e_mid_h100.server_wh * hw_mid`, `token_carbon.py:984`).
  - The repo's own validation report shows how large the host term gets: for a 70B 500/500 prompt, host = 35.6% of energy vs Google's measured 25% (`reports/Model validation.md`, section 6).
  - The report also shows cross-dataset IT/GPU ratios of 1.07×, 1.37× and **3.68×** (gpt-oss-120b), against an assumed fixed 1.30–1.50 band (`reports/Model validation.md`, section 5).
- **Hardware multiplier also scales host power and ignores embodied differences.** Embodied carbon is always computed from the H100-sized GPU count (`token_carbon.py:720-721`, `:753`) whatever `--hardware` is chosen. No B200/MI355X embodied value exists. — local code
- **The "±50%" closed-model band is asymmetric.** README says "an extra `±50%` size-uncertainty factor" (`README.md:80`), and the runtime note says "±50%" (`token_carbon.py:1269`). The code actually applies `(0.65, 1.00, 1.55)`, i.e. −35%/+55% on energy (`token_carbon.py:998`, `:1009`). — local code
- **"Grams per token" is a per-request total divided by output tokens.** `g_per_out_token = (operational + embodied) / t_out` (`token_carbon.py:1324-1327`), so prefill, cache reads and embodied carbon are all loaded onto output tokens. That is defensible but should be labelled, because input-heavy (agentic/RAG) requests get very high "per-token" numbers. — local code
- **The measured duration is silently capped at an EcoLogits-predicted bound** that assumes H100 at B=64 (`token_carbon.py:1172-1174`, `:635-645`). This affects only host and embodied terms, but it means measured OpenRouter latency is never allowed to raise the estimate.
- **Router fails without a network connection.** `router.rank_model` always calls `fetch_endpoints` over HTTP (`router.py:94-101`, `:515`), with no snapshot fallback and no `URLError` handling. With sockets blocked, `python3 router.py openai/gpt-oss-120b` ends in an uncaught `urllib.error.URLError` traceback (reproduced by the auditor). — local run
- **Stale User-Agent strings.** `grid.py` sends `grams-per-token/0.1` (`grid.py:74`) while `router.py` sends `grams-per-token/0.3` (`router.py:98`) and `__version__ = "0.3.0"` (`token_carbon.py:31`). Cosmetic.
- **Electricity Maps backend uses the v3 API host** (`api.electricitymap.org/v3`, `grid.py:104-105`). Current EM documentation advertises a v4 reference. — [Electricity Maps API reference](https://app.electricitymaps.com/developer-hub/api/reference)

### Inferences
- These modelling inconsistencies don't invalidate the order of magnitude, but they are bias sources hidden inside very wide bands. The bands are typically 6–8× hi/lo (see below), so the inconsistencies are unlikely to show up in tests.
- The 500 vs 700 reference-context mismatch shifts the dense context multiplier by only a few percent (e.g. `(1+700/12000)/(1+500/12000)` ≈ 1.016). It is still a sign that constants and data were edited separately.

### Gaps
- I did not line-by-line audit `router.py` ranking strategies, `scripts/pareto_study.py` or `scripts/disclosure_study.py` beyond confirming that their tests pass offline.
- I did not independently re-derive the hardware multipliers in `data/provider_hardware.json`.

## Do tests actually validate against external ground truth, or just pin current outputs?

### Takeaway
All 62 tests pass in about 3.6 s with no network access. The suite is a mix of good unit and regression tests (grid parsers, ENTSO-E forward-fill, EIA partial hour, BTM blending, keychain fallback, JS/Python parity) and "calibration" tests. The calibration tests mostly compare the model against the **same datasets used to fit its constants**, with acceptance bands wide enough (0.40–2.60×; one band of 0.15–0.70×) that they work as regression pins rather than validation. Genuine out-of-sample checks exist only in `scripts/validate_model.py` and its report. That report's hardest test, unseen MoEs, shows a 1.94× mean overestimate and 50% band coverage, which is not surfaced in the README.

### Cited Findings
- **Test results.** `python3 -m unittest discover -v` gives "Ran 62 tests in 3.638s OK". Re-running with `socket.connect`/`getaddrinfo` monkey-patched to fail also gives 62 OK and zero network attempts when the `~/.cache/grams-per-token/data_centers.json` cache exists. With an empty cache dir (`GRAMS_PER_TOKEN_CACHE`), one test is skipped (`test_provider_zones`, `test_provider_zones.py:46`) after a DNS attempt to `raw.githubusercontent.com`. — auditor runs
- **Parity test is real but narrow.** `test_calculator_parity.py:55-127` extracts the JS core from `docs/index.html`, runs it under Node, and checks 17 cases (`data/calculator_parity_cases.json`) to within 1% against Python. Separately, the auditor confirmed that the JS hard-coded `ZI` grid table (45 zones) exactly equals `data/annual_intensity.json`. However, the JS duplicates every constant and table by hand: `docs/index.html:413-440` (A/BE/G, D_AW, KAPPA_MOE, PUE_CLS, HW multipliers, MODELS with L*, L_kv and routing). So any drift outside the 17 cases is untested. — local code
- **Fitted-on-the-same-data calibration tests.**
  - `KAPPA_MOE_GPU = 3.9` is "calibrated … at matched interactivity (60 tok/s/user on unclamped InferenceX rows)" (`token_carbon.py:52-54`; `CHANGELOG.md:13`). `test_tier4_parametric_vs_inferencex_all_rows` then checks the same formula against "EVERY measured datacenter GPU row in inferencex_power.json" (`test_calibration.py:70-134`).
  - The dense coefficients `0.203` / `0.00566` are "fitted to ML.ENERGY v3" (`token_carbon.py:40-44`), and `test_dense_vs_mlenergy` checks them against ML.ENERGY v3 (`test_calibration.py:163-204`).
  - Hardware multipliers in `data/provider_hardware.json` list InferenceX as a source (e.g. the H200 entry cites the InferenceX API URL). `test_tier2_held_out_cross_gpu_accuracy` then "holds out" InferenceX GPUs using those same multipliers (`test_calibration.py:206-236`). — local code/data
- **Thresholds look tuned to pass.**
  - The H100 dense lower bound is 0.64 with the comment "Gemma-3-12B min sits at 0.646x" (`test_calibration.py:194-197`). The report describes this as "inside 0.65×–1.27×" (`reports/Benchmark and estimator comparison.md`, section 2).
  - The B200 lower bound is relaxed to 0.45 for ≤14.5B models (`test_calibration.py:202`).
  - MI325X FP4 rows are asserted to lie between **0.15× and 0.70×** of measurement (`test_calibration.py:114-119`). That test asserts the model under-predicts by 30–85% and passes.
  - Generic MoE rows accept 0.40–2.60× (`test_calibration.py:129-131`). — local code
- **"Published reference envelope" bounds are very loose.** 8B GPU J/tok must be in 0.06–0.40 (a 6.7× window), and 70B Wh in 0.10–1.00 (10×) (`test_calibration.py`, `test_published_reference_envelopes`, around lines 344-364). — local code
- **The freshness test only warns.** It "warn[s] when older than 180 days" via `warnings.warn` (`test_calibration.py:14`, `:367`, `:385`) and never fails. — local code
- **Comment style suggests LLM authorship.** One example is "gpt-oss joins the main envelope!" (`test_calibration.py:126`).
- **The out-of-sample validation exists, but its weak results are not in the README.**
  - `scripts/validate_model.py` does refit `(a_w, c)` leave-one-model-out on 8 of 9 dense models, and refits kappa leave-one-family-out across 6 MoE families. This is good practice. Training kappa ranges 3.25–4.05 (@60) and 4.65–5.20 (p50) (`reports/Model validation.md` sections 1-2).
  - The "true out-of-sample Tier-3 transfer check" on 5 MoEs absent from InferenceX gives geometric mean **1.94×** (log-SD 0.581) and band coverage **5/10 (50%)** (`reports/Model validation.md` section 3).
  - Band coverage of 85.9–96.7% elsewhere comes with geometric hi/lo sharpness of **6.2×–7.9×** (`reports/Model validation.md` section 5). — local report
- **External anchors used.** The model reproduces Google's component split (accelerator 58%, host 25%, idle 10%, overhead 8%) and compares to the 0.24 Wh median Gemini text prompt (`reports/Model validation.md` section 6). Both figures come from Elsworth et al. — [arXiv:2508.15734](https://arxiv.org/abs/2508.15734)

### Inferences
- "Non-circular" (`README.md:104`, `CHANGELOG.md:42`, `reports/Model validation.md:5`) is accurate only for the LOMO/LOFO script. It is not accurate for `test_calibration.py`, which the CHANGELOG also calls "non-circular calibration".
- With 6–8× bands, high "coverage" is cheap. The truly unseen-model test (50% coverage, ~2× bias) is the most informative number, and it is buried.
- No test checks the model against per-request metered energy from a real provider. That data doesn't publicly exist, which is a structural limit, not a repo fault.

### Gaps
- I did not rerun `scripts/validate_model.py` to confirm that the report numbers regenerate exactly.

## Are any citations fabricated or inaccurate?

### Takeaway
None of the 14 arXiv IDs cited across README, reports, code and data is fabricated. Each resolves to a real paper, and I verified the October-2026 IDs (2610.39621, 2610.28576, 2610.19819, 2610.38981) on arxiv.org. EcoLogits JOSS 10(111) 7471, TokenPowerBench AAAI'26 and ML.ENERGY NeurIPS 2025 D&B are all correct. The problems are **attribution and provenance errors**, not invented papers:
- the "1/W Law" paper is labelled Microsoft Research;
- a coverage formula is attributed to a paper that does not contain it;
- per-model L* values are attributed to Krupp et al., who measured one model;
- the llm-carbon-index link points to the wrong GitHub org;
- two ML.ENERGY GitHub links are broken (wrong branch).

### Cited Findings
**Paper-level verification (title / first authors / date from arxiv.org):**
- **arXiv:2610.39621** exists. "The Real Cost of Context: Predicting Compute Time and Energy Consumption in LLM Prefill and Decode Phases", Krupp, Geißler, Calatrava-Nicolas, Fritsch… (v1 2026-10-29, v2 2026-11-19; RPTU Kaiserslautern-Landau / DFKI / Örebro). — [arXiv:2610.39621](https://arxiv.org/abs/2610.39621)
  - **Repo claims that match the paper:** Mistral-Small-2603 (119B total, 6B active); H100×4 and H200×2/×4; inputs of 10k–200k; prefix caching defeated with a random nonce; GLM form `β0+β1 I+β2 I²+β3 O+β4 I·O`; R² ≈ 0.994–0.997 in the tables shown. — [arXiv HTML](https://arxiv.org/html/2610.39621)
  - **Derived by the repo, not stated in the paper:** "L* ≈ 34.8k" equals the paper's energy coefficients β1/β2 = 3.47e-6 / 9.97e-11 ≈ 34.8k, and the paper never states it. "4.7× at 128k" is likewise derived; the paper has no 128k point. The repo presents both as paper results (`reports/Accuracy deep research.md:103`).
  - **Mis-attributed:** the code attributes **per-model** L* values (e.g. Gemma-3-27B 669,000; Qwen3.5 138,000) to "published attention/FFN layer geometry (Krupp et al.)" (`token_carbon.py:151-153`). Krupp measured only one model.
- **arXiv:2610.28576** exists. "The Token-Energy Law of LLM Decode: Active Bytes and Realized Time Account for Joules per Token", Niu, Sencer, Zhang, Chen (2026-10-20). The repo's claim of "~0.12 J per GB of weight read plus 139–314 W × s, on GH200 and GB300" matches the paper's fitted equations: q_w coefficients 0.1190–0.1204; τ coefficients 139.07–139.56 W single GPU and 314.10 W for GH200 TP2; models are Qwen2.5-7B/14B and Mistral-7B, BF16. — [arXiv:2610.28576](https://arxiv.org/html/2610.28576)
- **arXiv:2510.08055** exists but is **misused**. It is "From Tokens to Layers: Redefining Stall-Free Scheduling for MoE Serving with Layered Prefill" (Lee et al., MLSys 2026).
  - The code states "empirical ShareGPT coverage B_eff = 1.44 * B^0.62 (arXiv:2510.08055)" (`token_carbon.py:678`, `:684`).
  - The paper contains no 1.44 or 0.62 and no coupon-collector model. It contains only Table 1, expert-weight coverage vs batch for **Qwen3-30B-A3B** on ShareGPT (6.25% at B=1 … 69.4% at B=64 … ≥98% at B≥512). The repo fitted the power law to that table. The fit reproduces 69.4% at B=64 for 128 experts, top-8.
  - The repo then applies this single-model fit to all MoEs, including top-1 Llama-4 and 512-expert Qwen3.5.
  - Sources: [arXiv:2510.08055](https://arxiv.org/abs/2510.08055); [HTML](https://arxiv.org/html/2510.08055)
- **arXiv:2512.03024** exists and the venue is correct. TokenPowerBench, Niu, Zhang, Li, Zhao…; the arXiv comment reads "Accepted by the AAAI'26 Conference Main Track". The repo's "dense 70B 2k→10k ≈ 3×" matches the paper's text: "For the largest dense model we tested (Llama3 70B), the jump from 2K to 10K tokens raises energy per token by roughly a factor of three." — [arXiv:2512.03024](https://arxiv.org/abs/2512.03024)
- **arXiv:2505.06371** exists and the venue is correct. "The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization", Chung et al.; comment "NeurIPS D&B 2025 (Spotlight)". — [arXiv:2505.06371](https://arxiv.org/abs/2505.06371)
- **arXiv:2601.22076** exists. "Where Do the Joules Go? Diagnosing Inference Energy Consumption", Chung, Wu, Ma, Chowdhury (2026-01-29): the ML.ENERGY Leaderboard v3.0 paper, 46 models, 7 tasks, 1,858 configs, H100/B200. The repo's "B200 wins 63/72, median 35% less, range 53% more to 82% less" matches the text verbatim. The README cites it by bare ID with no title or authors (`README.md:123`). — [arXiv:2601.22076](https://arxiv.org/html/2601.22076)
- **arXiv:2603.17280** exists but is **mis-attributed**. The report heads it "**Microsoft Research** — *The 1/W Law*" (`reports/Accuracy deep research.md:104`). The paper lists Huamin Chen and Xunzhuo Liu (vLLM Semantic Router Project), Yuhan Liu (UChicago), Junchen Jiang (Tensormesh / UChicago), and Bowei He and Xue Liu (MBZUAI / McGill). "Microsoft" does not appear. It is also purely analytical ("no new hardware experiments were conducted", "Work in progress"). The other report correctly calls it analytical (`reports/Dense model energy calibration data.md:17`). — [arXiv:2603.17280](https://arxiv.org/html/2603.17280)
- **arXiv:2610.19819** exists. "The Cost of Context: Profiling the Energy Footprint of Input Tokens in Large Language Models", Ruf & Detyniecki (HotCarbon'26, A100). — [arXiv:2610.19819](https://arxiv.org/abs/2610.19819)
- **arXiv:2610.38981** exists. "Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models", Ranjan et al. (NeurIPS 2026). — [arXiv:2610.38981](https://arxiv.org/abs/2610.38981)
- **arXiv:2601.22362** exists. "Understanding Efficiency: Quantization, Batching, and Serving Strategies in LLM Energy Use", Delavande, Pierrard, Luccioni. — [arXiv:2601.22362](https://arxiv.org/abs/2601.22362)
- **arXiv:2508.15734** exists. "Measuring the environmental impact of delivering AI at Google Scale", Elsworth, Huang, Patterson… (0.24 Wh median Gemini prompt). — [arXiv:2508.15734](https://arxiv.org/abs/2508.15734)
- **arXiv:2507.11377** exists and the quote is accurate. Wiesner & Kao, "Moving Beyond Marginal Carbon Intensity…"; the repo's quote "neither reliable nor actionable" is verbatim from the abstract. — [arXiv:2507.11377](https://arxiv.org/abs/2507.11377)
- **arXiv:2306.06502** exists. Sukprasert et al., "On the Limitations of Carbon-Aware Temporal and Spatial Workload Shifting in the Cloud" (cited in README as Sukprasert et al. 2024; it appeared at EuroSys 2024). — [arXiv:2306.06502](https://arxiv.org/abs/2306.06502)
- **arXiv:2412.19437** exists. DeepSeek-V3 Technical Report (cited in `data/provider_hardware.json` for H800 clusters). — [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- **EcoLogits JOSS is correct.** Crossref DOI 10.21105/joss.07471 gives "EcoLogits: Evaluating the Environmental Impacts of Generative AI", Rincé & Banse, vol 10, issue 111, article 7471, 2025-07-09, matching `README.md:126`. — [Crossref](https://api.crossref.org/works/10.21105/joss.07471)
- **The Electricity Maps marginal-retirement claim is supported.** EM's own documentation says the company decided "to discontinue the marginal data offering in 2025" (`README.md:94`). — [Electricity Maps: About marginal emissions](https://app.electricitymaps.com/docs/guides/about-marginal-emissions)

**Link problems:**
- `llm-carbon-index` is linked to `https://github.com/mlco2`, the CodeCarbon/EcoLogits org (`reports/Benchmark and estimator comparison.md:9`). A GitHub search finds the project at `wyl2607/llm-carbon-index`. — [GitHub](https://github.com/wyl2607/llm-carbon-index)
- Two links of the form `github.com/ml-energy/data/blob/main/skills/mlenergy-data/...` (`SKILL.md`, `references/PITFALLS.md`) return 404. The repo's default branch is `master`, and both files exist there (checked via the GitHub API). — [ml-energy/data](https://github.com/ml-energy/data)
- Of 160 non-arXiv URLs in README/CHANGELOG/reports, 24 return 403. These are bot-blocking by DCD, SEC, BusinessWire and similar, not proven dead. `https://nrel.gov/docs/fy22osti/80472.pdf` did not resolve from the audit machine. — auditor link check

### Inferences
- The citation set looks LLM-assisted: "deep research" report titles; derived numbers presented as paper results; a wrong institutional label; a formula attributed to a table. None of the papers are hallucinated, so the risk is subtle misattribution rather than fake references.
- Recommended corrections:
  - write "fitted by us to Table 1 of arXiv:2510.08055 (Qwen3-30B-A3B only)";
  - write "L* = β1/β2 derived from Krupp et al. Table X; per-model L* values are our extrapolations";
  - fix the 1/W Law affiliation;
  - give titles for bare IDs in `README.md:123-127`.

### Gaps
- I did not verify every non-arXiv source behind the 73 provider-location mappings (press articles, SEC filings) beyond HTTP reachability.
- I did not check the Epoch AI / OpenAI 0.30–0.34 Wh figures or the Mistral LCA figures in `reports/Benchmark and estimator comparison.md`.
- I could not confirm the "Qwen3-32B / Qwen3-30B-A3B measured 3.56×" figure attributed to arXiv:2601.22076 (`reports/Dense model energy calibration data.md:76`). The report itself says "Both checks are derived."

## Is the project reproducible by a third party?

### Takeaway
It is partly reproducible. The offline core (tests, calculator, reports generated by scripts) reproduces from vendored JSON with stdlib-only Python. Refreshing that JSON, and some runtime paths, depend on unpinned live APIs:
- an undocumented InferenceX "views" API;
- OpenRouter's live catalogue;
- `electricitymaps-contrib@master` for cloud-region resolution;
- the SWE-bench S3 bucket.

There is no CI, no LICENSE file, and a squashed history (5 commits over 3 days).

### Cited Findings
- **ML.ENERGY data is pinned.** It is fetched from `ml-energy/leaderboard@2bdd007` (`data/mlenergy_v3.json` `_meta.commit`; `scripts/refresh_mlenergy.py:32`). Prompt tokens require a gated HF dataset and `HF_TOKEN` (`README.md:99`). — local
- **InferenceX data is not pinned.** It comes from `https://inferencex.semianalysis.com/api/v1/views/inference` with no version or commit (`scripts/refresh_inferencex.py:25`), and the README says "Refresh quarterly" (`README.md:98`). Re-running will silently change Tier-1/2/3 outputs and calibration-test inputs. — local
- **MLPerf refresh uses mutable branches.** It pulls `raw.githubusercontent.com/mlcommons/inference_results_{ver}/main/summary_results.json` (`scripts/refresh_mlperf.py:21`). The results repos are versioned per round (v5.0/v5.1), which helps. — local
- **Cloud-region resolution follows upstream `master`.** `grid.data_centers()` downloads `electricitymaps-contrib/master/config/data_centers/data_centers.json` at runtime and re-downloads it every 7 days (`grid.py:247-252`). Region→zone mapping (e.g. `aws:eu-west-1`) can therefore change without any repo change, and one test skips without it (`test_provider_zones.py:46`). — local
- **Live grid and price data are not reproducible.** Live intensities (NESO, ENTSO-E, EIA, EM) are inherently non-reproducible. `footprint()` uses `created_at` from OpenRouter to request historical intensity where backends support it (`token_carbon.py:1213`). The router audit uses a saved snapshot (`data/openrouter_endpoints_snapshot.json`, 2026-12-05). — local
- **No CI and no LICENSE.** There is no `.github/workflows/` (only `ISSUE_TEMPLATE`), and no `LICENSE` file. The GitHub API reports `"license": null` for the public repo. — `gh api repos/fiacrerougieux/grams-per-token`
- **Runtime requirements are not declared.** No `pyproject.toml` or minimum Python version is specified; the code uses `from __future__ import annotations`, walrus and PEP 604 types. Node is needed for the parity tests and they skip silently if it is missing (`test_calculator_parity.py:43`, `:55`). — local
- **Names are inconsistent.** The working directory and two reports still say "token-trace" (`reports/Accuracy deep research.md:1`, `reports/Inference carbon data gaps.md:1`), while the package, cache dir and README use "grams-per-token". `__pycache__/`, `scripts/__pycache__/` and `.DS_Store` exist locally but are gitignored and **not** tracked (`.gitignore`; `git status --ignored`). So there is no stray bytecode in the published tree. — local
- **Generated reports carry provenance.** They state the generator script and seed (e.g. `reports/Minimum provider disclosure.md:3`, "seed=42"; `reports/Router baseline audit.md:3-4`). — local

### Inferences
- A third party can reproduce the published numbers today from the vendored JSON. They cannot reproduce the vendored JSON itself at a later date without a snapshot of the InferenceX API response. Archiving raw API responses, with hashes, would fix this.
- Without a LICENSE, third parties technically have no right to reuse the code, despite the README's "clone and run" framing.

### Gaps
- I did not test whether the refresh scripts still run against the live APIs today. I avoided hitting them.

## Licensing of bundled data, and privacy/security of API key handling

### Takeaway
Most vendored measurement data is Apache-2.0 at source (InferenceX, MLPerf results, ML.ENERGY HF dataset), with one caveat for ML.ENERGY. The grid-side inputs carry different terms: Ember via OWID (CC BY 4.0), US government data (eGRID), and electricitymaps-contrib (AGPL-3.0) for zone codes, emission factors and the data-centre map. The repo itself has no licence at all. Key handling is reasonable but has some sharp edges.

### Cited Findings
- **InferenceX is Apache-2.0.** GitHub reports `SemiAnalysisAI/InferenceX` as Apache-2.0. — [GitHub API](https://api.github.com/repos/SemiAnalysisAI/InferenceX)
- **MLPerf results are Apache-2.0.** GitHub reports `mlcommons/inference_results_v5.1` as Apache-2.0. — [GitHub API](https://api.github.com/repos/mlcommons/inference_results_v5.1)
- **ML.ENERGY has a licence caveat.** The HF dataset `ml-energy/benchmark-v3` is tagged `license:apache-2.0`, with gating set to "auto". The data was actually pulled from the GitHub repo `ml-energy/leaderboard`, for which GitHub detects **no licence** (`license: null`). The repo asserts "Apache-2.0 (via HF dataset)" (`data/mlenergy_v3.json` `_meta.license`). — [HF API](https://huggingface.co/api/datasets/ml-energy/benchmark-v3); [GitHub API](https://api.github.com/repos/ml-energy/leaderboard)
- **electricitymaps-contrib is AGPL-3.0.** The repo copies its emission factors ("Values as listed in electricitymaps-contrib config/defaults.yaml", `grid.py:33-44`), ships `zone_codes.json`, and downloads its `data_centers.json` at runtime. Attribution exists (`README.md:128`), but no licence notice is reproduced. Factual numeric values are arguably not copyrightable; this is a flag, not a legal conclusion. — [electricitymaps-contrib LICENSE](https://raw.githubusercontent.com/electricitymaps/electricitymaps-contrib/master/LICENSE.md)
- **Ember data is attributed as required.** It is labelled "Ember Yearly Electricity Data (via Our World in Data, CC BY 4.0)" in `data/annual_intensity.json` `_meta.sources`, so attribution is present. The eGRID (US EPA), ECCC NIR and DCCEEW NGA sources are listed with URLs. — local
- **SWE-bench data is labelled MIT** (`data/swebench_pareto_sample.json` `_meta.license`). — local
- **Keychain lookup.** `grid.secret()` shells out to `security find-generic-password -s <service> -w` with no `-a` account filter, then falls back to env vars (`grid.py:61-70`). So the keychain **takes precedence over** env vars, whereas the README table implies env-first ("Env var (or macOS keychain item)", `README.md:46`). Any keychain item with a matching generic service name is used. The result is cached in-process via `lru_cache`. — local
- **README shows secrets on the command line.** It instructs `security add-generic-password … -w "sk-or-..."` (`README.md:56-57`), which leaves the key in shell history and briefly visible in the process list. Omitting the value after `-w` makes `security` prompt for it. — local
- **Some keys travel in URL query strings.** ENTSO-E (`securityToken`) and EIA (`api_key`) are sent as query parameters (`grid.py:138`, `:194`). Both APIs require this, but it means the keys can land in proxy logs. The OpenRouter key goes in a Bearer header (`token_carbon.py:1366-1367`), and the Electricity Maps key in an `auth-token` header (`grid.py:105`). — local
- **Tests do not make network calls** when the cache is present (auditor socket-blocking run). The keychain path is mocked in `test_critic_regressions.py:47`.

### Inferences
- Adding a LICENSE (e.g. MIT/Apache-2.0 for code) plus a `DATA_LICENSES` file listing each vendored dataset's terms would resolve most licensing ambiguity.

### Gaps
- I did not determine whether Electricity Maps' `data_centers.json` carries a separate data licence (e.g. ODbL) distinct from the AGPL code licence.

## Do README claims overstate what the code does, and are the LLM-generated reports labelled?

### Takeaway
The README's top-level disclaimer is candid ("EXPERIMENTAL ESTIMATES ONLY", `README.md:3-11`). Several specific claims still overstate:
- "works offline";
- "non-circular" calibration;
- "±50%";
- "verified" sources;
- the implication that Krupp/2510.08055 supply constants they don't.

The `reports/` folder is **not** labelled as LLM / deep-research output, although its style and provenance make that likely. Script-generated reports are clearly labelled; narrative ones are not.

### Cited Findings
- **"Works offline" is false for `router.py`.** README: "# 1. Works offline or with no keys … `python3 router.py openai/gpt-oss-120b`" (`README.md:27-29`). `router.py` needs live `openrouter.ai` and crashes offline (see section 1). The "no keys" part is true. — local run
- **"non-circular" is overstated.** "Automated parity, non-circular calibration & freshness tests" (`CHANGELOG.md:40-42`) and "non-circular Tier-4 validation in `test_calibration.py`" (`reports/Benchmark and estimator comparison.md`, section 1 table) are contradicted by the fit/test overlap documented in section 2 above.
- **"Verified directly from primary HuggingFace config.json" is believable but untested.** It is applied to `MOE_ROUTING` (`CHANGELOG.md:12`; `token_carbon.py:196-219`) with per-line config.json comments, but no test fetches or pins those configs. — local
- **Narrative reports are unlabelled.**
  - Four reports are named or framed as research syntheses: `reports/Accuracy deep research.md` ("Combined Deep Research … Merges two independent primary-source research passes"); `reports/Inference carbon data gaps.md`; `reports/Dense model energy calibration data.md`; `reports/OpenRouter provider data centre locations.md`. None of them says it was produced with an LLM, or which parts were human-checked.
  - The matching `research_notes/` sub-folders (e.g. `research_notes/Inference carbon data gaps/*.md`) mirror the structure of a multi-agent deep-research workflow.
  - The README describes the reports neutrally as "notes" or "source notes" (`README.md:108-110`). — local
- **Script-generated reports are traceable.** "Generated: 2026-12-05 … by `scripts/validate_model.py`" (`reports/Model validation.md:3`); likewise `Router baseline audit`, `Minimum provider disclosure` and `Performance vs CO2e Pareto`. — local
- **Traceability of numbers in narrative reports is mixed.**
  - Many claims carry inline URLs. The auditor verified the Krupp, Token-Energy Law, TokenPowerBench, ML.ENERGY v3 and Wiesner & Kao details above.
  - Derived values are sometimes presented as source values: the Krupp L*, "4.7× at 128k", and the 2510.08055 power law.
  - "Accuracy deep research" claims to distinguish "**Sourced** values from **Derived / Judgement**" (`reports/Accuracy deep research.md:3`), but the Krupp bullet at line 103 does not mark L* = 34.8k as derived.
  - Report and test disagree: the report says the 18 H100 dense checks fall in "0.65×–1.27×", while the test lower bound is 0.64 (`test_calibration.py:194-197`). — local
- **README cites unpublished-sounding sources in a compact form** ("`arXiv:2610.39621`", "`arXiv:2610.28576`", `README.md:127`) with no titles. All exist, but readers cannot judge relevance without looking them up.

### Inferences
- The project would benefit from:
  - a banner on each narrative report ("Drafted with LLM deep-research tooling on <date>; numbers marked † are derived by the author; verified items listed");
  - a clear split between `reports/generated/` (script outputs) and `reports/research/` (narrative syntheses).

### Gaps
- I could not determine authorship or tooling of the narrative reports with certainty. The LLM-generation inference rests on style, structure and the `research_notes/` folder layout, not on an explicit statement.
