# Reports index

[Allocation sensitivity](Allocation.md) compares six rules on synthetic tasks and replays idle allocation on one measured server. Run `python3 -m studies.allocation.replay` and `python3 -m unittest tests.test_allocation`.
[Technical evidence](Technical%20evidence.md) records engineering observations for 23 hosts and checks which comparisons lack matched measurements.

[Independent transfer](Independent%20transfer.md) tests hardware selection, interval scores and paired GPU decisions, and checks the MaxQ timing denominator.


[Evidence depth](Evidence%20depth.md) compares hardware lookups, checks new GPU observations and counts overlapping routing limits. This dated study uses `python3 -m studies.depth.replay` and `tests/test_evidence_depth.py`.

The [30 December host review](OpenRouter%20provider%20data%20centre%20locations.md#december-30-review) covers the eight added hosts, direct routing controls, geographic gaps and the effect on estimates.

The [service catalogue](https://fiacrerougieux.github.io/gramly/disclosure-index.html#sec-catalogue) includes unranked services. The [disclosure changelog](Disclosure%20changelog.md) tracks grades and mapped providers separately.

[Query pairing](Query%20pairing.md) shows why two benchmark latency distributions leave individual allocations unresolved. Replay with `python3 -m studies.pairing.replay`. Regression tests cover the synthetic counts and the offline summaries.

[Scientific checks](Scientific%20checks.md) varies the request shape, idle accounting, disclosure weights and placement signal. Run `python3 scripts/scientific_checks.py --check` to reproduce these sensitivity analyses. CI runs the check through `tests/test_scientific_checks.py`.

The [research page](https://fiacrerougieux.github.io/gramly/research.html#meters) plots estimates against whole-server measurements. The [rankings](https://fiacrerougieux.github.io/gramly/) show the evidence available from each company. Logo background colours group companies by disclosure level for the selected criterion.

Start with [whole-server measurements](Wall%20validation.md) for the limits of the default estimate and [candidate validation](Candidate%20validation.md) for alternative forecasts.

[Gramly Research](../research/README.md) connects these reports to the scientific roadmap and [benchmark targets](../research/benchmarks/README.md).

[Gramly Compare](../studies/comparison/README.md) complements the calibration leaderboard with [per-request differences](../data/estimator_comparison.csv) from synthetic usage replay. The [JSON](../data/estimator_comparison.json) also scores native estimators against 18 MLPerf wall readings. The calibration leaderboard evaluates errors against meters.

The [disclosure decision study and measured electricity catalogue](../research_notes/Disclosure%20value/README.md) use the routing audit, disclosure index, MLPerf and ORFEO. The [decision table](../docs/reporting/decisions.csv) covers timing, noise and combined information. Run `python3 scripts/no_network.py -- python3 scripts/build_reporting.py --check` to check the [downloads](../docs/reporting/), research note and page. CI runs this in `tests/test_reporting_evidence.py`.

For one buyer’s [private review](../REPORTING.md), `grams-report --procurement` writes a self-contained HTML worksheet, a JSON summary and two CSV files. The worksheet can cite a [broader cloud total](../REPORTING.md#when-the-supplier-gives-one-cloud-total) without adding it to inference. Keep completed reviews outside tracked reports. Check the empty template with `python3 scripts/no_network.py -- python3 scripts/build_review.py --check`.

The same check validates the [public supplier records](../data/supplier_coverage.json) and their copies in both worksheets. [Supplier notes](../REPORTING.md#read-a-supplier-note) guide questions only. They have no effect on disclosure grades or buyer calculations.

This index covers all git-tracked files in `reports/` (local untracked drafts are omitted). The directory contains three distinct kinds of documents with different verification guarantees:

1. **CI-verified generated reports:** rebuilt mechanically from repository code and vendored data; CI fails if the checked-in report drifts from a fresh offline run.
2. **Scripted studies and protocols:** backed by generator scripts or pre-registered protocols, not auto-checked by CI on every commit.
3. **Point-in-time research memos and audits:** Literature syntheses (including explicitly marked drafts pending review), source audits and critiques that informed model changes. Their prose figures reflect the repository state on their snapshot date and are not updated when later commits change the estimator.

Dates below use the report's internal `*Generated:*` / `*Snapshot:*` / `*Consolidated:*` date where stated, and its last commit date otherwise. Supporting source notes for many memos live in [`../research_notes/`](../research_notes/); no production code reads `research_notes/`.

---

## 1. CI-verified generated reports

The [comparative review](../studies/validation/README.md#review-a-candidate-for-reporting-or-routing) reuses the candidate inputs. Its offline results are a separate exploratory study.

| File | Date | Verification / regeneration | Scope |
|---|---|---|---|
| [`Model validation.md`](./Model%20validation.md) | 2026-12-22 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_model.py --check` (CI step); regenerate: `--write-report` | Nested publisher holdouts refit GPU multipliers, dense coefficients, routing scale and residual bands. Section 2 retains the earlier partial refit for comparison. Section 3 reports calibration agreement across all 14 eligible B=64 deployments using measured GPU energy. Section 5 separates GPU calibration from whole-server AC validation and records the lack of matched facility measurements. Section 7a lists model and batch combinations above nominal GPU power. See the wall report for independent AC measurements. |
| [`Router baseline audit.md`](./Router%20baseline%20audit.md) ([manifest](./Router%20baseline%20audit.manifest.json)) | 2026-12-25 | Run `python3 scripts/no_network.py -- python3 scripts/audit_router_baselines.py --verify`. Regenerate with `--offline --write-report`. | Compares 97 endpoints. The decision rule, which includes a server load check, abstains for all 17 models. Every leader’s full range overlaps all alternatives. Replay checks the inputs, digest, headline and Markdown. |
| [`Wall validation.md`](./Wall%20validation.md) ([`Wall measurements.json`](./Wall%20measurements.json)) | 2026-12-18 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_wall.py --check` (`test_wall_validation.py`); regenerate: `--write` | Default estimator evaluated against 6 power-limited 8-GPU whole-server AC wall-power runs. |
| [`MLPerf power validation.md`](./MLPerf%20power%20validation.md) | 2026-12-24 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_mlperf_power.py --check` (`test_mlperf_power.py`); regenerate: `--write` | Default estimator against all 35 public MLPerf LLM power runs: 21 chat model runs across 6 systems, with GPT-J beam search runs kept apart. |
| [`Hourly grid variation.md`](./Hourly%20grid%20variation.md) | 2027-01-01 | Check: `python3 scripts/hourly_grid.py --check` (`test_grid_and_requests.py`); regenerate: `--write` | A year of hourly grid carbon intensity in 16 zones against the annual figures used offline. |
| [`Request patterns.md`](./Request%20patterns.md) | 2026-12-25 | Check: `python3 scripts/request_patterns.py --check` (`test_grid_and_requests.py`); regenerate: `--write` | Request sizes and hourly demand in three public traces against the calculator's starting request, and whether our error changes at those sizes (GPU readings, small models). |
| [`Light load validation.md`](./Light%20load%20validation.md) | 2026-12-24 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_light_load.py --check` (`test_light_load.py`); regenerate: `--write` | Default estimator against 645 PDU-metered hours on one lightly used eight-GPU H100 LLM server, a second server read by its own sensor, a check of built-in sensors against the PDU, GPU-to-server power across four engines on a two-GPU server and on matched air- and liquid-cooled servers, and a test of one fixed GPU-to-server multiplier. |
| [`GPU count validation.md`](./GPU%20count%20validation.md) | 2026-12-28 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_gpu_count.py --check` (`test_gpu_count.py`); regenerate: `--write` | What splitting one model across more GPUs does to GPU energy per token, and whether the optional `gpus` setting predicts it for makers left out of the fit. |
| [`Load model.md`](./Load%20model.md) | 2026-12-24 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_load_model.py --check` (`test_load_model.py`); regenerate: `--write` | Experimental formula for server power from idle power and throughput, against constant power on the metered server and on two other data sets. Not used by any default |
| [`Server power validation.md`](./Server%20power%20validation.md) | 2027-01-01 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_server_power.py --check` (`test_server_power.py`); regenerate: `--write` | Opt-in rule for server power from the number of requests running at once, against GPU and server sensors. No default uses it |
| [`Load scaling validation.md`](./Load%20scaling%20validation.md) | 2026-12-24 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_load_scaling.py --check` (`test_load_scaling.py`); regenerate: `--write` | Test with a rule fixed in advance: does the batch setting predict how energy per token falls with more users on small machines? It failed its pass mark. |
| [`InferenceX power check.md`](./InferenceX%20power%20check.md) | 2026-12-24 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_inferencex_power.py --check` (`test_inferencex_power.py`); regenerate: `--write` | Whether InferenceX GPU readings without a validation verdict differ from validated ones, on 123 configurations run both ways. |
| [`Traffic validation.md`](./Traffic%20validation.md) | 2026-12-27 | Check: `python3 scripts/validate_traffic.py --check` (`test_traffic.py`); regenerate: `--write` | The default estimate against 61 load settings on one H100 NVL or H200, from nearly idle to a full queue, and how much knowing the load helps. GPU energy only. |
| [`Tsinghua GPU validation.md`](./Tsinghua%20GPU%20validation.md) | 2026-12-24 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_tsinghua.py --check` (`test_tsinghua.py`); regenerate: `--write` | Default GPU energy against 24 runs of 12 open models on one eight-GPU H100 server. GPU sensors only. |
| [`Shared batch check.md`](./Shared%20batch%20check.md) | 2026-12-28 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_stepsplit.py --check` (`test_stepsplit.py`); regenerate: `--write` | What skipping one request saves against its share, and how well three rules split a batch, on GPU readings of eight requests at once |
| [`Range check.md`](./Range%20check.md) | 2026-12-28 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_ranges.py --check` (`test_ranges.py`); regenerate: `--write` | How often our ranges hold the reading, counted by model or server, on readings we fitted and readings we did not, and a simple range for few servers |
| [`Same model on two GPUs.md`](./Same%20model%20on%20two%20GPUs.md) | 2026-12-28 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_pairs.py --check` (`test_pairs.py`); regenerate: `--write` | Whether we rank two GPUs correctly when they run one model, how much of our error they share, and whether that would give the router more picks |
| [`Ranking check.md`](./Ranking%20check.md) | 2026-12-28 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_rankings.py --check` (`test_rankings.py`); regenerate: `--write` | How far disclosure ranks move if one grade is a step out, a criterion is dropped or the formula changes, and which criteria separate companies. |
| [`SweetSpot GPU validation.md`](./SweetSpot%20GPU%20validation.md) | 2026-12-25 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_sweetspot.py --check` (`test_sweetspot.py`); regenerate: `--write` | Default GPU energy against 637 readings of 13 small models, with predictions frozen before the readings were opened |
| [`GB300 validation.md`](./GB300%20validation.md) | 2026-12-27 | Check: `python3 scripts/validate_gb300.py --check` (`test_gb300.py`); regenerate: `--write` | Prompt and reply energy for five open models on one GB300, and a test of the long-prompt correction on readings it had not seen. GPU energy only. |
| [`Long prompts.md`](./Long%20prompts.md) | 2026-12-26 | Check: `python3 scripts/validate_prompts.py --check` (`test_prompts.py`); regenerate: `--write` | Extra energy per prompt token against three sets of GPU readings, and why the estimate is unchanged |
| [`Serving validation.md`](./Serving%20validation.md) | 2026-12-18 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_serving.py --check` (`test_serving_validation.py`); regenerate: `--write` | Offline analysis of serving sequence-cap and concurrency effects on GPU energy and latency from `data/mlenergy_v3.json`. |
| [`Hybrid validation.md`](./Hybrid%20validation.md) ([JSON](./Hybrid%20validation.json)) | 2026-12-20 | Check with `python3 scripts/no_network.py -- python3 scripts/validate_hybrid.py --check` (`test_hybrid.py`), regenerate with `--write` | Experimental ridge correction, grouped throughput holdouts and retrospective server energy intervals. |
| [`Load validation.md`](./Load%20validation.md) ([JSON](./Load%20validation.json)) | 2026-12-20 | Check with `python3 scripts/no_network.py -- python3 scripts/validate_load.py --check` (`test_load.py`), regenerate with `--write` | Conditional concurrency forecasts and server power-limit sensitivity. |
| [`Candidate validation.md`](./Candidate%20validation.md) ([`Throughput references.json`](./Throughput%20references.json)) | 2026-12-18 | Check: `python3 scripts/no_network.py -- python3 scripts/validate_candidate.py --check` (`test_serving_candidate.py`); regenerate: `--write` | Also generates `data/server_profiles.json` for the explicit loaded-server calculator. The experimental forecast is evaluated across 18 measured AC server runs (`Wall measurements.json` + `data/mlperf_power.json`), using `Throughput references.json` for 197 MLPerf 5.0/5.1 reference throughput rows and 30 B300 throughput-only checks. |
| [`Disclosure changelog.md`](./Disclosure%20changelog.md) | 2026-12-26 | Run `python3 scripts/no_network.py -- python3 scripts/build_disclosure_index.py --check`. Omit `--check` to regenerate. | Recomputes historical points from the criteria recorded at each review. Changes include source corrections and changes of main model. Use the [rankings](../docs/index.html) for dated evidence and incomplete rechecks. |
| [`Calibration leaderboard.md`](./Calibration%20leaderboard.md) | 2026-12-20 | Check: `python3 scripts/no_network.py -- python3 scripts/calibration_leaderboard.py --check` (`test_calibration_leaderboard.py`); regenerate: `python3 scripts/calibration_leaderboard.py` | Reproducible offline head-to-head evaluation of Gramly, EcoLogits, `green-ai` and Token-Energy Law across 470 pinned AC wall-power and ML.ENERGY v3 GPU runs (`data/calibration_leaderboard.json`, `docs/calibration.html`). |

---

## 2. Scripted studies and protocols

[Phase J input ablation](Sparse%20input%20ablation.md) and [Phase K interval decision](Sparse%20interval%20decision.md) close the sparse fallback evaluation. Verify both with `python3 scripts/no_network.py -- python3 scripts/sparse_decision.py --check`.

[Phase I hardware transfer](Hardware%20transfer.md) tests held-out publishers and external dense controls. Run `python3 scripts/no_network.py -- python3 scripts/hardware_transfer.py --check`.

[Phase H continuous sparse routing](Continuous%20sparse%20routing.md) checks continuous expert coverage and external trace alignment. Run `python3 scripts/no_network.py -- python3 scripts/continuous_routing.py --check`.

[Phase G production decision](Closed%20model%20production%20decision.md) tests routing across workloads, publisher omissions and fallback boundaries. Verify with `python3 scripts/no_network.py -- python3 scripts/closed_promotion.py --check`.

[Phase F closed-model GPU thresholds](Closed%20model%20GPU%20thresholds.md) compares rounding and routing assumptions. Run `python3 scripts/no_network.py -- python3 scripts/closed_sizing.py --check` or regenerate with `--write`.

[Phase E production review](Promotion%20review.md) records the promotion decisions and remaining validation needs. Rebuild the four studies below before running `python3 scripts/no_network.py -- python3 scripts/promotion_review.py --check`.

[Joint routing](Joint%20routing.md) compares paired and joint scores, expected regret, constraints, location disclosure and portfolio dependence. Reproduce the report and [endpoint metrics](../research_notes/Joint%20routing/results.csv) with `python3 scripts/no_network.py -- python3 scripts/routing_study.py --check`.

[Task efficiency](Task%20efficiency.md) replays SWE-bench failures, escalation and context changes. Verify the report and [aggregate results](../research_notes/Task%20efficiency/results.json) with `python3 scripts/no_network.py -- python3 scripts/task_study.py --check`.

[Batch scaling](Batch%20scaling.md) tests batch interactions, phase allocation and embodied duration on v2. Reproduce with `python3 scripts/no_network.py -- python3 scripts/batch_study.py --check`.

[Architecture masking](Architecture%20masking.md) compares publisher holdouts with the [frozen baseline](../research/benchmarks/architecture-v2.json) and replays six wall measurements. See the [evidence review](../research/benchmarks/evidence-review.md). Reproduce with `python3 scripts/no_network.py -- python3 scripts/architecture_study.py --check`.

[Server transfer and validation](../studies/validation/README.md) describes offline workload replay, a retrospective paired uncertainty check and a protocol for scoring new meter exports. No prospective results are claimed.

The [controlled server pilot](../studies/server_meter/README.md#phase-3-controlled-pilot) implements the fixed-length portion of the [serving experiment](Serving%20experiment.md). Its examples are synthetic. See the [Phase 4 transfer tests](../studies/server_meter/README.md#phase-4-transfer-tests) for retrospective comparisons and collection requirements. The [Kestrel comparison](../studies/kestrel/README.md) is a retrospective study verified against external files outside CI.

[Copilot workloads](Copilot%20workloads.md) (19 December 2026) compares a 40-call example with reported token counts. [Rebuild instructions](../studies/copilot/README.md) cover the external archives. CI checks aggregate consistency and the generated [explorer](../docs/copilot.html) offline. The [facility checks](../studies/facilities/README.md) and [synthetic meter example](../studies/server_meter/README.md) are separate from measured wall validation.

The optional [H100 scheduler study](../CONTRIBUTING.md#reproduce-the-h100-scheduler-study) prints its results on demand from external StepSplit logs. It evaluates busy GPU energy separately from the whole-server studies below.

| File | Date | Generator / status | Scope |
|---|---|---|---|
| [`Serving experiment.md`](./Serving%20experiment.md) | 2026-12-18 | Protocol only | Proposed pre-registered protocol for independent facility electricity measurements (no facility measurements collected yet). |
| [`Performance vs CO2e Pareto.md`](./Performance%20vs%20CO2e%20Pareto.md) ([`pareto_swe_bench.svg`](./pareto_swe_bench.svg)) | 2026-12-07 | `GPT_OFFLINE=1 python3 scripts/pareto_study.py --write-report` (then `python3 scripts/sync_web_constants.py`) | SWE-bench Verified (`N = 500`) performance vs. CO2e Pareto frontier and cascade upper bounds. CI runs `--check` against the source snapshot, including the SVG and `data/pareto_results.json`. |
| [`Minimum provider disclosure.md`](./Minimum%20provider%20disclosure.md) | 2026-12-05 | `GPT_OFFLINE=1 python3 scripts/disclosure_study.py --write-report` (`seed=42`) | Simulated information-hiding ablation across InferenceX and ML.ENERGY v3 deployments (`v0.3.0` snapshot). Its results predate the current whole-server conversion and zone priors. Set `GPT_OFFLINE=1` to keep grid lookups (`GB`, keyed APIs) deterministic offline. |

---

## 3. Point-in-time research memos and audits

<details>
<summary>Historical notes by snapshot date</summary>


[Sparse estimation findings, Phases G to K](Sparse%20estimation%20findings.md) consolidates the rollout decision, benchmark results and evidence needed to reopen the study (22 December 2026).

These documents record evidence gathering and design rationale at the date shown. Check [`../data/`](../data/) and [`../DATA_LICENSES.md`](../DATA_LICENSES.md) for the current parameters active in code.

| File | Date | Topic |
|---|---|---|
| [`Disclosure lighter zeros recheck.md`](./Disclosure%20lighter%20zeros%20recheck.md) | 2026-12-24 | Recheck of 94 zero grades for PUE, carbon accounting and water, with the evidence in `research_notes/`. |
| [Repository audit](Repository%20audit%208ce09f0.md) | Revisions 8ce09f0 and de0a1c2 | Historical review of the estimator and routing code. |
| [Audit research agenda evidence](Audit%20research%20agenda%20evidence.md) | Undated | Historical research priorities and proposed boundary corrections. |
| [Comparable repositories and validation experiments](Comparable%20repositories%20and%20validation%20experiments.md) | 2026-12-11 | External comparisons and proposed validation designs. |
| [`Proprietary inference energy.md`](./Proprietary%20inference%20energy.md) | 2026-12-22 | Gemini draft. Provider disclosures and blinded tests with open-weight proxies. |
| [`Server and facility electricity.md`](./Server%20and%20facility%20electricity.md) | 2026-12-22 | Gemini draft. Possible explanations for the six MLPerf wall measurement discrepancies. |
| [`Hardware and precision scaling.md`](./Hardware%20and%20precision%20scaling.md) | 2026-12-22 | Gemini draft. How batch size and quantisation affect accelerator comparisons. |
| [`Routing and portfolio uncertainty.md`](./Routing%20and%20portfolio%20uncertainty.md) | 2026-12-22 | Gemini draft. Decision regret, calibration and shared uncertainty across requests. |
| [`Task completion and rebound.md`](./Task%20completion%20and%20rebound.md) | 2026-12-22 | Gemini draft. Agent trajectories, emissions per resolution and behavioural rebound. |
| [`Data centre power hierarchy.md`](./Data%20centre%20power%20hierarchy.md) | 2026-12-20 | Gemini draft. Illustrative power budgets from the utility meter to the chip. |
| [`AI lab compute contracts.md`](./AI%20lab%20compute%20contracts.md) | 2026-12-12 | Hyperscaler and lab compute contracts behind provider location assumptions. |
| [`Closed model sizes by family.md`](./Closed%20model%20sizes%20by%20family.md) | 2026-12-12 | Family-level inferred parameter tiers backing `data/closed_model_sizes.json`. |
| [`Amortised model training per token.md`](./Amortised%20model%20training%20per%20token.md) | 2026-12-11 | Training emissions amortisation arithmetic and lifetime-token assumptions (`Footprint.training`). |
| [`Narrowing closed model emission ranges.md`](./Narrowing%20closed%20model%20emission%20ranges.md) | 2026-12-11 | Using measured throughput and list prices to bound closed-model parameter ranges. |
| [`Recent arXiv approaches to learn from.md`](./Recent%20arXiv%20approaches%20to%20learn%20from.md) | 2026-12-11 | 2026 coding-agent log studies informing cache and context-reduction advice levers. |
| [`AI chip energy and embodied data.md`](./AI%20chip%20energy%20and%20embodied%20data.md) | 2026-12-10 | Energy and embodied-carbon evidence grades for non-H100/B200 accelerators (Ironwood, Trainium, etc.). |
| [`Direct cloud regions and named hosts.md`](./Direct%20cloud%20regions%20and%20named%20hosts.md) | 2026-12-10 | Regional endpoint availability audit for Bedrock and direct cloud hosts. |
| [`AI inference carbon standards.md`](./AI%20inference%20carbon%20standards.md) | 2026-12-09 | Clause-level mapping to ISO/IEC 21031 (SCI), ITU-T L.1801, ISO/IEC 30134-2/8, GHG Protocol and ISO 14064. |
| [`Industry analyst data sources.md`](./Industry%20analyst%20data%20sources.md) | 2026-12-09 | Evaluation of open trackers vs. commercial analyst models and InferenceX power bases. |
| [`Inference carbon data gaps.md`](./Inference%20carbon%20data%20gaps.md) | 2026-12-09 | Early blind-spot analysis motivating MoE, long-context and hardware-fleet updates. |
| [`Provider PPAs and renewable accounting.md`](./Provider%20PPAs%20and%20renewable%20accounting.md) | 2026-12-09 | Location-based headline accounting vs. hourly CFE and annual renewable claims. |
| [`Related work flaws and improvements.md`](./Related%20work%20flaws%20and%20improvements.md) | 2026-12-09 | Survey of peer LLM carbon estimators and routers. |
| [`Non-GPU accelerators.md`](./Non-GPU%20accelerators.md) | 2026-12-08 | Power, idle floor and H100 proxy bands for Groq, Cerebras, SambaNova and Tenstorrent. |
| [`Dense model energy calibration data.md`](./Dense%20model%20energy%20calibration%20data.md) | 2026-12-07 | Source selection behind adopting ML.ENERGY Benchmark v3 for dense decode calibration. |
| [`Benchmark and estimator comparison.md`](./Benchmark%20and%20estimator%20comparison.md) | 2026-12-05 | Cross-checks against ML.ENERGY v3, MLPerf Power, InferenceX, Google, Epoch AI, OpenAI and peer tools (`v0.3.0` snapshot). |
| [`Accuracy deep research.md`](./Accuracy%20deep%20research.md) | 2026-12-04 | Consolidated research on provider fleets, long-context KV scaling and marginal grid APIs. |
| [`OpenRouter provider data centre locations.md`](./OpenRouter%20provider%20data%20centre%20locations.md) | 2026-12-04 | Primary-source notes behind provider-to-grid-zone mappings in `data/provider_zones.json`. |

Personal usage reports are generated locally with [grams-report](../README.md#offline-usage-report). Keep exports and reports private. The usage coverage table separates aggregate tokens from modelled calls.

</details>
