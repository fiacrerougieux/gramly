# Methodology, Data and Standards Alignment

This document covers the physical model, data sources, grid backends, validation reports, limitations and standards alignment behind [Gramly (`grams-per-token`)](./README.md).

- [Scope](#scope)
- [Allocation sensitivity](#allocation-sensitivity)
- [Closed models](#closed-models)
- [Grid backends (tried in order)](#grid-backends-tried-in-order)
- [How disclosure scores work](#how-disclosure-scores-work)
- [Data and reports](#data-and-reports)
- [Limitations](#limitations)
- [Standards alignment](#standards-alignment)
- [Public data refreshes](#public-data-refreshes)
- [References](#references)

## Scope

| Item | Included | Notes |
|---|---|---|
| Operational electricity (GPU, host, idle, PUE) | Yes | Measured InferenceX sweeps where available; ML.ENERGY v3 two-term decode + additive model-config KV decode law (`KV_BETA_J_PER_GB * K_KV * L_bar`) + routing-aware MoE coverage + FLOP prefill otherwise; optional `--speculative {mtp,eagle}` and `--regime {single_node,interactive,single_stream,agentic_single_stream,large_ep}`; independent factors combined via log-space RSS |
| Hardware embodied emissions | Yes | Hardware-specific GPU (NVIDIA ISO 14067 PCFs) + host chassis manufacturing, plus 25–40% of the GPU figure for racks, networking and the data-centre building (`INFRA_EMBODIED_UPLIFT_BAND`, arXiv:2608.06733. The source counts the host in that share and we count it separately, so this is an upper estimate; not added for Google TPUs, whose study counts hosts but leaves out racks and networking, so those totals are slightly low), amortized over 5 years (4-6 yr band) with fleet idle allocation (`embodied_g`) |
| Reasoning / chain-of-thought tokens | Yes | Included in OpenRouter's `native_tokens_completion` count; noted when `native_tokens_reasoning` is reported |
| Model training amortization | Separate line | `Footprint.training`: maker's location-based tCO2e ÷ assumed lifetime tokens × request tokens, low/mid/high; only for models whose maker publishes training compute or emissions ([`data/training.json`](./data/training.json)) |
| Datacenter cooling water (WUE) | No | Rarely disclosed at site level |
| Marginal grid intensity (MOER / SRMER) | No | Routing and accounting use average grid carbon intensity |

For ordinary API calls, Gramly estimates server electricity using InferenceX measurements where available and a hardware and model calculation otherwise. Operational emissions multiply this energy by facility PUE and grid intensity. Hardware manufacturing adds a separate share. Accuracy against external measurements is checked in [`tests/test_calibration.py`](./tests/test_calibration.py) and [`scripts/validate_model.py`](./scripts/validate_model.py).

When several grids could serve a request, we keep the full span of the candidate intensities. For the midpoint we first look for a provider’s own weights covering every zone. Otherwise, an exact match to a regional pool (`@US`, `@EU`, `@GLOBAL`) uses its operating-capacity weights. We use equal weights for other sets of zones. These weights are assumptions about where a request ran. We do not observe the traffic split.

The [disclosure index](./data/disclosure_index.json) reports the annual grid factors before on-site generation. The estimator blends any documented on-site generation into the affected zones before calculating the range and midpoint. The exact factors used are in `Footprint.provenance["grid_intensity_g_per_kwh"]`. A missing zone widens the range to cover the annual dataset.

Every entry point (`footprint()`, the router, the advisor and the usage report) finds those zones with one function, `candidate_zones()`: the endpoint tag first (`mistral/eu`), then a `data_region` of `us` or `europe`, then the provider's listed sites that were serving on the call's date. `CarbonOpenRouter.chat()` checks the PUE, model sizes, batch and speculative-decoding mode before it sends the paid request. With `--json`, the estimate's own record stays under `provenance` and the run's code and input hashes go under `run_provenance`.

### Loaded server profiles

Use `server_footprint(profile, aggregate_tps=None, ac_w=None)` for a representative request on a loaded eight-GPU node. Select a profile only when the model, GPU variant, precision, workload, power cap and MLPerf mode match. The browser keeps this calculation separate from API comparisons. The lower-level `footprint(..., server_profile=...)` rejects conflicting token counts, sizes, precision, hardware, cache reuse, batch or serving options. No profile is inferred from a provider, batch setting, individual response time or streamed token rate. Ordinary calls use the existing five tiers. Each result records its energy method.

| Evidence for the same node and time window | Server energy method | IT sensitivity assumption |
| --- | --- | --- |
| Mean AC watts and aggregate output tokens/s | Divide the two supplied readings | Use readings as supplied. Instrument uncertainty is unknown. |
| Aggregate output tokens/s alone | Divide modelled server watts by measured throughput | Divide and multiply by 1.25 |
| Matching profile alone | Divide modelled server watts by forecast aggregate throughput | Divide and multiply by 2 |

These round factors are illustrative stress tests. The [18 retrospective cases](./reports/Candidate%20validation.md) had worst errors of 1.16× with throughput supplied and 1.82× with throughput forecast. They informed the choices and provide no independent coverage guarantee. Forecasts were low in 15 cases. The original baseline remains available for comparison. B300 lacks matched wall-power validation.

The result in joules per generated token already includes prefill, host overhead and idle time within the run. Multiply by representative output length and divide by 3,600 for server Wh. Apply PUE once. There is no extra idle uplift, per-stage split or allocation for downtime outside the run. Amortise all eight GPUs and host over the request's share of node time (output length divided by aggregate rate), using H100 manufacturing data as a proxy for H100 NVL. Throughput uncertainty affects this time only when forecast. Grid, PUE and embodied assumptions remain separate even with a meter.

The [profile generator](./scripts/validate_candidate.py) uses configuration identifiers from the measured runs. Forecasts exclude target speeds and AC readings. The [validation report](./reports/Candidate%20validation.md) documents the 197 reference submissions, vendor exclusions, assumed batch sizes and transfer model.

### Server load and energy accounting

Providers do not publish how busy their servers are, so each GPU estimate on the default serving setting comes with three cases: busy, moderate and light (`LOAD_SCENARIOS`). None is a best guess, and no probability is assigned to any of them. We remove the fleet idle allowance first. Busy and moderate cases use individual run ratios. The quiet case uses the extrema of three ratios of pooled totals. These comparisons have different units of observation.

- **Busy benchmark servers:** 21 MLPerf runs at full load on six systems.
- **20 users on an H100 server:** eight 15-minute runs with 20 steady users on one 8-GPU H100 server.
- **Quiet H100 server:** 117 hours on that same server at 30 or more output tokens/s, grouped by output rate. Below that rate the server is close to idle, and energy per token keeps rising with no useful upper limit.

The ranges are illustrative. They show what meters read on a few NVIDIA servers, not a forecast for a provider, and the last two come from a single machine. The span from the lowest to the highest is not an uncertainty range. When we fit the busy case on five systems and test it on the sixth, it [misses one system entirely](reports/Load%20model.md#does-a-busy-server-correction-transfer). They leave out manufacturing. They do not appear when the caller sets a different batch or serving regime, or for non-GPU chips. Two providers can run at different loads, so a comparison that assumes equal load can flip.

**Fleet idle is a scenario.** Google reports that idle machines took [10% of the energy](https://arxiv.org/abs/2508.15734) of a median Gemini text prompt, including facility overhead in the denominator. Our 1.11 multiplies active IT before PUE. The rounded facility shares cannot fix that factor precisely. The 1.25 limit inside our range is an assumption. Smaller or quieter services can be far higher. [A 2026 study](https://arxiv.org/abs/2604.04745) looked at GPUs waiting with a model loaded:

| Workload | Waiting share of GPU energy | GPU total / non-waiting GPU energy |
|---|---:|---:|
| Qwen chat, replayed | 7% | 1.08 |
| Qwen reasoning, replayed | 8% | 1.09 |
| Azure chat, replayed | 17% | 1.20 |
| University cluster, live serving jobs | 48% | 1.92 |
| BurstGPT chat, replayed | 52% | 2.08 |
| Azure code, replayed | 65% | 2.86 |

These are GPU-only ratios, 1/(1−s) for waiting share s. Given active GPU energy G, active host energy H and additional waiting host energy W, the server multiplier is 1 + (G × s/(1−s) + W)/(G+H). The replay used one model and GPU type. The live cluster and replays use different idle definitions. Meter windows can already contain waiting energy. Count each interval once.

No frequency of real-world coverage follows from comparing a hypothetical idle multiplier with a band that also varies PUE and batch. Busy-run tests exclude fleet idle and cannot fit this parameter. See the [sensitivity checks](reports/Scientific%20checks.md) for results by request shape. For quiet services use the metered load cases as illustrations.

**Physical assumptions.** An explicit GPU count must have room for the weights and the unshared KV cache at the selected batch and final context. This necessary check omits workspace and assumes the configured cache precision. A smaller batch, shared prefixes or offload change the requirement. Automatic GPU counts size weights only. The power diagnostic uses a reference H100 step at 500/500 tokens. It tests the combination of speed and energy.

**Manufacturing allocation.** Elapsed time can include queueing. For streamed calls we limit time to first token separately to modelled prefill plus one token. This prevents queueing from filling spare decode time but can clip real service. Neither duration cap measures occupancy. The same numerical allowance for spare equipment time and idle electricity is a simplifying assumption. At half active power, an hour waiting per active hour doubles occupied time while multiplying energy by 1.5. Use hardware-seconds and an inventory reconciliation for a measured allocation.

These terms are used for a server's electricity:

| Term | Meaning | In the estimate |
|---|---|---|
| Idle | Power drawn with models loaded and no requests | Default: an 11% allowance (`IDLE_OVERHEAD_MID`). Load cases: already in the meter readings, so the allowance is removed first |
| Above baseline | Residual above a quiet baseline, which may include other activity | Reported only for the metered server, in [`reports/Light load validation.md`](./reports/Light%20load%20validation.md) |
| Allocated | All server energy, idle included, shared across the output tokens of the period | The basis of every load case and meter comparison |
| Startup | Loading a model before it can serve | Not counted |

Allocated energy is an accounting share. Skipping one request saves less. With eight requests at once on one H100, leaving one out saved 54% to 60% of its share of GPU energy on average, and 17% to 104% across groups. Fuller servers get closer to the full share. See the [shared batch check](reports/Shared%20batch%20check.md).

### Qwen3 Coder estimates

The [30B checkpoint](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) uses 3.3B of 30.5B parameters per token and selects eight of 128 experts. The [480B checkpoint](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct) uses 35B of 480B parameters and selects eight of 160 experts. OpenRouter calls the larger model [`qwen/qwen3-coder`](https://openrouter.ai/qwen/qwen3-coder). The explicit FP8 checkpoint defaults to eight-bit weights. Both sizes assume BF16 keys and values.

Gramly models expert weight reads using the shared MoE routing curve. Actual expert overlap and communication across GPUs depend on the serving system. The 480B estimate may be low. The [power consistency check](./reports/Model%20validation.md#7a-berget-node-draw-conservation-invariant) also flags the 30B model at batch 64 on H100. Treat these estimates as provisional, especially for comparing deployments.

## Allocation sensitivity

A meter measures the server. Assigning part of that reading to a task requires a rule. The [allocation study](reports/Allocation.md) tests whether changing that rule changes which service appears to use less electricity.

1. **Match the task.** Define success, quality, latency and the time window before comparing endpoints. Match model revision, precision, token mix, cache state and background load. Require comparable inlet meters and synchronised attempt logs. Keep GPU, server and facility readings separate.
2. **Balance each window.** Assign retries to their parent once. Record orphaned work and energy with no eligible task as unassigned. For meter total E and unassigned U, distribute E − U in proportion to nonnegative weights. With zero total weight, hold all E unassigned. A later redistribution must debit the same pool. Check that assigned plus unassigned equals E.
3. **Change one assumption at a time.** Apply the same rules to both endpoints. Compare attempt count, tokens, prefill and decode weights, shared execution time, estimated work and reserved capacity where logs support them. Vary idle treatment separately. Holding E, U and the number of successes N fixed preserves the overall mean (E − U) / N for N > 0. Individual tasks can change places.
4. **Report disagreements.** Count opposite orderings over all eligible rule pairs, list ties within meter uncertainty and report exclusions. Cluster repeated observations by independent machine or day. With no eligible endpoint pairs the empirical rate is undefined. With missing evidence, ties or reversals, withhold a claim that one service uses less across conventions.

This test informs research comparisons only. Estimating the incremental effect of adding a request needs a controlled comparison with and without it. Estimating avoided emissions from rerouting also requires both endpoints’ responses, timing and marginal grid emissions.

## Closed models

`MODELS` only lists open-weight models with published total and active parameter counts. Proprietary model families are excluded:

- OpenAI (`openai/gpt-*`, `openai/o1*`, `openai/o3*`, `openai/o4*`), except open-weight `openai/gpt-oss-120b` and `openai/gpt-oss-20b`
- Anthropic (`anthropic/claude-*`)
- Google (`google/gemini-*`), except open-weight `google/gemma-*`
- xAI (`x-ai/grok-*`)

The usage report (`report.py`) and `report.estimate_response()` size closed models automatically from [`data/closed_model_sizes.json`](./data/closed_model_sizes.json): each closed model is run through `footprint()` three times, at the low, mid and high size pairs of its tier; the size spread (low and high runs against the mid) and the mid run's serving band are combined as independent factors on a log scale, so the range is narrower than the low run's low to the high run's high (the report gives that envelope too, as the range with every extreme at once). The pairs are stated assumptions anchored to published open-weight sizes, and the report says how much of the total rests on them.

In `token_carbon.py`, to estimate a closed model directly, pass explicit `total_b=` and `active_b=` values to `footprint()` or `footprint_from_response()`. A single point estimate outside `MODELS` gets `provenance["model_size_source"] = "user_estimated"`, an extra `-35%/+55%` (`0.65x-1.55x`) size-uncertainty factor, and an `[estimated size]` tag in `Footprint.summary()`.

Tier sweeps in reports, labels and telemetry condition each run on one size and omit that extra factor. When routing details are unavailable for an assumed mixture of experts, legacy EcoLogits decode scales with the estimated GPU count. The open-weight calibration checks do not establish accuracy for this fallback. Google-hosted Gemini borrows the Google AI Studio TPU mix as an assumption. Explicit hardware choices take precedence.

Report totals sum corresponding low, central and high estimates. These are scenarios with shared variation. They do not estimate portfolio quantiles or expected totals. The router uses a lognormal approximation to compare ranges. Its threshold is a decision rule with no measured success rate. On public readings of one model on two GPUs, our middle estimates ranked 78% to 95% of pairs correctly at the same load, and 55% to 59% at different loads ([report](./reports/Same%20model%20on%20two%20GPUs.md)).

For example, `python3 report.py --output-multiplier 1.5 --retry-rate 0.1 --cache-overhead 0.05` reruns subagent switches and context compaction with 50% more output tokens and one additional attempt on 10% of changed calls. Cache retention adds 5% of warm-call emissions in this scenario. The default factors are 1, 0 and 0. The break-even figure is the extra emissions relative to the alternative before retries or retention. These settings leave observed calls and separate open-weight advisor estimates unchanged. All scenarios assume equal task completion.

## Grid backends (tried in order)

| Priority | Source | Coverage | Resolution | Key (macOS keychain / env) |
|---|---|---|---|---|
| 1 | Electricity Maps API | All zones | 15 min | `electricitymaps-api-key` / `ELECTRICITYMAPS_API_KEY` |
| 2 | UK NESO Carbon Intensity | `GB` | 30 min | none |
| 3 | ENTSO-E Transparency | 74 EU zones | 15–60 min | `entsoe-api-key` / `ENTSOE_API_KEY` |
| 4 | EIA Open Data | US balancing areas | Hourly (~1 day lag) | `eia-api-key` / `EIA_API_KEY` |
| 5 | Open Electricity | Australia: `AU-NSW`, `AU-VIC`, `AU-QLD`, `AU-SA`, `AU-TAS`, `AU-WA` | 5 min (newest slot with rooftop solar reported) | `openelectricity-api-key` / `OPENELECTRICITY_API_KEY` |
| 6 | [`data/annual_intensity.json`](./data/annual_intensity.json) | 54 zones | Annual | none (offline fallback) |

Cloud regions (`aws:eu-west-1`, `azure:swedencentral`, `gcp:europe-west1`) resolve via Electricity Maps' data centre map, downloaded at runtime and cached in `~/.cache/grams-per-token/`.

`router.py` uses average carbon intensity (ACI) rather than marginal emission rates. Electricity Maps discontinued its marginal endpoints, WattTime's free tier only exposes `co2_moer` for `CAISO_NORTH`, and no free live marginal feed covers Europe or the UK. Average intensity aligns with location-based GHG Protocol Scope 2 attribution (Sukprasert et al. 2024), while Wiesner & Kao (2025) note that short-run marginal signals are neither reliable nor actionable for standard customer routing. Because average-grid routing reallocates Scope 2 attribution rather than guaranteeing physical system-wide abatement, `router.py` reports attributed CO2e differences rather than "CO2e saved".

**Renewable contracts.** Every estimate is location-based: the physical grid where the load runs, plus any reported on-site generation. Providers' PPAs and renewable certificates are not subtracted, because under the GHG Protocol only the company that buys and retires them can count them, and the Software Carbon Intensity spec excludes them. `token_carbon.py --claims` and the calculator's "Provider contracts" panel show them separately: an hourly-matched band for Google Cloud regions (from Google's published carbon-free energy share, [`data/google_cfe.json`](./data/google_cfe.json), refreshed with `python3 scripts/refresh_google_cfe.py`) and the provider's own annual claim as text for everyone else. The headline grams never change. See [`reports/Provider PPAs and renewable accounting.md`](./reports/Provider%20PPAs%20and%20renewable%20accounting.md).

## How disclosure scores work

We rank 35 inference hosts and 20 model makers separately. Each positive grade links to a source, the relevant quotation and the date checked. A zero records what the review could establish. A review note explains the gap and, where recorded, lists the pages checked. If a page is unavailable during a later review, the earlier grade and check date stand. The rankings flag these cases and show the date of the failed attempt.

The [shared scoring rule](./disclosure.py) multiplies each grade from 0 to 3 by its weight. Location, energy per request and model size carry weight 4. Hardware carries 2. Facility efficiency, carbon accounting, water and embodied impacts, and training carry 1 each. Only makers receive model size and training grades. This gives a maximum of 39 points for hosts and 54 for makers. Every model keeps its own dated grades for size, request energy and training.

A maker's size and training grades are averages over the models people use, because one flagship can hide what most requests run on. Each week [`scripts/refresh_model_usage.py`](./scripts/refresh_model_usage.py) reads the last 30 full days of [OpenRouter's rankings](https://openrouter.ai/rankings) (CC BY 4.0). It takes each maker's most used text models until they cover 80% of its listed tokens, up to five, and weights each grade by tokens. Request energy stays a company grade. Some evidence covers just one configuration. A product statistic with a defined population and system boundary can earn 2 even without a fixed prompt length. A fixed benchmark needs its length. The historical rubric also awards 1 for response CO2e alone. We identify those cases separately from electricity.

- A model we have not graded is left out of the average and shown as ungraded. It does not count as zero.
- A maker listed on fewer than five days, or with less than half of its counted use graded, is scored on its main model. The page says so.
- OpenRouter lists the 50 most used models each day. It misses use through a maker's own apps and API, so its mix can differ from the maker's total traffic.

Five kinds of evidence are easy to grade unevenly, so each has a fixed rule. All rules are in [`data/disclosure.json`](./data/disclosure.json).

| Question | Rule | Examples |
|---|---|---|
| Where do requests run? | Grade 2 needs a region the caller can pick for the shared, pay-per-token service. A list of sites, a region choice only for dedicated servers, or a whole country earns 1. | Azure earns 2. Crusoe, Nebius and Databricks earn 1. |
| Does a figure per query for a whole product earn grade 2? | Only if it states what was measured and how long the prompt or reply was. A published method without the length earns 1. | Google and OpenAI earn 1. |
| Does a company's own benchmark count as request energy? | Yes, at grade 2, if it ran on the company's production setup and states what was measured and the prompt length. A modelled estimate earns at most 1. | Crusoe earns 2. Azure earns 1. |
| Does an energy figure in the API reply earn full marks? | Only if it comes from power readings of the hardware that served the request. A figure worked out from an assumed power and the time taken is a modelled estimate, so it earns 1. | Neuralwatt earns 3. GreenPT earns 1. |
| Does a company-wide total count for water or equipment emissions? | Only if it covers data centres or states their share. | Nebius earns 1. Cloudflare and NVIDIA earn 0. |

An API field tells you how a figure is delivered. For grade 3, check the hardware readings, how concurrent work shares them and what happens when readings fail. The [ranking cards](https://fiacrerougieux.github.io/gramly/#request-energy) separate the reported boundary from the calculation and fallback. A billing cap can change the charge without changing the reported consumption.

A grade 3 disclosure can still omit idle capacity, unsuccessful work or host power. To compare completed tasks, match the load, cache state, retries and quality threshold. Check the method revision and time window, reconcile assigned and unassigned energy to the meter and account for measurement error. Estimating what skipping a task saves requires a separate comparison with and without that task.

We rank by points within each group, with ties sharing a rank. To see how much our choice of weights matters, we halve, keep or double each weight in every combination. The reported range covers the middle 90% of those ranks under the chosen weight grid. It omits disagreement about grades and supplier selection. The [ranking check](./reports/Ranking%20check.md) moves each grade one step at a time, drops each criterion and tries another formula. No second person has graded the companies independently, so we cannot say how often a grade is wrong. A token mix change can move a score without new evidence. The [history](./reports/Disclosure%20changelog.md) uses the same weights for each review and includes only the criteria assessed at that time.

Labels and procurement exports use tiers based on the unrounded share of possible points. S starts at 75%, A at 40%, B at 30%, C at 20%, D at 15% and F covers lower scores. A maker needs a model size grade of at least 2 or a request energy grade of 3 to rise above C. This cap leaves the point score and rank unchanged. The tiers describe disclosure. They do not measure emissions.

The [monthly watch](./.github/workflows/disclosure-watch.yml) checks [source pages and provider declarations](./scripts/watch_disclosure.py) for changes, stale reviews and failed rechecks. It opens an issue for review and saves its page record to a branch. Only a human review changes a grade.

## Data and reports

See [`reports/README.md`](./reports/README.md) for the full index of git-tracked reports and their verification status (CI-verified generated reports, scripted studies and protocols, and point-in-time research memos).

- [Query pairing](reports/Query%20pairing.md) shows how the same power totals and latency percentiles can give different task rankings when the link between queries is missing.
- [`data/disclosure.json`](./data/disclosure.json) records the grades, sources and review dates behind the [rankings](#how-disclosure-scores-work). [`scripts/scorecard.py`](./scripts/scorecard.py) also estimates a reference request (gpt-oss-120b, 500 tokens in and 500 out) from the company name alone, from published information, and assuming the location, facility efficiency and chip were known. The [JSON](./data/scorecard.json) and [CSV](./data/scorecard.csv) include all three cases.
- [`data/inferencex_power.json`](./data/inferencex_power.json): single-GPU, single-precision `J/out-tok` sweeps (`1k/1k` and `8k/1k`) and binned speed-vs-energy curves from SemiAnalysis InferenceX (Apache-2.0), plus TDP-provisioned `Llama-3.3-70B-Instruct-FP8` bridge rows. Refresh quarterly with `python3 scripts/refresh_inferencex.py`.
- [`data/mlenergy_v3.json`](./data/mlenergy_v3.json): 453 steady-state GPU energy sweeps (`H100` and `B200`) across 10 dense models (`8B` to `405B`) and 8 MoE models from the ML.ENERGY Benchmark v3 dataset (Apache-2.0), as compiled into `ml-energy/leaderboard@2bdd007`. Refresh with `python3 scripts/refresh_mlenergy.py` (or `--with-hf-prompts` with `HF_TOKEN`).
- [`data/mlperf_power.json`](./data/mlperf_power.json): 12 deduplicated audited whole-node AC wall-power rows (`Llama-3.1-8B`, `Mixtral-8x7B`, `Llama-2-70B`, `Llama-2-70B-interactive`, `Llama-3.1-405B`; distinguishing `H100-NVL` from 700W SXM) from MLCommons MLPerf Inference Power v5.0 and v5.1 (Apache-2.0). Refresh with `python3 scripts/refresh_mlperf.py`.
- [`data/provider_hardware.json`](./data/provider_hardware.json): H100-relative GPU multipliers (`H200`, `B200`, `B300`, `GB200`, `GB300`, `MI355X`, `MI300X/325X`), known `(provider, model)` deployments, evidenced non-GPU proxy profiles (`Groq`, `Cerebras`, `SambaNova`, `Tenstorrent`), and default fleet mixes. Override any call with `--hardware` or `--regime large_ep`.
- The [service catalogue](./data/provider_catalogue.json) links public names to stable service keys. It keeps direct products, OpenRouter listings and registry-only names separate. A product can share a parent with another service without sharing its locations or grades. The [directory](https://openrouter.ai/providers), [registry](https://openrouter.ai/api/v1/providers) and [model outputs](https://openrouter.ai/api/v1/models?output_modalities=all) were checked on 29 December 2026.
- The text estimator rejects known specialist-only services and specialist model IDs, even with custom parameter counts. For mixed services pass the actual `workload` on the generation record. Only `text` and `autoregressive_text` are supported when specified. A missing workload keeps the existing text assumption unless the service or model rules it out. Token counts and prices alone cannot establish the work per decision, image or audio minute.
- A reported `endpoint_region` can select a cloud region already documented for that service. Conflicts with a known endpoint tag or regional constraint stop the estimate. Unknown codes leave the existing lookup intact. Explicit scenario zones still take precedence. Broad routing boundaries and confidential hardware attestations cannot identify a facility. The Scaleway preset covers serverless text requests in Paris as documented on 30 December 2026. It assumes neither a particular chip nor measured energy per request.
- The [December host review](reports/OpenRouter%20provider%20data%20centre%20locations.md#december-30-review) distinguishes service identity, direct controls and observed execution. A country option can earn one disclosure point even when unpinned traffic runs worldwide. For the scorecard's disclosure scenario, `country_zones` represents that option. The estimator requires the caller to confirm it separately.
- The 14 US, seven EU and 22 global grids are samples. Even among our annual factors the US group omits DUK and AVA, the EU group omits Spain, Czechia and others, and the global group omits Thailand, the Middle East and some US grids. We keep their operating-capacity midpoint weights. For the global services in this review, `annual_span` also includes the annual dataset extremes in the grid interval. These are sensitivity scenarios. Neither the grid samples nor the combined log-RSS intervals are physical bounds.
- Claude Platform on AWS has an unknown facility midpoint of 1.25. We include the AWS fleet scenario (1.08, 1.14, 1.22) alongside the widened default (1.08, 1.25, 1.54). We calculate energy and emissions intervals for each before taking their outer limits. This keeps the lower tail when the midpoint moves. A supplied PUE overrides both scenarios.
- [`data/provider_zones.json`](./data/provider_zones.json) maps 87 providers to candidate grids and records confidence, facility efficiency, zone dates, on-site gas and contract claims. The [capacity notes](./research_notes/Operating%20capacity%20zone%20priors/capacity_priors_2026.md) explain the midpoint weights, including Microsoft’s FY25 metered electricity in Europe.
- [`data/annual_intensity.json`](./data/annual_intensity.json): annual grid averages for 54 zones harmonised to IPCC 2014 lifecycle basis (Ember 2024/2025, plus lifecycle-harmonised US EPA eGRID2023 Rev 2 (by region, or by balancing area for `US-TEN-TVA`, `US-NW-NEVP`, `US-NW-PACE` and `US-CAR-DUK`), ECCC NIR, and Australian DCCEEW NGA Factors 2025 for all seven state and territory grids).
- **Grouped GPU transfer.** The [nested validation](./reports/Model%20validation.md#grouped-transfer-across-model-families) withholds each publisher across datasets. Dense H100 sweeps determine weight and compute coefficients. Training rows determine hardware scales and the MoE routing coefficient with B200 as the MoE reference. Inner publisher holdouts set residual bands. Median multiplicative errors are 1.16× on 174 dense rows and 1.19× on 61 MoE rows. The seven MoE rows on unseen GPUs have a median error factor of 1.85×. Hardware and publisher differences overlap in these rows, so the comparison cannot isolate a hardware effect. The small number of groups limits coverage claims. These results apply to the refitted research model.
- [`reports/Model validation.md`](./reports/Model%20validation.md): offline empirical **accuracy** suite (distinct from Python-to-JS **fidelity** in [`tests/test_calculator_parity.py`](./tests/test_calculator_parity.py)): LOMO cross-validation for dense H100 models (`0.73x-1.23x`, log-SD `0.18`), MoE routing refits with fixed hardware multipliers (`1.02x`, log-SD `0.305`), Tier-3 MoE calibration checks (`14/14` band coverage with `kappa = 3.5`), GPQA/chat additive KV scaling (`1.00x`, log-SD `0.054`), Berget node-draw conservation, 2026 external benchmarks (Token-Energy Law, SIMPLE Table 7, Vellaisamy et al., speculative decoding), component shares against Google Aug 2025 (accelerator / host / idle / facility `52% / 31% / 9% / 8%` for a 70B model on GPUs, against Google's `58% / 25% / 10% / 8%` on TPUs, whose trays carry less host per chip), literature Wh+CO2e anchors, and variance attribution (reproducible via `python3 scripts/validate_model.py`; CI fails when `--check` finds the published report differs from a fresh run).
- [`reports/Wall validation.md`](./reports/Wall%20validation.md), [`reports/Serving validation.md`](./reports/Serving%20validation.md) and [`reports/Candidate validation.md`](./reports/Candidate%20validation.md): CI-verified offline validation reports checking default estimates against six power-limited 8-GPU AC wall runs (`tests/test_wall_validation.py`), extended to all 35 public MLPerf LLM power runs in [`reports/MLPerf power validation.md`](./reports/MLPerf%20power%20validation.md) and to a lightly loaded server in [`reports/Light load validation.md`](./reports/Light%20load%20validation.md), sequence-cap / concurrency effects (`tests/test_serving_validation.py`), and an experimental serving-aware candidate forecast (`tests/test_serving_candidate.py`).
- [`reports/GPU count validation.md`](./reports/GPU%20count%20validation.md): GPU energy per token for the same model split across more GPUs. It backs the optional `gpus` setting, which is off by default. Other ways of splitting a model, such as pipeline parallelism, are not modelled.
- [`scripts/validate_stepsplit.py`](./scripts/validate_stepsplit.py): external check of how a measured batch's GPU energy is split among its requests, against the exact Shapley split of StepSplit's H100 subset measurements (Qwen2.5-7B, 16 groups of 8, static and continuous batching). At batch 8 the dense formula needs about `21%` / `19%` of batch energy moved to match, against `28%` / `26%` for the input + 5 × output token rule; gated in [`tests/test_stepsplit.py`](./tests/test_stepsplit.py). It also measures [what skipping a request saves](reports/Shared%20batch%20check.md). A single-model stress test, not a calibration.
- [`scripts/replay_mooncake.py`](./scripts/replay_mooncake.py): replays Mooncake's real conversation and tool/agent traces offline to measure how much input a prefix cache could serve when staying with one provider versus switching each turn, across cache lifetimes (conversation: `37.3%` vs `27.6%` with no expiry, `10.5%` vs `7.5%` at 60 s); gated in [`tests/test_mooncake.py`](./tests/test_mooncake.py). Reuse available, not energy.
- [`scripts/stay_or_switch.py`](./scripts/stay_or_switch.py): runs the router's stay-or-switch decision with those reuse shares on the 97 (model, incumbent) pairs of the pinned snapshot. Charging a cold start on every request keeps 16 of 70 contested tool/agent sessions with a dirtier incumbent with no cache expiry, and 12 at a 10 s cache lifetime; with trace-measured reuse after a switch, none stay.
- The [routing audit](./reports/Router%20baseline%20audit.md) compares 97 endpoints from 5 December 2026. The router abstains for 17 of 17 models, three of which list only one host. Letting all energy error cancel between hosts would still give no pick, because their locations are too uncertain. It uses the larger log distance to either endpoint of a scenario range, scaled by 1.645. The 0.85 decision threshold has no measured success rate. A zero or missing bound cannot justify a log-scale decision. Different precisions, unsupported load, possible reversals across placement or moderate load, and reference power violations can veto a pick. Annual grid factors can include upstream emissions. The estimates describe attribution, without establishing marginal reductions. Run `python3 scripts/audit_router_baselines.py --verify` to reproduce the audit.
- [`reports/Minimum provider disclosure.md`](./reports/Minimum%20provider%20disclosure.md): estimator sensitivity analysis (information-hiding ablation across InferenceX and ML.ENERGY v3 deployments) measuring ranking accuracy, carbon regret, abstention precision, and asymmetric disclosure bias (`2026-12-05` `v0.3.0` snapshot, not auto-checked by CI; refresh offline via `GPT_OFFLINE=1 python3 scripts/disclosure_study.py --write-report`).
- [`reports/Performance vs CO2e Pareto.md`](./reports/Performance%20vs%20CO2e%20Pareto.md): zero-dollar SWE-bench Verified (`mini-SWE-agent`, `N = 500` shared tasks) Performance vs. CO2e Pareto frontier across 10 open-weight models and 5 closed anchors, with 95% paired bootstrap CIs, exact McNemar p-values, oracle 2-stage cascade upper bounds, noisy-verifier sensitivity, and a dedicated single-stream agent sensitivity panel (`agentic_single_stream` vs. batched API; `2026-12-07` source snapshot, checked by CI; refresh offline via `GPT_OFFLINE=1 python3 scripts/pareto_study.py --write-report` followed by `python3 scripts/sync_web_constants.py`).
- [`reports/Benchmark and estimator comparison.md`](./reports/Benchmark%20and%20estimator%20comparison.md): consistency checks against ML.ENERGY v3, MLPerf Power, InferenceX, Google Gemini (`0.24 Wh` energy), Epoch AI, OpenAI, TokenPowerBench, Mistral LCA, and `llm-carbon-index`.
- [`reports/Non-GPU accelerators.md`](./reports/Non-GPU%20accelerators.md): power, idle floor, and `J/token` analysis of Groq (LPU v1 / Groq 3 LPX), Cerebras (CS-3 / WSE-3), SambaNova (SN40L / SN50), and Tenstorrent (Wormhole / Blackhole Galaxy) against batched H100/B200 baselines, backing the Tier-5 non-GPU proxy bands.
- [`reports/Accuracy deep research.md`](./reports/Accuracy%20deep%20research.md): notes on provider infrastructure, post-H100 GPU fleets, long-context prefill/KV scaling, and marginal grid APIs.
- [`reports/OpenRouter provider data centre locations.md`](./reports/OpenRouter%20provider%20data%20centre%20locations.md): source notes for the 73 provider location mappings.
- [`LICENSE`](./LICENSE) & [`DATA_LICENSES.md`](./DATA_LICENSES.md): MIT code license and third-party dataset/AGPL boundary provenance.

`tests/test_calibration.py` warns if any reference JSON file is more than 180 days old. If you run an OpenRouter endpoint and want to correct its hardware, regions, PUE, or power source, open a [Provider Data Correction](https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml) issue.

## Limitations

### Boundary and exclusion gap table

Rather than burying exclusions in a footnote, the table below (backed by [`data/boundary_gaps.json`](./data/boundary_gaps.json)) turns what Gramly does not count into an actionable uncertainty budget: rough magnitude, direction of bias on headline gCO2e, and how to handle each item when it matters for your workload.

| What's not counted | Scope & status | Rough magnitude | Direction of bias | Why excluded & how to act on it |
| :--- | :--- | :--- | :--- | :--- |
| **Cooling water (WUE)** | System boundary · Excluded (defensible) | 0-1.8 L/kWh on-site WUE plus ~1-4 L/kWh power-plant cooling (~0.2-5 mL per short prompt; up to ~45 mL in Mistral's 400-token LCA) | **Not in CO2e** (separate impact) | Site-level WUE and evaporative vs. closed-loop cooling are rarely disclosed per endpoint; water is measured in litres, not gCO2e. Track water separately where site WUE is disclosed (see AI Inference Disclosure Index criterion `water_embodied`). |
| **Marginal grid intensity (MOER / SRMER)** | System boundary · Excluded by design | 0.5x to 2.5x average grid intensity (up to >5x in nuclear/hydro grids when gas sets the margin) | **Either (+/-)** | Gramly uses attributional average grid intensity (ISO 14064 Scope 2 location-based). Free global marginal APIs retired in 2025; short-run marginal signals are unreliable for standard customer routing. Treat figures as Scope 2 attribution, not avoided physical emissions; `router.py` reports attributed CO2e differences rather than "CO2e saved". |
| **Grid T&D losses** | System boundary · Excluded | +4% to +8% on operational electricity in OECD grids (EIA/IEA ~5% US, ~6-8% EU/AU; up to ~15% in emerging grids) | **Undercounts (-)** | Follows ISO/TS 14064-4 Scope 2 / Category 2 vs. Category 4.1 separation (`grid_factor["td_losses"] == "excluded"`). Multiply operational CO2e by ~1.05-1.08 if you need a full generation-to-plug ITU-T L.1801 or Scope 3 Cat 3 boundary. |
| **Network transmission (WAN / ISP)** | System boundary · Excluded | <1% for text API calls (~0.01-0.06 kWh/GB; 10 KB JSON is <0.001 Wh); ~1-5% for multi-MB image or video uploads | **Undercounts (-)** | Not metered per API call and negligible for text prompts and coding-agent transcripts. Safe to ignore for text and coding agents; estimate separately only for high-bitrate video or large-file pipelines. |
| **End-user devices (laptop, monitor, phone)** | System boundary · Excluded | 10-60 W active draw (0.03-0.5 Wh per 10-30 s turn), comparable to a small-model cloud call though shared across open apps | **Undercounts (-)** | Outside the cloud provider boundary and highly dependent on user hardware, screen brightness and local grid. Meter local client draw separately with CodeCarbon or `powermetrics` if reporting full end-to-end user footprints. |
| **Hardware end-of-life (EoL)** | System boundary · Excluded | +/-1% to 4% of embodied hardware emissions (<0.5% of total operational + embodied CO2e) | **Either (+/-)** | NVIDIA ISO 14067 PCFs and OCP server boundaries are cradle-to-gate; Google's TPU cradle-to-grave LCA (`arXiv:2502.01671`) notes EoL is small (up to 4% recycling credit not claimed). Negligible relative to operational energy and server manufacturing uncertainty. |
| **Model training amortisation** | System boundary · Separate opt-in line | +2% to +150% of inference CO2e depending on lifetime tokens (~4 mg mid, 0.7-73 mg/1k tok for `gpt-oss-120b` vs ~46 mg inference) | **Undercounts (-)** vs cradle-to-grave | Kept off the headline per ITU-T L.1801 and SCI for AI Consumer boundary; lifetime token denominators are unpublished. Pass `--training` (or open "Model training" in the calculator) for open models in `data/training.json`. |
| **Embeddings & rerankers** | Practical workload · Excluded | <1% to 5% of a typical coding/RAG session (small 0.1-7B encoder models run prefill-only at high batch); higher for bulk indexing | **Undercounts (-)** | Agent transcripts and `MODELS` cover generative chat/completion models, not standalone embedding endpoints. For million-document RAG indexing, estimate embedding passes separately as prefill-only tokens on a small dense model. |
| **Fine-tuning, LoRA & post-training** | Practical workload · Excluded | 0% for base API users; +10% to >10x inference CO2e for bespoke SFT/RLHF/LoRA jobs amortised over small traffic | **Undercounts (-)** | Custom training and post-training jobs do not appear in inference API logs. Meter fine-tuning GPU-hours directly on your cluster (e.g. CodeCarbon or DCGM) and report on a separate training line. |
| **Batch-API discounts & off-peak concurrency** | Practical workload · Not auto-detected | 0.2x to 0.5x of default interactive per-token energy (2-5x lower energy at high concurrency with no interactive idle headroom) | **Overcounts (+)** | Default estimates assume interactive single-node concurrency (`B=16-256`, mid `B=64`); 24-hour Batch APIs pack far larger batches. Pass `--batch 256` or `--regime large_ep` when estimating asynchronous Batch API jobs. |
| **Multimodal tokens (images, video, audio)** | Practical workload · Text-token proxy only | 1.1x to 5.2x text J/token for image inputs and 1.3x to 15.0x for video inputs (ML.ENERGY v3 multimodal, `arXiv:2601.22076v2`); diffusion generation excluded | **Undercounts (-)** | Vision/audio encoder compute and multimodal attention overhead are not modelled separately; all prompt tokens use text-token laws. Treat vision-heavy or video-heavy session totals as lower bounds; do not use text estimators for image or video generation. |
| **Tool-use & agentic execution overhead** | Practical workload · Excluded | +5% to +100%+ of LLM electricity for build/test/CI-heavy coding agents running local builds or cloud sandboxes (tool-output tokens alone are ~3-6% of LLM cost, `arXiv:2607.12161v5`) | **Undercounts (-)** | Only LLM API tokens are counted; Docker sandboxes, test runners, web search and local compilation triggered by tool calls are outside API logs. Account for CI runners, cloud sandboxes and local build CPU time separately when auditing autonomous agents. |
| **Retries, failed attempts & truncation** | Practical workload · Partially missed | +5% to +50%+ per completed task (thinking-mode cap truncation rises 3% to 17% in `arXiv:2610.14389`; aggressive tool truncation raised cost +6.8% in `arXiv:2607.12161v5`) | **Undercounts (-)** | Unlogged HTTP 429/5xx retries, aborted streams, abandoned sessions and truncation re-queries are missed; default counterfactuals assume equal task completion. Use `report.py --retry-rate` and `--output-multiplier` for sensitivity, and compare emissions per completed task rather than per call. |

### Model and data caveats

- **Provider locations:** OpenRouter names the provider, not the facility. Unpinned providers (OpenAI, Anthropic, Google AI Studio, untagged Mistral/Fireworks, brokers, and decentralised pools) produce wide ranges. Macro pools (`@US`, `@EU`, `@GLOBAL`) and `Azure` EU weight the central midpoint by open operating-capacity / metered-electricity priors (`group_weights` / `zone_weights`) while keeping `[min, max]` over all candidate zones.
- **Non-GPU accelerators:** Groq, Cerebras, SambaNova, and Tenstorrent lack audited MLPerf Power or InferenceX batched `J/tok` curves and use vendor-specific evidenced H100 proxy bands (`0.8-10x` Groq, `0.9-8x` Cerebras, `0.6-5x` SambaNova, `1.2-3.8x` Tenstorrent; see [`reports/Non-GPU accelerators.md`](./reports/Non-GPU%20accelerators.md)).
- **Unobserved serving batch and large-EP production fleets:** Production per-replica batch sizes and live expert-routing skew are not disclosed by API providers. Default estimates model single-node serving (`B = 16-256`, middle `B = 64`), which sits ~3-7x above disaggregated large-EP frontier fleets such as DeepSeek's Day-6 EP144 disclosure (`~1.0-1.7 Wh` for 2k/4k R1). For models with InferenceX readings, the middle estimate uses the median reading at 64 requests at once, interpolated between the nearest loads where a sweep skips 64. Until January 2027 it used the median over all loads tested, which read about 1.7 times higher. The range still covers the whole sweep, because we do not know how busy a provider is. Some of those runs also use speculative decoding. Pass `serving_regime="large_ep"` (CLI `--regime large_ep`) to evaluate a `B = 4096` (`1024-16384`) disaggregated fleet regime.
- **MoE calibration agreement:** Joint calibration (`KAPPA_MOE_GPU = 3.5`, band `0.70-1.45x`) and removing the unmeasured FP4-on-Hopper cliff give `14/14` band coverage across five ML.ENERGY MoEs absent from InferenceX with InferenceX `p50` partial-refit `log-SD = 0.305` at fixed hardware multipliers (see [`reports/Model validation.md`](./reports/Model%20validation.md)), though metered provider telemetry remains the only way to narrow production MoE bands further.
- **Grid accounting scope and lag:** ENTSO-E, EIA and Open Electricity report production-based local generation (EIA lags by ~15-18 hours; Open Electricity ignores interstate flows, which matters for SA and TAS), while Electricity Maps and UK NESO are consumption-based (including imports). Annual fallbacks in `data/annual_intensity.json` are harmonised to a single lifecycle basis (converting direct-only eGRID, NIR, and NGA values with documented fuel-mix uplifts), and `grid.py` passes `emissionFactorType` to Electricity Maps and converts UK NESO operational values when `basis="lifecycle"` (`1.22 × value + 17.5`, fitted to NESO's own 2025 generation mix). US hourly readings use one factor per fuel, corrected for each balancing area with EPA's measured 2023 emissions (`EIA_FOSSIL_SCALE`).

## Standards alignment

No standard yet defines how to calculate grams CO2e per token of LLM inference, so nothing plays the role IEC TS 63019 plays for PV. These standards each cover one part of the calculation, and this section states how far the estimate follows each one. Background: [`reports/AI inference carbon standards.md`](./reports/AI%20inference%20carbon%20standards.md).

**Software Carbon Intensity (ISO/IEC 21031:2024; GSF SCI for AI, Consumer boundary).** The physical estimate is *SCI-aligned*. It is **not a conformant SCI score**, for two reasons. SCI is a consequential method and requires the location-based *marginal* emission rate (ISO/IEC 21031, 6.2.3); this estimate uses the grid *average*, as ISO 14064 location-based accounting does (ISO/TS 14064-4, 6.5.2.1.3). And SCI's boundary must include everything that contributes significantly, its list naming training, storage, networking and end-user devices (clause 7); this estimate excludes those. Modelled energy is not itself a gap: SCI allows modelled data where real-world data is unavailable (Introduction; 9.3). The result is attributional: a share of average grid emissions, not the effect of one extra request.

| SCI term | In this project |
|---|---|
| **E** energy | GPU energy (`estimate_it_energy()`, `energy()`) × whole-server overhead: a host base of 150 W per GPU plus 1.35 × GPU power (`SERVER_BASE_W_PER_GPU_BAND`, `SERVER_GPU_SLOPE_BAND`), which on measured GPU energy is a ratio of 1.60 for an H100 at batched load (band 1.35–1.86, `it_to_gpu_band()`; 1.52 for B200; Google TPUs keep their measured 1.43) × idle and reserved capacity `IDLE_OVERHEAD_MID` (1.11; SCI counts provisioned, not only busy, hardware) × facility PUE (`provider_pue_band()`) |
| **I** intensity | Location-based, average, lifecycle grid intensity (`grid.intensity()`), blended with reported on-site gas (`blend_zone_intensity()`) |
| **M** embodied | NVIDIA ISO 14067 GPU footprints (`GPU_EMBODIED_KG`) times 1.25–1.40 for racks, networking and building (`INFRA_EMBODIED_UPLIFT_BAND`), plus host chassis (`SERVER_EMBODIED_KG`), amortised over 4–6 years by generation time (`embodied_g`) |
| **R** functional unit | Per request, per output token (`g_per_out_token_*`), per million input and output tokens (`g_per_mtok`), and per task. Per-token and per-MTok figures are the per-request result divided by token counts, which is the unit conversion SCI asks to be disclosed (6.4) |

As SCI requires, PPAs, renewable certificates and offsets never enter the estimate; they appear only in the separate provider-contracts view.

**ITU-T L.1801 (02/2026), identical to ETSI ES 204 135.** The estimate claims *partial compliance*. Compliance statement:

- *Functional unit:* one request (prompt tokens, cached prompt tokens, generated tokens including reasoning), also reported per output token and per task.
- *System boundary:* use stage (inference electricity, host, idle capacity, facility overhead) plus cradle-to-gate manufacturing of GPUs, servers, racks, networking and the building.
- *Allocation:* each request's grams are split across prompt, cached prompt, visible output and reasoning tokens in proportion to modelled energy (`token_split_g`): prefill to prompt tokens, cache reads to cached tokens, decode to generated tokens, divided between output and reasoning by token count. The same split gives grams per million input and output tokens (`g_per_mtok`), the unit company AI-use reports use. On the ML.ENERGY dense tier some prompt work is folded into decode, so there the split leans toward output.
- *Data:* secondary and modelled data (ML.ENERGY, InferenceX and MLPerf measurements; provider-published PUE; public grid data), listed in [Data and reports](#data-and-reports). No operator-measured kWh.
- *Answer time:* the calculator assumes 40 tokens a second until you move the slider. Without a speed, the Python tools use the model's predicted time. Electricity is the same, but manufacturing emissions can differ. On very large models the Python figure can be 13 times higher, which matters most on clean grids.
- *Precision nobody states:* we use the maker's own format if it released one below 16-bit. Otherwise we assume 8-bit for the open models we list above 10 billion parameters, and 16-bit for smaller ones. On 2 January 2027, 639 OpenRouter endpoints stated a precision for an open model: 51% said 8-bit, 40% 4-bit and 9% 16-bit or more. Most models of 10 billion or smaller are still served in 16-bit. The high bound allows for 16-bit. Closed models stay at 16-bit, because nobody publishes theirs. These are hosts' own statements, counted once per endpoint whatever its traffic ([counts](./data/served_precision.json)).
- *Stated precision:* if you state a precision that no run of that model matches, we switch from a reading to the formula. The formula can come out lower, so stating a higher precision can lower the estimate. For Kimi K2.5 on a B200, 1,500 tokens in and 500 out fall from 1.17 Wh at 4-bit to 0.63 Wh at 8-bit. That drop comes from changing method. It does not mean 8-bit uses less.
- *Emission factors:* location-based average lifecycle factors (attributional). Each footprint records the basis, source and year of the factors it used (`grid_factor`); full lists are in [Grid backends](#grid-backends-tried-in-order) and `data/annual_intensity.json`.
- *Data quality:* each input is scored from 1 (measured for this case) to 5 (rough default) in `data_quality`: energy (by tier), grid (live or annual, location known or not), PUE, hardware, model size and embodied. The scores are judgements, loosely after the ecoinvent pedigree matrix, and do not change the range.
- *Uncertainty and sensitivity:* low/mid/high bands combine independent factor ranges in log space. Across five in-sample GPU groups, GPU energy ranges contained 64–94% of measurements (`RANGE_COVERAGE`). That counts chat runs with a limit of 16 to 256 requests at once. With every task and limit included, it falls to about 52–73% for the ML.ENERGY groups. The weakest is mixture-of-experts models on H100 GPUs (34 of 53), where most misses are too high. On GPU readings we did not fit, they contained 64% (`OUTSIDE_RANGE_COVERAGE`, [range check](./reports/Range%20check.md)). These checks compare raw GPU measurements with prefill plus decode before host conversion. The separate server check compares IT predictions with measured AC watts divided by output tokens per second. One of 21 busy chat runs across six systems fell inside the default bands, and estimates before fleet idle averaged 3.8 times the measured energy, weighting each system equally (95% interval 2.4 to 6.0). On one lightly loaded server they were about 60 times too low over a month (439 of 645 hours had no requests; about 20 times in active hours). Matched facility measurements are unavailable. The dense compute term uses a fixed coefficient across precisions, which can overstate energy on highly optimized systems. See [`reports/Model validation.md`](./reports/Model%20validation.md) §5 (coverage) and §6 (component shares and sensitivity).
- *Justified exceptions:*
  - The default models energy. An allocated GPU reading cannot by itself establish whole-server electricity.
  - Factors are location-based rather than market-based. A user holds no certificates for their own load, and under the GHG Protocol a provider's certificates count only for the provider.
  - Training is reported separately and never added to the score, as SCI for AI (Consumer boundary) and ITU-T L.1801 require. `Footprint.training` (CLI `--training`, calculator "Model training") gives T / N × request tokens. T is the maker's final-run, location-based training tCO2e, disclosed (Meta) or derived from published GPU-hours (OpenAI gpt-oss, DeepSeek V3/R1). The mid bound multiplies it by 3 and the high by 7 for experiments and failed runs, and adds training hardware at 0.013 kg per GPU-hour. N is an assumed lifetime of 10^14–10^15 tokens (10^13–10^15 for niche models), because no lab publishes it. The line is the same for every host of a model. Closed models and open models without a published figure get none. For gpt-oss-120b it is about 4 mg per 1,000 tokens (band 0.7–73 mg), against about 46 mg for inference. See [`reports/Amortised model training per token.md`](./reports/Amortised%20model%20training%20per%20token.md).
  - Not included: end-of-life, network transmission, end-user devices, cooling water, and grid transmission and distribution losses (`grid_factor["td_losses"] == "excluded"`).

**Data-centre and electricity accounting.**
- GPU-only benchmark conversions use the hardware family's rack profile. Whole-node readings already include the host. The endpoint label derives IT Wh by dividing meter Wh by PUE. A user-supplied PUE leaves the metering category unknown.
- Component shares are illustrative. For a single server, Gramly removes the external switch share and scales the remaining IT shares to the server input. Only the distributed `large_ep` scenario allocates energy to cluster switches. The interactive tour shows reference facilities and their own PUE values.
- PUE uses ISO/IEC 30134-2's definition, total facility energy over IT energy for a continuous 12 months (5.1, 6.1.3). Provider figures are used as published; most do not state the measurement category or period that 30134-2 requires in a report (8.1.1). Where a provider publishes nothing, the class-default band (`pue_source` `class:…` or `default_band`) is an estimated PUE, not a 30134-2 PUE.
- One annual PUE hides real variation. A research site in Trieste [measured 1.25 to 1.60](https://arxiv.org/abs/2611.22160) during one test campaign, moving with outdoor temperature. Our default band for an undisclosed site is 1.10 to 1.54, so it does not reach the top of that range.
- PUE cannot rank air against liquid cooling. Fans inside a server count as IT energy, while the pumps for liquid cooling count as overhead. In [one modelled case](https://augustning.com/assets/papers/server-power-measurement-hotinfra-2026.pdf) based on measured CPU servers, liquid cooling cut total power from 497 to 485 W per server, yet PUE rose from 1.28 to 1.37. Compare server energy times PUE, not PUE alone.
- GPU power is not server power, and no single multiplier links them. We add a fixed base to a slope. On paired readings, one multiplier was typically within 1.07 times on busy eight-GPU servers and off by 1.63 times on quiet hours. See [the comparison](reports/Light%20load%20validation.md#when-one-fixed-multiplier-fails).
- IT energy here is modelled at the server, which is the PUE category 3 measurement point (30134-2 Table 1). Providers' published PUEs are usually category 1 or 2, measured at the UPS or distribution output, so multiplying the two leaves out the distribution losses between those points and the servers: a small undercount, typically a few percent, not corrected.
- PUE × grid intensity is comparable to a category 2 CUE (CO2e; ISO/IEC 30134-8, 6.2.2.3), but it is not a CUE: CUE is an annual, metered facility figure (6.2.1), while this is modelled per request.
- The headline is location-based in the sense of the GHG Protocol Scope 2 Guidance (2015). The contracts view shows the provider's market-based claim beside it, never subtracted.
- Lifecycle factors include upstream fuel emissions. In GHG Protocol terms these belong in Scope 3 Category 3 rather than Scope 2. `grid.py` also supports `basis="direct"`.
- For a company buying inference, the whole figure is an indirect emission from a service it uses: Scope 3 Category 1 under the GHG Protocol, Category 4 under ISO 14064-1 (ISO/TS 14064-4, 5.2.3.4; subcategory 4.5, other services). For the provider's own inventory, ISO/TS 14064-4 keeps upstream fuel and grid-loss emissions out of Category 2 and reports them separately in subcategory 4.1 (5.2.3.2.2).
- Clause references are to ISO/IEC 21031:2024, ISO/IEC 30134-2:2026, ISO/IEC 30134-8:2022, ISO/TS 14064-4:2025 and ISO/IEC TR 20226:2025, checked against the full texts on 9 Dec 2026. TR 20226 is informative; it treats physical energy supply as the most accurate basis for AI emissions (6.2.3) and asks that estimates say where they are estimates (6.6.3), both of which this method does.

**Claims not made:** a conformant SCI score, a CUE or a 30134-2 PUE, full L.1801 compliance, ISO 14067 conformance, or any certification.

## Public data refreshes

- Run `python3 scripts/refresh_openrouter_volumes.py --days 30` with `OPENROUTER_API_KEY` to write an attributed token-volume summary. Add `--dry-run` to print it.
- Run `python3 scripts/refresh_model_usage.py --update` with the same key to slide the 30-day usage window behind the maker scores, then `python3 scripts/regenerate.py`. It also lists popular and new models we have not graded. A weekly GitHub Actions workflow does both and opens an issue with a link to the pull request.
- Run `python3 scripts/refresh_epoch_priors.py` to build the fleet-vintage prior from Epoch's public CSVs. The campus export lists addresses. Supply verified coordinates before using it for a spatial check.
- Run `python3 scripts/check_eia860_btm.py --eia generators.csv --sites campuses.json --json` to find nearby generators. Join the EIA generator export to the plant coordinates by plant ID first. A nearby generator is a candidate for follow-up on behind-the-meter supply.

## How to cite

Machine-readable citation metadata lives in [`CITATION.cff`](./CITATION.cff) (CFF 1.2.0), which powers GitHub's **Cite this repository** sidebar and is updated alongside `token_carbon.__version__` by `scripts/release.py --write`.

Plain-text citation:

> Rougieux, F. (2026). *Gramly (grams-per-token)* (Version 0.14.0) [Computer software]. https://github.com/fiacrerougieux/gramly

BibTeX:

```bibtex
@software{rougieux_gramly_2026,
  author  = {Rougieux, Fiacre},
  title   = {Gramly (grams-per-token)},
  version = {0.14.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/fiacrerougieux/gramly}
}
```

When quoting numerical outputs or validation tables, record the release tag (for example `v0.6.0`) together with the provenance digest emitted by `provenance.record()` (or `reports/Router baseline audit.manifest.json`), because model energy tiers, grid annual averages and provider disclosures evolve across releases. For archival DOIs, connect the GitHub repository to Zenodo: Zenodo reads `CITATION.cff` natively on each published GitHub Release without a separate `.zenodo.json` file.

## References

- Dense & MoE empirical sweeps: Chung, J.-W. et al. (2025), *The ML.ENERGY Benchmark*, NeurIPS 2025 D&B (`arXiv:2505.06371`, Apache-2.0) and `arXiv:2601.22076`.
- Frontier MoE & TDP sweeps: SemiAnalysis InferenceX (`inferencex.semianalysis.com`, Apache-2.0).
- Audited node wall power: MLCommons MLPerf Inference Power v5.0 & v5.1 (Apache-2.0).
- Tier-5 fallback decode curve: Rincé, S. & Banse, A. (2025), *EcoLogits: Evaluating the Environmental Impacts of Generative AI*, JOSS 10(111), 7471.
- Long-context & routing scaling. The prefill crossover comes from the Mistral-Small fit in Krupp et al. The expert-coverage curve is a repository fit to Lee et al.'s Qwen3-30B-A3B ShareGPT data. [Krupp et al.](https://arxiv.org/abs/2610.39621) · [Lee et al.](https://arxiv.org/abs/2510.08055) · [TokenPowerBench](https://arxiv.org/abs/2512.03024) · [Token-Energy Law](https://arxiv.org/abs/2610.28576)
- Zone codes and fuel emission factors: `electricitymaps-contrib`.
