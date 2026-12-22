# Which Gramly recommendations survive replay?

22 December 2026

**Keep production defaults unchanged.** The strongest reason is the loss of accuracy when deployment information disappears. The next measurement should capture actual batch occupancy, GPU energy and AC power on the same requests. A fitted residual cannot substitute for those channels.

The [replay and comparison tables](../../reports/Architecture%20masking.md) cover the six Gemini drafts in the [report index](../../reports/README.md). All 103 inventory entries were checked for JSON/CSV agreement, unique IDs within each memo and valid overlap references. They point to 81 distinct URL strings. Repeated sources and common underlying measurements limit independence. The primary-source checks below cover selected consequential claims. Other citations, licensing statements and claims of exhaustive coverage remain unverified. No upstream dataset was added.

## 1. Proprietary inference energy

**Supported at fleet level.** [OpenAI, Table 1, page 11](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf) reports 0.33 Wh median and 2.9 Wh mean per query for July 2026. Its abstract specifies 0.1% query sampling. [Google's Gemini study](https://arxiv.org/abs/2508.15734) reports 0.24 Wh for the median text prompt, including host, idle and facility energy. Neither quantity provides a labelled GPU joules/token target for a specific hidden checkpoint. Keep them outside regression fitting. The [Token-Energy Law paper](https://arxiv.org/abs/2610.28576) exists, but the MOD-05 inventory value is absent. Do not infer a number from the title.

**Replacement deferred.** The explicit size sweep already suppresses the additional unlisted-model widening in [token_carbon.py](../../token_carbon.py). The claim of a known 3–5× bias for named closed models lacks paired meter evidence here. On the separate open-weight proxy experiment, exact sizes help, and GPU count conveys much of the information remaining after size masking. Removing count raises median error from 1.37× to 2.44× and the geometric interval width from 4.90× to 24.18×. Even that test knows accelerator, batch and precision. Do not present these bands as closed-API coverage.

The 299 rows come from four publisher groups. A small difference between the two best regressions cannot establish general superiority. Record predictions before acquiring any new provider measurements. Evaluate on new publishers and deployment regimes with no tuning after release of targets.

## 2. Server and facility electricity

**Arithmetic reproduced, cause unresolved.** The [six measurements](../../reports/Wall%20measurements.json) identify [MLPerf v4.0](https://github.com/mlcommons/inference_results_v4.0) and [v4.1](https://github.com/mlcommons/inference_results_v4.1) runs. They are a subset of the broader server research. Do not count them again as independent replications. The direct URL in WALL-01 alone only points to v4.1.

The default ratio of 4.414× falls to about 2.62× at the configured batch limits. Dividing again by the modelled node-power ratio leaves 2.181×. Neither change measures a causal effect. A cap constrains draw and may change throughput too. The nominal midpoint floor alone exceeds measured AC energy on every run under the wall protocol. Test the compute term, engine and precision together. The capped AC/GPU lower bound cannot establish a universal host ratio or rule out a boundary error.

Use the [server pilot](../../studies/server_meter/README.md) to compare cap on/off and BF16/FP8 at matched batch and workload, then vary engine with precision fixed. Synchronise outlet power, per-device counters, completed output, prompt lengths, prefill time and realised occupancy. [TokenPowerBench](https://arxiv.org/abs/2512.03024) and the [MIT AI Systems Dataset](https://arxiv.org/abs/2612.12118) are instrumentation leads. Check channel alignment and task attribution before treating either as held-out AC evidence.

## 3. Hardware and precision

**Interaction supported, multiplier unresolved.** Five batch-64 sparse pairs span both sides of parity. The two BF16 ratios exceed one and the three MXFP4 ratios are below one. Architectures also change across these groups. This does not isolate precision. The draft's 101-row B200 comparison has a different denominator from the [current 51-row dense check](../../reports/Model%20validation.md) restricted to batch 16–256. Keep the studies separate. The current grouped InferenceX filter already excludes TDP-only estimates.

The [ML.ENERGY benchmark](https://arxiv.org/abs/2505.06371) provides measurement context. The local snapshot, pinned by hash, determines the actual rows. Withhold entire publishers before fitting interactions between log batch, device and precision. Require lower error on unfamiliar hardware as well as lower paired regret. Only seven sparse observations currently test unseen GPUs and none of the dense observations does.

## 4. Routing and portfolio uncertainty

**Costs reproduced approximately.** The [router replay](../../reports/Router%20baseline%20audit.md) and the new independent aggregation agree on 15 of 17 models below threshold. Unrounded price and carbon differences give about $52,211 and $14,004 per attributed tonne for Gemma 12B and Mistral Nemo. These compare attributed midpoints. Actual avoided emissions are unknown.

The claim of 16 abstentions under a different simulation cannot establish calibration. The original draws and actual winners are missing. [A multi-region study, Table 1](https://arxiv.org/pdf/2608.06188#page=5) reports about a 32× H100 energy contrast over its concurrency sweep. Its marginal grid signals and measured concurrency differ from this snapshot's annual allocation. Run joint simulations as sensitivity analysis with shared factors, explicit region weights and reproducible seeds. Score against paired meter readings before interpreting a threshold as a probability. Preserve the current reference portfolio total.

## 5. Task completion and rebound

**Trajectory costs reproduced, universal retry correction rejected.** The paired replay uses the repository's frozen sample associated with the [SWE-bench leaderboard](https://github.com/SWE-bench/swe-bench.github.io). Charging both attempts when Sonnet fails yields 23,546 output tokens per resolution versus 12,516 for Opus alone. A paired replay assumes the second attempt retains its recorded outcome. A real escalation may change both context and outcome. Token counts do not measure electricity or behavioural rebound.

For success fraction q greater than zero, let S and F be the mean costs of successful and failed attempts. The all-attempt mean A equals qS + (1−q)F. Total cost per observed success is exactly A/q = S + (1−q)F/q. Adding a failure premium to A/q counts failures twice. [advisor.py](../../advisor.py) uses a single-request proxy and a quality floor of 0.05. Its numerator is neither a measured A nor a measured S. Keep its score separate from observed task totals. Handle zero successes explicitly in future task reporting.

[CarbonRouter, Figure 2(b)](https://arxiv.org/pdf/2610.35230#page=3) reports median cache-miss increases of 126%, 231% and 632% in three history-length bins. These are conditional on its workloads. Compare lost cache reuse and future turns saved before recommending compaction. The [budget guidance study](https://arxiv.org/abs/2506.13752) motivates a controlled quality experiment. Neither source measures user demand after efficiency improvements.

## 6. Data centre power hierarchy

**Scenario agreement only.** The 37.7% and 48.1% silicon shares match [the existing archetypes](../../data/dc_power_hierarchy.json). The memo and catalogue describe the same assumptions. Agreement does not validate the fractions. Preserve the documented meter boundaries, especially where rack conversion and cooling sit. A utility reading already includes facility overhead. A GPU counter does not. Require simultaneous calibrated channels before revising the layer shares.

## Reproduction and decisions

Run from the repository root.

```sh
python3 scripts/no_network.py -- python3 scripts/architecture_study.py --check
python3 scripts/no_network.py -- python3 scripts/architecture_study.py --json
python3 scripts/no_network.py -- python3 -m unittest tests.test_architecture_study
```

The [frozen file](architecture-v1.json) contains the baseline implementation hashes for provenance. Its input hashes and ordered publisher lists constrain comparisons. The implementation may change for a candidate. Inspect grouped deltas, fold fits, seen and unseen hardware, coverage, width, decision errors and regret together. The masking regressions use a different sample from grouped validation. Compare them only within their own table. The secondary routing and trajectory replays use the repository snapshots in the current checkout. Preserve v1 and allocate a new version before changing the benchmark definition.

The highest-priority follow-up is a matched server experiment plus a held-out batch-by-hardware model. Keep closed-model replacement, calibrated routing probabilities and causal rebound claims pending independent evidence.
