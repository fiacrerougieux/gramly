# Check an inference pilot against server electricity

This check complements the [serving experiment](../../reports/Serving%20experiment.md). **All example readings are synthetic.** The files illustrate what we can calculate from an existing export. An operator can provide their original export format.

To compare your own server with our estimate and share the result, start with [Share a meter reading](SHARE_A_READING.md).

**Only have an afternoon?** Use the [short test](SHORT_TEST.md). It takes three readings and its predictions are already frozen.

To compare a supplier's energy claim with a reading, see the [sample check](SAMPLE_CHECK.md) and [what energy per token means](ENERGY_PER_TOKEN.md). Copy the fields of `SAMPLE_CLAIM` in [check_number.py](check_number.py) into a JSON file, then run `python3 -m studies.server_meter.check_number RUN_FOLDER CLAIM.json` from the repository root.

## Smallest useful trial

Pick one dedicated node with both AC feeds metered. Measure a complete interval from before the first arrival until every attempt has ended. Retain loaded idle time, failed attempts and retries in the total energy. Confirm identical UTC clocks with visible load transitions on both logs. Run one workload with natural pauses, then with a backlog. Repeat in random order, holding the model, tokenizer, hardware, power caps, cache policy, input lengths and target output lengths fixed.

For each run prepare a private directory outside the repository with the same fields as [the example](synthetic/).

- **run.json** tracks the measurement window, complete list of independent AC feeds and independent attempt count from the serving system. Only confirm clock alignment and isolation after manual checks. Set synthetic to false for actual records. Keep the original data intact.
- **meter.csv** has cumulative AC watt-hours for each feed. This simple check requires actual readings at both endpoints. Do not add a total channel to its components. A separate site meter, GPU counters, solar generation or battery flows would need separate accounting.
- **attempts.csv** describes each attempt at an independent inference task. A retry retains its task ID with a new attempt ID. Define success before measuring. Enter prompt counts inclusive of cached tokens. Count newly generated output once per successful task. For multi-call agents, first resolve internal calls and retries against the agreed task definition. No prompt or response text is required.

Run with Python 3.11 or later from this directory.

```sh
(cd ../.. && python3 scripts/no_network.py -- python3 -m unittest tests.test_server_meter -v)
python3 reconcile.py synthetic
```

The expected result is 30 Wh across both feeds over 60 seconds, including a timeout. The two successful tasks deliver 3,000 output tokens, giving 15 Wh per success and 36 AC J per delivered output token. If every attempt fails, the energy remains in the report and ratios without a denominator are null. This example tests arithmetic only.

## What this can validate

The script checks recorded endpoints, feed coverage, cumulative counter monotonicity, attempt counts, timestamps, duplicate attempts and success accounting. It reports the largest meter interval. It cannot prove calibration, clock synchrony, channel wiring, missing events, absence of counter resets between samples or task quality. Verify those independently. Reject contaminated windows or report them separately. The estimate includes idle energy within the chosen window. Report latency and failures alongside it.

For attribution, request cumulative GPU joules, loaded-idle measurements and active decoder counts per engine step separately. Compare GPU energy with server AC over the same interval. Estimate the non-GPU residual only after validating alignment and meter boundaries. Record execution region, facility PUE and site supply mix separately. A single pilot can test this setup but cannot establish a general correction across hardware or providers.

## Phase 3 controlled pilot

The [experiment protocol](../../reports/Serving%20experiment.md) defines the wider study. This offline tool covers the fixed-length pilot on one dedicated, single-engine node. It generates replay schedules and analyses exports. The operator's load generator, engine step logger and AC meters must supply actual observations. No hardware results are bundled.

### Freeze the design

Start from [example.json](example.json). Its hashes are placeholders and its rates are illustrative. The example crosses caps 16, 32 and 64 with a backlog and fixed rates of 1 and 4 requests/s. Each of five independently shuffled blocks contains all nine cells. Every task has 512 uncached input and 256 generated tokens. Spread blocks across at least two days.

**Every scored window lasts at least 15 minutes.** The earlier design sent 256 tasks per run. At 1,500 output tokens/s that takes about 44 seconds, or one or two readings from a meter that updates every 30 seconds. Arrivals now continue for `arrival_s` seconds, 960 in the example. All traces take tasks in order from the same workload, so a faster trace uses more of them.

The backlog trace fills every slot at the start, then sends `backlog_rps` requests/s. Set that rate above what the server can finish at the largest cap. Analysis stops if the queue runs dry while tasks are still arriving. With the example rates, a server finishing 2.5 requests/s needs about 50 minutes to clear the backlog, so allow several hours per block.

### Commission first

Run one nine-cell block with `"stage": "commissioning"` and no forecasts. Use it to check feeds, clocks, window lengths, rates and the backlog. **These nine runs never count towards the 45**, whether or not they change the protocol. Their analysis reports `constant_W`, the mean server power across the runs. Record loaded idle power separately for `idle_W`.

Then write a new config with `"stage": "scored"`, the SHA-256 of the commissioning results in `commissioning_sha256`, and the forecasts below. The planner refuses a real scored plan without them.

For real collection, copy the example outside Git, set synthetic to false and replace both hashes. Hash the exact ordered workload and a separate fixed setup manifest with SHA-256. Record checkpoint, tokenizer, precision, engine revision, host, GPU layout, clocks, power caps, cache and retry policies, meter channels, resolution, uncertainty and clock checks in that manifest. Exclude the two experimental factors from the fixed setup. Keep source files, meter data and any private hashes outside Git.

From the checkout root, with a private directory in PILOT, run

```sh
python3 -m studies.server_meter.pilot plan "$PILOT/config.json" > "$PILOT/plan.json"
shasum -a 256 "$PILOT/plan.json"
```

Archive the printed digest independently before collecting results. The plan includes code hashes. Preserve the original Python environment and checkout. For a second system, use a separate plan with identical task order, factors and seed.

### Collect one directory per run

Follow the plan's runs array in order. Warm up before each scored window. Start with an empty queue. Submit zero-based task i at offset i in the selected offsets_us array, in microseconds from the start meter endpoint. Use open-loop dispatch independent of completions. Never delay arrivals to enforce the cap on the client. The cap controls active sequences on the server. Drain all attempts before closing the window. Record idle checks outside the scored runs.

Under "$PILOT/exports" create run-0001, run-0002 and so on. Use the [basic meter files](synthetic/) with these additions.

- In run.json include the complete corresponding plan row, both configuration hashes and expected_decode_steps from an independent engine counter. Supply the actual settings and workload hashes from the run. Use consistent feed IDs throughout.
- In attempts.csv use task IDs from 0, one per offset in the trace. Add first_token_utc and last_token_utc for successes. Arrival means server ingress. Only the earliest attempt per task must match the trace within tolerance_ms. Failed attempts and retries still consume energy.
- Add steps.csv with header `run_id,step,utc,active`. Record one row per decode step in order from step 1, counting active sequences once across all ranks. Exclude idle and prefill-only steps. Use one sequence per attempt. Retain raw queue, clock, power and token timing logs separately for verification.

### Analyse the paired blocks

Set FROZEN_SHA256 to the independently archived digest and run

```sh
python3 -m studies.server_meter.pilot analyse "$PILOT/plan.json" "$FROZEN_SHA256" "$PILOT/exports" > "$PILOT/results.json"
```

Invalid exports stop analysis. Preserve exclusions and repeat the whole affected block. A run with zero successes retains its Wh and excludes its block from paired summaries. Report failures alongside ratios to expose selection effects. Ratios divide Wh per successful task by the lowest cap at fixed demand or by backlog at fixed cap. The geometric mean weights blocks equally. Inspect per-block values and UTC days before interpreting repeatability. The latency fields describe successful attempts only. Mean token spacing per request excludes the first token and cannot establish a percentile of individual inter-token gaps.

For prospective scoring, add estimator_revision and forecasts to the config **before freezing**. Each key combines cap and trace as in `16/backlog` or `16/1`. Each value maps default and every integer batch from 1 to the cap (string keys) to positive predicted whole-server AC Wh per successful task, including idle within the same window definition. For example, a synthetic cap-two curve is `{"default":4,"1":2,"2":1}`. Use the same fixed estimator and assumptions across arms. Do not substitute GPU joules or fit to the scored windows. Every real scored plan needs them.

Also freeze these fields:

| Field | Meaning |
|---|---|
| `commissioning_sha256` | Digest of the commissioning results |
| `idle_W` | Loaded idle power of the whole server |
| `constant_W` | Mean server power from commissioning |
| `forecast_output_tokens_per_s` | Predicted successful output tokens/s over the whole window, for every cell |
| `load_model_W` (optional) | For each cap, `[output tokens/s, server W]` points from the load-aware model. The first candidate is the [experimental load model](../../reports/Load%20model.md), with idle and busy watts from commissioning |

Predictions are scored in two groups, because they answer different questions.

| Group | Question | Methods |
|---|---|---|
| `measured` | Can we reconstruct energy from the server's own telemetry? | `observed` batch, `idle`, `constant`, `load` |
| `forecast` | Can we predict energy before the run? | `default`, `cap`, `idle_forecast`, `constant_forecast`, `load_forecast` |

In the measured group, `idle`, `constant` and `load` divide watts by the same throughput the meter window had. Throughput cancels, so their error is purely an error in watts. `throughput_forecast` scores the predicted throughput on its own. At a fixed rate the server can keep up with, that forecast is nearly given by the arrival rate, so read the backlog cells separately.

### Pass marks

These are fixed in `PASS` in [pilot.py](pilot.py), whose hash is part of the frozen plan. A method passes on one system only if all of these hold:

- at least 45 accepted runs in five complete blocks, with no failed block
- typical error of at most 1.20×
- bias from 0.95 to 1.05
- lower error than constant power in **every** block, within its own group

Constant power is the bar because it is hard to beat. On the metered ORFEO server it is typically off by [1.06× on later hours](../../reports/Light%20load%20validation.md#what-a-constant-already-gets-right) without knowing the model or the chips. Passing on one system does not show that a method works elsewhere.

Observed batch is the unweighted mean across decode steps. The scorer interpolates adjacent frozen predictions at that mean. Positive improvement means the observed-batch prediction has lower absolute log error than default. It compares across groups, so it shows the value of knowing the batch and not which method is better. Bias is the geometric mean predicted/measured ratio. Typical error is the exponential of mean absolute log error. The cap arm is diagnostic. Results are descriptive and require independent confirmation before changing production.

Run the synthetic checks with `python3 scripts/no_network.py -- python3 -m unittest tests.test_server_meter tests.test_server_pilot`.

## Phase 4 transfer tests

See also the [Kestrel transfer benchmark](../kestrel/README.md) and its [measurement audit](../kestrel/measurements.md).

Run `python3 scripts/no_network.py -- python3 -m studies.server_meter.holdout` from the research checkout. This reuses the [Phase 2](../../reports/Load%20validation.md) predictions' methods and source files. All results below are retrospective as of 20 December 2026.

| Test | Runs | Cap only | Mode + cap | Mode + cap bias |
|---|---:|---:|---:|---:|
| Joint holdout, generated tokens/s | 18 | 1.345× | 1.503× | 1.262 |
| Joint holdout, AC J/generated token | 18 | 1.341× | 1.471× | 0.822 |
| B300, generated tokens/s | 30 | 1.096× | 1.317× | 0.759 |

For each AC target, remove its entire model family (Llama or Mixtral) from both the throughput references and residual calibration. Apply Phase 2's nested GPU exclusions, grouping H100 NVL with H100. Both methods share the reduced training set, hardware assumptions and watts estimate. Typical error weights each run equally. Mode calibration helped in three of five GPU/model pairs but losses on H100/Llama and H200/Mixtral outweighed those gains even with equal weight per pair. Each inner fit can be down to one GPU family and one model family. The five groups share training data and the watts assumptions have seen related measurements. These are stress tests with limited support.

For B300 use all eligible non-B300 throughput references. Derive each scenario multiplier from the geometric mean of measured rate divided by the cap-only prediction on the 18 metered runs, each forecast without its GPU family. Apply it unchanged to the [previously inspected B300 rows](../../reports/Hybrid%20validation.md). With no recorded board cap the baseline reduces to hybrid. No AC result is possible. Both tests argue for retaining cap only as the comparator. Neither establishes prospective performance.

### Public data screen, 20 December 2026

- [MLCommons 6.1 summary](https://github.com/mlcommons/inference_results_v6.1/blob/main/summary.csv), SHA-256 pinned in [Throughput references](../../reports/Throughput%20references.json). Filtering the local CSV for Units containing "token" case-insensitively gave 354 rows, all with has_power=False. The narrower 30-row filter is in scripts/validate_candidate.py.
- [Wang et al., LLM-PowerTrace, 28 October 2026](https://arxiv.org/pdf/2610.38315), Tables 9 and 10 and inference sweeps in the appendix. Prioritise A100 and Qwen3 as candidates outside the eight-GPU fit. The study reports GPU power, throughput, closed-loop concurrency and separate arrival sweeps. Client limits differ from active decoder counts. The [linked explorer](https://systems-power-review.github.io/training-power-trace-explorer/) returned HTTP 404 during review. Verify raw files, licensing, token definitions and overlapping windows before a GPU-only test.
- [DGX Spark benchmark card](https://huggingface.co/datasets/Djangodevreng/dgx-spark-benchmarks) describes rate sweeps and peak concurrency. No matched whole-server AC series was established from the card. Reserve for queueing diagnostics pending verification.

No new trace data are redistributed. Preserve a genuinely unseen hardware/model pairing for prospective evaluation.

## Phase 4 collection

Run the client on the dedicated node with Python 3.11+, NVIDIA drivers and vLLM listening on loopback. Commission one engine with prefix caching disabled, no retries, one sequence per request, and the planned server max_num_seqs. Check the engine accepts token-ID completions, ignore_eos, add_special_tokens=false and request_id. Confirm it preserves the submitted identifier at ingress and provides the [two scheduler gauges](https://docs.vllm.ai/en/latest/design/metrics/). Pin the engine and collector revisions in setup.json. Do a disposable rehearsal first. The opening burst fills the largest cap at once and may exceed the example 20 ms tolerance. A deep backlog holds thousands of connections open, so raise the open-file limit on both client and server. Verify ingress against the frozen schedule before scoring.

1. Store an ordered JSON array of fixed-length integer token-ID arrays in workload.json, one per task of the longest trace, and the fixed manifest including a string model field in setup.json under PILOT. Hash their exact bytes for the Phase 3 plan. Use private storage with umask 077. Pre-arm all AC channels and the instrumented engine. Choose START as a future UTC ISO timestamp coinciding with a real meter sample, allowing several seconds to prepare. Set RUN to the next plan ID.
2. Warm up and drain. Run the replay command below. It sends requests independently of responses. It writes timing, HTTP status and token counts without text to raw/RUN/client.json and samples scheduler gauges and nvidia-smi to telemetry.jsonl. The default interval is a one-second pause between samples. Verify monitoring overhead, gauge freshness and GPU identities. Transport errors invalidate the collection. Keep the raw directory for diagnosis.
3. Drain and stop the meter on a common endpoint. Supply the three instrument files below under raw/RUN. Export after checking clocks, feeds and isolation. The exporter validates with Phase 3 before publishing exports/RUN. Repeat in plan order, then run the Phase 3 analysis.

```sh
python3 -m studies.server_meter.collect replay "$PILOT" "$FROZEN_SHA256" "$RUN" --start "$START" --port 8000 --interval 1
python3 -m studies.server_meter.collect export "$PILOT" "$FROZEN_SHA256" "$RUN"
```

- meter.csv uses the [cumulative Wh schema](synthetic/meter.csv) trimmed to exact endpoints. No interpolation or GPU-to-wall conversion.
- instrument.json uses the Phase 3 run.json schema above, with the actual cap, observed setup and workload digests, independent attempt and decode-step totals, and verified flags. Use exactly the scheduled start string. Never infer successful isolation from a gauge.
- engine.jsonl requires a site logger on the server. Emit one JSON object per event, using the following shapes. Keep decode steps ordered. For failures supply the actual status and omit unavailable token fields. IDs follow RUN-index. Use actual server timestamps. These abbreviated synthetic events illustrate the format only.

```jsonl
{"kind":"step","run_id":"run-0001","step":1,"utc":"2026-01-01T00:00:01Z","active":1}
{"kind":"attempt","run_id":"run-0001","request_id":"run-0001-0","arrival_utc":"2026-01-01T00:00:00Z","first_token_utc":"2026-01-01T00:00:00.5Z","last_token_utc":"2026-01-01T00:00:01Z","end_utc":"2026-01-01T00:00:01.1Z","status":"success","prompt_tokens":512,"cached_tokens":0,"generated_tokens":256}
```

The client cannot observe exact decode steps or physical AC feeds through stock vLLM. The integration boundary is a file export from each instrument. diagnostics.json reports unweighted sample means for complete in-window polls and omits GPU and queue summaries if none qualify. Compare these with mean_active, successful_output_tokens_per_s, mean_ac_W and ac_J_per_successful_output_token by run ID. Inspect raw gaps before interpreting averages.

### Partner pilot request

Seek dedicated access to a single engine with independent cumulative AC counters on every feed, server ingress and decoder instrumentation, and a second GPU configuration for replication. Agree on meter uncertainty, clock alignment, privacy and publication of aggregates before scheduling. Ask for the meter's update interval and 15-minute windows with exact counter readings at both ends. Reserve a nine-run commissioning block plus five randomised nine-cell blocks over at least two days on each system. Record idle controls separately. Archive the plan and both methods' prospective throughput and AC predictions before measurement. The experimental sequence cap differs from a GPU board power limit. Phase 3's observed-batch score alone cannot test the Phase 2 power-cap baseline. Establish a matching workload and hardware specification for both predictors first.

Before considering integration, require the [pass marks](#pass-marks) and a typical throughput error of at most 1.20× on both systems, plus reproducible paired gains over cap only. Report block-level differences and failures. Keep second-system outcomes sealed through model selection.
