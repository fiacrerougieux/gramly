# Check an inference pilot against server electricity

This check complements the [serving experiment](../../reports/Serving%20experiment.md). **All example readings are synthetic.** The files illustrate what we can calculate from an existing export. An operator can provide their original export format.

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

Start from [example.json](example.json). Its hashes are placeholders and its rates are illustrative. The example crosses caps 16, 32 and 64 with simultaneous submission and fixed rates of 1 and 4 requests/s. Each of five independently shuffled blocks contains all nine cells. Each run replays the same 256 tasks with 512 uncached input and 256 generated tokens. Choose rates during commissioning to span light and heavy demand. Check that the burst keeps the engine busy and that the clock tolerance distinguishes the timed traces. Spread blocks across at least two days.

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
- In attempts.csv use task IDs 0 through tasks minus one. Add first_token_utc and last_token_utc for successes. Arrival means server ingress. Only the earliest attempt per task must match the trace within tolerance_ms. Failed attempts and retries still consume energy.
- Add steps.csv with header `run_id,step,utc,active`. Record one row per decode step in order from step 1, counting active sequences once across all ranks. Exclude idle and prefill-only steps. Use one sequence per attempt. Retain raw queue, clock, power and token timing logs separately for verification.

### Analyse the paired blocks

Set FROZEN_SHA256 to the independently archived digest and run

```sh
python3 -m studies.server_meter.pilot analyse "$PILOT/plan.json" "$FROZEN_SHA256" "$PILOT/exports" > "$PILOT/results.json"
```

Invalid exports stop analysis. Preserve exclusions and repeat the whole affected block. A run with zero successes retains its Wh and excludes its block from paired summaries. Report failures alongside ratios to expose selection effects. Ratios divide Wh per successful task by the lowest cap at fixed demand or by backlog at fixed cap. The geometric mean weights blocks equally. Inspect per-block values and UTC days before interpreting repeatability. The latency fields describe successful attempts only. Mean token spacing per request excludes the first token and cannot establish a percentile of individual inter-token gaps.

For optional prospective scoring, add estimator_revision and forecasts to the config **before freezing**. Each key combines cap and trace as in `16/backlog` or `16/1`. Each value maps default and every integer batch from 1 to the cap (string keys) to positive predicted whole-server AC Wh per successful task, including idle within the same window definition. For example, a synthetic cap-two curve is `{"default":4,"1":2,"2":1}`. Use the same fixed estimator and assumptions across arms. Do not substitute GPU joules or fit to the scored windows. Omit forecasts if no comparable prediction exists.

Observed batch is the unweighted mean across decode steps. The scorer interpolates adjacent frozen predictions at that mean. Positive improvement means lower absolute log error than default. Bias is the geometric mean predicted/measured ratio. Typical error is the exponential of mean absolute log error. The cap arm is diagnostic. This is conditional scoring given observed concurrency. It does not forecast queueing from arrival rates. Results are descriptive and require independent confirmation before changing production.

Run the synthetic checks with `python3 scripts/no_network.py -- python3 -m unittest tests.test_server_meter tests.test_server_pilot`.
