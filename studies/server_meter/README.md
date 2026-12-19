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
