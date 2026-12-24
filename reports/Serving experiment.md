# Independent test of inference electricity estimates

**Proposed protocol. No facility measurements have been collected.** The [offline analysis](Serving%20validation.md) identifies batch size and the latency constraint as priorities. This test asks whether recording actual batch size improves estimates of server electricity per successful task on new hardware.

## What to fix before seeing the measurements

Freeze the estimator revision, hardware assumptions, workloads, seeds, scoring rule and analysis script. Archive input hashes and predictions. Compare two predictions for each run with identical token counts, hardware and precision. Use the default concurrency for the first and observed active sequences for the second. Record actual concurrency using decode-step counts, including the distribution and the sum of active sequences divided by the number of decode steps. Keep the configured cap as a third diagnostic. Add two simple rules with watts frozen after commissioning: idle power only and constant power. Score each with measured and with forecast throughput, and never compare across the two. For hardware with no supported configuration, report measurements separately and label any extrapolation.

Use one open dense checkpoint that fits on both systems at the same precision, for example Qwen3-8B BF16. Pin the tokenizer, runtime, cache policy, parallelism, GPU count and power limits. Save the GPU, driver and serving software versions. Use a dedicated server or meter all other loads separately.

## Run order

1. Commission the meters and clocks with one full block of nine runs, and exclude it from the results. Record the AC boundary, calibration uncertainty, counter resolution and update intervals. Confirm that all power feeds are covered. Record loaded idle before and after each block. Keep external cooling on a separate channel.
2. For a controlled comparison, replay identical prompts with fixed output length, e.g. 512 input and 256 output tokens. Test caps 16, 32 and 64 on each GPU type. Use a common set that fits every system. Run both saturated demand and a fixed timestamped arrival trace that leaves some capacity idle.
3. Warm up outside the scored window. Keep every window at least 15 minutes long, so a meter that updates every 30 seconds gives about 30 readings. Randomise the order within each block and pair the same trace across hardware. Start measurement with an empty queue and drain all requests before stopping. Pilot five blocks across at least two days to estimate repeatability. Size a fresh confirmation study using the variation between paired blocks and the smallest decision-relevant difference.
4. Repeat with realistic tasks scored by fixed tests, allowing the same retry policy on both systems. Retain failures, timeouts and retries. For scheduling comparisons use identical observation windows including waits and idle time. Report cold starts separately.
5. Use pilot data to pick a setting per GPU under a shared latency target, then lock those settings for confirmation. Report both equal-cap and equal-service comparisons. Include a 40 ms median inter-token target to replicate the offline comparison. Agree on first-token, tail-latency and quality requirements before confirmation.

## Minimum data export

| Record | Fields |
|---|---|
| Run | run ID, block, hardware, workload hash, configuration, start and end UTC, scenario, cap, arrival trace ID |
| Request | run ID, pseudonymous task and attempt IDs, arrival, first and last token times, input, cached and generated tokens, pass or fail, retry and timeout flags |
| Serving | run ID, UTC, active sequences per step, prefill and decode tokens, queue length, GPU clocks, power limits and throttling |
| Meters | run ID, UTC, meter and GPU IDs, cumulative AC Wh, cumulative GPU J, instantaneous W, cooling Wh if separate, uncertainty and reset flags |

No prompt content or personal identifiers are needed. Use cumulative counter differences over aligned windows. Flag missing endpoints, resets, overlapping jobs and clock drift. Repeat invalid blocks and retain an exclusion log. Check sampled power integrals against counter changes. For shared batches, analyse the complete run before attempting per-request allocation.

## Decision rule

- **Primary outcome** is total server AC Wh divided by unique successful tasks. Count electricity for every attempt. If no tasks succeed, report a failed run and total energy. Report incremental energy above loaded idle separately. Never subtract idle from one arm alone.
- **Prediction accuracy** uses paired differences in absolute log error for the default and observed-batch estimators against the same AC measurement. Use the same idle boundary for predictions and measurements. Report signed bias and empirical interval coverage separately. Evaluate GPU estimates against summed GPU counters and whole-server estimates against AC. Keep facility cooling separate.
- **Bar to beat** is constant power, given the same information. A method must have lower error than constant power in every block, typical error of at most 1.20× and bias from 0.95 to 1.05. See the [pass marks](../studies/server_meter/README.md#pass-marks).
- **Inference** uses paired blocks as replicates. Report paired geometric ratios and 95% intervals resampling independent blocks, retaining paired settings and clustering by collection day if necessary. Report meter uncertainty separately. With too few independent blocks or days, present descriptive ranges and collect more runs. Call an improvement only if the confirmation interval favours it beyond measurement uncertainty and service requirements hold.
- **Scope** is the tested system, workload and load range. Any recalibration needs a further untouched test set. A carbon comparison also requires time-aligned site and grid data, displaced solar exports, battery losses and equal initial and final stored energy.
