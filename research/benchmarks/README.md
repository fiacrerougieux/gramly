# Scientific scorecard

The [Phase E review](../../reports/Promotion%20review.md) compares the experimental fits with their respective controls and records the evidence required for production use.

The [joint routing experiment](../../reports/Joint%20routing.md) replays the router baseline with shared uncertainty. No metered winners are available to calibrate win frequencies.

The [task efficiency study](../../reports/Task%20efficiency.md) compares 100 single and two-stage policies on the same 500 SWE-bench Verified tasks.

The [batch scaling study](../../reports/Batch%20scaling.md) tests Phase B candidates against the v1 dense control and pooled masking model B.

See the [six-memo review](evidence-review.md) and [architecture holdouts](../../reports/Architecture%20masking.md) for the separate retrospective GPU and wall experiments.

| Objective | Evidence | Programme target | Design and code |
|---|---:|---:|---|
| Server throughput error | 1.271× | ≤1.20× | [Mode + cap](../../reports/Load%20validation.md#eight-gpu-server-experiment) · [code](../../scripts/validate_load.py) |
| Server AC energy error | 1.283× | ≤1.20× | [J/generated token](../../reports/Load%20validation.md#ac-joules-per-generated-token) · [code](../../scripts/validate_load.py) |
| Server AC energy bias | 0.942 | 0.95–1.05 | [Family holdouts](../../reports/Load%20validation.md) · [code](../../scripts/validate_load.py) |
| Kestrel throughput transfer | 1.523× | ≤1.20× | [Frozen saturation](../../studies/kestrel/README.md) · [code](../../studies/kestrel/benchmark.py) |
| Dedicated controlled measurements | 0 | ≥45 | [Pilot design](../../studies/server_meter/README.md) · [planner](../../studies/server_meter/pilot.py) |

None meets the new target. The first three rows share 18 retrospective eight-GPU runs. Cap alone scored 1.281× energy error. The original study used 1.25× and 0.90–1.10 for energy error and bias.

Kestrel is an independent dataset inspected before protocol selection. The comparison uses 54 calibration windows and 970 higher-rate windows with donor data from the opposite workload. Empirical gain scored 1.172×. Component telemetry cannot validate server AC.

The count covers accepted real runs in the dedicated programme only. No real pilot results are registered. [Replay and inspect the evidence](../experiments/README.md).
