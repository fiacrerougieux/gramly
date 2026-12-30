# Dataset catalogue

[Licences, upstream sources and redistribution terms](../../DATA_LICENSES.md) · [Refresh instructions](../../CONTRIBUTING.md)

| Input | Boundary and role | Main limitation |
|---|---|---|
| [MLPerf throughput](../../reports/Throughput%20references.json) | Generated tokens/s, hybrid development | Configuration-specific, no AC implied |
| [MLPerf power](../../data/mlperf_power.json), [full 35-run suite](../../data/mlperf_power_runs.json) and [wall runs](../../reports/Wall%20measurements.json) | Whole-server AC, retrospective family holdouts and 21 chat runs across six systems | Reused in earlier studies, paired scenarios; GPT-J beam search kept apart |
| [ORFEO & server meters](../../data/orfeo_llm_server.json) | 645 PDU-metered hours on a lightly used 8×H100 server, 20-user load test, 2-GPU engine sweep, B200 rack | Idle-dominated research cluster; single sites |
| [IggyBench GB300](../../data/iggybench_gb300.json) | 151 load tests of five open models on one NVIDIA GB300 | GPU sensors only (not whole-server AC) |
| [Tsinghua GPU benchmark](../../data/tsinghua_gpu_energy.json) | 24 GPU-sensor runs across 12 open models on 8×H100 | GPU sensors only (not whole-server AC) |
| [SweetSpot](../../data/sweetspot_h100.json) | 637 GPU-sensor readings of 13 small models on one busy H100, scored against [predictions frozen first](../../data/frozen_predictions.json) | GPU only, one server and engine, 49 settings per model |
| [WattGPU+ load tests](../../data/wattgpu_load.json) | 61 load settings for two small models on one H100 NVL or H200 | GPU sensors only (not whole-server AC) |
| [Small-machine wall power](../../data/small_machine_power.json) | 659 openly licensed wall-power rows for desktops and compact AI machines | Kept apart from data-centre results |
| [ML.ENERGY v3](../../data/mlenergy_v3.json) | GPU measurements, checkpoint holdouts for concurrency | Throughput inferred from rounded quantities |
| [Kestrel v2](../../studies/kestrel/README.md#reproduce-the-comparison) | External four-H100 transfer, throughput and CPU plus GPU energy | Download separately with licence and [verify hashes](../../studies/kestrel/inputs.sha256). Peak concurrency is a proxy |
| [Facility evidence](../../studies/facilities/README.md) and [annual intensity](../../data/annual_intensity.json) | Site overhead sensitivity and grid emissions scenarios | No matched inference meter |
| [Provider disclosures](../../data/disclosure_index.json) | Reporting completeness | No request-level verification |
| [Pilot example](../../studies/server_meter/example.json) | Synthetic design and pipeline testing | Excluded from measured results |

## How each dataset was used

A reading that shaped the estimate cannot also prove it. Update this table when a dataset's status changes.

- **Fitted:** set a number in the default estimate.
- **Informed design:** set no number in the default, but we used it to check or choose part of the method.
- **Seen:** we knew the readings before we scored them, and changed nothing because of them.
- **Blind:** predictions were frozen before we opened the readings.
- **Sealed:** predictions are frozen and the readings are still unopened.

| Dataset | Status | Used for |
|---|---|---|
| [H200 and MI300X](../../reports/Independent%20transfer.md) | External, now seen | Timing sensitivity and paired device ordering. No AC or synchronized client marker |
| [ML.ENERGY v3](../../data/mlenergy_v3.json) | Fitted | [GPU energy formula](../../reports/Model%20validation.md). Holdouts inside it are not external tests |
| [InferenceX](../../data/inferencex_power.json) | Fitted | GPU energy for the models it covers |
| [MLPerf power runs](../../data/mlperf_power_runs.json) | Informed design | Checked the server power formula. Used by the loaded-server forecast and the [load model](../../reports/Load%20model.md) |
| [MLPerf throughput](../../reports/Throughput%20references.json) | Informed design | [Loaded-server forecast](../../reports/Candidate%20validation.md), which is not the default |
| [ORFEO and other server meters](../../data/orfeo_llm_server.json) | Informed design | Moderate and quiet [load cases](../../reports/Light%20load%20validation.md) |
| [IggyBench](../../data/iggybench_gb300.json) | Seen | [GB300 comparison](../../reports/GB300%20validation.md) |
| [Tsinghua](../../data/tsinghua_gpu_energy.json) | Seen | [GPU comparison](../../reports/Tsinghua%20GPU%20validation.md) |
| [Small machines](../../data/small_machine_power.json) | Seen in part | [Load scaling check](../../reports/Load%20scaling%20validation.md), which marks the rows seen before the claim |
| [WattGPU+](../../data/wattgpu_load.json) | Seen | [Traffic comparison](../../reports/Traffic%20validation.md) |
| [Kestrel](../../studies/kestrel/README.md) | Seen | Transfer test. The data was inspected before the protocol was chosen |
| [SweetSpot](../../data/sweetspot_h100.json), 7B and over | Blind | [Frozen test](../../reports/SweetSpot%20GPU%20validation.md). Now seen |
| [SweetSpot](../../data/sweetspot_h100.json), under 7B | Blind, then used | The result led us to change the formula for these models. The new formula needs other data to test it |
| [ELF](https://doi.org/10.5281/zenodo.22058568) | Sealed | Prediction in [frozen_predictions.json](../../data/frozen_predictions.json) |
| [Operator meter readings](../../data/metered_exports.json) | None yet | The test we need most. [How to help](../../studies/server_meter/SHORT_TEST.md) |

See [reproduction](../experiments/README.md) for the evaluation scripts and [methods](../METHODOLOGY.md) for split rules.
