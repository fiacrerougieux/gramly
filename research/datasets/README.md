# Dataset catalogue

[Licences, upstream sources and redistribution terms](../../DATA_LICENSES.md) · [Refresh instructions](../../CONTRIBUTING.md)

| Input | Boundary and role | Main limitation |
|---|---|---|
| [MLPerf throughput](../../reports/Throughput%20references.json) | Generated tokens/s, hybrid development | Configuration-specific, no AC implied |
| [MLPerf power](../../data/mlperf_power.json), [full 35-run suite](../../data/mlperf_power_runs.json) and [wall runs](../../reports/Wall%20measurements.json) | Whole-server AC, retrospective family holdouts and 21 chat runs across six systems | Reused in earlier studies, paired scenarios; GPT-J beam search kept apart |
| [ORFEO & server meters](../../data/orfeo_llm_server.json) | 645 PDU-metered hours on a lightly used 8×H100 server, 20-user load test, 2-GPU engine sweep, B200 rack | Idle-dominated research cluster; single sites |
| [Tsinghua GPU benchmark](../../data/tsinghua_gpu_energy.json) | 24 GPU-sensor runs across 12 open models on 8×H100 | GPU sensors only (not whole-server AC) |
| [Small-machine wall power](../../data/small_machine_power.json) | 659 openly licensed wall-power rows for desktops and compact AI machines | Kept apart from data-centre results |
| [ML.ENERGY v3](../../data/mlenergy_v3.json) | GPU measurements, checkpoint holdouts for concurrency | Throughput inferred from rounded quantities |
| [Kestrel v2](../../studies/kestrel/README.md#reproduce-the-comparison) | External four-H100 transfer, throughput and CPU plus GPU energy | Download separately with licence and [verify hashes](../../studies/kestrel/inputs.sha256). Peak concurrency is a proxy |
| [Facility evidence](../../studies/facilities/README.md) and [annual intensity](../../data/annual_intensity.json) | Site overhead sensitivity and grid emissions scenarios | No matched inference meter |
| [Provider disclosures](../../data/disclosure_index.json) | Reporting completeness | No request-level verification |
| [Pilot example](../../studies/server_meter/example.json) | Synthetic design and pipeline testing | Excluded from measured results |

See [reproduction](../experiments/README.md) for the evaluation scripts and [methods](../METHODOLOGY.md) for split rules.
