# Dataset catalogue

[Licences, upstream sources and redistribution terms](../../DATA_LICENSES.md) · [Refresh instructions](../../CONTRIBUTING.md)

| Input | Boundary and role | Main limitation |
|---|---|---|
| [MLPerf throughput](../../reports/Throughput%20references.json) | Generated tokens/s, hybrid development | Configuration-specific, no AC implied |
| [MLPerf power](../../data/mlperf_power.json) and [wall runs](../../reports/Wall%20measurements.json) | Whole-server AC, retrospective family holdouts | Reused in earlier studies, paired scenarios |
| [ML.ENERGY v3](../../data/mlenergy_v3.json) | GPU measurements, checkpoint holdouts for concurrency | Throughput inferred from rounded quantities |
| [Kestrel v2](../../studies/kestrel/README.md#reproduce-the-comparison) | External four-H100 transfer, throughput and CPU plus GPU energy | Download separately with licence and [verify hashes](../../studies/kestrel/inputs.sha256). Peak concurrency is a proxy |
| [Facility evidence](../../studies/facilities/README.md) and [annual intensity](../../data/annual_intensity.json) | Site overhead sensitivity and grid emissions scenarios | No matched inference meter |
| [Provider disclosures](../../data/disclosure_index.json) | Reporting completeness | No request-level verification |
| [Pilot example](../../studies/server_meter/example.json) | Synthetic design and pipeline testing | Excluded from measured results |

See [reproduction](../experiments/README.md) for the evaluation scripts and [methods](../METHODOLOGY.md) for split rules.
