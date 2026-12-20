# Reproduce the scorecard

From the repository root with Python 3.11 or later, record the revision and check the bundled evidence offline.

```sh
git rev-parse HEAD
python3 scripts/no_network.py -- python3 scripts/validate_hybrid.py --check
python3 scripts/no_network.py -- python3 scripts/validate_load.py --check
python3 scripts/no_network.py -- python3 -m unittest tests.test_research
python3 -m studies.server_meter.pilot plan studies/server_meter/example.json
```

Inspect Mode + cap in wall_rates and wall_energy in the [load JSON](../../reports/Load%20validation.json). The plan generates synthetic schedules only. Check the [pilot register](../protocols/README.md) for accepted measurements.

For Kestrel follow the [external replay](../../studies/kestrel/README.md#reproduce-the-comparison) through the benchmark checksum step. Use a fresh directory and the pinned environment. Compare Frozen saturation with Empirical gain. The optional GPU comparisons and charts are separate.
