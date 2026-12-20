# Does a learned throughput correction improve server energy forecasts?

The hybrid predicts throughput above the measured rate on 18 of 18 metered runs. Its typical server energy error is **1.336×**, compared with 1.328× for the original candidate. On B300 its throughput error is 1.096×. B300 has no wall measurements here. Keep this experiment separate from production.

## Research targets

- Energy error at most 1.25× (observed 1.336×) (missed)
- Geometric prediction / measurement between 0.90 and 1.10 (observed 0.749) (missed)
- Mean absolute log error reduction against original candidate at least 10% (observed -2.1%) (missed)

## Metered eight-GPU servers

Typical error is exp(mean absolute log ratio). Bias is the geometric mean prediction / observation. MdAPE is median absolute percentage error. Worst is the largest symmetric error factor. Each run has equal weight. Paired Offline and Server runs share systems.

### AC joules per generated token

| Method or split | Runs | Typical | Bias | MdAPE | Worst | 90% interval hits |
|---|---:|---:|---:|---:|---:|---:|
| Unscaled | 18 | 2.820× | 0.785 | 70.4% | 4.888× |  |
| Peak compute | 18 | 1.321× | 0.830 | 27.5% | 1.760× |  |
| Candidate (matched) | 18 | 1.276× | 0.809 | 19.7% | 1.661× |  |
| Original candidate | 18 | 1.328× | 0.777 | 24.4% | 1.816× |  |
| Hybrid | 18 | 1.336× | 0.749 | 23.3% | 1.862× | 12/18 (66.7%) |
| Production | 18 | 3.904× | 3.904 | 283.4% | 10.167× |  |

### Aggregate generated tokens per second

| Method or split | Runs | Typical | Bias | MdAPE | Worst | 90% interval hits |
|---|---:|---:|---:|---:|---:|---:|
| Unscaled | 18 | 2.793× | 1.323 | 124.7% | 4.458× |  |
| Peak compute | 18 | 1.341× | 1.250 | 31.5% | 2.049× |  |
| Candidate (matched) | 18 | 1.300× | 1.283 | 33.0% | 1.703× |  |
| Original candidate | 18 | 1.353× | 1.336 | 36.0% | 1.840× |  |
| Hybrid | 18 | 1.385× | 1.385 | 40.2% | 1.854× | 12/18 (66.7%) |

### AC watts

| Method or split | Runs | Typical | Bias | MdAPE | Worst | 90% interval hits |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 18 | 1.047× | 1.038 | 3.0% | 1.164× | 15/18 (83.3%) |

Production uses the existing IT energy proxy. The other methods divide the same estimated node watts by forecast throughput. Power caps affect watts only. The original candidate excludes the exact target GPU. Matched, unscaled, peak compute and hybrid also group H100 NVL with H100. The power coefficients were previously checked on related measurements.

### Hybrid residuals by generation and workload

| Slice | Runs | Rate bias | Power bias | Energy bias | Typical energy error |
|---|---:|---:|---:|---:|---:|
| Blackwell | 6 | 1.246 | 1.073 | 0.861 | 1.161× |
| Hopper | 12 | 1.460 | 1.021 | 0.699 | 1.434× |
| llama2-70b | 8 | 1.489 | 1.021 | 0.686 | 1.459× |
| llama2-70b-interactive | 2 | 1.699 | 1.002 | 0.590 | 1.696× |
| llama3.1-405b | 2 | 1.085 | 1.078 | 0.994 | 1.006× |
| llama3.1-8b | 2 | 1.548 | 1.137 | 0.735 | 1.361× |
| mixtral-8x7b | 4 | 1.156 | 1.024 | 0.886 | 1.137× |

Energy bias equals power bias divided by rate bias. The [JSON results](Hybrid%20validation.json) include per-run predictions, observations, interval endpoints and input hashes.

## B300 throughput only (retrospective)

Fit on all 197 references. The 30 B300 results had already been inspected. The Llama 2 accuracy target changed between releases. Score individual runs here, rather than workload medians.

| Method or split | Runs | Typical | Bias | MdAPE | Worst | 90% interval hits |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 30 | 1.096× | 0.977 | 9.4% | 1.215× |  |
| Candidate | 30 | 1.243× | 1.243 | 24.9% | 1.388× |  |
| Unscaled | 30 | 3.011× | 0.332 | 69.0% | 3.475× |  |
| Peak compute | 30 | 1.877× | 1.877 | 89.5% | 2.142× |  |

## Reference throughput cross-validation

Each experiment removes one group at a time before fitting. Pool predictions across folds. Model families are Llama and Mixtral. Each vendor fold removes that submitter across all workloads.

| Method or split | Runs | Typical | Bias | MdAPE | Worst | 90% interval hits |
|---|---:|---:|---:|---:|---:|---:|
| GPU | 197 | 1.188× | 1.072 | 11.5% | 1.942× |  |
| Generation | 197 | 1.297× | 0.941 | 22.3% | 1.942× |  |
| Vendor | 197 | 1.133× | 0.991 | 11.3% | 1.434× |  |
| Model family | 197 | 1.519× | 0.977 | 35.0% | 3.353× |  |

## Reproduction and limitations

Use the [candidate sources and hardware assumptions](Candidate%20validation.md). For each GPU, workload and scenario, take the median log(measured rate / analytical rate) within vendor, then the median across vendors. Fit ridge regression (sum of squared errors plus 1 times the sum of squared slopes, unpenalised intercept). Features in coefficient order after the intercept are natural logs of peak TFLOP/s / 2000, bandwidth in GB/s / 3350, bits / 8, active billions / 70, total / active, prompt / output and batch / 256, then a Server indicator. Multiply the analytical rate by the exponentiated prediction. Precision and generation are confounded.

For each target GPU family, calibrate each metric on the remaining wall families. For each calibration family refit without either family. Divide and multiply the point forecast by exp(the nearest-rank 90th percentile of absolute log errors). These nominal intervals are exploratory. Few hardware families and correlated workloads preclude a coverage guarantee.

Reserve the next eligible independent eight-GPU MLPerf release for prospective evaluation. Record predictions and input hashes before inspecting outcomes. Score energy only where server AC power and aggregate throughput are available.

Run `python3 scripts/no_network.py -- python3 scripts/validate_hybrid.py --check` or regenerate both files with `--write`. Local SHA-256 inputs use LF line endings.
