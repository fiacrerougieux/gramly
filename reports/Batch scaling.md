# Does batch change hardware and precision scaling?

**Retain current production coefficients.** The small dense gain comes partly from fitting an intercept. Adding both interactions worsens dense bias, worst publisher and coverage versus v1. The pooled model lowers hardware regret, but precision regret is unchanged and precision transfer worsens on both unseen devices.

Reproduce with `python3 scripts/no_network.py -- python3 scripts/batch_study.py --check`. Use `--json` for fold results or `--write` to rebuild this page.

## Dense GPU energy

The [v1 benchmark](../research/benchmarks/architecture-v1.json) pins inputs and publisher splits. These are retrospective ML.ENERGY chat runs. Each outer fold holds out one publisher across all batches and devices. Inner publisher holdouts set the nearest-rank 90th percentile absolute log error. Factor is median max(predicted/measured, measured/predicted), bias the geometric predicted/measured ratio, worst the largest publisher median and width the geometric upper/lower ratio. Rows within a publisher are correlated.

Fixed replays the 174-run dense control across three publishers. Offset fits the mean log residual on training data. Hardware and precision add a slope on ln(configured batch / 64) for B200 or FP8 respectively, both includes the two slopes. All residual fits have a free intercept and unit ridge penalty on slopes. Delta compares median factor to frozen v1.

| Fit | Factor | Delta | Bias | Worst | Coverage | Width | GPU regret J/out |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 1.1593 | +0.0000 | 1.032 | 1.198 | 158/174 | 2.93 | 0.00083 |
| offset | 1.1565 | -0.0028 | 1.048 | 1.183 | 157/174 | 2.96 | 0.00083 |
| hardware | 1.1552 | -0.0041 | 1.046 | 1.209 | 153/174 | 2.67 | 0.00083 |
| precision | 1.1565 | -0.0028 | 1.047 | 1.183 | 157/174 | 2.96 | 0.00083 |
| both | 1.1551 | -0.0042 | 1.045 | 1.209 | 154/174 | 2.67 | 0.00083 |

All 15 dense FP8 rows are Llama 3.1 405B. When Meta is held out the FP8 slope has no training support. No dense pair isolates precision. The 30 matched GPU choices give no regret improvement.

## Dense and sparse GPU energy

Fixed here is [masking model B](Architecture%20masking.md) with both parameter counts and deployment inputs. Add the same interaction terms directly to its log-energy regression. All 299 runs use four publisher folds. With both interactions, the pooled median improves even though both subgroup medians worsen. A pooled median depends on the full error distribution in each subgroup. The 125 sparse runs are ML.ENERGY, separate from the frozen InferenceX study whose assumed batch is constant.

| Fit | Factor | Dense | Sparse | Bias | Worst | Coverage | Width | GPU regret | Precision regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 1.1696 | 1.1396 | 1.2162 | 0.975 | 1.197 | 267/299 | 2.73 | 0.02990 | 0.65195 |
| hardware | 1.1687 | 1.1409 | 1.2205 | 0.976 | 1.190 | 268/299 | 2.76 | 0.02436 | 0.65195 |
| precision | 1.1690 | 1.1392 | 1.2239 | 0.977 | 1.193 | 267/299 | 2.62 | 0.02990 | 0.65195 |
| both | 1.1650 | 1.1486 | 1.2293 | 0.977 | 1.192 | 266/299 | 2.64 | 0.02436 | 0.65195 |

Regret averages excess measured GPU J/output token after choosing the lower prediction, splitting ties equally. Average repeats within model ID, GPU count, configured batch, precision and GPU type, then vary one axis. The 41 GPU pairs and eight precision pairs test local choices only. All precision pairs use Qwen3 235B A22B. Checkpoint variants may differ in quality. Engine, latency constraints and complete routing outcomes remain untested.

### Simultaneous device and publisher holdout

Fit on the other GPU and other publishers only. Suppress device indicators for both training and inference, so hardware slopes cannot contribute. This stress test measures transfer of the precision slope without any learned device contrast.

| Unseen GPU | Runs | Fixed factor | Precision factor |
|---|---:|---:|---:|
| H100 | 161 | 1.1509 | 1.1573 |
| B200 | 138 | 1.1895 | 1.1956 |

## Dense prefill allocation

For a 70B BF16 scenario at batch 64 with 400 outputs, move linear compute for min(uncached input, 0.75 × outputs) from decode to prefill, capped at available decode Wh. Retain the existing quadratic term and cache charge. This conserves GPU Wh for every request. The split depends on the assumed folded prompt share and lacks phase-resolved measurements.

| Input | Original prefill Wh | Revised prefill Wh | Revised decode Wh | Total Wh |
|---|---:|---:|---:|---:|
| 0 | 0.000000 | 0.000000 | 0.090786 | 0.090786 |
| 150 | 0.000036 | 0.008331 | 0.083779 | 0.092110 |
| 300 | 0.000142 | 0.016732 | 0.076772 | 0.093505 |
| 3000 | 0.163530 | 0.180120 | 0.099965 | 0.280085 |

## Batch-aware embodied allocation

Allocate inventory grams × decode seconds / (concurrency × lifetime seconds). Compare predicted inter-token seconds divided by configured batch with median inter-token seconds divided by observed mean batch. Inventory and lifetime cancel. The bound uses the existing conservative duration function for one output and no prompt. Fixed and both fit log inter-token seconds using the pooled feature sets and publisher splits above. Observed occupancy and timing enter evaluation, with timing also serving as a training target.

| Duration model | Runs | Factor | Bias | Worst |
|---|---:|---:|---:|---:|
| bound | 299 | 2.178 | 2.016 | 2.643 |
| fixed | 299 | 1.189 | 0.991 | 1.232 |
| both | 299 | 1.197 | 0.993 | 1.231 |

The simple batch-aware fit merits a controlled trial. The bound serves a conservative purpose. These proxy ratios cannot validate full request duration or embodied emissions. Median latency divided by mean occupancy can differ from inverse aggregate throughput. Next measure completed tokens, occupied device time and separate phase energy on new publishers with matched BF16 and FP8 deployments before considering promotion.
