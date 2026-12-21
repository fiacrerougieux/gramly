# Testing inference energy estimates offline

Run from the repository root with Python 3.11 or later. These studies leave the dashboard, calculator and API estimates unchanged. They answer separate questions. Copilot supplies workloads. MLPerf supplies loaded eight-GPU server measurements. No energy measurements link the two.

## How much do serving assumptions change the same workload?

```sh
python3 -m studies.validation.replay
```

The [Copilot aggregates](../copilot/results/by_calls.csv) cover 1 to 7 June 2026. Within each of eight session-length bins, the replay distributes uncached input, cached input and output as evenly as possible across calls with complete counts. Integer remainders go to the first calls. This preserves reported totals but loses variation and correlations within bins. Nonlinear context costs can therefore differ from individual replay. The estimator uses the same hypothetical MiniMax M2.5 on H200 FP8 for all calls, including reported failures.

| Scenario | Modelled IT electricity for 9,054,995 calls |
| --- | ---: |
| Batched, reported cache counts | 19.01 MWh |
| Interactive, reported cache counts | 25.45 MWh |
| Batched, all inputs recomputed | 30.17 MWh |

The remaining 255,260 calls lack complete counters. No energy is imputed for them. These scenarios do not measure Copilot electricity or establish actual cache savings. Batching and idle allocation are model assumptions. No arrival queue, actual deployment, PUE or carbon intensity is inferred.

To retain per-call lengths and cache counts, pass local session shards from the [verified release](../copilot/README.md). Use each shard once. The command streams JSONL or gzip JSONL and emits only totals. Keep source files outside Git.

```sh
python3 -m studies.validation.replay /path/to/shards/*.jsonl.gz
```

## How wide should a server energy range be?

```sh
python3 -m studies.validation.trial audit
```

For each GPU, workload and cap, take the larger multiplicative error across both Offline and Server runs. Each error is the larger of predicted/measured and measured/predicted AC joules per output token. Hold out a whole pair and select the ordered error at rank `ceil((n + 1) * target)` among the remaining n pairs, counting from one. Divide and multiply the forecast by this factor. A rank above n gives no finite interval.

At the 80% target, 8 of 9 held-out pairs fit. The missed pair was H100 NVL with interactive Llama 2 70B. At 90%, only eight calibration pairs remain in each fold and the required rank is nine. The audit reports zero scorable folds and null bounds. For a future configuration the 80% factor fitted on all nine pairs is 1.661.

**This is a retrospective diagnostic.** At 80% each fold uses the maximum of eight errors, so only the unique largest error can miss. The count provides little evidence about future coverage. The [candidate](../../reports/Candidate%20validation.md) was informed by these runs, systems recur, and new hardware need not be exchangeable with the calibration systems. No coverage guarantee applies to commercial traffic, the workload replay or two-GPU nodes.

## How well do forecasts transfer?

```sh
python3 -m studies.validation.trial transfer
```

Each test excludes the target GPU type from the throughput references and keeps the same benchmark mode. The first two tests use matching workloads. The other two transfer between Llama and Mixtral, withholding all sizes and variants of the target family. Generation exclusions remove all Hopper or all Blackwell throughput references for the target generation. The model still knows the target hardware specifications and workload shape.

| Excluded from throughput references | Runs | Typical error | Worst error | Within 2× | Underestimates |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU type | 18 | 1.33× | 1.82× | 18 | 15 |
| GPU generation | 18 | 1.29× | 1.55× | 18 | 13 |
| GPU type and model family | 18 | 1.33× | 2.69× | 16 | 13 |
| GPU generation and model family | 18 | 1.42× | 2.69× | 15 | 5 |

Typical error is the geometric mean of the larger of each ratio and its reciprocal. Each run has equal weight. The output includes every ratio and compares the default and compute-only methods on the same supported runs. Cases with no eligible reference are listed separately. Scaling by peak compute alone ignores model size when transferring across families.

The joint test overpredicted H100 NVL interactive Llama 2 70B in Offline mode by a factor of 2.16. It predicted only 46% and 37% of measured energy for B200 Llama 3.1 405B in Offline and Server modes. The joint geometric prediction-to-measurement ratio of 1.02 hides these opposing errors. These tests reuse the same nine pairs and two model families. They probe throughput transfer only. They cannot establish independent validation of the power model.

## Compare a meter export directly

Prepare the [server meter export](../server_meter/README.md). Add the actual hardware and benchmark fields shown in [example.json](example.json) to run.json. Use the supported [case definitions](../../scripts/serving_candidate.py) and specify the per-board power cap in watts or null. Run from the checkout you want to evaluate and record the Git revision alongside the results.

```sh
python3 -m studies.validation.trial score /path/to/meter
```

The command reads the export directly. It compares three forecasts with total server AC joules divided by successful output tokens. A ratio below one means underprediction. Failed attempts and idle time stay in the numerator. The score excludes the matching configuration pair from interval calibration when present. Coverage is null for synthetic data, mismatched mean token lengths or nonzero cache counts. Inspect actual load, batch sizes, retries and token distributions before interpreting any result. Equal means cannot verify a workload distribution. Keep exports private.

## Can Gramly pick the lower-energy system?

Run the retrospective comparison offline. JSON includes individual measurements and predictions, excluded comparisons, summary errors and decision costs.

```sh
python3 scripts/no_network.py -- python3 -m studies.validation.comparison
```

The [candidate study](../../reports/Candidate%20validation.md) supplies 18 loaded eight-GPU AC measurements. Divide server watts by generated tokens per second for absolute J/token. Compare Server divided by Offline for the same GPU, workload and power cap. For systems, compare every pair of different GPU types within one workload and mode, using B divided by A in file order. Both GPUs are excluded from throughput references for each system comparison. Consequently a forecast may vary with its comparator. Unsupported pairs are listed separately for all methods.

For each row take the absolute natural log of prediction divided by measurement. For pairs both quantities are ratios. Exponentiating the average error gives the typical factor. Skill is one minus mean error divided by the reference method's mean error. Zero means equal performance, negative means worse and a perfect reference yields null skill. The reference is compute-only for absolute estimates and a ratio of one for paired changes.

| Test | Candidate typical factor | Compute-only | Default | Candidate skill |
| --- | ---: | ---: | ---: | ---: |
| Absolute, 18 runs | 1.328× | 1.340× | 3.904× | 2.9% |
| Mode, 9 pairs | 1.114× | 1.123× | 1.135× | 14.8% |
| System, 14 pairs | 1.246× | 1.235× | 1.384× | 60.2% |

All nine measured Server ratios exceeded one. The candidate predicted eight increases. The median measured increase was 9.1% and the median forecast was 4.1%. Simply predicting the median measured ratio of the other eight pairs gave 1.080× typical error and nine correct directions. This baseline uses measurements from related systems and workloads. Direction alone is a weak test here.

### Cost of a wrong choice

Select the system with lower predicted J/token. Exact predicted ties abstain. For each selection divide its measured J/token by the lower measured J/token and subtract one. Average these fractions equally over selected pairs. No selections yield null cost. The common subset includes only comparisons where all three methods chose a system.

| Method | Choices out of 14 | Wrong choices | Mean excess on all choices | Mean excess on 12 common choices |
| --- | ---: | ---: | ---: | ---: |
| Candidate | 14 | 3 | 1.89% | 2.20% |
| Compute-only | 14 | 5 | 7.46% | 8.71% |
| Default | 12 | 1 | 0.12% | 0.12% |

The default had the largest absolute errors and the lowest average decision cost on the common subset. All three candidate mistakes involved H200 versus H100 NVL. Requiring a predicted gap of at least 1.10× retained all three mistakes in 12 choices. At 1.25× only six choices remained, all involving B200 against another system running Llama 2 70B. All six were correct. This exploratory threshold selects a narrow workload and hardware subset.

Pairs reuse runs and 12 of 14 system comparisons concern Llama 2 70B. Power caps, precision and server configurations differ. The same evidence informed model development. Small differences may be within measurement variability. These results describe loaded server energy per output token only. They cannot isolate a GPU effect, validate a routing threshold or establish savings at equal latency and task quality. Test any proposed decision rule on new metered systems before adoption.

## Review a candidate for reporting or routing

Run the four throughput exclusions against the pinned measurements.

```sh
python3 scripts/no_network.py -- python3 -m studies.validation.review
```

| Exclusion | Candidate absolute | Candidate mode | System pairs scored | Candidate system | Default system | Mean excess on shared choices, candidate / default |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU type | 1.328× | 1.114× | 14/14 | 1.246× | 1.384× | 2.20% / 0.12% |
| GPU generation | 1.289× | 1.097× | 8/14 | 1.172× | 1.233× | 4.40% / 0.24% |
| GPU type and model family | 1.334× | 1.109× | 14/14 | 1.246× | 1.384× | 2.20% / 0.12% |
| GPU generation and model family | 1.420× | 1.130× | 8/14 | 1.172× | 1.233× | 4.40% / 0.24% |

All folds score 18 runs and nine mode pairs. Excluding both endpoint generations leaves no references for six Hopper versus Blackwell pairs. This removes every recommendation at 1.25×. Even with GPU type exclusion alone, the candidate abstains on all eight pairs outside the original B200 Llama 2 70B subset. Zero recommendations leave accuracy and regret unknown.

For same-mode systems the shared reference efficiency cancels in the predicted ratio. Changing the reference family cannot independently confirm that ranking. The generation rows also change the mix of scored comparisons. Compare methods within each row.

### Proposed criteria

- **Reporting** requires lower typical absolute error than the default. Review worst errors by workload before adoption.
- **Comparisons** require lower typical ratio error than the default separately for mode changes and system changes.
- **Routing** requires a recommendation wherever the default chooses, with no increase in wrong choices or mean excess on those shared pairs. Review additional choices separately using the all-choice totals. The 1.25× rule faces the same default at its usual threshold. A null screen means insufficient evidence.

These numerical screens are exploratory. Before promotion, freeze the candidate and thresholds, record the revision, and repeat the relevant checks on independent metered workloads across hardware and model families. Check latency, task quality and measurement uncertainty separately. No screen changes production settings.

### Use fresh measurements

Pass one [meter export](#compare-a-meter-export-directly) per configuration in a matched experiment. Include different GPUs for the same workload and mode, and both modes per GPU for mode comparisons. Run replicates separately. Keep inputs and JSON output private.

```sh
python3 scripts/no_network.py -- python3 -m studies.validation.review /path/to/run-a /path/to/run-b
```

Exports replace all pinned AC outcomes. Throughput references remain frozen. The review rejects duplicate run IDs or cases, synthetic runs, cached tokens and mismatched mean lengths. It cannot establish independence, matched task distributions or meter quality. Verify those before interpreting the results.
