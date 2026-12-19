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
