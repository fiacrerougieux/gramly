# Which serving data improve inference energy estimates?

## Measured energy and latency

Across 11 matched configurations, increasing the sequence cap from 16 to 64 reduced GPU joules per output token by a median **54.1%** and increased median inter-token time by **60.4%**. These are steady-state measurements under load. A larger batch can save energy while making the user wait longer between tokens.

Each row holds checkpoint, task, precision, GPU count and tensor parallelism fixed. Ratios below one mean less energy or less time. The first two columns of ratios average over chips geometrically. The last two show the hardware comparison at each cap.

| Checkpoint | Task | Precision | GPUs / TP | J/token 64÷16 | ms/token 64÷16 | B200÷H100 J at 16 | B200÷H100 J at 64 |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3-14B | gpqa | bf16 | 1/1 | 0.442 | 1.299 | 1.459 | 1.042 |
| Qwen3-14B | lm-arena-chat | bf16 | 1/1 | 0.419 | 1.518 | 1.000 | 0.998 |
| Qwen3-235B-A22B-Instruct-2507 | lm-arena-chat | bf16 | 8/8 | 0.459 | 1.675 | 1.078 | 1.062 |
| Qwen3-30B-A3B-Instruct-2507 | lm-arena-chat | bf16 | 1/1 | 0.461 | 1.716 | 1.099 | 1.124 |
| Qwen3-8B | gpqa | bf16 | 1/1 | 0.493 | 1.568 | 1.772 | 0.983 |
| Qwen3-8B | lm-arena-chat | bf16 | 1/1 | 0.470 | 1.869 | 0.987 | 1.028 |
| gemma-3-12b-it | lm-arena-chat | bf16 | 1/1 | 0.457 | 1.567 | 0.943 | 0.855 |
| Llama-3.1-8B-Instruct | lm-arena-chat | bf16 | 1/1 | 0.453 | 1.604 | 0.922 | 0.930 |
| gpt-oss-120b | gpqa | mxfp4 | 1/1 | 0.534 | 1.921 | 0.647 | 0.675 |
| gpt-oss-120b | gpqa | mxfp4 | 2/2 | 0.497 | 1.650 | 0.746 | 0.692 |
| gpt-oss-20b | gpqa | mxfp4 | 1/1 | 0.437 | 1.541 | 0.806 | 0.780 |

The smallest observed average batch was 92.2% of its cap. Average output lengths differed by up to 10.7% within a panel. The workload category is matched, but individual prompts and answers may differ.

### Sensitivity to the chosen caps

| Caps | Complete panels | Median J ratio | Median time ratio | Median B200/H100 J ratio | Larger absolute batch effect |
|---|---:|---:|---:|---:|---:|
| 8 to 32 | 15 | 0.397 | 1.429 | 0.995 | 15/15 |
| 16 to 64 | 11 | 0.459 | 1.604 | 0.999 | 11/11 |
| 32 to 128 | 6 | 0.513 | 1.812 | 0.919 | 6/6 |
| 64 to 256 | 6 | 0.608 | 1.856 | 0.908 | 6/6 |

Each comparison needs all four measurements. Hardware effects average the B200/H100 ratios geometrically over both caps. The last column compares absolute log ratios. The available panels differ between rows. These contrasts depend on the chosen ranges and do not estimate production variance.

### If each GPU can choose its own batch

| Median inter-token limit | Same caps available, B200/H100 J | B200 lower | Different selected caps | All available caps, B200/H100 J |
|---|---:|---:|---:|---:|
| 20 ms | 0.688 | 5/5 | 4/5 | 0.733 (5 pairs) |
| 40 ms | 0.803 | 7/8 | 2/8 | 0.555 (8 pairs) |
| 80 ms | 0.858 | 7/8 | 0/8 | 0.564 (8 pairs) |

For each chat configuration, restrict the menu to caps tested on both chips before filtering by latency. Choose the lowest measured J/token below or at the specified ceiling for each GPU, then take the median ratio across eligible pairs. The last column allows unequal menus. A wider sweep can exaggerate apparent hardware savings. These best observed settings exclude queue time, time to first token and tail latency.

## Check of the current H100 formula

| Sequence cap | Rows | Median predicted/measured J with default | Median predicted/measured J with cap |
|---|---:|---:|---:|
| 16 | 11 | 0.400 | 0.979 |
| 32 | 11 | 0.617 | 0.943 |
| 64 | 9 | 1.005 | 1.005 |
| 128 | 9 | 1.314 | 0.967 |
| 256 | 7 | 1.681 | 1.015 |

This in-sample diagnostic runs the shipped dense_decode_j function without refitting. Ratios below one indicate underestimated energy. This H100 kernel includes a reference prompt allowance. The full dashboard also applies context, hardware and site adjustments.

## Does learning the sequence cap improve predictions?

Hold out all checkpoints from one publisher at a time. Refit the two coefficients of Gramly’s dense GPU formula on the other publishers separately for each chip. The same fit predicts each held-out row twice, first assuming the default cap of 64, then using the recorded cap. Use dense chat sweeps at caps 16–256, including configurations that have no match on the other chip.

| GPU | Held out | Checkpoints | Rows | Error with default | Error with cap |
|---|---|---:|---:|---:|---:|
| H100 | Qwen | 3 | 23 | 1.456× | 1.128× |
| H100 | google | 2 | 13 | 1.566× | 1.253× |
| H100 | meta-llama | 4 | 28 | 1.529× | 1.185× |
| H100 | All folds | 9 | 64 | 1.512× | 1.180× |
| B200 | Qwen | 3 | 17 | 1.628× | 1.207× |
| B200 | google | 2 | 10 | 1.589× | 1.264× |
| B200 | meta-llama | 5 | 24 | 1.687× | 1.165× |
| B200 | All folds | 10 | 51 | 1.649× | 1.197× |

Error is exp(mean absolute log prediction/measured ratio), weighted equally by checkpoint, then equally by row within each checkpoint. A perfect estimate scores 1×. Fit GPU joules per output token as P × (a × bytes per weight / cap + c) by relative least squares, where P is billions of parameters. This tests the value of batch information in the model form. The same benchmark informed the original formula, so this is internal cross-validation. It does not independently validate the shipped whole-server multipliers.

## Limits and next measurement

Capture actual active sequences over time alongside tokens, precision, power and latency. Measure GPU energy and AC input simultaneously, including idle intervals. No paired wall readings are available here. No inference about B300s, cooling, emissions or successful tasks follows from these GPU ratios. Multiple panels reuse checkpoints and no independent run repeats are available, so the counts are descriptive.

[ML.ENERGY v3](https://github.com/ml-energy/leaderboard/tree/2bdd007/public/data/models), [local snapshot](../data/mlenergy_v3.json), 453 rows, 1 flagged artefact excluded. 6 rows in ambiguous duplicate cells excluded. The GPU energy window includes prompt processing. The snapshot hash uses LF line endings. SHA-256 `bb4f8796ccb9a107c7d16a76a9db579cb52433433fbbc6bc633ac64d44dc1666`.

See the [independent measurement protocol](Serving%20experiment.md) for the planned external test.

Reproduce with `python3 scripts/validate_serving.py --check`. Regenerate with `--write`.
