# Do we rank two GPUs correctly when they run the same model?

**Usually, if both are equally loaded: 78% to 95% of pairs. If their load differs, 55% to 61%, not far from a coin toss.** Hosts do not publish their load, so the router is right to be cautious. No estimates or picks change here.

Two hosts running one model share some of our error, such as a wrong guess about the model. Shared error cancels when we compare them. Here we measure how much is shared, and whether it would let the router make more picks.

## At the same load

| Readings | Used to fit? | Pairs ranked correctly | Models | Average per model | Error shared |
|---|---|---:|---:|---:|---:|
| ML.ENERGY, dense models, H100 against B200 | Yes | 48 of 57 (84%) | 9 | 88% | 0.74 |
| ML.ENERGY, mixture-of-experts, H100 against B200 | Yes | 56 of 72 (78%) | 4 | 82% | 0.60 |
| InferenceX, mixture-of-experts, nine GPU types | Yes | 81 of 96 (84%) | 6 | 85% | 0.29 |
| MLPerf chat runs, whole server | No, but informed the design | 19 of 20 (95%) | 2 | 75% | 0.05 |

Same load means the same limit on requests at once (ML.ENERGY), the middle of each test's settings (InferenceX), or a full server (MLPerf). Error shared is the correlation between the two errors: 1 means they cancel completely, and 0 means they do not cancel at all.

## At different loads

| Readings | Used to fit? | Pairs ranked correctly | Models | Average per model | Error shared |
|---|---|---:|---:|---:|---:|
| ML.ENERGY, dense models, H100 against B200 | Yes | 173 of 314 (55%) | 9 | 54% | -0.18 |
| ML.ENERGY, mixture-of-experts, H100 against B200 | Yes | 230 of 393 (59%) | 4 | 58% | -0.16 |
| InferenceX, mixture-of-experts, nine GPU types | Yes | 117 of 192 (61%) | 6 | 61% | -0.59 |

For ML.ENERGY this covers every pair with different limits from 16 to 256 requests at once. For InferenceX it sets the lower quartile of one GPU's settings against the upper quartile of the other's. That pushes the two errors apart, which is why its shared figure is so low.

The estimate does not know the load, so load adds a separate error to each side. The shared part no longer helps.

## Would sharing error give more picks?

The router makes no pick for any of the 17 models in the [audit](Router%20baseline%20audit.md). For 3 of them there is only one host, listed at several prices, so there is nothing to choose: `meta-llama/llama-4-scout`, `qwen/qwen-2.5-72b-instruct`, `qwen/qwen3-30b-a3b`. For the other 14 we changed two assumptions:

| Assumption | Models that pass the score | Also safe from moderate load |
|---|---:|---:|
| Nothing shared, locations as published | 0 of 14 | 0 of 14 |
| 74% shared, the most we measured | 0 of 14 | 0 of 14 |
| All shared | 0 of 14 | 0 of 14 |
| Nothing shared, locations known | 3 of 14 | 3 of 14 |
| 74% shared, locations known | 5 of 14 | 4 of 14 |
| All shared, locations known | 12 of 14 | 4 of 14 |

- **Cancelling energy error alone gives 0 picks, even if all of it cancels.** What remains is where the hosts run.
- **Knowing where hosts run is not enough either.** It gives 3 on its own, and 4 with the most sharing we measured.
- **So the missing facts are location and load.** Hosts would need to publish both.

Known location means each host really is at our middle grid figure. The load rule asks for a lead bigger than the spread in our readings at moderate load. The replay skips the router's other checks, such as different precision, so real picks could be fewer.

## What this cannot show

- **A success rate for the router.** Its hosts differ in software, precision and region as well as GPU. Nobody has metered two of them on the same work.
- **A blind test.** We fitted the GPU sets, so new pairs may do worse. The MLPerf pairs cover only a few servers, compared with each other several times.
- **Many separate cases.** ML.ENERGY only compares H100 with B200, and our estimate always puts the B200 lower. Those pairs mostly test that one call.
- **Ties.** Pairs we estimate as equal are left out, such as H100 against H100 NVL.

Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_pairs.py --write`. Sources and licences are in [`DATA_LICENSES.md`](../DATA_LICENSES.md).
