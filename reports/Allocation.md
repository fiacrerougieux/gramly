# Can an allocation rule reverse the ranking?

31 December 2026 · Exploratory study · [Gramly source revision](https://github.com/fiacrerougieux/gramly/tree/7064edd0e9bec907e9b377461bb10a490f73872b)

**Yes for a particular task. No for the mean of all completed tasks with fixed totals, unassigned energy and completion counts.** No eligible measured service pairs were found in the screened material. The empirical reversal rate is undefined. Abstain on routing.

| Rule | Target on A | Target on B | Lower allocation |
|---|---:|---:|---|
| Equal per attempt | 5 kJ | 6 kJ | A |
| Total tokens | 5 kJ | 6 kJ | A |
| Input plus four times output | 5 kJ | 6 kJ | A |
| Shared execution time | 7.5 kJ | 3 kJ | B |
| Attention pairs | 5 kJ | 6 kJ | A |
| Reserved slot-seconds | 5 kJ | 2.4 kJ | B |

## A controlled example

In an invented ten-second window, server A consumes 10 kJ and B consumes 12 kJ. Both start the same two jobs together. Each job has 100 prompt and 100 output tokens. The target finishes in eight seconds on A and four on B. The other job finishes in four seconds on A and eight on B. Both return the exact accepted output within eight seconds on the same assumed FP8 model revision with cold caches. The last two seconds have no requests. Both jobs share all overhead in this example.

Equal shares give the target 5 kJ on A and 6 on B. Splitting each busy second among the jobs then weighting by those seconds gives the target six of eight seconds on A and two on B. Its allocation becomes 7.5 and 3 kJ. The other job gets 2.5 and 9 kJ. No electricity changed. In general, the target ranks A lower exactly when its share on A divided by its positive share on B is below 12/10, before tolerance. Across all tasks the mean is always (meter minus unassigned) divided by successes.

Four rules favour A and two favour B. Eight of 15 unordered rule pairs disagree. This count depends on the selected rules, several of which coincide. It is not a probability. The target reserves one slot and the background job two. Attention pairs use n(n+1)/2 for n total tokens, a simple work proxy that omits most model operations.

## Stress tests

The 32 cases cross four background prompt pairs, retry on/off, shared or unassigned empty time, and 1 or 1.5 kJ empty-time energy per server inside the fixed totals. Shared cases repeat by design. The optional failed attempt consumes the target's first second, 100 input and 10 output tokens, charged once to the successful parent. The deadline stays fixed. Asymmetric mixes are sensitivity cases only.

In 24 cases eight of 15 rule pairs disagree. In eight cases five disagree when B alone has a longer background prompt. No ties in 192 comparisons under the illustrative ±1% scale ranges. Zero of 32 cases give a unanimous decision. These are dependent scenarios. No sampling interval applies.

## What the server actually recorded

ORFEO's single eight-H100 machine contributes 645 qualifying hours. For hours with at least 90% coverage from all six outlets, hourly mean inlet power times 3,600 gives 6.013 GJ in total, including 3.995 GJ in 439 hours without logged requests. Treating those hours as unassigned gives 29.38 J per output token across 68,685,881 output tokens. Pooling them across all traffic gives 87.55. The difference is an accounting choice. Empty logs cannot prove electrical idleness. Active hours retain all within-hour overhead.

Within occupied hours we divided energy by each model's token weight. Empty hours were held separately or distributed by whole-period weights. With pooling, Qwen's share rises from 13.1% to 16.4% when output tokens count four times instead of once. This measures sensitivity to a convention. No service comparison follows. Hours share one machine, so there is no independent machine interval. These data were already used by Gramly.

## What would resolve the question?

First recover existing synchronized inlet logs and anonymised attempt records at two endpoints for one matched replay. Record common UTC boundaries, meter accuracy and gaps, hardware, revision, precision, prompt hash, tokens, cache state, active intervals, utilisation, reservations, task and retry IDs, acceptance and latency. Check the paired-meter protocol before scoring. Include failures and keep the full denominator. Select the accounting rule in advance or abstain when the ordering changes. A meter alone cannot choose the rule.

To measure incremental energy, randomise insertion versus omission against the same background and observe through queue recovery. Idle subtraction alone cannot do this. Avoided emissions would additionally require both endpoints' counterfactual load and time-specific marginal grid responses. No carbon factors enter this replay.

## Evidence and reproduction

The [light load validation](Light%20load%20validation.md) uses the same [ORFEO hours](../data/orfeo_llm_server.json) from [Area Science Park](https://doi.org/10.5281/zenodo.19468082), March 2026, CC BY 4.0. The replay sums hourly estimates from 30-second PDU readings. The aggregate log lacks attempt timing, retries, cache state and task acceptance. We cannot run the other four rules on it.

The six [wall runs](Wall%20validation.md) overlap the [MLPerf results](MLPerf%20power%20validation.md). Aggregate throughput cannot recover individual execution overlap. The [traffic](Traffic%20validation.md) and [load](Load%20validation.md) studies use GPU measurements. None supplies two matched endpoint logs with inlet meters. See the [comparison method](../METHODOLOGY.md#allocation-sensitivity) and [paired measurement protocol](../studies/transfer/protocol.md).

Run from the repository root. JSON contains all 32 synthetic cases and a separate ORFEO result. The reversal rate is null when there are no measured pairs.

```sh
python3 scripts/no_network.py -- python3 -m studies.allocation.replay
python3 scripts/no_network.py -- python3 -m unittest tests.test_allocation
```
