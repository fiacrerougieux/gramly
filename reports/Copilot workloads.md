# What a coding session looks like in the Copilot release

[Explore the data offline](https://fiacrerougieux.github.io/grams-per-token/copilot.html) · [Methods and reproduction](../studies/copilot/README.md) · [Facility checks](../studies/facilities/README.md) · [Server pilot](../studies/server_meter/README.md)

**The 90% cache share in Gramly’s example is plausible for a long coding session.** One user turn can trigger many model calls. The public trace reports token counts and timing only, so this study cannot validate the electricity estimates or infer the actual serving hardware.

## How typical is the Gramly example?

The public [Copilot release](https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026) covers one week of non-enterprise activity, 1–7 June 2026. We counted 301,026 distinct sessions, 1,189,581 user turns and 9,310,255 model calls. The median session had **two user turns and 11 model calls**. The mean was 3.95 turns and 30.93 calls. The busiest 10% by observed prompt volume accounted for 64.4% of recorded input among sessions with token reports.

| Measure | Gramly example | Median across complete sessions | Median across complete sessions with 40 calls |
|---|---:|---:|---:|
| Sessions | One illustration | 207,295 | 1,069 |
| User turns | Unspecified | 1 | 3 |
| Calls | 40 | 10 | 40 |
| Prompt tokens | 800,000 | 240,691 | 1,592,504 |
| Output tokens | 12,000 | 5,770 | 14,445 |
| Uncached prompt tokens | 80,000 | 68,348 | 143,284 |
| Session cache share | 90% | 82.0% | 90.8% |

Each median describes a separate distribution. Combining medians cannot reconstruct a real session. Among 40-call complete sessions the example prompt total is below even the 10th percentile of 837,078 tokens. Only 68 sessions met both token totals within ±25% and had exactly 40 calls with full reporting. Their median cached share was 89.9%. These are workload comparisons across anonymised models. They do not establish a MiniMax-specific cache rate.

## What does the 85.7% figure mean?

Across 9,054,995 calls with usable counters, 540.950 billion of 631.396 billion prompt tokens were cached. This token-weighted share was **85.7%**. Among the 271,931 sessions with positive observed input, the median share was 83.1%, and the average giving each session equal weight was 67.7%. Only 30.5% reached 90% reuse.

One-call sessions had 19.3% reuse by token volume. Sessions above 100 calls had 89.0%. For consecutive calls with the same model label, estimated gaps under two minutes had 90.7% reuse, falling to 58.0% at 2–10 minutes and 9.6% at 30 minutes or more. Over 2.66 million adjacent calls had overlapping implied times and were treated separately. These observations alone cannot establish an expiry rule.

## Which shortcut works on the weekend?

Using weekday data for the fitted assumptions, we tested 19,424 weekend sessions with positive observed input. They contained 5.93 billion recorded uncached tokens. The last column weights each session equally.

| Cache assumption | Error in total predicted uncached input | Mean absolute error in session cache share |
|---|---:|---:|
| Fixed 50% | +338.7% | 36.9 percentage points |
| Fixed 90% | −12.3% | 24.4 points |
| Weekday token-weighted share, 85.4% | +28.0% | 23.8 points |
| Weekday share by session call count | +21.6% | 16.7 points |

Fixed 90% came closest on total volume. Grouping by call count gave the lowest mean absolute error per session, with a similar pattern among complete records. This single weekend has a different traffic mix. Use these results to design examples and test sensitivity. The estimator still needs actual server measurements to link tokens to electricity.

## Data quality

All seven archive hashes matched the release. Raw session, turn and call counts matched the [dataset card](https://github.com/Azure/AzurePublicDataset/blob/master/analysis/GitHubCopilotCodingAgents/DATASET_CARD.md). The three raw token sums matched at published precision. We excluded 255,260 calls with missing counters from token sums, including 174 partially populated calls. Of the excluded calls, 131,590 were marked successful. The 207,295 complete sessions are a selected subset. Observed totals for other sessions can understate their actual use.

An independent [label count](../studies/copilot/results/labels.csv) found 37 labels beginning with “Model ”, including “Model Other”, plus a separate “tool-model” label. This accounts for the difference between the card's 37 and our literal count of 38. None of the 111,315 tool-model calls reported a cached count. They included 109,280 successful calls, accounting for 83% of successful calls with missing counters. The omissions cluster by label. Treating them as cache misses would distort the comparison. We kept all labels in the call counts and did not infer model identities.
