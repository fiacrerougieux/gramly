# How often our ranges hold the reading

Our GPU energy ranges held 64% to 94% of the GPU readings we used to fit them. The ML.ENERGY groups are chats with a limit of 16 to 256 requests at once. With every task and limit counted, they fall to about 52% to 73%. **On GPU readings we did not fit, they held 64%.** On busy whole servers they held 1 of 21. No estimates change here.

Runs on one server, or settings of one model, tend to miss together. So we also count each model or server once.

## The default range

| Test | Used to fit? | Readings inside | Groups | Average share per group | Groups all inside | Groups all outside |
|---|---|---:|---:|---:|---:|---:|
| ML.ENERGY, dense models, H100 GPU | Yes | 59 of 64 (92%) | 9 models | 91% | 5 | 0 |
| ML.ENERGY, dense models, B200 GPU | Yes | 40 of 51 (78%) | 9 models | 78% | 0 | 0 |
| ML.ENERGY, mixture-of-experts, H100 GPU | Yes | 34 of 53 (64%) | 4 models | 66% | 0 | 0 |
| ML.ENERGY, mixture-of-experts, B200 GPU | Yes | 24 of 27 (89%) | 3 models | 89% | 1 | 0 |
| InferenceX, mixture-of-experts, GPU | Yes | 61 of 65 (94%) | 6 models | 91% | 3 | 0 |
| SweetSpot, 7B and over, H100 GPU | No, predicted first | 155 of 245 (63%) | 5 models | 63% | 0 | 1 |
| Tsinghua benchmark, GPU | No, but seen before scoring | 18 of 24 (75%) | 12 models | 75% | 8 | 2 |
| MLPerf chat runs, whole server | No, but informed the design | 1 of 21 (5%) | 6 servers | 4% | 0 | 5 |

SweetSpot models under 7B are left out. We changed the formula because of those readings, so they no longer test it. The frozen prediction held 61 of 392 of them ([report](SweetSpot%20GPU%20validation.md)).

## Where the 12 of 18 came from

The [hybrid experiment](Hybrid%20validation.md) gave ranges meant to hold 90% of readings, and they held 12 of 18. The runs come from 5 servers, so this is not 18 separate tests.

| Server | Runs inside |
|---|---:|
| Fujitsu PRIMERGY CDI (H100 NVL) | 2 of 6 |
| Lenovo SR680a V3 B200 | 2 of 2 |
| Lenovo SR780a V3 B200 | 4 of 4 |
| NVIDIA DGX-H100 | 0 of 2 |
| NVIDIA H200-SXM x8 | 4 of 4 |

Every miss is Llama 2 70B on an H100 server. Those servers had the narrowest ranges, because the errors on the other GPUs were smaller. It is one repeated failure on one GPU family, and not six chance misses.

## A simple range from few servers

For each server we average the error of its runs. We leave one server out, take the average and spread of the others, and use a Student t range, which is wider than a normal one when there are few servers. Then we see if the server left out falls inside.

| Estimate and range | Runs inside | Server averages inside | Average width, high ÷ low |
|---|---:|---:|---:|
| Loaded-server forecast, t range | 20 of 21 | 6 of 6 | 2.3× |
| Loaded-server forecast, normal range | 17 of 21 | 6 of 6 | 1.8× |
| Default, t range | 17 of 21 | 5 of 6 | 7.9× |
| Default, normal range | 15 of 21 | 5 of 6 | 4.3× |

With all 6 servers, the average reading on a new busy server would be 0.89 to 1.97 times the loaded-server forecast, or 0.10 to 0.70 times the default. The forecast needs to know the GPU, the workload and that the server is full.

This is a first check, and not a guarantee. The range is for a server's average, so single runs can fall outside it more often. We had seen these runs when we designed the forecast. The servers also share GPUs, models and software, so they are less varied than the number suggests.

## What 6 servers cannot show

- **A 90% range without assuming a distribution.** Taking the largest error from 6 servers gives at most 86%, if a new server is like the old ones. With 9, that average reaches 90%. To be 95% sure that a range really holds 90%, it takes 29.
- **Whether a range works.** If ranges meant to hold 90% really held two thirds, it would take 19 independent servers to notice four times in five. If they held 75%, it would take 40.
- **Anything about new kinds of hardware or quiet servers.** All of these are busy eight-GPU NVIDIA machines.

One more server tells us more than more runs on these.

Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_ranges.py --write`. Sources and licences are in the linked reports and [MLPerf power validation](MLPerf%20power%20validation.md).
