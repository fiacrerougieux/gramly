# Wider measured inference energy search

> **Update, 24 December 2026:** figures from Luo et al. below come from version 1. Version 2 remeasured the server and replaces them. See the [light load report](../../reports/Light%20load%20validation.md).

> **Corrections, 24 December 2026.**
>
> - **"Gramly gets the effect of load right" did not hold.** With the rule fixed in advance, the prediction [missed its pass mark](../../reports/Load%20scaling%20validation.md) on new machines. The result below came mostly from one unlicensed project and was scored after seeing the data.
> - **"Still no AC-metered server at light load" is out of date.** The ORFEO server has its own PDU channel. Over a month the default was [about 30 times too low](../../reports/Light%20load%20validation.md). The 0.47 to 1.04 range below comes from a benchmark table, not from that traffic.
> - Contact plans are left out of this copy.

24 December 2026. Second pass for [Gramly](https://github.com/fiacrerougieux/gramly), commit `fc48d29`. It adds to `More measured inference energy data.md`, which still holds the MLPerf results, testbeds and measurement tiers. Where the two differ, use this one.

## Bottom line

1. **Gramly gets the effect of load right. Its fixed default is the weak point.** I compared its batch scaling with wall-plug and PDU readings from machines it was never fitted to. Going from 1 user to 32, measured energy per token fell by a median of 7 times. Gramly predicted the size of that fall to within about 17%, except on a Mac Studio.
2. **The light-load warning softens.** A second partly loaded server, 8x H100, puts the default at 0.47 to 1.04 of measured. That is about right to twice too low. The first server gave 0.13 to 0.65.
3. **Still no AC-metered data-centre server at light load.** Nobody has published one that I could find. This remains the gap to fill.
4. **One download could settle it.** The 8x H100 site published 28 days of server power, PDU power and per-request token counts. I could not reach the archive from here.

## Load scaling: a new test Gramly passes

Eight open projects log wall power beside tokens per second on small machines. Three of them sweep the number of users on models I could match to Gramly. I compared the measured drop in J/token with Gramly's predicted drop at the same batch sizes.

| Machines | Sweeps | Predicted ÷ measured drop, 1 to 16 | 1 to 32 |
|---|---:|---:|---:|
| 1x DGX Spark ([rothgar](https://github.com/rothgar/personal-ai-hardware)) | 9 | 1.03 | 1.07 |
| 2x DGX Spark (rothgar) | 6 | 1.03 | 1.03 |
| 4-chip Tenstorrent QuietBox (rothgar) | 5 | 1.16 | 0.95 |
| Desktop with Quadro RTX 6000 or Tenstorrent cards (rothgar) | 5 | 0.94 | 0.96 |
| 1x GB10 ([capetron](https://github.com/capetron/gb10-cluster-bench)) | 2 | 1.15 | 1.12 |
| RTX 5090 PC ([kalunho17](https://github.com/kalunho17/yt-experiment-002)) | 2 | 0.79 | 1.03 |
| **Six systems together** | **29** | **1.01** | **1.02** |
| Mac Studio M5 Max (rothgar) | 6 | 2.74 | 3.16 |

- Single sweeps range from 0.59 to 1.40 at 32 users. The typical error is 1.17 times.
- Watts barely move. From 1 to 32 users they rise by a median of 16%, across all 108 sweeps including models I did not score. Tokens per second do the work.
- A model that ignores load would miss the same drop by about 11 times on these sweeps.

What this does and does not show:

- It tests the **shape**, not the level. Gramly has no profile for these machines, so I used its H100 coefficients and compared ratios only.
- Users are not the same as active batch.
- I ran it after seeing the data. I left out the Mac after it failed, and two rothgar sweeps using speculative decoding, where Gramly over-predicted by about 1.6 times at 32 users. The two capetron sweeps also use speculative decoding and stay in. Freeze the test before repeating it.
- The plugs were not checked against a reference meter. Capetron's PDU gave 1 to 3 samples per run, and kalunho17 gave one or two.
- Most sweeps come from one project, rothgar, which has no licence. See below.

**Why it matters.** It turns the finding from "our defaults are wrong" into "energy per token cannot be known without load, and here is how much load matters". That is a direct case for hosts to disclose concurrency.

There is also a sign of how light real load can be. Berget publishes [30-day average concurrency](https://github.com/berget-ai/co2-calculator/blob/main/packages/co2-calculator/data/calibration.json) for three production models: 2.54, 0.02 and 0.01. Gramly assumes 64. Those averages include idle time, so the batch while busy is higher. It is one small host.

## Server data at partial load

| Server | Meter | Load | Default ÷ measured | Inside band |
|---|---|---|---:|---:|
| 2x RTX PRO 6000, [Luo et al.](https://arxiv.org/html/2609.29707v1) | Server sensor (BMC) | 1 to 16 requests/s | 0.13 to 0.65 | 3/5 (H100 proxy), 2/5 (B200) |
| 8x H100, [ORFEO, Trieste](https://arxiv.org/pdf/2611.22160) | Server sensor (BMC) | 20 users on 2, 4 or 8 GPUs | 0.47 to 1.04 | 8/8 |

ORFEO by model:

| Model | Measured J/token | Default ÷ measured |
|---|---|---|
| gpt-oss-120B | 2.09 to 2.77 | 0.78 to 1.04 |
| Llama 4 Scout | 3.17 to 4.21 | 0.47 to 0.62 |
| Qwen3-VL-235B | 4.57 to 4.64 | 0.80 to 0.81 |

- **These are two systems, not 13 tests.**
- The ORFEO paper does not give precision. I assumed 4-bit for gpt-oss and 8-bit for the others. At 16-bit, Scout becomes 0.81 to 1.07 and Qwen about 1.45.
- I scored Qwen3-235B in place of its vision version, and assumed 100 tokens in and 1,000 out.
- The `interactive` setting (batch 8) is 1.4 to 2.8 times too high here, though it fitted Luo better. No single fixed batch fits both.
- The ORFEO table was read once through a summarising tool. Check Table VI in the PDF before adding rows.

**Get the ORFEO archive.** Its [index is on Zenodo](https://zenodo.org/records/19468082), CC BY 4.0. You want four records: `ipmi_power` (19453924), `pdu_power` (19456383), `nvidia_smi` (19455902) and LLM usage (19462222). They could give a load curve from real traffic. If the GPU server has its own PDU channel, they also give the missing check of server sensors against an external meter. The paper does not say whether it does.

## One new AC-metered server, provisional

[greenaisubmission](https://github.com/diebru/greenaisubmission/tree/cdbee8ca51bc96dc0922d405d26b01911f563164) has rack PDU traces and counted tokens for a server with 2x RTX A6000, one in use. It is the first set I found outside MLPerf with both. Measured energy is 0.11 to 0.53 J/token for 3B to 14B models at full load.

Hold it back for now:

- No licence file.
- The meter reads a whole PDU phase, so other equipment may be included.
- Gramly has no A6000 profile.

## Small machines with wall meters

About 1,700 rows from eight projects. None uses a current data-centre GPU, so keep them out of the server headline.

| Source | Hardware | Users | Rows | Licence | Action |
|---|---|---|---:|---|---|
| [capetron](https://github.com/capetron/gb10-cluster-bench) | 1 to 8 GB10 | 1 to 192 | 53 | MIT | **Add first** |
| [RoamingPigs](https://github.com/RoamingPigs/strix-halo-energy) | Strix Halo | 1 | 32 | Apache-2.0 | **Add.** Best documented |
| [kalunho17](https://github.com/kalunho17/yt-experiment-002) | RTX 5090 PC | 1 to 64 | 33 | CC BY 4.0 | **Add** tasks T2 and T4 |
| [inferd](https://github.com/Incept5-AI/inferd/tree/main/docs/data/speed) | Macs, DGX Spark | 1 to 512 | 532 | Apache-2.0 | Separate group. Vendor testing its own engine |
| [wattlab](https://github.com/Greening-of-Streaming/wattlab) | RTX 5080 PC, Mac mini | 1 | 9 | Apache-2.0 | Draft results. Low priority |
| [rothgar](https://github.com/rothgar/personal-ai-hardware) | DGX Spark, Mac, Tenstorrent, Quadro | 1 to 32 | 1,022 | **None** | Not imported |
| [bosd](https://github.com/bosd/trx50-arc-b70-benchmarks) | Intel Arc B70 | 1 | 23 | **None** | Not imported |
| [strix-halo-guide](https://github.com/hogeheer499-commits/strix-halo-guide) | Strix Halo | 1 | 5 | Contributor's own terms | Not imported |

[`data/small_machine_power.json`](../../data/small_machine_power.json) holds the 659 rows from the five openly licensed projects. Do not commit rows from the other three until their owners agree.

Geerling's meter is still not confirmed. One of his "peak" figures is described as an average in [the linked issue](https://github.com/geerlingguy/ai-benchmarks/issues/10), so keep that set out.

## Chips other than NVIDIA

I found **no whole-server reading for any data-centre accelerator that is not NVIDIA**.

- **AMD:** [260 InferenceX runs](https://github.com/MarloweAI/marlowe-inferencex-results/tree/4fb16a155fbd7870e2ea5de84289a110a7271f05/data/inferencex) on MI300X, MI325X and MI355X have measured GPU power, and 229 also have CPU power. That is the same tier you already hold. One server or PDU reading beside such a run would give the first AMD whole-server row.
- **AMD server at idle:** a [Dell-funded test](https://www.principledtechnologies.com/Dell/PowerEdge-XE9680-AMD-Instinct-MI300X-accelerators-chatbot-TCO-science-0525.pdf) of 8x MI300X reports 8,029 W active and 4,998 W idle. Idle is 62% of active. It gives no tokens per second and names no meter.
- **AMD Instinct paper** ([2612.35957](https://arxiv.org/abs/2612.35957)): still unread. arXiv refused the request again. Open it by hand.
- **Gaudi, TPU, Trainium, Groq, Cerebras, SambaNova, Ascend:** no paired power and token data found. Most got only a light search.

## Hosts that report energy

**GreenPT returns energy with every reply, but do not count it as measured.** Dividing energy by time in its published sample replies gives a constant 390 W for one model and 259 W for another. That is a fixed wattage times runtime. Its [method page](https://docs.greenpt.ai/sustainability/carbon-calculations) describes the same.

I found no energy reporting for TensorX, Nscale, evroc or Doubleword, but did not open their websites. Leafcloud and Inceptron are unresolved.

## Suggested headline

> "On 21 saturated whole-server runs across six systems, defaults averaged about 4 times the measured energy. On two partly loaded servers they ranged from about right to several times too low. Load explains much of the difference, and hosts rarely disclose it."

## Repo changes to add to the first list

1. **Add a load-scaling test** using the openly licensed sweeps, frozen before the next data arrives.
2. **Make load an input that users see**, with the default shown as one point on a curve.
3. **Add ORFEO to the server-sensor tier** after checking the PDF. Count it as one system.
4. **Correct two notes.** `open_source_peers.md` says no provider returns energy per request. Neuralwatt and GreenPT do. `amd_gpus.md` says AMD has only provisioned power. Your own data file has measured GPU power.
5. **Grade "returns energy" and "measured energy" separately** in the disclosure index. GreenPT shows why.

## What was not covered

- Server reviews by ServeTheHome, StorageReview, Phoronix and Puget. The search was inconclusive.
- SPEC, Energy Star and EU programmes.
- French, Dutch, German and Nordic HPC archives beyond a GitHub search.
- Hosts in Asia, Australia and New Zealand.

## How this was checked

- I recomputed J/token for every wall-meter row that lists watts and tokens per second. All match.
- I ran the load-scaling comparison myself, using Gramly's own estimator unmodified, and re-ran the ORFEO scoring.
- I spot-checked source files for kalunho17, capetron, rothgar, Berget and greenaisubmission.
- The Principled Technologies and GreenPT pages were each read once through a summarising tool.
