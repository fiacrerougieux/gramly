# More measured inference energy data

> **Update, 24 December 2026:** figures from Luo et al. below come from version 1. Version 2 remeasured the server and replaces them. See the [light load report](../../reports/Light%20load%20validation.md).

> **Status, 24 December 2026.** The MLPerf runs, the server-sensor sweep and the repo changes below are done. See the [MLPerf power report](../../reports/MLPerf%20power%20validation.md) and the [light load report](../../reports/Light%20load%20validation.md). The ORFEO logs later gave an AC-metered server at light load, so "nearly used up" was too strong. Contact plans are left out of this copy.

24 December 2026. Prepared for [Gramly](https://github.com/fiacrerougieux/gramly) (`grams-per-token`), commit `fc48d29`.

## Bottom line

1. **You already have 18 metered runs, not six.** Another 17 sit unused in public MLPerf logs. Only 3 of those 17 are fair per-token tests.
2. **The central claim holds for saturated Llama and Mixtral servers, but "3 to 7 times" is too narrow.** On 21 runs across 6 systems the default is 3.9 times the meter on average. The 95% interval is about 2.4 to 6.0. Single runs range from 1.5 to 10 times.
3. **At light load the bias may reverse.** On the one partial-load server I found, the default is too low by about 1.5 to 8 times. This is one server, one model, a server-reported sensor and proxy hardware. It is a warning, not a result. It is also the best reason to get host data.
4. **Public data is nearly used up.** MLPerf has published no LLM power since v5.1. I found no open dataset outside it with a confirmed AC meter, counted tokens and a clear licence.
## What the measured base looks like now

Ratio is the default midpoint (batch 64) divided by measured AC joules per output token. Intervals resample whole systems, because runs on one server are not independent.

| Set | Runs | Systems | Mean ratio | Range | Inside band | 95% interval |
|---|---:|---:|---:|---|---:|---|
| README headline (MaxQ) | 6 | 2 | 4.42 | 3.05 to 7.14 | 0/6 | too few systems |
| Your existing suite | 18 | 5 | 3.90 | 1.45 to 10.17 | 1/18 | 2.4 to 5.3 |
| **Existing plus 3 comparable new runs** | **21** | **6** | **3.90** | **1.45 to 10.17** | **1/21** | **2.5 to 5.2** |
| Everything scoreable, GPT-J included | 33 | 7 | 2.30 | 0.41 to 10.17 | 9/33 | 1.5 to 3.4 |

Means are geometric. Bootstrap intervals from 5 to 7 groups are usually too narrow. A t-interval on the 6 system means gives **2.4 to 6.0**, centred on 3.8. Quote that one.

- Every scored run is a saturated 8-GPU NVIDIA server running TensorRT-LLM.
- Setting batch to each run's configured maximum cuts the ratio from 3.90 to 2.71. Batch explains part of the gap.
- Your loaded-server candidate already has a typical error of 1.33 times on the 18 runs, against 3.90 for the default. For saturated servers the fix exists. The open question is everything else.

### The 17 unused MLPerf runs

I checked rounds v3.0 to v6.1, open and closed, datacenter and edge.

| New runs | System | Default ÷ measured | Use |
|---|---|---:|---|
| Llama 2 70B Offline, Server | [Dell XE9680, 8x H100, v4.0](https://github.com/mlcommons/inference_results_v4.0/tree/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/Dell/results/XE9680_H100_SXM_80GBx8_TRT_MaxQ) | 3.48, 2.92 | **Add.** New submitter and system |
| Llama 2 70B Server (99.9 target) | [Lenovo 8x B200, v5.1](https://github.com/mlcommons/inference_results_v5.1/tree/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/closed/Lenovo/results/SR680a_V3_B200SXMx8_TRT/llama2-70b-99.9) | 5.89 | **Add.** Your importer drops it as a duplicate. It is a separate run |
| 12 GPT-J runs | H100, H100 PCIe, H100 NVL, H200 | 0.41 to 1.39 | **Separate group.** See below |
| 2 GPT-J runs | [Desktop PC, 1x RTX 4090, v4.0](https://github.com/mlcommons/inference_results_v4.0/tree/343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef/closed/CTuning/results) | not scored | No RTX 4090 profile. Batch 1 used 3.0 times the energy per token of batch 7 |

- **Do not use GPT-J to show the default is accurate.** MLPerf runs [four beams](https://raw.githubusercontent.com/mlcommons/inference/v4.1/language/gpt-j/backend_PyTorch.py) and counts one. Two errors cancel. If beams are counted, the default is 1.3 to 4.5 times high.
- GPT-J tokens in v3.1 and v4.0 are converted at LoadGen's fixed 69 tokens per sample. They are not observed counts.
- **The meters agree.** Dell and NVIDIA ran the same GPU, model and power cap. Joules per token differ by 0.2% Offline and 4.7% Server.
- Your note that v6.0 and v6.1 have no power rows is correct.

## The light-load problem

[Luo et al. (arXiv 2609.29707v1)](https://arxiv.org/html/2609.29707v1) swept request rate on 2x RTX PRO 6000 Blackwell running Qwen3.8-27B in BF16. Gramly already uses this paper's watts for its server model. It does not use the throughput. I scored the default with both nearest profiles, because Gramly has no RTX PRO 6000 profile.

| Requests/s | Whole-server J/token | Default ÷ measured, H100 proxy | Default ÷ measured, B200 proxy |
|---:|---:|---:|---:|
| 1 | 2.955 | 0.20 | 0.13 |
| 2 | 2.125 | 0.28 | 0.17 |
| 4 | 1.147 | 0.52 | 0.32 |
| 8 | 0.935 | 0.64 | 0.40 |
| 16 | 0.920 | 0.65 | 0.40 |

The `interactive` setting (batch 8) does better: 0.85 to 2.73 on H100 and 0.53 to 1.69 on B200, with all five points inside the band.

Limits:

- The five rates are one system, not five tests.
- Power comes from the server's own sensor (BMC). The authors say they had no PDU to check it.
- The paper gives no token lengths. I assumed 500 in and 400 out.
- Gramly's host-power slope was informed by this sweep, so it is not fully independent.

**What this means for the claim.** "Defaults overestimate" is true for saturated benchmarks. It may be false for lightly loaded hosts. The stronger claim is that one fixed batch cannot cover both, and that load has to be disclosed. That supports your disclosure ranking directly.

## Other published data

| Source | Hardware | Verdict |
|---|---|---|
| [Luo et al.](https://arxiv.org/html/2609.29707v1) | 2x RTX PRO 6000 | **Use now**, in a separate BMC tier |
| [geerlingguy/ai-benchmarks](https://github.com/geerlingguy/ai-benchmarks) (MIT) | RTX cards, Radeon R9700, DGX Spark, Strix Halo, Macs | Meter not confirmed. 94 rows with watts and tokens/s. Watts are peak, single stream, so J/token leans high |
| [Yang and Armour, 2610.14389](https://arxiv.org/pdf/2610.14389) | Six platforms, incl. 8x H100 | GPU counters only. Node power not reported |
| [AMD Instinct study, 2612.35957](https://arxiv.org/abs/2612.35957) | AMD Instinct | **Unread.** Best lead for non-NVIDIA |
| [TokenPowerBench](https://github.com/chenxuniu/TokenPowerBench) | 2 GPUs, model not recorded | **Do not use for J/token** |

**Correction for the repo.** `reports/Server and facility electricity.md` describes TokenPowerBench as synchronised ground truth. I checked the release. Only 9 of 185 records have node power, as averages. There is no raw series, no PDU data and no licence file.

### Can a server's own sensor count as measured?

Yes, if labelled and kept apart from AC meters. I found no published check of these sensors against an AC meter on an H100, H200, B200 or MI300X under LLM load. One warning: in [TokenPowerBench's GH200 run](https://github.com/chenxuniu/TokenPowerBench/blob/main/docs/gh200-validation.md) all 15 sensor readings were exactly 515 W while GPU power moved. One comparison per server model would settle it.

## Testbeds

- **Grid'5000, Lyon.** The best instrumented option. `sirius` (8x A100) has [external wattmeters on all six feeds plus its own sensor](https://github.com/grid5000/reference-repository), so one visit also gives you the sensor check. Lyon also has GH200, V100 and AMD MI50 nodes.
- **Access has tightened.** [Open Access is closed](https://grid5000.fr/w/Grid5000:Open-Access). You would [need an active French collaborator](https://grid5000.fr/w/Grid5000:Get_an_account). Your repo still calls it an open testbed.
- **Chameleon (US).** Has 4x H100 nodes, but only server sensors. [Needs a US collaborator](https://github.com/ChameleonCloud/docs/blob/master/source/user/pi_eligibility.rst).

## What to ask for

The current pilot needs a decode-step logger, independent AC on every feed, and 45 runs over two days. Three tiers are easier to agree to.

| Tier | Ask | What you get |
|---|---|---|
| **1** | One dedicated node, one model, steady load for 30 minutes, three times. Plus 10 minutes loaded but idle | One valid J/token row |
| **2** | Tier 1 at light, medium and full load, plus GPU energy | Tests whether the bias reverses |
| **3** | The existing 45-run pilot | Prospective validation |

If a host will only do one extra thing, ask for **light load as well as full load**. That fills the biggest gap.

Tier 1 fields:

- Start and end time, and energy at both. Or power every 10 seconds or faster.
- Meter type, and which power supplies it covers.
- Server, GPU model and count, power cap.
- Model, precision, engine version.
- Prompt, cached and generated tokens. Failed requests. Mean running requests.
- Confirmation that nothing else ran on the node.

Three repeats on one node still count as one system.

## How many systems are enough?

Planning figures, assuming new systems vary as much as the six you have. More varied ones will need more.

| Systems | 95% interval on the mean ratio |
|---:|---|
| 6 (now) | × or ÷ 1.60 |
| 8 | × or ÷ 1.45 |
| 12 | × or ÷ 1.33 |
| 18 | × or ÷ 1.25 |

A handful more sharpens the average a little. Its real value is coverage: light load, vLLM, non-NVIDIA chips, 1 to 4 GPU servers running a chat model, and modern MoE models. None has an AC-metered row today.

## Changes to make in the repo

1. **Reword the headline.** Suggested: "On 21 saturated whole-server runs across six systems, defaults averaged about 4 times the measured energy (95% interval 2.4 to 6.0). Lightly loaded servers are largely untested and may go the other way." The six-test claim also appears in `docs/calculator.html` and `docs/tools.html`.
2. **Add the three comparable MLPerf runs.** Fix the importer so it keeps Lenovo's 99.9 run.
3. **Add GPT-J as its own group**, labelled beam search.
4. **Add a BMC tier** with the five Blackwell points, counted as one system.
5. **Fix the registry before the first host row.** `ingest_meter_export.py` accepts AC and BMC readings alike as `it`, and does not require the meter type. It has no GPU count field.
6. **Report system counts beside run counts** everywhere.
7. **Correct the TokenPowerBench and Grid'5000 descriptions.**

## How this was checked

- I recomputed mean watts for all 35 MLPerf runs from the raw meter logs. All match. The bootstrap was run twice with separate code.
- I re-read the Blackwell table and recounted the TokenPowerBench records.
- Host and testbed facts come from one reading of each linked page. Nebius and Crusoe were considered but rest on your existing notes, so they are not ranked.
- MLPerf prompt lengths and active batch are not in the logs. The scoring uses your existing assumptions.
