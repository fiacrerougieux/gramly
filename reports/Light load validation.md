# Gramly against a lightly loaded LLM server

One research server with eight H100s used **88 joules per output token** over 645 metered hours. The default estimate before fleet idle for the same traffic is 1.5, or 2% of the reading. The server had no requests in 439 of those hours and still drew about 2,526 W.

This is the reverse of the [benchmark result](MLPerf%20power%20validation.md), where busy servers used about a quarter of the default. Workload, hardware, software and allocation period also differ. The comparison cannot isolate load.

**This is one server at one research centre.** It kept three large models loaded for a few users. Do not read it as typical of commercial APIs.

## Energy per token against load

| Output tokens/s | Hours | Server W | J/token, whole server | J/token above idle | Default low / mid / high | Default ÷ whole server |
|---|---:|---:|---:|---:|---|---:|
| 0 to 1 | 39 | 2,536 | 5,075 | n/a | 0.9 / 1.4 / 4.5 | 0.00027 |
| 1 to 3 | 25 | 2,542 | 1,410 | n/a | 1.0 / 1.7 / 5.2 | 0.0012 |
| 3 to 10 | 13 | 2,559 | 428 | n/a | 1.2 / 2.1 / 6.1 | 0.0049 |
| 10 to 30 | 12 | 2,595 | 144 | n/a | 1.0 / 1.9 / 5.3 | 0.013 |
| 30 to 100 | 34 | 2,714 | 39.1 | 2.7 | 0.7 / 1.3 / 4.1 | 0.034 |
| 100 to 300 | 70 | 2,851 | 19.4 | 2.2 | 0.8 / 1.4 / 4.3 | 0.07 |
| over 300 | 13 | 3,218 | 6.9 | 1.5 | 0.8 / 1.7 / 4.7 | 0.24 |

The quiet scenario pools 117 hours into 3 rate bins. Individual hourly meter/estimate ratios span 2.56 to 99.47 (median 20.56). 58 fall outside the rounded range of pooled ratios.

From the lightest to the busiest group, server power rises by 27%. Energy per token falls because the same power is shared among more tokens.

Whole-server energy includes GPUs holding the other models. Energy above idle removes the 2,526 W estimated baseline. Other changes in server activity can enter the residual. It is omitted below 30 tokens/s, where it is smaller than the variation in idle power (2,502 to 2,560 W).

Imputing 100, 500 or 1,500 reply tokens while preserving each hourly prompt ratio gives 1.41, 1.47, 1.59 predicted J/token respectively. A 20 W baseline shift changes the monthly residual by 0.68 J/token. The log cannot identify request-level errors.

## gpt-oss-120B alone

These hours have at least 99% of output from one model. The other two models are loaded but nearly idle.

| Output tokens/s | Hours | Server W | J/token, whole server | J/token above idle | Default low / mid / high | Default ÷ whole server |
|---|---:|---:|---:|---:|---|---:|
| 0 to 1 | 26 | 2,535 | 3,981 | n/a | 0.7 / 1.0 / 3.7 | 0.00026 |
| 1 to 3 | 18 | 2,535 | 1,506 | n/a | 0.9 / 1.2 / 4.3 | 0.00078 |
| 3 to 10 | 7 | 2,548 | 397 | n/a | 1.2 / 1.5 / 5.1 | 0.0037 |
| 10 to 30 | 7 | 2,552 | 151 | n/a | 0.9 / 1.1 / 4.1 | 0.0076 |
| 30 to 100 | 27 | 2,655 | 37.9 | 1.8 | 0.5 / 0.8 / 3.1 | 0.021 |
| 100 to 300 | 56 | 2,753 | 20.0 | 1.6 | 0.6 / 0.9 / 3.3 | 0.045 |
| over 300 | 3 | 3,085 | 4.3 | 0.8 | 0.4 / 0.7 / 2.8 | 0.17 |

Qwen3-VL and Llama 4 Scout have too few single-model hours for a curve.

## The same server with 20 users

[The dataset's authors](https://arxiv.org/abs/2611.22160) also ran three models at a steady 20 users for 15 minutes each (Table VI). The default gives 0.27 to 0.82 times the reading, and is typically off by 2.00 times. That sits between the quiet hours above and the busy benchmark servers.

| Model | GPUs used | Output tokens/s | Server W | J/token | Default low / mid / high | Default ÷ server |
|---|---:|---:|---:|---:|---|---:|
| gpt_oss_120b | 2 of 8 | 1,478 | 3,087 | 2.09 | 0.4 / 0.7 / 2.9 | 0.36 |
| gpt_oss_120b | 4 of 8 | 1,502 | 3,406 | 2.27 | 0.4 / 0.7 / 2.9 | 0.33 |
| gpt_oss_120b | 8 of 8 | 1,491 | 4,134 | 2.77 | 0.4 / 0.7 / 2.9 | 0.27 |
| llama4_scout | 2 of 8 | 928 | 2,940 | 3.17 | 0.9 / 2.0 / 4.7 | 0.63 |
| llama4_scout | 4 of 8 | 1,048 | 3,359 | 3.20 | 0.9 / 2.0 / 4.7 | 0.62 |
| llama4_scout | 8 of 8 | 974 | 4,101 | 4.21 | 0.9 / 2.0 / 4.7 | 0.47 |
| qwen3_vl_235b | 4 of 8 | 800 | 3,656 | 4.57 | 1.6 / 3.8 / 9.0 | 0.82 |
| qwen3_vl_235b | 8 of 8 | 965 | 4,481 | 4.64 | 1.6 / 3.8 / 9.0 | 0.81 |

Adding GPUs barely raises output at this load, so energy per token goes up. The default does not know how many GPUs are in use. From GPU power, the server conversion gives 0.99 to 1.05 times the server's own sensor. Reply limits were 1,000 to 2,000 tokens. We assume 1,500 out and 500 in, assume the paper's token rates count output tokens, and note that Table VI's energy figures are rounded to 0.01 Wh per 1,000 tokens. This is the same server, so it adds load levels and not another system.

**The default got worse here in January 2027.** It used to take InferenceX's median over all loads, and now takes the reading at 64 requests at once. That is closer on [GPU readings at ordinary loads](Tsinghua%20GPU%20validation.md) and further off on a quiet server, where few requests share the power. The estimate for gpt-oss-120b was 0.62 to 0.83 times the reading and is now 0.27 to 0.36. Typical error over the eight runs went from 1.46 to 2.00 times.

## Totals

| Period | Hours | Measured J/token | Default | Default with idle allowance |
|---|---:|---:|---:|---:|
| All metered hours | 645 | 87.5 | 1.5 | 1.6 |
| Hours with requests | 206 | 29.4 | 1.5 | 1.6 |

The idle allowance is the estimator's fleet average. It was never meant for a server this quiet. With the median over all loads, the whole-month default was 2.2 J/token, so the shortfall was about 40 times. It is about 60.

## Why we quote different factors for this server

They all come from the same readings, but they measure different things.

| Figure | What it is |
|---|---|
| about 60× too low | All energy over all 645 hours, idle hours included, against the default for all the tokens |
| about 20× too low | The same, for the 206 hours with requests |
| 109× typical error | Every later hour with requests counts the same (189 hours), so the many hours with very few tokens dominate |
| 4.1× to 30× too low | Only hours at 30 or more output tokens/s, grouped by rate. The calculator's quiet server case uses this one |

None of these include the idle allowance.

## What a constant already gets right

Any load-aware model has to beat simple rules that know nothing about the model or the chips. We take this server's power from the first 7 days and score the 189 later hours with requests. **Every row is given the measured throughput**, so this compares watts and does not forecast demand.

- **Idle power only:** always 2,527 W, the idle median.
- **Constant power:** always 2,729 W, the average of 17 hours with requests.
- **Idle plus default:** 2,527 W plus the default estimate. This counts some idle power twice, because the default already comes from the total power of busy hardware.

Each cell is the typical error, then the average ratio of estimate to meter.

| Output tokens/s | Hours or runs | Default | Idle power only | Constant power | Idle plus default |
|---|---:|---:|---:|---:|---:|
| Under 30 | 75 | 1,436×, 0.0007 | 1.01×, 0.99 | 1.07×, 1.07 | 1.01×, 1.00 |
| 30 to 100 | 34 | 37.7×, 0.027 | 1.07×, 0.93 | 1.04×, 1.01 | 1.04×, 0.97 |
| 100 to 300 | 67 | 19.4×, 0.051 | 1.12×, 0.90 | 1.05×, 0.97 | 1.05×, 0.96 |
| Over 300 | 13 | 4.33×, 0.23 | 1.27×, 0.79 | 1.18×, 0.85 | 1.11×, 1.03 |
| All later hours | 189 | 109×, 0.0092 | 1.08×, 0.93 | 1.06×, 1.01 | 1.04×, 0.98 |
| 20 steady users | 8 | 2.00×, 0.50 | 1.43×, 0.70 | 1.32×, 0.76 | 1.27×, 1.23 |

Constant power is typically off by 1.06× on later hours, and stays between 1.06× and 1.07× if the first 3, 10 or 14 days are used instead. Idle plus default scores 1.04×, but its lead comes from hours below 100 tokens/s. With 20 steady users, constant power is off by 1.32× and idle plus default by 1.27×. Neither rule carries over to a busier load on the same machine.

So a low error on quiet hours is weak evidence for a detailed model. The [measurement pilot](../studies/server_meter/README.md) scores every model against constant power, with measured and forecast throughput kept apart.

## Server power from GPU power

The estimator converts GPU power to server power as 1,200 W plus 1.35 times GPU power. Applied to the logged GPU readings, it gives **0.983 times** the meter at the median hour (range 0.97 to 1.03). These readings were not used to fit it. This checks conversion given observed GPU watts. It cannot validate predicted GPU watts, throughput or idle allocation.

### The same conversion on a two-GPU server

[Niu et al., HotCarbon 2025](https://hotcarbon.org/assets/2025/paper-11.pdf) ran Llama 3.1 8B on two H100s with four serving engines. From GPU power alone, the conversion gives 0.91 to 1.03 times the server's own sensor.

| Engine | GPU W | Server W, sensor | Server W, estimator | Estimator ÷ sensor |
|---|---:|---:|---:|---:|
| Transformers | 566 | 1,055 | 1,065 | 1.01 |
| DeepSpeed | 586 | 1,063 | 1,091 | 1.03 |
| TensorRT-LLM | 456 | 1,003 | 916 | 0.91 |
| vLLM | 784 | 1,382 | 1,358 | 0.98 |

This is one server, so it counts once. The paper does not say whether its sensor reads AC input or how accurate it is.

**We use only the watts from this paper.** Its energy per response divided by its energy per token gives 2,454 tokens for TensorRT-LLM and 4,901 tokens for vLLM, though the test was set to 2,000. We cannot score its joules per token until that is explained.

### The same conversion on a liquid-cooled rack

[Signal65](https://signal65.com/wp-content/uploads/2026/12/Signal65-Lab-Insight_AI-Lab-Power-Monitoring.pdf) measured four liquid-cooled servers with 32 B200s for 20 minutes. The GPUs drew 30.3 kW, the servers 39.8 kW by their own sensors, and the rack 40.8 kW at its power inputs.

| Cooling assumed | Estimator, kW | ÷ server sensors | ÷ rack inputs |
|---|---:|---:|---:|
| Liquid | 42.0 | 1.06 | 1.03 |
| Air (the B200 default) | 45.7 | 1.15 | 1.12 |

The liquid profile fits. The estimator treats B200 servers as air cooled, which reads high here. This is one rack at one load. Its energy counters give 0.87 J per output token, but average power implies 1.9% more. We do not score energy per token because the report does not state the model's precision.

### The same conversion on matched air- and liquid-cooled servers

[Latif et al.](https://arxiv.org/abs/2507.16781) ran eight training jobs on two servers with eight H100s each, one air cooled and one with cold plates. None of these readings were used to set the conversion.

| Job | Air: server W, sensor | Air: estimator ÷ sensor | Liquid: server W, sensor | Liquid: estimator ÷ sensor | Saving, sensor | Saving, estimator |
|---|---:|---:|---:|---:|---:|---:|
| Mistral 7B v0.3 | 6,135 | 1.00 | 5,051 | 1.07 | 1,084 W | 720 W |
| Llama 3.1 8B | 6,193 | 0.99 | 4,975 | 1.09 | 1,218 W | 710 W |
| Mistral Nemo 12B | 6,296 | 0.99 | 5,052 | 1.09 | 1,244 W | 733 W |
| Gemma 2 27B | 6,550 | 0.99 | 5,333 | 1.07 | 1,217 W | 764 W |
| Qwen2.5 32B | 6,440 | 0.99 | 5,344 | 1.05 | 1,096 W | 761 W |
| X-CLIP | 5,975 | 0.97 | 5,890 | 0.87 | 85 W | 642 W |
| EVL | 4,444 | 0.98 | 4,053 | 0.97 | 391 W | 434 W |
| ViTA-CLIP | 7,375 | 0.99 | 5,867 | 1.09 | 1,508 W | 905 W |

**Air:** the conversion gives 0.97 to 1.00 times the sensor, and all 8 readings fall inside its range.

**Liquid:** it reads 5% to 9% high on 6 of 8 jobs, and 7 of 8 readings fall inside its range. On the five language models the liquid-cooled server drew 1,084 to 1,244 W less. The estimator expects 710 to 764 W. The gap varies a lot by job, from 85 W to 1,508 W.

We have not changed the liquid profile. It describes racks with shared 48 V power shelves, such as GB200, and this is an ordinary server with cold plates. The two servers also have different CPUs, so not all of the gap is cooling. These are training jobs, read by the server's own sensor. Pumps and chillers outside the server are not counted, so this is not the saving for the whole site.

### When one fixed multiplier fails

A common shortcut multiplies GPU power by one number. Here is that shortcut against a fixed base plus a slope, on every pair of GPU and server readings in this report except the single rack. The number is our own value for a well-loaded H100: 1.60 with air cooling and 1.47 with liquid.

Each error cell is the typical error, then the average ratio of estimate to reading.

| Readings | Pairs | Server ÷ GPU power | One multiplier | Base plus slope |
|---|---:|---:|---:|---:|
| 8x H100, air, training | 8 | 1.63 to 1.89 | 1.07×, 0.93 | 1.01×, 0.99 |
| 8x H100, liquid, training | 8 | 1.37 to 1.80 | 1.07×, 0.98 | 1.08×, 1.04 |
| 2x H100, four engines | 4 | 1.76 to 2.20 | 1.19×, 0.84 | 1.04×, 0.98 |
| 8x H100, 20 users | 8 | 1.72 to 2.26 | 1.24×, 0.81 | 1.02×, 1.02 |
| 2x RTX PRO 6000, 1 to 16 requests/s | 10 | 1.81 to 3.01 | 1.35×, 0.74 | 1.10×, 0.91 |
| 8x H100, quiet hours | 645 | 1.89 to 2.98 | 1.63×, 0.61 | 1.02×, 0.98 |

The shortcut is close on busy servers and fails on quiet ones, because the rest of the server keeps drawing power when the GPUs do little. On the liquid-cooled server the base plus slope is no better than one multiplier. Rows are not equally independent: the 20-user test and the quiet hours are the same server, and an earlier version of the RTX PRO 6000 readings helped set the slope.

## Can a server's own sensor stand in for a meter?

On these servers, yes. Across 213 server-hours, the built-in sensor (BMC) read 0.988 to 1.009 times the PDU.

| Server | Hours | Median BMC ÷ PDU | Lowest | Highest |
|---|---:|---:|---:|---:|
| dgx003 | 71 | 0.9972 | 0.9878 | 1.0071 |
| dgx004 | 71 | 0.9985 | 0.9878 | 1.0089 |
| dgx005 | 71 | 0.9960 | 0.9910 | 1.0024 |

All three are the same kind of eight-GPU H100 server. Other models need their own check. The PDU's calibration is not documented, so this shows agreement between two instruments, not accuracy.

## A second server, read by its own sensor

[Luo et al., version 2, Table III](https://arxiv.org/pdf/2609.29707v2) raised the request rate on a server with two RTX PRO 6000 GPUs. Qwen3.8-27B ran in BF16 on both and gpt-oss-20b on one. Gramly has no profile for that GPU, so we score with its two nearest.

| Model | Requests/s | Server W | J/token | Default ÷ sensor, H100 profile | Default ÷ sensor, B200 profile |
|---|---:|---:|---:|---:|---:|
| qwen3.8-27b | 1 | 1,265 | 5.529 | 0.11 | 0.07 |
| qwen3.8-27b | 2 | 1,306 | 2.870 | 0.21 | 0.13 |
| qwen3.8-27b | 4 | 1,315 | 1.622 | 0.37 | 0.23 |
| qwen3.8-27b | 8 | 1,362 | 0.904 | 0.66 | 0.41 |
| qwen3.8-27b | 16 | 1,341 | 0.896 | 0.67 | 0.41 |
| gpt-oss-20b | 1 | 804 | 3.500 | 0.10 | 0.04 |
| gpt-oss-20b | 2 | 869 | 1.917 | 0.18 | 0.08 |
| gpt-oss-20b | 4 | 902 | 1.102 | 0.31 | 0.14 |
| gpt-oss-20b | 8 | 978 | 0.590 | 0.57 | 0.26 |
| gpt-oss-20b | 16 | 1,053 | 0.315 | 1.07 | 0.48 |

The default is too low in 9 of 10 cases on the H100 profile and 10 of 10 on the B200 one, most of all at the lightest load. All ten are one system. The paper gives no token lengths, so we assume 500 in and 400 out.

From GPU power, the estimator's conversion gives 0.96 to 0.97 times the sensor for Qwen3.8-27B and 0.82 to 0.89 for gpt-oss-20b. It reads low when the GPUs draw little, because this host draws more than we assume. Version 1 of the paper informed the conversion, so this is not a fully independent test.

Version 2 remeasured the server and replaces the version 1 figures shown here before.

## Method and limits

- Power is the sum of six PDU outlets, one per power supply, read every 30 seconds. Hours need 90% coverage from all six.
- Joules per token divides summed energy by summed output tokens in each group.
- Token counts come from the API usage log. Half-minutes with GPU activity but no logged tokens within five minutes are rare (0.2% of active ones), so little traffic is missing. If another server answered some logged requests, the true energy per token is higher.
- The default is scored per hour at that hour's prompt to output ratio and a 500-token reply. The log does not mark cached prompt tokens, so all are treated as uncached.
- gpt-oss-120B is scored at 4-bit and Qwen3-VL at 8-bit, as published. Scout is scored at 8-bit because it ran on two 80 GB cards. Qwen3-VL uses Qwen3-235B's profile.
- Hours from one server are not independent. This counts as one system.
- No estimator coefficient was changed.

Source: [ORFEO dataset](https://doi.org/10.5281/zenodo.19468082), Area Science Park, CC BY 4.0, described in [arXiv 2611.22160](https://arxiv.org/abs/2611.22160). The [hourly table](../data/orfeo_llm_server.json) is rebuilt from the raw archive with `python3 scripts/refresh_orfeo.py --source DIR --download --check`.
