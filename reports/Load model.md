# An experimental load model

Our default gets quiet servers far too low and busy benchmark servers far too high. This is a test of one simple formula that might fix both. **It is not in the calculator or any default yet**, and it needs to know the throughput.

## The formula

Server power = idle power + (1 − idle ÷ busy) × default estimate, and never more than busy power.

The default takes the whole power of a busy server and spreads it over the tokens, so part of it is idle power already. We take that part out, then add the idle power back once. The upper limit is there because a server can't draw more than it does at full load.

Nothing is fitted to energy per token. Idle power is the median of quiet hours in the first 7 days (2,527 W). Busy power is what the estimator already assumes for eight H100s (7,702 W).

## Against constant power on the metered server

The rule was set before running it: beat constant power (2,729 W) at every load and with 20 steady users. **It does not pass.** Each cell is the typical error, then the average ratio of estimate to meter.

| Output tokens/s | Hours or runs | Constant power | Load model | Rejected: time with requests |
|---|---:|---:|---:|---:|
| Under 30 | 75 | 1.07×, 1.07 | 1.01×, 0.99 | 1.06×, 1.06 |
| 30 to 100 | 34 | 1.04×, 1.01 | 1.05×, 0.95 | 1.38×, 1.38 |
| 100 to 300 | 67 | 1.05×, 0.97 | 1.07×, 0.94 | 1.35×, 1.35 |
| Over 300 | 13 | 1.18×, 0.85 | 1.12×, 0.95 | 1.20×, 1.20 |
| All later hours | 189 | 1.06×, 1.01 | 1.05×, 0.96 | 1.22×, 1.22 |
| 20 steady users | 8 | 1.32×, 0.76 | 1.15×, 1.06 | not run |

Across later hours the load model's typical error is 0.983 times constant power's (95% interval 0.965 to 1.001, resampling whole days). Using the first 3, 10 or 14 days instead gives at most 1.05× for the load model and at least 1.06× for constant power.

The gain is small because this server's power barely moves. The other systems are the harder test.

### With 20 steady users

| Model | GPUs used | Server W | Constant ÷ server | Load model ÷ server |
|---|---:|---:|---:|---:|
| gpt_oss_120b | 2 of 8 | 3,087 | 0.88 | 1.06 |
| gpt_oss_120b | 4 of 8 | 3,406 | 0.80 | 0.96 |
| gpt_oss_120b | 8 of 8 | 4,134 | 0.66 | 0.79 |
| llama4_scout | 2 of 8 | 2,940 | 0.93 | 1.28 |
| llama4_scout | 4 of 8 | 3,359 | 0.81 | 1.17 |
| llama4_scout | 8 of 8 | 4,101 | 0.67 | 0.93 |
| qwen3_vl_235b | 4 of 8 | 3,656 | 0.75 | 1.24 |
| qwen3_vl_235b | 8 of 8 | 4,481 | 0.61 | 1.11 |

The load model is closer in 7 of 8 runs. It reads high when only two GPUs are working, because it doesn't know how many are in use.

## On other systems

Here we keep the idle share from the first server (33% of busy power) and change nothing else. Always busy means the server draws its full power whatever it is doing.

| System | Runs | Default | Always busy | Load model |
|---|---:|---:|---:|---:|
| Two RTX PRO 6000 GPUs, server sensor | 10 | 3.16×, 0.32 | 1.54×, 1.54 | 1.35×, 0.78 |
| Dell PowerEdge XE9680, AC meter | 2 | 3.19×, 3.19 | 1.34×, 1.34 | 1.34×, 1.34 |
| Fujitsu PRIMERGY CDI (H100 NVL), AC meter | 6 | 5.05×, 5.05 | 1.01×, 0.99 | 1.01×, 0.99 |
| Lenovo SR680a V3 B200, AC meter | 3 | 5.96×, 5.96 | 1.01×, 1.01 | 1.01×, 1.01 |
| Lenovo SR780a V3 B200, AC meter | 4 | 1.78×, 1.78 | 1.11×, 1.11 | 1.11×, 1.11 |
| NVIDIA DGX-H100, AC meter | 2 | 3.26×, 3.26 | 1.31×, 1.31 | 1.31×, 1.31 |
| NVIDIA H200-SXM x8, AC meter | 4 | 5.15×, 5.15 | 1.24×, 1.24 | 1.24×, 1.24 |
| All 21 MLPerf runs | 21 | 3.90×, 3.90 | 1.13×, 1.12 | 1.13×, 1.12 |

On the benchmark servers the gain comes from the upper limit. The load model reaches it in 21 of 21 runs, where it is the same as always busy. So these runs check our figure for a full server, and say little about the formula itself. What it adds is one rule that covers quiet and full servers.

On the two-GPU server it still reads low at 1 request per second (0.51 of the sensor at worst). Those GPUs draw close to full power as soon as a few requests overlap, and the formula assumes power rises in line with tokens.

## Does a busy-server correction transfer?

The calculator's busy case is the range of these MLPerf readings divided by our default. To see if that carries over to a new system, we leave one out, take the range and a single correction factor from the other five, and test on the one we left out.

| System left out | Runs | Default | Corrected | Runs inside the others' range |
|---|---:|---:|---:|---:|
| Dell PowerEdge XE9680 | 2 | 3.19×, 3.19 | 1.22×, 0.82 | 2 |
| Fujitsu PRIMERGY CDI (H100 NVL) | 6 | 5.05×, 5.05 | 1.58×, 1.42 | 4 |
| Lenovo SR680a V3 B200 | 3 | 5.96×, 5.96 | 1.73×, 1.73 | 3 |
| Lenovo SR780a V3 B200 | 4 | 1.78×, 1.78 | 2.46×, 0.41 | 0 |
| NVIDIA DGX-H100 | 2 | 3.26×, 3.26 | 1.19×, 0.84 | 2 |
| NVIDIA H200-SXM x8 | 4 | 5.15×, 5.15 | 1.45×, 1.45 | 4 |
| All | 21 | 3.90×, 3.90 | 1.63×, 1.04 | 15 |

Only partly. The correction helps on most systems, but on the Lenovo SR780a V3 B200 it makes things worse, and covers 0 of its 4 runs. So the busy case is an example of what meters have read, and not a correction to apply to any busy server. The other two cases come from one machine, so we can't run this test on them. The correction doesn't know the throughput and the load model does, so their errors can't be compared directly.

## What we tried and dropped

The rejected version assumes 25% of the GPUs run at full power whenever there is a request. It lost to constant power above 30 tokens/s, so we didn't take it further.

## Limits

- **Throughput is measured, not forecast.** An API customer doesn't know it, so this can't replace the default for them. Forecasting it is a separate problem.
- We had already seen all these readings when we wrote the formula, and could guess from published tables that it would do well. Only new runs can test it properly, and the [measurement pilot](../studies/server_meter/README.md) is where that happens.
- The metered server is one system, however many hours it has. So is the two-GPU server.
- Idle power on the other systems is borrowed, not measured.
- Many MLPerf runs used a power cap. We ignore it here, which makes busy power too high for them.
- The two-GPU server is scored with the H100 profile, because we have none for its GPU.

Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_load_model.py --write`. The data and its licences are in the [light load](Light%20load%20validation.md) and [MLPerf](MLPerf%20power%20validation.md) reports.
