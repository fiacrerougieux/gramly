# Share a meter reading

See your own server's energy per token next to our estimate. It takes about ten minutes of work, spread over an hour of normal traffic.

```text
Your reading   4.2 J per output token (whole server, at the wall)
Our estimate   1.4 (range 0.89 to 2.8, whole server)
```

If you share the result, it helps us correct our estimates. We never need prompts, replies or logs. We ask only for the model, the server, the software version, the date, and totals for energy, requests and tokens.

These steps use vLLM. For other software, [enter the totals by hand](#other-serving-software).

**Is the server free for 15 minutes?** [`grams-bench`](../../USAGE.md#measure-your-own-server) runs a short test for you instead, with any OpenAI-compatible server.

## 1. Describe your server

Use any computer that can reach your server's `/metrics` page. It needs Python 3.11 or later.

```sh
git clone https://github.com/fiacrerougieux/gramly.git
cd gramly
python3 scripts/share_reading.py --new reading.json
```

This asks a few short questions. For the meter type, choose the first of these you have:

| Answer | Meter | Shows |
|---|---|---|
| `wall` | A power meter or metered PDU that covers every power feed | Usually an energy total, in kWh |
| `server` | The server's own sensor | Usually watts |
| `gpu` | The GPUs' own sensors, which miss the rest of the server | Usually watts |

## 2. Take the reading

If your server runs more than one copy of the model, list every address in each `curl` command, such as `curl -sSf localhost:8000/metrics localhost:8001/metrics`. The script adds them up.

### If your meter shows an energy total

Read the meter, then run this straight away with your number:

```sh
curl -sSf localhost:8000/metrics | python3 scripts/share_reading.py reading.json --start --meter 18204.3
```

After about an hour, read it again:

```sh
curl -sSf localhost:8000/metrics | python3 scripts/share_reading.py reading.json --end --meter 18208.5
```

If your meter shows one decimal place, wait until it has moved by at least 2 kWh. In general, it should move by at least 20 of its smallest steps. You can run `--end` again later if it hasn't.

### If it shows only watts

Log the watts every 10 seconds, on the server itself, in a second terminal. For the server's sensor:

```sh
while sleep 10; do echo "$(date +%s) $(sudo ipmitool dcmi power reading | awk '/Instantaneous/ {print $4}')"; done | tee watts.txt
```

For the GPU sensors, added together:

```sh
while sleep 10; do echo "$(date +%s) $(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | awk '{s += $1} END {print s}')"; done | tee watts.txt
```

The GPU command counts every GPU in the server. If the model uses only some, add `-i 0,1,2,3` with their numbers.

Each line should show a time and a number of watts. When it does, save the start:

```sh
curl -sSf localhost:8000/metrics | python3 scripts/share_reading.py reading.json --start
```

After about an hour, save the end while the log is still running. Then stop the log with Ctrl+C. If you log on another computer, copy `watts.txt` over just before this step.

```sh
curl -sSf localhost:8000/metrics | python3 scripts/share_reading.py reading.json --end --watts watts.txt
```

### If you already run Kepler or NVIDIA's DCGM exporter

Both count the GPUs' energy for you, so there is no log to keep. In step 1, answer `gpu` for the meter type. Use the exporter on the server that runs the model.

| Exporter | Counter | Unit to enter in step 1 |
|---|---|---|
| DCGM exporter 4.9 or later | `DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` | `J` |
| DCGM exporter, older | `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION` | `mJ` |
| Kepler 0.11.4 or later, with `--experimental.gpu.enabled=true` | `kepler_node_gpu_joules_total` | `J` |

This adds up the counter for every GPU. Change the counter's name, and the port if yours differs (DCGM usually uses 9400, Kepler 28282):

```sh
curl -sSf localhost:9400/metrics | awk '/^DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL[{ ]/ {s += $NF} END {printf "%.0f\n", s}'
```

Use the number it prints as `--meter`, just as for an energy total. The result covers every GPU in the server, so enter them all in `chips_on_meter`.

### If you have a wall meter and GPU sensors

Take both over the same hour, with one reading file for each. Together they show how much of the server's power the GPUs miss, which we can rarely measure.

## 3. Check and send

Saving the end also shows your result, with a few things to check. Nothing is sent. To share it, choose one:

- **In private:** email the text it prints to [gramly.research@gmail.com](mailto:gramly.research@gmail.com). We will see your address, but we publish nothing until you agree to the exact numbers and wording.
- **In public:** open the link it prints. Our form opens with your numbers in it, and shows your GitHub name. You choose the meter type and a licence for the numbers.

To see the result again, run `python3 scripts/share_reading.py reading.json`.

## Other serving software

Answer the questions in step 1. Then fill in `start` and `end` in `reading.json` from your software's counters:

```json
"start": {
  "time": "2027-01-15 14:00",
  "meter": 18204.3,
  "requests": 512340,
  "input_tokens": 498112004,
  "cached_input_tokens": "unknown",
  "output_tokens": 121909331,
  "requests_running": 18
},
```

Do the same for `end`. `requests` means finished requests, and `input_tokens` includes cached ones. If you have only totals for the hour, keep both times, put 0 for the other `start` values and put the totals under `end`.

If your sensor shows only watts, leave `meter` as `null` and put the average for the hour in `average_watts`.

Then see your result:

```sh
python3 scripts/share_reading.py reading.json
```

## A longer test

The [short server test](SHORT_TEST.md) takes three readings in an afternoon on a server nobody else is using. It shows how much your energy per token changes with load.
