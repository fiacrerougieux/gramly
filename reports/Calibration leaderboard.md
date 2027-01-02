# Open LLM Energy Calibration Leaderboard

*Gramly version:* `0.14.0` · *Default serving regime:* `single-node B=16-256 (default B=64)` · *Total measured runs:* **470** (18 MLPerf AC wall runs + 0 operator paired meter exports + 202 dense GPU runs + 250 MoE GPU runs).

This leaderboard evaluates Gramly and published peer methodologies head-to-head on pinned, open-licensed measurements, strictly offline. Every method is scored on the exact physical boundary of each suite (whole-server AC/IT J/output token for Suite 1; GPU-only J/output token for Suites 2 and 3) with in-sample calibration vs. out-of-sample transfer labelled explicitly.

**Scoring rule:** Typical error = exp(mean(|log(pred/measured)|)), so 0.5x and 2.0x incur identical 2.00x error. Geometric bias = exp(mean(log(pred/measured))); values < 1 underestimate and > 1 overestimate.

## Tests on readings we did not fit

These readings set none of the numbers in the default estimate, so they show how it does on servers it was not fitted to. They are not all equally independent. The MLPerf runs helped us check the server power formula and design the load cases. We had seen the Tsinghua figures before scoring them. The SweetSpot predictions were frozen before we opened the readings. Afterwards we changed the formula for models under 7B because of them, so that row scores the old estimate. Every run counts equally here.

| Test | Measures | Status | Runs | Typical error | Estimate / reading | In band |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| [MLPerf chat runs](MLPerf%20power%20validation.md) | Whole server, AC | Informed design | 21 | 3.90x | 3.90x | 1/21 |
| [Tsinghua benchmark](Tsinghua%20GPU%20validation.md) | GPU only | Seen | 24 | 1.54x | 1.03x | 18/24 |
| [SweetSpot, 7B and over](SweetSpot%20GPU%20validation.md) | GPU only | Blind | 245 | 1.60x | 1.22x | 155/245 |
| [SweetSpot, under 7B](SweetSpot%20GPU%20validation.md) | GPU only | Blind, then used | 392 | 3.57x | 3.25x | 61/392 |

The 18-run suite below is part of the 21 MLPerf runs. Suites 2 and 3 use ML.ENERGY data that we fitted the GPU formula to, so good scores there are not evidence that the estimate works elsewhere. The [dataset catalogue](../research/datasets/README.md#how-each-dataset-was-used) lists how each dataset was used.

## We need more meters

Gramly's default estimator assumes **single-node B=16-256 (default B=64)** (`--regime single_node`). On [21 busy server runs across six systems](MLPerf%20power%20validation.md) estimates before fleet idle averaged about 4 times the measured energy, with 1/21 in band. On [one lightly loaded server](Light%20load%20validation.md) they were about 60 times too low over a month (439 of 645 hours had no requests; about 20 times in active hours). Across all **18** standing whole-server AC/IT rows (18 MLPerf + 0 operator paired exports), the default sits at **3.9x typical error** (3.9x geometric bias, **1/18** in band). The benchmarks run flat out, so we need readings at other loads before we can fix the default.

| Stage | Milestone | Status | Detail |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Check the default against servers measured at the wall | `done` | We checked 6 MaxQ runs (0/6 in band, 3.05 to 7.14x high) and 12 MLPerf 5.0/5.1 AC wall runs (1/18 in band, 3.90x typical error). We also added meter checks (facility / it / gpu x request / allocated / shared_window) in router.py and private AC reconciliation in studies/server_meter/reconcile.py. |
| **Stage 2** | Get meter readings from people who run servers, at different loads | `open` | We have 0 of the 10 wall/IT windows we want in data/metered_exports.json (0 of 3 kinds of load outside benchmarks: interactive, single_node, large_ep; 0 GPU-only records kept separately). |
| **Stage 3** | Fix the default, and test it on hardware it has not seen | `blocked_on_stage_2` | Refit the default single_node (B=16-256) curve and the range for each load on wall readings. Before we change anything we keep back at least one GPU or model family to test on. |

**How operators contribute paired meter exports:**
1. Capture a drained window with `studies/server_meter/reconcile.py` or a `router.py` settlement ledger with `--metered-scope` (`facility`, `it`, or `gpu`) and `--metered-attribution` (`request`, `allocated`, or `shared_window` with `--metered-share`).
2. Validate and format the record with `python3 scripts/ingest_meter_export.py --from-reconcile <summary.json> ...` (or `--validate` after appending to `data/metered_exports.json`). State the meter type and GPU count. Only external AC meters enter the table below. GPU-only readings are retained as GPU-boundary evidence and never replace whole-server AC wall power.
3. Run `python3 scripts/no_network.py -- python3 scripts/calibration_leaderboard.py` and open a PR. The standing Observed vs Predicted table below updates automatically.

### Standing Observed vs Predicted (Whole-Server AC / IT)

| ID | Source | Regime | Scope / Attr. | Observed J/tok | Default pred (B=64) | Default band | Pred / Obs | In band |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `h100-llama2-70b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.3353 | 1.1654 | 0.744 to 2.486 | 3.48x | no |
| `h100-llama2-70b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.3815 | 1.1654 | 0.744 to 2.486 | 3.06x | no |
| `h200-llama2-70b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.2436 | 0.9906 | 0.629 to 2.130 | 4.07x | no |
| `h200-llama2-70b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.2717 | 0.9906 | 0.629 to 2.130 | 3.65x | no |
| `h200-mixtral-8x7b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.1256 | 0.8977 | 0.418 to 2.686 | 7.15x | no |
| `h200-mixtral-8x7b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.1357 | 0.8977 | 0.418 to 2.686 | 6.62x | no |
| `b200-llama3.1-8b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.0642 | 0.1300 | 0.078 to 0.229 | 2.02x | no |
| `b200-llama3.1-8b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.0700 | 0.1300 | 0.078 to 0.229 | 1.86x | no |
| `h100_nvl-mixtral-8x7b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.1318 | 1.3398 | 0.625 to 3.849 | 10.16x | no |
| `h100_nvl-mixtral-8x7b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.1338 | 1.3398 | 0.625 to 3.849 | 10.01x | no |
| `b200-llama2-70b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.1011 | 0.6191 | 0.375 to 1.156 | 6.12x | no |
| `b200-llama2-70b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.1053 | 0.6191 | 0.375 to 1.156 | 5.88x | no |
| `h100_nvl-llama2-70b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.2738 | 1.1654 | 0.744 to 2.486 | 4.26x | no |
| `h100_nvl-llama2-70b-interactive-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.3120 | 1.1654 | 0.744 to 2.486 | 3.73x | no |
| `h100_nvl-llama2-70b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.2964 | 1.1654 | 0.744 to 2.486 | 3.93x | no |
| `h100_nvl-llama2-70b-interactive-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 0.4490 | 1.1654 | 0.744 to 2.486 | 2.60x | no |
| `b200-llama3.1-405b-offline` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 6.0422 | 11.1086 | 6.659 to 19.092 | 1.84x | no |
| `b200-llama3.1-405b-server` | MLPerf AC wall | `saturated_benchmark` | `it / allocated` | 7.6588 | 11.1086 | 6.659 to 19.092 | 1.45x | yes |

## 1. Whole-Server AC Wall Power (N = 18 audited 8-GPU MLPerf runs)

18 audited 8-GPU AC wall-power runs (6 MaxQ MLPerf 4.0/4.1 runs + 12 MLPerf 5.0/5.1 runs) spanning H100, H100 NVL, H200 and B200 across dense (8B, 70B, 405B) and MoE (Mixtral 8x7B) models. These are benchmark servers running flat out, so they say little about a server with light traffic. Rows marked "precision not given" show each tool when nobody tells it how many bits the weights use. The others get the precision we assume for the chip.

| Method | Status | Typical error | Median error | Geom. bias | Within 2x | Worst | Underest. | In band |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gramly loaded-server candidate (roofline)** | cross-vendor transfer | 1.328x | 1.324x | 0.777x | 18/18 (100%) | 1.82x | 15/18 | n/a |
| **Gramly loaded-server candidate (compute-only)** | cross-vendor transfer | 1.340x | 1.419x | 0.805x | 18/18 (100%) | 1.76x | 14/18 | n/a |
| **EcoLogits (benchmark batch)** | out-of-sample | 2.126x | 1.932x | 1.591x | 9/18 (50%) | 4.15x | 2/18 | n/a |
| **EcoLogits (JOSS 2025, H100 B=64)** | out-of-sample | 2.773x | 3.050x | 2.740x | 2/18 (11%) | 4.88x | 1/18 | n/a |
| **green-ai (EcoLogits + prompt alpha=0.008)** | out-of-sample | 2.805x | 3.075x | 2.789x | 2/18 (11%) | 4.92x | 1/18 | n/a |
| **Gramly default (benchmark batch)** | out-of-sample | 3.025x | 3.085x | 3.025x | 4/18 (22%) | 5.47x | 0/18 | n/a |
| **Gramly default (B=64)** | out-of-sample | 3.904x | 3.832x | 3.904x | 3/18 (17%) | 10.17x | 0/18 | 1/18 |
| **Gramly default (B=64, precision not given: 8-bit for Mixtral and 405B, else 16)** | out-of-sample | 5.214x | 5.523x | 5.214x | 2/18 (11%) | 10.30x | 0/18 | n/a |
| **EcoLogits (B=64, precision not given: 16-bit)** | out-of-sample | 5.918x | 4.846x | 5.918x | 0/18 (0%) | 19.52x | 0/18 | n/a |
| **green-ai (B=64, precision not given: 16-bit)** | out-of-sample | 6.024x | 5.003x | 6.024x | 0/18 (0%) | 19.68x | 0/18 | n/a |
| *Diagnostic: Gramly power / measured tok/s* | diagnostic (uses target throughput) | 1.047x | 1.031x | 1.038x | 18/18 (100%) | 1.16x | 5/18 | n/a |

### Per-run AC wall comparison (J / output token)

| Run | AC measured | Gramly default | Gramly candidate | EcoLogits | green-ai | Diagnostic (meas. tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `h100-llama2-70b-offline` | 0.3353 | 1.1654 | 0.2222 | 0.9866 | 0.9945 | 0.3451 |
| `h100-llama2-70b-server` | 0.3815 | 1.1654 | 0.2298 | 0.9866 | 0.9945 | 0.3913 |
| `h200-llama2-70b-offline` | 0.2436 | 0.9906 | 0.2015 | 0.9866 | 0.9945 | 0.2613 |
| `h200-llama2-70b-server` | 0.2717 | 0.9906 | 0.2063 | 0.9866 | 0.9945 | 0.2856 |
| `h200-mixtral-8x7b-offline` | 0.1256 | 0.8977 | 0.1374 | 0.2851 | 0.2899 | 0.1347 |
| `h200-mixtral-8x7b-server` | 0.1357 | 0.8977 | 0.1364 | 0.2851 | 0.2899 | 0.1451 |
| `b200-llama3.1-8b-offline` | 0.0642 | 0.1300 | 0.0523 | 0.2672 | 0.2753 | 0.0714 |
| `b200-llama3.1-8b-server` | 0.0700 | 0.1300 | 0.0526 | 0.2672 | 0.2753 | 0.0815 |
| `h100_nvl-mixtral-8x7b-offline` | 0.1318 | 1.3398 | 0.0960 | 0.2851 | 0.2899 | 0.1303 |
| `h100_nvl-mixtral-8x7b-server` | 0.1338 | 1.3398 | 0.1000 | 0.2851 | 0.2899 | 0.1296 |
| `b200-llama2-70b-offline` | 0.1011 | 0.6191 | 0.0859 | 0.4933 | 0.4973 | 0.1019 |
| `b200-llama2-70b-server` | 0.1053 | 0.6191 | 0.0895 | 0.4933 | 0.4973 | 0.1058 |
| `h100_nvl-llama2-70b-offline` | 0.2738 | 1.1654 | 0.1699 | 0.9866 | 0.9945 | 0.2718 |
| `h100_nvl-llama2-70b-interactive-offline` | 0.3120 | 1.1654 | 0.1718 | 0.9866 | 0.9945 | 0.3160 |
| `h100_nvl-llama2-70b-server` | 0.2964 | 1.1654 | 0.1789 | 0.9866 | 0.9945 | 0.2917 |
| `h100_nvl-llama2-70b-interactive-server` | 0.4490 | 1.1654 | 0.3232 | 0.9866 | 0.9945 | 0.4452 |
| `b200-llama3.1-405b-offline` | 6.0422 | 11.1086 | 5.4028 | 6.8585 | 7.2533 | 6.4064 |
| `b200-llama3.1-405b-server` | 7.6588 | 11.1086 | 9.2686 | 6.8585 | 7.2533 | 8.3968 |

## 2. Dense GPU-Only Steady State (ML.ENERGY v3, N = 202 rows)

Measured Zeus/NVML GPU-only steady-state energy (vLLM 0.11.1, chunked prefill folded in) across dense models (8B to 70B+) on H100 and B200 over batch caps 8 to 256+. We fitted our two-term formula to the H100 dense rows, and used the B200 rows when we set the B200 factor, so none of this is a blind test.

### All dense rows (H100 + B200, all batch caps)

| Method | Status | Typical error | Median error | Geom. bias | Within 2x | Worst | Underest. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gramly two-term dense (actual batch)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.363x | 1.298x | 0.776x | 182/202 (90%) | 4.64x | 142/202 |
| **EcoLogits GPU curve (actual batch)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 1.924x | 1.794x | 0.897x | 119/202 (59%) | 8.75x | 99/202 |
| **Gramly two-term dense (blind B=64)** | in-sample (fitted on H100, B200 factor set with these rows) | 2.104x | 1.773x | 0.657x | 117/202 (58%) | 19.67x | 122/202 |
| **EcoLogits GPU curve (H100 B=64)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 2.394x | 2.252x | 1.024x | 91/202 (45%) | 15.43x | 99/202 |
| *Token-Energy Law (actual batch + measured ITL)* | out-of-sample (uses measured ITL) | 1.552x | 1.423x | 0.650x | 158/202 (78%) | 4.87x | 192/202 |

### Matched batch cap B = 64 (H100 + B200)

| Method | Status | Typical error | Median error | Geom. bias | Within 2x | Worst | Underest. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gramly two-term dense (actual batch)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.511x | 1.352x | 0.677x | 21/25 (84%) | 4.40x | 20/25 |
| **Gramly two-term dense (blind B=64)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.515x | 1.354x | 0.675x | 21/25 (84%) | 4.40x | 20/25 |
| **EcoLogits GPU curve (H100 B=64)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 1.639x | 1.601x | 1.028x | 20/25 (80%) | 3.84x | 12/25 |
| **EcoLogits GPU curve (actual batch)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 1.639x | 1.586x | 1.029x | 20/25 (80%) | 3.84x | 12/25 |
| *Token-Energy Law (actual batch + measured ITL)* | out-of-sample (uses measured ITL) | 1.441x | 1.420x | 0.702x | 23/25 (92%) | 2.07x | 23/25 |

### H100 dense (in-sample for Gramly fit) vs. B200 dense (we set the B200 factor with these)

**H100 dense (`N = 101`):**

| Method | Status | Typical error | Median error | Geom. bias | Within 2x | Worst | Underest. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gramly two-term dense (actual batch)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.177x | 1.101x | 0.901x | 98/101 (97%) | 2.76x | 55/101 |
| **Gramly two-term dense (blind B=64)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.868x | 1.635x | 0.729x | 66/101 (65%) | 6.29x | 56/101 |
| **EcoLogits GPU curve (actual batch)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 1.872x | 1.618x | 0.785x | 67/101 (66%) | 7.46x | 54/101 |
| **EcoLogits GPU curve (H100 B=64)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 2.186x | 2.057x | 0.841x | 49/101 (48%) | 9.49x | 56/101 |
| *Token-Energy Law (actual batch + measured ITL)* | out-of-sample (uses measured ITL) | 1.574x | 1.471x | 0.635x | 80/101 (79%) | 3.84x | 101/101 |

**B200 dense (`N = 101`):**

| Method | Status | Typical error | Median error | Geom. bias | Within 2x | Worst | Underest. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gramly two-term dense (actual batch)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.580x | 1.455x | 0.668x | 84/101 (83%) | 4.64x | 87/101 |
| **EcoLogits GPU curve (actual batch)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 1.979x | 1.955x | 1.024x | 52/101 (52%) | 8.75x | 45/101 |
| **Gramly two-term dense (blind B=64)** | in-sample (fitted on H100, B200 factor set with these rows) | 2.370x | 1.988x | 0.593x | 51/101 (50%) | 19.67x | 66/101 |
| **EcoLogits GPU curve (H100 B=64)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 2.622x | 2.394x | 1.246x | 42/101 (42%) | 15.43x | 43/101 |
| *Token-Energy Law (actual batch + measured ITL)* | out-of-sample (uses measured ITL) | 1.530x | 1.359x | 0.665x | 78/101 (77%) | 4.87x | 91/101 |

## 3. MoE GPU-Only Steady State (ML.ENERGY v3, N = 250 rows)

Measured Zeus/NVML GPU-only steady-state energy across 8 open-weight MoE families (DeepSeek-R1/V3.1, Llama 4 Scout/Maverick, Qwen3-30B/235B, gpt-oss-20B/120B) on H100 and B200.

### All MoE rows (H100 + B200, 8 model families)

| Method | Status | Typical error | Median error | Geom. bias | Within 2x | Worst | Underest. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gramly routing MoE (actual batch)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.448x | 1.435x | 1.117x | 219/250 (88%) | 2.98x | 103/250 |
| **EcoLogits GPU curve (actual batch)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 2.200x | 1.977x | 0.787x | 126/250 (50%) | 12.57x | 146/250 |
| **Gramly routing MoE (blind B=64)** | in-sample (fitted on H100, B200 factor set with these rows) | 2.359x | 2.306x | 1.362x | 103/250 (41%) | 8.93x | 92/250 |
| **EcoLogits GPU curve (H100 B=64)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 2.390x | 2.150x | 0.813x | 119/250 (48%) | 15.17x | 138/250 |

### Matched batch cap B = 64 (H100 + B200)

| Method | Status | Typical error | Median error | Geom. bias | Within 2x | Worst | Underest. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gramly routing MoE (actual batch)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.431x | 1.419x | 1.122x | 23/27 (85%) | 2.43x | 12/27 |
| **Gramly routing MoE (blind B=64)** | in-sample (fitted on H100, B200 factor set with these rows) | 1.431x | 1.420x | 1.121x | 24/27 (89%) | 2.42x | 12/27 |
| **EcoLogits GPU curve (H100 B=64)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 1.685x | 1.663x | 0.672x | 22/27 (82%) | 3.02x | 23/27 |
| **EcoLogits GPU curve (actual batch)** | in-sample (EcoLogits is fitted to ML.ENERGY data) | 1.685x | 1.663x | 0.672x | 22/27 (82%) | 3.02x | 23/27 |

## Method equations, boundaries, and caveats

- **Gramly default (B=64)** (`gramly_default`, `out-of-sample`): `token_carbon.estimate_it_energy at default interactive B=64 with hardware multiplier and base-plus-slope server conversion`. Source: Gramly token_carbon.py (two-term ML.ENERGY dense + routing MoE + additive KV + base/slope server model).
- **Gramly default (benchmark batch)** (`gramly_batch`, `out-of-sample`): `token_carbon.estimate_it_energy evaluated at each benchmark's configured batch (256, or 64 for interactive)`. Source: Gramly token_carbon.py + scripts/serving_candidate.py.
- **Gramly loaded-server candidate (roofline)** (`gramly_candidate_roofline`, `cross-vendor transfer`): `node_watts(TDP, cap) / transferred_throughput(roofline), excluding target GPU and all 3 wall-power vendors`. Source: Gramly scripts/serving_candidate.py (MLPerf 5.0/5.1 reference transfer).
- **Gramly loaded-server candidate (compute-only)** (`gramly_candidate_compute`, `cross-vendor transfer`): `node_watts(TDP, cap) / transferred_throughput(peak_tflops), excluding target GPU and wall-power vendors`. Source: Gramly scripts/serving_candidate.py (compute-scaling ablation).
- **EcoLogits (JOSS 2025, H100 B=64)** (`ecologits_joss2025`, `out-of-sample`): `gpus * (1.17e-6 * exp(-0.0112 * 64) * active_b + 4.05e-5) * 3600 + t_tok * 1200 * (gpus/8) / 64`. Source: Rince & Banse (2025), EcoLogits (JOSS, https://ecologits.ai/latest/methodology/llm_inference/).
- **EcoLogits (benchmark batch)** (`ecologits_batch`, `out-of-sample`): `ecologits_joss2025 at each benchmark's configured batch (256, or 64 for interactive)`. Source: Rince & Banse (2025), EcoLogits (JOSS, https://ecologits.ai/latest/methodology/llm_inference/).
- **green-ai (EcoLogits + prompt alpha=0.008)** (`green_ai_prompt_ext`, `out-of-sample`): `ecologits_joss2025 + 0.008 * prompt_tokens / output_tokens * (GPU part of ecologits_joss2025)`. Source: georgiostsokas/green-ai 0.2.0 (MIT, 2026; default alpha=0.008, the median over ~100k H100 requests).
- **Gramly default (B=64, precision not given: 8-bit for Mixtral and 405B, else 16)** (`gramly_default_precision`, `out-of-sample`): `gramly_default at the precision it assumes when nobody states one: 8 bits for listed open models above 10B parameters, else 16. Llama 2 70B is not listed`. Source: Gramly token_carbon.assumed_precision, from the precision hosts report (data/served_precision.json).
- **EcoLogits (B=64, precision not given: 16-bit)** (`ecologits_default_precision`, `out-of-sample`): `ecologits_joss2025 at 16 bits, which EcoLogits 0.12.0 assumes for every model`. Source: EcoLogits 0.12.0, MODEL_QUANTIZATION_BITS (https://github.com/mlco2/ecologits/blob/0.12.0/ecologits/impacts/llm.py).
- **green-ai (B=64, precision not given: 16-bit)** (`green_ai_default_precision`, `out-of-sample`): `green_ai_prompt_ext at 16 bits, which green-ai 0.2.0 assumes for every model`. Source: georgiostsokas/green-ai 0.2.0 (MIT, 2026; docs/METHODOLOGY.md).
- **Diagnostic: Gramly power / measured tok/s** (`diagnostic_measured_tps`, `diagnostic (uses target throughput)`): `(1200 W + 8 * 1.35 * min(0.86 * TDP, cap_w)) / measured_output_tokens_per_s`. Source: Gramly scripts/serving_candidate.py (isolates power error from throughput error).
- **Gramly two-term dense (actual batch)** (`gramly_dense_with_batch`, `in-sample (fitted on H100, B200 factor set with these rows)`): `(0.203 * P * bytes_pp / avg_batch + 0.00566 * P) * hw_mult_dense`. Source: Gramly token_carbon.dense_decode_j + data/provider_hardware.json.
- **Gramly two-term dense (blind B=64)** (`gramly_dense_default_b64`, `in-sample (fitted on H100, B200 factor set with these rows)`): `(0.203 * P * bytes_pp / 64 + 0.00566 * P) * hw_mult_dense`. Source: Gramly token_carbon.dense_decode_j (default B=64) + data/provider_hardware.json.
- **EcoLogits GPU curve (H100 B=64)** (`ecologits_gpu_b64`, `in-sample (EcoLogits is fitted to ML.ENERGY data)`): `gpus * (1.17e-6 * exp(-0.0112 * 64) * active_b + 4.05e-5) * 3600`. Source: Rince & Banse (2025), EcoLogits GPU decode fit (JOSS).
- **EcoLogits GPU curve (actual batch)** (`ecologits_gpu_batch`, `in-sample (EcoLogits is fitted to ML.ENERGY data)`): `gpus * (1.17e-6 * exp(-0.0112 * avg_batch) * active_b + 4.05e-5) * 3600`. Source: Rince & Banse (2025), EcoLogits GPU decode fit (JOSS).
- **Token-Energy Law (actual batch + measured ITL)** (`token_energy_law_gpu`, `out-of-sample (uses measured ITL)`): `c + alpha * (P * bytes_pp / avg_batch) + beta * q_kv + gpus * P_tau / (avg_batch * 1000 / median_itl_ms)`. Source: Token-Energy Law (arXiv:2610.28576) Hopper/Blackwell coefficients in token_carbon.py.
- **Gramly routing MoE (actual batch)** (`gramly_moe_with_batch`, `in-sample (fitted on H100, B200 factor set with these rows)`): `3.5 * moe_decode_j_raw(total_b, active_b, routing, bits, avg_batch) * hw_mult_moe`. Source: Gramly token_carbon.moe_decode_j_raw + data/provider_hardware.json.
- **Gramly routing MoE (blind B=64)** (`gramly_moe_default_b64`, `in-sample (fitted on H100, B200 factor set with these rows)`): `3.5 * moe_decode_j_raw(total_b, active_b, routing, bits, 64) * hw_mult_moe`. Source: Gramly token_carbon.moe_decode_j_raw (default B=64) + data/provider_hardware.json.

## Important limitations

1. **Benchmark servers are not interactive coding sessions.** The 18 MLPerf AC runs operate saturated 8-GPU nodes at very large batch sizes (up to 3,072 sequences). Do not apply a blanket constant divisor from Suite 1 to interactive single-user estimates, because Suite 2 shows that low-batch serving (`B <= 16`) can already run above `B = 64` defaults.
2. **Fair boundary matching for EcoLogits and green-ai.** EcoLogits (JOSS 2025) and `green-ai` have one H100 curve and no factor for newer GPUs. EcoLogits' curve does take a batch size, so we score it at `B = 64`, which its own tool uses, and at the batch of each run. It was fitted to ML.ENERGY data, as ours was, so Suites 2 and 3 are not blind tests of either. In Suite 1 we give all three tools the weight precision we assume for each chip (8-bit on H100 and H200, 4-bit on B200) and exclude facility PUE to match the server AC wall meter. Most users don't know the precision, and EcoLogits and green-ai then assume 16-bit. We assume 8-bit for the open models we list above 10 billion parameters, as most hosts report 8 bits or fewer. We chose that after seeing these results, but from what hosts report. Llama 2 70B is not on our list, so it stays at 16. The rows marked "precision not given" score that.
3. **Missing ground truth.** None of the 470 runs here is an AC-metered, multi-turn interactive coding-agent workload with 85 to 90% KV cache reuse and human pauses. Use `studies/server_meter/reconcile.py` to add the first real metered agent pilot.

## Reproducibility

- Machine-readable scores: [`data/calibration_leaderboard.json`](../data/calibration_leaderboard.json).
- Interactive web view: [Calibration leaderboard](https://fiacrerougieux.github.io/gramly/lab/calibration.html).
- Verify offline: `python3 scripts/no_network.py -- python3 scripts/calibration_leaderboard.py --check`.
