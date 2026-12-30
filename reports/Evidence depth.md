# What better hardware and location evidence can change

30 December 2026. Dated replay against the inputs at 9181bd7. The production estimator, grades and routing rules stay unchanged.

A hardware match improved a retrospective GPU comparison on two models. It missed the same six wall readings as before. A separate stress test removed three sources of uncertainty from the router and still produced no recommendations. No new measurement identifies the facility or the equipment that served a particular OpenRouter call.

## Two additional measurement checks

The [observations and file hashes](../research_notes/Evidence%20depth/observations.txt) record two different boundaries. We excluded both from the accuracy denominator.

* **Code completion.** [ML.ENERGY v3](https://huggingface.co/datasets/ml-energy/benchmark-v3), Chung et al., Apache-2.0. The [Qwen3 Coder 30B A3B file](https://github.com/ml-energy/leaderboard/blob/2bdd0070186956688e1f842dc28077980fe64013/public/data/models/Qwen__Qwen3-Coder-30B-A3B-Instruct__sourcegraph-fim.json) adds a fill-in-the-middle workload outside our 453-row extract. It shares the benchmark and publisher. Of 24 configurations, compare only BF16 single-device H100 and B200 runs at common sequence caps with mean occupancy at least 95% of the cap. At 8, 16, 32 and 64 the B200 used 0.996, 0.939, 0.911 and 0.843 times the H100 GPU joules per output token. The observed advantage varies with load. Output means range from 230 to 262 tokens after rounding. Prompt lengths, matching of individual tasks, exact sensor backend and per-run stability cannot be established from this export. Mean running batch does not identify client count. These Zeus GPU averages can include prefill. They exclude server and facility overhead and cannot isolate a decode slope.
* **Single-stream board power.** [TechFuelHQ](https://techfuelhq.com/data/rtx-5080-llm-power-efficiency/), [pinned captures](https://huggingface.co/datasets/iBlessi/rtx-5080-llm-power-efficiency/tree/e870284a5a107377c15c216c34c7045c7fb6f349), CC BY 4.0. One independent source, one RTX 5080, four Ollama profiles, two traces each. Three Q4_K_M models and MXFP4 gpt-oss 20B. The 1 Hz nvidia-smi logs measure board power. Filtering at 50% GPU utilisation removes idle gaps without subtracting baseline watts. Pooling the main and 256-token validation traces recovers all four published sample counts (9, 14, 27, 18) and medians within 0.1 W. For Llama 3.2 3B the main trace alone gives 286.7 W against 265.2 W pooled. The short prompt is described in words. We cannot align complete request token counts with the sampled windows or infer whole-server joules. These are eight captures on one machine, not eight independent replications.

We found no new eligible paired host readings. [Lead Green](https://huggingface.co/datasets/leadgreen/green-token-index) converts upstream data. [TraceBench](https://github.com/ParticleAI/tracebench) supplies a workload. Neither supplies a second meter for these observations. The [MLPerf 6.0 summary](https://github.com/mlcommons/inference_results_v6.0/blob/main/summary_results.json) marks none of 520 entries as power submissions. A throughput record alone cannot validate energy.

## Matching hardware before transferring measurements

For each known chip, restrict the InferenceX reference table to that family and drop empty entries before running the original predictor. This changes which reference rows and interpolation anchors are available. No refitting. The [Tsinghua protocol](Tsinghua%20GPU%20validation.md) measures steady GPU energy on eight H100s with a queue and a 128-sequence limit. Two DeepSeek-V4-Flash cases lack active size. The [MLPerf wall protocol](Wall%20validation.md) covers six MaxQ runs on three eight-device systems, with a 500-token prompt assumption. Neither protocol adds fleet idle. These external checks were already visible during development. They are retrospective tests on two sources and two chip families, with correlated workloads, not a fresh blind holdout.

Each cell gives baseline / matched. Absolute error is the median in J/output token. Bias is median ln(predicted/observed), factor is exp(median absolute log error), coverage counts observations within the band and width is median high/low.

| Boundary | Runs | Absolute error | Bias | Factor | Covered | Width |
|---|---:|---:|---:|---:|---:|---:|
| GPU H100 | 24 | .491 / .408 | .330 / .256 | 1.69 / 1.44 | 15 / 17 | 6.21 / 5.00 |
| Chat | 12 | .731 / .491 | .539 / .439 | 1.88 / 1.65 | 6 / 7 | 7.57 / 5.25 |
| Code | 12 | .307 / .307 | .205 / .112 | 1.33 / 1.27 | 9 / 10 | 6.19 / 4.89 |
| Wall AC | 6 | .767 / .767 | 1.347 / 1.347 | 3.85 / 3.85 | 0 / 0 | 3.39 / 3.39 |

At the wall, H100 and H200 factors remained 3.25 and 5.18. Offline and Server remained 4.06 and 3.64. Only gpt-oss-120b and Qwen3.5-397B changed on GPU. Qwen code went from 1.08 to 0.80 times measured, a regression. Resampling 12 model namespaces as paired clusters with replacement (2,000 draws, seed 154, sorted ranks 50 and 1,950) gives a central 95% range of -1.23 to 0.00 for the factor change. It covers no improvement and says nothing about transfer to a new laboratory.

**Do not promote.** Require a fresh publisher held out throughout selection, whole model families and machine configurations kept together, a paired interval below zero for the primary factor change and no deterioration in coverage, wall accuracy or worst regime. For routing require measured paired regret at common work and abstention coverage. A single publisher per measurement boundary cannot establish that result.

## Why the router abstains

The [December 5 snapshot](Router%20baseline%20audit.md) gives 97 endpoints, 17 leaders and 80 leader versus alternative comparisons at 1,500 input and 500 output tokens. Three models offer only price variants of one host. Count every condition independently, even when the production check would have stopped earlier.

| Condition | Comparisons | Models |
|---|---:|---:|
| Paired score below 0.85 | 78 | 17 |
| Placement extremes can erase the lead | 72 | 17 |
| Different precision | 45 | 12 |
| No lead robust to moderate load where testable | 31 | 13 |
| Load outside support | 22 | 7 |
| Reference power exceeds limit | 4 | 2 |

Collapse one interval at its existing midpoint and rerank by the upper estimate. Below-threshold counts fall to 51 for intensity, 73 for IT energy and 78 for PUE. Fixing all three leaves 14. Every case gives zero picks. The remaining rules include the separate load test and precision compatibility. The IT case bundles hardware, batch and other uncertainty. It cannot assign value to each separately. A resolved midpoint can even be a location that does not exist.

The [separate signal simulation](../docs/reporting/decisions.csv) estimates an 11.86% reduction in expected emissions for accurate placement before dispatch, 3.63% for a noisy signal and 0.21% for PUE alone. A receipt after dispatch saves zero on that request. Realised regret is unidentified because there are no paired host readings and no accepted choices. Before dispatch, ask for enforced placement and fallback limits, comparable precision and a load range. After execution, reconcile every attempt, actual device, achieved batch, metered energy and matched facility overhead. A final endpoint alone loses retry work.

## Scope and sensitivity

Of 35 hosts, five have hardware grade zero, 29 have fleet evidence and only Morph has model-level evidence. Its [shared Ergo deployment](https://www.morphllm.com/blog/amazon-ergo-abliterated) does not assign an entire eight-chip node to a request. [Wafer's older Qwen result](https://www.wafer.ai/blog/kernels-are-still-the-moat), [Relace inventory](https://relace.ai/blog/disgustingly-efficient-inference), [InferenceNet dedicated deployments](https://docs.inference.net/platform/deploy/deploy-a-hf-model) and [Pareto rental nodes](https://paretoinference.com/compute) do not establish current shared allocation.

Use a common synthetic Qwen3 Coder 30B task at the router lengths to isolate chip assumptions. This is a numerical probe, with no claim a service offers that model. For the five hosts above the default is 0.167 Wh. Forcing B300, MI355X, H100 or H200 gives 0.081, 0.113, 0.188 or 0.126 Wh respectively. With Anthropic facility assumptions the blend gives 0.150 Wh, against 0.160 on Trainium2, 0.093 on TPU v6e and 0.168 on H100. No traffic weights can be estimated from these contrasts.

Sixteen older provider entries use only the global sample without the expanded annual envelope. Applying the same envelope to all such entries changes the Anthropic probe from 4.50–174.71 to 3.25–195.71 mg, retaining the midpoint. No frozen leader or abstention changes. A common policy for equally unknown sites is desirable, but the full annual table contains unrelated grids and lacks guaranteed physical limits. No paired placement observations establish improved coverage.

## Reproduce

Run from the repository root at the study revision. The first two commands use repository inputs. The last two fetch only public measurement files and compare against the recorded transformations. Omit `--fetch` for cached files.

```sh
python3 scripts/no_network.py -- python3 -m studies.depth.replay
python3 scripts/no_network.py -- python3 -m unittest tests.test_evidence_depth
mkdir -p local
python3 -m studies.depth.measurements local/evidence-depth --fetch > local/observations.txt
diff -u 'research_notes/Evidence depth/observations.txt' local/observations.txt
```
