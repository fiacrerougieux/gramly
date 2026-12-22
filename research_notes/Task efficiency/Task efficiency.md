# Carbon per resolved coding task

This offline replay covers 500 shared SWE-bench Verified tasks, ten open-weight models and all 90 ordered two-model policies. Outcomes and token counts come from the existing [SWE-bench leaderboard](https://github.com/SWE-bench/swe-bench.github.io) trajectory snapshot. Energy is modelled per turn using the Pareto study's H200 single-node scenario, model-specific precision, idle uplift, PUE 1.20 and PJM 415 gCO2e/kWh. All grams below are operational CO2e. Tool execution, verifier costs and embodied emissions are excluded.

**Keep production advice unchanged.** Use these results to select controlled trials. A real retry can change the outcome, and shortening a prompt can discard information needed to solve the task.

## Cost of failures

Divide total emissions across all attempts by resolutions. Equivalently, divide mean attempt cost by success probability. This already includes failed attempts. The final column assumes that prompts missing cache telemetry reuse up to the previous prompt plus output length. The standard replay charges missing cache counts as zero hits. Neither scenario establishes actual reuse.

| Model | Solved | g/task | Failed share of g | g/resolution | With inferred reuse |
|---|---:|---:|---:|---:|---:|
| minimax-m2.5 | 379 | 9.75 | 38.8% | 12.86 | 12.86 |
| glm-5 | 364 | 22.93 | 38.5% | 31.49 | 31.49 |
| kimi-k2.5 | 354 | 9.04 | 41.7% | 12.77 | 12.77 |
| deepseek-v3.2 | 350 | 56.65 | 40.5% | 80.93 | 80.93 |
| kimi-k2-thinking | 317 | 23.64 | 56.6% | 37.28 | 17.95 |
| minimax-m2 | 305 | 51.47 | 70.9% | 84.37 | 84.37 |
| deepseek-v3.2-reasoner | 300 | 62.51 | 48.6% | 104.18 | 104.18 |
| devstral-small-2512 | 282 | 43.22 | 77.9% | 76.64 | 10.54 |
| glm-4.6 | 277 | 8.56 | 60.9% | 15.45 | 15.45 |
| devstral-2512 | 269 | 127.93 | 61.5% | 237.79 | 33.46 |

## Compare at a common minimum solve rate

Select the lowest grams per resolution within each class meeting the same floor. A cascade pays for the first model on every task and the second only on failures, assuming perfect verification, an independent fresh context and the recorded second outcome on that task. Extra grams per rescue include unsuccessful second attempts. These are retrospective minima selected on the evaluation sample. Equal floors allow different achieved solve rates and different solved tasks.

| Floor | Class | Policy | Solved | g/resolution | Rescued | Extra g/rescue |
|---|---|---|---:|---:|---:|---:|
| 60% | Single | kimi-k2.5 | 354 | 12.77 | 0 | n/a |
| 60% | Cascade | minimax-m2.5 -> kimi-k2.5 | 395 | 16.11 | 16 | 93.15 |
| 70% | Single | kimi-k2.5 | 354 | 12.77 | 0 | n/a |
| 70% | Cascade | minimax-m2.5 -> kimi-k2.5 | 395 | 16.11 | 16 | 93.15 |
| 75% | Single | minimax-m2.5 | 379 | 12.86 | 0 | n/a |
| 75% | Cascade | minimax-m2.5 -> kimi-k2.5 | 395 | 16.11 | 16 | 93.15 |
| 80% | Single | None eligible | | | | |
| 80% | Cascade | minimax-m2.5 -> glm-5 | 405 | 21.21 | 26 | 142.90 |
| 85% | Single | None eligible | | | | |
| 85% | Cascade | None eligible | | | | |

## Retry and reasoning sensitivity

Retry each failure once with the same model, varying the conditional chance of recovery. Charge the observed mean successful or failed cost according to the retry outcome. At the original success probability this reproduces the original grams per resolution. Actual retry probabilities are unknown.

For reasoning, remove half the recorded reasoning tokens per turn, rounding the removal down. Reasoning is already included in output. Hold future prompts and cache counts fixed. The final column is the relative drop in resolutions that would exhaust the estimated savings at constant grams per resolution. No recorded reasoning count means no estimate.

| Model | Retry 0% recovery | Retry 25% | Retry 50% | Retry 100% | Halved reasoning, g/resolution at fixed quality | Break-even relative loss |
|---|---:|---:|---:|---:|---:|---:|
| minimax-m2.5 | 17.85 | 15.95 | 14.32 | 11.65 | 10.70 | 16.8% |
| glm-5 | 43.60 | 38.77 | 34.69 | 28.20 | 27.80 | 11.7% |
| kimi-k2.5 | 18.10 | 15.89 | 14.07 | 11.22 | 10.91 | 14.5% |
| deepseek-v3.2 | 113.69 | 99.95 | 88.64 | 71.11 | 66.79 | 17.5% |
| kimi-k2-thinking | 58.38 | 48.45 | 40.74 | 29.56 | n/a | n/a |
| minimax-m2 | 144.15 | 114.79 | 92.54 | 61.06 | 52.52 | 37.8% |
| deepseek-v3.2-reasoner | 154.75 | 129.47 | 110.50 | 83.94 | 61.47 | 41.0% |
| devstral-small-2512 | 136.33 | 104.49 | 81.52 | 50.61 | n/a | n/a |
| glm-4.6 | 24.86 | 19.75 | 16.10 | 11.25 | n/a | n/a |
| devstral-2512 | 383.96 | 302.21 | 245.01 | 170.25 | n/a | n/a |

## When does context compaction repay cache invalidation?

At the first prompt of at least 16,384 tokens, charge one extra call reading the full prompt with its original cache count and generating 512 summary tokens. Replace the oldest half with that summary. Charge the rewritten first turn cold. Later turns subtract net removed tokens from prompt and cached prefix lengths, flooring cache hits at zero. Stop at the first prompt shorter than the original trigger or trajectory end. This length rule approximates context continuity. Only trajectories flagged as having cache telemetry enter this experiment. The snapshot cannot distinguish every missing per-turn reading from a zero.

Invalidation compares the cold rewrite with the same shortened prompt retaining adjusted cache hits. Net savings already include this penalty and the summary call. Payback is the first rewritten turn from which cumulative savings remain nonnegative to the horizon. Median turns include only cases reaching payback. Grams are totals over eligible events.

| Model | Events | Paid back | Median turns | Summary g | Invalidation g | Net saved g |
|---|---:|---:|---:|---:|---:|---:|
| minimax-m2.5 | 389 | 268 | 13.0 | 142.5 | 14.8 | 306.7 |
| glm-5 | 459 | 265 | 24 | 301.7 | 49.8 | 491.2 |
| kimi-k2.5 | 359 | 97 | 33 | 148.4 | 35.3 | -34.6 |
| deepseek-v3.2 | 497 | 101 | 15 | 406.1 | 33.6 | 352.5 |
| minimax-m2 | 439 | 240 | 5.0 | 202.9 | 0.0 | 1230.5 |
| deepseek-v3.2-reasoner | 294 | 129 | 16 | 199.1 | 38.0 | 58.4 |
| glm-4.6 | 273 | 167 | 15 | 115.3 | 14.9 | 174.8 |

Across 2,710 eligible trajectories, 1,267 (46.8%) repay the intervention. Net savings total 2,579.4 g across the sample. Aggregate savings can mask losses on individual tasks. Avoid using the conditional median as a universal trigger.

A prospective trial should randomise compaction and reasoning budgets, log actual cache hits and verifier energy, and score both task completion and total emissions. The replay assumes no change in turn count or user demand.

Reproduce with `python3 scripts/no_network.py -- python3 scripts/task_study.py --check`. Use `--write` to regenerate the report and JSON/CSV results in `research_notes/Task efficiency/`. Snapshot SHA-256 is `1d127de41d4015e2424a542b10de0c59c57493cf359ad93d9f461f531afc16f7`.
