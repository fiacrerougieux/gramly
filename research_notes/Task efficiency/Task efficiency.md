# Carbon per resolved coding task

This offline replay covers 500 shared SWE-bench Verified tasks, ten open-weight models and all 90 ordered two-model policies. Outcomes and token counts come from the existing [SWE-bench leaderboard](https://github.com/SWE-bench/swe-bench.github.io) trajectory snapshot. Energy is modelled per turn using the Pareto study's H200 single-node scenario, model-specific precision, idle uplift, PUE 1.20 and PJM 415 gCO2e/kWh. All grams below are operational CO2e. Tool execution, verifier costs and embodied emissions are excluded.

**Keep production advice unchanged.** Use these results to select controlled trials. A real retry can change the outcome, and shortening a prompt can discard information needed to solve the task.

## Cost of failures

Divide total emissions across all attempts by resolutions. Equivalently, divide mean attempt cost by success probability. This already includes failed attempts. The final column assumes that prompts missing cache telemetry reuse up to the previous prompt plus output length. The standard replay charges missing cache counts as zero hits. Neither scenario establishes actual reuse.

| Model | Solved | g/task | Failed share of g | g/resolution | With inferred reuse |
|---|---:|---:|---:|---:|---:|
| minimax-m2.5 | 379 | 5.29 | 38.9% | 6.98 | 6.98 |
| glm-5 | 364 | 32.91 | 38.6% | 45.21 | 45.21 |
| kimi-k2.5 | 354 | 5.57 | 41.8% | 7.86 | 7.86 |
| deepseek-v3.2 | 350 | 36.74 | 40.5% | 52.49 | 52.49 |
| kimi-k2-thinking | 317 | 14.57 | 56.7% | 22.98 | 11.03 |
| minimax-m2 | 305 | 28.05 | 70.9% | 45.98 | 45.98 |
| deepseek-v3.2-reasoner | 300 | 40.54 | 48.6% | 67.57 | 67.57 |
| devstral-small-2512 | 282 | 43.22 | 77.9% | 76.64 | 10.54 |
| glm-4.6 | 277 | 8.56 | 60.9% | 15.45 | 15.45 |
| devstral-2512 | 269 | 127.93 | 61.5% | 237.79 | 33.46 |

## Compare at a common minimum solve rate

Select the lowest grams per resolution within each class meeting the same floor. A cascade pays for the first model on every task and the second only on failures, assuming perfect verification, an independent fresh context and the recorded second outcome on that task. Extra grams per rescue include unsuccessful second attempts. These are retrospective minima selected on the evaluation sample. Equal floors allow different achieved solve rates and different solved tasks.

| Floor | Class | Policy | Solved | g/resolution | Rescued | Extra g/rescue |
|---|---|---|---:|---:|---:|---:|
| 60% | Single | minimax-m2.5 | 379 | 6.98 | 0 | n/a |
| 60% | Cascade | minimax-m2.5 -> kimi-k2.5 | 395 | 9.02 | 16 | 57.44 |
| 70% | Single | minimax-m2.5 | 379 | 6.98 | 0 | n/a |
| 70% | Cascade | minimax-m2.5 -> kimi-k2.5 | 395 | 9.02 | 16 | 57.44 |
| 75% | Single | minimax-m2.5 | 379 | 6.98 | 0 | n/a |
| 75% | Cascade | minimax-m2.5 -> kimi-k2.5 | 395 | 9.02 | 16 | 57.44 |
| 80% | Single | None eligible | | | | |
| 80% | Cascade | minimax-m2.5 -> glm-5 | 405 | 19.74 | 26 | 205.82 |
| 85% | Single | None eligible | | | | |
| 85% | Cascade | None eligible | | | | |

## Retry and reasoning sensitivity

Retry each failure once with the same model, varying the conditional chance of recovery. Charge the observed mean successful or failed cost according to the retry outcome. At the original success probability this reproduces the original grams per resolution. Actual retry probabilities are unknown.

For reasoning, remove half the recorded reasoning tokens per turn, rounding the removal down. Reasoning is already included in output. Hold future prompts and cache counts fixed. The final column is the relative drop in resolutions that would exhaust the estimated savings at constant grams per resolution. No recorded reasoning count means no estimate.

| Model | Retry 0% recovery | Retry 25% | Retry 50% | Retry 100% | Halved reasoning, g/resolution at fixed quality | Break-even relative loss |
|---|---:|---:|---:|---:|---:|---:|
| minimax-m2.5 | 9.69 | 8.66 | 7.77 | 6.32 | 5.81 | 16.7% |
| glm-5 | 62.67 | 55.69 | 49.82 | 40.46 | 39.97 | 11.6% |
| kimi-k2.5 | 11.15 | 9.79 | 8.66 | 6.90 | 6.72 | 14.5% |
| deepseek-v3.2 | 73.74 | 64.83 | 57.49 | 46.12 | 43.32 | 17.5% |
| kimi-k2-thinking | 36.01 | 29.87 | 25.12 | 18.21 | n/a | n/a |
| minimax-m2 | 78.59 | 62.57 | 50.43 | 33.26 | 28.61 | 37.8% |
| deepseek-v3.2-reasoner | 100.37 | 83.97 | 71.67 | 54.45 | 39.87 | 41.0% |
| devstral-small-2512 | 136.33 | 104.49 | 81.52 | 50.61 | n/a | n/a |
| glm-4.6 | 24.86 | 19.75 | 16.10 | 11.25 | n/a | n/a |
| devstral-2512 | 383.96 | 302.21 | 245.01 | 170.25 | n/a | n/a |

## When does context compaction repay cache invalidation?

At the first prompt of at least 16,384 tokens, charge one extra call reading the full prompt with its original cache count and generating 512 summary tokens. Replace the oldest half with that summary. Charge the rewritten first turn cold. Later turns subtract net removed tokens from prompt and cached prefix lengths, flooring cache hits at zero. Stop at the first prompt shorter than the original trigger or trajectory end. This length rule approximates context continuity. Only trajectories flagged as having cache telemetry enter this experiment. The snapshot cannot distinguish every missing per-turn reading from a zero.

Invalidation compares the cold rewrite with the same shortened prompt retaining adjusted cache hits. Net savings already include this penalty and the summary call. Payback is the first rewritten turn from which cumulative savings remain nonnegative to the horizon. Median turns include only cases reaching payback. Grams are totals over eligible events.

| Model | Events | Paid back | Median turns | Summary g | Invalidation g | Net saved g |
|---|---:|---:|---:|---:|---:|---:|
| minimax-m2.5 | 389 | 268 | 13.0 | 77.8 | 8.1 | 167.4 |
| glm-5 | 459 | 265 | 24 | 438.3 | 72.3 | 713.7 |
| kimi-k2.5 | 359 | 97 | 33 | 91.8 | 21.8 | -21.4 |
| deepseek-v3.2 | 497 | 101 | 15 | 263.4 | 21.8 | 228.6 |
| minimax-m2 | 439 | 240 | 5.0 | 110.8 | 0.0 | 671.9 |
| deepseek-v3.2-reasoner | 294 | 129 | 16 | 129.2 | 24.7 | 37.9 |
| glm-4.6 | 273 | 167 | 15 | 115.3 | 14.9 | 174.8 |

Across 2,710 eligible trajectories, 1,267 (46.8%) repay the intervention. Net savings total 1,972.9 g across the sample. Aggregate savings can mask losses on individual tasks. Avoid using the conditional median as a universal trigger.

A prospective trial should randomise compaction and reasoning budgets, log actual cache hits and verifier energy, and score both task completion and total emissions. The replay assumes no change in turn count or user demand.

Reproduce with `python3 scripts/no_network.py -- python3 scripts/task_study.py --check`. Use `--write` to regenerate the report and JSON/CSV results in `research_notes/Task efficiency/`. Snapshot SHA-256 is `1d127de41d4015e2424a542b10de0c59c57493cf359ad93d9f461f531afc16f7`.
