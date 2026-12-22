# Phase G closed-model production decision

**Keep the production fallback.** Both top-8 routing assumptions reduce pooled
median error on both workloads. E256 loses accuracy on Llama 4 Maverick.
E512 underpredicts on both workloads. Neither is stable when the publisher mix changes.
The evidence does not support a default change or a family-specific rollout.

## GPU energy per output token

Each row compares predictions with measured GPU joules per output token.
Error is the median of max(predicted/measured, measured/predicted).
Bias is the geometric mean of predicted/measured. Gain is the relative
reduction in median error against legacy on the same runs.

| Workload | Method | Runs | Error | Bias | Gain |
|---|---|---:|---:|---:|---:|
| lm-arena-chat | legacy | 125 | 1.720× | 0.616× | 0.0% |
| lm-arena-chat | E256 | 125 | 1.429× | 1.016× | 16.9% |
| lm-arena-chat | E512 | 125 | 1.417× | 0.802× | 17.6% |
| gpqa | legacy | 125 | 2.212× | 0.587× | 0.0% |
| gpqa | E256 | 125 | 1.470× | 1.047× | 33.5% |
| gpqa | E512 | 125 | 1.483× | 0.884× | 33.0% |

## Production gates

All gates must pass. Accuracy requires at least 10% gain and bias must be
0.90 to 1.10 inclusive on each workload. Robustness applies both tests after
omitting each publisher in turn without refitting. Repeated configurations
share checkpoints, so the family screen conservatively flags any publisher
or checkpoint median regression. It does not establish statistical significance.

| Gate | E256 | E512 |
|---|---|---|
| Accuracy | Pass | Pass |
| Bias | Pass | Fail |
| Families | Fail | Fail |
| Robustness | Fail | Fail |
| Coverage | Pass | Pass |
| Continuity | Fail | Fail |
| Independent | Unverified | Unverified |

## Sensitivity to publisher mix

Each candidate cell shows gain and bias. See the CSV for every checkpoint.

| Workload | Omitted | Remaining runs | E256 | E512 |
|---|---|---:|---:|---:|
| lm-arena-chat | deepseek-ai | 114 | 17.5% / 1.058× | 21.7% / 0.833× |
| lm-arena-chat | meta-llama | 96 | 21.7% / 0.871× | 20.3% / 0.690× |
| lm-arena-chat | qwen | 40 | 5.3% / 1.317× | 6.8% / 1.035× |
| gpqa | deepseek-ai | 120 | 33.6% / 1.075× | 35.5% / 0.914× |
| gpqa | openai | 60 | 45.9% / 0.731× | 35.9% / 0.565× |
| gpqa | qwen | 70 | 21.5% / 1.360× | 27.2% / 1.223× |

E256 increases median error by 36.3% on `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` (9 runs).

E512 increases median error by 3.5% on `deepseek-ai/DeepSeek-R1-0528` (5 runs).

## Simulated server energy

Use legacy whenever active/total falls below 8 divided by the expert count.
Coverage requires positive finite server Wh on every Phase F scenario.
Probe both sides (±0.00001%) of the Phase F GPU boundaries and the routing
cutoff at 80B active, 8 and 16 bits, batches 8, 64 and 256. Hold input and
output at 500 tokens each and duration at seven seconds. Continuity requires
each after/before ratio to be within 0.00001 of one. The switch probes
stress the fallback even outside the listed tier assumptions.

| Method | Covered | Legacy uses | Largest GPU boundary ratio | Largest switch ratio |
|---|---:|---:|---:|---:|
| E256 | 360/360 | 24 | 1.996579× | 1.484× |
| E512 | 360/360 | 0 | 1.000000× | 2.326× |

E512 stays continuous at the tested GPU boundaries. Its switch at 5120B
total is a stress case. No listed scenario needs that fallback.

## Evidence limits and next decision

Use the frozen ML.ENERGY v3 sparse H100/B200 measured rows without flagged
artefacts. Retain sizes, precision and sequence cap as batch. Hide routing
and GPU count. Use 300 prompt tokens, 400 output tokens for the Phase F
chat replay and rounded measured mean output length for GPQA. The latter
is conditional on observed length. Each run has equal weight.

GPQA adds a workload outside Phase F. [Model validation](./Model%20validation.md)
already examined GPQA and the routed coefficient uses ML.ENERGY and InferenceX.
Neither workload qualifies as independent. Server scenarios are simulations.
Before reconsidering, freeze a continuous fallback and test on unseen deployments
with paired GPU and wall readings, token lengths, occupancy and routing metadata.
Independent proprietary measurements remain necessary for closed-model accuracy.

[Group scores](../research_notes/Closed%20model%20sizing/phase_g.csv) and [input hashes, gates and probes](../research_notes/Closed%20model%20sizing/phase_g.json)
can be checked with `python3 scripts/no_network.py -- python3 scripts/closed_promotion.py --check`.
