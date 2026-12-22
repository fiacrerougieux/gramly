# How often does a carbon routing choice win jointly?

**Keep the production router unchanged.** At an illustrative 85% cutoff, the existing high strategy falls below threshold on 15/17 models using its weakest pair score. The same endpoint falls below on 16/17 using simulated pair scores and 17/17 using joint wins. The simulation has no metered winners. These counts measure sensitivity to assumptions, not calibration or emissions avoided.

The [baseline audit](../../reports/Router%20baseline%20audit.md) supplies 97 endpoints, 1,500 prompt and 500 output tokens per request, with annual electricity intensities. The simulation preserves each midpoint in expectation. Minimising expected regret therefore selects a minimum midpoint by construction. This agrees with the high pick on 17/17 models, including 7 tied minima resolved in audit order.

## Same decision under three scores

Pair is the production score. Sim pair is the weakest head-to-head win frequency in the joint draws. Joint is the share of draws beating all other endpoints. Split exact ties evenly. Regret averages the excess over the lowest operational mgCO2e in each draw. The highest win frequency can favour a different endpoint from the lowest expected loss. Small win differences are sensitive to simulation noise.

| Model | High pick | Pair | Sim pair | Joint | Mean mg | Regret mg | Most frequent winner |
|---|---|---:|---:|---:|---:|---:|---|
| deepseek/deepseek-chat | deepinfra/fp4/flex | 50.0% | 50.2% | 48.2% | 225.25 | 54.11 | deepinfra/fp4/flex |
| deepseek/deepseek-r1-0528 | deepinfra/fp4/flex | 50.0% | 50.3% | 39.7% | 225.25 | 79.90 | deepinfra/fp4/flex |
| google/gemma-3-12b-it | nextbit/int4 | 85.9% | 72.3% | 68.9% | 8.16 | 1.22 | nextbit/int4 |
| google/gemma-3-27b-it | nextbit/fp8 | 57.7% | 45.0% | 25.4% | 17.56 | 9.10 | nebius/fp8 |
| meta-llama/llama-3.1-8b-instruct | deepinfra/fp8 | 70.0% | 76.0% | 55.3% | 9.46 | 2.91 | deepinfra/fp8 |
| meta-llama/llama-3.3-70b-instruct | deepinfra/turbo | 64.1% | 71.7% | 38.5% | 66.52 | 31.08 | deepinfra/turbo |
| meta-llama/llama-4-scout | deepinfra/fp8/flex | 50.0% | 49.6% | 32.9% | 61.55 | 12.67 | deepinfra/fp8 |
| mistralai/mistral-nemo | mistral/eu | 95.5% | 87.0% | 75.4% | 3.23 | 0.30 | mistral/eu |
| moonshotai/kimi-k2.5 | siliconflow/int4 | 58.2% | 58.2% | 58.2% | 290.83 | 70.50 | siliconflow/int4 |
| openai/gpt-oss-120b | nebius/fp4 | 65.6% | 65.4% | 34.2% | 23.79 | 18.12 | nebius/fp4 |
| openai/gpt-oss-20b | amazon-bedrock/eu-west-1 | 58.4% | 61.6% | 16.0% | 13.18 | 7.75 | amazon-bedrock/eu-west-1 |
| qwen/qwen-2.5-72b-instruct | deepinfra/fp8/flex | 50.0% | 49.2% | 49.2% | 68.84 | 6.81 | deepinfra/fp8 |
| qwen/qwen3-14b | nextbit/int4 | 76.3% | 66.4% | 63.8% | 8.91 | 1.76 | nextbit/int4 |
| qwen/qwen3-30b-a3b | deepinfra/fp8/flex | 50.0% | 49.4% | 33.0% | 19.65 | 3.86 | deepinfra/fp8 |
| qwen/qwen3-32b | deepinfra/fp8/flex | 50.0% | 50.6% | 26.8% | 33.58 | 8.49 | deepinfra/fp8/flex |
| qwen/qwen3.5-397b-a17b | deepinfra/fp8/flex | 50.0% | 49.7% | 19.5% | 95.94 | 52.02 | deepinfra/fp8 |
| z-ai/glm-5 | siliconflow/fp8 | 55.3% | 56.1% | 39.9% | 460.44 | 170.87 | siliconflow/fp8 |

## Price and latency constraints

Limiting each request to twice the cheapest listed task price changes 4/17 choices. The table lists switches, with extra expected carbon relative to the unconstrained minimum. A separate 1,000 ms median latency limit leaves 0/17 models eligible. All latency readings are missing. This gate excludes unknowns and says nothing about real speed.

| Model | Capped choice | Original USD | Capped USD | Extra mg |
|---|---|---:|---:|---:|
| google/gemma-3-12b-it | deepinfra/bf16/flex | 0.0007500 | 0.0001200 | 12.07 |
| mistralai/mistral-nemo | nextbit/int4 | 0.0003000 | 0.0000600 | 4.46 |
| openai/gpt-oss-120b | coreweave/fp4 | 0.0005250 | 0.0001300 | 17.79 |
| openai/gpt-oss-20b | coreweave/fp4 | 0.0002950 | 0.0001100 | 3.38 |

## Which location disclosure helps?

For one provider and candidate-zone distribution at a time, enumerate its possible placements, recompute all affected conditional means and choose the lowest before averaging over placements. The reduction from the original minimum is the expected value of learning that placement before dispatch. The five highest values below are per request. Overlapping disclosures cannot be added.

| Model | Provider | Zones | Value in mg |
|---|---|---:|---:|
| deepseek/deepseek-r1-0528 | SiliconFlow | 14 | 10.03 |
| qwen/qwen3.5-397b-a17b | Parasail | 22 | 7.98 |
| openai/gpt-oss-120b | Crusoe | 5 | 7.50 |
| google/gemma-3-27b-it | Nebius | 6 | 6.58 |
| meta-llama/llama-3.3-70b-instruct | Groq | 10 | 6.35 |

## Correlated portfolio

One request per model at the fixed minimum-mean picks, regardless of abstention. The exact sum of router midpoints is 1.632 g. Shuffle each model's draws separately to preserve marginal samples while breaking cross-model dependence. These are scenario percentiles for this synthetic mix.

| Dependence | Mean g | 5th percentile g | 95th percentile g |
|---|---:|---:|---:|
| portfolio | 1.620 | 0.565 | 3.257 |
| shuffled | 1.620 | 0.907 | 2.675 |

## Assumptions and sensitivity

- Draw one discrete location per provider and identical zone distribution per scenario. Use repository weights where available and equal mass otherwise. Within a zone, apply one shared uniform grid multiplier from 0.9 to 1.1. No second grid range is applied.
- For IT energy, interpret log(high/low) divided by 3.29 as a scenario standard deviation. Allocate equal log variance to model, hardware class, provider and endpoint load. Share each of the first three by its label. Independent standard normal components enter with coefficient 0.5 each. Correct the lognormal mean by subtracting half the variance in log space. Load is included once.
- Share a uniform PUE shock per provider, symmetric around the midpoint up to the nearer band edge with a floor of one. Factor shares, distribution shapes and grid spread are experimental assumptions.

- Equal weights leave 17/17 high picks below threshold. Largest absolute change in joint share is 9.1 percentage points. Minimum-mean choices change for 0 models.
- Independent locations leave 17/17 high picks below threshold. Largest absolute change in joint share is 31.8 percentage points. Minimum-mean choices change for 0 models.

Each scenario uses 10,000 draws with seed 20261222. The maximum Monte Carlo standard error for a single win share is 0.50 percentage points. This excludes uncertainty about the assumptions. Validate against future paired meter readings with recorded locations, prices and latency before changing thresholds.

Run `python3 scripts/no_network.py -- python3 scripts/routing_study.py --check` to replay the audit and simulations. Use `--write` for the report and JSON/CSV under `research_notes/Joint routing/`. Audit result digest is `f6a2356d3c3356cf9f990d85b2c67db677043c6d7d8f6bdb9625785be421a538`.
