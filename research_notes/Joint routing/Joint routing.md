# How often does a carbon routing choice win jointly?

**Keep the production router unchanged.** At an illustrative 85% cutoff, the existing high strategy falls below threshold on 17/17 models using its weakest pair score. The same endpoint falls below on 17/17 using simulated pair scores and 17/17 using joint wins. The simulation has no metered winners. These counts measure sensitivity to assumptions, not calibration or emissions avoided.

The [baseline audit](../../reports/Router%20baseline%20audit.md) supplies 97 endpoints, 1,500 prompt and 500 output tokens per request, with annual electricity intensities. The simulation preserves each midpoint in expectation. Minimising expected regret therefore selects a minimum midpoint by construction. This agrees with the high pick on 17/17 models, including 7 tied minima resolved in audit order.

## Same decision under three scores

Pair is the production score. Sim pair is the weakest head-to-head win frequency in the joint draws. Joint is the share of draws beating all other endpoints. Split exact ties evenly. Regret averages the excess over the lowest operational mgCO2e in each draw. The highest win frequency can favour a different endpoint from the lowest expected loss. Small win differences are sensitive to simulation noise.

| Model | High pick | Pair | Sim pair | Joint | Mean mg | Regret mg | Most frequent winner |
|---|---|---:|---:|---:|---:|---:|---|
| deepseek/deepseek-chat | deepinfra/fp4/flex | 50.0% | 50.2% | 46.2% | 316.74 | 88.00 | deepinfra/fp4/flex |
| deepseek/deepseek-r1-0528 | deepinfra/fp4/flex | 50.0% | 49.6% | 33.9% | 316.74 | 134.19 | deepinfra/fp4 |
| google/gemma-3-12b-it | nextbit/int4 | 84.2% | 80.7% | 79.7% | 8.16 | 0.93 | nextbit/int4 |
| google/gemma-3-27b-it | nextbit/fp8 | 60.6% | 53.0% | 36.3% | 17.56 | 7.81 | nebius/fp8 |
| meta-llama/llama-3.1-8b-instruct | deepinfra/fp8 | 56.5% | 66.4% | 42.9% | 13.30 | 5.72 | deepinfra/fp8 |
| meta-llama/llama-3.3-70b-instruct | deepinfra/turbo | 52.5% | 57.1% | 27.1% | 93.53 | 56.50 | deepinfra/turbo |
| meta-llama/llama-4-scout | deepinfra/fp8/flex | 50.0% | 49.4% | 33.0% | 86.54 | 18.14 | deepinfra/fp8/priority |
| mistralai/mistral-nemo | nextbit/int4 | 74.3% | 69.0% | 44.1% | 7.69 | 2.67 | nextbit/int4 |
| moonshotai/kimi-k2.5 | siliconflow/int4 | 55.6% | 57.3% | 57.3% | 299.27 | 76.81 | siliconflow/int4 |
| openai/gpt-oss-120b | nebius/fp4 | 57.7% | 62.3% | 27.5% | 28.61 | 23.94 | nebius/fp4 |
| openai/gpt-oss-20b | amazon-bedrock/eu-west-1 | 57.1% | 61.8% | 17.5% | 13.18 | 7.63 | amazon-bedrock/eu-west-1 |
| qwen/qwen-2.5-72b-instruct | deepinfra/fp8/flex | 50.0% | 49.8% | 49.8% | 96.79 | 9.58 | deepinfra/fp8 |
| qwen/qwen3-14b | nextbit/int4 | 77.2% | 78.7% | 77.3% | 8.91 | 1.26 | nextbit/int4 |
| qwen/qwen3-30b-a3b | deepinfra/fp8/flex | 50.0% | 49.5% | 33.1% | 27.63 | 5.68 | deepinfra/fp8/priority |
| qwen/qwen3-32b | deepinfra/fp8/flex | 50.0% | 49.6% | 21.0% | 47.22 | 16.47 | siliconflow/fp8 |
| qwen/qwen3.5-397b-a17b | deepinfra/fp8/flex | 50.0% | 50.1% | 14.2% | 134.91 | 89.44 | venice |
| z-ai/glm-5 | siliconflow/fp8 | 53.5% | 54.9% | 37.9% | 473.80 | 188.84 | siliconflow/fp8 |

## Price and latency constraints

Limiting each request to twice the cheapest listed task price changes 3/17 choices. The table lists switches, with extra expected carbon relative to the unconstrained minimum. A separate 1,000 ms median latency limit leaves 0/17 models eligible. All latency readings are missing. This gate excludes unknowns and says nothing about real speed.

| Model | Capped choice | Original USD | Capped USD | Extra mg |
|---|---|---:|---:|---:|
| google/gemma-3-12b-it | deepinfra/bf16/flex | 0.0007500 | 0.0001200 | 20.28 |
| openai/gpt-oss-120b | coreweave/fp4 | 0.0005250 | 0.0001300 | 13.96 |
| openai/gpt-oss-20b | coreweave/fp4 | 0.0002950 | 0.0001100 | 3.77 |

## Which location disclosure helps?

For one provider and candidate-zone distribution at a time, enumerate its possible placements, recompute all affected conditional means and choose the lowest before averaging over placements. The reduction from the original minimum is the expected value of learning that placement before dispatch. The five highest values below are per request. Overlapping disclosures cannot be added.

| Model | Provider | Zones | Value in mg |
|---|---|---:|---:|
| deepseek/deepseek-r1-0528 | DeepInfra | 5 | 39.70 |
| qwen/qwen3.5-397b-a17b | DeepInfra | 5 | 30.41 |
| meta-llama/llama-3.3-70b-instruct | DeepInfra | 5 | 17.71 |
| qwen/qwen3.5-397b-a17b | Venice | 22 | 17.16 |
| qwen/qwen3.5-397b-a17b | Parasail | 22 | 17.16 |

## Correlated portfolio

One request per model at the fixed minimum-mean picks, regardless of abstention. The exact sum of router midpoints is 1.991 g. Shuffle each model's draws separately to preserve marginal samples while breaking cross-model dependence. These are scenario percentiles for this synthetic mix.

| Dependence | Mean g | 5th percentile g | 95th percentile g |
|---|---:|---:|---:|
| portfolio | 1.997 | 0.644 | 4.175 |
| shuffled | 1.997 | 1.109 | 3.305 |

## Assumptions and sensitivity

- Draw one discrete location per provider and identical zone distribution per scenario. Use repository weights where available and equal mass otherwise. Within a zone, apply one shared uniform grid multiplier from 0.9 to 1.1. No second grid range is applied.
- For IT energy, interpret log(high/low) divided by 3.29 as a scenario standard deviation. Allocate equal log variance to model, hardware class, provider and endpoint load. Share each of the first three by its label. Independent standard normal components enter with coefficient 0.5 each. Correct the lognormal mean by subtracting half the variance in log space. Load is included once.
- Share a uniform PUE shock per provider, symmetric around the midpoint up to the nearer band edge with a floor of one. Factor shares, distribution shapes and grid spread are experimental assumptions.

- Equal weights leave 17/17 high picks below threshold. Largest absolute change in joint share is 15.0 percentage points. Minimum-mean choices change for 2 models.
- Independent locations leave 17/17 high picks below threshold. Largest absolute change in joint share is 28.6 percentage points. Minimum-mean choices change for 0 models.

Each scenario uses 10,000 draws with seed 20261222. The maximum Monte Carlo standard error for a single win share is 0.50 percentage points. This excludes uncertainty about the assumptions. Validate against future paired meter readings with recorded locations, prices and latency before changing thresholds.

Run `python3 scripts/no_network.py -- python3 scripts/routing_study.py --check` to replay the audit and simulations. Use `--write` for the report and JSON/CSV under `research_notes/Joint routing/`. Audit result digest is `1ec5c2005eacb970a1f7516ee5c40b847029a6e0c5bdea016b261191d426b754`.
