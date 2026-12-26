# How often does a carbon routing choice win jointly?

**Keep the production router unchanged.** At an illustrative 85% cutoff, the existing high strategy falls below threshold on 15/17 models using its weakest pair score. The same endpoint falls below on 16/17 using simulated pair scores and 17/17 using joint wins. The simulation has no metered winners. These counts measure sensitivity to assumptions, not calibration or emissions avoided.

The [baseline audit](../../reports/Router%20baseline%20audit.md) supplies 97 endpoints, 1,500 prompt and 500 output tokens per request, with annual electricity intensities. The simulation preserves each midpoint in expectation. Minimising expected regret therefore selects a minimum midpoint by construction. This agrees with the high pick on 17/17 models, including 7 tied minima resolved in audit order.

## Same decision under three scores

Pair is the production score. Sim pair is the weakest head-to-head win frequency in the joint draws. Joint is the share of draws beating all other endpoints. Split exact ties evenly. Regret averages the excess over the lowest operational mgCO2e in each draw. The highest win frequency can favour a different endpoint from the lowest expected loss. Small win differences are sensitive to simulation noise.

| Model | High pick | Pair | Sim pair | Joint | Mean mg | Regret mg | Most frequent winner |
|---|---|---:|---:|---:|---:|---:|---|
| deepseek/deepseek-chat | deepinfra/fp4/flex | 50.0% | 48.9% | 45.6% | 277.73 | 78.90 | deepinfra/fp4 |
| deepseek/deepseek-r1-0528 | deepinfra/fp4/flex | 50.0% | 50.2% | 35.9% | 277.73 | 114.06 | deepinfra/fp4 |
| google/gemma-3-12b-it | nextbit/int4 | 88.2% | 73.6% | 70.5% | 8.16 | 1.15 | nextbit/int4 |
| google/gemma-3-27b-it | nextbit/fp8 | 57.7% | 45.8% | 26.3% | 17.56 | 8.96 | nebius/fp8 |
| meta-llama/llama-3.1-8b-instruct | deepinfra/fp8 | 63.2% | 70.2% | 49.1% | 11.66 | 4.83 | deepinfra/fp8 |
| meta-llama/llama-3.3-70b-instruct | deepinfra/turbo | 57.3% | 62.8% | 34.4% | 82.02 | 46.57 | deepinfra/turbo |
| meta-llama/llama-4-scout | deepinfra/fp8/flex | 50.0% | 50.0% | 33.6% | 75.89 | 15.49 | deepinfra/fp8/flex |
| mistralai/mistral-nemo | mistral/eu | 96.0% | 87.8% | 75.9% | 3.23 | 0.30 | mistral/eu |
| moonshotai/kimi-k2.5 | siliconflow/int4 | 57.1% | 57.3% | 57.3% | 299.27 | 72.41 | siliconflow/int4 |
| openai/gpt-oss-120b | nebius/fp4 | 66.7% | 66.5% | 33.9% | 23.79 | 18.17 | nebius/fp4 |
| openai/gpt-oss-20b | amazon-bedrock/eu-west-1 | 59.2% | 61.9% | 16.2% | 13.18 | 7.87 | amazon-bedrock/eu-west-1 |
| qwen/qwen-2.5-72b-instruct | deepinfra/fp8/flex | 50.0% | 50.0% | 50.0% | 84.88 | 8.50 | deepinfra/fp8/flex |
| qwen/qwen3-14b | nextbit/int4 | 80.7% | 67.8% | 65.6% | 8.91 | 1.69 | nextbit/int4 |
| qwen/qwen3-30b-a3b | deepinfra/fp8/flex | 50.0% | 49.5% | 33.1% | 24.22 | 4.93 | deepinfra/fp8/priority |
| qwen/qwen3-32b | deepinfra/fp8/flex | 50.0% | 50.2% | 22.8% | 41.40 | 14.14 | siliconflow/fp8 |
| qwen/qwen3.5-397b-a17b | deepinfra/fp8/flex | 50.0% | 49.8% | 18.1% | 118.30 | 72.03 | parasail/fp8 |
| z-ai/glm-5 | siliconflow/fp8 | 54.3% | 55.1% | 38.1% | 473.80 | 180.73 | siliconflow/fp8 |

## Price and latency constraints

Limiting each request to twice the cheapest listed task price changes 4/17 choices. The table lists switches, with extra expected carbon relative to the unconstrained minimum. A separate 1,000 ms median latency limit leaves 0/17 models eligible. All latency readings are missing. This gate excludes unknowns and says nothing about real speed.

| Model | Capped choice | Original USD | Capped USD | Extra mg |
|---|---|---:|---:|---:|
| google/gemma-3-12b-it | deepinfra/bf16/flex | 0.0007500 | 0.0001200 | 16.78 |
| mistralai/mistral-nemo | nextbit/int4 | 0.0003000 | 0.0000600 | 4.46 |
| openai/gpt-oss-120b | coreweave/fp4 | 0.0005250 | 0.0001300 | 18.78 |
| openai/gpt-oss-20b | coreweave/fp4 | 0.0002950 | 0.0001100 | 3.77 |

## Which location disclosure helps?

For one provider and candidate-zone distribution at a time, enumerate its possible placements, recompute all affected conditional means and choose the lowest before averaging over placements. The reduction from the original minimum is the expected value of learning that placement before dispatch. The five highest values below are per request. Overlapping disclosures cannot be added.

| Model | Provider | Zones | Value in mg |
|---|---|---:|---:|
| deepseek/deepseek-r1-0528 | DeepInfra | 6 | 33.08 |
| qwen/qwen3.5-397b-a17b | DeepInfra | 6 | 25.34 |
| z-ai/glm-5 | SiliconFlow | 14 | 15.41 |
| meta-llama/llama-3.3-70b-instruct | DeepInfra | 6 | 14.76 |
| deepseek/deepseek-r1-0528 | SiliconFlow | 14 | 13.25 |

## Correlated portfolio

One request per model at the fixed minimum-mean picks, regardless of abstention. The exact sum of router midpoints is 1.842 g. Shuffle each model's draws separately to preserve marginal samples while breaking cross-model dependence. These are scenario percentiles for this synthetic mix.

| Dependence | Mean g | 5th percentile g | 95th percentile g |
|---|---:|---:|---:|
| portfolio | 1.832 | 0.569 | 3.926 |
| shuffled | 1.832 | 0.979 | 3.050 |

## Assumptions and sensitivity

- Draw one discrete location per provider and identical zone distribution per scenario. Use repository weights where available and equal mass otherwise. Within a zone, apply one shared uniform grid multiplier from 0.9 to 1.1. No second grid range is applied.
- For IT energy, interpret log(high/low) divided by 3.29 as a scenario standard deviation. Allocate equal log variance to model, hardware class, provider and endpoint load. Share each of the first three by its label. Independent standard normal components enter with coefficient 0.5 each. Correct the lognormal mean by subtracting half the variance in log space. Load is included once.
- Share a uniform PUE shock per provider, symmetric around the midpoint up to the nearer band edge with a floor of one. Factor shares, distribution shapes and grid spread are experimental assumptions.

- Equal weights leave 17/17 high picks below threshold. Largest absolute change in joint share is 9.4 percentage points. Minimum-mean choices change for 0 models.
- Independent locations leave 17/17 high picks below threshold. Largest absolute change in joint share is 32.8 percentage points. Minimum-mean choices change for 0 models.

Each scenario uses 10,000 draws with seed 20261222. The maximum Monte Carlo standard error for a single win share is 0.50 percentage points. This excludes uncertainty about the assumptions. Validate against future paired meter readings with recorded locations, prices and latency before changing thresholds.

Run `python3 scripts/no_network.py -- python3 scripts/routing_study.py --check` to replay the audit and simulations. Use `--write` for the report and JSON/CSV under `research_notes/Joint routing/`. Audit result digest is `4ed4ae2ff2bfa803253a3182ca3b4e4ee235a047101b37e3f0d1b9a4f4c026d2`.
