# Router baseline audit: full task carbon vs. grid-only, price, and speed

*Generated: 2026-12-27 (`grams-per-token v0.13.0`) by `scripts/audit_router_baselines.py`.*
*Source: saved snapshot `openrouter_endpoints_snapshot.json` (fetched 2026-12-05), annual grid averages. Representative workload: `1500` prompt / `500` output tokens (operational CO2e).*
*Run `python3 scripts/audit_router_baselines.py --verify` to check the inputs, numerical results, headline and this report offline. The replay also lists any changed source files.*

## 1. When can we choose an endpoint?

The router abstained on **15/17 models (88.2%)**. We compared 97 endpoints in total, ranking them within each model by their upper CO2e estimate. The leader needs a paired score of at least 0.85 against every alternative, and a lead that moderate server load alone could not reverse. We have no load readings for non-GPU chips, so those pairs use the score only.

For **17 of 17 models**, the leader’s full range overlaps every alternative. The paired score can still distinguish endpoints because it cancels shared model and hardware assumptions when both have the same IT energy estimate, while retaining uncertainty about serving load. We have no paired meter readings to calibrate these scores or verify a reduction in emissions.

**Server load can reverse these rankings.** We could check 12 models, using the lowest middle estimate as the leader. In the median case it loses its lead if load makes its server use 1.07 times the energy per token of the closest alternative. 2 of 12 leads are larger than the spread in our readings at moderate load, and 0 are larger than the spread between busy and quiet servers. Providers do not publish their load.

The tables compare rankings even when the router abstains. Carbon differences use the baseline as the denominator. A positive difference means the carbon ranking gives a lower estimate. A positive cost delta means it costs more.

| Strategy | Baseline compared | Applicable models | Disagreement rate | Median attributed mid CO2e diff (when disagree) | Median attributed high CO2e diff (when disagree) | Median cost delta (when disagree) |
|---|---|---:|---:|---:|---:|---:|
| Conservative (`high`) | Grid-only (`PUE x I`) | 17 | **9/17 (52.9%)** | +40.2% | +35.5% | -17.8% |
| Conservative (`high`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Conservative (`high`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +45.4% | +57.9% | -2.3% |
| Conservative (`high`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +55.7% | +64.6% | +333.8% |
| Conservative (`high`) | Fastest (`:nitro`) | 0 | - | - | - | - |
| Midpoint (`mid`) | Grid-only (`PUE x I`) | 17 | **3/17 (17.6%)** | +19.7% | +35.5% | -15.3% |
| Midpoint (`mid`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Midpoint (`mid`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +45.4% | +57.9% | -2.3% |
| Midpoint (`mid`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +55.7% | +64.6% | +333.8% |
| Midpoint (`mid`) | Fastest (`:nitro`) | 0 | - | - | - | - |

## 2. Where full task carbon disagrees with grid-only (`PUE x I`)

The full estimate multiplies IT energy by facility overhead (PUE) and grid intensity. The grid-only ranking omits IT energy.

| Model | Strategy | Carbon leader (HW · grid·PUE · mid mg) | Grid-only leader (HW · grid·PUE · mid mg) | Attributed mid diff | Attributed high diff |
|---|---|---|---|---:|---:|
| deepseek/deepseek-chat | high | `deepinfra/fp4/flex` (mix:b200+h200, 418 g/kWh, 277.7 mg) | `streamlake` (h800, 641 g/kWh, 964.2 mg) | +71.2% | +65.8% |
| deepseek/deepseek-r1-0528 | high | `deepinfra/fp4/flex` (mix:b200+h200, 418 g/kWh, 277.7 mg) | `streamlake` (h800, 641 g/kWh, 964.2 mg) | +71.2% | +65.8% |
| meta-llama/llama-3.1-8b-instruct | high | `deepinfra/fp8` (h200, 418 g/kWh, 11.7 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 18.3 mg) | +36.2% | +21.8% |
| meta-llama/llama-3.3-70b-instruct | high | `deepinfra/turbo` (h200, 418 g/kWh, 82.0 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 137.1 mg) | +40.2% | +27.8% |
| moonshotai/kimi-k2.5 | high | `siliconflow/int4` (mix:b200+h200, 507 g/kWh, 299.3 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 372.6 mg) | +19.7% | +35.5% |
| moonshotai/kimi-k2.5 | mid | `siliconflow/int4` (mix:b200+h200, 507 g/kWh, 299.3 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 372.6 mg) | +19.7% | +35.5% |
| openai/gpt-oss-120b | high | `nebius/fp4` (b200, 305 g/kWh, 28.6 mg) | `amazon-bedrock/eu-west-1` (mix:b200+h200+trainium2+trainium3, 285 g/kWh, 59.5 mg) | +51.9% | +40.0% |
| openai/gpt-oss-120b | mid | `nebius/fp4` (b200, 305 g/kWh, 28.6 mg) | `amazon-bedrock/eu-west-1` (mix:b200+h200+trainium2+trainium3, 285 g/kWh, 59.5 mg) | +51.9% | +40.0% |
| qwen/qwen3-32b | high | `deepinfra/fp8/flex` (h200, 418 g/kWh, 41.4 mg) | `siliconflow/fp8` (mix:b200+h100, 507 g/kWh, 54.6 mg) | +24.2% | +10.6% |
| qwen/qwen3.5-397b-a17b | high | `deepinfra/fp8/flex` (mix:b200+h200, 418 g/kWh, 118.3 mg) | `alibaba` (mix:h100+h200, 606 g/kWh, 255.9 mg) | +53.8% | +47.7% |
| z-ai/glm-5 | high | `siliconflow/fp8` (mix:b200+h200, 507 g/kWh, 473.8 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 543.3 mg) | +12.8% | +15.2% |
| z-ai/glm-5 | mid | `siliconflow/fp8` (mix:b200+h200, 507 g/kWh, 473.8 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 543.3 mg) | +12.8% | +15.2% |

## 3. Full task carbon vs. cheapest (`:floor`) per model (`strategy='high'`)

The lowest paired score is rounded to three decimals. The decision uses the unrounded value.

| Model | Endpoints (pinned) | Decision | Lowest paired score | Lowest upper estimate | Mid / High mg | $/1k reqs | Cheapest (`:floor`) | Mid / High mg | $/1k reqs | Attributed mid diff | Cost delta |
|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| `deepseek/deepseek-chat` | 3 (1) | Abstain | 0.500 | `deepinfra/fp4/flex` | 277.7 / 1366.7 | $0.740 | `deepinfra/fp4/flex` | 277.7 / 1366.7 | $0.740 | 0.0% (same) | 0.0% |
| `deepseek/deepseek-r1-0528` | 4 (1) | Abstain | 0.500 | `deepinfra/fp4/flex` | 277.7 / 1366.7 | $1.460 | `deepinfra/fp4/flex` | 277.7 / 1366.7 | $1.460 | 0.0% (same) | 0.0% |
| `google/gemma-3-12b-it` | 4 (1) | Clears threshold | 0.882 | `nextbit/int4` | 8.2 / 14.1 | $0.750 | `deepinfra/bf16/flex` | 24.9 / 74.8 | $0.120 | **+67.3%** | +525% |
| `google/gemma-3-27b-it` | 6 (1) | Abstain | 0.644 | `nextbit/fp8` | 17.6 / 35.1 | $0.295 | `deepinfra/fp8/flex` | 35.2 / 99.3 | $0.160 | **+50.1%** | +84% |
| `meta-llama/llama-3.1-8b-instruct` | 4 (1) | Abstain | 0.632 | `deepinfra/fp8` | 11.7 / 32.1 | $0.050 | `deepinfra/fp8` | 11.7 / 32.1 | $0.050 | 0.0% (same) | 0.0% |
| `meta-llama/llama-3.3-70b-instruct` | 7 (1) | Abstain | 0.573 | `deepinfra/turbo` | 82.0 / 236.8 | $0.310 | `deepinfra/turbo` | 82.0 / 236.8 | $0.310 | 0.0% (same) | 0.0% |
| `meta-llama/llama-4-scout` | 3 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 75.9 / 255.2 | $0.240 | `deepinfra/fp8/flex` | 75.9 / 255.2 | $0.240 | 0.0% (same) | 0.0% |
| `mistralai/mistral-nemo` | 6 (2) | Clears threshold | 0.960 | `mistral/eu` | 3.2 / 7.0 | $0.300 | `io-net/fp8` | 21.8 / 52.9 | $0.038 | **+85.2%** | +697% |
| `moonshotai/kimi-k2.5` | 2 (1) | Abstain | 0.571 | `siliconflow/int4` | 299.3 / 967.2 | $2.000 | `siliconflow/int4` | 299.3 / 967.2 | $2.000 | 0.0% (same) | 0.0% |
| `openai/gpt-oss-120b` | 21 (1) | Abstain | 0.595 | `nebius/fp4` | 28.6 / 118.7 | $0.525 | `near-ai/fp4` | 69.4 / 200.7 | $0.120 | **+58.8%** | +338% |
| `openai/gpt-oss-20b` | 11 (1) | Abstain | 0.592 | `amazon-bedrock/eu-west-1` | 13.2 / 37.4 | $0.295 | `darkbloom/fp4` | 24.5 / 73.7 | $0.068 | **+46.2%** | +334% |
| `qwen/qwen-2.5-72b-instruct` | 2 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 84.9 / 245.2 | $0.592 | `deepinfra/fp8/flex` | 84.9 / 245.2 | $0.592 | 0.0% (same) | 0.0% |
| `qwen/qwen3-14b` | 4 (1) | Abstain | 0.807 | `nextbit/int4` | 8.9 / 15.7 | $0.425 | `deepinfra/fp8/flex` | 19.8 / 55.4 | $0.240 | **+54.9%** | +77% |
| `qwen/qwen3-30b-a3b` | 3 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 24.2 / 79.8 | $0.344 | `deepinfra/fp8/flex` | 24.2 / 79.8 | $0.344 | 0.0% (same) | 0.0% |
| `qwen/qwen3-32b` | 5 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 41.4 / 117.5 | $0.208 | `deepinfra/fp8/flex` | 41.4 / 117.5 | $0.208 | 0.0% (same) | 0.0% |
| `qwen/qwen3.5-397b-a17b` | 7 (2) | Abstain | 0.500 | `deepinfra/fp8/flex` | 118.3 / 567.2 | $1.740 | `deepinfra/fp8/flex` | 118.3 / 567.2 | $1.740 | 0.0% (same) | 0.0% |
| `z-ai/glm-5` | 5 (3) | Abstain | 0.543 | `siliconflow/fp8` | 473.8 / 1771.6 | $2.700 | `streamlake/fp8` | 1069.0 / 3389.4 | $1.860 | **+55.7%** | +45% |

## 4. What the comparisons can tell us

- **Attribution.** The estimates use average grid intensity. Tracking how much electricity generation actually changed would require different evidence. The conservative strategy minimises the high estimate by construction.
- **Annual grid.** The offline replay uses annual means for both rankings. Their agreement cannot tell us how much hourly routing would change.
- **Equal weights.** We give each endpoint the same weight because we do not know the actual traffic split. We count a disagreement when the mean midpoint exceeds the carbon leader’s midpoint by more than 1%.
- **Price and speed.** Each baseline needs at least one endpoint with the relevant data. Missing throughput or prices limit these comparisons. Switching endpoints can also lose cached prompts, a cost this one-request comparison omits.

To test a decision, run the same workload on the leading endpoint and its closest alternative. Record the serving region, hardware, load and energy at the same meter boundary on both.
