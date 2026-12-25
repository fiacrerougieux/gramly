# Router baseline audit: full task carbon vs. grid-only, price, and speed

*Generated: 2026-12-25 (`grams-per-token v0.13.0`) by `scripts/audit_router_baselines.py`.*
*Source: saved snapshot `openrouter_endpoints_snapshot.json` (fetched 2026-12-05), annual grid averages. Representative workload: `1500` prompt / `500` output tokens (operational CO2e).*
*Run `python3 scripts/audit_router_baselines.py --verify` to check the inputs, numerical results, headline and this report offline. The replay also lists any changed source files.*

## 1. When can we choose an endpoint?

The router abstained on **15/17 models (88.2%)**. We compared 97 endpoints in total, ranking them within each model by their upper CO2e estimate. The leader needs a paired score of at least 0.85 against every alternative, and a lead that moderate server load alone could not reverse. We have no load readings for non-GPU chips, so those pairs use the score only.

For **17 of 17 models**, the leader’s full range overlaps every alternative. The paired score can still distinguish endpoints because it cancels shared model and hardware assumptions when both have the same IT energy estimate, while retaining uncertainty about serving load. We have no paired meter readings to calibrate these scores or verify a reduction in emissions.

**Server load can reverse these rankings.** We could check 12 models, using the lowest middle estimate as the leader. In the median case it loses its lead if load makes its server use 1.09 times the energy per token of the closest alternative. 2 of 12 leads are larger than the spread in our readings at moderate load, and 0 are larger than the spread between busy and quiet servers. Providers do not publish their load.

The tables compare rankings even when the router abstains. Carbon differences use the baseline as the denominator. A positive difference means the carbon ranking gives a lower estimate. A positive cost delta means it costs more.

| Strategy | Baseline compared | Applicable models | Disagreement rate | Median attributed mid CO2e diff (when disagree) | Median attributed high CO2e diff (when disagree) | Median cost delta (when disagree) |
|---|---|---:|---:|---:|---:|---:|
| Conservative (`high`) | Grid-only (`PUE x I`) | 17 | **9/17 (52.9%)** | +48.3% | +45.2% | -17.8% |
| Conservative (`high`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Conservative (`high`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +51.2% | +51.2% | -2.3% |
| Conservative (`high`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +56.9% | +54.5% | +333.8% |
| Conservative (`high`) | Fastest (`:nitro`) | 0 | - | - | - | - |
| Midpoint (`mid`) | Grid-only (`PUE x I`) | 17 | **2/17 (11.8%)** | +18.6% | +35.3% | -14.8% |
| Midpoint (`mid`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Midpoint (`mid`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +51.2% | +51.2% | -2.3% |
| Midpoint (`mid`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +56.9% | +54.5% | +333.8% |
| Midpoint (`mid`) | Fastest (`:nitro`) | 0 | - | - | - | - |

## 2. Where full task carbon disagrees with grid-only (`PUE x I`)

The full estimate multiplies IT energy by facility overhead (PUE) and grid intensity. The grid-only ranking omits IT energy.

| Model | Strategy | Carbon leader (HW · grid·PUE · mid mg) | Grid-only leader (HW · grid·PUE · mid mg) | Attributed mid diff | Attributed high diff |
|---|---|---|---|---:|---:|
| deepseek/deepseek-chat | high | `deepinfra/fp4/flex` (mix:b200+h200, 339 g/kWh, 225.3 mg) | `streamlake` (h800, 641 g/kWh, 964.2 mg) | +76.6% | +74.6% |
| deepseek/deepseek-r1-0528 | high | `deepinfra/fp4/flex` (mix:b200+h200, 339 g/kWh, 225.3 mg) | `siliconflow/fp8` (mix:b200+h200, 493 g/kWh, 398.8 mg) | +43.5% | +38.9% |
| meta-llama/llama-3.1-8b-instruct | high | `deepinfra/fp8` (h200, 339 g/kWh, 9.5 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 18.3 mg) | +48.3% | +45.2% |
| meta-llama/llama-3.3-70b-instruct | high | `deepinfra/turbo` (h200, 339 g/kWh, 66.5 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 137.1 mg) | +51.5% | +49.0% |
| moonshotai/kimi-k2.5 | high | `siliconflow/int4` (mix:b200+h200, 493 g/kWh, 290.8 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 372.6 mg) | +21.9% | +44.6% |
| moonshotai/kimi-k2.5 | mid | `siliconflow/int4` (mix:b200+h200, 493 g/kWh, 290.8 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 372.6 mg) | +21.9% | +44.6% |
| openai/gpt-oss-120b | high | `nebius/fp4` (b200, 254 g/kWh, 23.8 mg) | `amazon-bedrock/eu-west-1` (mix:b200+h200+trainium2+trainium3, 285 g/kWh, 59.5 mg) | +60.0% | +46.5% |
| qwen/qwen3-32b | high | `deepinfra/fp8/flex` (h200, 339 g/kWh, 33.6 mg) | `siliconflow/fp8` (mix:b200+h100, 493 g/kWh, 53.1 mg) | +36.7% | +22.8% |
| qwen/qwen3.5-397b-a17b | high | `deepinfra/fp8/flex` (mix:b200+h200, 339 g/kWh, 95.9 mg) | `alibaba` (mix:h100+h200, 606 g/kWh, 255.9 mg) | +62.5% | +61.2% |
| z-ai/glm-5 | high | `siliconflow/fp8` (mix:b200+h200, 493 g/kWh, 460.4 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 543.3 mg) | +15.3% | +26.1% |
| z-ai/glm-5 | mid | `siliconflow/fp8` (mix:b200+h200, 493 g/kWh, 460.4 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 543.3 mg) | +15.3% | +26.1% |

## 3. Full task carbon vs. cheapest (`:floor`) per model (`strategy='high'`)

The lowest paired score is rounded to three decimals. The decision uses the unrounded value.

| Model | Endpoints (pinned) | Decision | Lowest paired score | Lowest upper estimate | Mid / High mg | $/1k reqs | Cheapest (`:floor`) | Mid / High mg | $/1k reqs | Attributed mid diff | Cost delta |
|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| `deepseek/deepseek-chat` | 3 (1) | Abstain | 0.500 | `deepinfra/fp4/flex` | 225.3 / 1014.5 | $0.740 | `deepinfra/fp4/flex` | 225.3 / 1014.5 | $0.740 | 0.0% (same) | 0.0% |
| `deepseek/deepseek-r1-0528` | 4 (1) | Abstain | 0.500 | `deepinfra/fp4/flex` | 225.3 / 1014.5 | $1.460 | `deepinfra/fp4/flex` | 225.3 / 1014.5 | $1.460 | 0.0% (same) | 0.0% |
| `google/gemma-3-12b-it` | 4 (1) | Clears threshold | 0.859 | `nextbit/int4` | 8.2 / 14.1 | $0.750 | `deepinfra/bf16/flex` | 20.2 / 53.1 | $0.120 | **+59.6%** | +525% |
| `google/gemma-3-27b-it` | 6 (1) | Abstain | 0.577 | `nextbit/fp8` | 17.6 / 35.1 | $0.295 | `deepinfra/fp8/flex` | 28.5 / 69.9 | $0.160 | **+38.4%** | +84% |
| `meta-llama/llama-3.1-8b-instruct` | 4 (1) | Abstain | 0.700 | `deepinfra/fp8` | 9.5 / 22.5 | $0.050 | `deepinfra/fp8` | 9.5 / 22.5 | $0.050 | 0.0% (same) | 0.0% |
| `meta-llama/llama-3.3-70b-instruct` | 7 (1) | Abstain | 0.641 | `deepinfra/turbo` | 66.5 / 167.2 | $0.310 | `deepinfra/turbo` | 66.5 / 167.2 | $0.310 | 0.0% (same) | 0.0% |
| `meta-llama/llama-4-scout` | 3 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 61.5 / 183.8 | $0.240 | `deepinfra/fp8/flex` | 61.5 / 183.8 | $0.240 | 0.0% (same) | 0.0% |
| `mistralai/mistral-nemo` | 6 (2) | Clears threshold | 0.955 | `mistral/eu` | 3.2 / 7.0 | $0.300 | `io-net/fp8` | 22.0 / 53.0 | $0.038 | **+85.3%** | +697% |
| `moonshotai/kimi-k2.5` | 2 (1) | Abstain | 0.582 | `siliconflow/int4` | 290.8 / 830.4 | $2.000 | `siliconflow/int4` | 290.8 / 830.4 | $2.000 | 0.0% (same) | 0.0% |
| `openai/gpt-oss-120b` | 21 (2) | Abstain | 0.656 | `nebius/fp4` | 23.8 / 105.9 | $0.525 | `near-ai/fp4` | 69.9 / 201.3 | $0.120 | **+66.0%** | +338% |
| `openai/gpt-oss-20b` | 11 (1) | Abstain | 0.584 | `amazon-bedrock/eu-west-1` | 13.2 / 37.4 | $0.295 | `darkbloom/fp4` | 24.7 / 73.9 | $0.068 | **+46.6%** | +334% |
| `qwen/qwen-2.5-72b-instruct` | 2 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 68.8 / 173.2 | $0.592 | `deepinfra/fp8/flex` | 68.8 / 173.2 | $0.592 | 0.0% (same) | 0.0% |
| `qwen/qwen3-14b` | 4 (1) | Abstain | 0.763 | `nextbit/int4` | 8.9 / 15.7 | $0.425 | `deepinfra/fp8/flex` | 16.0 / 38.9 | $0.240 | **+44.5%** | +77% |
| `qwen/qwen3-30b-a3b` | 3 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 19.6 / 57.3 | $0.344 | `deepinfra/fp8/flex` | 19.6 / 57.3 | $0.344 | 0.0% (same) | 0.0% |
| `qwen/qwen3-32b` | 5 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 33.6 / 82.8 | $0.208 | `deepinfra/fp8/flex` | 33.6 / 82.8 | $0.208 | 0.0% (same) | 0.0% |
| `qwen/qwen3.5-397b-a17b` | 7 (2) | Abstain | 0.500 | `deepinfra/fp8/flex` | 95.9 / 420.4 | $1.740 | `deepinfra/fp8/flex` | 95.9 / 420.4 | $1.740 | 0.0% (same) | 0.0% |
| `z-ai/glm-5` | 5 (3) | Abstain | 0.553 | `siliconflow/fp8` | 460.4 / 1544.0 | $2.700 | `streamlake/fp8` | 1069.0 / 3389.4 | $1.860 | **+56.9%** | +45% |

## 4. What the comparisons can tell us

- **Attribution.** The estimates use average grid intensity. Tracking how much electricity generation actually changed would require different evidence. The conservative strategy minimises the high estimate by construction.
- **Annual grid.** The offline replay uses annual means for both rankings. Their agreement cannot tell us how much hourly routing would change.
- **Equal weights.** We give each endpoint the same weight because we do not know the actual traffic split. We count a disagreement when the mean midpoint exceeds the carbon leader’s midpoint by more than 1%.
- **Price and speed.** Each baseline needs at least one endpoint with the relevant data. Missing throughput or prices limit these comparisons. Switching endpoints can also lose cached prompts, a cost this one-request comparison omits.

To test a decision, run the same workload on the leading endpoint and its closest alternative. Record the serving region, hardware, load and energy at the same meter boundary on both.
