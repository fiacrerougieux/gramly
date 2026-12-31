# Router baseline audit: full task carbon vs. grid-only, price, and speed

*Generated: 2026-12-31 (`grams-per-token v0.14.0`) by `scripts/audit_router_baselines.py`.*
*Source: saved snapshot `openrouter_endpoints_snapshot.json` (fetched 2026-12-05), annual grid averages. Representative workload: `1500` prompt / `500` output tokens (operational CO2e).*
*Run `python3 scripts/audit_router_baselines.py --verify` to check the inputs, numerical results, headline and this report offline. The replay also lists any changed source files.*

## 1. When can we choose an endpoint?

The router abstained on **17/17 models (100.0%)**. We compared 97 endpoints in total, ranking them within each model by their upper CO2e estimate. The leader needs a paired score of at least 0.85 against every alternative, and a lead that moderate server load alone could not reverse. Unsupported load, incompatible precision or accounting, missing zones, a failed reference power check or a possible loss of the lead across the candidate grid intensities also block a pick.

For 3 of these models only one host was listed, at several prices with the same estimate, so there was no host to choose. The other 14 had a real choice.

For **17 of 17 models**, the leader’s full range overlaps every alternative. The paired score can still distinguish endpoints because it cancels shared model and hardware assumptions when both have the same IT energy estimate, while retaining uncertainty about serving load. We have no paired meter readings of two hosts to calibrate these scores or verify a reduction in emissions. On public readings of one model on two GPUs, we [measured how much error is shared](Same%20model%20on%20two%20GPUs.md).

**Server load can reverse these rankings.** We could check 10 models, using the lowest middle estimate as the leader. In the median case it loses its lead if load makes its server use 1.0 times the energy per token of the closest alternative. 3 of 10 leads are larger than the spread in our readings at moderate load, and 0 are larger than the spread between busy and quiet servers. Providers do not publish their load.

For each endpoint the score uses the larger log distance from its midpoint to either bound, divided by 1.645. This is a scale assumption. Pairwise scores give no simultaneous guarantee across providers.

The offline annual baseline is identical by construction and omitted from the comparisons.

The tables compare rankings even when the router abstains. Carbon differences use the baseline as the denominator. A positive difference means the carbon ranking gives a lower estimate. A positive cost delta means it costs more.

| Strategy | Baseline compared | Applicable models | Disagreement rate | Median attributed mid CO2e diff (when disagree) | Median attributed high CO2e diff (when disagree) | Median cost delta (when disagree) |
|---|---|---:|---:|---:|---:|---:|
| Conservative (`high`) | Grid-only (`PUE x I`) | 17 | **9/17 (52.9%)** | +31.8% | +35.5% | -27.0% |
| Conservative (`high`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +43.2% | +57.5% | -11.3% |
| Conservative (`high`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +58.8% | +65.9% | +84.4% |
| Conservative (`high`) | Fastest (`:nitro`) | 0 | - | - | - | - |
| Midpoint (`mid`) | Grid-only (`PUE x I`) | 17 | **5/17 (29.4%)** | +51.9% | +40.0% | -16.7% |
| Midpoint (`mid`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +43.2% | +57.5% | -11.3% |
| Midpoint (`mid`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +58.8% | +65.9% | +84.4% |
| Midpoint (`mid`) | Fastest (`:nitro`) | 0 | - | - | - | - |

## 2. Where full task carbon disagrees with grid-only (`PUE x I`)

The full estimate multiplies IT energy by facility overhead (PUE) and grid intensity. The grid-only ranking omits IT energy.

| Model | Strategy | Carbon leader (HW · grid·PUE · mid mg) | Grid-only leader (HW · grid·PUE · mid mg) | Attributed mid diff | Attributed high diff |
|---|---|---|---|---:|---:|
| deepseek/deepseek-chat | high | `deepinfra/fp4/flex` (mix:b200+h200, 477 g/kWh, 316.7 mg) | `streamlake` (h800, 641 g/kWh, 964.2 mg) | +67.2% | +63.2% |
| deepseek/deepseek-r1-0528 | high | `deepinfra/fp4/flex` (mix:b200+h200, 477 g/kWh, 316.7 mg) | `streamlake` (h800, 641 g/kWh, 964.2 mg) | +67.2% | +63.2% |
| meta-llama/llama-3.1-8b-instruct | high | `deepinfra/fp8` (h200, 477 g/kWh, 13.3 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 18.3 mg) | +27.3% | +19.2% |
| meta-llama/llama-3.1-8b-instruct | mid | `deepinfra/fp8` (h200, 477 g/kWh, 13.3 mg) | `groq` (non_gpu, 432 g/kWh, 49.3 mg) | +73.0% | +88.2% |
| meta-llama/llama-3.3-70b-instruct | high | `deepinfra/turbo` (h200, 477 g/kWh, 93.5 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 137.1 mg) | +31.8% | +25.0% |
| meta-llama/llama-3.3-70b-instruct | mid | `deepinfra/turbo` (h200, 477 g/kWh, 93.5 mg) | `groq` (non_gpu, 432 g/kWh, 369.4 mg) | +74.7% | +88.6% |
| moonshotai/kimi-k2.5 | high | `siliconflow/int4` (mix:b200+h200, 507 g/kWh, 299.3 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 372.6 mg) | +19.7% | +35.5% |
| moonshotai/kimi-k2.5 | mid | `siliconflow/int4` (mix:b200+h200, 507 g/kWh, 299.3 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 372.6 mg) | +19.7% | +35.5% |
| openai/gpt-oss-120b | high | `nebius/fp4` (b200, 305 g/kWh, 28.6 mg) | `amazon-bedrock/eu-west-1` (mix:b200+h200+trainium2+trainium3, 285 g/kWh, 59.5 mg) | +51.9% | +40.0% |
| openai/gpt-oss-120b | mid | `nebius/fp4` (b200, 305 g/kWh, 28.6 mg) | `amazon-bedrock/eu-west-1` (mix:b200+h200+trainium2+trainium3, 285 g/kWh, 59.5 mg) | +51.9% | +40.0% |
| qwen/qwen3-32b | high | `deepinfra/fp8/flex` (h200, 477 g/kWh, 47.2 mg) | `siliconflow/fp8` (mix:b200+h100, 507 g/kWh, 54.6 mg) | +13.6% | +7.2% |
| qwen/qwen3.5-397b-a17b | high | `deepinfra/fp8/flex` (mix:b200+h200, 477 g/kWh, 134.9 mg) | `streamlake` (h800, 641 g/kWh, 323.9 mg) | +58.4% | +55.7% |
| z-ai/glm-5 | high | `siliconflow/fp8` (mix:b200+h200, 507 g/kWh, 473.8 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 543.3 mg) | +12.8% | +15.2% |
| z-ai/glm-5 | mid | `siliconflow/fp8` (mix:b200+h200, 507 g/kWh, 473.8 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 543.3 mg) | +12.8% | +15.2% |

## 3. Full task carbon vs. cheapest (`:floor`) per model (`strategy='high'`)

The lowest paired score is rounded to three decimals. The decision uses the unrounded value.

| Model | Endpoints (pinned) | Decision | Lowest paired score | Lowest upper estimate | Mid / High mg | $/1k reqs | Cheapest (`:floor`) | Mid / High mg | $/1k reqs | Attributed mid diff | Cost delta |
|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| `deepseek/deepseek-chat` | 3 (1) | Abstain | 0.500 | `deepinfra/fp4/flex` | 316.7 / 1467.1 | $0.740 | `deepinfra/fp4/flex` | 316.7 / 1467.1 | $0.740 | 0.0% (same) | 0.0% |
| `deepseek/deepseek-r1-0528` | 4 (1) | Abstain | 0.500 | `deepinfra/fp4/flex` | 316.7 / 1467.1 | $1.460 | `deepinfra/fp4/flex` | 316.7 / 1467.1 | $1.460 | 0.0% (same) | 0.0% |
| `google/gemma-3-12b-it` | 4 (1) | Abstain | 0.842 | `nextbit/int4` | 8.2 / 14.1 | $0.750 | `deepinfra/bf16/flex` | 28.4 / 78.0 | $0.120 | **+71.3%** | +525% |
| `google/gemma-3-27b-it` | 6 (1) | Abstain | 0.606 | `nextbit/fp8` | 17.6 / 35.1 | $0.295 | `deepinfra/fp8/flex` | 40.1 / 102.9 | $0.160 | **+56.2%** | +84% |
| `meta-llama/llama-3.1-8b-instruct` | 4 (1) | Abstain | 0.565 | `deepinfra/fp8` | 13.3 / 33.1 | $0.050 | `deepinfra/fp8` | 13.3 / 33.1 | $0.050 | 0.0% (same) | 0.0% |
| `meta-llama/llama-3.3-70b-instruct` | 7 (1) | Abstain | 0.525 | `deepinfra/turbo` | 93.5 / 246.0 | $0.310 | `deepinfra/turbo` | 93.5 / 246.0 | $0.310 | 0.0% (same) | 0.0% |
| `meta-llama/llama-4-scout` | 3 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 86.5 / 268.5 | $0.240 | `deepinfra/fp8/flex` | 86.5 / 268.5 | $0.240 | 0.0% (same) | 0.0% |
| `mistralai/mistral-nemo` | 6 (1) | Abstain | 0.743 | `nextbit/int4` | 7.7 / 13.4 | $0.060 | `io-net/fp8` | 21.8 / 52.9 | $0.038 | **+64.8%** | +59% |
| `moonshotai/kimi-k2.5` | 2 (1) | Abstain | 0.556 | `siliconflow/int4` | 299.3 / 967.2 | $2.000 | `siliconflow/int4` | 299.3 / 967.2 | $2.000 | 0.0% (same) | 0.0% |
| `openai/gpt-oss-120b` | 21 (1) | Abstain | 0.577 | `nebius/fp4` | 28.6 / 118.7 | $0.525 | `near-ai/fp4` | 69.4 / 200.7 | $0.120 | **+58.8%** | +338% |
| `openai/gpt-oss-20b` | 11 (1) | Abstain | 0.571 | `amazon-bedrock/eu-west-1` | 13.2 / 37.4 | $0.295 | `darkbloom/fp4` | 24.5 / 73.7 | $0.068 | **+46.2%** | +334% |
| `qwen/qwen-2.5-72b-instruct` | 2 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 96.8 / 254.8 | $0.592 | `deepinfra/fp8/flex` | 96.8 / 254.8 | $0.592 | 0.0% (same) | 0.0% |
| `qwen/qwen3-14b` | 4 (1) | Abstain | 0.772 | `nextbit/int4` | 8.9 / 15.7 | $0.425 | `deepinfra/fp8/flex` | 22.6 / 57.4 | $0.240 | **+60.5%** | +77% |
| `qwen/qwen3-30b-a3b` | 3 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 27.6 / 83.8 | $0.344 | `deepinfra/fp8/flex` | 27.6 / 83.8 | $0.344 | 0.0% (same) | 0.0% |
| `qwen/qwen3-32b` | 5 (0) | Abstain | 0.500 | `deepinfra/fp8/flex` | 47.2 / 121.9 | $0.208 | `deepinfra/fp8/flex` | 47.2 / 121.9 | $0.208 | 0.0% (same) | 0.0% |
| `qwen/qwen3.5-397b-a17b` | 7 (1) | Abstain | 0.500 | `deepinfra/fp8/flex` | 134.9 / 608.3 | $1.740 | `deepinfra/fp8/flex` | 134.9 / 608.3 | $1.740 | 0.0% (same) | 0.0% |
| `z-ai/glm-5` | 5 (3) | Abstain | 0.535 | `siliconflow/fp8` | 473.8 / 1771.6 | $2.700 | `streamlake/fp8` | 1069.0 / 3389.4 | $1.860 | **+55.7%** | +45% |

## 4. What the comparisons can tell us

- **Attribution.** The estimates use average grid intensity. Tracking how much electricity generation actually changed would require different evidence. The conservative strategy minimises the high estimate by construction.
- **Annual grid.** The offline replay uses annual means for both rankings. Their agreement cannot tell us how much hourly routing would change.
- **Equal weights.** We give each endpoint the same weight because we do not know the actual traffic split. We count a disagreement when the mean midpoint exceeds the carbon leader’s midpoint by more than 1%.
- **Price and speed.** Each baseline needs at least one endpoint with the relevant data. Missing throughput or prices limit these comparisons. Switching endpoints can also lose cached prompts, a cost this one-request comparison omits.

To test a decision, run the same workload on the leading endpoint and its closest alternative. Record the serving region, hardware, load and energy at the same meter boundary on both.
