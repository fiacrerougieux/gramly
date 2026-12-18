# Router baseline audit: full task carbon vs. grid-only, price, and speed

*Generated: 2026-12-18 (`grams-per-token v0.4.0`) by `scripts/audit_router_baselines.py`.*
*Source: saved snapshot `openrouter_endpoints_snapshot.json` (fetched 2026-12-05), annual grid averages. Representative workload: `1500` prompt / `500` output tokens (operational CO2e).*
*Replay: `python3 scripts/audit_router_baselines.py --verify` rebuilds these numbers offline, from repository files only, and checks them against `Router baseline audit.manifest.json` (input and source hashes, code revision, result digest).*

## 1. Executive summary

Across **17 live multi-endpoint open-weight models** (97 active endpoints on OpenRouter), we compare `router.py`'s full attributed task-carbon ranking (`IT energy x PUE x harmonised lifecycle grid intensity`) against five decision baselines: legacy grid-only ranking (`PUE x grid intensity`), static annual-mean placement, carbon-blind default (equal-weight mean across active endpoints), cheapest endpoint (`:floor`), and fastest throughput (`:nitro`, when telemetry is exposed).

> **Disclosure uncertainty & abstention finding:** Under today's provider disclosure, the top-ranked endpoint's paired uncertainty band overlaps at least one alternative (`P < 85%`) on **15/17 models (88.2%)** (`high` strategy; full `[low, high]` intervals overlap every alternative on **17/17** models). All percentage differences below are **location-based attributed Scope 2 differences**, not guaranteed physical abatement.

| Strategy | Baseline compared | Applicable models | Disagreement rate | Median attributed mid CO2e diff (when disagree) | Median attributed high CO2e diff (when disagree) | Median cost delta (when disagree) |
|---|---|---:|---:|---:|---:|---:|
| Conservative (`high`) | Grid-only (`PUE x I`) | 17 | **9/17 (52.9%)** | +48.3% | +45.2% | -17.8% |
| Conservative (`high`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Conservative (`high`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +50.7% | +51.2% | -2.3% |
| Conservative (`high`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +56.9% | +54.5% | +333.8% |
| Conservative (`high`) | Fastest (`:nitro`) | 0 | - | - | - | - |
| Midpoint (`mid`) | Grid-only (`PUE x I`) | 17 | **2/17 (11.8%)** | +18.6% | +35.3% | -14.8% |
| Midpoint (`mid`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Midpoint (`mid`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +50.7% | +51.2% | -2.3% |
| Midpoint (`mid`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +56.9% | +54.5% | +333.8% |
| Midpoint (`mid`) | Fastest (`:nitro`) | 0 | - | - | - | - |

## 2. Where full task carbon disagrees with grid-only (`PUE x I`)

Cases where hardware efficiency (e.g. Blackwell/GB200/FP4 vs. Hopper/BF16) or tighter energy uncertainty overrides a cleaner nominal electricity grid:

| Model | Strategy | Full-carbon pick (HW · grid·PUE · mid mg) | Grid-only pick (HW · grid·PUE · mid mg) | Attributed mid diff | Attributed high diff |
|---|---|---|---|---:|---:|
| deepseek/deepseek-chat | high | `deepinfra/fp4/flex` (mix:b200+h200, 339 g/kWh, 244.7 mg) | `streamlake` (h800, 641 g/kWh, 1025.6 mg) | +76.2% | +74.3% |
| deepseek/deepseek-r1-0528 | high | `deepinfra/fp4/flex` (mix:b200+h200, 339 g/kWh, 244.7 mg) | `siliconflow/fp8` (mix:b200+h200, 493 g/kWh, 433.2 mg) | +43.5% | +38.9% |
| meta-llama/llama-3.1-8b-instruct | high | `deepinfra/fp8` (h200, 339 g/kWh, 9.5 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 18.3 mg) | +48.3% | +45.2% |
| meta-llama/llama-3.3-70b-instruct | high | `deepinfra/turbo` (h200, 339 g/kWh, 66.5 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 137.1 mg) | +51.5% | +49.0% |
| moonshotai/kimi-k2.5 | high | `siliconflow/int4` (mix:b200+h200, 493 g/kWh, 315.9 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 404.7 mg) | +21.9% | +44.6% |
| moonshotai/kimi-k2.5 | mid | `siliconflow/int4` (mix:b200+h200, 493 g/kWh, 315.9 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 404.7 mg) | +21.9% | +44.6% |
| openai/gpt-oss-120b | high | `nebius/fp4` (b200, 254 g/kWh, 23.8 mg) | `amazon-bedrock/eu-west-1` (mix:b200+h200+trainium2+trainium3, 285 g/kWh, 59.5 mg) | +60.0% | +46.5% |
| qwen/qwen3-32b | high | `deepinfra/fp8/flex` (h200, 339 g/kWh, 33.6 mg) | `siliconflow/fp8` (mix:b200+h100, 493 g/kWh, 53.1 mg) | +36.7% | +22.8% |
| qwen/qwen3.5-397b-a17b | high | `deepinfra/fp8/flex` (mix:b200+h200, 339 g/kWh, 104.2 mg) | `alibaba` (mix:h100+h200, 606 g/kWh, 278.0 mg) | +62.5% | +61.2% |
| z-ai/glm-5 | high | `siliconflow/fp8` (mix:b200+h200, 493 g/kWh, 474.8 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 560.3 mg) | +15.3% | +26.1% |
| z-ai/glm-5 | mid | `siliconflow/fp8` (mix:b200+h200, 493 g/kWh, 474.8 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 560.3 mg) | +15.3% | +26.1% |

## 3. Full task carbon vs. cheapest (`:floor`) per model (`strategy='high'`)

| Model | Endpoints (pinned) | Abstain (tie-set) | Full-carbon pick | Mid / High mg | $/1k reqs | Cheapest (`:floor`) | Mid / High mg | $/1k reqs | Attributed mid diff | Cost delta |
|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|
| `deepseek/deepseek-chat` | 3 (1) | yes (2/3) | `deepinfra/fp4/flex` | 244.7 / 1101.9 | $0.740 | `deepinfra/fp4/flex` | 244.7 / 1101.9 | $0.740 | 0.0% (same) | 0.0% |
| `deepseek/deepseek-r1-0528` | 4 (1) | yes (3/4) | `deepinfra/fp4/flex` | 244.7 / 1101.9 | $1.460 | `deepinfra/fp4/flex` | 244.7 / 1101.9 | $1.460 | 0.0% (same) | 0.0% |
| `google/gemma-3-12b-it` | 4 (1) | no | `nextbit/int4` | 8.2 / 14.1 | $0.750 | `deepinfra/bf16/flex` | 20.2 / 53.1 | $0.120 | **+59.6%** | +525% |
| `google/gemma-3-27b-it` | 6 (1) | yes (6/6) | `nextbit/fp8` | 17.6 / 35.1 | $0.295 | `deepinfra/fp8/flex` | 28.5 / 69.9 | $0.160 | **+38.4%** | +84% |
| `meta-llama/llama-3.1-8b-instruct` | 4 (1) | yes (4/4) | `deepinfra/fp8` | 9.5 / 22.5 | $0.050 | `deepinfra/fp8` | 9.5 / 22.5 | $0.050 | 0.0% (same) | 0.0% |
| `meta-llama/llama-3.3-70b-instruct` | 7 (1) | yes (6/7) | `deepinfra/turbo` | 66.5 / 167.2 | $0.310 | `deepinfra/turbo` | 66.5 / 167.2 | $0.310 | 0.0% (same) | 0.0% |
| `meta-llama/llama-4-scout` | 3 (0) | yes (3/3) | `deepinfra/fp8/flex` | 61.5 / 183.8 | $0.240 | `deepinfra/fp8/flex` | 61.5 / 183.8 | $0.240 | 0.0% (same) | 0.0% |
| `mistralai/mistral-nemo` | 6 (2) | no | `mistral/eu` | 3.2 / 7.0 | $0.300 | `io-net/fp8` | 22.0 / 53.0 | $0.038 | **+85.3%** | +697% |
| `moonshotai/kimi-k2.5` | 2 (1) | yes (2/2) | `siliconflow/int4` | 315.9 / 901.9 | $2.000 | `siliconflow/int4` | 315.9 / 901.9 | $2.000 | 0.0% (same) | 0.0% |
| `openai/gpt-oss-120b` | 21 (2) | yes (20/21) | `nebius/fp4` | 23.8 / 105.9 | $0.525 | `near-ai/fp4` | 69.9 / 201.3 | $0.120 | **+66.0%** | +338% |
| `openai/gpt-oss-20b` | 11 (1) | yes (10/11) | `amazon-bedrock/eu-west-1` | 13.2 / 37.4 | $0.295 | `darkbloom/fp4` | 24.7 / 73.9 | $0.068 | **+46.6%** | +334% |
| `qwen/qwen-2.5-72b-instruct` | 2 (0) | yes (2/2) | `deepinfra/fp8/flex` | 68.8 / 173.2 | $0.592 | `deepinfra/fp8/flex` | 68.8 / 173.2 | $0.592 | 0.0% (same) | 0.0% |
| `qwen/qwen3-14b` | 4 (1) | yes (4/4) | `nextbit/int4` | 8.9 / 15.7 | $0.425 | `deepinfra/fp8/flex` | 16.0 / 38.9 | $0.240 | **+44.5%** | +77% |
| `qwen/qwen3-30b-a3b` | 3 (0) | yes (3/3) | `deepinfra/fp8/flex` | 19.6 / 57.3 | $0.344 | `deepinfra/fp8/flex` | 19.6 / 57.3 | $0.344 | 0.0% (same) | 0.0% |
| `qwen/qwen3-32b` | 5 (0) | yes (4/5) | `deepinfra/fp8/flex` | 33.6 / 82.8 | $0.208 | `deepinfra/fp8/flex` | 33.6 / 82.8 | $0.208 | 0.0% (same) | 0.0% |
| `qwen/qwen3.5-397b-a17b` | 7 (2) | yes (7/7) | `deepinfra/fp8/flex` | 104.2 / 456.6 | $1.740 | `deepinfra/fp8/flex` | 104.2 / 456.6 | $1.740 | 0.0% (same) | 0.0% |
| `z-ai/glm-5` | 5 (3) | yes (5/5) | `siliconflow/fp8` | 474.8 / 1596.1 | $2.700 | `streamlake/fp8` | 1102.5 / 3504.3 | $1.860 | **+56.9%** | +45% |

## 4. Key findings for carbon-aware routing

1. **Endpoint abstention dominates under today's disclosure (15/17 models):** Because OpenRouter providers rarely pin a single region or report metered per-endpoint energy or serving concurrency (which swings J/tok up to 32x in `arXiv:2608.06188`), paired uncertainty bands overlap across endpoints of the same model even after cancelling shared model/hardware error. Choosing a smaller/sparser model is currently a far more reliable lever than single-model endpoint routing, and this real-world abstention rate is the strongest empirical case for provider disclosure.
2. **Attribution, backfill, and demand signals (not physical abatement):** Ranking on average location-based grid intensity reallocates Scope 2 attribution; it does not guarantee physical system-wide emission reductions. On pre-provisioned third-party API capacity, steering requests to a cleaner endpoint can backfill other tenants onto dirtier capacity (`arXiv:2602.19310`), so API-level provider selection is best framed as a transparent **demand signal** rewarding disclosure rather than physical abatement. Conservative `high` differences are positive by construction (since `high` minimises that bound) and can carry significant price markups.
3. **Static geography vs. dynamic grid & carbon-blind default:** Comparing against static annual-mean placement separates permanent geography/hardware gains from live hourly grid dynamics (in offline snapshot mode, static annual-mean matches 0% disagreement by construction; run without `--offline` to measure live hourly deltas). Comparing against the equal-weight mean across active endpoints approximates OpenRouter's carbon-blind default load balancing.
4. **Grid-only vs. full task carbon:** Where a model is served across heterogeneous hardware fleets or quantizations (e.g. FP4 on Blackwell/GB200 vs. BF16/FP8 on Hopper/MI300X), ranking on `PUE x grid intensity` alone misses 2-4x IT energy differences.
5. **Session cache stickiness & telemetry gaps (`:nitro` / latency):** Switching providers mid-conversation forfeits warm prompt caches (raising turn emissions +126% to +632% in `arXiv:2610.35230`; pass `--current-provider` with `--cached-tokens` to price cold-prefill penalties). OpenRouter's public `/endpoints` response also frequently returns `null` for `throughput_last_30m` and `latency_last_30m`, meaning external customers cannot filter latency/throughput SLOs systematically without active probing or provider telemetry disclosure.
