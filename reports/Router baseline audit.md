# Router baseline audit: full task carbon vs. grid-only, price, and speed

*Generated: 2026-12-13 (`grams-per-token v0.4.0`) by `scripts/audit_router_baselines.py`.*
*Source: saved snapshot `openrouter_endpoints_snapshot.json` (fetched 2026-12-05), annual grid averages. Representative workload: `1500` prompt / `500` output tokens (operational CO2e).*
*Replay: `python3 scripts/audit_router_baselines.py --verify` rebuilds these numbers offline from `Router baseline audit.manifest.json` (input hashes, code revision, result digest).*

## 1. Executive summary

Across **17 live multi-endpoint open-weight models** (97 active endpoints on OpenRouter), we compare `router.py`'s full attributed task-carbon ranking (`IT energy x PUE x harmonised lifecycle grid intensity`) against five decision baselines: legacy grid-only ranking (`PUE x grid intensity`), static annual-mean placement, carbon-blind default (equal-weight mean across active endpoints), cheapest endpoint (`:floor`), and fastest throughput (`:nitro`, when telemetry is exposed).

> **Disclosure uncertainty & abstention finding:** Under today's provider disclosure, the top-ranked endpoint's paired uncertainty band overlaps at least one alternative (`P < 85%`) on **15/17 models (88.2%)** (`high` strategy; full `[low, high]` intervals overlap every alternative on **17/17** models). All percentage differences below are **location-based attributed Scope 2 differences**, not guaranteed physical abatement.

| Strategy | Baseline compared | Applicable models | Disagreement rate | Median attributed mid CO2e diff (when disagree) | Median attributed high CO2e diff (when disagree) | Median cost delta (when disagree) |
|---|---|---:|---:|---:|---:|---:|
| Conservative (`high`) | Grid-only (`PUE x I`) | 17 | **9/17 (52.9%)** | +48.3% | +48.9% | -17.8% |
| Conservative (`high`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Conservative (`high`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +47.9% | +53.6% | -2.3% |
| Conservative (`high`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +48.7% | +58.0% | +333.8% |
| Conservative (`high`) | Fastest (`:nitro`) | 0 | - | - | - | - |
| Midpoint (`mid`) | Grid-only (`PUE x I`) | 17 | **2/17 (11.8%)** | +13.0% | +20.3% | -28.8% |
| Midpoint (`mid`) | Static annual-mean placement | 17 | **0/17 (0.0%)** | +0.0% | +0.0% | - |
| Midpoint (`mid`) | Carbon-blind default (equal-weight mean) | 17 | **14/17 (82.4%)** | +47.9% | +53.6% | -2.3% |
| Midpoint (`mid`) | Cheapest (`:floor`) | 17 | **7/17 (41.2%)** | +48.7% | +58.0% | +333.8% |
| Midpoint (`mid`) | Fastest (`:nitro`) | 0 | - | - | - | - |

## 2. Where full task carbon disagrees with grid-only (`PUE x I`)

Cases where hardware efficiency (e.g. Blackwell/GB200/FP4 vs. Hopper/BF16) or tighter energy uncertainty overrides a cleaner nominal electricity grid:

| Model | Strategy | Full-carbon pick (HW · grid·PUE · mid mg) | Grid-only pick (HW · grid·PUE · mid mg) | Attributed mid diff | Attributed high diff |
|---|---|---|---|---:|---:|
| deepseek/deepseek-chat | high | `deepinfra/fp4/flex` (mix:b200+h200, 339 g/kWh, 207.7 mg) | `streamlake` (h800, 641 g/kWh, 911.2 mg) | +77.2% | +78.2% |
| deepseek/deepseek-r1-0528 | high | `deepinfra/fp4/flex` (mix:b200+h200, 339 g/kWh, 207.7 mg) | `siliconflow/fp8` (mix:b200+h200, 444 g/kWh, 351.4 mg) | +40.9% | +44.6% |
| meta-llama/llama-3.1-8b-instruct | high | `deepinfra/fp8` (h200, 339 g/kWh, 8.3 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 16.0 mg) | +48.3% | +45.2% |
| meta-llama/llama-3.3-70b-instruct | high | `deepinfra/turbo` (h200, 339 g/kWh, 58.2 mg) | `amazon-bedrock/us-east-1` (mix:h100+h200+trainium2+trainium3, 473 g/kWh, 120.0 mg) | +51.5% | +49.0% |
| meta-llama/llama-3.3-70b-instruct | mid | `deepinfra/turbo` (h200, 339 g/kWh, 58.2 mg) | `akashml/fp8` (mix:b200+h100, 319 g/kWh, 59.5 mg) | +2.2% | +8.7% |
| moonshotai/kimi-k2.5 | high | `siliconflow/int4` (mix:b200+h200, 444 g/kWh, 256.4 mg) | `amazon-bedrock/us-east-2` (mix:b200+h200+trainium2+trainium3, 473 g/kWh, 364.9 mg) | +29.8% | +48.9% |
| openai/gpt-oss-120b | high | `nebius/fp4` (b200, 254 g/kWh, 21.4 mg) | `amazon-bedrock/eu-west-1` (mix:b200+h200+trainium2+trainium3, 285 g/kWh, 56.2 mg) | +62.0% | +49.0% |
| qwen/qwen3-32b | high | `deepinfra/fp8/flex` (h200, 339 g/kWh, 29.4 mg) | `siliconflow/fp8` (mix:b200+h100, 444 g/kWh, 41.8 mg) | +29.7% | +17.3% |
| qwen/qwen3.5-397b-a17b | high | `deepinfra/fp8/flex` (mix:b200+h200, 339 g/kWh, 94.1 mg) | `alibaba` (mix:h100+h200, 606 g/kWh, 250.9 mg) | +62.5% | +61.3% |
| z-ai/glm-5 | high | `siliconflow/fp8` (mix:b200+h200, 444 g/kWh, 384.6 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 504.3 mg) | +23.7% | +32.0% |
| z-ai/glm-5 | mid | `siliconflow/fp8` (mix:b200+h200, 444 g/kWh, 384.6 mg) | `amazon-bedrock` (mix:b200+h200+trainium2+trainium3, 436 g/kWh, 504.3 mg) | +23.7% | +32.0% |

## 3. Full task carbon vs. cheapest (`:floor`) per model (`strategy='high'`)

| Model | Endpoints (pinned) | Abstain (tie-set) | Full-carbon pick | Mid / High mg | $/1k reqs | Cheapest (`:floor`) | Mid / High mg | $/1k reqs | Attributed mid diff | Cost delta |
|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|
| `deepseek/deepseek-chat` | 3 (1) | yes (2/3) | `deepinfra/fp4/flex` | 207.7 / 835.6 | $0.740 | `deepinfra/fp4/flex` | 207.7 / 835.6 | $0.740 | 0.0% (same) | 0.0% |
| `deepseek/deepseek-r1-0528` | 4 (1) | yes (3/4) | `deepinfra/fp4/flex` | 207.7 / 835.6 | $1.460 | `deepinfra/fp4/flex` | 207.7 / 835.6 | $1.460 | 0.0% (same) | 0.0% |
| `google/gemma-3-12b-it` | 4 (1) | no | `nextbit/int4` | 7.1 / 12.1 | $0.750 | `deepinfra/bf16/flex` | 17.7 / 46.1 | $0.120 | **+59.6%** | +525% |
| `google/gemma-3-27b-it` | 6 (1) | yes (6/6) | `nextbit/fp8` | 15.4 / 30.3 | $0.295 | `deepinfra/fp8/flex` | 25.0 / 60.6 | $0.160 | **+38.4%** | +84% |
| `meta-llama/llama-3.1-8b-instruct` | 4 (1) | yes (4/4) | `deepinfra/fp8` | 8.3 / 19.5 | $0.050 | `deepinfra/fp8` | 8.3 / 19.5 | $0.050 | 0.0% (same) | 0.0% |
| `meta-llama/llama-3.3-70b-instruct` | 7 (1) | yes (6/7) | `deepinfra/turbo` | 58.2 / 145.0 | $0.310 | `deepinfra/turbo` | 58.2 / 145.0 | $0.310 | 0.0% (same) | 0.0% |
| `meta-llama/llama-4-scout` | 3 (0) | yes (3/3) | `deepinfra/fp8/flex` | 53.9 / 159.6 | $0.240 | `deepinfra/fp8/flex` | 53.9 / 159.6 | $0.240 | 0.0% (same) | 0.0% |
| `mistralai/mistral-nemo` | 6 (2) | no | `mistral/eu` | 2.8 / 6.1 | $0.300 | `io-net/fp8` | 13.4 / 32.4 | $0.038 | **+78.9%** | +697% |
| `moonshotai/kimi-k2.5` | 2 (1) | yes (2/2) | `siliconflow/int4` | 256.4 / 745.0 | $2.000 | `siliconflow/int4` | 256.4 / 745.0 | $2.000 | 0.0% (same) | 0.0% |
| `openai/gpt-oss-120b` | 21 (2) | yes (19/21) | `nebius/fp4` | 21.4 / 94.7 | $0.525 | `near-ai/fp4` | 41.7 / 125.2 | $0.120 | **+48.7%** | +338% |
| `openai/gpt-oss-20b` | 11 (1) | yes (10/11) | `amazon-bedrock/eu-west-1` | 11.5 / 32.5 | $0.295 | `darkbloom/fp4` | 13.9 / 43.5 | $0.068 | **+16.7%** | +334% |
| `qwen/qwen-2.5-72b-instruct` | 2 (0) | yes (2/2) | `deepinfra/fp8/flex` | 60.3 / 150.2 | $0.592 | `deepinfra/fp8/flex` | 60.3 / 150.2 | $0.592 | 0.0% (same) | 0.0% |
| `qwen/qwen3-14b` | 4 (1) | yes (4/4) | `nextbit/int4` | 7.8 / 13.5 | $0.425 | `deepinfra/fp8/flex` | 14.0 / 33.8 | $0.240 | **+44.5%** | +77% |
| `qwen/qwen3-30b-a3b` | 3 (0) | yes (3/3) | `deepinfra/fp8/flex` | 17.2 / 49.8 | $0.344 | `deepinfra/fp8/flex` | 17.2 / 49.8 | $0.344 | 0.0% (same) | 0.0% |
| `qwen/qwen3-32b` | 5 (0) | yes (5/5) | `deepinfra/fp8/flex` | 29.4 / 71.7 | $0.208 | `deepinfra/fp8/flex` | 29.4 / 71.7 | $0.208 | 0.0% (same) | 0.0% |
| `qwen/qwen3.5-397b-a17b` | 7 (2) | yes (7/7) | `deepinfra/fp8/flex` | 94.1 / 417.1 | $1.740 | `deepinfra/fp8/flex` | 94.1 / 417.1 | $1.740 | 0.0% (same) | 0.0% |
| `z-ai/glm-5` | 5 (3) | yes (5/5) | `siliconflow/fp8` | 384.6 / 1312.9 | $2.700 | `streamlake/fp8` | 992.2 / 3129.9 | $1.860 | **+61.2%** | +45% |

## 4. Key findings for carbon-aware routing

1. **Endpoint abstention dominates under today's disclosure (15/17 models):** Because OpenRouter providers rarely pin a single region or report metered per-endpoint energy or serving concurrency (which swings J/tok up to 32x in `arXiv:2608.06188`), paired uncertainty bands overlap across endpoints of the same model even after cancelling shared model/hardware error. Choosing a smaller/sparser model is currently a far more reliable lever than single-model endpoint routing, and this real-world abstention rate is the strongest empirical case for provider disclosure.
2. **Attribution, backfill, and demand signals (not physical abatement):** Ranking on average location-based grid intensity reallocates Scope 2 attribution; it does not guarantee physical system-wide emission reductions. On pre-provisioned third-party API capacity, steering requests to a cleaner endpoint can backfill other tenants onto dirtier capacity (`arXiv:2602.19310`), so API-level provider selection is best framed as a transparent **demand signal** rewarding disclosure rather than physical abatement. Conservative `high` differences are positive by construction (since `high` minimises that bound) and can carry significant price markups.
3. **Static geography vs. dynamic grid & carbon-blind default:** Comparing against static annual-mean placement separates permanent geography/hardware gains from live hourly grid dynamics (in offline snapshot mode, static annual-mean matches 0% disagreement by construction; run without `--offline` to measure live hourly deltas). Comparing against the equal-weight mean across active endpoints approximates OpenRouter's carbon-blind default load balancing.
4. **Grid-only vs. full task carbon:** Where a model is served across heterogeneous hardware fleets or quantizations (e.g. FP4 on Blackwell/GB200 vs. BF16/FP8 on Hopper/MI300X), ranking on `PUE x grid intensity` alone misses 2-4x IT energy differences.
5. **Session cache stickiness & telemetry gaps (`:nitro` / latency):** Switching providers mid-conversation forfeits warm prompt caches (raising turn emissions +126% to +632% in `arXiv:2610.35230`; pass `--current-provider` with `--cached-tokens` to price cold-prefill penalties). OpenRouter's public `/endpoints` response also frequently returns `null` for `throughput_last_30m` and `latency_last_30m`, meaning external customers cannot filter latency/throughput SLOs systematically without active probing or provider telemetry disclosure.
