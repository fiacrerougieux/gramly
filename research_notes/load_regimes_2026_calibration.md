# Empirical Calibration of Load Regimes and Opt-In Accelerators (2026)

As of: 2026-12-25  
Scope: Calibration notes backing `data/opt_in_hardware.json` (26 opt-in datacenter accelerators merged into `PROVIDER_HARDWARE["hardware"]` without altering the frozen `architecture-v1.json` inputs) and `token_carbon.py` load-regime, idle-overhead, and speculative-decoding helpers.

## 1. Four Load Regimes

| Regime | Default Batch | Key Empirical Findings (2024–2026) | Modelled in `token_carbon.py` |
|---|---:|---|---|
| **Normal shared API** (`single_node`) | `B=64` (16–256) | Google Gemini Apps (`arXiv:2508.15734`) attributes ~10% (`1.11×`) of prompt energy to idle provisioned capacity via global load balancing. Regional/coding-skewed Azure traces (DynamoLLM, HPCA 2025, `arXiv:2408.00741`) show `1.7×` (chat) and `2.8×` (coding) peak-to-mean ratios (`34.6×` peak-to-valley). | Default stays `1.00–1.11–1.25×`. We have no regional option: DynamoLLM's 42% and 53% come from changing server count, model sharding and GPU frequency together, so they do not isolate idle energy (changing instance count alone saved 4.1% in one of its tests). |
| **Light load** (`interactive`) | `B=8` (2–32) | GPU draw drops well below 86% TDP at low batch (H100 `300 W` at `B=1` → `600 W` at `B=128`, NeurIPS 2026 / ML.ENERGY v3.0; PCIe cards `25%–69%` TDP in `arXiv:2604.09048`). Fixed host power pushes `IT/GPU` to `2.0–2.2×` (HotCarbon 2025) and `2.4–4.6×` with time-resolved PUE (Orfeo, `arXiv:2611.22160`). | Exported helper `gpu_load_fraction_band(batch)` and `it_to_gpu_band(tdp_w, rack_profile, batch=...)` (Hill curve `0.43` at `B=1` → `0.86` at `B>=64`); used by `agentic_single_stream` when `tool_wait_share` is set, while default `interactive` / `single_stream` keep the existing `IT_TO_GPU_RATIO` to preserve calibrated suites. |
| **One request at a time** (`single_stream`) | `B=1` (1–4) | Decode is memory-bandwidth bound (`~10 ops/byte`); H100 draws ~43% TDP, B200 ~61% TDP nominal (`251 W` idle → `606 W` active). Small-batch FP8 can raise J/token (`+30%` median at `B=8–16` in ML.ENERGY v3.0); long contexts (`2K–128K`) drive a `~40×` tok/W spread (`1/W` law, NeurIPS 2026). | Exact `B=1` weight-read term; `gpu_load_fraction_band(1)` (`0.30–0.43–0.55`) available via `it_to_gpu_band(..., batch=1)` and applied in `agentic_single_stream` with `tool_wait_share`. |
| **A server to yourself** (`agentic_single_stream`) | `B=1` + host/idle | Beyond `arXiv:2609.29707` (`1.70–2.10–5.00×` IT/GPU), PASTE (`arXiv:2603.18897`) measures `35%–61%` wall time in external tool execution, and Sisyphus (`arXiv:2612.31724`) measures `13.1%–67.3%` (SWE-Agent) / `26.2%–50.3%` (OpenCode), rising as LLM decode gets faster. A GPU holding a model draws about 17% of its limit while it waits (H100, `arXiv:2605.23918`) and 43% with one request. With the host included, a waiting server draws about 56% of its working power, range 44% to 85%. Cerebras, SambaNova, and Intel Gaudi idle at a share of TDP 10 to 60 percentage points above GPUs (ISPASS 2026 `xPU-athalon`, `arXiv:2604.10852`). | Default retains `AGENTIC_SINGLE_STREAM_HOST_BAND`; explicit `tool_wait_share` (rejected outside `agentic_single_stream`) stacks `agentic_idle_duty_band(tool_wait_share, hardware_class)` on top of the active `B=1` host uplift (`hw_it_to_gpu_band(hw, batch=1) / hw_it_to_gpu_band(hw, batch=64)`). |

## 2. Speculative Decoding

- **Light head / MTP drafters** (`arXiv:2610.40287`): median `-54%` GPU energy at `B=1` (range `-15%` to `-77%`), attenuating above `B=16` (H200, `~163 ops/byte` balance point) and `B=32–64` (H100, `~316 ops/byte`).
- **EAGLE-3** (`arXiv:2602.09113`, `B=1`): saves energy on every pair and task except Llama-70B on CNN-DM summarisation, where it costs 30% more. The `eagle` upper bound is `1.30×` at every batch up to 64, because nothing shows the worst case improving with batch.
- **Standalone draft models** (`draft_model`, CoGA-20 and DyGA-20 in `arXiv:2602.09113` Table 1): the 30 GPU results on six decoder-only pairs run from 28% less energy (Llama-70B with a 1B draft, Human-Eval) to 56% more (the same pair, CNN-DM), with a median of 16% more. The band is `0.72–1.16–1.59×`, where 1.59 is the worst whole-system result. Only `B=1` on RTX A5000 and A6000 cards was measured, with no MoE models, so using the same band at `B=64` and for MoE is our assumption.

## 3. Open Empirical Gaps (Flagged to Avoid False Precision)

1. No multi-week wall-metered institutional server dataset with explicit active-hour vs. zero-request-hour J/token tables beyond ORFEO.
2. No wall-metered side-by-side J/token comparison between multi-node WideEP (`B=256–4096`) and single-node `B=64` on identical silicon.
3. No metered rack-level idle power floor for liquid-cooled GB200/GB300 NVL72 racks or Google TPU pods.
4. No multi-batch wall-power curves for AMD MI300X/MI355X or NVIDIA RTX 5090.
5. No standalone vendor-verified ISO 14067 PCF for individual missing GPU/ASIC cards.
6. Neither Cloudflare Workers AI nor SiliconFlow publicly discloses its 2026 accelerator SKU split.
