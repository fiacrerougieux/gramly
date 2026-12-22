# OpenRouter Missing Providers: Disclosure Audit & Proposed Scores

**As of:** 2026-12-22  
**Live OpenRouter Catalog:** 137 providers (`GET https://openrouter.ai/api/v1/providers`)  
**Currently Scored in `data/disclosure.json`:** 21 companies (10 makers, 11 hosts)  
**Currently Mapped in `data/provider_zones.json`:** 73 providers (52 mapped but unscored; 64 live OpenRouter providers not yet in `provider_zones.json`)  
**Companion Inventory:** `openrouter_missing_providers_inventory.json` and `openrouter_missing_providers_inventory.csv`

---

## 1. Catalog Gap Summary

Comparing the live OpenRouter provider catalog (137 entries as of 2026-12-22) against Gramly's curated files shows three distinct tiers of missing coverage:

1. **High-priority LLM Makers & Inference Hosts (24 providers audited below):**
   - **10 Major LLM Makers:** Meta (Llama), Tencent (Hunyuan), Baidu (ERNIE), NVIDIA (Nemotron/NIM), ByteDance (Seed), Cohere, StepFun, AI21 Labs (Jamba), Amazon Nova, Perplexity.
   - **14 Major Inference Hosts & Custom-Silicon Clouds:** Nscale, Databricks (Mosaic AI), DigitalOcean (Gradient AI), Cloudflare (Workers AI), SambaNova, Tenstorrent, Baseten, Novita AI, SiliconFlow, Modal, Venice AI, Parasail, FriendliAI, Chutes.
2. **Remaining Mapped Providers in `provider_zones.json` (33 providers):** Niche/regional or specialist inference endpoints (e.g. Ant Digital, Arcee AI, AssemblyAI, Clarifai, DekaLLM, Doubleword, Featherless, GMICloud, Inception, Inceptron, Inferact vLLM, InferenceNet, Io Net, Ionstream, KT, Mara, ModelRun, Modular, Morph, Nex AGI, NextBit, Parallel, Pareto Inference, ParetoAlpha, Particle AI, Pearl Research, Phala, River, StreamLake, Switchpoint, Xiaomi, plus `Claude Platform on AWS`).
3. **Unmapped OpenRouter Entries (59 remaining after excluding the 5 audited above):** Mostly audio/image/video/embedding specialists (ElevenLabs, Deepgram, Fish Audio, HeyGen, Runway, Black Forest Labs, Krea, Recraft, Speechify, VoyageAI by MongoDB), smaller routing/neocloud startups (AkashML, Anyscale, Cirrascale, Hyperbolic, PrimeIntellect, Reka, Sakana AI, Upstage, etc.), or test/placeholder entries (`FakeProvider`, `Stealth`).

---

## 2. Proposed Impact-Weighted Disclosure Scores (24 Providers)

Scored strictly under Gramly's impact-weighted rubric (`scripts/scorecard.py` & `scripts/build_disclosure_index.py`):
- **Weights:** `location=4`, `model_size=4`, `per_request_energy=4`, `hardware=2`, `pue=1`, `accounting=1`, `water_embodied=1`, `training=1` (max `54` for makers, `39` for hosts).
- **Estimability Prerequisite Cap:** Makers whose flagship models cannot be estimated (`model_size < 2` and `per_request_energy < 3`) are capped at **Tier C**.
- **Conservative Rule:** When unsure between two grades, the lower grade is assigned.

### A. Missing LLM Makers (10)

| Company | OpenRouter Name | In Zones? | Loc | PUE | HW | Size | Req | Acct | Water | Train | Weighted | Share | Estimable | Proposed Tier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Meta (Llama)** | `Meta` | No | 1 | 1 | 1 | 3 | 0 | 2 | 1 | 1 | 23 / 54 | 42.6% | Yes | **Tier A** |
| **Tencent (Hunyuan)** | `Tencent` | Yes | 2 | 1 | 0 | 3 | 0 | 2 | 0 | 0 | 23 / 54 | 42.6% | Yes* | **Tier A*** |
| **Baidu (ERNIE)** | `Baidu` | Yes | 1 | 1 | 0 | 3 | 0 | 2 | 1 | 0 | 20 / 54 | 37.0% | Yes | **Tier B** |
| **NVIDIA (Nemotron / NIM)** | `Nvidia` | Yes | 1 | 0 | 1 | 3 | 0 | 2 | 0 | 0 | 20 / 54 | 37.0% | Yes | **Tier B** |
| **ByteDance (Seed)** | `Seed` | Yes | 2 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 20 / 54 | 37.0% | Yes | **Tier B** |
| **Cohere** | `Cohere` | Yes | 1 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 18 / 54 | 33.3% | Yes | **Tier B** |
| **StepFun** | `StepFun` | Yes | 1 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 18 / 54 | 33.3% | Yes | **Tier B** |
| **AI21 Labs (Jamba)** | `AI21` | Yes | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 16 / 54 | 29.6% | Yes | **Tier C** |
| **Amazon Nova** | `Amazon Nova` | Yes | 2 | 2 | 1 | 0 | 0 | 2 | 1 | 0 | 15 / 54 | 27.8% | **No** | **Tier C (capped)** |
| **Perplexity** | `Perplexity` | Yes | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 / 54 | 7.4% | **No** | **Tier F** |

*\*Note on Tencent (Hunyuan):* If graded strictly on closed `Hunyuan TurboS` rather than open-weight `Hunyuan 3.0` (295B/21B) / `Hunyuan-Large` (389B/52B), `model_size` drops to `0`, score drops to `11/54` (`20.4%`), and it lands in **Tier C (capped)**. Verify flagship API checkpoint on OpenRouter before committing.

### B. Missing Inference Hosts & Custom-Silicon Clouds (14)

| Company | OpenRouter Name | In Zones? | Loc | PUE | HW | Req | Acct | Water | Weighted | Share | Proposed Tier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Nscale** | `Nscale` | No | 2 | 1 | 1 | 0 | 1 | 0 | 12 / 39 | 30.8% | **Tier B** |
| **Databricks (Mosaic AI)** | `Databricks` | No | 2 | 0 | 1 | 0 | 0 | 0 | 10 / 39 | 25.6% | **Tier C** |
| **DigitalOcean (Gradient AI)** | `DigitalOcean` | No | 2 | 0 | 1 | 0 | 0 | 0 | 10 / 39 | 25.6% | **Tier C** |
| **Cloudflare (Workers AI)** | `Cloudflare` | Yes | 1 | 0 | 1 | 0 | 2 | 1 | 9 / 39 | 23.1% | **Tier C** |
| **SambaNova** | `SambaNova` | Yes | 1 | 0 | 2 | 0 | 0 | 0 | 8 / 39 | 20.5% | **Tier C** |
| **Tenstorrent** | `Tenstorrent` | Yes | 1 | 0 | 2 | 0 | 0 | 0 | 8 / 39 | 20.5% | **Tier C** |
| **Baseten** | `BaseTen` | Yes | 1 | 0 | 1 | 0 | 0 | 0 | 6 / 39 | 15.4% | **Tier D** |
| **Novita AI** | `Novita` | Yes | 1 | 0 | 1 | 0 | 0 | 0 | 6 / 39 | 15.4% | **Tier D** |
| **SiliconFlow** | `SiliconFlow` | Yes | 1 | 0 | 1 | 0 | 0 | 0 | 6 / 39 | 15.4% | **Tier D** |
| **Modal** | `Modal` | No | 1 | 0 | 1 | 0 | 0 | 0 | 6 / 39 | 15.4% | **Tier D** |
| **Venice AI** | `Venice` | Yes | 1 | 0 | 1 | 0 | 0 | 0 | 6 / 39 | 15.4% | **Tier D** |
| **Parasail** | `Parasail` | Yes | 0 | 0 | 1 | 0 | 0 | 0 | 2 / 39 | 5.1% | **Tier F** |
| **FriendliAI** | `Friendli` | Yes | 0 | 0 | 1 | 0 | 0 | 0 | 2 / 39 | 5.1% | **Tier F** |
| **Chutes** | `Chutes` | Yes | 0 | 0 | 1 | 0 | 0 | 0 | 2 / 39 | 5.1% | **Tier F** |

---

## 3. Key Findings

1. **Meta (Llama) is the biggest single omission among makers:** Meta publishes fleet PUE (`1.08`), WUE (`0.14`), fleet DC water (`753M` gal), Scope 2 location- and market-based emissions, open-weight Llama 4 total and active parameters (`400B/17B` Maverick, `109B/17B` Scout), AND location-based pretraining emissions (`7.38M` H100 GPU-hours, `1,999 tCO2e`). Under the impact-weighted rubric, Meta immediately enters **Tier A** (`23/54`, `42.6%`) alongside Mistral.
2. **Amazon Nova illustrates the estimability cap cleanly:** Even though AWS Bedrock is a **Tier A** host (`22/39`), Amazon Nova as a *maker* hides parameter counts for Micro/Lite/Pro/Premier and publishes no per-request energy, putting it in **Tier C (capped)** (`15/54`, `27.8%`).
3. **Custom-silicon hosts (SambaNova, Tenstorrent) mirror Groq and Cerebras:** Because they run homogeneous proprietary silicon (SN40L RDU, Wormhole/Blackhole Tensix), they earn `hardware=2` (per-model), landing in **Tier C** even without ESG reports, while multi-cloud GPU aggregators (Baseten, Novita, SiliconFlow, Modal, Venice) land in **Tier D** and location-opaque/decentralized hosts (Parasail, Friendli, Chutes) land in **Tier F**.
4. **Nscale is a notable European low-carbon neocloud omission:** Operating named Norwegian hydropower AI factories (Glomfjord & Narvik, `NO-NO4`) with closed-loop liquid cooling (design PUE ~1.10-1.15), Nscale enters **Tier B** (`12/39`, `30.8%`), right beside Crusoe.
5. **Chutes (Bittensor Subnet 64) highlights a structural disclosure boundary:** Decentralized miner networks cannot report physical grid zones or PUE without signed hardware/facility telemetry, making **Tier F** (`2/39`, `5.1%`) a structural outcome rather than mere corporate reticence.

---

## 4. Recommended Ingestion Plan

To add these 24 providers into Gramly cleanly (moving the Disclosure Index from **21 -> 45 companies**):

1. **Add the 5 unmapped providers to `data/provider_zones.json`** (`Meta`, `Nscale`, `Databricks`, `DigitalOcean`, `Modal`) with sourced zones, PUEs (Meta `1.08`, Nscale `1.10-1.15` design), and confidence levels.
2. **Add all 24 entries to `data/disclosure.json`** with verified verbatim quotes and direct primary-source URLs (resolving the 6 verification flags in `openrouter_missing_providers_inventory.json`).
3. **Regenerate all derived artifacts in `AGENTS.md` order:**
   - `python3 scripts/no_network.py -- python3 scripts/scorecard.py`
   - `python3 scripts/sync_web_constants.py`
   - `python3 scripts/no_network.py -- python3 scripts/build_disclosure_index.py`
   - `python3 scripts/no_network.py -- python3 scripts/build_energy_gallery.py`
4. **Update tests & `CHANGELOG.md`** and merge via PR.
