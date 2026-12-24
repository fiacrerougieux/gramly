# AI Inference Disclosure Changelog

*Index version:* `0.9.0-2026-12-24` (schema `1.1.0`, data as of `2026-12-24`).

This log tracks public disclosure grades, tier transitions, and provider infrastructure updates across the **45 graded companies**, **78 mapped endpoints**, and **51 grid zones** in the Gramly AI Inference Disclosure Index (`data/disclosure_index.json`). It is generated mechanically from `data/disclosure_history.json` and the current repository data by `python3 scripts/build_disclosure_index.py`.

## Current index snapshot

| Metric | Value |
| :--- | ---: |
| Graded companies (makers / hosts) | 45 (20 / 25) |
| Companies reaching Tier S (>=75% of disclosure points) | 0 |
| Mean company disclosure score | 23.7% |
| Mapped inference providers / endpoints | 78 |
| Providers with official location docs | 15 |
| Providers with published PUE | 9 |
| Providers with documented on-site fossil gas (BTM) | 4 |
| Providers with hourly CFE disclosures | 2 |
| Harmonised lifecycle grid zones | 51 |

### Tier distribution

| Tier | Threshold | Meaning | Companies |
| :--- | :--- | :--- | ---: |
| **S** | >= 75% | Tells you for every request | 0 |
| **A** | >= 40% | Enough to estimate a request, and the most published | 3 |
| **B** | >= 30% | Enough to estimate a request, with big gaps | 10 |
| **C** | >= 20% | Some of it, or hides the size of its main model | 13 |
| **D** | >= 15% | Little more than the country and the chips | 9 |
| **F** | < 10% | Close to nothing | 10 |

## Longitudinal changelog

### 2026-12-24 (`model-rankings`)

*Makers ranked by their main model; sources checked again*

- Companies added (24): AI21 Labs (Jamba), Amazon Nova, Baidu (ERNIE), Baseten, ByteDance (Seed), Chutes, Cloudflare (Workers AI), Cohere, Databricks (Mosaic AI), DigitalOcean (Gradient AI), FriendliAI, Meta (Llama), Modal, NVIDIA (Nemotron / NIM), Novita AI, Nscale, Parasail, Perplexity, SambaNova, SiliconFlow, StepFun, Tencent (Hunyuan), Tenstorrent, Venice AI
- Company **DeepInfra**: tier D -> F
- Company **Mistral**: score 7/24 -> 6/24, per_request_energy (1 -> 0)
- Company **Moonshot AI**: tier D -> F
- Company **Together**: tier D -> F
- Company **Z.AI**: tier D -> F, score 4/24 -> 3/24, model_size (3 -> 2)
- Providers added (5): Databricks, DigitalOcean, Meta, Modal, Nscale

### 2026-12-18 (`062e3bb`)

*feat(grid): add operating-capacity zone midpoint priors across CLI, web and app*

- Provider **Azure**: zone weights: False -> True
- Macro grid groups (`@US`, `@EU`, `@GLOBAL`): added operating-capacity midpoint priors

### 2026-12-12 (`b9aa3ba`)

*Provider zones: date Anthropic's sites, add Memphis (TVA) and AWS Mississippi (MISO)*

- Provider **Anthropic**: zones added: US-MIDW-MISO, US-TEN-TVA; on-site gas zones: none -> US-TEN-TVA; site launch dates: False -> True

### 2026-12-11 (`489d8a8`)

*Training as a separate line; Training criterion in the scorecard*

- Rubric criteria added: training
- Company **AWS (Bedrock)**: training (none -> na)
- Company **Alibaba (Qwen)**: tier B -> C, score 7/21 -> 7/24, training (none -> 0)
- Company **Anthropic**: score 2/21 -> 2/24, training (none -> 0)
- Company **Azure**: training (none -> na)
- Company **Cerebras**: training (none -> na)
- Company **CoreWeave**: training (none -> na)
- Company **Crusoe**: training (none -> na)
- Company **DeepInfra**: training (none -> na)
- Company **DeepSeek**: score 5/21 -> 5/24, training (none -> 0)
- Company **Fireworks**: training (none -> na)
- Company **Google (Gemini)**: score 11/21 -> 11/24, training (none -> 0)
- Company **Google Cloud (Vertex)**: training (none -> na)
- Company **Groq**: training (none -> na)
- Company **MiniMax**: score 4/21 -> 4/24, training (none -> 0)
- Company **Mistral**: tier B -> C, score 7/21 -> 7/24, training (none -> 0)
- Company **Moonshot AI**: score 3/21 -> 3/24, training (none -> 0)
- Company **Nebius**: training (none -> na)
- Company **OpenAI**: tier B -> C, score 7/21 -> 7/24, training (none -> 0)
- Company **Together**: training (none -> na)
- Company **Z.AI**: score 4/21 -> 4/24, training (none -> 0)
- Company **xAI**: score 2/21 -> 2/24, training (none -> 0)

### 2026-12-10 (`b45976f`)

*Provider disclosure scorecard: who discloses what, with and without it*

- Baseline index snapshot: 21 companies graded across 7 criteria (location, pue, hardware, model_size, per_request_energy, accounting, water_embodied) and 73 mapped inference providers.

## Reproduce, consume, or submit a correction

- Machine-readable index: [`data/disclosure_index.json`](../data/disclosure_index.json) (validated against [`data/disclosure_index.schema.json`](../data/disclosure_index.schema.json)).
- Tabular exports: [`data/disclosure_index_companies.csv`](../data/disclosure_index_companies.csv) and [`data/disclosure_index_providers.csv`](../data/disclosure_index_providers.csv).
- Interactive explorer: [AI Inference Disclosure Index](https://fiacrerougieux.github.io/gramly/disclosure-index.html).
- Verify offline: `python3 scripts/no_network.py -- python3 scripts/build_disclosure_index.py --check`.
- Compare two snapshots: `python3 scripts/build_disclosure_index.py --diff old.json new.json`.
- Provider corrections: open a [Provider data correction issue](https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml) with a primary public URL and quote.
