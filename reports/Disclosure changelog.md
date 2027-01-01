# AI Inference Disclosure Changelog

*Index version:* `0.14.0-2027-01-01` (schema `1.7.0`, data as of `2027-01-01`).

This log tracks public disclosure grades, tier transitions, and provider infrastructure updates across the **55 graded companies**, **87 mapped endpoints**, and **54 grid zones** in the Gramly AI Inference Disclosure Index (`data/disclosure_index.json`). It is generated mechanically from `data/disclosure_history.json` and the current repository data by `python3 scripts/build_disclosure_index.py`.

## Current index snapshot

| Metric | Value |
| :--- | ---: |
| Graded companies (makers / hosts) | 55 (20 / 35) |
| Companies reaching Tier S (>=75% of disclosure points) | 0 |
| Mean company disclosure score | 22.2% |
| Mapped inference providers / endpoints | 87 |
| Providers with official location docs | 17 |
| Providers with published PUE | 9 |
| Providers with documented on-site fossil gas (BTM) | 4 |
| Providers with hourly CFE disclosures | 2 |
| Harmonised lifecycle grid zones | 54 |

### Tier distribution

| Tier | Threshold | Meaning | Companies |
| :--- | :--- | :--- | ---: |
| **S** | >= 75% | 75% or more | 0 |
| **A** | >= 40% | 40% to under 75% | 9 |
| **B** | >= 30% | 30% to under 40% | 5 |
| **C** | >= 20% | 20% to under 30%, or capped | 10 |
| **D** | >= 15% | 15% to under 20% | 16 |
| **F** | < 15% | Under 15% | 15 |

## Longitudinal changelog

We apply today's weights and tier rules to the grades recorded at each review. Each score includes only the criteria reviewed then. A change can reflect a new review or a correction to our records.

### 2027-01-01 (`current index`)

- Companies added (10): GreenPT, InferenceNet, Morph, Neuralwatt, Pareto Inference, Particle AI, Pearl Research, Relace, Sail Research, Wafer
- Company **Amazon Nova**: main model Nova Pro -> Amazon Ergo, tier C -> A, score 15/54 -> 25/54, hardware (1 -> 2); location (2 -> 1); model_size (0 -> 3)
- Company **Google (Gemini)**: score 21/54 -> 18.2/54, per_request_energy (2 -> 1), averaged over the models in use: model_size 0.29
- Company **Groq**: tier D -> B, score 6/39 -> 14/39, location (1 -> 3)
- Company **OpenAI**: score 17/54 -> 13/54, per_request_energy (2 -> 1)
- Company **Z.AI**: score 12/54 -> 15.1/54, averaged over the models in use: model_size 2.78
- Providers added (9): Celeris, GreenPT, Hyperbolic, Inworld, Neuralwatt, Relace, Sail Research, Scaleway Serverless, Wafer
- Provider **Alibaba**: confidence: official -> unknown; zones added: @GLOBAL; zones removed: SG
- Provider **Anthropic**: zones added: @GLOBAL; zones removed: US-MIDA-PJM, US-MIDW-MISO, US-NY-NYIS, US-TEN-TVA, US-TEX-ERCO, aws:us-east-1, gcp:us-central1
- Provider **BaseTen**: zones added: @GLOBAL; zones removed: @US
- Provider **Claude Platform on AWS**: zones added: @GLOBAL; zones removed: aws:us-east-1, aws:us-east-2, aws:us-west-2; PUE: 1.14 -> None; PUE class: hyperscaler -> None; per-zone PUE: True -> False; procurement matching: annual -> None
- Provider **Cloudflare**: confidence: inferred -> unknown; zones added: @GLOBAL; zones removed: @US
- Provider **Databricks**: confidence: inferred -> unknown; zones added: @GLOBAL; zones removed: @US
- Provider **DeepInfra**: zones removed: CA-ON
- Provider **DigitalOcean**: zones added: CA-ON
- Provider **InferenceNet**: confidence: inferred -> unknown; zones added: @GLOBAL; zones removed: @US; PUE class: neocloud_colo -> None
- Provider **Modal**: confidence: inferred -> unknown; zones added: @GLOBAL; zones removed: @US
- Provider **ModelRun**: confidence: declared -> unknown; zones added: @GLOBAL; zones removed: @US
- Provider **Modular**: confidence: declared -> unknown; zones added: @GLOBAL; zones removed: @US; PUE class: neocloud_colo -> None
- Provider **Morph**: confidence: declared -> unknown; zones added: @GLOBAL; zones removed: @US
- Provider **Nebius**: zones added: IL
- Provider **Novita**: confidence: inferred -> unknown; zones added: @GLOBAL; zones removed: @US
- Provider **Nscale**: zones added: GB, IS, PT, US-TEX-ERCO
- Provider **Pareto Inference**: confidence: declared -> unknown; zones added: @GLOBAL; zones removed: @US
- Provider **Particle AI**: zones added: TH
- Provider **Pearl Research**: zones added: AU-NT, AU-QLD, AU-SA, AU-TAS, AU-VIC, AU-WA, SE-SE2
- Provider **SambaNova**: zones added: JP
- Provider **Together**: zones added: SE-SE3
- Provider **Venice**: confidence: declared -> unknown; zones added: @GLOBAL; zones removed: @US

### 2026-12-27 (`grading-rules`)

*Three written rules for location, request energy, and water and embodied. Same evidence, stricter reading*

- Company **Alibaba (Qwen)**: score 26/54 -> 22/54, location (2 -> 1)
- Company **Cerebras**: tier C -> D, score 11/39 -> 7/39, location (2 -> 1)
- Company **Cloudflare (Workers AI)**: score 9/39 -> 8/39, water_embodied (1 -> 0)
- Company **Crusoe**: score 21/39 -> 16/39, location (2 -> 1); water_embodied (1 -> 0)
- Company **Databricks (Mosaic AI)**: tier C -> D, score 10/39 -> 6/39, location (2 -> 1)
- Company **DigitalOcean (Gradient AI)**: tier C -> D, score 10/39 -> 6/39, location (2 -> 1)
- Company **Fireworks**: tier C -> D, score 10/39 -> 6/39, location (2 -> 1)
- Company **Groq**: tier C -> D, score 10/39 -> 6/39, location (2 -> 1)
- Company **Nebius**: tier B -> C, score 15/39 -> 11/39, location (2 -> 1)
- Company **Nscale**: tier C -> D, score 11/39 -> 7/39, location (2 -> 1)

### 2026-12-24 (`3d742b5`)

*Updated grades after checking company sources and requiring a reported figure for request energy*

- Company **AI21 Labs (Jamba)**: score 16/54 -> 12/54, location (1 -> 0)
- Company **Alibaba (Qwen)**: tier C -> A, score 14/54 -> 26/54, model_size (0 -> 3)
- Company **Azure**: score 16/39 -> 18/39, hardware (0 -> 1)
- Company **Baidu (ERNIE)**: tier B -> A, score 20/54 -> 22/54, hardware (0 -> 1)
- Company **ByteDance (Seed)**: tier F -> C, score 8/54 -> 12/54, accounting (0 -> 1); hardware (0 -> 1); pue (0 -> 1)
- Company **Cerebras**: tier B -> C, score 15/39 -> 11/39, per_request_energy (1 -> 0)
- Company **Cohere**: tier B -> C, score 18/54 -> 16/54, hardware (1 -> 0)
- Company **Crusoe**: tier B -> A, score 14/39 -> 21/39, per_request_energy (0 -> 2); pue (1 -> 0)
- Company **Groq**: tier B -> C, score 14/39 -> 10/39, per_request_energy (1 -> 0)
- Company **MiniMax**: tier C -> B, score 16/54 -> 18/54, hardware (0 -> 1)
- Company **Mistral**: tier B -> A, score 18/54 -> 24/54, hardware (0 -> 1); per_request_energy (0 -> 1)
- Company **Moonshot AI**: score 12/54 -> 14/54, hardware (0 -> 1)
- Company **NVIDIA (Nemotron / NIM)**: score 16/54 -> 14/54, hardware (1 -> 0)
- Company **Nebius**: tier A -> B, score 19/39 -> 15/39, per_request_energy (1 -> 0)
- Company **Nscale**: tier B -> C, score 12/39 -> 11/39, pue (1 -> 0)
- Company **Perplexity**: score 4/54 -> 6/54, hardware (0 -> 1)
- Company **SiliconFlow**: tier F -> D, score 2/39 -> 6/39, per_request_energy (0 -> 1)
- Company **StepFun**: score 6/54 -> 4/54, hardware (1 -> 0)
- Company **Tencent (Hunyuan)**: tier B -> A, score 19/54 -> 22/54, hardware (0 -> 1); water_embodied (0 -> 1)
- Company **Venice AI**: tier D -> F, score 6/39 -> 4/39, hardware (1 -> 0)

### 2026-12-24 (`model-rankings`)

*Makers ranked by their main model; sources checked again*

- Companies added (24): AI21 Labs (Jamba), Amazon Nova, Baidu (ERNIE), Baseten, ByteDance (Seed), Chutes, Cloudflare (Workers AI), Cohere, Databricks (Mosaic AI), DigitalOcean (Gradient AI), FriendliAI, Meta (Llama), Modal, NVIDIA (Nemotron / NIM), Novita AI, Nscale, Parasail, Perplexity, SambaNova, SiliconFlow, StepFun, Tencent (Hunyuan), Tenstorrent, Venice AI
- Company **Mistral**: tier A -> B, score 22/54 -> 18/54, per_request_energy (1 -> 0)
- Company **Z.AI**: score 16/54 -> 12/54, model_size (3 -> 2)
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
- Company **Alibaba (Qwen)**: score 14/51 -> 14/54, training (none -> 0)
- Company **Anthropic**: score 6/51 -> 6/54, training (none -> 0)
- Company **Azure**: training (none -> na)
- Company **Cerebras**: training (none -> na)
- Company **CoreWeave**: training (none -> na)
- Company **Crusoe**: training (none -> na)
- Company **DeepInfra**: training (none -> na)
- Company **DeepSeek**: score 18/51 -> 18/54, training (none -> 0)
- Company **Fireworks**: training (none -> na)
- Company **Google (Gemini)**: score 21/51 -> 21/54, training (none -> 0)
- Company **Google Cloud (Vertex)**: training (none -> na)
- Company **Groq**: training (none -> na)
- Company **MiniMax**: tier B -> C, score 16/51 -> 16/54, training (none -> 0)
- Company **Mistral**: score 22/51 -> 22/54, training (none -> 0)
- Company **Moonshot AI**: score 12/51 -> 12/54, training (none -> 0)
- Company **Nebius**: training (none -> na)
- Company **OpenAI**: score 17/51 -> 17/54, training (none -> 0)
- Company **Together**: training (none -> na)
- Company **Z.AI**: tier B -> C, score 16/51 -> 16/54, training (none -> 0)
- Company **xAI**: score 6/51 -> 6/54, training (none -> 0)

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
