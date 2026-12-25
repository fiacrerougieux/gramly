# OpenRouter provider metadata: names, slugs and location fields

Snapshot taken 2026-12-04 by fetching the public, unauthenticated endpoints directly (no API key sent). Raw responses are not included here (providers.json, models.json, eps/, eps_eu/, eps_us/, openapi.json, llms-full.txt).

## What does GET https://openrouter.ai/api/v1/providers return?

### Takeaway
It returns 126 providers. Each has exactly seven fields: `name`, `slug`, `privacy_policy_url`, `terms_of_service_url`, `status_page_url`, `headquarters` and `datacenters`. `headquarters` is one ISO country code or null. `datacenters` is a list of ISO country codes, an empty list, or null. Only 39 of the 126 providers list any datacenter country. Most of the hyperscalers and big inference hosts, including OpenAI, Anthropic, Google, Azure, Amazon Bedrock, DeepInfra, Together and Fireworks, return `"datacenters": null`. On its own, this endpoint is therefore not enough to build a location database.

### Cited Findings
- The response is `{"data":[...]}` with 126 entries. The keys seen are exactly `name, slug, privacy_policy_url, terms_of_service_url, status_page_url, headquarters, datacenters`. — [OpenRouter /api/v1/providers](https://openrouter.ai/api/v1/providers)
- OpenAPI schema descriptions, quoted: `headquarters` = "ISO 3166-1 Alpha-2 country code of the provider headquarters" (type string|null). `datacenters` = "ISO 3166-1 Alpha-2 country codes of the provider datacenter locations" (type array|null). `name` = "Display name of the provider". `slug` = "URL-friendly identifier for the provider". The spec's own example is `{"name":"OpenAI","slug":"openai","headquarters":"US","datacenters":["US","IE"]}`, but the live record for OpenAI has `"datacenters": null`. — [OpenRouter OpenAPI spec](https://openrouter.ai/openapi.json); [live /providers](https://openrouter.ai/api/v1/providers)
- Field coverage: `datacenters` is null for 57 providers, `[]` for 30 and populated for 39. `headquarters` is null for 15 providers (for example Stealth, Ollama, Crucible, Mancer 2, Cirrascale, Infermatic, Inception, Poolside, Thinking Machines, Inflection, Cosine). — [/api/v1/providers](https://openrouter.ai/api/v1/providers)
- Records with several countries, verbatim: Doubleword (HQ `GB`) `["US","AU","JP","IN","DE","IL","GB","FR","FI","ES","IS","CA","IE","NL","SE","BE","IT","PL","SG","KR"]`; Pearl Research (HQ `IL`) `["US","DE","CZ","ES","SE","AU","IL"]`; Alibaba (HQ `SG`) `["SG","CN"]`; Xiaomi (HQ `CN`) `["SG","NL"]`; Ant Digital (HQ `SG`) `["SG","MY"]`; River (HQ `US`) `["FI","IS"]`; Inferact vLLM (HQ `US`) `["US","FI"]`. Records where the datacenter country differs from the HQ country: Inceptron HQ `SE` with DC `["FI"]`; Minimax HQ `SG` with DC `["US"]`; StepFun HQ `CN` with DC `["US"]`; SiliconFlow HQ `SG` with DC `["US"]`; Nex AGI HQ `CN` with DC `["SG"]`; Tencent HQ `CN` with DC `["SG"]`. — [/api/v1/providers](https://openrouter.ai/api/v1/providers)
- The same `headquarters` value also appears in the server-rendered provider page data. For example, openrouter.ai/provider/deepinfra embeds `"headquarters":"US"` and no datacenter field. The same page data also carries a `dataPolicy` object and an `adapterName`. — [OpenRouter DeepInfra provider page](https://openrouter.ai/provider/deepinfra)
- `eu.openrouter.ai/api/v1/providers` returns the same list as the global host. — [eu.openrouter.ai/api/v1/providers](https://eu.openrouter.ai/api/v1/providers)

### Full provider list (verbatim from /api/v1/providers, 2026-12-04)
Rows are sorted by the number of live endpoints in the global model catalogue, counted over all 468 models from `/api/v1/models` and their `/endpoints` (1,325 endpoints in total). "In-region eligible" means the provider had at least one endpoint returned by `https://eu.openrouter.ai/.../endpoints` or `https://us.openrouter.ai/.../endpoints`. Providers with 0 endpoints are listed by `/providers` but serve no text model in the current catalogue. They may serve image, audio, embedding or rerank models, which `/api/v1/models` leaves out by default, or they may be inactive.

| # | `name` (= endpoint `provider_name`) | `slug` | `headquarters` | `datacenters` (verbatim) | live endpoints, global catalogue | in-region eligible (observed via eu./us. hosts) |
|---|---|---|---|---|---|---|
| 1 | DeepInfra | `deepinfra` | US | null | 146 | US |
| 2 | OpenAI | `openai` | US | null | 127 | - |
| 3 | Google | `google-vertex` | US | null | 74 | EU, US |
| 4 | Azure | `azure` | US | null | 61 | EU, US |
| 5 | Google AI Studio | `google-ai-studio` | US | null | 56 | - |
| 6 | Amazon Bedrock | `amazon-bedrock` | US | null | 51 | EU, US |
| 7 | Parasail | `parasail` | US | null | 47 | - |
| 8 | Alibaba | `alibaba` | SG | ["SG", "CN"] | 46 | US |
| 9 | SiliconFlow | `siliconflow` | SG | ["US"] | 36 | - |
| 10 | Together | `together` | US | null | 32 | US |
| 11 | Venice | `venice` | US | ["US"] | 31 | - |
| 12 | Fireworks | `fireworks` | US | null | 27 | US |
| 13 | xAI | `xai` | US | null | 27 | US |
| 14 | BaseTen | `baseten` | US | null | 25 | US |
| 15 | Mistral | `mistral` | FR | null | 25 | EU, US |
| 16 | PrimeIntellect | `primeintellect` | US | null | 25 | - |
| 17 | CoreWeave | `coreweave` | US | ["US"] | 24 | - |
| 18 | InferenceNet | `inference-net` | US | null | 24 | US |
| 19 | Anthropic | `anthropic` | US | null | 23 | - |
| 20 | Wafer | `wafer` | US | [] | 20 | US |
| 21 | Nebius | `nebius` | NL | null | 19 | - |
| 22 | Z.AI | `z-ai` | SG | ["SG"] | 16 | - |
| 23 | Sail Research | `sail-research` | US | [] | 15 | US |
| 24 | DigitalOcean | `digitalocean` | US | [] | 14 | - |
| 25 | Baidu | `baidu` | CN | [] | 13 | - |
| 26 | Darkbloom | `darkbloom` | US | [] | 13 | - |
| 27 | Modal | `modal` | US | [] | 13 | - |
| 28 | Relace | `relace` | US | [] | 13 | - |
| 29 | Claude Platform on AWS | `claude-on-aws` | US | null | 11 | - |
| 30 | Cohere | `cohere` | CA | null | 11 | - |
| 31 | Featherless | `featherless` | US | ["US"] | 11 | - |
| 32 | Chutes | `chutes` | US | null | 10 | - |
| 33 | Mancer 2 | `mancer` | null | null | 10 | - |
| 34 | Morph | `morph` | US | ["US"] | 10 | US |
| 35 | Reka | `reka` | US | [] | 10 | - |
| 36 | StreamLake | `streamlake` | CN | [] | 10 | - |
| 37 | Cloudflare | `cloudflare` | US | null | 9 | - |
| 38 | Crusoe | `crusoe` | US | null | 9 | - |
| 39 | AkashML | `akashml` | US | [] | 8 | - |
| 40 | Makora | `makora` | US | null | 8 | - |
| 41 | River | `river` | US | ["FI", "IS"] | 8 | - |
| 42 | KT | `kt` | KR | ["KR"] | 7 | - |
| 43 | Meta | `meta` | US | null | 7 | - |
| 44 | ModelRun | `modelrun` | US | ["US"] | 7 | - |
| 45 | NextBit | `nextbit` | ES | ["ES"] | 7 | - |
| 46 | Tencent | `tencent` | CN | ["SG"] | 7 | - |
| 47 | AionLabs | `aion-labs` | IL | [] | 6 | - |
| 48 | Groq | `groq` | US | null | 6 | - |
| 49 | Inceptron | `inceptron` | SE | ["FI"] | 6 | EU |
| 50 | Moonshot AI | `moonshotai` | SG | ["SG"] | 6 | - |
| 51 | Near AI | `near-ai` | US | [] | 6 | - |
| 52 | Friendli | `friendli` | US | null | 5 | - |
| 53 | Io Net | `io-net` | US | [] | 5 | - |
| 54 | Particle AI | `particle-ai` | US | ["US"] | 5 | US |
| 55 | Pearl Research | `pearl-research` | IL | ["US", "DE", "CZ", "ES", "SE", "AU", "IL"] | 5 | - |
| 56 | Perplexity | `perplexity` | US | null | 5 | - |
| 57 | Tenstorrent | `tenstorrent` | US | ["US"] | 5 | - |
| 58 | Nvidia | `nvidia` | US | ["US"] | 4 | - |
| 59 | Pareto Inference | `pareto-inference` | US | ["US"] | 4 | - |
| 60 | Sakana AI | `sakana` | JP | [] | 4 | - |
| 61 | SambaNova | `sambanova` | US | null | 4 | - |
| 62 | Doubleword | `doubleword` | GB | ["US", "AU", "JP", "IN", "DE", "IL", "GB", "FR", "FI", "ES", "IS", "CA", "IE", "NL", "SE", "BE", "IT", "PL", "SG", "KR"] | 3 | - |
| 63 | Ionstream | `ionstream` | US | ["US"] | 3 | - |
| 64 | Liquid | `liquid` | US | null | 3 | - |
| 65 | Minimax | `minimax` | SG | ["US"] | 3 | - |
| 66 | PrimaLabs | `primalabs` | US | null | 3 | - |
| 67 | ScaleDown | `scaledown` | US | null | 3 | US |
| 68 | Seed | `seed` | SG | [] | 3 | - |
| 69 | Upstage | `upstage` | KR | [] | 3 | - |
| 70 | Xiaomi | `xiaomi` | CN | ["SG", "NL"] | 3 | - |
| 71 | Ambient | `ambient` | US | [] | 2 | - |
| 72 | Ant Digital | `antdigital` | SG | ["SG", "MY"] | 2 | - |
| 73 | Cerebras | `cerebras` | US | null | 2 | - |
| 74 | DeepSeek | `deepseek` | CN | null | 2 | - |
| 75 | Inferact vLLM | `inferact-vllm` | US | ["US", "FI"] | 2 | - |
| 76 | Nex AGI | `nex-agi` | CN | ["SG"] | 2 | - |
| 77 | Perceptron | `perceptron` | US | [] | 2 | - |
| 78 | StepFun | `stepfun` | CN | ["US"] | 2 | - |
| 79 | Decart | `decart` | US | ["US"] | 1 | - |
| 80 | OpenInference | `open-inference` | US | null | 1 | - |
| 81 | Recursive | `recursive` | US | null | 1 | - |
| 82 | AI21 | `ai21` | IL | null | 0 | - |
| 83 | Amazon Nova | `amazon-nova` | US | ["US"] | 0 | - |
| 84 | Arcee AI | `arcee-ai` | US | ["US"] | 0 | - |
| 85 | AssemblyAI | `assemblyai` | US | ["US"] | 0 | - |
| 86 | AtlasCloud | `atlas-cloud` | US | null | 0 | - |
| 87 | Avian | `avian` | US | null | 0 | - |
| 88 | Black Forest Labs | `black-forest-labs` | DE | [] | 0 | - |
| 89 | Celeris | `celeris` | null | null | 0 | - |
| 90 | Cirrascale | `cirrascale` | null | [] | 0 | - |
| 91 | Clarifai | `clarifai` | US | ["US"] | 0 | - |
| 92 | Cosine | `cosine` | null | null | 0 | - |
| 93 | Crucible | `crucible` | null | [] | 0 | - |
| 94 | Databricks | `databricks` | US | null | 0 | - |
| 95 | Deepgram | `deepgram` | US | [] | 0 | - |
| 96 | DekaLLM | `dekallm` | ID | ["ID"] | 0 | - |
| 97 | ElevenLabs | `elevenlabs` | GB | null | 0 | - |
| 98 | FakeProvider | `fake-provider` | US | [] | 0 | - |
| 99 | Fish Audio | `fish-audio` | US | null | 0 | - |
| 100 | GMICloud | `gmicloud` | US | ["US"] | 0 | - |
| 101 | HeyGen | `heygen` | US | [] | 0 | - |
| 102 | Inception | `inception` | null | null | 0 | - |
| 103 | Infermatic | `infermatic` | null | null | 0 | - |
| 104 | Inflection | `inflection` | null | null | 0 | - |
| 105 | Krea | `krea` | US | [] | 0 | - |
| 106 | LangChain | `langchain` | US | null | 0 | - |
| 107 | Mara | `mara` | US | ["US"] | 0 | - |
| 108 | Modular | `modular` | US | ["US"] | 0 | - |
| 109 | Novita | `novita` | CN | null | 0 | - |
| 110 | Ollama | `ollama` | null | [] | 0 | - |
| 111 | Parallel | `parallel` | US | ["US"] | 0 | - |
| 112 | ParetoAlpha | `pareto-alpha` | US | ["US"] | 0 | - |
| 113 | Phala | `phala` | US | null | 0 | - |
| 114 | Poolside | `poolside` | null | [] | 0 | - |
| 115 | Quiver | `quiver` | null | [] | 0 | - |
| 116 | Recraft | `recraft` | GB | [] | 0 | - |
| 117 | Respan | `respan` | null | null | 0 | - |
| 118 | Runway | `runway` | US | null | 0 | - |
| 119 | Sourceful | `sourceful` | GB | [] | 0 | - |
| 120 | Speechify | `speechify` | US | null | 0 | - |
| 121 | Stealth | `stealth` | null | null | 0 | - |
| 122 | Switchpoint | `switchpoint` | US | ["US"] | 0 | - |
| 123 | Thinking Machines | `thinkingmachines` | null | null | 0 | - |
| 124 | TypeSafe | `typesafe` | US | null | 0 | - |
| 125 | Unbiased | `unbiased` | null | null | 0 | - |
| 126 | VoyageAI by MongoDB | `voyageai` | US | null | 0 | - |

### Inferences
- `name` in `/providers` is the same string as `provider_name` in `/endpoints` responses and in `GET /api/v1/generation`. All 81 provider names seen in endpoints matched a `/providers` `name` exactly, and every `/providers` name is in the `ProviderResponse.provider_name` enum of the OpenAPI spec. Join on `name` for generation records and on `slug` for routing preferences.
- OpenRouter does not say how `datacenters` is populated, or whether a provider declares it itself or OpenRouter verifies it. The provider-onboarding docs (see below) show that providers declare per-endpoint `datacenters` and `deployment_region`. These are compared only "for review" for most providers, so treat the field as provider-declared (inferred).
- `[]` and `null` should both be read as "unknown". The API does not explain the difference.

### Gaps
- No per-provider city, cloud region or facility data is published in `/providers`. There are only country codes, and for 87 of 126 providers there are none.
- The meaning of null versus `[]` is not documented.

## Which provider name strings appear in /api/v1/models/{id}/endpoints? Do they carry region suffixes?

### Takeaway
`provider_name` never carries a region suffix. It is always the plain `/providers` `name`: "Amazon Bedrock", "Azure", "Google" (slug `google-vertex`, not "Google Vertex"), "Google AI Studio", "DeepInfra". Older strings such as "Google Vertex (Europe)" or "DeepInfra (Turbo)" do not appear anywhere in today's catalogue. Region, quantization and tier are carried in the endpoint `tag` field instead, in the form `{slug}/{qualifier...}`, for example `amazon-bedrock/eu-west-1`, `azure/swedencentral`, `google-vertex/europe`, `deepinfra/turbo`, `baseten/fp4/us`. For location purposes, the endpoint `tag` (not `provider_name`) is the most specific key OpenRouter exposes.

### Cited Findings
- The endpoint object keys are `name, model_id, model_name, context_length, pricing, provider_name, tag, quantization, max_completion_tokens, max_prompt_tokens, supported_parameters, status, uptime_last_5m, uptime_last_30m, uptime_last_1d, latency_last_30m, throughput_last_30m, supports_implicit_caching, supports_tool_choice, service_tier, native_tools, ...`. `name` is formatted `"{provider_name} | {model id}"`, for example `"Amazon Bedrock | openai/gpt-oss-120b"`. — [endpoints for openai/gpt-oss-120b](https://openrouter.ai/api/v1/models/openai/gpt-oss-120b/endpoints)
- meta-llama/llama-3.3-70b-instruct: DeepInfra[`deepinfra/turbo`], AkashML[`akashml/fp8`], Parasail[`parasail/fp8`], Cloudflare[`cloudflare/fp8`], Groq[`groq`], CoreWeave[`coreweave/fp16`], Amazon Bedrock[`amazon-bedrock/us-east-1`]. — [endpoints](https://openrouter.ai/api/v1/models/meta-llama/llama-3.3-70b-instruct/endpoints)
- deepseek/deepseek-chat (the tag shows it now resolves to `deepseek/deepseek-chat-v3`): DeepInfra[`deepinfra/fp4/flex`], StreamLake[`streamlake`], DeepInfra[`deepinfra/fp4`]. — [endpoints](https://openrouter.ai/api/v1/models/deepseek/deepseek-chat/endpoints)
- openai/gpt-oss-120b (22 endpoints): Near AI, Venice, CoreWeave, AkashML, DeepInfra, Crusoe, DigitalOcean, Mancer 2, Google[`google-vertex/global`], BaseTen[`baseten/fp4/us`, `baseten/fp4`], Parasail, SambaNova, Amazon Bedrock[`amazon-bedrock/eu-west-1`], Nebius, Amazon Bedrock[`amazon-bedrock`], SiliconFlow, Together, Parasail[`parasail/fast`], Groq, PrimeIntellect, Cerebras[`cerebras/fp16`]. — [endpoints](https://openrouter.ai/api/v1/models/openai/gpt-oss-120b/endpoints)
- qwen/qwen3-235b-a22b, anthropic/claude-sonnet-4 and google/gemini-2.5-pro now return `"endpoints":[]` (no live endpoints as of 2026-12-04). Current flagship equivalents: anthropic/claude-opus-5.5 has Amazon Bedrock[`amazon-bedrock`], Azure[`azure/global`], Google[`google-vertex/global`], Claude Platform on AWS[`claude-on-aws`], Anthropic[`anthropic`, `anthropic/fast`]. google/gemini-4-neon has Google AI Studio[`google-ai-studio`, `/flex`, `/priority`] and Google[`google-vertex/global`, `/global/priority`]. openai/gpt-6-luna has OpenAI[`openai`, `openai/flex`, `openai/fast`], Google[`google-vertex/global`], Amazon Bedrock[`amazon-bedrock/global`], Azure[`azure`]. — [claude-sonnet-4 endpoints](https://openrouter.ai/api/v1/models/anthropic/claude-sonnet-4/endpoints); [claude-opus-5.5 endpoints](https://openrouter.ai/api/v1/models/anthropic/claude-opus-5.5/endpoints); [gpt-6-luna endpoints](https://openrouter.ai/api/v1/models/openai/gpt-6-luna/endpoints)
- The full crawl of all 468 models returned 81 distinct `provider_name` values, and every one exactly matches a `/providers` `name`. — [/api/v1/models](https://openrouter.ai/api/v1/models) plus each model's `/endpoints`
- The regional hosts show regional tags that the global catalogue hides. EU host (`eu.openrouter.ai`, 73 eligible models): only 5 providers, namely Azure[`azure/eu`, `azure/swedencentral`], Amazon Bedrock[`amazon-bedrock/eu-west-1`], Google[`google-vertex/eu`, `google-vertex/europe`], Mistral[`mistral/eu`, `mistral/nvfp4/eu`] and Inceptron[`inceptron/fp4`, `fp8`, `int4`]. US host (`us.openrouter.ai`, 150 eligible models): 16 providers, namely DeepInfra (all tags), Azure[`azure/us`], Amazon Bedrock[`amazon-bedrock/us`, `us-east-1`, `us-east-2`, `us-west-2`], Google[`google-vertex/us`, `google-vertex/us-east5`], InferenceNet[`.../us`], Morph, Alibaba[`alibaba/us-east-1`, `alibaba/fp8/us-east-1`], Wafer[`wafer/us`], BaseTen[`.../us`, `baseten/fp8`], Together[`together/us`], Particle AI, Sail Research[`.../us`], Fireworks[`fireworks/us`], ScaleDown[`scaledown/us`], xAI[`xai/zdr/us`] and Mistral[`mistral/us`]. — [eu.openrouter.ai models](https://eu.openrouter.ai/api/v1/models); [us.openrouter.ai models](https://us.openrouter.ai/api/v1/models); per-model `/endpoints` on each host
- The docs give the example `"provider_name": "DeepInfra", "tag": "deepinfra/turbo"` for llama-3.3-70b. They also say a regional endpoint is pinned "with its regional slug in `provider.only` or `provider.order`, for example `amazon-bedrock/eu-west-1`. A bare provider slug such as `amazon-bedrock` does not pin its regional endpoints". — [In-Region Routing docs](https://openrouter.ai/docs/guides/features/in-region-routing)
- `GET /api/v1/generation` field `provider_name` is described as "Name of the provider that served the request" (string|null, example "Infermatic"). The same response has a `data_region` field: "The data region this generation was routed through: 'global', 'europe', or 'us'." The `ProviderResponse.provider_name` enum (provider attempts) has 156 values. These are the 126 current names plus 30 legacy or retired names: `01.AI, AnyScale, Atoma, BytePlus, Cent-ML, CrofAI, Enfer, GoPomelo, HuggingFace, Hyperbolic, Hyperbolic 2, InoCloud, Kluster, Lambda, Lepton, Lynn, Lynn 2, Mancer, NCompass, Nineteen, OctoAI, Recursal, Reflection, Replicate, SF Compute, SambaNova 2, Targon, Together 2, Ubicloud, WandB`. — [OpenRouter OpenAPI spec](https://openrouter.ai/openapi.json) (`GenerationResponse`, `ProviderResponse`). Not observed live: `/generation` requires an API key, which was not used.

### All endpoint tags per provider (global catalogue, endpoint count in brackets)
- DeepInfra (146): `deepinfra/bf16`, `deepinfra/bf16/flex`, `deepinfra/bf16/priority`, `deepinfra/fp4`, `deepinfra/fp4/flex`, `deepinfra/fp4/priority`, `deepinfra/fp8`, `deepinfra/fp8/flex`, `deepinfra/fp8/priority`, `deepinfra/mxfp4`, `deepinfra/turbo`
- OpenAI (127): `openai`, `openai/default`, `openai/fast`, `openai/flex`, `openai/ultrafast`
- Google (74): `google-vertex/global`, `google-vertex/global/flex`, `google-vertex/global/priority`
- Azure (61): `azure`, `azure/global`, `azure/us`
- Google AI Studio (56): `google-ai-studio`, `google-ai-studio/flex`, `google-ai-studio/global`, `google-ai-studio/global/flex`, `google-ai-studio/priority`
- Amazon Bedrock (51): `amazon-bedrock`, `amazon-bedrock/eu-west-1`, `amazon-bedrock/global`, `amazon-bedrock/us`, `amazon-bedrock/us-east-1`, `amazon-bedrock/us-east-2`, `amazon-bedrock/us-west-2`
- Parasail (47): `parasail/bf16`, `parasail/fast`, `parasail/fp16`, `parasail/fp4`, `parasail/fp8`, `parasail/int4`
- Alibaba (46): `alibaba`, `alibaba/fast`, `alibaba/fp8`, `alibaba/fp8/us-east-1`, `alibaba/prime`, `alibaba/us-east-1`
- SiliconFlow (36): `siliconflow/fp8`, `siliconflow/int4`
- Together (32): `together`, `together/fast`, `together/us`
- Venice (31): `venice`, `venice/bf16`, `venice/fp16`, `venice/fp4`, `venice/fp8`, `venice/int4`
- Fireworks (27): `fireworks`, `fireworks/fast`, `fireworks/flex`, `fireworks/spot`, `fireworks/us`
- xAI (27): `xai`, `xai/priority`, `xai/zdr`, `xai/zdr/priority`
- Mistral (25): `mistral`, `mistral/eu`, `mistral/fp8`, `mistral/nvfp4/eu`, `mistral/zdr`
- BaseTen (25): `baseten`, `baseten/fast`, `baseten/fp32`, `baseten/fp4`, `baseten/fp4/us`, `baseten/fp8`, `baseten/fp8/us`, `baseten/us`, `baseten/us/fast`
- PrimeIntellect (25): `primeintellect`, `primeintellect/bf16`, `primeintellect/fast`, `primeintellect/flex`, `primeintellect/fp4`, `primeintellect/fp8`, `primeintellect/nvfp4`
- InferenceNet (24): `inference-net/bf16`, `inference-net/fast`, `inference-net/fp4`, `inference-net/fp4/us`, `inference-net/fp8`, `inference-net/mxfp4`, `inference-net/mxfp4/us`, `inference-net/us`, `inference-net/us/fast`
- CoreWeave (24): `coreweave/bf16`, `coreweave/fp16`, `coreweave/fp4`, `coreweave/fp8`, `coreweave/int4`, `coreweave/nvfp4`
- Anthropic (23): `anthropic`, `anthropic/fast`
- Wafer (20): `wafer`, `wafer/fast`, `wafer/fp4`, `wafer/fp8`, `wafer/mxfp4`, `wafer/nvfp4`, `wafer/us`
- Nebius (19): `nebius/fp4`, `nebius/fp8`
- Z.AI (16): `z-ai`, `z-ai/fp4`, `z-ai/fp8`
- Sail Research (15): `sail-research/fp4`, `sail-research/fp4/us`, `sail-research/fp8`, `sail-research/us`
- DigitalOcean (14): `digitalocean`
- Relace (13): `relace/bf16`, `relace/fp4`, `relace/fp8`
- Darkbloom (13): `darkbloom/fp4`, `darkbloom/int4`, `darkbloom/nvfp4`
- Baidu (13): `baidu`, `baidu/fp8`
- Modal (13): `modal`, `modal/fast`, `modal/fp4`, `modal/mxfp4`, `modal/nvfp4`
- Cohere (11): `cohere`, `cohere/fp8`, `cohere/nvfp4`
- Claude Platform on AWS (11): `claude-on-aws`
- Featherless (11): `featherless`, `featherless/fp8`, `featherless/mxfp4`
- Reka (10): `reka`, `reka/fp8`
- Chutes (10): `chutes/fp4`, `chutes/fp8`, `chutes/int4`, `chutes/mxfp4`
- Morph (10): `morph/fast`, `morph/fp4`, `morph/fp8`, `morph/us`
- Mancer 2 (10): `mancer/fp4`, `mancer/fp8`
- StreamLake (10): `streamlake`, `streamlake/fp8`
- Crusoe (9): `crusoe`, `crusoe/bf16`, `crusoe/fp4`, `crusoe/fp8`
- Cloudflare (9): `cloudflare`, `cloudflare/fp8`
- River (8): `river`
- Makora (8): `makora`, `makora/fp4`, `makora/fp8`
- AkashML (8): `akashml/fp4`, `akashml/fp8`
- KT (7): `kt`
- Tencent (7): `tencent/fp4`, `tencent/fp8`
- NextBit (7): `nextbit/fp4`, `nextbit/fp8`, `nextbit/int4`
- ModelRun (7): `modelrun/bf16`, `modelrun/fp4`
- Meta (7): `meta`
- Near AI (6): `near-ai`, `near-ai/fp4`, `near-ai/fp8`
- Inceptron (6): `inceptron/fp4`, `inceptron/fp8`, `inceptron/int4`
- Moonshot AI (6): `moonshotai`, `moonshotai/highspeed`, `moonshotai/mxfp4`
- Groq (6): `groq`
- AionLabs (6): `aion-labs`
- Particle AI (5): `particle-ai/nvfp4`, `particle-ai/us`, `particle-ai/us/flex`
- Friendli (5): `friendli/zdr`
- Io Net (5): `io-net/fp4`, `io-net/fp8`, `io-net/nvfp4`
- Perplexity (5): `perplexity`
- Pearl Research (5): `pearl-research/fp4`, `pearl-research/fp8`
- Tenstorrent (5): `tenstorrent/fp8`
- Pareto Inference (4): `pareto-inference/fp8`, `pareto-inference/mxfp4`, `pareto-inference/nvfp4`
- Sakana AI (4): `sakana`
- Nvidia (4): `nvidia`, `nvidia/nvfp4`
- SambaNova (4): `sambanova`
- Liquid (3): `liquid`
- Xiaomi (3): `xiaomi/fp8`
- Doubleword (3): `doubleword/fp8`, `doubleword/mxfp4`, `doubleword/nvfp4`
- PrimaLabs (3): `primalabs`, `primalabs/fp8`, `primalabs/mxfp4`
- Ionstream (3): `ionstream`, `ionstream/fp8`
- ScaleDown (3): `scaledown/us`
- Seed (3): `seed/fp8`
- Upstage (3): `upstage`, `upstage/zdr`
- Minimax (3): `minimax`
- Ant Digital (2): `antdigital/fp8`
- Nex AGI (2): `nex-agi/fast`, `nex-agi/mxfp4`
- Ambient (2): `ambient/fp4`, `ambient/fp8`
- Inferact vLLM (2): `inferact-vllm`, `inferact-vllm/nvfp4`
- Cerebras (2): `cerebras/fp16`
- Perceptron (2): `perceptron`
- DeepSeek (2): `deepseek`
- StepFun (2): `stepfun/fp8`
- Decart (1): `decart/fp4`
- OpenInference (1): `open-inference/bf16`
- Recursive (1): `recursive/bf16`

### Inferences
- In tags, a region qualifier looks like an AWS-style region (`us-east-1`, `eu-west-1`, `us-west-2`), an Azure region (`swedencentral`), a GCP region (`us-east5`), or a coarse area (`us`, `eu`, `europe`, `global`). Other qualifiers are quantization (`fp4`, `fp8`, `bf16`, ...) or tier/speed (`fast`, `flex`, `priority`, `turbo`, `spot`, `zdr`, `highspeed`, `prime`). A parser should treat any tag segment matching a known region pattern as location and everything else as a variant (inferred).
- `generation.provider_name` alone cannot tell apart Bedrock us-east-1, eu-west-1 and global, or Vertex global and europe. The `/generation` response has no tag or endpoint region field (only `data_region` = the OpenRouter ingress domain), so a carbon database keyed on `provider_name` has to use a per-provider default location. Where `data_region` is `europe`, the shared provider endpoints are restricted to the EU/EEA, the UK and Switzerland, which gives a useful region constraint (inferred from the docs).
- Tags with `global` (for example `google-vertex/global`, `amazon-bedrock/global`, `azure/global`) are explicitly cross-region deployments with no fixed location.

### Gaps
- I could not verify a live `/generation` response without a key. Whether it exposes an endpoint id or tag that can be joined back to `/endpoints` is unconfirmed. The OpenAPI `ProviderResponse` schema includes `endpoint_id`, which suggests it does (inferred).
- The name strings with suffixes in the brief ("Google Vertex (Europe)", "DeepInfra (Turbo)") were not found in any current API response or in the current `provider_name` enum. They appear to be legacy naming. I could not confirm when they were retired.

## Does OpenRouter document data-centre location, region routing, EU in-region routing or data residency?

### Takeaway
Yes. OpenRouter has fully documented "In-Region Routing" for the EU (`eu.openrouter.ai`) and the US (`us.openrouter.ai`), available on the Business and Enterprise plans. Region guardrails (`allowed_data_regions`) and a `data_region` field on generations back it up. OpenRouter also asks providers to declare per-endpoint `datacenters` (country plus cloud region) and `deployment_region`. That per-endpoint data is not exposed publicly, apart from the region qualifiers in tags.

### Cited Findings
- Quote: "In-Region Routing (IRR) processes the prompts and completions in your requests within a designated region. When you send a request through a region-specific base URL, the request is decrypted within that region and routed only to shared provider endpoints in that region: Europe (the EU/EEA, the UK, and Switzerland) for `eu.openrouter.ai`, and the US for `us.openrouter.ai`. If no endpoint eligible for the region ... can serve the request, it errors instead of leaving the region." — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing)
- Quote: "EU in-region routing (`eu.openrouter.ai`) and US in-region routing (`us.openrouter.ai`) are available on the Business and Enterprise plans." — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing)
- Quote: "On a regional domain, OpenRouter filters the candidate endpoints for your request down to those whose provider infrastructure is located in that region ... the endpoint is only eligible once OpenRouter has onboarded it for EU or US routing ... In-region routing fails closed." — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing)
- Quote: "Global / cross-region deployments. Provider deployments that can process requests in any region (for example, Bedrock `global.` cross-region inference profiles or Vertex `global` locations) do not guarantee residency and are not eligible." — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing)
- Regional surcharge: "Some providers bill a premium for serving a model from a specific region ... For closed-weight models ... default routing on the global domain (`https://openrouter.ai`) skips these regional-surcharge endpoints whenever the model also has a standard-priced endpoint." Open-weight models' regional endpoints "stay in default routing". — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing)
- What stays outside the region: account data, billing records, authentication data, security logs, abuse-monitoring metadata and other operational records "May be stored or processed in the US". The DPA "includes an EU-only processing addendum (Exhibit A) for API payloads". — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing)
- Finding in-region models: "Call `/api/v1/models` on a regional domain ... or pass a `region` query parameter (`eu` or `us`) on the main domain". The Models API `region` parameter "filters the catalog only; it doesn't restrict routing". The Batch API "currently runs on US-based storage and queueing infrastructure and does not yet support regional data residency". — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing); [Models API reference](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties)
- Provider Routing page, quoted: "OpenRouter supports in-region routing in the EU and US on the Business and Enterprise plans. There is no provider preference or setting to turn on: send the request to `https://eu.openrouter.ai` or `https://us.openrouter.ai`, and its prompts and completions are processed entirely within that region." — [Provider Routing](https://openrouter.ai/docs/guides/routing/provider-selection)
- Sovereign AI page, quoted: "Does OpenRouter support EU data residency? Yes, for prompts and completions. Requests to `eu.openrouter.ai` are decrypted in the EU and routed only to shared provider endpoints in Europe (the EU/EEA, the UK, and Switzerland) ... EU in-region routing is self-serve on Business: no contract, no monthly minimum." — [Sovereign AI](https://openrouter.ai/docs/guides/features/sovereign-ai)
- Guardrails: `allowed_data_regions` values `global` = https://openrouter.ai, `europe` = https://eu.openrouter.ai, `us` = https://us.openrouter.ai. A request through a disallowed domain "is rejected with a 403 Forbidden error before any inference or endpoint selection happens". — [In-Region Routing](https://openrouter.ai/docs/guides/features/in-region-routing)
- Provider onboarding spec, "Datacenters and deployment region": providers "Declare where each endpoint physically serves from" with `"datacenters": [{ "country_code": "US", "region": "us-east-1" }, { "country_code": "DE" }], "deployment_region": "US"`. `datacenters[].region` = "provider-scoped region identifier (e.g. `us-east-1`)". For providers without a dedicated in-region host, "both fields are detection-only: OpenRouter compares them against the region configured for the endpoint and flags a mismatch ... for review, without changing routing or the region OpenRouter displays." — [OpenRouter docs, provider model-listing spec (llms-full.txt)](https://openrouter.ai/docs/llms-full.txt)
- BYOK: keys can declare a region (`declared_region`: `"global"`, `"europe"`, `"us"` or null). Quote: "the provider supports a declared region (OpenAI, Azure, or Anthropic)". An Anthropic key declared for the US "sends `inference_geo: \"us\"` on Claude 4.6 and later models". — [OpenRouter docs (llms-full.txt)](https://openrouter.ai/docs/llms-full.txt)
- Error responses carry `openrouter_metadata.region` (example `"region": "iad"`). — [OpenRouter docs (llms-full.txt)](https://openrouter.ai/docs/llms-full.txt)

### Inferences
- `"iad"` looks like an OpenRouter edge or PoP code (IATA code for Washington Dulles), not a provider datacenter (inferred). Do not use it as an inference location.
- Strongest location evidence OpenRouter publishes, in order: (1) a regional tag on an endpoint (`amazon-bedrock/eu-west-1`, `azure/swedencentral`, `google-vertex/us-east5`, `alibaba/us-east-1`); (2) membership in the eu./us. eligible lists, where OpenRouter vouches that the infrastructure is in-region; (3) `/providers` `datacenters` countries; (4) `/providers` `headquarters`, which is a weak proxy.

### Gaps
- The per-endpoint `datacenters`/`deployment_region` declarations that providers submit are not exposed in any public endpoint I could find.
- I did not search X or blog announcements of the regional launches. Launch dates for eu./us. routing are not recorded here.

## Which providers carry the most traffic?

### Takeaway
OpenRouter publishes no ranking or market share by inference provider. Its rankings are by model and by model author only. Prioritization has to be inferred: from model-author share (the author's first-party provider and the providers hosting those models) and from how widely each provider appears in the catalogue.

### Cited Findings
- The rankings page states: "The Top Models chart and the LLM Leaderboard rank models by tokens processed, while the Market Share chart counts requests." There is no provider ranking section. — [OpenRouter Rankings](https://openrouter.ai/rankings)
- Market share by model author, share of text requests, week beginning Nov 23, 2026: DeepSeek 29.5%, OpenAI 17.3%, Google 15.6%, Qwen 9.9%, Z.ai 7.8%, Anthropic 5.8%, Tencent 3.4%, Mistral 2.7%, Nvidia 1.3%, all others 6.7%. — [OpenRouter Rankings](https://openrouter.ai/rankings)
- Top models by tokens over the trailing 30 days: DeepSeek V4.1 Flash 1017 320T; DeepSeek V4.1 Flash 65.9T; GLM 5.3 Flash 51.9T; Hy4 flash 51.3T; GPT-6 Luna 33T; Claude Opus 5.5 30.3T; MiniMax M3.1 Flash 18.8T; Kimi K3.1 Pro 17.8T; GLM 5.3 16.7T; Nemotron 3 Ultra (free) 16T. — [OpenRouter Rankings](https://openrouter.ai/rankings)
- Providers serving the top models (from `/endpoints`):
  - deepseek/deepseek-v4.1-flash-1017 has 56 endpoints across about 45 providers, including DeepSeek, DeepInfra, Fireworks, Together, BaseTen, Parasail, SiliconFlow, Google[`google-vertex/global`], Alibaba, Baidu, StreamLake, CoreWeave, Nebius, Crusoe, Chutes, Cloudflare, Cohere and Mistral.
  - claude-opus-5.5 is served by Anthropic, Amazon Bedrock, Azure, Google and Claude Platform on AWS.
  - gpt-6-luna is served by OpenAI, Azure, Amazon Bedrock and Google.
  - gemini-4-neon is served by Google AI Studio and Google (Vertex).
  - tencent/hy4-flash is served by Tencent, DeepInfra, Fireworks and Pearl Research.
  - minimax-m3.1-flash is served by Minimax, Fireworks, Together, Nebius, SambaNova, Parasail, InferenceNet, DigitalOcean, ModelRun and Inferact vLLM.
  - z-ai/glm-5.3-flash is served by Z.AI plus about 30 hosts.
  - — [e.g. deepseek-v4.1-flash-1017 endpoints](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1017/endpoints)
- Catalogue breadth (endpoint counts) for the top 15: DeepInfra 146, OpenAI 127, Google 74, Azure 61, Google AI Studio 56, Amazon Bedrock 51, Parasail 47, Alibaba 46, SiliconFlow 36, Together 32, Venice 31, Fireworks 27, xAI 27, Mistral 25, BaseTen 25. — derived from the endpoints crawl above

### Inferences
- Suggested priority for the location database: (1) first-party labs that dominate closed-model traffic: OpenAI, Google AI Studio and Google (Vertex), Anthropic, Amazon Bedrock, Azure, xAI; (2) the leading open-weight hosts with the broadest coverage of the top open models: DeepInfra, Together, Fireworks, BaseTen, Parasail, SiliconFlow, Novita (listed but no current text endpoints), Nebius, Alibaba, CoreWeave, Crusoe, Chutes; (3) the Chinese first-party providers behind high-share authors: DeepSeek, Z.AI, Tencent, Minimax, Moonshot AI, Alibaba. This ordering is inferred from author share and catalogue breadth, not from provider token volumes.
- Several high-priority providers have `datacenters: null` in `/providers` (DeepInfra, Together, Fireworks, BaseTen, Parasail, Groq, Cerebras, DeepSeek, Nebius, Chutes, Crusoe and the hyperscalers). These need external sources for locations.

### Gaps
- No provider-level token or request volumes are published. Per-model provider shares may appear on individual model pages' provider tabs, but I did not extract them.
