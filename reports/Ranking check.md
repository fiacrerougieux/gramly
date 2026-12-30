# How far can we trust the disclosure rankings?

**Trust the broad groups more than the exact places.** What if we misread a source? We moved every grade one step, one at a time. Among hosts, Neuralwatt always came first. Among makers, 22 of 220 such changes alter who comes first. Many hosts have almost the same score, so one grade can move a host by up to 19 places.

The [rankings](../docs/index.html) score what companies publish, not what they emit. The page shows how far each rank moves when our weights change. Here we test the other choices behind it. No grades, weights or ranks change.

## What if one grade is wrong?

We moved each grade up or down one step and ranked the group again. This shows what a mistake would do. It does not say how often we make one: **nobody has graded the companies a second time without seeing our grades**, so we do not know.

| Group | Possible one-step errors | Change who is first, or tie for it | Typical move, heavy criterion | Largest move |
|---|---:|---:|---:|---:|
| Inference hosts | 287 | 0 | 4 places | 19 places |
| Model makers | 220 | 22 | 3 places | 5 places |

Heavy criteria count four times: location, energy per request and, for makers, model size. The move is for the company whose grade changed. A maker's size and training grades are averages over several models, so one misread model would move them by less than a full step.

### Inference hosts

| Company | Rank | Range if one of its grades is a step out |
|---|---:|---:|
| Neuralwatt | 1 | 1 to 1 |
| AWS (Bedrock) | 2 | 2 to 4 |
| Azure | 3 | 2 to 4 |
| Crusoe | 4 | 2 to 6 |
| Groq | 5 | 3 to 8 |
| GreenPT | 6 | 4 to 8 |
| Google Cloud (Vertex) | 7 | 4 to 8 |
| Nebius | 8 | 5 to 9 |
| Cloudflare (Workers AI) | 9 | 7 to 24 |
| Cerebras | 10 | 8 to 29 |
| CoreWeave | 10 | 8 to 29 |
| Nscale | 10 | 8 to 29 |
| Baseten | 13 | 9 to 29 |
| Databricks (Mosaic AI) | 13 | 9 to 29 |
| DeepInfra | 13 | 9 to 29 |
| DigitalOcean (Gradient AI) | 13 | 9 to 29 |
| Fireworks | 13 | 9 to 29 |
| InferenceNet | 13 | 9 to 29 |
| Modal | 13 | 9 to 29 |
| Novita AI | 13 | 9 to 29 |
| SambaNova | 13 | 9 to 29 |
| SiliconFlow | 13 | 9 to 29 |
| Together | 13 | 9 to 29 |
| Wafer | 13 | 9 to 29 |
| Morph | 25 | 9 to 29 |
| Particle AI | 25 | 9 to 35 |
| Pearl Research | 25 | 9 to 35 |
| Sail Research | 25 | 9 to 35 |
| Venice AI | 25 | 9 to 35 |
| Chutes | 30 | 13 to 35 |
| FriendliAI | 30 | 13 to 35 |
| Parasail | 30 | 13 to 35 |
| Pareto Inference | 30 | 13 to 35 |
| Relace | 30 | 13 to 35 |
| Tenstorrent | 30 | 13 to 35 |

### Model makers

| Company | Rank | Range if one of its grades is a step out |
|---|---:|---:|
| Amazon Nova | 1 | 1 to 6 |
| Mistral | 2 | 1 to 6 |
| Google (Gemini) | 3 | 1 to 6 |
| Alibaba (Qwen) | 4 | 1 to 6 |
| Baidu (ERNIE) | 4 | 1 to 6 |
| Tencent (Hunyuan) | 4 | 1 to 6 |
| DeepSeek | 7 | 4 to 11 |
| MiniMax | 7 | 4 to 11 |
| OpenAI | 9 | 7 to 13 |
| Cohere | 10 | 7 to 13 |
| Z.AI | 11 | 7 to 15 |
| Moonshot AI | 12 | 7 to 15 |
| NVIDIA (Nemotron / NIM) | 12 | 7 to 15 |
| AI21 Labs (Jamba) | 14 | 10 to 16 |
| ByteDance (Seed) | 14 | 10 to 16 |
| Meta (Llama) | 16 | 12 to 16 |
| Anthropic | 17 | 16 to 20 |
| Perplexity | 17 | 16 to 20 |
| xAI | 17 | 16 to 20 |
| StepFun | 20 | 17 to 20 |

## Which criteria separate the companies?

A weight says how much we want a criterion to count. If every company gets the same grade, it separates nobody, whatever its weight. The last columns split the differences between total scores.

| Criterion | Weight | Hosts: share of weight | Hosts: share of differences | Makers: share of weight | Makers: share of differences |
|---|---:|---:|---:|---:|---:|
| Location | 4 | 31% | 48% | 22% | 1% |
| PUE | 1 | 8% | 6% | 6% | 6% |
| Hardware | 2 | 15% | -1% | 11% | 6% |
| Model size | 4 | n/a | n/a | 22% | 59% |
| Energy per request | 4 | 31% | 34% | 22% | 13% |
| Carbon accounting | 1 | 8% | 11% | 6% | 8% |
| Water and equipment | 1 | 8% | 3% | 6% | 7% |
| Training | 1 | n/a | n/a | 6% | 0% |

Model size makes 59% of the differences between makers, and location makes 48% between hosts. Every maker has the same grade for training, so it separates none of them today. A negative share means companies that do well on that criterion tend to score lower overall.

## What if we drop a criterion or use another formula?

| Change | Hosts: first | Hosts: largest move | Makers: first | Makers: largest move |
|---|---|---:|---|---:|
| Drop location | Neuralwatt | 16 | Amazon Nova | 5 |
| Drop PUE | Neuralwatt | 1 | Mistral | 3 |
| Drop hardware | Neuralwatt | 12 | Mistral | 3 |
| Drop model size | n/a | n/a | Google (Gemini) | 10 |
| Drop energy per request | AWS (Bedrock) | 16 | Amazon Nova | 7 |
| Drop carbon accounting | Neuralwatt | 4 | Mistral | 3 |
| Drop water and equipment | Neuralwatt | 0 | Amazon Nova | 3 |
| Drop training | n/a | n/a | Amazon Nova | 0 |
| Reward even disclosure (geometric mean of grade + 1) | Neuralwatt | 4 | Mistral | 2 |

Our formula lets a high grade on one criterion make up for a zero on another. A plain geometric mean does not, but almost every company has a zero somewhere, so nearly all would score nothing. Adding 1 to each grade avoids that.

## What this cannot tell you

- How often our grades are wrong. That needs a second person to grade a sample from the same sources without seeing ours.
- What happens when several grades are wrong at once, or a grade and a weight together.
- Whether we chose the right criteria.
- Which company emits less.

Studies of company sustainability ratings suggest why grades deserve this check. Six agencies disagreed mostly on how to measure the same thing (56%) and what to include (38%), and little on weights (6%) ([Berg, Kölbel and Rigobon, 2022](https://doi.org/10.1093/rof/rfac033)). Weights also rarely match what drives a ranking ([Paruolo, Saisana and Saltelli, 2013](https://arxiv.org/abs/1104.3009)). We split the differences in a simpler way than they do.

Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_rankings.py --write`. The grades are in [`data/disclosure_index.json`](../data/disclosure_index.json).
