# How sensitive are the conclusions?

Generated offline by `scripts/scientific_checks.py`. These are changes to assumptions on the same inputs. Only a new meter comparison can test accuracy.

## Waiting energy and batch

Count of 41 model entries in France exceeding the upper estimate. The first two tests apply a 65% waiting share to the whole server. The second removes PUE uncertainty. The third assumes 62.5% of active IT energy goes to GPUs and adds waiting energy only for GPUs. All three replace the original idle allowance. The last changes only the batch setting to one, outside the default band.

| Input / output | Whole server | Fixed PUE | GPU only | Batch one |
|---|---:|---:|---:|---:|
| 100 / 300 | 0 | 0 | 0 | 41 |
| 500 / 500 | 2 | 6 | 0 | 41 |
| 10000 / 1500 | 24 | 26 | 14 | 41 |

Slugs can share a model family. These counts depend on the chosen lengths and say nothing about traffic frequencies.

## Disclosure ranks

Equal weights give every applicable grade the same weight. The electricity test keeps the normal weights and removes credit for response emissions alone. Only companies moving under either scenario appear below. Both comparisons leave the human grades intact.

| Group | Company | Published | Equal weights | Electricity required |
|---|---|---:|---:|---:|
| host | Neuralwatt | 1 | 4 | 1 |
| host | AWS (Bedrock) | 2 | 1 | 2 |
| host | Azure | 3 | 2 | 3 |
| host | Crusoe | 4 | 6 | 4 |
| host | Groq | 5 | 8 | 5 |
| host | Google Cloud (Vertex) | 7 | 2 | 7 |
| host | Nebius | 8 | 4 | 8 |
| host | Cloudflare (Workers AI) | 9 | 8 | 9 |
| host | Morph | 25 | 13 | 25 |
| host | Particle AI | 25 | 26 | 25 |
| host | Pearl Research | 25 | 26 | 25 |
| host | Sail Research | 25 | 26 | 25 |
| host | Venice AI | 25 | 26 | 25 |
| host | Chutes | 30 | 26 | 30 |
| host | FriendliAI | 30 | 26 | 30 |
| host | Parasail | 30 | 26 | 30 |
| host | Pareto Inference | 30 | 26 | 30 |
| host | Relace | 30 | 26 | 30 |
| host | Tenstorrent | 30 | 26 | 30 |
| maker | Amazon Nova | 1 | 2 | 1 |
| maker | Mistral | 2 | 6 | 6 |
| maker | Google (Gemini) | 3 | 1 | 2 |
| maker | Alibaba (Qwen) | 4 | 3 | 3 |
| maker | Baidu (ERNIE) | 4 | 3 | 3 |
| maker | Tencent (Hunyuan) | 4 | 3 | 3 |
| maker | DeepSeek | 7 | 9 | 7 |
| maker | MiniMax | 7 | 9 | 7 |
| maker | OpenAI | 9 | 7 | 9 |
| maker | Cohere | 10 | 13 | 10 |
| maker | Z.AI | 11 | 15 | 11 |
| maker | Moonshot AI | 12 | 13 | 12 |
| maker | NVIDIA (Nemotron / NIM) | 12 | 9 | 12 |
| maker | AI21 Labs (Jamba) | 14 | 16 | 14 |
| maker | ByteDance (Seed) | 14 | 9 | 14 |
| maker | Meta (Llama) | 16 | 8 | 16 |

## Knowing the zone before dispatch

One request per model across 17 models. The policy always picks the lowest conditional mean. The signal parameter is the chance of reporting true placement instead of drawing from the same prior. A redraw can be correct. The figures are expected reductions in attributed emissions, without measured savings.

| Signal | Portfolio reduction (mg) |
|---|---:|
| 0% | 0.00 |
| 10% | 3.35 |
| 20% | 12.44 |
| 50% | 72.20 |
| 100% | 236.04 |

Perfect knowledge of PUE alone gives 4.22 mg under the study's symmetric prior. Symmetrizing drops part of the upper range on 78 of 97 endpoints. The comparison depends on both signal reliability and the assumed distributions.
