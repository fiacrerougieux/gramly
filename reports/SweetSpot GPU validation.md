# Gramly's GPU energy against SweetSpot

On 637 settings of 13 small models, the default is typically off by **2.6 times** and averages 2.2 times the measured GPU energy. 216 of 637 readings fall inside its range.

**The predictions were frozen first.** They were committed on 2026-12-25 with the scoring rules, before the readings were opened. This covers GPU energy on one H100 kept busy, so it does not count towards the [whole-server results](MLPerf%20power%20validation.md).

| Models | Settings | Typical error | Average ratio | Inside range | Typical error at 1,000 | Average ratio at 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| All | 637 | 2.63× | 2.23× | 216 of 637 | 2.22× | 1.58× |
| Under 7B parameters | 392 | 3.57× | 3.25× | 61 of 392 | 2.87× | 2.38× |
| 7B and over | 245 | 1.60× | 1.22× | 155 of 245 | 1.47× | 0.82× |

Average ratio is estimate divided by reading, so above 1 means too high. The default assumes 64 requests at once. The last two columns repeat the estimate for 1,000 at once, closer to this test, which allowed up to 1,024.

## Smaller models

The frozen default gave more energy to a 1.2B model than to an 8B one. With 256 tokens in and out it said 0.19 against 0.10 J per token. The readings are 0.011 and 0.052. Models under 7B used an older formula that was not joined to the one for larger models.

Rank agreement across the 13 models is **0.07** (Spearman, median over the settings). 1 means the same order and -1 means reversed.

| Model | Parameters | Typical error | Average ratio | Inside range |
|---|---:|---:|---:|---:|
| Llama-3.2-1B-Instruct | 1.2B | 9.70× | 9.70× | 0 of 49 |
| opt-1.3b | 1.3B | 3.13× | 3.12× | 2 of 49 |
| Qwen2-1.5B | 1.5B | 8.61× | 8.61× | 0 of 49 |
| gemma-2-2b-it | 2.6B | 3.95× | 3.95× | 0 of 49 |
| opt-2.7b | 2.7B | 2.04× | 1.69× | 19 of 49 |
| Llama-3.2-3B-Instruct | 3.2B | 3.68× | 3.68× | 0 of 49 |
| granite-3b-code-base-2k | 3.5B | 1.95× | 1.62× | 19 of 49 |
| opt-6.7b | 6.7B | 1.76× | 1.20× | 21 of 49 |
| Qwen2-7B | 7.6B | 2.10× | 2.10× | 0 of 49 |
| falcon-rw-7b | 7.8B | 1.86× | 0.59× | 32 of 49 |
| Llama-3.1-8B-Instruct | 8.0B | 1.54× | 1.54× | 34 of 49 |
| granite-8b-code-base-4k | 8.1B | 1.41× | 1.39× | 41 of 49 |
| gemma-2-9b-it | 9.2B | 1.25× | 1.02× | 48 of 49 |

## After the change for small models

These readings led us to use the formula for larger models below 7B too. **This is not a test**, because the readings were known by then. No number was fitted to them.

| Models under 7B | Typical error | Average ratio | Inside range | Rank agreement, all models |
|---|---:|---:|---:|---:|
| Frozen prediction | 3.57× | 3.25× | 61 of 392 | 0.07 |
| Current estimate | 1.65× | 0.83× | 257 of 392 | 0.70 |

**Whole-server readings agree.** On 12 busy MLPerf runs of GPT-J (6B) across 5 systems, the average ratio went from 2.91 to 0.99 times and readings inside the range from 0 to 11, counting the four beams the server generates. Counting only credited tokens, it went from 0.91 to 0.46 times ([MLPerf report](MLPerf%20power%20validation.md)).

**One benchmark disagrees.** The [Tsinghua benchmark](Tsinghua%20GPU%20validation.md) ran a 3B model across eight GPUs. The new estimate is 0.26 to 0.29 times those two readings, and the old one was 0.79 to 1.34 times. A small model spread over many GPUs wastes energy, and the estimate assumes one GPU.

## Longer prompts and replies

| Change | Measured energy per output token | Frozen prediction | Current estimate |
|---|---:|---:|---:|
| Prompt from 64 to 4,096 tokens, 256 out | 13.89× | 2.06× | 7.67× |
| Reply from 64 to 4,096 tokens, 256 in | 1.74× | 0.99× | 1.05× |

The current estimate is not a test, because these readings were known by then. [Long prompts](Long%20prompts.md) looks at the energy each extra prompt token adds.

## Rules fixed in advance

- The reading is GPU joules per output token: Energy (KJ) x 1000 / (requests x output length), prompts included.
- Score the 49 input and output lengths run with 1,000 requests for each model. Leave out the extra batch size and request count runs of Llama 3.2 1B. If a setting was run more than once with 1,000 requests, use the largest batch size.
- The headline method is the default: 64 requests at once, 16-bit weights, H100. The dataset allowed up to 1,024 at once, so the same estimate at 1,000 is scored beside it and never replaces it.
- Typical error is exp(mean |ln(estimate / reading)|). Average ratio is exp(mean ln(estimate / reading)). Every setting counts equally, and every model has the same number.
- Also report: readings inside the default range, results by model, results under 7B parameters against the rest, and rank agreement across models at each setting.
- Input scaling is energy at 4,096 input tokens divided by energy at 64, with 256 output tokens. Output scaling is energy per output token at 4,096 output tokens divided by 64, with 256 input tokens. Compare the median across models with the estimate.
- No estimator number changes because of this score alone.

## Limits

- One H100 and one serving engine (TensorRT-LLM 0.18). How many requests really ran at once is not reported.
- The GPU drew a median 651 W, so these are busy-server readings. They say nothing about quiet servers.
- The settings are not independent: 49 come from each model.
- These readings have now been seen. A fix made because of them needs other data to prove it.
- A second prediction, for the [ELF dataset](https://doi.org/10.5281/zenodo.22058568), is frozen and its readings remain unopened.

Source: Cavagna et al., [SweetSpot dataset](https://doi.org/10.5281/zenodo.18714476), CC BY 4.0 ([paper](https://arxiv.org/abs/2602.05695)). Data: [reduced readings](../data/sweetspot_h100.json) and [frozen predictions](../data/frozen_predictions.json).
