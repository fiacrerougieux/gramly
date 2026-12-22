# Phase J. What do recorded serving inputs buy us?

**Knowing mean occupancy changes median error by less than 0.004× on each
workload once routing, context and answer length are supplied.** The richer
inputs still leave large publisher biases. This experiment measures the
limits of this kernel on these runs. It cannot bound the accuracy of other
estimators.

## Matched input changes

Use the Phase H sparse ML.ENERGY v3 runs (leaderboard 2bdd007). Score GPU
joules per output token. Error is median max(predicted/measured,
measured/predicted), bias is geometric predicted/measured and gain is the
relative reduction in median error. Keep reported total and active sizes,
precision and H100/B200 multipliers throughout. Assume 300 uncached input
tokens. No fit uses observed power, latency or throughput.

- Legacy and continuous (75% shared) use the sequence limit as batch,
  400 output tokens for chat and rounded mean output for GPQA.
- Routing replaces continuous routing with the checkpoint's expert count
  and top-k from Gramly. Expert selection frequencies remain modeled.
- Context adds Gramly's model-specific prefill and KV profiles where
  available, retaining profile defaults elsewhere.
- Length also supplies rounded mean output on chat. GPQA already uses it.
- Occupancy then substitutes recorded fractional mean batch for the cap.
- Continuous_observed supplies both recorded means to continuous alone.

These are run averages. They do not reconstruct the distribution of
requests or per-step expert use. The final two settings use information
that may be unavailable before inference.

| Workload | Method | Runs | Median error | Bias | Gain vs legacy |
|---|---|---:|---:|---:|---:|
| gpqa | legacy | 125 | 2.212× | 0.587× | 0.0% |
| gpqa | continuous | 125 | 1.413× | 0.947× | 36.1% |
| gpqa | routing | 125 | 1.446× | 1.184× | 34.6% |
| gpqa | context | 125 | 1.377× | 1.159× | 37.7% |
| gpqa | length | 125 | 1.377× | 1.159× | 37.7% |
| gpqa | occupancy | 125 | 1.380× | 1.161× | 37.6% |
| gpqa | continuous_observed | 125 | 1.422× | 0.949× | 35.7% |
| lm-arena-chat | legacy | 125 | 1.720× | 0.616× | 0.0% |
| lm-arena-chat | continuous | 125 | 1.428× | 0.932× | 17.0% |
| lm-arena-chat | routing | 125 | 1.406× | 1.164× | 18.3% |
| lm-arena-chat | context | 125 | 1.406× | 1.164× | 18.3% |
| lm-arena-chat | length | 125 | 1.419× | 1.162× | 17.5% |
| lm-arena-chat | occupancy | 125 | 1.418× | 1.165× | 17.6% |
| lm-arena-chat | continuous_observed | 125 | 1.429× | 0.932× | 16.9% |

## Residual errors with all recorded inputs

| Workload | Publisher | Runs | Median error | Bias |
|---|---|---:|---:|---:|
| gpqa | deepseek-ai | 5 | 1.962× | 0.521× |
| gpqa | openai | 65 | 1.460× | 1.423× |
| gpqa | qwen | 55 | 1.272× | 0.983× |
| lm-arena-chat | deepseek-ai | 11 | 1.475× | 0.669× |
| lm-arena-chat | meta-llama | 29 | 1.689× | 1.584× |
| lm-arena-chat | qwen | 85 | 1.329× | 1.127× |

## What remains hidden

Group runs with identical workload, checkpoint, precision, GPU family and
sequence limit but multiple tensor parallel degrees. Compare maximum to
minimum measured GPU energy per output token within each group.

- gpqa has 29 such groups. Median spread is 1.285× and maximum spread is 1.640×.
- lm-arena-chat has 33 such groups. Median spread is 1.253× and maximum spread is 1.578×.

The routed GPU equation does not take tensor parallel degree as input.
Device count, answer length and occupancy can also vary within these
groups, so this spread does not isolate a causal effect. More tuning on
these runs cannot show whether a correction would transfer.

See phase_j.csv for scores and phase_j.json for scores and matched groups
in research_notes/Closed model sizing. Regenerate both phases offline with
`python3 scripts/no_network.py -- python3 scripts/sparse_decision.py --write`.
Use `--check` to verify.
