# What engineering evidence tells us about inference hosts

The [30 December 2026 ledger](../studies/technical/2026-12-30.json) covers 23 of 35 hosts. It contains 30 observations. None supports a production energy comparison. No estimator, ranking or routing decision reads these records.

## Selection

The [pinned index](https://github.com/fiacrerougieux/gramly/blob/7064edd0e9bec907e9b377461bb10a490f73872b/data/disclosure_index.json) gives each selected host points for hardware or location and zero for request energy, PUE, accounting and the combined water and embodied criterion. This screen excludes model makers. A zero describes the rubric and says nothing about environmental performance.

## Two reasons to preserve separate observations

- [Jiang et al., sections 6.1 and 6.2](https://arxiv.org/pdf/2611.02975#page=8) compare a 32-chip Blackhole Galaxy with an eight-card RTX PRO 6000 server. The Llama-3.3-70B BF16 result at 16K uses Galaxy core rails at 92 active sequences and NVIDIA board telemetry at 32. One author is affiliated with Tenstorrent. The two readings share a study and cover different components. Neither identifies the system behind a particular console request.
- [Parasail's MiniMax M3.1 Flash replay](https://www.parasail.io/blog/minimax-m3-1-flash-day-0) reports 1.3% lower output throughput per GPU at 16 sessions and 13.4% higher at 32 against a published vLLM baseline. The ledger converts each signed percentage to a ratio by adding one to its fractional change. Each point used one run. The [separate 17-call trace](https://www.parasail.io/blog/prompt-caching-long-context-cost) reused 337,920 of 433,665 input tokens. The cache fraction in that trace, the provider's approximate monthly share and the [OpenRouter peer median](https://openrouter.ai/state-of-ai/2026) have distinct denominators. None measures joules.

## Reproduce offline

Run from the repository root. The optional index check verifies exact cohort membership and points for the named revision. Use the pinned file when the current index moves on.

```sh
python3 -m studies.technical.ledger --index data/disclosure_index.json
python3 -m studies.technical.ledger --csv > technical.csv
python3 scripts/no_network.py -- python3 -m unittest tests.test_technical_evidence
```

## Add a snapshot

Create a new dated file alongside the existing one and pass its path as the positional argument. Keep previous files intact. Use the [schema](../studies/technical/schema.json), give each observation a unique ID, and preserve IDs for unchanged observations. Use separate records for changed loads, controls and contrary findings. Link the original publication, supply the actual retrieval date, and describe the operator, model, hardware, time window and unresolved links in scope and limitation. The retrieval date is independent of the experiment date.

Disclosure points come from the host index. The finding and scope describe what can be established. Confidence applies only to that observation. High indicates an explicit statement or reported measurement, medium a qualified or indirect comparison, and low an uncertain interpretation. The subject distinguishes the host from a comparator or peer group. Filter to `subject=host` before summarising a host. A metric belongs only to the stated boundary and scope. Omit unknown quantities. Schema version 1 permits only abstention for production comparisons.

The checker validates structure, dates, identifiers, units and scope constraints offline. It cannot verify the source contents, or infer equivalent workloads, allocation, facility energy or emissions. Keep new claims subject to human review.
