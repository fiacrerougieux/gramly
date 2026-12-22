# Phase H continuous sparse routing

**Keep the production fallback.** The continuous model removes the tested
jumps. Assuming 75% shared active weights also meets both pooled accuracy and
bias targets, but the result depends on publisher mix and does poorly on
the external A100 comparison.

## Estimator

For total weights T and active weights A, assume S = s × A weights are shared.
The remaining T − S weights are experts. A token selects fraction
(A − S) / (T − S) of them. The ratio stays feasible for 0 < A < 0.99T.
Its rational representation feeds the existing skewed coverage calculation.
The numerator and denominator encode a fraction and have no architectural
meaning as expert counts. No publisher identity enters the prediction.
The midpoint s = 0.50 and sensitivities 0.25 and 0.75 are assumptions.
The 75% case was identified retrospectively.

Only GPU and server energy are in scope. The routed server conversion uses
the existing fixed multiplier. Device provisioning and embodied emissions
still use rounded hardware counts. There is no claim of continuity across
the dense cutoff or across hardware changes.

## Measured GPU replay

Use the [Phase G protocol](./Closed%20model%20production%20decision.md)
unchanged, including the 300-token prompt assumption, sequence cap as batch,
400 output tokens for chat and rounded mean output for GPQA. Each workload
has 125 runs. Median error uses the larger of prediction/measurement and
its reciprocal. Bias is geometric prediction/measurement. Gain measures
relative reduction in median error from legacy.

| Workload | Method | Median error | Bias | Gain |
|---|---|---:|---:|---:|
| lm-arena-chat | legacy | 1.720× | 0.616× | 0.0% |
| lm-arena-chat | E256 | 1.429× | 1.016× | 16.9% |
| lm-arena-chat | E512 | 1.417× | 0.802× | 17.6% |
| lm-arena-chat | quarter | 1.469× | 1.302× | 14.6% |
| lm-arena-chat | half | 1.493× | 1.163× | 13.2% |
| lm-arena-chat | three_quarters | 1.428× | 0.932× | 17.0% |
| gpqa | legacy | 2.212× | 0.587× | 0.0% |
| gpqa | E256 | 1.470× | 1.047× | 33.5% |
| gpqa | E512 | 1.483× | 0.884× | 33.0% |
| gpqa | quarter | 1.419× | 1.222× | 35.9% |
| gpqa | half | 1.430× | 1.118× | 35.4% |
| gpqa | three_quarters | 1.413× | 0.947× | 36.1% |

## Publisher sensitivity

The table shows the 75% case. Dropping a publisher changes the scoring mix
without refitting. The CSV contains all methods, publisher groups and checkpoints.

| Workload | Group | Publisher | Runs | Bias | Gain |
|---|---|---|---:|---:|---:|
| lm-arena-chat | publisher | deepseek-ai | 11 | 0.529× | 0.6% |
| lm-arena-chat | omit | deepseek-ai | 114 | 0.984× | 19.6% |
| lm-arena-chat | publisher | meta-llama | 29 | 1.550× | 4.8% |
| lm-arena-chat | omit | meta-llama | 96 | 0.799× | 22.1% |
| lm-arena-chat | publisher | qwen | 85 | 0.843× | 27.5% |
| lm-arena-chat | omit | qwen | 40 | 1.153× | 3.0% |
| gpqa | publisher | deepseek-ai | 5 | 0.375× | -7.2% |
| gpqa | omit | deepseek-ai | 120 | 0.984× | 36.9% |
| gpqa | publisher | openai | 65 | 1.320× | 29.2% |
| gpqa | omit | openai | 60 | 0.661× | 43.1% |
| gpqa | publisher | qwen | 55 | 0.696× | 46.1% |
| gpqa | omit | qwen | 70 | 1.206× | 27.9% |

## Production decision

Apply the Phase G gates. Check server Wh across 360 scenarios and probe
both previous routing cutoffs plus four GPU boundaries at 80B active,
8 and 16 bits and batches 8, 64 and 256. Compare ±0.00001% around each
threshold. All 36 ratios per method must be within 0.00001 of one.

| Shared | Covered | Largest absolute ratio deviation | Failed gates | Decision |
|---|---:|---:|---|---|
| 25% | 360 | 1.26e-07 | bias, families, robustness | hold |
| 50% | 360 | 1.11e-07 | bias, families, robustness | hold |
| 75% | 360 | 7.64e-08 | families, robustness | hold |

## External comparison, GPU joules per output token

[LLM Power Trace Explorer](https://systems-power-review.github.io/AI-power-trace-explorer/),
systems-power-review, accessed 22 December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Derived from the three PASS_MAIN Qwen3-30B-A3B BF16 runs on one A100 with
default KV precision and closed-loop concurrency 32. These are repeated
configurations of one model. See [Table 9 and Appendix B](https://arxiv.org/pdf/2610.38315#page=20).

| Run | Alignment range | Legacy | 25% | 50% | 75% |
|---|---:|---:|---:|---:|---:|
| `kvquant_a100_qwen3-30b-a3b_bf16_b32` | 0.241 to 0.312 | 0.168 | 0.975 | 0.806 | 0.564 |
| `tp_a100_qwen3-30b-a3b_tp1_b32` | 0.221 to 0.317 | 0.168 | 0.975 | 0.806 | 0.564 |
| `wquant_a100_qwen3-30b-a3b_bf16_b32` | 0.283 to 0.314 | 0.168 | 0.975 | 0.806 | 0.564 |

The public display traces include startup and have a different time origin
from the request bins. Hold each power sample until the next and integrate
every possible placement of the request duration within the capture.
Divide extrema by arrivals × 512, assuming all arrivals complete. These
ranges only describe alignment uncertainty under that reconstruction.
Downsampling, in-flight work, caching and actual occupancy remain uncertain.

Use rounded arrival-weighted prompt lengths, no assumed cache hits,
30.5B total and 3.3B active. Gramly has no calibrated A100 multiplier.
The table uses H100 predictions unchanged. Legacy falls below each range
and all three variants exceed each range. The comparison cannot isolate
hardware from routing error. Independent validation remains unverified.
The next useful measurement is time-aligned H100 or B200 GPU and server
energy with completed output counts across several unseen publishers.

Rebuild [trace summaries](../research_notes/Closed%20model%20sizing/trace_windows.json) with
`python3 scripts/trace_windows.py BUNDLE1.json BUNDLE2.json` using the
explorer display JSON objects keyed by run ID for the KV and TP runs.
Record hashes use sorted-key Python JSON. Verify [scores](../research_notes/Closed%20model%20sizing/phase_h.csv)
and [scenarios, gates and probes](../research_notes/Closed%20model%20sizing/phase_h.json) with
`python3 scripts/no_network.py -- python3 scripts/continuous_routing.py --check`.
Use `--write` to regenerate.
