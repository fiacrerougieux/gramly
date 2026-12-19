# Reproducing the Copilot workload analysis

Microsoft and the authors of [Agentic Coding in the Wild](https://arxiv.org/abs/2608.00101) released the [GitHub Copilot coding agent dataset](https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md) under [CC BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). This folder contains independent aggregate calculations on the [seven release archives](https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026). No raw sessions, identifiers or customer exports are included.

## Reproduce

Create a scratch directory with `mkdir -p local` first. For the committed snapshot, run `python3 -m studies.copilot.view --check` offline. Regenerate the published page with `python3 -m studies.copilot.view`.

Use Python 3.11 or later from the repository root. The optional orjson parser accelerates decoding. The study ran with orjson 3.11.8. The core scripts can use the built-in json parser. No package installation is needed for the Copilot calculations or the viewer.

```sh
python3 scripts/no_network.py -- python3 -m unittest -v tests.test_copilot_study
python3 -m studies.copilot.workload /path/to/seven/archives local/rebuilt
python3 -m studies.copilot.view --source local/rebuilt --output local/rebuilt/explore.html
```

Alternatively replace the workload.py command with the following online command to download and verify one day at a time, using at most one temporary compressed archive. The total transfer is 3.22 GB. Use a fresh output directory.

```sh
python3 -m studies.copilot.fetch_and_run local/rebuilt
```

The scripts verify each archive with the published SHA-256 in [SHA256SUMS](SHA256SUMS). Read files from inside each compressed archive. Count sessions, user turns and individual model calls separately. Compare counts, model count and rounded raw token totals against the [dataset card](https://github.com/Azure/AzurePublicDataset/blob/master/analysis/GitHubCopilotCodingAgents/DATASET_CARD.md). The script also counts distinct hashed session IDs in memory. All outputs contain aggregates only.

## Definitions

- **Observed** uses calls where all three counters are present, nonnegative and cached input does not exceed prompt input. Sum prompt tokens once, including cached tokens. Subtract cached tokens to calculate uncached input. Keep cancelled and failed calls in session lengths. A blank counter remains unknown.
- **Complete** keeps sessions with valid token counters on every call. This can select shorter and less failure-prone sessions. Comparing the two populations exposes some sensitivity to missing reports.
- **Session statistics** count every session for call and turn distributions. Token percentiles require at least one observed call. Reuse shares require positive observed input. Percentiles use nearest rank, including the median. Call-level cached_per_10000 rounds each share down to an integer basis point. All other shares are fractions. The top shares take the largest observed prompt totals up to the rounded-up number of sessions.
- **Gramly comparison** uses the [40-call MiniMax scenario](https://github.com/fiacrerougieux/grams-per-token/blob/04c7c0cb9eae40c7c6d557070926d03687b5bc4f/docs/index.html). The matched subset uses exactly 40 complete calls and independently allows ±25% on both 800k prompt and 12k completion totals. This tolerance is an exploratory choice. These limits say nothing about task success, model identity or hardware.
- **Timing** takes adjacent calls in listed session order. As a diagnostic assume each timestamp is a start and add its recorded duration. Compare the next timestamp against this provisional end. Split first calls, changed model labels, negative gaps and unknown timing into separate buckets. The remaining ranges include the lower endpoint. Interleaving, timestamp precision, multiple callers and routing can affect results. These comparisons cannot infer the cache lifetime or active batch.
- **Weekend check** fits one token-weighted rate on 1–5 June, and a separate rate in each call-count group. Freeze rates, then predict uncached input per session on 6–7 June with each baseline, holding observed prompt totals fixed. Unseen groups fall back to the pooled weekday rate. Bias is the sum of signed errors divided by observed uncached tokens. Absolute error replaces each error with its magnitude before summing. Session MAE is the equally weighted mean absolute error in each session's cache fraction. A call-count model assumes the final call count is known. This tests retrospective estimation. It cannot validate electricity, energy saved by caching, or performance on another service.

## Results files

[Summary and quality checks](results/summary.json) · [Distributions](results/distributions.csv) · [Daily totals](results/by_day.csv) · [Session sizes](results/by_calls.csv) · [Timing](results/by_gap.csv) · [Weekend comparison](results/holdout.csv) · [Interactive viewer](../../docs/copilot.html)

## Model label audit

For an independent second pass on the verified archives, run `python3 -m studies.copilot.labels /path/to/seven/archives local/rebuilt/labels.csv`. The [tally](results/labels.csv) includes the extra tool-model label. The literal model-count comparison in summary.json remains false to preserve this distinction. The optional download-and-delete workflow produces the core results and viewer inputs without retaining archives for this second pass.
