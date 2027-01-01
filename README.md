# Gramly

**AI providers publish very little about the energy behind a request.** Gramly ranks AI hosts and model makers on what they disclose, and tests energy estimates against real meter readings.

**[See the full rankings](https://fiacrerougieux.github.io/gramly/)**, with a dated source for every grade.

As of 30 December 2026, Google and OpenAI published product-level electricity statistics per request. Mistral published emissions for a response without an electricity figure. Each of the three earns grade 1 of 3 for request energy, because none states both the energy and the length of the request.

Among the 35 hosts, Neuralwatt and GreenPT both document an energy field in the API reply. Neuralwatt shares GPU readings by token count and earns 3/3. A failed reading can produce an estimate or a missing value. GreenPT uses measured runtime and assumed power and earns 1/3. [Compare the methods](https://fiacrerougieux.github.io/gramly/#request-energy).

Azure cites a research estimate. Crusoe reports benchmark energy per output token and SiliconFlow reports energy per million tokens.

| Companies that publish something about | Hosts (of 35) | Model makers (of 20) |
|---|---:|---:|
| Request electricity (allocated, modelled or product statistic) | 3 | 2 |
| Energy reported only per token | 2 | 0 |
| Response emissions without electricity | 0 | 1 |
| Data centre efficiency | 5 | 7 |
| Water use or hardware manufacturing | 4 | 8 |
| Carbon accounting | 11 | 9 |
| Where requests run | 27 | 17 |
| Chips used | 30 | 15 |

We count only what a company says itself in a public document. A higher rank means better disclosure, not lower emissions.

- [Estimate a request](https://fiacrerougieux.github.io/gramly/calculator.html) in your browser. You get a rough range.
- [Check a supplier's report](https://fiacrerougieux.github.io/gramly/reporting.html) to see whether its total already includes your AI use.
- [Browse the service catalogue](https://fiacrerougieux.github.io/gramly/disclosure-index.html#sec-catalogue) to check names, output types, location evidence and ranking coverage.
- [Download the data](https://fiacrerougieux.github.io/gramly/disclosure-index.html) behind the rankings.

## Can I pick the lowest-emission provider?

No. The router withheld a pick for [17 of 17 models](https://github.com/fiacrerougieux/gramly/blob/main/reports/Router%20baseline%20audit.md). No paired meter readings establish a lower-emission provider.

Ask your supplier which region serves your requests. In [our disclosure study](https://fiacrerougieux.github.io/gramly/evidence.html), perfect advance knowledge of placement reduced expected attributed emissions more than knowing facility efficiency. That simulation always makes a choice, even where the router abstains.

## The estimates can be far off

**Do not use them for formal emissions reporting.** We see large errors at different server loads. Hardware, software and workload also differ between these tests.

- **Busy servers: we estimate too much.** In a [test on 21 busy whole-server runs](https://github.com/fiacrerougieux/gramly/blob/main/reports/MLPerf%20power%20validation.md), our central estimate before fleet idle averaged 3.8 times the measured energy (95% interval 2.4 to 6.0). Our range contained 1 of the 21 readings.
- **Quiet servers: we estimate too little.** In a [month of readings from one lightly used server](https://github.com/fiacrerougieux/gramly/blob/main/reports/Light%20load%20validation.md), our central estimate before fleet idle was about 60 times too low. The server kept drawing power between requests.

The table shows what the meter read compared with our default, which is the central estimate. Here, 0.5 means the meter read half our estimate, and 2 means it read double. "Without idle" means before we add 11% for idle servers.

| Server load | Measured ÷ default without idle | Where it was measured |
|---|---:|---|
| Busy benchmark servers | 0.098 to 0.69 | 21 benchmark runs at full load, 6 systems |
| 20 users on an H100 server | 1.2 to 3.7 | One 8-GPU H100 server with 20 steady users, 8 runs |
| Quiet H100 server | 4.1 to 30 | Three pooled bins at 30 or more output tokens/s, 117 hours on the same server |

The quiet row compares pooled totals within each bin. Individual hours can fall outside this range. Over the whole month, including near-empty hours, the gap was about 60 times. All of this comes from a few NVIDIA servers, and we do not know which row fits a given provider.

[All validation reports](https://github.com/fiacrerougieux/gramly/blob/main/reports/README.md) · [Share a meter reading](https://github.com/fiacrerougieux/gramly/issues/new?template=meter-reading.yml) from your own AI server

## Estimate your coding tool's energy use

If you use Claude Code, Codex CLI or another [supported tool](https://github.com/fiacrerougieux/gramly/blob/main/USAGE.md), Gramly can read its logs. With [Node.js 22 or later](https://nodejs.org/) on macOS or Linux:

```sh
npx @gramly/cli
```

This prints a range for the last 30 days from Claude Code, Codex, pi, Gemini CLI and Antigravity logs. It runs offline and saves nothing.

For charts and more tools, run `npx @gramly/cli dashboard`. The first run downloads about 300 MB.

![The Gramly dashboard showing a range of 184 g to 28.1 kg CO2e for 34 made-up sessions](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/overview.png)

Prefer Python 3.11 or later? This lists the logs it finds, asks before reading them and writes `grams-per-token-report/report.html`:

```sh
python3 -m pip install grams-per-token
grams-report
```

### Use it as a Python library

To estimate a request offline:

```python
import token_carbon as tc   # from a checkout; installed: from grams_per_token import token_carbon as tc

gen = {"model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "created_at": "2026-12-01T12:00:00Z",
       "native_tokens_prompt": 1200, "native_tokens_completion": 400}
f = tc.footprint(gen, offline=True)
print(f"{f.usage_g_low:.2g} to {f.usage_g_high:.2g} g CO2e, mid {f.usage_g_mid:.2g}")
# 0.026 to 1.3 g CO2e, mid 0.19

for c in f.load_scenarios():   # what meters read on real servers, applied to this request
    print(f"{c['label']}: {c['usage_g_low']:.2g} to {c['usage_g_high']:.2g} g")
# Busy benchmark servers: 0.017 to 0.12 g
# 20 users on an H100 server: 0.21 to 0.64 g
# Quiet H100 server: 0.71 to 5.2 g
```

The first range does not cover every server load, so the last three lines can fall outside it. If you don't know the load, use the full span, which is 0.029 to 4.4 g here.

Grams are gCO2e for the one request, from electricity use only.

If a model's size isn't published, you must supply one. The [methodology](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md) shows how.

### Cached prompts and recurrent state

For Qwen3.5-397B-A17B with reported cache hits, the calculator and Python summary also show the electricity and operational emissions if the server recomputes the full prompt. The server may need to restore recurrent state as well as attention data. The API count alone cannot confirm that it did.

Python and CLI JSON expose this scenario in `provenance.cache_reuse.full_recompute`. The field `restored_prefix_tokens` in `cache_reuse` stays null when the actual restoration point is unknown. The alternative holds the load, hardware, PUE and grid assumptions fixed. It can exceed the usual energy range. Keep it separate from the main estimate and billing counts.

## Citation

To cite the exact **v0.13.0** archive, use [10.5281/zenodo.25622539](https://doi.org/10.5281/zenodo.25622539). To cite Gramly across all versions, use [10.5281/zenodo.25550643](https://doi.org/10.5281/zenodo.25550643).

If you use Gramly (`grams-per-token`), its datasets or its validation reports in research or engineering work, use GitHub's **Cite this repository** button (backed by [CITATION.cff](https://github.com/fiacrerougieux/gramly/blob/main/CITATION.cff)) or cite the release directly:

```bibtex
@software{rougieux_gramly_2026,
  author  = {Rougieux, Fiacre},
  title   = {Gramly (grams-per-token)},
  version = {0.14.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/fiacrerougieux/gramly}
}
```

See [METHODOLOGY.md](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md#how-to-cite) for citing pinned release tags, provenance hashes and Zenodo archival DOIs.

## Project

[Contribute](CONTRIBUTING.md) · [Correct a provider record](https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml) · [Changes](CHANGELOG.md) · [Security](SECURITY.md) · [MIT licence](LICENSE) · [Data licences](DATA_LICENSES.md)

The maintainer uses AI assistance for code, research and reviews. See [independence and AI use](GOVERNANCE.md#independence-and-ai-use) and [no warranty](GOVERNANCE.md#no-warranty).
