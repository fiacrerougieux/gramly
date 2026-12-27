# Gramly

**What do AI providers disclose about the energy behind a request?**

Gramly is an open research project. We review what AI companies publish about inference infrastructure and test how accurately we can estimate energy use from those disclosures.

[Provider rankings](https://fiacrerougieux.github.io/gramly/) · [Research](https://fiacrerougieux.github.io/gramly/research.html) · [Calculator](https://fiacrerougieux.github.io/gramly/calculator.html) · [Tools](https://fiacrerougieux.github.io/gramly/tools.html) · [Data](https://fiacrerougieux.github.io/gramly/disclosure-index.html)

## What we found

- **Disclosure.** In our [27 December 2026 review](https://github.com/fiacrerougieux/gramly/blob/main/data/disclosure.json) of 27 inference hosts and 20 model makers, only one, Neuralwatt, earned full credit for returning measured energy with each request. Its figure covers GPUs only. We rank the two groups separately. A higher score means better public documentation. It tells you nothing about which company emits less.
- **Decisions.** For [15 of 17 models](https://github.com/fiacrerougieux/gramly/blob/main/reports/Router%20baseline%20audit.md), the leading endpoint scored below our 0.85 decision threshold against at least one alternative. The other two clear it, and their leads are just large enough to survive moderate changes in server load. The full ranges still overlap for all 17, and we have no paired meter readings to verify either choice.
- **Measurement.** On [21 busy whole-server runs across six systems](https://github.com/fiacrerougieux/gramly/blob/main/reports/MLPerf%20power%20validation.md), defaults averaged 3.8 times the measured energy, weighting each system equally (95% interval 2.4 to 6.0), with 1/21 measurements inside the reported energy band. We take most of those runs to use about 500 tokens in and 290 out. Real requests often read more and write less, and only two of the runs come close to an average real request. [GPU readings on small models](https://github.com/fiacrerougieux/gramly/blob/main/reports/Request%20patterns.md) suggest the error changes little with size when the GPU is busy. On [one lightly loaded research server](https://github.com/fiacrerougieux/gramly/blob/main/reports/Light%20load%20validation.md) they were about 30 times too low over a month (439 of 645 hours had no requests, and it drew 2.5 kW even when idle; about 11 times too low in active hours). Additional checks cover [24 Tsinghua GPU runs](https://github.com/fiacrerougieux/gramly/blob/main/reports/Tsinghua%20GPU%20validation.md) (1.75× typical error), [load scaling on small machines](https://github.com/fiacrerougieux/gramly/blob/main/reports/Load%20scaling%20validation.md) (failed its 1.5× pass mark), and a [20-user H100 server and liquid-cooled B200 rack](https://github.com/fiacrerougieux/gramly/blob/main/reports/Light%20load%20validation.md). Avoid using these estimates for formal emissions reporting.

### How to check a rank

Choose a criterion in the [rankings](https://fiacrerougieux.github.io/gramly/) and open a company. Each row shows how the grade and weight contribute to the total. For example, [Crusoe’s location grade](https://fiacrerougieux.github.io/gramly/#company-crusoe-location) links to the source and the date we checked it. An asterisk marks a company whose latest review was incomplete. We keep the earlier grade and show what we could check.

The [meter chart](https://fiacrerougieux.github.io/gramly/research.html#coverage) preserves an earlier comparison. Only 1 of 18 meter readings fell inside the estimated range. Those runs are part of the 21 above.

### Which disclosures would change a choice?

In our [decision study](https://fiacrerougieux.github.io/gramly/evidence.html), change the model, price limit or placement assumptions. Compare the effect of knowing one supplier’s serving zone with knowing all of them before dispatch. These are modelled decisions. The [measured catalogue](https://fiacrerougieux.github.io/gramly/evidence.html#factors) gives server Wh per 1,000 output tokens at specific loads and shows where idle electricity goes. No row bounds an unknown API.

The [decision table](docs/reporting/decisions.csv) shows how timing and reliability affect the answer. Under the study assumptions, perfect advance location information matters more for dispatch than precise facility overhead. A receipt that arrives later can still help reconcile the bill.

### What does my supplier already count?

Try the [buyer worksheet](https://fiacrerougieux.github.io/gramly/reporting.html). If a supplier already allocated 60 kg CO2e to a service, an 8 kg estimate for the same work leaves the subtotal at 60 kg. See how much uncovered use would change the decision. For your own figures, run `grams-report --procurement` and open `procurement_review.html` offline. [Billing, receipt and allocation guide](REPORTING.md)

### Server load changes the answer

Energy per token depends heavily on how busy a server is, and providers do not publish that. Gramly shows three reference cases. Each is the range of meter readings divided by our default estimate, after removing its 11% allowance for idle servers. To apply a ratio to a published figure, divide that figure by 1.11 first. We can't say how likely each case is for a provider, and together they are not an uncertainty range.

| Server load | Measured ÷ default without idle | Where it was measured |
|---|---:|---|
| Busy benchmark servers | 0.098 to 0.69 | 21 benchmark runs at full load, 6 systems |
| 20 users on an H100 server | 0.94 to 2.1 | One 8-GPU H100 server with 20 steady users, 8 runs |
| Quiet H100 server | 2.8 to 15 | The same server at 30 or more output tokens/s, 117 hours |

These cases are illustrative. They come from a few NVIDIA servers and cover electricity only. The default numbers have not changed.

[Reproduce a result](research/experiments/README.md) · [Review the evidence](reports/README.md) · [Correct a provider record](https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml)

## Quick start

[Open the calculator](https://fiacrerougieux.github.io/gramly/calculator.html) to try one request without installing anything. Start with your input and output token counts, then change one setting at a time. The default assumes a shared server processing 64 sequences together, with a range of 16 to 256.

## Offline usage report

With Python 3.11 or later, install the CLI and run the report.

```sh
python3 -m pip install grams-per-token
grams-report
```

Review the files it finds before confirming. The parser reads whole log lines in memory and discards message text. Open `grams-per-token-report/report.html` to see which sessions contributed most. Check for skipped calls and missing cache counts before comparing projects. The accompanying JSON keeps the underlying values.

For a single export, use `grams-report --no-discovery --cursor-csv local/usage.csv`. See the [usage guide](https://github.com/fiacrerougieux/gramly/blob/main/USAGE.md) for supported logs, privacy settings and integrations.

## One request

To estimate a request offline from a checkout, run this example.

```python
import token_carbon as tc   # from a checkout; installed: from grams_per_token import token_carbon as tc

gen = {"model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "created_at": "2026-12-01T12:00:00Z",
       "native_tokens_prompt": 1200, "native_tokens_completion": 400}
f = tc.footprint(gen, offline=True)
print(f"{f.usage_g_low:.2g} to {f.usage_g_high:.2g} g CO2e, mid {f.usage_g_mid:.2g}")
# 0.036 to 1.4 g CO2e, mid 0.29

for c in f.load_scenarios():   # what meters read on real servers, applied to this request
    print(f"{c['label']}: {c['usage_g_low']:.2g} to {c['usage_g_high']:.2g} g")
# Busy benchmark servers: 0.025 to 0.18 g
# 20 users on an H100 server: 0.24 to 0.54 g
# Quiet H100 server: 0.72 to 3.9 g
```

Grams are gCO2e for the one request. The example shows operational emissions. The calculator also includes a share of hardware manufacturing (`embodied_g`). Offline estimates use annual grid averages.

For models without published sizes, the Python API requires explicit `total_b` and `active_b` assumptions. The report tries a range of sizes. See the [methodology](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md) and [18-run comparison](https://github.com/fiacrerougieux/gramly/blob/main/reports/Candidate%20validation.md).

## Citation

To cite the exact **v0.13.0** archive, use [10.5281/zenodo.25622539](https://doi.org/10.5281/zenodo.25622539). To cite Gramly across all versions, use [10.5281/zenodo.25550643](https://doi.org/10.5281/zenodo.25550643).

If you use Gramly (`grams-per-token`), its datasets or its validation reports in research or engineering work, use GitHub's **Cite this repository** button (backed by [CITATION.cff](https://github.com/fiacrerougieux/gramly/blob/main/CITATION.cff)) or cite the release directly:

```bibtex
@software{rougieux_gramly_2026,
  author  = {Rougieux, Fiacre},
  title   = {Gramly (grams-per-token)},
  version = {0.13.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/fiacrerougieux/gramly}
}
```

See [METHODOLOGY.md](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md#how-to-cite) for citing pinned release tags, provenance hashes and Zenodo archival DOIs.

## Project

[Contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md) · [MIT licence](LICENSE) · [Data licences](DATA_LICENSES.md)

The maintainer uses AI assistance for code, research and reviews. See [independence and AI use](GOVERNANCE.md#independence-and-ai-use) and [no warranty](GOVERNANCE.md#no-warranty).
