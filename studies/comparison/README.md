# Gramly Compare

Open [the explorer](../../docs/compare.html) locally or inspect [every request and result](../../data/estimator_comparison.json) and the [pairwise CSV](../../data/estimator_comparison.csv). The explorer starts with 18 measured whole-server runs. The synthetic cases separately measure estimator disagreement.

## Measured reference

The JSON wall section pairs each forecast with measured AC watts divided by measured output tokens/s from [six MaxQ runs](../../reports/Wall%20measurements.json) and [twelve more MLPerf runs](../../data/mlperf_power.json). Each denominator is the throughput of the whole node. No meter readings enter the predictions.

The three native engines use the same representative prompt and output counts, total and active sizes, assumed weight precision and batch 64 from the [serving benchmark](../../scripts/serving_candidate.py). These counts approximate each workload. Gramly uses the IT baseline without fleet idle. EcoLogits and green-ai use PUE 1 and their own GPU allocation rules. Only Gramly varies the GPU family. The [calibration leaderboard](../../reports/Calibration%20leaderboard.md) instead uses published peer equations. Token-Energy Law is excluded from wall scoring because it omits prefill.

Signed error is 100 × (prediction / measured − 1). Typical error is exp(mean(abs(log(prediction / measured)))) with one vote per run. The lowest factor identifies the closest fit on this suite. Models and hardware repeat across rows, and the suite informed estimator development. It is neither an independent holdout nor evidence of which estimate is closest for a specific cloud request.

## Reproduce the snapshot

Run from a repository checkout. Python 3.11 alone can recompute Gramly, the law, the differences and the page using stored peer outputs.

```sh
python3 scripts/no_network.py -- python3 scripts/build_comparison.py --check
python3 scripts/build_comparison.py --case gpt-4o-cached-document
```

To independently verify the peers, install the pinned packages once. The isolated environment keeps third-party dependencies out of Gramly. Only the green-ai estimator source and its bundled registry are needed. Its UI and CLI dependencies are unnecessary.

```sh
python3.11 -m venv local/compare-env
. local/compare-env/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r studies/comparison/requirements.txt
git clone https://github.com/georgiostsokas/green-ai.git local/green-ai
git -C local/green-ai checkout --detach d59bf68d66d6d4d2da7a7872e72fd8b945fdd7df
export PYTHONPATH="$PWD/local/green-ai/src"
python scripts/no_network.py -- python scripts/build_comparison.py --native --check
python scripts/build_comparison.py --native --case llama-3.1-8b-instruct-document
```

The [workflow](../../.github/workflows/estimator-comparison.yml) repeats native verification on pull requests, main pushes and weekly. The weekly log lists upstream updates for manual review. To refresh, update the pins and hashes together in the workflow, runner, lock file and instructions. Run the native check without `--check` to regenerate JSON, CSV and HTML. Inspect the Git diff and commit all three together. The template is [compare.html](compare.html). Historical snapshots live in Git. Never add private responses to the suite.

## Cross-check a response

Use a finalized SDK result or an OpenRouter generation record. For streams, pass one assembled response containing final usage once. Do not sum cumulative chunks. Include reasoning in completion counts and cache reads in prompt counts. Gramly normalizes provider-specific fields. A zero-output or incomplete generation cannot be scored here.

```python
from studies.comparison.replay import compare

response = {"model": "gpt-4o", "usage": {
    "prompt_tokens": 32000, "completion_tokens": 500,
    "prompt_tokens_details": {"cached_tokens": 30000}}}

# In an OpenRouter proxy, call this after upstream completion.
result = compare(response, estimators=("Gramly",), provider="OpenAI")

# In an EcoLogits-instrumented application, pass the same response here.
# The adapter independently invokes text_impacts with the normalized counts.
audit = compare(response, ("Gramly", "EcoLogits", "green-ai"), explain_gap=True)
print(audit["pairs"])
```

Choose one backend or several with the same call. This is a side-by-side adapter, with no patches to EcoLogits internals. Peer defaults use their model registries and may assume a different deployment from an OpenRouter route. Only Gramly takes the explicit hosting provider override. Unknown peer models produce an unsupported result. Missing dependencies fail explicitly. The adapter does not resend the prompt or retain message content. It emits derived metadata such as model assumptions and regions.

With LiteLLM installed in the host application, attach the callback to the SDK. Both success methods call a synchronous sink. Use a queue for expensive work.

```python
import litellm
from studies.comparison.replay import litellm_callback

litellm.callbacks.append(litellm_callback(print, ("Gramly", "EcoLogits")))
```

A non-Python proxy can keep a subprocess open and send one JSON object per line. Each line returns one result on stdout. Diagnostics go to stderr. Omit `--explain` to skip the extra reruns.

```sh
echo '{"model":"gpt-4o","usage":{"prompt_tokens":100,"completion_tokens":100}}' |
  python scripts/build_comparison.py --jsonl --estimators Gramly,EcoLogits,green-ai --explain
```

## Reading the estimates

[The v1 fixture](../../fixtures/comparison/v1.json) defines ten synthetic triples of total prompt, total completion and cached prompt tokens per model. These are usage records, without prompt text, generation latency or live inference. Context sizes stress the estimators and do not establish that a provider accepts that request.

- **Native defaults** use three closed models. Gramly runs report.estimate_response with offline grid data and its middle parameter scenario. [EcoLogits 0.12.0](https://pypi.org/project/ecologits/0.12.0/) runs text_impacts. [green-ai 0.2.0](https://github.com/georgiostsokas/green-ai/tree/d59bf68d66d6d4d2da7a7872e72fd8b945fdd7df) runs Estimator.estimate with the bundled data, bypassing any user-updated registry. The peers' interval midpoints are arithmetic means. Gramly bands and peer ranges have different constructions. Operational and embodied grams use each tool's own assumptions and stay separate.
- **Controlled** uses two open dense models with common parameter counts, 16-bit weights, batch 64 and PUE 1.2. Gramly uses H100, EcoLogits uses its compute_llm_impacts 80 GB curve and green-ai uses a custom dense registration on its default GPU curve. The EcoLogits low-level API consumes output counts only. No common grid is imposed, so the controlled track only reports energy. Comparing across tracks also changes the model.
- **Pairwise facility Wh** reports 100 × (A − B) / B. Positive means A is higher. Starting from zero prompt at fixed output, the controlled track first changes batch from 16 to 64. Both tracks add uncached input then apply cache hits. Each driver is the change in A minus the change in B. The residual is the starting gap. This ordered decomposition assigns interactions to later steps. The prompt term includes context-dependent decode costs. It cannot be interpreted as a measured prefill cost. Model size, idle, hardware and other unresolved effects remain in the residual. EcoLogits accepts input and cache counts but ignores them in this version. The green-ai correction is a sensitivity assumption.
- **Active IT decode Wh** compares Gramly with the existing [Token-Energy Law](https://arxiv.org/abs/2610.28576) equation reimplementation only for the dense cases. Remove Gramly's allocated prefill, PUE and idle multiplier. The law uses one H100, batch 64, synthetic 50 tokens/s per sequence and mean context equal to input plus half the completion. The context term compares that gap against zero input at the same output. The equation has no whole-request or embodied result here.

The JSON includes SHA-256 digests of source inputs with LF line endings, native version pins, normalized estimates and per-tool rerun differences rounded to ten decimal places. For example, recover an uncached result by subtracting cache_wh from wh. Any residual includes rounding. The CSV covers only facility energy pairs. The separate decode results live under law in the JSON.
