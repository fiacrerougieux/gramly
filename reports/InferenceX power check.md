# Are InferenceX's older power readings safe to use?

**Yes, on this evidence.** We found 123 configurations that InferenceX ran both before and after it began validating GPU power. The older, unchecked watts are 0.98 times the checked ones at the median, and 0.995 times where the server ran at the same speed. H100 and B300 runs read about 10% lower, a small gap next to Gramly's range. Gramly keeps the older rows.

## Why we checked

InferenceX now marks each power reading as passed or failed. Of 1,157 metered rows in its latest data for the six models Gramly uses, 841 have no verdict and 316 passed. Readings that failed are published without watts, so Gramly never sees them. Its chart API labels the rows without a verdict `unavailable: telemetry`. [Its code](https://github.com/SemiAnalysisAI/InferenceX-app/blob/757b1fe7064106ec4689b9db33427bec3e18d17d/packages/app/src/lib/power/modeled-system-power.ts) shows what that means: it will not model whole-server power for a row that has not been validated. It does not mean the GPU reading failed.

## Same configuration, before and after

Unchecked watts divided by checked watts:

| Group | Pairs | Median | Middle 80% |
|---|---:|---:|---:|
| All | 123 | 0.976 | 0.87 to 1.07 |
| Speed within 5% | 33 | 0.995 | 0.95 to 1.07 |
| B200 | 49 | 0.976 | 0.91 to 1.05 |
| B300 | 21 | 0.909 | 0.87 to 0.98 |
| H100 | 13 | 0.892 | 0.72 to 1.03 |
| MI355X | 40 | 0.995 | 0.93 to 1.09 |

The older runs were also slower, at 0.91 times the later speed, so their energy per token is 1.07 times the later figure. Software updates between runs are the likely reason.

## Rows by model

| Model | No verdict | Passed | Last without a verdict | First passed |
|---|---:|---:|---|---|
| DeepSeek-R1-0528 | 67 | 77 | 2026-08-06 | 2026-09-16 |
| Kimi-K2.5 | 120 | 67 | 2026-07-30 | 2026-08-07 |
| Qwen-3.5-397B-A17B | 204 | 171 | 2026-08-10 | 2026-09-13 |
| GLM-5 | 86 | 1 | 2026-07-02 | 2026-09-14 |
| gpt-oss-120b | 124 | 0 | 2026-06-05 | none |
| MiniMax-M2.5 | 240 | 0 | 2026-06-13 | none |

Dropping unchecked rows would leave some models with few or no readings. Their estimates would then rest on other GPUs or on the general formula, which is weaker evidence.

## Limits

- The pairs cover 3 models (dsr1, kimik2.5, qwen3.5). The other models have no matched pair, so for them we rely on the same GPUs and the same collection method.
- H200, MI300X and MI325X have no matched pairs.
- Pairs from one benchmark sweep share a machine and software, so they are not independent.
- A pass means InferenceX's own checks were met. These are GPU sensor readings, not wall power.
- No estimate changed. `scripts/refresh_inferencex.py` now records how many points in each row were checked, starting with the next refresh.

Source: [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) public API, Apache-2.0. Rebuild the [matched pairs](../data/inferencex_power_check.json) with `python3 scripts/validate_inferencex_power.py --refresh`, then `--write`.
