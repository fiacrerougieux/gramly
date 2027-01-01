# Does matching the accelerator improve decisions?

30 December 2026. **Keep the current estimator and abstention rules.** An external experiment puts the typical GPU error near 1.89× under one timing assumption. Filtering references to the target chip brings that to 1.76× but makes device selection worse. The readings cannot establish absolute accuracy. The most useful missing measurement is simultaneous GPU and inlet energy with the exact client window, especially at one active request.

## A new cross-vendor comparison

[Alpha Romer Coma, July 2026](https://github.com/alpharomercoma/MI300X-vs-H200/tree/6077fdc7bfc215171c33435b7cd76ca4c5f2b236) published single-device vLLM 0.26.0 sweeps. This collection is separate from the ML.ENERGY and InferenceX tables. The publisher supplies raw telemetry and code under a repository MIT licence. No archive is redistributed. We froze [comparisons and eligibility](../studies/transfer/protocol.md) before scoring. This is one external team and two host configurations. Independent verification of physical host identity, calibration and possible infrastructure reuse is unavailable.

We matched all 54 common stock cells. The two model manifests agree on weight, configuration and tokenizer hashes for Llama 3.1 8B BF16 (0e9e39f2), Llama 3.3 70B with online FP8 (6f6073b4) and gpt-oss-120b MXFP4 (b5c939de). Quantisation kernels can differ. The H200 failed to start the separate BF16 70B capacity test. Neither that failure nor the two AMD-only capacity cells enter a pair. Tuned and repeat lanes share machines and stay outside the stock comparison.

The [workload script](https://github.com/alpharomercoma/MI300X-vs-H200/blob/6077fdc7bfc215171c33435b7cd76ca4c5f2b236/shared/serve/sweep.sh) generates seeded random input, ignores EOS and requests 1024/1024, 8192/1024 and 1024/8192 input/output tokens. The client caps are 1, 8, 32, 128 and 256, plus 4, 16 and 64 for 8B. Both sides completed equal request counts, with matching total input and output counts and zero reported failures. The recorded peak exceeds the cap in 90 of 108 cells. Neither number identifies mean running sequences. The 8B grid file was reconstructed. We check the individual records. Identical work lengths do not establish equivalent answer quality.

The [sampler](https://github.com/alpharomercoma/MI300X-vs-H200/blob/6077fdc7bfc215171c33435b7cd76ca4c5f2b236/shared/telemetry.py) polls NVIDIA power.draw or AMD sysfs power1_average with power1_input fallback at roughly 1 Hz around the client process. It lacks a common start marker with the timed requests. Integrate previous-sample watts using actual timestamps for every possible placement of the reported duration inside the sampled span. The extrema occur when either window edge hits a sample. Divide gross joules by completed output tokens, retaining prefill and idle inside that window. These bounds assume the timed run fits inside the trace. They cannot correct sensor lag, power domain differences or missing tails. No AC, facility energy or independently calibrated instrument is available.

## How the errors change

Use the unchanged IT estimator at the stated hardware and weight bits, with fleet idle off. Undo the same source GPU multiplier as the [Tsinghua replay](Tsinghua%20GPU%20validation.md), using the default ratio for analytical IT. This approximate GPU projection retains host spread and cannot undo every embedded overhead. Use the arithmetic centre of each feasible energy range for the following sensitivity comparison. Each setting has one vote.

| Reference rule | Median absolute J/output | Median signed log | Median factor | Mean absolute log | Inside | Median log width | Mean score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Production | .432 | -.040 | 1.886 | .890 | 54.6% | 1.188 | 5.038 |
| Exact chip only | .305 | -.093 | 1.762 | .831 | 54.6% | 1.188 | 4.863 |
| Analytical only | .203 | -.118 | 1.548 | .774 | 57.4% | 1.188 | 4.592 |
| Client cap as batch | .256 | +.286 | 1.379 | .585 | 62.0% | 1.116 | 2.684 |

Log error is ln(prediction/reading). The factor exponentiates the median absolute log error. For a diagnostic 80% target, score log(high/low) plus ten times the log distance outside the band, zero penalty inside. Lower is better. The production log-RSS scenarios have no guaranteed probability content.

Allowing each timing offset to vary gives median factor bounds of 1.46–2.43 for production and 1.45–2.20 for exact matching. Corresponding coverage ranges are 41.7–62.0% and 39.8–63.9%. These are marginal sensitivity bounds. They do not test a paired difference. At concurrency one, typical error rises from 7.76× to 8.75× with the chip filter. The cap proxy brings this group to 1.38× but worsens gpt-oss across loads from 3.02× to 4.62×. H200 remains at 1.55× under exact filtering while MI300X moves from 2.03× to 1.86×. Device, host and runtime stack vary together.

For each held-out group, take the empirical 80th percentile of absolute log residuals in all other settings and centre a symmetric log band on the unchanged prediction. Holding out chip (also host here) gives 80.6% coverage, median log width 3.20 and score 4.74. Holding out Llama versus gpt-oss gives 80.6%, 3.72 and 4.82. Holding out serial versus concurrent gives 88.9%, 5.68 and 6.59. More hits can mean a worse score. Training residuals share machines. Two groups cannot support distribution-free 80% group calibration or reliable tail inference. Removing this publisher leaves zero external pairs.

## Ordering devices

Use disjoint energy ranges for direction and their centres for regret. Fourteen of 54 comparisons remain unresolved at equal intensity. The H200 wins 39 of the other 40, so always selecting it also gets 97.5%. Mean within-pair rank correlation gives +1 for correct and -1 for reversed. Split prediction ties evenly. Regret is excess GPU J/output, relative to the lower value for percentage regret.

| Equal intensity policy | Correct | Rank | Mean excess | Mean relative | Worst relative |
|---|---:|---:|---:|---:|---:|
| Random expectation, equal split or grid tie | 50% | 0 | .492 | 43.28% | 167.91% |
| Default midpoint or upper | 97.5% | .95 | .00038 | .043% | 1.73% |
| Exact midpoint | 60% | .20 | .386 | 57.60% | 335.82% |
| Exact upper | 85% | .70 | .132 | 17.21% | 292.23% |
| Measured oracle | 100% | 1 | 0 | 0 | 0 |

Apply the router's upper ranking and confidence_tie_set to synthetic device scores with GPU energy alone, PUE 1, equal precision and fixed grid intensity. Preserve load and power vetoes. This adapts the input boundary and does not replay commercial endpoints. Production estimates give five accepted choices in 54 (90.7% abstention), all five resolvable and correct with zero regret. Exact filtering and the cap proxy both abstain throughout. The paired H200 score has Brier loss .067 versus .220 for exact filtering on 40 directions. The outcome imbalance and dependence preclude a calibration claim.

**Synthetic carbon only.** Assign H200 and MI300X 200 and 100 g/kWh respectively. On 31 resolvable directions, lowest grid gets 26 right, lowest energy 5 and default upper carbon 27. Mean relative regrets are 11.31%, 45.40% and 4.48%. Default abstains throughout. Exact filtering accepts 15 of 54, six unresolved and just four correct among nine resolvable, with 38.95% mean and 117.91% worst relative regret. Reverse the intensities and all 52 resolvable directions favour H200. Default accepts all 54 including two unresolved. No measured emissions or provider performance follows from this exercise.

## What changed in Phase 3?

*These figures predate January 2027, when the default moved to InferenceX readings at 64 requests at once. Rerun now, the exact rule gives a factor of 1.40 and 18 of 24.*

The [earlier replay](Evidence%20depth.md) reproduces. On 24 Tsinghua settings the exact restriction replaces four AMD transfers (MI325X and MI355X) with modelled expert routing for gpt-oss-120b and Qwen3.5-397B-A17B. **No replacement H100 measurement caused the gain.** Restricting direct models alone reproduces it. Restricting other anchors alone changes nothing here. Deleting all other anchors moves ten cases to the legacy fallback. These masks test availability policies, not pure silicon effects.

| Retrospective rule | Factor | Coverage | Log width | Score |
|---|---:|---:|---:|---:|
| Default or bit-width filter | 1.693 | 15/24 | 1.826 | 2.686 |
| Exact | 1.436 | 17/24 | 1.609 | 2.328 |
| Hopper | 1.648 | 15/24 | 1.591 | 2.523 |
| Other NVIDIA | 1.571 | 21/24 | 2.709 | 2.867 |
| AMD | 1.587 | 19/24 | 2.256 | 2.674 |
| No other anchors | 1.549 | 12/24 | 1.210 | 3.161 |
| Analytical | 1.401 | 14/24 | 1.210 | 2.804 |

Fixing the server-ratio spread at its midpoint reduces default and exact coverage to 14 and 16 hits. The default and exact worst model factors are 4.15 and 3.66. Steady GPU energy and output lengths inferred from cycle totals need not cover identical tokens. This is retrospective, with no refit. Twelve namespaces preserve task pairs but all share a machine and publication. The 2,000-draw paired percentile range of -1.23 to zero measures model composition only. Its endpoint mass at zero and just two changed models give little evidence of transfer.

The earlier routing stress test reranks after narrowing, so it changes opponents. Shared IT paths retain an unshared load term, and collapsing unequal bands can change cancellation. A midpoint is no guarantee of a feasible placement. The frozen audit still abstains on 17/17. Extending the annual span to the 16 older global-only entries changes no leader. Keep that as a sensitivity check pending actual execution records.

## Reconstructing the six inlet measurements

We rechecked all 18 raw file hashes, channel sums and sample continuity against the [pinned meter and configuration links](Wall%20validation.md). Multiply mean inlet watts by power-window duration. LoadGen Offline rates use maximum latency. Server completion rates use (sample count minus one) and total tokens divided by final-query completion time. See the [4.0](https://github.com/mlcommons/inference/blob/486a629ea4d5c5150f452d0b0a196bf71fd2021e/loadgen/results.cc), [4.1 Llama](https://github.com/mlcommons/inference/blob/c60103b05acf9ea6432ef40857f21686299b5992/loadgen/results.cc) and [4.1 Mixtral](https://github.com/mlcommons/inference/blob/2ed9555be0c8beea97167bca46938d56aff19c1c/loadgen/results.cc) source. Recover Offline sample counts from rate times latency, Server counts from single-sample queries. Counts derived from rounded rates are approximate.

| System and mode | Meter s | Rate s | AC MJ | Requests approx. | Output millions approx. | Full window J/output |
|---|---:|---:|---:|---:|---:|---:|
| H100 Llama Offline | 723.43 | 723.43 | 4.260 | 43560 | 12.705 | .3353 |
| H100 Llama Server | 950.10 | 926.46 | 5.614 | 49152 | 14.349 | .3913 |
| H200 Llama Offline | 3116.74 | 3116.74 | 19.177 | 270336 | 78.735 | .2436 |
| H200 Llama Server | 2500.05 | 2477.49 | 15.701 | 196608 | 57.263 | .2742 |
| H200 Mixtral Offline | 2591.80 | 2591.80 | 15.952 | 870000 | 126.967 | .1256 |
| H200 Mixtral Server | 2423.79 | 2405.75 | 14.967 | 750000 | 109.454 | .1367 |

Charging the entire meter window to that work raises Server energy by 0.75–2.55%. The median factor falls from 3.848 to 3.830, still 0/6 inside. The historical mean-watts/rate calculation remains available. Capping board draw at the declared 450 or 500 W and supplying observed throughput leaves only 2.6–7.3% excess against that historical ratio. This requires target throughput. It cannot forecast service speed.

The [batch and prompt stress test](Wall%20validation.md) still overpredicts by at least 1.60×. Even with free prompts and unlimited batch, the compute floor exceeds the highest historical reading of each group by 41–71%. Idle uplift and PUE were off. The meter includes server components and excludes facility cooling. No matched GPU trace separates host losses from accelerator draw. The fixed effective compute cost is too high here. The logs cannot apportion that discrepancy among FP8 kernels, continuous batching, parallel layout, utilisation, actual length distributions or prefill/decode overlap. A universal correction would worsen underestimation on the [lightly used ORFEO server](Light%20load%20validation.md).

## How many independent measurements?

The JSON inventory links 15 local inputs to their uses. Across these files there are 18 source labels counting the five small-machine collections separately and merging two PowerTrace extracts. These labels mix publishers and projects. No defensible total of independent labs, machines or campaigns follows. Kestrel is external and the sealed ELF target remains unopened. Keep ML.ENERGY's 453 rows (450 setting keys, 22 checkpoints) and InferenceX's 79 mixed reference rows out of external confirmation. SweetSpot partly informed the small-model calculation. ORFEO contributes 645 metered hours from one server.

MLCommons has 35 distinct meter hashes, 21 secondary filings, five submitting organisations, seven submitter-round blocks, eight platform labels, six accelerator labels, six workload labels and 34 setting keys. All six MaxQ hashes recur, including two under different paths. The 18-run suite is nested. The 21 busy chat cases span six systems and four submitters. Omitting one submitter moves median factor between 3.48 and 3.93. Holding out submitter for residual calibration raises coverage from 1/21 to 17/21 while log width expands from 1.21 to 3.55. The comparison uses related TensorRT systems and cannot certify future coverage.

The new sweep adds one campaign, two devices, two model families, three checkpoints and 54 matched settings. No independent team replicates it. **Hold** GPU changes for worst-regime regressions, AC changes for missing paired meters, geography for missing execution receipts, hardware assignment for missing deployment evidence and routing for selective errors. The protocol needs at least six independent teams even for a unanimous two-sided sign test at 5%. A second team repeating one and 64 clients on both chips with simultaneous counters would test the largest observed discrepancy first.

## Reproduce

From the study revision, run the following. Only curl and the explicit download need network access. Use a fresh local directory. The archive digest is pinned in boards.py. No upstream code runs.

```sh
mkdir -p local/transfer
curl -fsSL https://codeload.github.com/alpharomercoma/MI300X-vs-H200/tar.gz/6077fdc7bfc215171c33435b7cd76ca4c5f2b236 -o local/transfer/boards.tgz
python3 scripts/validate_wall.py --check --logs local/transfer/wall --download
python3 scripts/no_network.py -- python3 -m studies.transfer.inventory
python3 scripts/no_network.py -- python3 -m studies.transfer.audit
python3 scripts/no_network.py -- python3 -m studies.transfer.timing local/transfer/wall
python3 scripts/no_network.py -- python3 -m studies.transfer.boards local/transfer/boards.tgz
python3 scripts/no_network.py -- python3 -m unittest tests.test_transfer_audit tests.test_evidence_depth
```

Metric tuples follow the first table after a leading count. Routing rows give scored choices, accuracy, average pair correlation, mean absolute and relative regret, then maximum relative and absolute regret. Unequal grid cases scale joules by intensity divided by 100. Multiply that excess by 100/3,600,000 for grams per output token.
