# Research methods and decisions

1. **Pose a question.** Identify the estimand, unit, population, baseline, expected improvement and what would disprove it.
2. **Develop on an experimental branch.** Record input versions and licences, hashes, environment, seed and a reproduction command. Keep experimental code out of runtime imports.
3. **Freeze the protocol.** Commit the design, inclusion rules, grouping, model coefficients, comparator, metrics and decision thresholds before examining validation outcomes. Record deviations and label retrospective work.
4. **Validate independently.** Separate development, calibration and sealed test systems. Group related runs before splitting. Disclose calibration anchors, shared machines and prior inspection. Once results inform tuning, use fresh validation data.
5. **Publish the finding.** Merge reproducible positive, negative and inconclusive studies into main. Include denominators, exclusions, uncertainty, sensitivity checks, code and permitted data or external retrieval instructions. Document corrections against a commit.
6. **Review production eligibility separately.** Require the applicable frozen targets, comparison with simpler baselines and independent replication. Review subgroup failures, uncertainty, runtime assumptions and regression tests. Record the decision and rationale in a separate change. Passing the scorecard alone cannot promote a model.

## Measurement contract

Report generated tokens/s and energy per generated token over stated windows. For a delivered-task metric specify successful outputs and include idle time, retries and failures in the numerator. Report zero-success windows without a ratio.

GPU telemetry covers boards. CPU plus GPU omits other components. Server AC sums independent input feeds. Facility electricity includes cooling and other overheads. PUE relates total facility electricity to IT electricity over a matched period. Grid imports also depend on local supply and storage. Never sum overlapping boundaries or treat a scenario multiplier as a meter. Report emissions factors and embodied impacts separately.

For positive forecast and observation pairs let r = forecast / observation. Typical error is exp(mean(abs(log r))). Bias is exp(mean(log r)), with values below one indicating underprediction. Weight each scored run equally here. Show related groups separately and avoid interpreting repeated windows as independent replications.
