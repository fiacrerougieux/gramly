# Phase E production review

**Hold all experimental changes to default estimates and routing.** The strongest next test is to measure occupied device time and phase energy on the same requests as whole-server AC power. This would test the timing proxy, the proposed prefill split and the unexplained wall discrepancy together.

This review covers the Phase A–D experiments. Earlier corrections to closed-model size accounting, Gemini assumptions, reporting and grid labels have separate regression tests. They supply no independent evidence for a new physical coefficient. The [evidence audit](../../research/benchmarks/evidence-review.md) structurally checked 103 records. Independent verification of every citation remains open.

## Which candidates are ready?

| Candidate | Evidence and decision | Evidence needed to reconsider |
|---|---|---|
| Closed-model fallback | Retain the existing path. On open-weight proxies, hidden architecture scores 1.37× median error with GPU count and 2.44× without it. | Independent proprietary measurements with matched deployment information. |
| Server correction | Do not divide by 4.41. The 2.18× residual is defined by subtraction in log space. | Paired cap and batch interventions with recorded occupancy, accelerator draw and outlet power. |
| Hardware and precision | Retain current scaling. The dense fits worsen bias. Both pooled interactions together worsen each architecture subgroup median. | New publishers on unseen devices and matched precision pairs. |
| Dense prefill | Keep the energy-conserving reallocation experimental. A fixed total cannot establish attribution accuracy. | Separate prefill and decode measurements with cache state. |
| Embodied allocation | Test further. The batch-aware timing fit scores 1.189× against a decode proxy versus 2.178× for a conservative bound. | Measured occupied device seconds per completed request, including prefill and idle allocation. |
| Retry and escalation | Keep total cost divided by resolutions. No extra universal retry multiplier. The 90 cascades assume perfect verification. | Paired outcomes with actual retry context and verifier cost. |
| Compaction and reasoning | No automatic trigger. 1,267 of 2,710 eligible compactions repay their cost. Shorter reasoning assumes fixed quality. | Randomised task trials with actual cache misses, turn counts and resolutions. |
| Routing and portfolios | Retain the existing score and threshold. 17/17 high picks fall below 85% jointly under assumed dependence. | Paired endpoint measurements, out-of-sample calibration, price and latency constraints, and realised regret. |

## Physical promotion criteria

Deltas compare each fit with its own fixed control. Lower values favour the candidate except for coverage hits. Bias distance is the absolute distance of geometric predicted/measured bias from one. Worst uses the largest publisher median error. Regret is GPU J per output token on matched pairs. The dense control replays frozen v1. The pooled control is masking model B.

| Sample | Fit | Median error Δ | Bias distance Δ | Worst Δ | Hits Δ | Width Δ | GPU regret Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| dense | offset | -0.0028 | +0.0156 | -0.0141 | -1 | +0.025 | +0.00000 |
| dense | hardware | -0.0041 | +0.0141 | +0.0117 | -5 | -0.264 | +0.00000 |
| dense | precision | -0.0028 | +0.0152 | -0.0141 | -1 | +0.025 | +0.00000 |
| dense | both | -0.0042 | +0.0134 | +0.0117 | -4 | -0.264 | +0.00000 |
| pooled | hardware | -0.0010 | -0.0008 | -0.0063 | +1 | +0.035 | -0.00554 |
| pooled | precision | -0.0006 | -0.0012 | -0.0032 | +0 | -0.104 | +0.00000 |
| pooled | both | -0.0047 | -0.0010 | -0.0046 | -1 | -0.085 | -0.00554 |

**Coverage and width.** The dense combined fit narrows intervals while losing four hits. No independent acceptance margin for that trade-off was specified. The pooled control and candidates reuse the same four publishers. Small improvements cannot establish generalisation.

**Unseen hardware.** Withhold the device and publisher together. Device slopes cannot be identified with one device left. Adding the precision slope changes median error as follows.

- H100 moves from 1.1509× to 1.1573×.
- B200 moves from 1.1895× to 1.1956×.

**Routing and browser parity.** Matched GPU pairs do not establish endpoint decision quality. The joint simulator preserves midpoint expectations by construction. No candidate has both demonstrated routing non-regression and a parity-tested browser implementation. Existing calculator parity covers shipped paths only.

## Reproduction

Run each command through `python3 scripts/no_network.py -- python3 scripts/<name>.py --check`. Run `architecture_study`, `batch_study`, `task_study` and `routing_study` before `promotion_review`. The review refits the first two and reads the latter two exports. Use `--write` to regenerate the review and its comparison inventory.

See [architecture and wall](../../reports/Architecture%20masking.md), [batch scaling](../../reports/Batch%20scaling.md), [task efficiency](../../reports/Task%20efficiency.md) and [joint routing](../../reports/Joint%20routing.md).
