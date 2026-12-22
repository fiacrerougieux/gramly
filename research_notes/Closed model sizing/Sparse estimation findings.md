# Sparse inference energy estimates, Phases G to K

*Consolidated: 22 December 2026*

**Keep Gramly's current fallback when expert routing is unknown.** The best
continuous candidate reduced median error by 17.0% on chat and 36.1% on
GPQA. Its apparent accuracy depended on which model publishers appeared in
the benchmark. The same problem affected its uncertainty intervals. Leave
production estimates and uncertainty descriptions unchanged.

## What the benchmark measures

We used 250 measured sparse open-model runs from [ML.ENERGY v3](https://huggingface.co/datasets/ml-energy/benchmark-v3),
125 per workload, on H100 and B200 GPUs. We hid routing information to
simulate one gap in proprietary model disclosures. Total and active
parameter counts, precision and GPU family were available. Real API users
may lack even those inputs. The runs repeat checkpoints and configurations.

The outcome is GPU joules per output token. An error of 1.5× means the
larger of predicted and measured energy is 1.5 times the smaller, at the
median. Bias is the geometric mean of predicted divided by measured energy.
Values below one indicate underprediction. These scores establish neither
closed API accuracy nor whole-server energy or carbon accuracy.

| Estimator | Chat error | GPQA error | Chat bias | GPQA bias |
|---|---:|---:|---:|---:|
| Current fallback | 1.720× | 2.212× | 0.616× | 0.587× |
| 8 of 256 experts | 1.429× | 1.470× | 1.016× | 1.047× |
| 8 of 512 experts | 1.417× | 1.483× | 0.802× | 0.884× |
| Continuous, 75% shared | 1.428× | 1.413× | 0.932× | 0.947× |
| Geometric blend of fallback and continuous | 1.459× | 1.658× | 0.757× | 0.746× |

## Why the improvements did not justify a rollout

1. [Phase G](Closed%20model%20production%20decision.md) tested fixed expert
   counts. The 256-expert assumption lost accuracy on Llama 4 Maverick.
   The 512-expert assumption underpredicted both workloads. Both retained
   discontinuities.
2. [Phase H](Continuous%20sparse%20routing.md) assumed a fixed share of
   active weights is common to all tokens. The 75% case covered all 360
   scenarios and passed all 36 continuity probes. These probes cover sparse
   energy within the tested boundaries. The 75% choice was retrospective.
   Removing Qwen cut the chat improvement from 17.0% to 3.0%, below the
   10% target.
3. [Phase I](Hardware%20transfer.md) fitted separate GPU corrections while
   withholding each publisher. Only Qwen chat met both the 10% improvement
   and 0.90 to 1.10 bias targets. Two consistent dense A100 controls implied
   a multiplier of 0.927 to 1.002. The continuous predictor needed at most
   0.561 to reach any of three sparse A100 ranges. Including three controls
   with conflicting arrival counts did not close the gap. The sparse traces
   repeat one Qwen checkpoint, and timing and completed counts remain
   uncertain. They cannot establish a general hardware correction.
4. [Phase J](Sparse%20input%20ablation.md) supplied known expert counts,
   context profiles and recorded mean output length and batch occupancy.
   Median errors were 1.418× on chat and 1.380× on GPQA. Substituting
   average occupancy for the sequence cap changed either median by less
   than 0.004×. This measures one estimator's sensitivity. It leaves the
   achievable accuracy of other methods open.

## Why a 93.6% coverage result was insufficient

[Phase K](Sparse%20interval%20decision.md) fitted a symmetric 90% interval
on two publishers per workload and scored it on the third. Only the
interval fit excluded the test publisher. The predictors had already
been evaluated on this benchmark.

| Predictor | Covered runs | Run coverage | Mean across six publisher-workload groups | Median upper/lower ratio |
|---|---:|---:|---:|---:|
| Current fallback | 204/250 | 81.6% | 88.3% | 22.15× |
| Continuous, 75% shared | 234/250 | 93.6% | 78.6% | 6.73× |
| Geometric blend | 214/250 | 85.6% | 85.7% | 10.19× |

The continuous intervals covered all 65 OpenAI GPQA runs and just one of
five DeepSeek GPQA runs. The larger group dominates the pooled percentage.
Five observations are too few to estimate DeepSeek coverage precisely,
but the evidence cannot support a 90% guarantee for an unseen publisher.
The fallback also has substantial errors. Retaining it avoids introducing
an unverified replacement.

## When to revisit the decision

Stop tuning on these 250 runs. Reopen the comparison when independent
measurements span unseen sparse publishers with matched GPUs and tensor
parallel configurations. Record synchronized GPU energy, completed output
tokens, actual batch occupancy, precision and cache use. Freeze the point
predictors and interval rules before scoring. Report both pooled and
publisher-level results, including interval widths.

## Reproduce the evidence

From the repository root, verify the five studies against the saved inputs.

```sh
for study in closed_promotion continuous_routing hardware_transfer sparse_decision
do
    python3 scripts/no_network.py -- python3 "scripts/$study.py" --check || exit 1
done
```

The final script checks both J and K. The JSON and CSV results for each
phase and the derived A100 evidence are in
`research_notes/Closed model sizing/`. The Phase H and I reports describe
how to rebuild the trace summaries from public display bundles.
