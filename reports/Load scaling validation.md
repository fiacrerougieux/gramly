# Does Gramly predict how load changes energy per token?

**The test failed.** On 5 new sweeps without speculative drafting, the predicted fall in energy per token was off by **1.82 times** on average. The pass mark was 1.5. Ignoring load would be off by 4.9 times.

The rule was committed before these sweeps were scored. It is at the top of `scripts/validate_load_scaling.py`.

| Group | Sweeps | Machines | Typical error | If load is ignored |
|---|---:|---:|---:|---:|
| **New, no drafting (the test)** | 5 | 2 | 1.82× | 4.9× |
| New, drafting on or unclear | 17 | 4 | 3.32× | 2.7× |
| Already seen when the claim was made | 4 | 2 | 1.10× | 11.7× |

Typical error is averaged within each machine and then across machines.

## By machine

| Machine | Sweeps | Measured fall | Predicted fall | Predicted ÷ measured |
|---|---:|---|---|---|
| PC with RTX 5090 | 2 | 11.3 to 13.0 | 13.2 | 1.0 to 1.2 |
| 1x GB10 (DGX Spark / MSI EdgeXpert) | 2 | 11.2 | 12.5 | 1.1 |
| DGX Spark (GB10) 128 GB | 7 | 5.2 to 7.1 | 7.2 to 13.3 | 1.2 to 2.1 |
| Mac Studio M5 Ultra 256 GB | 2 | 2.4 to 3.4 | 3.6 to 9.2 | 1.5 to 2.7 |
| Mac Studio M5 Ultra 512 GB | 3 | 4.1 to 4.4 | 8.4 to 12.8 | 1.9 to 3.1 |
| Mac mini M5 Pro 64 GB | 9 | 2.5 to 3.6 | 7.2 to 13.3 | 2.4 to 5.3 |
| Mac mini M6 32 GB | 1 | 1.0 | 9.5 | 9.2 |

## What this means

- Gramly overstates the fall on 26 of 26 sweeps.
- Errors are smallest on NVIDIA machines and largest on Macs. This split was noticed after scoring, so treat it as a lead and not a finding.
- On the Mac mini M6 32 GB secondary sweep, energy per token falls from 0.41 J/token at 1 user to 0.27 at 4 users, then rebounds to 0.51 at 16 users (the data do not establish the cause). Leaving out that sweep lowers secondary typical error from 3.32× to 2.37×; we keep it in the table.
- The earlier close match (1.10×) holds on the 4 sweeps that suggested it. It does not carry over to new machines and engines.
- Do not use Gramly's batch setting to compare load levels on Apple hardware.
- Nothing here tests data-centre servers. For those see the [light load report](Light%20load%20validation.md).

## Every sweep

| Group | Machine | Model | Engine | Drafter | Workload | Input tokens | Users | Measured fall | Predicted fall | Ratio |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| primary | DGX Spark (GB10) 128 GB | Qwen4-35B-A3B | inferd 0.7.8 | none | quick64 / exact | 16384 | 1 to 16 | 6.13× | 7.25× | 1.18 |
| primary | DGX Spark (GB10) 128 GB | Qwen4-35B-A3B | inferd 0.7.8 | none | quick64 / fast | 16384 | 1 to 16 | 5.17× | 7.25× | 1.40 |
| primary | Mac Studio M5 Ultra 512 GB | NemoChonk-Nano 95B-A7B | inferd 0.8.0 | none | quick64 / exact (fast = exact for this model) | 4096 | 1 to 32 | 4.42× | 12.70× | 2.87 |
| primary | Mac Studio M5 Ultra 512 GB | NemoChonk-Nano 95B-A7B | inferd 0.8.0 line (development build 3c8651a) | none | quick64 / exact (fast = exact for this model) | 4096 | 1 to 32 | 4.13× | 12.78× | 3.10 |
| primary | Mac Studio M5 Ultra 512 GB | NemoChonk-Nano 95B-A7B | inferd 0.8.0 line (development build 3c8651a) | none | quick64 / exact (fast = exact for this model) | 16384 | 1 to 32 | 4.32× | 8.39× | 1.94 |
| secondary | DGX Spark (GB10) 128 GB | Qwen4-35B-A3B | inferd 0.7.1 | built-in MTP head (3 drafts) | agent-test sweep / fast | 4096 | 1 to 32 | 6.47× | 13.29× | 2.05 |
| secondary | DGX Spark (GB10) 128 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 / fast | 4096 | 1 to 32 | 7.12× | 13.29× | 1.87 |
| secondary | DGX Spark (GB10) 128 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 / fast | 4096 | 1 to 32 | 6.28× | 13.29× | 2.12 |
| secondary | DGX Spark (GB10) 128 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 / exact | 4096 | 1 to 16 | 5.41× | 9.49× | 1.75 |
| secondary | DGX Spark (GB10) 128 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 / fast | 4096 | 1 to 32 | 7.03× | 13.29× | 1.89 |
| secondary | Mac Studio M5 Ultra 256 GB | Qwen3.6-35B-A3B | inferd 0.5.5 | DFlash2 (incoai/Qwen3.6-35B-A3B-DFlash2) | quick64 / fast | 16384 | 1 to 32 | 3.36× | 9.18× | 2.73 |
| secondary | Mac Studio M5 Ultra 256 GB | Qwen3.8-27B | inferd 0.5.5 | DFlash2 (incoai/Qwen3.8-27B-DFlash2) | quick64 / exact | 16384 | 1 to 32 | 2.36× | 3.61× | 1.53 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.8.0 line (development build cf32a6d) | RadixArk/Qwen4-35B-A3B-Dflash2 (DFlash2), chosen by run.sh's per-machine table | quick64 / exact | 4096 | 1 to 16 | 2.46× | 9.49× | 3.86 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.8.0 line (development build cf32a6d) | RadixArk/Qwen4-35B-A3B-Dflash2 (DFlash2), chosen by run.sh's per-machine table | quick64 / fast | 4096 | 1 to 16 | 2.55× | 9.49× | 3.73 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.7.6 | release default | quick64 (same-session comparison run) / exact | 4096 | 1 to 32 | 2.51× | 13.29× | 5.30 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.7.6 | RadixArk/Qwen4-35B-A3B-Dflash2 (opt-in) | quick64 (same-session comparison run) / exact | 4096 | 1 to 16 | 3.60× | 9.49× | 2.63 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.7.6 | release default | quick64 (same-session comparison run) / fast | 4096 | 1 to 32 | 2.92× | 13.29× | 4.55 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 (same-session comparison run) / exact | 4096 | 1 to 16 | 3.11× | 9.49× | 3.05 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 (same-session comparison run) / exact | 16384 | 1 to 16 | 2.99× | 7.25× | 2.43 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 (same-session comparison run) / fast | 4096 | 1 to 16 | 3.24× | 9.49× | 2.93 |
| secondary | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 (same-session comparison run) / fast | 16384 | 1 to 16 | 2.69× | 7.25× | 2.69 |
| secondary | Mac mini M6 32 GB | Qwen4-35B-A3B | inferd 0.7.8 | release default | quick64 (same-session comparison run) / fast | 4096 | 1 to 16 | 1.03× | 9.49× | 9.20 |
| seen | 1x GB10 (DGX Spark / MSI EdgeXpert) | qwen3.8-27b | vLLM nightly | MTP | steady_code | 256 | 1 to 32 | 11.21× | 12.52× | 1.12 |
| seen | 1x GB10 (DGX Spark / MSI EdgeXpert) | qwen3.8-27b | vLLM nightly | MTP | steady_prose | 256 | 1 to 32 | 11.19× | 12.52× | 1.12 |
| seen | PC with RTX 5090 | Qwen3.8-27B | vLLM | not stated | T2 Short answer (GSM8K) | n/a | 1 to 32 | 12.98× | 13.15× | 1.01 |
| seen | PC with RTX 5090 | Qwen3.8-27B | vLLM | not stated | T4 Long solution (MATH-500 level 5) | n/a | 1 to 32 | 11.34× | 13.15× | 1.16 |

## Limits

- The test has only 5 sweeps on 2 machines. All come from one project, whose authors make the engine.
- Users are not the same as active batch. The estimator is given the user count.
- No small machine has a profile, so the H100 one is used. The test covers the shape of the curve, not its level.
- Smart plugs were not checked against a reference meter.
- Sweeps are skipped when the model's size is not in its published name. 4 projects have comparable rows and 3 have eligible sweeps.
- A larger set from another project shaped the original claim. It has no licence, so it is not included or reproduced.

Data: [small-machine power table](../data/small_machine_power.json). No estimator coefficient was changed.
