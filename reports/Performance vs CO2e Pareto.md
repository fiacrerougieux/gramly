# Performance vs. CO2e Pareto Frontier (SWE-bench Verified, $0 Study)

*Source snapshot `2026-12-07` from public MIT-licensed SWE-bench Verified (`mini-SWE-agent` bash-only) evaluation logs (`N = 500` deterministic stratified instances shared across all 15 models; API spend: `$0.00`).*

![SWE-bench Verified Performance vs Carbon Pareto Frontier](pareto_swe_bench.svg)

## Headline findings

1. **Carbon per solved task varies by `18.5x` across open-weight coding models** on the exact same hardware (`H200`, `US-MIDA-PJM` `415.0 g/kWh` lifecycle, PUE `1.2`): from **`12.86 gCO2e/solved`** (MiniMax M2.5 (high), `76%` sample / `75.8%` full-500) up to **`237.78 gCO2e/solved`** (Devstral 2 (123B), `54%` sample / `53.8%` full-500).
2. **Within the frontier open-weight cohort (`>= 70%` full-500 Verified), model choice alone creates a `6.3x` carbon gap:** MiniMax M2.5 (high) (`75.8%` full-500) emits **`12.86 g/solved`** versus **`80.93 g/solved`** for DeepSeek V3.2 (high) (`70.0%` full-500), with Kimi K2.5 (`13.87 g/solved`) and GLM 5 (`32.48 g/solved`) in between. Active parameter count (`10B` vs `37-40B`), prompt-cache hit rate, and reasoning-token verbosity drive the spread.
3. **The cheapest model is *not* the lowest-carbon model:** `DeepSeek V3.2 Reasoner` is the cheapest option in the entire 15-model suite (`\$0.047/solved`, sitting on the Cost Pareto frontier), yet emits **`8.1x` more CO2e per solved task** than `MiniMax M2.5 (high)` on standardized H200 (`104.2` vs `12.9 g/solved`, and **`28x` more** on actual logged providers) because it generates `52.1k` output tokens (`43.4k` reasoning) on a `671B/37B` model.
4. **Single-model Carbon Pareto frontier (`gCO2e/solved`, standardized H200):** `MiniMax M2.5` dominates all 9 other open models under literal logged telemetry. Under inferred prefix caching for APIs that omit `cached_tokens` (Mistral Devstral), the frontier widens to `MiniMax M2.5, Devstral 24B`.
5. **Grid siting (`7.2x`, US-PJM `415.0` vs Finland `57.5 g/kWh`) stacks multiplicatively with model choice:** running `MiniMax M2.5` on a clean European grid drops carbon to **`1.78 g/solved`**.
6. **Oracle 2-stage cascade upper bound (and verifier sensitivity):** Under an *oracle* hidden-test escalation gate (upper bound only), `MiniMax M2.5 -> GLM 5` reaches **`81%`** (`+8 pp` vs Stage 2 alone) at `21.49 g/solved` (`-33.8%` vs Stage 2). However, under a realistic imperfect verifier (`TPR=0.80, FPR=0.20`, excluding verifier inference energy), `MiniMax M2.5 -> GLM 5` drops to `78.3%` at `24.4 g/solved` — roughly matching `MiniMax M2.5` alone (`75.8%`) at ~2x its carbon. Deployable cascades therefore require a near-oracle verifier.

## 1. Open-weight Performance vs. Carbon table (turn-by-turn replay)

Every API turn in each trajectory is replayed individually through `token_carbon.estimate_it_energy()` at its true `(uncached_prompt, cached_prompt, output)` context length so quadratic attention, KV-cache decode scaling, and real prompt-cache hit rates are captured accurately. Closed models are excluded from CO2e estimation because their parameter counts and serving hardware are undisclosed.

| Model | Arch (Tot/Act) | Tier | Res% [95% CI] | p vs M2.5 | Mean Turns | Cache Hit% | Out+Reas (k) | Std H200 PJM g/solved [boot CI] | Clean FI g/solved | Top logged prov. (share; g/kWh) | Single-provider scenario g/solved | Usage coverage | Pareto (boot%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| MiniMax M2.5 (high) | 230B/10B MoE | T1 | **75.8%** [72.0–79.4] | ref | 60.4 | 94.7% | 11.6k (4.2k) | **12.86** [11.5–14.4] | 1.78 | Minimax (45%; 404) | 8.98 | 100.0% | **FRONTIER** (100%) |
| GLM 5 (high) | 744B/40B MoE | T2 | **72.8%** [68.8–76.6] | 0.086 | 76.0 | 87.6% | 13.9k (4.7k) | **32.48** [29.3–35.8] | 4.50 | Novita (40%; 404) | 36.75 | 99.8% | dominated (3%) |
| Kimi K2.5 (high) | 1000B/32B MoE | T2 | **70.8%** [66.8–74.8] | 0.001 | 49.4 | 90.7% | 9.4k (3.6k) | **13.87** [12.4–15.7] | 1.92 | Moonshot AI (30%; 497) | 14.12 | 96.5% | dominated (8%) |
| DeepSeek V3.2 (high) | 671B/37B MoE | T1 | **70.0%** [65.8–73.8] | <0.001 | 87.4 | 67.8% | 26.9k (15.9k) | **80.93** [73.8–89.1] | 11.21 | AtlasCloud (98%; 398) | 71.49 | 98.7% | dominated (0%) |
| Kimi K2 Thinking | 1000B/32B MoE | T2 | **63.4%** [59.0–67.6] | <0.001 | 46.8 | omitted* | 14.9k (0.0k) | **40.49** [35.1–46.9] | 5.61 | Moonshot AI (default, no records; 497) | 41.22 | 100.0% | dominated (0%) |
| MiniMax M2 | 230B/10B MoE | T1 | **61.0%** [56.6–65.4] | <0.001 | 74.1 | 0.0% | 37.1k (26.7k) | **84.37** [66.6–106.5] | 11.69 | Novita (25%; 404) | 39.09 | 100.0% | dominated (0%) |
| DeepSeek V3.2 Reasoner | 671B/37B MoE | T1 | **60.0%** [55.8–64.0] | <0.001 | 46.4 | 96.5% | 52.1k (43.4k) | **104.18** [94.5–115.9] | 14.43 | DeepSeek (default, no records; 525) | 250.01 | 100.0% | dominated (0%) |
| Devstral Small 2 (24B) | 24B dense | T4 | **56.4%** [52.0–60.8] | <0.001 | 86.9 | omitted* | 16.2k (0.0k) | **76.64** [61.7–95.5] | 10.62 | Mistral (default, no records; 398) | 83.13 | 100.0% | dominated (0%) |
| GLM 4.6 (T=1) | 355B/32B MoE | T3 | **55.4%** [51.0–59.8] | <0.001 | 49.3 | 83.5% | 8.7k (0.0k) | **15.45** [13.0–18.7] | 2.14 | Z.AI (default, no records; 497) | 15.72 | 100.0% | dominated (1%) |
| Devstral 2 (123B) | 123B dense | T4 | **53.8%** [49.6–58.2] | <0.001 | 75.1 | omitted* | 16.1k (0.0k) | **237.78** [199.2–283.1] | 32.95 | Mistral (default, no records; 398) | 257.93 | 100.0% | dominated (0%) |

**Single-provider scenario:** the provider of each turn was not retained, so every call of a model is charged to its most frequent logged provider (share of logged calls shown); runs with no provider records use the configured default. **Usage coverage** is turns with usage records over API calls the leaderboard logged; energy covers recorded turns only, so per-task figures are a lower bound where coverage is below 100%.

\* **Missing cache-telemetry sensitivity:** Three runs (`Devstral Small 2 (24B)`, `Devstral 2 (123B)`, and `Kimi K2 Thinking`) omitted `cached_tokens` in API usage logs, so the main table conservatively assumes `0%` prefix caching. Under standard multi-turn prefix caching (`min(prev_ctx, cur_prompt)`), their standardized US-PJM footprints fall sharply: **`Devstral Small 2 (24B)` drops from `76.64` to `10.54 g/solved`** (joining `MiniMax M2.5` on the lower-accuracy end of the Pareto frontier), **`Devstral 2 (123B)` drops from `237.78` to `33.46 g/solved`**, and **`Kimi K2 Thinking` drops from `40.49` to `19.49 g/solved`**. Similarly, `MiniMax M2` logged `0.0%` cache hits (`84.37 g/solved`) vs `MiniMax M2.5`'s `94.7%` (`12.86 g/solved`) on the same `230B/10B` architecture — note that this coincides with a harness upgrade from `mini-SWE-agent v1.17.0` to `v2.0.0`, illustrating how strongly prompt-cache behaviour, harness design, and reasoning brevity govern agent carbon.

## 2. Carbon Pareto vs. Cost Pareto (including closed frontier anchors)

Does picking the cheapest model give you the lowest-carbon model, and how do open-weight models compare to closed frontier models on the exact same `mini-SWE-agent` harness?

| Model | Type | Sample Res% (500-inst) | Mean Turns | Cache Hit% | Out+Reas (k tok) | Mean Cost/task | Cost/solved | Cost Pareto ($/attempted task) | Std H200 PJM g/solved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Claude 4.5 Opus (high) | Closed | **77%** (76.8%) | 32.9 | 95.0% | 9.6k (2.4k) | \$0.754 | \$0.982 | **FRONTIER** | *undisclosed* |
| MiniMax M2.5 (high) | Open | **76%** (75.8%) | 60.4 | 94.7% | 11.6k (4.2k) | \$0.073 | \$0.097 | **FRONTIER** | 12.86 g |
| Gemini 3 Flash (high) | Closed | **76%** (75.8%) | 56.1 | 72.4% | 20.1k (15.1k) | \$0.356 | \$0.470 | dominated | *undisclosed* |
| GLM 5 (high) | Open | **73%** (72.8%) | 76.0 | 87.6% | 13.9k (4.7k) | \$0.534 | \$0.734 | dominated | 32.48 g |
| GPT 5.2 (high) | Closed | **73%** (72.8%) | 35.0 | 83.0% | 13.4k (9.7k) | \$0.474 | \$0.650 | dominated | *undisclosed* |
| Claude 4.5 Sonnet (high) | Closed | **71%** (71.4%) | 48.3 | 96.6% | 14.7k (3.0k) | \$0.658 | \$0.921 | dominated | *undisclosed* |
| Kimi K2.5 (high) | Open | **71%** (70.8%) | 49.4 | 90.7% | 9.4k (3.6k) | \$0.147 | \$0.207 | dominated | 13.87 g |
| DeepSeek V3.2 (high) | Open | **70%** (70.0%) | 87.4 | 67.8% | 26.9k (15.9k) | \$0.448 | \$0.640 | dominated | 80.93 g |
| Kimi K2 Thinking | Open | **63%** (63.4%) | 46.8 | omitted* | 14.9k (0.0k) | \$0.438 | \$0.691 | dominated | 40.49 g |
| MiniMax M2 | Open | **61%** (61.0%) | 74.1 | 0.0% | 37.1k (26.7k) | \$0.428 | \$0.702 | dominated | 84.37 g |
| DeepSeek V3.2 Reasoner | Open | **60%** (60.0%) | 46.4 | 96.5% | 52.1k (43.4k) | \$0.028 | \$0.047 | **FRONTIER** | 104.18 g |
| Devstral Small 2 (24B) | Open | **56%** (56.4%) | 86.9 | omitted* | 16.2k (0.0k) | \$0.238 | \$0.422 | dominated | 76.64 g |
| GPT 5 mini | Closed | **56%** (56.2%) | 20.1 | 45.6% | 4.2k (1.7k) | \$0.047 | \$0.084 | dominated | *undisclosed* |
| GLM 4.6 (T=1) | Open | **55%** (55.4%) | 49.3 | 83.5% | 8.7k (0.0k) | \$0.097 | \$0.174 | dominated | 15.45 g |
| Devstral 2 (123B) | Open | **54%** (53.8%) | 75.1 | omitted* | 16.1k (0.0k) | \$0.676 | \$1.256 | dominated | 237.78 g |

† *At least one task's cost came from a price proxy (published Dec-2025 API rates) because the run logged no cost; unmarked rows use the leaderboard or trajectory cost for every task.*

- **Open-weight Cost Pareto frontier (`$/attempted task`):** `MiniMax M2.5, DS-V3.2 Reas.`
- **All-model Cost Pareto frontier (`$/attempted task`):** `MiniMax M2.5, DS-V3.2 Reas., Claude 4.5 Opus`
- **All-model Cost Pareto frontier (`$/solved task`, as plotted on the site):** `MiniMax M2.5, DS-V3.2 Reas., Claude 4.5 Opus`
- **Open-weight Carbon Pareto frontier (`gCO2e/task`, actual logged providers):** `MiniMax M2.5`

## 3. Oracle 2-stage escalation upper bounds & noisy-verifier sensitivity (same 500 instances)

Because every model was evaluated on the **exact same 500 SWE-bench Verified repositories**, we can compute the **oracle upper bound** of 2-stage escalation (escalating on SWE-bench's hidden `FAIL_TO_PASS` `resolved` flag, which a real agent does not observe) alongside an **imperfect-verifier sensitivity check** (`TPR = 0.80` accepting passing patches, `FPR = 0.20` falsely accepting failing patches, before charging verifier inference energy). Values use standardized H200 US-PJM.

| Cascade (Stage 1 -> Stage 2) | Oracle Esc% | Oracle Res% | Oracle g/solved | Delta g/solved vs S2 | Noisy Verifier Res% (TPR 0.8 / FPR 0.2) | Noisy Verifier g/solved | Oracle Cost/solved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MiniMax M2.5 -> GLM 5 | 24% | **81%** | **21.49 g** | -33.8% | 78.3% | 24.35 g | \$0.312 |
| Devstral 24B -> MiniMax M2.5 | 44% | **80%** | **60.65 g** | +371.7% | 74.7% | 64.94 g | \$0.349 |
| MiniMax M2.5 -> DeepSeek V3.2 | 24% | **80%** | **33.07 g** | -59.1% | 77.0% | 40.32 g | \$0.255 |
| DS-V3.2 Reas. -> MiniMax M2.5 | 40% | **80%** | **85.42 g** | +564.4% | 74.9% | 90.43 g | \$0.087 |
| MiniMax M2.5 -> Kimi K2.5 | 24% | **79%** | **16.43 g** | +18.5% | 76.7% | 17.80 g | \$0.155 |
| Kimi K2.5 -> MiniMax M2.5 | 29% | **79%** | **17.75 g** | +38.1% | 76.7% | 18.63 g | \$0.225 |
| GLM 4.6 -> MiniMax M2.5 | 45% | **78%** | **18.25 g** | +42.0% | 73.3% | 19.05 g | \$0.178 |
| Devstral 24B -> GLM 5 | 44% | **78%** | **71.77 g** | +121.0% | 72.6% | 76.55 g | \$0.685 |
| Devstral 24B -> DeepSeek V3.2 | 44% | **76%** | **97.58 g** | +20.6% | 70.6% | 103.17 g | \$0.630 |

## 4. Single-stream agent sensitivity (dedicated server vs. batched cloud API)

The main tables above model **shared, batched cloud API serving** (`serving_regime='single_node'`, `B = 64`), where each sequential agent turn shares GPU/host capacity with concurrent API users and local client/sandbox CPU energy is outside the provider boundary. By contrast, profiling of dedicated single-stream LLM agents on Blackwell hardware (Luo et al., `arXiv:2609.29707`) shows that GPU-only telemetry misses `41–45%` of total system energy across reasoning and agentic workloads (higher during subprocess tool-wait gaps), and sequential unbatched agent runs can consume up to `~63x` more system energy per output token than saturated batched serving.

Replaying the exact same `N = 500` SWE-bench trajectories under `serving_regime='agentic_single_stream'` (`B = 1` unbatched inference plus `1.50x` unamortized host CPU/DRAM and tool-wait idle uplift, band `1.21–2.14x` over batched `IT/GPU = 1.599`) raises standardized H200 US-PJM footprints by **`1.8x–9.8x`** depending on how weight-read vs. prefill/KV-dominated each model's trajectory is:

| Model | Arch (Tot/Act) | Batched API (`B=64`) g/solved | Single-Stream Agent (`B=1` + host/idle) g/solved [band] | Agentic / Batched | Single-Stream Pareto |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MiniMax M2.5 (high) | 230B/10B MoE | 12.86 g | **65.9 g** [13.1–250.1] | 5.1x | **FRONTIER** |
| GLM 5 (high) | 744B/40B MoE | 32.48 g | **230.0 g** [99.8–788.3] | 7.1x | dominated |
| Kimi K2.5 (high) | 1000B/32B MoE | 13.87 g | **130.9 g** [56.4–384.6] | 9.4x | dominated |
| DeepSeek V3.2 (high) | 671B/37B MoE | 80.93 g | **495.5 g** [214.8–1185.5] | 6.1x | dominated |
| Kimi K2 Thinking | 1000B/32B MoE | 40.49 g | **253.0 g** [108.9–743.5] | 6.2x | dominated |
| MiniMax M2 | 230B/10B MoE | 84.37 g | **305.4 g** [60.5–1159.2] | 3.6x | dominated |
| DeepSeek V3.2 Reasoner | 671B/37B MoE | 104.18 g | **1017.2 g** [440.9–2433.7] | 9.8x | dominated |
| Devstral Small 2 (24B) | 24B dense | 76.64 g | **138.3 g** [80.7–246.1] | 1.8x | dominated |
| GLM 4.6 (T=1) | 355B/32B MoE | 15.45 g | **106.7 g** [58.6–199.4] | 6.9x | dominated |
| Devstral 2 (123B) | 123B dense | 237.78 g | **513.4 g** [288.7–904.9] | 2.2x | dominated |

- **Single-stream Carbon Pareto frontier (`gCO2e/solved`):** `MiniMax M2.5` (vs. batched cloud API frontier `MiniMax M2.5`).
- **Scope boundary reminder:** Even `agentic_single_stream` covers the inference server only (GPU + unamortized server CPU/DRAM + tool-wait idle); the separate client laptop or CI container running `pytest` / git sandboxes is excluded.

## 5. Methodological notes & caveats

- **Zero API spend, 100% public data:** All trajectories come from the MIT-licensed `SWE-bench/swe-bench.github.io` leaderboard and public `s3://swe-bench-submissions/bash-only/` bucket. The compact gzipped turn-level dataset is cached in [swebench_pareto_sample.json.gz](../data/swebench_pareto_sample.json.gz) so this report reproduces offline.
- **SWE-bench Verified contamination & test-suite caveats:** OpenAI discontinued reporting SWE-bench Verified in Feb 2026 after auditing specification/test flaws and training contamination, and UTBoost documented false passes concentrated in `django` and `sympy`. Memorised fixes use fewer turns and tokens, which can bias contaminated models favourably on both axes.
- **Paired bootstrap CIs & single-run variance:** Table 1 reports 95% paired task-bootstrap CIs (`2,000` resamples over `N = 500` shared tasks), probabilistic Pareto frontier membership (`boot%`), and exact two-sided McNemar p-values vs `MiniMax M2.5`. Each model has only one evaluation run, so agent run-to-run token variance is unmeasured. Only API inference energy is counted (container sandbox CPU, tool-wait idle time, and verifier energy are excluded).
- **Harness & cache-telemetry confounds:** `MiniMax M2` (`0.0%` cache) ran on `mini-SWE-agent v1.17.0` while `MiniMax M2.5` (`94.7%` cache) ran on `v2.0.0`, and three runs omitted `cached_tokens` altogether.
- **DeepSeek V3.2 sparse attention caveat:** DeepSeek V3.2 shares V3/R1's `671B/37B` parameter count but adds DeepSeek Sparse Attention (DSA), which reduces long-context attention FLOPs below the standard V3/R1 `L_star` curve used here; its true long-context prefill energy may be somewhat lower than reported.
- **Why closed models have no CO2e column:** Without published active/total parameter counts, serving hardware, or region disclosure, attributing gCO2e to Claude, GPT, or Gemini would rely on unverified rumours. Reporting their exact token usage and cost alongside `*undisclosed*` carbon highlights the disclosure gap directly.
- **Oracle cascade gate:** Section 3's oracle columns gate on SWE-bench's hidden `resolved` flag and represent a theoretical upper bound (and `Devstral 24B -> MiniMax M2.5` is a post-hoc union across pairs). As the `TPR 0.8 / FPR 0.2` columns show, a moderately noisy verifier erases the accuracy/carbon advantage over running `MiniMax M2.5` alone.
