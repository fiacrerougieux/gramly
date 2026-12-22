# Repository audit of `8ce09f0` and `de0a1c2`

The most consequential failures change which endpoint wins, how much carbon the site reports, and whether a savings claim can be verified. All 112 tests pass at this revision. The generated browser constants also pass their sync check.

I ran the tests and regenerated the Pareto, validation, and router baseline reports in a temporary checkout. I exercised the Python entry points with controlled grid responses and executed the calculator's own JavaScript in Node. Findings 1–60 and their line numbers refer to `8ce09f0`. The branch advanced during the review. Findings 61–64 cover the follow-up at `de0a1c2`, where all 115 tests and the constants check passed. No paid inference was required.

## High impact

1. **One extra input token cuts estimated energy by 46%.** With Kimi K2.5 on B200, native precision, 1,000 output tokens and 30 seconds, 3,999 uncached input tokens cost 2.268 Wh. At 4,000 they cost 1.231 Wh. The estimator jumps between two independently normalized benchmark curves. A user can apparently save energy by padding a prompt. Interpolate or calibrate the two transfers through the crossover. `token_carbon.py:1412`

2. **The multi-model router selects endpoints that fail an explicit latency limit.** With a 500 ms limit, equal quality scores of 0.8 and identical grids, I got a 5,000 ms Llama 8B route ahead of a 100 ms Llama 405B route. Each model gets its own minimum-violation fallback, then the final ranking checks only the quality floor. Apply feasibility across all model–endpoint pairs before admitting any fallback. `router.py:1142`, `router.py:1179`

3. **The browser can recommend the higher-carbon option with 85% confidence.** At 1,500 uncached input tokens, 500 output tokens, 10 tokens/s and single-stream serving, Llama 3.3 70B on Azure Sweden shows 1,248 mg against 1,092 mg for Llama 3.1 8B on Tenstorrent. The comparison assigns Azure an 85.18% probability of winning and describes it as “−14% lower.” The probability uses operational emissions while the displayed verdict uses totals including embodied emissions. Use the same quantity in both calculations. `docs/calculator.html:1188`, `docs/calculator.html:1220`

4. **Three different results are published or produced for the same workload.** For MiniMax M2.5 on H200/PJM, the site says 13.05 g per solved task, the checked-in report says 9.25, and the 500-task replay produces 9.98. For MiniMax → GLM 5, the corresponding values are 23.14, 15.61 and 15.95. Generate the plot data, text, and report from one versioned result and compare them in CI. `docs/calculator.html:1252`, `docs/calculator.html:1269`, `reports/Performance vs CO2e Pareto.md:9`

5. **The quality floor borrows scores from different models.** GLM 4.5 gets GLM 4.6's 55.4%, Mistral Small 3.1 gets Devstral Small 2's 56.4%, and DeepSeek R1 gets V3.2's 70.0%. These values decide eligibility and divide the reported grams per solved task. Even an exact energy estimate cannot justify a quality guarantee for a different checkpoint. Store model-specific evidence or mark the quality unknown. `advisor.py:69`, `advisor.py:101`, `router.py:1153`

6. **Settlement presents a recommendation as a realised energy saving.** A command that only ranks endpoints can append a ledger record. Settlement holds its predicted Wh fixed and refreshes the grid intensity. There is no dispatched request ID, serving receipt, observed token usage, success flag, or measured energy. A run with zero inference calls can produce a “directly verifiable energy cut.” Label this as a replay of forecast savings and require execution evidence for realised claims. `router.py:1333`, `router.py:1422`, `router.py:1495`, `router.py:1615`

7. **Settlement manufactures forecast drift with identical grid inputs.** For OpenAI, the two Azure aliases both resolve to PJM and the third candidate is ERCOT. Dispatch deduplicates them and gives 435.8625 g/kWh. The saved list contains PJM twice, so offline settlement returns 415.0 from exactly the same annual data. Persist unique zones or their explicit weights. `router.py:250`, `router.py:389`, `router.py:1283`, `router.py:1396`

8. **Unknown energy settles as zero emissions.** An unlisted model can be ranked on grid alone, then logged with `energy_wh_mid=None`. Both ledger paths convert that to 0.0. Settlement emits numerical carbon totals for a request whose energy it could never estimate. Reject the record for carbon settlement or propagate an unavailable value. `router.py:1342`, `router.py:1422`

9. **The advisor drops an entire saving from its combined total.** A twelve-turn session on Llama 3.1 8B with 100–210 input tokens, 100 output tokens per turn and a quality floor of 1 produced a 27.7% physical saving from tail trimming and a combined physical saving of **0.0%**. The combined loop re-scores every trimmed call. The browser repeats the omission. Carry the omitted call IDs through the combined calculation. `advisor.py:972`, `advisor.py:1062`, `docs/calculator.html:1665`, `docs/calculator.html:1670`

10. **Untagged traffic acquires fictional shared prefixes and cache savings.** The CLI groups same-model requests submitted within ten minutes, then equates the shorter prompt length with their shared prefix. Two unrelated 2,000-token prompts can generate a claim of 1,800 missed cacheable tokens. The browser groups *all* records without session IDs into one session, across models and dates, in file order. Require evidence of session, model and prefix identity, or report only a hypothetical scenario. `advisor.py:625`, `advisor.py:873`, `docs/calculator.html:1612`, `docs/calculator.html:1657`

11. **Missing provider information resolves to a specific clean facility.** The browser maps a blank provider to Azure Sweden, plain “Google” to Vertex Europe, plain “Amazon Bedrock” to Ireland, and “Novita” to Chutes. Those substitutions alter grid, PUE, and hardware together. The built-in demo includes Novita. Use the provider-wide mapping for ambiguous names and an explicit unknown-provider prior. `docs/calculator.html:741`, `docs/calculator.html:1551`, `docs/calculator.html:1587`

12. **The browser loses token counts from valid chat responses.** Its advisor ignores `usage.prompt_tokens`, `usage.completion_tokens` and their details. It also omits the flat `completion_tokens` spelling. A catalog model can count as a scored call with zero output or zero total workload. Share normalization fixtures with Python and distinguish missing counts from measured zeros. `docs/calculator.html:1606` · [OpenRouter response fields](https://learn.openrouter.ai/courses/first-request/read-the-response)

13. **The documented generation response gets excluded on import.** OpenRouter returns a single record inside a `data` object. Both advisors only unwrap `data` when it is an array. Importing the response as JSON leaves the model one level too deep and the Python report calls it a missing/closed model. The repo's own live wrapper already handles the envelope correctly. `advisor.py:393`, `advisor.py:407`, `docs/calculator.html:1565` · [OpenRouter generation example](https://openrouter.ai/docs/api/api-reference/generations/get-generation)

14. **A ranking probability treats an interquartile range as a 90% interval.** The empirical path takes p25 and p75, while the pairwise comparison divides the log span by twice 1.645. For a lognormal interquartile range the corresponding factor is twice 0.6745. For the sweep component alone this understates log uncertainty by about 2.44× and can turn abstention into an 85%-confidence recommendation. Preserve the quantile meaning through every tier. `token_carbon.py:951`, `router.py:701`

15. **The SWE-bench “actual provider” result assigns minority-provider work to the most frequent provider.** MiniMax handled 13,533 of 30,219 recorded MiniMax M2.5 calls. The replay charges *all* 30,219 to MiniMax. Some other runs have no provider records at all and get the configured default. Retain the provider per turn or label and quantify this as a single-provider scenario. `scripts/pareto_study.py:395`, `scripts/pareto_study.py:749`, `scripts/pareto_study.py:790`

## Routing and settlement

16. **Changing model retains the previous model's prompt cache.** Multi-model ranking passes the same incumbent provider and cached-token count to every model. The provider match suffices to declare a cache hit, even for different weights and tokenizers. The browser comparator already makes a model change cold. Record the incumbent model as well as the endpoint. `router.py:613`, `router.py:1134`, `docs/calculator.html:1199`

17. **A `:free` model is ranked against the base model's catalog.** The endpoint fetch strips the variant before constructing the URL. Free-only callers can receive a paid endpoint's price or a provider filter incompatible with the requested variant. Preserve the requested ID for endpoint discovery and normalize only for local energy lookup. `router.py:120` · [OpenRouter free variants](https://openrouter.ai/collections/free-models)

18. **The uptime gate promotes a nearly dead endpoint.** The code treats an observed percentage up to and including 1 as a fraction. Against a 50% requirement, upstream observations of 0.9% and 1% pass, while 1.01% fails. Convert fractional user input separately from upstream observations, which the function itself documents on a 0–100 scale. `router.py:195`

19. **An invalid baseline silently inflates the reported saving.** When an explicit baseline is unavailable, misspelled, or filtered out, the router substitutes the highest-carbon feasible route. The result can show a large saving against a provider/model the user never selected as their reference. Return an explicit unavailable-baseline result. `router.py:1190`

20. **A grid shift is recorded as a physical saving in multi-model results.** `physical_saved_g_vs_baseline` is the difference between two endpoints' total grams per resolved task. It includes grid intensity and quality differences. Equal-Wh endpoints on different grids can show a physical saving. Decompose the delta and state its denominator. `router.py:1197`

21. **Settlement drops the routing objective.** Quality scores and carbon totals are saved, but replay uses only `energy_wh_mid × intensity`. With `--include-embodied`, the stored carbon total and the settled total already differ at dispatch. With `--models`, dispatch ranks per solved task while settlement compares one attempt on each side. Store the accounting boundary and replay that metric. `router.py:1287`, `router.py:1434`

22. **Historical gas shares disappear on annual fallback.** For xAI on 1 December 2025, the annual grid plus the dated turbine phase gives 537.9125 g/kWh. Router scoring returns 521.715, the same as for December 2026. The scorer, advisor and settlement omit the request date when blending. Annual fallback records have no measurement date to rescue the lookup. The main footprint path passes it explicitly. `router.py:254`, `router.py:1395`, `advisor.py:487`

23. **Missing zones increase the apparent live coverage.** The router divides the live count by zones with values. One live result and four missing results become 100% live. Settlement also removes missing zones from the denominator, and the ledger omits them before any replay can retry them. Report successful lookups and attempted unique zones separately. `router.py:389`, `router.py:398`, `router.py:405`, `router.py:1390`

24. **An abstention can include a demonstrably better endpoint as a “tie.”** Every alternative for which the first item has less than 85% probability of winning enters the tie set, including a 0% probability. Sorting by price or latency makes this particularly easy to trigger. Use a two-sided indifference test and distinguish a defeated first choice. `router.py:741`, `router.py:980`

25. **A single surviving route gets a comparative confidence claim.** The singleton path unconditionally assigns 1.0. The terminal then prints “P>=85% lower attributed CO2e,” even when no comparator was scored. State that only one candidate survived. `router.py:733`, `router.py:991`

26. **Quality overrides can manufacture arbitrary efficiencies.** A score of 80 instead of 0.80 is accepted and divides grams by 80. A zero success score gets a finite cost per solved task through a 0.01 floor. Validate finite probabilities in [0, 1] and handle zero as no expected solves. `advisor.py:1341`, `router.py:1107`, `router.py:1143`

## Estimator and grid data

27. **The gas-blend interval misses valid extremes.** Only low-share/low-factor and high-share/high-factor are tested. With grid intensity 800, OpenAI's share 0–0.5 and lifecycle factors 490–700, the minimum is 645 at 50% gas and factor 490. The function returns a lower bound of 740. Evaluate all four corners. The separate scenario visualisation already does this. `token_carbon.py:682`, `docs/calculator.html:779`, `docs/calculator.html:1749`

28. **Zero lower bounds disappear during uncertainty propagation.** Combining midpoint 1 with a single factor (0, 1, 3) returns approximately (1, 3). A zero midpoint also forces the upper bound to zero even if another candidate has positive intensity. Handle zero endpoints explicitly, especially for carbon-free matching. `token_carbon.py:555`

29. **A legitimate zero-carbon direct reading is discarded.** ENTSO-E, EIA and Open Electricity return `ci and {...}`. A fully renewable mix on the direct basis produces the scalar 0.0, which the lookup treats as a failed backend. Return a record whenever `ci is not None`. `grid.py:208`, `grid.py:240`, `grid.py:294`

30. **Historical grid readings depend on lookup order.** The cache buckets every source into 15-minute intervals, including a five-minute backend. A request at 10:14 followed by one at 10:01 can serve the later observation to the earlier request. Live forecasts also share keys with historical actuals and cached successes never expire. Key by source resolution and distinguish live from historical reads. `grid.py:304`, `grid.py:323`

31. **The offline advisor can perform network I/O.** Its annual lookup calls the cloud-region resolver, which downloads a data-centre map if the cache is absent or stale. Failure can exclude the provider's zones and silently replace all of them with the generic candidate set. Runtime and result depend on the user's cache. Use a versioned local mapping or report unresolved zones. `advisor.py:444`, `advisor.py:479`, `grid.py:327`

32. **A damaged region cache can break every cloud lookup.** The downloader writes the network bytes directly to the final cache path and parses them afterward. Invalid JSON or a partial write can replace a good map. Future calls read the same malformed cache; the footprint wrapper catches only an unknown-region error here. Validate before replacing and use an atomic rename. `grid.py:334`, `grid.py:340`, `token_carbon.py:810`

33. **Input-only calls receive a per-output-token footprint.** The denominator is floored at one. A cancelled or prefill-only request with zero output can report its entire footprint as the cost of one output token. Report request energy and leave the per-output metric unavailable. `token_carbon.py:1879`, `token_carbon.py:1971`

34. **Cache counts can exceed total input in the main footprint path.** With 100 prompt tokens and 200 cached tokens, the estimator uses 200 cached tokens and zero uncached tokens. The advisor already caps the count at the input length. Also use response usage totals when generation metadata lacks token counts. `token_carbon.py:1736`, `token_carbon.py:1743`

35. **Bad local inputs can fail after a paid call has succeeded.** The wrapper submits the chat and retrieves its metadata before validating the hardware override or the availability of a model size. A hardware typo, or a known unsupported closed model without explicit sizes, loses the successful response to an estimator exception. Validate knowable inputs before dispatch and preserve the response on post-call estimation errors. `token_carbon.py:2030`

36. **Streaming is accepted by the wrapper but parsed as one JSON document.** `chat(..., stream=True)` forwards the flag and `_http` passes the entire response body to `json.loads`. An event stream fails after the server starts generation. Implement the streaming contract or reject the flag before dispatch. `token_carbon.py:802`, `token_carbon.py:2031`

37. **The “every candidate” contract check drops candidates before checking them.** An eligible Google region plus an unresolved non-Google region still yields a numeric Google contract band. Only the surviving grid entries are tested. Require disclosure and intensity for all original candidates before producing the band. `token_carbon.py:722`

## Advisor and browser

38. **Right-sizing silently changes facility efficiency.** The browser passes the original intensity as an override when testing another model. Supplying any nonzero intensity override forces PUE to 1.14, even on the original provider. The individual lever can credit that PUE change to the model swap, while the combined total uses the original PUE. Keep grid and PUE independently overridable. `docs/calculator.html:1579`, `docs/calculator.html:1627`

39. **The grid-only advisor lever changes physical Wh.** In Python the clean-grid scenario replaces the provider's PUE as well as its electricity intensity. The result then reports `saved_energy_wh=0.0` and assigns the entire carbon delta to grid routing. Hold PUE fixed or report its energy contribution. `advisor.py:1040`, `advisor.py:1218`

40. **The browser advisor uses a different physical grid calculation from the calculator.** It takes the arithmetic mean of raw annual intensities and skips on-site generation. The main calculator takes the median of blended zone values. Importing the same xAI workload can therefore disagree even with identical model, zone and hardware. Reuse the same footprint calculation. `docs/calculator.html:1066`, `docs/calculator.html:1580`

41. **Valid CSV silently shifts the browser's columns.** The importer splits on commas and newlines before handling quotes. A field such as `"repair, then test"` placed before the token fields shifts every later value. A quoted newline creates an extra record. Use a CSV parser and run quoted-field fixtures through both advisors. `docs/calculator.html:1568`

42. **The browser rewrites DeepSeek V3 activity to R1.** Both `deepseek/deepseek-v3.1` and `deepseek/deepseek-chat` are catalog models in Python. The browser advisor replaces them with R1, changing the model recorded and the quality and hardware evidence used. Keep model identity independent of a possible energy proxy. `docs/calculator.html:1559`, `token_carbon.py:139`

43. **An invalid second import leaves the first import's headline visible.** On parse failure, the browser replaces the recommendations with an error and returns before clearing the KPI panel. The displayed grams and savings still describe the previous dataset. Clear or mark all output stale on failure. `docs/calculator.html:1598`

44. **The browser hardcodes the same batch saving for every model.** Enabling batch eligibility keeps the same serving calculation and then multiplies by 0.72 after removing idle overhead. This gives the same proportional reduction to a nearly all-prefill workload and a decode-heavy workload. Python actually recalculates at a different batch size. `docs/calculator.html:1645`, `advisor.py:1013`

45. **The reason-budget recommendation can be impossible to reproduce with its printed setting.** For a short prompt with 2,000 reasoning tokens and a 100-token answer, the internal heuristic caps reasoning at 1,000. The recommendation still says those tokens exceeded the 4,000-token cap and tells the user to configure 4,000. Report the effective cap and the population to which it applies. `advisor.py:835`, `advisor.py:1131`

46. **The model swap depends on which log row comes first.** Right-sizing caches a single target, including a decision to do nothing, by model and provider only. The first call determines the recommendation for every later workload shape. A short decode and a long prefill can have very different optimal models. Evaluate representative workload groups or aggregate all candidate costs before choosing. `advisor.py:795`

47. **The burst detector misses the ordinary bulk workload it describes.** Eight independent non-streamed calls to the same model in five minutes first become a single inferred session. All eight are then excluded from the burst search. Conversely, streamed calls can count toward the eight-call threshold for unrelated remaining candidates. Establish independence and filter non-streamed requests before testing the burst threshold. `advisor.py:631`, `advisor.py:990`, `advisor.py:1009`

48. **Timestamp normalization is inconsistent.** A numeric Unix timestamp is accepted for sorting, then its decimal string is passed to the live grid ISO parser. This can raise `ValueError` during analysis. Naive ISO timestamps also inherit the machine's local timezone, so the same CSV can select different historical intervals on two machines. Normalize once to an aware UTC timestamp. `advisor.py:294`, `advisor.py:301`, `advisor.py:351`, `grid.py:96`

49. **Nested usage costs are discarded.** With `usage={"prompt_tokens":100,"completion_tokens":20,"cost":0.01}`, the Python advisor reads the tokens but leaves the cost unknown. A mixed log then reports the sum of only the rows with flat costs, without coverage. Read `usage.cost` and disclose how much of the workload the total covers. `advisor.py:345`, `advisor.py:773` · [OpenRouter response fields](https://learn.openrouter.ai/courses/first-request/read-the-response)

## Studies, data refreshes and test coverage

50. **Regenerating the validation report reverses a source correction.** The checked-in report explains that the 54% median is for the best method per model. The generator labels it a dense MTP result and writes four rows over the corrected eight-row table. This reproduced with `python3 scripts/validate_model.py --write-report`. Correct the generator and compare regenerated output in CI. `scripts/validate_model.py:655`, `reports/Model validation.md:155`

51. **The held-out MoE fit freezes part of the coefficient being fitted.** Training precomputes host Wh using the production kappa of 3.5, puts it in a fixed term, and then varies only the GPU decode term. Production multiplies the entire GPU energy by the IT/GPU ratio, so host draw also changes with kappa. The held-out predictions evaluate a different equation from production. Recompute host energy for each trial coefficient. `scripts/validate_model.py:164`, `scripts/validate_model.py:172`, `scripts/validate_model.py:191`

52. **The calibration pipeline automatically rejects measurements that contradict its expected trend.** A greater-than-5% increase in J/token at higher configured concurrency is automatically labelled an artefact. The dense validation then excludes these flags and takes the lowest-energy GPU count at each batch. Its error statistics apply to a selected low-energy envelope. Report unfiltered results and require independent evidence before excluding an observation. `scripts/refresh_mlenergy.py:185`, `scripts/validate_model.py:77`, `scripts/validate_model.py:86`

53. **The SWE-bench cost footnotes misidentify the input source.** Both Devstral variants have a numeric `lb_cost` for every one of their 500 tasks. The code takes that first, yet marks the cost a price proxy just because the model appears in a fallback dictionary. The report says the proxy prices were used. Track the actual source selected per task. `scripts/pareto_study.py:712`, `scripts/pareto_study.py:748`, `reports/Performance vs CO2e Pareto.md:57`

54. **The task replay silently omits calls with incomplete usage.** The DeepSeek V3.2 fixture records 44,253 leaderboard API calls but contains only 43,683 turns with usage. In 281 of 500 trajectories the turn count is below the logged call count. The energy total covers recorded turns only, while the report presents a per-task total. Report coverage and bound the missing work. The data do not establish how much energy the omitted calls consumed. `scripts/pareto_study.py:359`, `scripts/pareto_study.py:400`, `scripts/pareto_study.py:561`

55. **Small valid replay samples can crash on zero solves.** The fetch CLI accepts one shared instance. For any open model that failed that instance, the per-solved calculation divides by zero because the denominator guard checks the number of instances, not the number solved. Empty intersections also reach unguarded per-task means. Preserve an undefined per-solved value and reject empty datasets. `scripts/pareto_study.py:721`, `scripts/pareto_study.py:852`

56. **The cost frontier in the report and the site optimizes different quantities.** The report's “Cost Pareto (all)” flag uses mean dollars per attempted task. The site's cost mode plots dollars per solved task and recomputes dominance. The two ratios answer different questions and can change membership. Label the denominator or generate both frontiers explicitly. `scripts/pareto_study.py:973`, `docs/calculator.html:1276`

57. **The reported carbon-blind disagreement rate is predetermined.** The equal-weight baseline sets `disagrees_with_carbon` to true whenever there are two endpoints. The audit counts this as empirical disagreement. Two identical endpoints with identical emissions still count as a disagreement, so 17/17 conveys no evidence about the benefit of routing. Compare expected carbon or selection probabilities. `router.py:827`, `scripts/audit_router_baselines.py:159`

58. **A partial upstream outage can replace a complete benchmark dataset.** The ML.ENERGY and InferenceX refreshers catch request failures and skip the affected targets. Any surviving row or model satisfies the overwrite check. A degraded snapshot then looks newly checked. Distinguish unavailable data from an authoritative empty result and retain prior entries or fail the refresh. `scripts/refresh_mlenergy.py:86`, `scripts/refresh_mlenergy.py:229`, `scripts/refresh_inferencex.py:339`

59. **The volume estimator ignores accepted prompt shares below 5%.** At `--prompt-share 0.01`, the representative call has 27 prompt and 535 output tokens, a 4.8% prompt share, while metadata says 1%. The denominator floor changes the request mix. Derive both counts from one fixed representative total. `scripts/refresh_openrouter_volumes.py:65`

60. **The parity test supplies tokens/s where a regime name is required.** JavaScript falls back to the standard regime for the unknown numeric value, while the Python side always uses its default regime. This lets all fixtures pass without testing interactive, single-stream, or agentic parity. The harness also cuts off before the browser comparator and advisor, so it cannot catch their reversed verdict or import failures. Pass named regimes and exercise the actual user-facing calculations. `test_calculator_parity.py:75`, `test_calculator_parity.py:86`, `docs/calculator.html:945`

## Additional findings at `de0a1c2`

61. **An unknown provider location gets the best possible grid data-quality score.** The footprint renders a known provider with unknown geography as `provider table: unknown`. The scoring function only downgrades strings that *start* with `unknown`. With live responses for all of Chutes' possible grids, I got grade 1, labelled “measured for this case,” even though the actual grid was unidentified. Score location confidence separately from data freshness. `token_carbon.py:1769`, `token_carbon.py:1902`

62. **A reported reasoning breakdown is discarded when it comes from response usage.** With 100 completion tokens, 80 reasoning tokens in `usage.completion_tokens_details`, and no native reasoning field, `footprint` returned zero reasoning tokens and 0 g for reasoning. Its new allocation put all decode emissions under visible output. Use the response detail as a fallback, as the Python advisor already does. `token_carbon.py:1894`, `token_carbon.py:2086`

63. **Grid-factor provenance strips the distinction between forecast and actual.** The UK backend explicitly labels a forecast. The new provenance field keeps only the first word of the source and appends “live,” giving the same description for a forecast and a measurement. This matters for anyone exporting the provenance alongside a settled estimate. Retain the original status and observation timestamp. `grid.py:150`, `token_carbon.py:1807`

64. **The embodied-carbon explanation contradicts its own calculation.** Selecting a Google TPU skips the infrastructure uplift because its LCA already includes the facility and uses a six-year lifetime. The browser still says a 1.25–1.40 infrastructure factor and a five-year life were applied. The Python footprint note also states the uplift unconditionally. Render the actual uplift and lifetime from the chosen profile. `docs/calculator.html:883`, `docs/calculator.html:1136`, `token_carbon.py:2027`

The browser winner reversal in finding 3 also persists at this revision. For the same comparison the two totals are now 1,575 mg and 1,200 mg. The verdict still assigns the higher-total option an 85.18% chance of winning.

## Reproducing the headline results

Run these in a disposable checkout of `8ce09f0`. The two report commands overwrite generated files in that checkout.

```sh
python3 -m unittest discover -q
python3 scripts/sync_web_constants.py --check
python3 scripts/pareto_study.py --write-report
python3 scripts/validate_model.py --write-report
git diff -- reports/
```

The one-token energy discontinuity requires only the bundled estimator and its data.

```python
import token_carbon as tc

model = "moonshotai/kimi-k2.5"
total, active = tc.MODELS[model]
bits = tc.QUANT_TO_BITS[tc.MODEL_NATIVE_QUANT[model]]
for prompt in (3999, 4000):
    estimate = tc.estimate_it_energy(
        model, None, total, active, 1000, prompt, 0, 30,
        bits, "model_native", False, hardware="b200",
    )
    print(prompt, round(estimate["it_wh_mid"], 3))
```
