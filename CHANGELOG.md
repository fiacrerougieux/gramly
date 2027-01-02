# Changelog

## Unreleased

- **Companies we rank now have a written right of reply.** It says how to contest a grade, that we aim to answer within 14 days, and that we publish a statement of up to 100 words if we still disagree. See [GOVERNANCE.md](GOVERNANCE.md#right-of-reply).
- **If nobody states a model's precision, we now assume 8-bit for open models above 10 billion parameters.** We assumed 16-bit, but only 9% of the 639 OpenRouter endpoints that state one say so: 51% say 8-bit and 40% say 4-bit. On an unknown host, the formula's middle estimate falls 28% to 45% for the 23 models this changes. The high end now allows for 16-bit. It was meant to for models with a low-precision format of their own, but when we used the formula it changed nothing. Small models stay at 16-bit, as most hosts serve them that way, and so do closed models, because nobody publishes theirs. The router still makes no pick for any of its 17 models.
- **The meter comparison now shows each tool when nobody states the precision.** On the 18 wall-metered runs Gramly, EcoLogits and green-ai are then off by 5.2, 5.9 and 6.0 times. Ours was 6.2 before the change above. Given the precision, they are off by 3.9, 2.8 and 2.8 times, and ours is the furthest off. These servers ran flat out, so this isn't everyday use.
- We had green-ai's prompt formula slightly wrong. It adds the prompt to GPU energy only, at 0.8%, and we added 0.65% to the whole server. Its error on those runs moves from 2.82 to 2.81 times. A test now checks our copies of EcoLogits and green-ai against the real packages.
- **Our long-prompt report made the formula look worse than it is.** It compared an estimate for 64 requests at once with InferenceX's middle reading over every load, and most of those served fewer. At the same load, whole requests with 8,000-token prompts read 0.84 times the measured energy, not 0.53. The prompt part alone is about 2.3 times too low, not 2.6. Correcting only that part still makes two other sets of readings worse, so no estimate changes. See [Long prompts](reports/Long%20prompts.md).
- **If you run your own server, `token_carbon.server_power` now predicts its watts from the number of requests running at once.** It also splits energy per token into standing power and the rest. One request already takes a GPU a long way up, which our older formula missed. On a two-GPU server the typical error falls from 1.35 to 1.14 times. On an eight-H100 server it reads about 1.25 times too high, where the older formula is still closer, and it can read about 30% low on a GPU with a low power limit. Default estimates don't change. See the [tests](reports/Server%20power%20validation.md).
- **The calculator now asks how busy the server is.** Pick full, moderate or quiet to lead with what meters read at that load. If you don't know, you still see the whole range. For a full server it also shows our experimental forecast for the two models and one chip it covers: Llama 3.1 8B and 405B on the B200.
- The accuracy chart on the research page now says it covers full servers only, and calls our forecast "Gramly, if the server is full".
- **gpt-oss-120b on an H100 or H800 no longer borrows an AMD run.** We scaled it from a 4-bit run on an AMD MI325X, a chip that handles 4-bit weights in software. It now uses the H200 run. For 1,500 tokens in and 500 out the estimate falls 27%, from 0.48 to 0.35 Wh. The calculator could call a B200 "Lower carbon" on the strength of that run.
- **On our one quiet server we are about 60 times too low, not 30.** Most of its traffic is gpt-oss-120b, so the AMD run was hiding part of the gap, and the new default below adds the rest. The quiet and 20-user ranges next to our estimates move too, to 4.1 to 30 and 1.2 to 3.7 times. The [experimental load model](reports/Load%20model.md) no longer passes its own test: it loses to constant power at two of four loads. It isn't used in any estimate.
- **We quoted our ranges too kindly.** They hold 64% to 94% of the GPU readings we fitted, not 78% to 95%. The ML.ENERGY groups are chats at 16 to 256 requests at once. With every task and limit counted, they fall to 52% to 73%. We had left out mixture-of-experts models on H100 GPUs, where they hold 34 of 53 and most misses are too high.
- **Five Qwen3.5, GLM-5 and MiniMax readings were too low, most by half.** InferenceX runs some chips with separate GPUs to read the prompt, and we had left those GPUs' energy out. The largest changes are Qwen3.5 397B on GB200 and GB300, and GLM-5 on the MI355X, which double. GLM 5 now uses 45.6 g per solved coding task, up from 31.5. We also took in InferenceX's own revisions since the last refresh. With no provider named, 1,500 tokens in and 500 out on Qwen3.5 397B rise 43% to 0.51 Wh, and on GLM-5 31% to 1.53 Wh.
- **AMD's MI325X no longer stands in for any other chip.** Its 4-bit runs are in software, so they say little about other chips. When you don't state a precision, we use a chip's reading at the one we assume, whatever the prompt length. If the closest reading is 4-bit, the Python tools say so.
- **Estimates for the models InferenceX has measured fall by 30% to 52%.** That is GLM-5 at the low end and gpt-oss-120b at the top, with DeepSeek, Kimi K2.5, Qwen3.5 397B and MiniMax M2.5 between. Models that borrow from them can fall too. We say we assume 64 requests at once, but the middle used the median over every load InferenceX tested, and many of those serve few users. It now uses the reading at 64. A batch size you set yourself starts from there too. Ranges still cover the whole sweep.
- **That brings us closer at ordinary loads and further off on quiet servers.** On 24 Tsinghua GPU readings, typical error falls from 1.87 to 1.54 times and 18 fall inside the range, up from 15. With 20 steady users on one server, it rises from 1.46 to 2.00 times.
- **The router and advisor name a winner less often.** The lead now has to be about 3.1 times, up from 1.75, before server load alone can't explain it.
- **Live US grid readings rise 5% to 40% in ten of the 15 areas we compared, and fall 1% to 6% in the other five.** They used world-average emissions for coal and gas plants. We now correct each area with EPA's 2023 measurements. Power that EIA lists as "Other" was priced as fossil. We now split it by area, because it is mostly geothermal in Nevada, biomass in the Northwest and batteries in California. British readings rise too, by about 10%, after we fitted the conversion to the grid operator's own generation data.
- **Manufacturing emissions fall a little.** We added 25% to 40% for racks and buildings on top of the whole server, but that share is of the GPUs and already includes the server. Groq, Cerebras, SambaNova and Tenstorrent systems get no such addition. Totals usually fall by less than 1%, and by up to about 13% for a small model on a clean grid.
- **The router no longer picks a winner on the grid alone.** If it can't estimate the energy of an endpoint, it says the data can't tell. When it compares models, it says "Best guess" unless the lead passes the same checks as an endpoint pick. It checks every provider of every other model, and says when it can't tell a model's own providers apart. JSON output carries the same verdict. The calculator's side-by-side comparison follows the same rules, except that it compares different precisions. It no longer names a winner on TPUs, Trainium or Ascend chips, where we have no load readings.
- **Usage reports read more logs, and count each reply once.** Gemini's newer chat files and subagent chats, Claude Code subagents, and forked Codex, OpenCode, Kilo and Qwen Code sessions are now included or no longer counted twice. If a fork copied an unfinished reply, the finished one counts. The dashboard now keeps the earlier calls when you edit an old prompt in Codex. If you deleted the log a Codex subagent started from, the calls it copied from there aren't counted. Qwen Code subagent logs aren't read yet. When OpenRouter doesn't say who ran a call, `grams-report` now leaves the provider unknown, as the dashboard does. The dashboard rereads your logs once to correct saved totals.
- `grams-bench` now skips the first minute of each part on a Mac, whose sensor updates once a minute, and stops if a meter command prints several readings it can't tell apart, such as a power limit beside the reading.
- The advisor now widens its range when a provider's location isn't known, as the other tools do. It also prints the range of a saving from switching model, and says when our data can't confirm it.
- The calculator's figures for a full, moderate or quiet server now include the provider's cleanest and dirtiest sites.
- EcoLogits was marked as a blind test on ML.ENERGY data, but it was fitted to it, as ours was. We corrected that and now also score it at each run's real batch size.
- One person can now review a disclosure grade that changed. It used to take two, which a project with one maintainer can't meet.
- An unknown precision name now gives an error, or a note when it comes from a log. It used to count as 16-bit without saying so.
- The calculator now caps slow answers as Python does, so manufacturing emissions match below about 20 tokens per second.
- **New illustrated note: [Inside a model](https://fiacrerougieux.github.io/gramly/inside.html).** Pick one of nine open models, including four newer ones (DeepSeek V4.1 Flash, GLM-5.3-Flash, MiniMax-M3.1-Flash and Kimi K3.1 Pro), and see where the electricity for one token goes: weights, maths, the KV cache and, for expert models, a part we can't explain. Sliders change the length of the conversation and how many people share the chips. It uses the estimator's formulas, except that Qwen3 30B A3B and gpt-oss-120b use their own H100 readings where the calculator uses one average for all expert models, and one person reads exactly the experts their token uses. No estimates change elsewhere. For models with sparse attention, the page separates the notes stored from the notes read. That reading is worked out from the published design, not measured.
- **New illustrated note: [While a server waits](https://fiacrerougieux.github.io/gramly/waiting.html).** One server with eight H100s drew about 2,500 W with no requests, and hours like that took two thirds of its electricity. The note shows why GPUs stay awake, how much waiting adds up to in two studies, and what the fixes cost in speed. No estimate changes.
- **New illustrated note: [Number formats](https://fiacrerougieux.github.io/gramly/bits.html).** In GPU readings, Qwen3 235B in 8 bits used 30% more energy per token than in 16 on a quiet server, and 30% less on a busy one. Llama 3.1 405B saved at every load. Our estimator predicts a saving at every load, so it misses the quiet case. The note says so, and no estimate changes.
- **New illustrated note: [Fast answers](https://fiacrerougieux.github.io/gramly/speed.html).** A speed promise limits how many people share a server. In GPU readings, DeepSeek V3.1 used 6.5 times the energy per token at 50 tokens a second as at 20, and Llama 3.3 70B 2.5 times. No estimate changes.
- The coding sessions page now shows how much of the prompt comes from cache after a break: 91% within 2 minutes, 20% after 10 to 30.
- **New page: [Papers to read](https://fiacrerougieux.github.io/gramly/bibliography.html).** Every paper we use, by question, with what it found and what we do with it. You can search it and download the list for Zotero. It also lists 60 papers we found in a search on 1 January 2027 and haven't used yet.
- **Google and OpenAI drop from grade 2 to 1 for energy per request.** Grade 2 needs the boundary and the prompt length. Both papers give the boundary, but neither says how long its typical query is. Google (Gemini) falls from 3rd to 6th among model makers and OpenAI from 9th to 13th. Their figures and everyone else's grades are unchanged.
- **Three chip sources corrected.** All are chips you can only pick by hand, and the calculator's numbers don't change. A reading for the L4 cited a paper about robot memory. It now cites the right one, and says which part is our own arithmetic. We said Qualcomm's AI 100 Ultra had no power readings, but one paper has them, so we note them. For Gaudi 2 and 3 waiting between requests, we cited a paper for a 45% power share. It measured 30%, on the first Gaudi, and we now use that.
- **The advisor no longer counts two tips in its total saving.** Capping the reasoning and compacting the conversation could both cost accuracy. We now show them apart and say to test them first. At the 4,000-token cap we suggest, two small models got 14% to 15% of a maths test right, against 44% to 46% with more reasoning. And our compaction saving never counted writing the summary or reading it back. The extra 1,000-token cap on short prompts is gone, because no paper we have tested one that low. So your total saving will often be smaller.
- **An agent that waits on tools costs more than we said.** This only matters if you set `tool_wait_share` in Python. We compared a GPU's waiting power with its limit. We now compare the whole server waiting with the whole server answering one request, which is about 56% on an H100, not 40%. If half the time goes on tools, the estimate goes up 1.56 times instead of 1.40. Cerebras, SambaNova and Groq were given the GPU's figure by mistake. Cerebras now rises 1.80 times. Gaudi 2 and 3 rise 1.79, based on one reading of the first Gaudi.
- **We checked the 138 papers we use against what we say about them, and corrected what we found.** Most were small: a figure from an older version of a paper, or a test on one model told as a general rule. No default estimate changes. The larger ones:
  - We called Groq's and Tenstorrent's idle power "measured". It is our assumption.
  - We said Gaudi 2 used about as much energy as an A100. On language models it did about 50% more work per joule.
  - The coding sessions page gave our own cache share after a model change, 60%. Many of those changes look like a helper model, so we removed it.
  - Our routing report credited a paper with a finding it doesn't contain.
- Checked Anthropic's prospectuses and DigitalOcean's 2025 annual filing. Neither gives measured energy, so no grades change. Anthropic must report its emissions for 2026.

## [0.14.0] - 2026-12-31

- **The npm package is now `@gramly/cli`.** Run `npx @gramly/cli`. The old `npx gramlyai` still works and runs the new package. If you installed `gramlyai` globally, uninstall it before installing the new one.
- **`npx @gramly/cli` now prints a summary in the terminal, and `npx @gramly/cli dashboard` opens the dashboard.** The summary needs only Node.js. A first run takes about a second and 3 MB, down from 18 seconds and 180 MB. The dashboard's packages download when you first open it.
- **The dashboard and `grams-report` now give the same total for the same logs.** The dashboard ignored how long replies took. It now reads reply times from Claude Code, Codex and OpenCode logs, and uses each model's usual speed when a log has none. Reimport to update saved sessions.
- **The dashboard shows a range first, not one number.** The range covers our estimate and meter readings at three server loads. The single scenario behind the charts is now in a section you open.
- The rankings page now opens with what Google and OpenAI publish: electricity per query for their own apps, not their API. No grades change.
- The research page says when EcoLogits is the better choice, and why we have not lowered our default.
- **`grams-bench` measures your own LLM server at idle, with one user, with 20 users and at full load.** It reads a smart plug, rack meter, server sensor or GPU sensor, saves our prediction before the first request, and shows idle cost and Wh per 1,000 tokens. It sends nothing: you get a link to a filled-in form. Add `--home` for a local model on your own computer.
- **[Energy factors for other tools](https://fiacrerougieux.github.io/gramly/factors/v1.json).** One JSON file gives electricity per request for 89 models, with a range. The factors depend on prompt length, because a flat figure per token can be several times too low for long prompts.
- `grams-statusline --short` prints only the range, for a segment in another status bar.

- Added an allocation sensitivity study and a worked example on the research page. Estimates, routing and disclosure grades stay unchanged.
- Show a full-prompt recomputation scenario for Qwen3.5-397B-A17B cache hits in Python, CLI output and the calculator. Central estimates and ranges remain unchanged.
- Added an offline [technical evidence ledger](reports/Technical%20evidence.md) for 23 inference hosts. Disclosure points, estimates and routing stay unchanged.
- Clarified which API energy figures earn grade 3 and added the documented field, boundary, method and fallback to the rankings and disclosure index (schema 1.7.0). No grades or weights changed.

- Added an independent H200 and MI300X board comparison, an audit of repeated measurements and an offline paired-meter check. No production settings changed.


- Added a reproducible GPT-J study of how matching queries across runs affects allocated energy. Estimates and rankings stay unchanged.

- Added a hardware transfer check, a replay of the routing limits and a separate audit of GPU telemetry. Estimates and grades stay unchanged.

- Added eight host reviews, bringing disclosure coverage to 35 hosts and 20 makers. Existing points and tiers are unchanged. Five more hosts document a geographic control and five identify hardware. None adds measured request energy.
- Added Thailand to Particle AI, broadened uncertain placements and separated direct regional policies from service labels. Claude Platform on AWS now includes both AWS and unknown facility scenarios without inheriting Amazon electricity contracts. The calculator and dashboard use the same assumptions.

- The disclosure explorer now lists 163 services separately from the ranked companies. Search by service, alias or output. The monthly watch flags new registry entries, renames and missing mappings.
- Added US country declarations for Hyperbolic, Inworld and Celeris, a Scaleway Serverless Paris calculator preset, support for documented cloud regions in `endpoint_region`, and explicit errors for unsupported specialist workloads. Existing disclosure grades are unchanged.

- **Site polish from an end-to-end audit across all 16 pages.** Fixed clipped SVG labels on the carbon label, energy gallery and mobile power map; fixed dark-mode contrast on disclosure-index initial badges and added accessible labels to model source links; showed section links in the mobile menu; aligned headings, sidebar labels, metadata and `docs/llms.txt`; and added `scripts/e2e_site_check.py`. No scores or estimates change.
- **Every page on the site is now in the menu.** Ten of the 15 pages were only linked from inside other pages. A sidebar lists them all in four groups that fold: Rankings, Explainers, Tools and How accurate are we? It also lists the sections of the page you are on. Phones and small windows get the same list behind a Menu button. A new [All pages](https://fiacrerougieux.github.io/gramly/pages.html) page sorts them by question. No page address changes.
- **Each host in the rankings now says what kind of business it is and how it runs.** We label all 27 as hyperscaler, neocloud, chip maker, cloud or data platform, API platform or marketplace, and you can filter by type. Seven more labels cover who runs the building, cooling, chips, where energy was read, PUE, water and clean power. Each one links to a source or says we found nothing. No scores or estimates change.
- **Two illustrated notes.** [Where the electricity goes](https://fiacrerougieux.github.io/gramly/losses.html) is a loss diagram: in our modelled air-cooled example, 377 of every 1,000 Wh at the meter reach the chip, and the GPU's own counter sees 438. [Who can get an answer](https://fiacrerougieux.github.io/gramly/questions.html) counts the hosts that publish what five kinds of reader would ask for. No question gets more than 6 of 27.
- **We tested how much the disclosure rankings depend on any single grade.** Moving each grade one step at a time never changes who is first among hosts. Among makers, 22 of 220 such changes do. Hosts in the middle have almost the same score, so one grade can move one by up to 14 places. The rankings page now says so. No grades, weights or ranks change. See the [ranking check](reports/Ranking%20check.md).
- The calculator page now covers experiments that showed people the energy use of AI models. It also says that UK firms' supply chain emissions may have cancelled the 8% cut that followed mandatory reporting.
- **We rank two GPUs running the same model correctly 78% to 95% of the time at the same load, but only 55% to 59% when their load differs.** The router still makes no pick for 17 of 17 models. Even if all our energy error cancelled between hosts, it would make none, because their locations are too uncertain. See [Same model on two GPUs](reports/Same%20model%20on%20two%20GPUs.md).
- The router now says when only one host serves a model at several prices, as for 3 of the 17 models in the audit. `confidence_tie_set` gains `one_host`. No estimates or picks change.
- **Our GPU energy ranges held 63% of the readings we did not fit, against 78% to 95% of those we did.** The estimate summary, usage report, calculator and methodology now show both. The new [range check](reports/Range%20check.md) counts each model or server once and tests a simple range that suits few servers. No estimates change.
- **Skipping one request saves less than the share we charge it.** With eight requests at once on one H100, leaving one out saved 54% to 60% of its share of GPU energy on average. Fuller servers get closer to the full share. The reduction advisor and usage report now say that their savings are shares of a server. No estimates change. See the [shared batch check](reports/Shared%20batch%20check.md).
- Corrected the router count in the usage guide and report list: it abstains for all 17 models in the frozen audit.
- We tested our GPU-to-server power conversion on [new readings](reports/Light%20load%20validation.md#the-same-conversion-on-matched-air--and-liquid-cooled-servers) from matched air- and liquid-cooled H100 servers. With air cooling it gives 0.97 to 1.00 times the sensor on all eight jobs. With liquid cooling it reads 5% to 9% high on six of eight, and expects too small a saving on language models. No estimates change.
- One fixed multiplier from GPU to server power is typically within 1.07 times on busy servers and off by 1.63 times on quiet ones. The methodology now says so, and explains why PUE cannot rank air against liquid cooling.
- The router now abstains for all 17 models in the frozen audit. It checks both sides of asymmetric ranges and withholds decisions on unsupported bounds, load, placement, precision and accounting. Streamed time to first token has its own occupancy cap. An explicit GPU count must fit the weights and modeled KV cache.
- Meter comparisons identify the fleet idle boundary and separate pooled quiet bins from hourly variation. The [scientific checks](reports/Scientific%20checks.md) replay changes to the idle, disclosure and routing assumptions.
- Index schema 1.6.0 adds `evidence_kind` to distinguish response electricity, token intensities and emissions without Wh. Existing human grades are unchanged. Headline results use `abstained` for decisions since a veto can apply even above the threshold.

- **You can now say how many GPUs a model is split across** (`gpus=` in Python, `--gpus` on the command line, `gpus` in the MCP tool). On mixture-of-experts models, twice the GPUs used about 22% more GPU energy per token in ML.ENERGY's readings. On two dense models we saw no clear change, so only the range widens. It is off by default because hosts rarely say how many they use, and it compares setups better than it corrects totals. See [GPU count validation](reports/GPU%20count%20validation.md).
- **Claude Platform on AWS and Anthropic's own API now use the worldwide grid mix, not US sites only.** Anthropic runs requests in any available geography by default. Regions are weighted by data centre electricity use, the approach Google published for Gemini. On Claude Platform on AWS, requests pinned to the US use the US mix. On Anthropic's API they use its known and likely US sites. Gas generation at Memphis counts only from 6 May 2026, when Anthropic began renting it.
- Seven more models graded: Kimi K3.2 Flash, GPT-6.2 Cyber, Claude Opus 5.6, Claude Sonnet 5.6, Muse Glimmer 1.5, Muse Spark 1.3 and Gemini Helium. Only Muse Glimmer 1.5 publishes its size, and none publishes training energy. Use of Meta's withdrawn "contributor" discount now counts as Muse Spark 1.3.
- **Grok 4.5, 4.6 and 4.7 estimates use the sizes Elon Musk and launch reports gave** (1.5T and 2.1T parameters in total) instead of a guess from price. A request with 2,000 tokens in and 500 out rises from about 1.5 to 5.1 Wh for Grok 4.7, and to 4.2 Wh for the other two. xAI's own launch pages give no count, and nobody has published how many parameters are active, so the range stays wide. Earlier Grok models keep the price-based guess.
- The renewable claims for Amazon and Microsoft now cite the companies' own documents, not press articles. Amazon still buys unbundled certificates when its projects fall short. Microsoft stopped spot purchases of them in February 2025. No estimate changes.
- **Model makers are now scored on the models people use, not only their flagship, and Amazon takes first place** (15 to 25 of 54 points). Size and training grades are averaged over each maker's most used models on OpenRouter, weighted by tokens over the last 30 days. Amazon rises because Ergo, its new main model, has a published size. Z.AI goes from 12 to 15.1 points and Google from 21 to 22.2. Other makers keep their points. We graded 24 more models, including Mistral 5 Flash and Nano.
- A weekly check now slides the usage window and lists popular or new models we have not graded, so a release like Mistral 5 is no longer missed. It needs an `OPENROUTER_API_KEY` repository secret and fails visibly without one.
- Disclosure index schema 1.5.0: `points` can have one decimal for makers, and each company gains `scored`, `mix` and `ungraded`. `grades` still holds the main model's own grades.
- Editing a pull request's description, such as ticking a box, no longer restarts the full test run. A separate `ai-assistance` check reads the description.
- **Neuralwatt and GreenPT join the host rankings, and Neuralwatt takes first place** (25 of 39 points; AWS is now 2nd with 19). It is the first company to earn full marks for request energy, because it describes allocating GPU readings across requests with an estimated fallback, and it can also name the grid zone. It publishes nothing on cooling, chips or water. GreenPT enters 5th. It also returns energy with each reply, but works it out from an assumed power, so it earns 1. A new written rule separates the two cases. The estimator now knows both companies' grids, including a figure for the Carolinas. No existing estimate changes.
- **Disclosure grades now follow three written rules, which changes first place in both rankings.** AWS replaces Crusoe among hosts (Crusoe is now 3rd), and Mistral replaces Alibaba among makers (Alibaba now ties for 2nd). Listing data centres no longer earns the same location grade as letting callers choose where the shared service runs. Company-wide water or equipment-emissions totals need a data-centre share to count. Eleven grades across ten companies fall by one, with the evidence in the [changelog](reports/Disclosure%20changelog.md) and the rules in the [methodology](METHODOLOGY.md#how-disclosure-scores-work). No emissions estimate changes.
- We checked how the estimate handles long prompts. It averages about right for small dense models on one H100. For mixture-of-experts models without readings of their own, the prompt part is about 2.5 times too low. Correcting that part alone made total energy worse in two of three comparisons, so no estimates change. The earlier note that the estimate understates long prompts described the frozen prediction, not the current estimate. See [Long prompts](reports/Long%20prompts.md).
- We tested the default estimate at 61 traffic levels on one GPU. It is close near the 64 requests at once it assumes, up to 4.6 times too high on a full GPU, and hundreds of times too low on a nearly idle one. Given the real number of requests at once, typical error on a working GPU falls from 2.9 to 1.35 times. No estimates change. See [Traffic validation](reports/Traffic%20validation.md).
- We checked whether our error on busy servers depends on request size. At the average sizes in Azure and BurstGPT traces it changes little on a busy H100 with 7B to 9B models, but it varies a lot when only eight requests run at once. Only two of the 21 whole-server runs are close to those sizes, and the README now says so. No estimates change. See [Request patterns](reports/Request%20patterns.md).
- You can now check a supplier's energy-per-token claim against a meter reading. The [sample report](studies/server_meter/SAMPLE_CHECK.md) uses made-up numbers and shows how one reading gives three figures, depending on which tokens are counted. A [definition page](studies/server_meter/ENERGY_PER_TOKEN.md) lists what a figure must state.
- **Corrected three US grid figures used without a live grid key.** Tennessee falls from 501 to 364 gCO2e/kWh. Nevada rises from 354 to 425, and PacifiCorp East (Utah and Wyoming) from 354 to 733. They had used EPA's figure for a wider region, and now use its figure for the balancing area. Estimates that may use these grids change, and DeepInfra's rise most. In the disclosure study, knowing the serving location now lowers expected emissions by 10.4%, up from 6.3%. Nearly all of that comes from PacifiCorp East, whose figure is probably high for today. [The grid report](reports/Hourly%20grid%20variation.md) compares all 15 US zones and lists the ones still uncertain.
- A new [guide](studies/server_meter/SHARE_A_READING.md) and `scripts/share_reading.py` help you measure your own server and compare it with our estimate. It works with a wall meter, the server's own sensor, or the GPU energy counters in Kepler and NVIDIA's DCGM exporter. The script reads vLLM's counters, catches unit mistakes, and prints a filled-in form link or an email. It sends nothing itself.
- The worksheet can show dated supplier guidance and add matching questions to a request. The catalogue starts empty. Public notes have no effect on the numbers.
- We tested our long-prompt correction on new readings from one GB300. Our formula alone is again about 3 times too low on prompt energy for mixture-of-experts models, and the correction helps it. It does not help the default estimate, which already runs high, so no estimates change. See [GB300 validation](reports/GB300%20validation.md).
- Worksheet method 1.1.0 adds **Inside a broader total**. Cite a cloud statement without entering its amount. The service stays in the break-even calculation and supplier request. Existing reviews keep the same results.
- **Estimates for nine hosts now cover the places they could run in.** We had placed all Nscale requests in Norway. It reports active sites in five countries, so its central grid figure rises from 28 to about 160 gCO2e/kWh, with a range of 28 to 422. Together now includes Sweden, DigitalOcean includes Canada, and SambaNova includes Japan. Cloudflare, Databricks, Modal, Novita and Baseten now use a worldwide mix in place of a US one, because none of them says a shared request stays in the US. No disclosure grade changes. The lowest location grade is now described as "country, or a list of sites", because it never meant that a company runs in only one country.
- **The router now picks a provider for one of 17 models, down from two.** One pick was Mistral's EU address, which we had placed in France. Its docs say it uses several data centres in EU and EFTA countries, so its central grid figure rises from 41 to 214 gCO2e/kWh. DeepInfra now counts US sites only (334 to 381), because its site says the shared service runs there. Venice (416 to 395) and Alibaba's Singapore address (497 to 395) now use a global mix with a wider range, because both can run requests in several parts of the world. No disclosure score changes.
- The [location research notes](research_notes/Inference%20site%20locations/README.md) now cover all 27 hosts and 11 model makers.
- **Groq moves up to 5th among hosts, from 6 to 14 points.** Its docs describe a header on each reply that names the data centre used, so its location grade goes from 1 to 3. Nebius estimates now include Israel, which its supplier list names. Nebius and Crusoe have clearer sources, with no grade change.
- New [research notes](research_notes/Inference%20site%20locations/README.md) list where 12 hosts say they run, with a source for each row. We checked each quote against its page.
- `grams-report --procurement` writes an offline [worksheet](REPORTING.md) to reconcile one billing month. Load a supplier statement, check for overlap and save the evidence as JSON or CSV. When a figure is missing, see what would reach an internal review trigger.
- Download a draft request, blank statement and private reply log for one supplier. The buyer guide includes a proposed RFP schedule and reporting-period references. Nothing is sent.
- The worksheet can calculate a conditional maximum for a dedicated deployment with documented power, duration, overhead and grid limits. It rounds up to the next milligram and keeps facility overhead separate.
- The [buyer log and serving receipt specification](REPORTING.md) includes a local JSON Lines checker for retries, corrected readings, partial coverage, split regions and shared idle electricity.
- A new [disclosure study](docs/evidence.html) compares advance serving locations and facility overhead. The [decision table](docs/reporting/decisions.csv) separates exact, noisy, combined and late reports, with untested fields left blank. The first [measured factor preview](docs/reporting/factors.csv) includes busy MLPerf runs and overlapping windows on one research server. It keeps idle electricity visible. Production routes and estimates are unchanged.
- The rankings show how many applicable fields have public evidence and how many companies report energy through an API. Hosts and makers keep separate counts and unchanged scores. The index exposes both in `summary.coverage_by_role`.
- Supplier exports now keep provider token counts, cache gaps and a separate source coverage file. Four missing values had shifted the embodied and combined estimates, PUE, matching and model columns in the provider CSV. Generate the CSV again from the original report before using those columns.

- **Corrected Baidu's figures.** The index showed its 2023 emissions and water use as 2025. For 2025 they are 781,831.8 tCO2e location-based, 693,053.2 tCO2e market-based and 1,547,476.4 tonnes of water. Its grades do not change. Zero grades for Tenstorrent, Perplexity, StepFun, Novita AI and xAI are now confirmed on pages our check could not open before.
- The calibration leaderboard now shows tests on readings we did not fit in their own table, apart from the data behind our GPU formula. The dataset catalogue says how each dataset was used. No estimate changes.
- The site is easier to use with a keyboard or screen reader. Disclosure grades are read out, wide tables scroll from the keyboard, small grey labels have enough contrast, scrolling respects reduced motion, and company names stay readable on a phone with large text. CI now checks every page in a browser against WCAG 2.2 A and AA rules.
- Contributing now starts with a short "Your first change" guide, and you can ask a question with its own issue form.
- `USAGE.md` says which Python names, commands and JSON formats stay stable. `CONTRIBUTING.md` says what to do about a bad release, and a daily check compares the public site with `main`.
- Every file in `data/` has a licence row, and both packages now include the Apache-2.0 text.
- The citation file has a DOI. The package and citation descriptions now lead with disclosure and testing, and the label page no longer asks which provider emits less.
- **OpenTelemetry totals now say what they left out.** `summary()` reports `spans_skipped` and `skipped_models`. Closed models are skipped by default, so a total of zero could look like no emissions.
- When you rank endpoints by price or speed, the first one is no longer called the "conservative upper-bound pick" unless it has the lowest upper bound.
- Security: the report cache is readable only by you, redaction covers more key formats (GitHub fine-grained, GitLab, Slack, Groq, Hugging Face, xAI, npm and JWT), trace uploads stop at 32 MiB, and a crafted model name can no longer stall a report. `SECURITY.md` explains three advisories in dashboard packages.
- Contributors can rebuild every generated file with one command, `python3 scripts/regenerate.py`. The release script now runs it and the tests before it tags, and updates the dashboard's version too.
- You can now email gramly.research@gmail.com to share a meter reading or ask about the research in private. The meter reading form no longer requires a public source.
- **Generation speeds now come from OpenRouter's airline benchmark (CC BY 4.0).** The old figures came from a source without an open licence. Speeds fill in calls your logs do not time. For a typical coding call, the middle estimate rises about 3% across the 18 models covered. Gemini 4 Neon, GPT-5.2 and GPT-5.2 Codex have no open figure, so their untimed calls rise by about a third and get a wider range.
- List prices are refreshed to 25 December 2026. GLM-5.2 input was $0.007 per million tokens and is now $0.62. When the cheapest host's price looks implausible, we use the model maker's own. Withdrawn models keep their last price.
- Claude Opus 5.6 and Sonnet 5.6 now have prices, and are assumed to be the same size as Opus 5.5 and Sonnet 5.5.
- The dashboard's approval prompt now shows the whole shell command, file or edit before you allow it, and makes hidden characters visible. It used to cut commands at 140 characters and show only the path of a file change.
- The calculator page now says correctly that the dashboard saves usage only unless you choose to save text.
- The monthly disclosure watch now opens an issue and saves its page record to a branch, with a link to open the pull request. Its old pull request step needed a permission the repository does not grant. It also reads files up to 64 MB, where it used to compare only the first 8 MB.
- Added a statement on funding, conflicts and AI use, and a no-warranty notice covering grades and estimates as well as software. Both are in `GOVERNANCE.md` and linked from the README and the rankings page.
- **The router now makes no pick when moderate server load alone could reverse it.** The lead must be larger than 2.23 times, the spread of our readings at moderate load. The calculator's comparison uses the same rule. The audit result stays at no pick for 15 of 17 models, because the other two leads are 2.38 and 2.48 times. Pairs with non-GPU chips are not checked, because we have no load readings for them.

### Features

- **router:** make no pick when moderate server load could reverse it (c78320f)
- **reporting:** reconcile inference bills and test the value of disclosure (8d2abbb)
- **reporting:** track inference inside broader cloud totals (fdff35e)
- **reporting:** show evidence and questions for matched supplier services (a15ffd9)
- **server-meter:** check a supplier's energy-per-token claim against a meter (5c55a8d)
- **server-meter:** guide and tool for sharing a meter reading (ac0e92a)
- **disclosure:** score makers on the models people use (4be584d)
- **estimator:** add an optional GPU count setting (59618cf)
- **advisor:** say what skipping a request on a shared server saves (b6e6678)
- **disclosure:** show how each host runs and where the electricity goes (9025cbe)
- **sources:** list host labels and their quotes for review (b9a8b07)
- **site:** put every page in a sidebar menu (c2adcf2)
- **providers:** expand service catalogue and guard specialist estimates (388cdae)
- **disclosure:** rank eight more hosts and qualify execution assumptions (8c00cb4)
- **research:** validate and export dated host engineering evidence (e85d81f)
- **estimator:** show recurrent cache recomputation sensitivity (2c7f400)
- **cli:** print a terminal summary from npx gramlyai without Bun or Python (73865c3)
- **dashboard:** show the range across server loads before any single figure (26282a2)
- **factors:** publish energy per request as one JSON file for other tools (d4a7776)
- **bench:** measure your own LLM server at idle and under load (90da6cb)
- **npm:** publish as @gramly/cli and keep gramlyai as a forwarding package (feb0321)

### Fixes

- **disclosure:** report the monthly watch through an issue and a branch (d141ceb)
- **dashboard:** show the whole command or edit before approval (7b013bb)
- **model-speeds:** use a source link that opens (c350541)
- **security:** make the report cache private and redact more key formats (f75fcfc)
- **web:** fix accessibility defects and check the site in a browser in CI (5404016)
- **web:** keep company names readable on a phone with large text (a811453)
- **reporting:** force https on supplier source links (7e9f0e5)
- **ci:** handle a usage refresh that changes nothing (0370272)
- **methodology:** guard routing decisions and distinguish energy evidence (bc1fd3e)
- **site:** read the company name from its own row in the browser check (528f7e2)
- **estimator:** show how often our ranges hold readings we did not fit (cebc0cd)
- **router:** show how well we rank two GPUs on one model (fb1af5f)
- **disclosure:** show how far one wrong grade moves the rankings (a1885cd)
- **site:** resolve E2E UX, SVG, dark-mode, metadata and nav issues (2d4ad7b)
- **site:** enforce 44px touch target on mobile menu section links (28ea929)
- **site:** add aria-label to datacenter icicle cells (5dc271e)
- **site:** match icicle aria-label to visible cell text (7773464)
- **site:** set aria-label only on hidden icicle cells (1baf9a1)
- **disclosure:** distinguish API estimates from allocated GPU readings (252463c)
- **reporting:** regenerate evidence checksum after integration (a139617)
- **dashboard:** time replies as grams-report does so both give one total (f4a89e4)

### Data

- **model-speeds:** use open benchmark speeds and refresh list prices (e75e36c)
- **disclosure:** correct Baidu's 2025 figures and confirm Tenstorrent's zero grades (a701476)
- **disclosure:** confirm Perplexity's zero grades on its trust centre (ca437e0)
- **disclosure:** confirm StepFun's and Novita AI's zero grades (7c483fe)
- **disclosure:** confirm xAI's zero grades (caeeeb5)
- **grid:** use balancing-area figures for three US zones (361870b)
- **disclosure:** grade every company by three written rules (7e03d81)
- **disclosure:** rank Neuralwatt and GreenPT as inference hosts (6908735)
- **provider-zones:** cover every country a host says it runs in (9645b72)
- **provider-zones:** use a worldwide mix for five hosts with unknown routing (8981985)
- **disclosure:** raise Groq's location grade and add site research (07e6471)
- **provider-zones:** correct where four companies run shared requests (19b05f4)
- **sources:** cite company reports and size recent Grok models (6b03ae8)
- use the global grid mix for Claude Platform on AWS and grade seven models (7fab6cf)
- **provider-zones:** use the global grid mix for Anthropic's own API (7dfbb02)

## [0.13.0] - 2026-12-25

- Contributors can check the sources behind disclosure grades on a local page with `python3 scripts/source_review.py serve`. It shows each grade, its quote and a link to the passage, and saves who checked it. `check` tests whether each quote is still on its page. No grade has been checked by a person this way yet.
- **"Delete saved text" in the dashboard now also deletes the prompts, replies and attributes kept in traces.** They used to stay. If you used the button before, use it again. Chat transcripts that pi saves in its own folder are separate files and stay.
- Traces from different programs can reuse the same span ID without replacing each other's spans.
- Dated model IDs with a maker, such as `openai/gpt-5-2025-08-07`, now get the price and size of the undated model in Python too. The JavaScript fallback already did this.
- **Estimates for models under 7B parameters are much lower.** They used an older formula that gave a 1.2B model twice the energy of an 8B one. They now use the same formula as larger models. Typical error on 392 readings from one H100 falls from 3.6 to 1.7 times. On 12 whole-server runs of GPT-J (6B), the average goes from 2.9 to 1.0 times the reading, counting all four beams. It is worse, about 3.7 times too low, for a 3B model that one benchmark spread over eight GPUs. No model in the calculator menu changes.
- Tested the default against 637 GPU readings of 13 small models on an H100, with predictions frozen first. It is typically off by 1.6 times for models of 7B parameters and over, and by 3.6 times below that, where it is too high and ranks sizes poorly. It also understates how much long prompts add. No estimates changed. See `reports/SweetSpot GPU validation.md`.
- **The router now says how easily server load could reverse its pick.** It gives the extra energy per token the top endpoint's server would need to lose its lead. In the [router audit](reports/Router%20baseline%20audit.md), the median lead disappears at 1.09 times, and no lead survives comparing a quiet server with a busy one. The rule for recommending an endpoint has not changed. The MCP comparison tool returns the same check.
- The advisor and OpenTelemetry output now give CO2e for busy, moderate and quiet servers, as reports and labels already did.
- **Two new studies test our assumptions. No estimates change.** [Hourly grid variation](reports/Hourly%20grid%20variation.md) compares our annual grid figures with a year of hourly readings in 16 zones. [Request patterns](reports/Request%20patterns.md) compares the calculator's starting request with real ones from Azure and BurstGPT.
- Added a [short server test](studies/server_meter/SHORT_TEST.md) for anyone with a metered eight-GPU server: three readings in an afternoon, with our predictions frozen in advance.

### Features

- **disclosure:** let people check sources and record decisions (4116306)
- **router:** report how much server load could reverse a pick (a9cb89a)

### Fixes

- **dashboard:** delete text kept in traces and separate reused span IDs (78e8150)
- **estimator:** use the dense formula for models under 7B (54c2758)

### Data

- **grid:** compare annual grid figures and default requests with real records (1d3b7eb)

## [0.12.0] - 2026-12-25

- **The status line now shows two server loads instead of one middle figure.** For example, `CO2e 0.4-2.7 g on busy servers, 11-59 g on quiet ones`. Providers do not publish the load, and it moves the result more than anything else. `--no-range` still prints one figure, now marked as the default scenario.
- **Chat in the dashboard now needs a project folder.** Start Gramly with `GRAMLY_WORKSPACE` set to its path. Chat used to work in whichever folder you started from. It also can't change Gramly's own files any more.
- Labels and the report's terminal summary also lead with the busy, 20-user and quiet cases. The old middle figure is called the default scenario. No default estimates changed. The label spec is now 1.1.0, so label hashes change too.
- Reports, the dashboard and the procurement export separate models with published sizes from closed models whose sizes we guessed. The new field is `by_size_basis`, and the export schema is now 1.3.0.
- Estimates warn when their modelled energy and speed need more power than the GPUs allow. At the default load this affects Mixtral 8x7B, Gemma 4 26B and the two Qwen3 30B models. The result is in `implied_gpu_power_share`.
- **The dashboard no longer writes to pi's `models.json`.** With Ollama running, it replaced your Ollama settings there. If the file had comments, which pi allows, it replaced the whole file. An Ollama entry added by an earlier version stays until you remove it.
- Saving an API key stops with an error if pi's `auth.json` can't be read. It used to overwrite the file.
- Shell commands in chat receive only a fixed list of environment variables. Names such as `DATABASE_URL` used to get through.
- Labels, the MCP server and the procurement export now give a range for embodied emissions. Their low and high totals used to add the same middle value to both ends. Some label comparisons that used to show a clear gap now overlap.
- Python and the JavaScript fallback now treat the same providers as local, including `oss`, `vllm` and `lm-studio`. One call the fallback can't estimate no longer stops the rest of an import.
- The dashboard starts its Python estimator without a host name lookup. On some Macs the lookup took over 8 seconds, so the dashboard silently used its JavaScript fallback.
- Server operators can now freeze a prediction before reading the meter with `scripts/ingest_meter_export.py --predict`. The registry keeps it with the reading and rejects one made after the run. There is also an issue form for meter readings. We still have no operator readings.
- Meter readings are now scored per average request, so the registry requires `n_requests`. A long window used to look like one request with an enormous context. The registry was empty, so no published result changes.
- The README says the load ratios apply after removing the 11% idle allowance, and links the v0.11.0 archive.

### Features

- **presentation:** lead with server load and separate guessed model sizes (d007c2f)
- **calibration:** freeze predictions before a meter reading (22b0abe)

### Fixes

- **dashboard:** protect pi settings, limit chat access and add embodied ranges (3bbb248)
- **dashboard:** start the estimator without a host name lookup (09bb06b)

## [0.11.1] - 2026-12-25

- **Regenerate earlier browser labels.** The label page added embodied milligrams to operational grams and passed the grid weights in the wrong order. It also used single-node settings for large clusters. Downloads now give the two components separately, the meter energy, source dates and the serving assumptions. Use `grams-label --endpoint-tag` to reproduce a regional preset.
- **Reimport sessions estimated with the dashboard’s JavaScript fallback.** It reported embodied milligrams as grams, omitted facility overhead from Wh and mixed up grid intensities and weights. The dashboard now uses the same meter conversion as the browser calculator. Reimport checks the estimator version even for unchanged logs. Existing sessions remain available until a successful import. Sessions whose original logs have been deleted cannot be reimported and keep their earlier figures.
- The JavaScript fallback now scales custom sizes from the published size of a benchmarked model. It previously applied the custom size to the benchmark too, which could move the estimate by more than 30 times. It also keeps listed model IDs such as `openai/gpt-chat-latest` intact, so they retain their price and size class.
- The calculator, labels and usage reports use the listed cache-read price. When it is missing, they use the full input rate specified in the price file. The browser previously assumed a 90% discount. Google Vertex region mappings, provider-specific chips and hardware lifetimes now follow the Python estimator.
- **Refresh procurement exports that use disclosure tiers.** Rankings, labels and procurement now use one weighted rubric. The history applies it to each review’s original criteria. No company received a new grade in this update.
- Rankings now link directly to each dated grade and show points, weights, rank ranges and incomplete reviews. The index adds pages checked for 98 zero grades. Five companies retain 15 earlier grades after incomplete rechecks. The monthly watch keeps these checks open and preserves its baseline when provider data is incomplete.
- The routing audit separates rankings from the paired decision rule. Offline replay checks the published headline and every report row. The meter importers reject contradictory verdicts, incomplete windows and invalid readings before calculating energy.
- Explicit commands passed to `scripts/no_network.py` now run in the caller’s directory. This keeps dashboard tests in `app/` even when there are other checkouts under the repository root. Local coverage reports now use the same 100% threshold as CI.

### Fixes

- **estimator:** align emissions and disclosure scores across tools (388c288)
- **estimator:** scale custom sizes from the benchmarked model (802a8d6)

## [0.11.0] - 2026-12-25

- Energy per request now needs an actual figure from the company. Saying "10x more efficient" is not enough, so Nebius, Cerebras and Groq lose their point. Crusoe goes to 2 because it published joules per token with the boundary and prompt length. Mistral gets 1 for its CO2e per Le Chat response, and SiliconFlow gets 1 for a figure in its Hong Kong listing filing.
- Rechecked 94 zeros for PUE, carbon accounting and water across 35 companies. ByteDance gains a point for PUE and one for accounting, both from its Chinese CSR reports. 15 zeros could not be confirmed because a company page would not open, and their notes now say so. Many other notes are corrected or more specific.
- Added three NVIDIA chips to pick by hand: the RTX PRO 6000, H100 NVL and A100. Each has a few measurements, but not enough for a default, so no default estimates changed.
- Added 21 more chips to pick by hand, including the H200 NVL, L40S, L4, Gaudi 2 and 3, MI350X, Kunlun P800 and Jalapeno. Most have no measured energy per token, so the ranges are rough and come from spec sheets and listing sites. No provider uses them by default.
- Added a `draft_model` option for speculative decoding with a separate small model. In the one study we use it goes from 28% less energy to 56% more, so the range is wide. EAGLE's range now goes up to 1.30 times, because it cost 30% more on one summarisation test.
- Added `tool_wait_share` to the estimator for an agent on its own server. Give it the share of time spent waiting on tools and it adds the idle energy.
- Fixed the procurement export (`grams-report --procurement`). It split each model's CO2e and cost between providers by number of calls, so a provider with a few large calls looked much too small. Each provider now gets the total of its own calls. Prompt tokens, cache writes, cache hit rate and saved percentages were empty or 0 and are now filled in, and `saved_usd` is gone because it was always empty. If you have an old export, run it again.
- The status line says when some calls could not be estimated. Before, it could show 0 g when nothing had been estimated.
- Copilot CLI checkpoints now count only the new cache and reasoning tokens in the dashboard, and a second session in the same log file is no longer skipped.
- Shell commands in the dashboard chat can no longer read your home folder outside the workspace. Tools installed in unusual places in your home folder may stop working there. A timeout or cancel now stops everything the command started, and output is limited to 10 MB.

### Features

- **disclosure:** require an actual energy figure and add three NVIDIA chips (3d742b5)
- **calibration:** add 21 opt-in 2026 accelerators and load-regime helpers (0f62f9b)

### Fixes

- correct the procurement export and confine the chat shell (dc7d7ad)
- **calibration:** correct the draft model range and drop the regional idle option (446f31d)

## [0.10.0] - 2026-12-24

- The dashboard now saves usage only when you import sessions. Saving the text of your conversations is a choice, off by default. You can delete one session, or all saved text, from the Sessions page. Text imported by earlier versions stays until you delete it. Chats and traces run through the dashboard are still saved with their text.
- A hardware point now needs a chip the company names and says it runs in its own service or data centres. Saying what a model can run on, or what it was trained on, is not enough. Cohere, NVIDIA and StepFun lose their point. Alibaba, Baidu, Cerebras, Groq, Meta, Nebius and OpenAI keep theirs with a better source.
- Rechecked the grades of 0 that count the most: location, hardware, model size and energy per request. Nine were wrong because the company had published something we missed. Alibaba gives total and active sizes for Qwen4-Max, which moves it from 11th to 1st among makers. Azure, Baidu, ByteDance, MiniMax, Mistral, Moonshot, Perplexity and Tencent each name a chip they use, so they gain one hardware point. The energy zeros were searched in groups and none changed.
- The disclosure changelog said tier F was below 10%. The cutoff is 15%, and the report now says so.
- Each rank now shows how far it moves when we halve or double our weights. Hosts mostly stay close to where they are, but makers can move a lot. The ranges are in the data files too, as `rank_low` and `rank_high`.
- Checked every quote behind a grade against its source. 56 of 154 did not match on the first pass: some pages had changed or blocked our script, and many were our own summary where the company's words should be. They now quote the source and link to the right page. AI21 loses its location point and Venice AI its hardware point because we found no page that supports them. Crusoe and Nscale lose a PUE point because a design target is not a measured average. Tencent gains a point for water, which we had missed. Baidu and NVIDIA now use their latest reports.
- The rankings now score each maker on its current main model, and older and other models keep their own dated rows. Before, a maker could keep points for a model it had replaced. Meta, ByteDance and StepFun lose their size points because we found no size published by the maker for Muse Wonder, Seed2.1 Pro or Step 5. Mistral's 2025 footprint figure moves to Mistral Large 2, the model it was measured on.
- Checked the grades that count the most against their sources. Six locations relied on OpenRouter, which breaks our rule that a company has to publish it itself. StepFun and Venice AI say it on their own pages, Tencent drops to 1, and NVIDIA, SiliconFlow and Tenstorrent drop to 0.
- Corrected a note in the estimator. The server power slope of 1.36 comes from two points of a sweep, and a fit of all five gives 1.26. No estimates changed.
- Added an experimental load model, in a report only. Given measured throughput, it beats constant power at every load on the metered server (typically 1.03 times off on later hours, against 1.06) and with 20 steady users (1.23 against 1.32). No estimates changed.
- Tested whether a busy-server correction transfers to a system it has not seen. It cuts the typical error from 3.9 to 1.6 times, but makes one of six systems worse.
- The light load report explains why the same server is quoted as about 32, 11 and 46 times the default.
- Added two Chinese chips to the calculator and estimator: Huawei's Ascend 950PR and Alibaba's Zhenwu 810E. Nobody has published measured energy for either, so the ranges are wide, come from spec sheets, and are not used in any provider default. The chip list is now grouped by maker.
- Every provider on the data page now has a logo, or its initial where we have no openly licensed one. The tier labels on that page are readable again.
- Estimates now show three reference cases for server load (busy benchmark servers, 20 users on an H100 server, and a quiet H100 server), with no probability assigned, in the calculator, usage report, dashboard, command line and MCP server. Each applies the range of meter readings seen at that load. The default numbers have not changed.
- Calculator comparisons say how much busier or quieter a server would have to be to change the result.
- Added simple baselines to the light-load report. On the metered server, assuming constant power is typically off by 1.06 times on later hours when throughput is known, and by 1.32 times with 20 steady users. No estimates changed.
- Revised the measurement pilot before any real run. Windows last at least 15 minutes, nine commissioning runs are excluded, known and forecast throughput are scored separately, and a method must beat constant power in every block.
- Rewrote the titles and text on every page of the site in plainer words, including the disclosure tier labels and the notes in `data/boundary_gaps.json`. The figures have not changed.
- The methodology defines idle, incremental, allocated and startup energy.
- Accuracy figures now come from one results file, and tests fail if a page disagrees with it. The 95% interval of 2.4 to 6.0 now sits beside the average it describes: 3.8 times, weighting each of six systems equally. No estimates changed.
- The router's 0.85 threshold is described as a modelled score that has not been calibrated against measured outcomes. It was called a confidence threshold before.
- The README cites the v0.9.0 archive.

### Features

- **estimator:** show busy, moderate and light server cases (01cfb75)
- **pilot:** score every model against constant power (731362d)
- **site:** give every provider an icon and add two Chinese chips (2cb6e8a)
- **validation:** test an experimental server load model (8671107)
- **disclosure:** rank makers by their main model and recheck sources (017198e)
- **disclosure:** show rank ranges and quote every source word for word (89b7819)
- **dashboard:** import usage only by default and add delete buttons (ccb68b3)

### Fixes

- **docs:** pair the accuracy interval with its average and check published figures (90f0e79)

### Data

- **disclosure:** correct nine zero grades that companies had published (99b0aad)

## [0.9.0] - 2026-12-24

- Added two checks on busier servers. With 20 users on the metered H100 server, the default gives 0.47 to 1.06 times the reading. On a liquid-cooled B200 rack, the liquid-cooling formula comes within 3% of the rack meter. No estimates changed.

- Compared GPU energy with 24 runs of 12 open models from Tsinghua's October 2026 benchmark. The default is typically off by 1.8 times and tends to be high. The report explains why gpt-oss-120b is about four times too high. No estimates changed.

- Updated a server study to its second version, which remeasured the hardware. The top of the dedicated agent range rises from 3 to 5 times GPU energy, so agent estimates have a higher upper bound. Middle estimates are unchanged.

- Checked InferenceX GPU readings that carry no validation verdict against 123 matched runs that passed. The older watts are 0.98 times the later ones at the median, so they stay in use. No estimates changed.

- Checked the step from GPU power to server power on a second machine. Across four serving engines on a two-GPU H100 server, it gives 0.91 to 1.03 times the server's own sensor.

- Updated the accuracy statement on the site, in reports, in the MCP server and in the dashboard. It now covers 21 busy server runs across six systems, and one lightly loaded server.
- Contributed meter exports must now state the meter type and GPU count. Only external AC meters enter the whole-server table. They are now scored at their stated precision, where before every record was scored as 8-bit.

- Tested whether the batch setting predicts how energy per token falls as users are added. It missed its pass mark on small machines, with the largest errors on Macs.

- Added 659 openly licensed wall-power rows for desktops and small AI computers, kept apart from data-centre results.

- Added a month of metered data from a lightly used LLM server. It used about 88 joules per output token, some 30 times the default estimate over the month (439 of 645 hours had no requests, and it draws 2.5 kW when idle; about 11 times in active hours).

- Added 17 MLPerf power runs. On 21 busy whole-server runs across six systems, the default averages about 4 times the measured energy. GPT-J runs are reported separately because beam search hides the bias.

- The rankings lead with one finding per criterion and group company logos by disclosure level. Bar widths show each criterion’s weight, so the filled share is the score. Order either list by score or by one criterion, or select a logo to open that company’s evidence.

- The research page opens with how many meter readings fell inside our range and compares four estimators on the same 18 runs. The calculator leads with the range and plots the same request on other providers. The energy gallery ranks all 49 models on one chart.

- Returning visitors now fetch updated styles, chart code and company logos when those files change.

- The site uses a neutral light palette and the dashboard’s charcoal and mint in dark mode. Company logos identify all 45 ranked companies across the chart, rankings and disclosure tables.

- The website opens on separate disclosure rankings for inference hosts and model makers. Explore eight criteria, check company sources and compare estimates with meter readings on the research page. Saved calculator links still work. The [usage guide](USAGE.md) covers local reports, dashboard setup and integrations.
- The energy gallery, power map, comparator and calibration page moved to `docs/lab/`. Existing links redirect there.
- Eight provider entries now explain which routing assumptions remain unverified. Estimates are unchanged.

### Features

- **site:** lead with disclosure rankings and measured energy comparisons (cefbc4d)
- **site:** show company logos and match dashboard colours in the rankings (948d886)
- **rankings:** fit the chart on phones and open company details from logos (dc2569f)
- **site:** lead four pages with their finding and draw ranges as charts (2b630a9)
- **validation:** fix the load scaling rule before scoring (15be2e3)
- **validation:** report the load scaling test, which failed (764421f)
- **validation:** check InferenceX power readings without a verdict (8ef51e8)
- **validation:** compare GPU energy with Tsinghua's benchmark (5dd3502)

### Fixes

- **site:** refresh cached ranking styles, chart script and company marks (4ec80cd)
- **docs:** state measured accuracy from all runs and tighten meter exports (e65aff9)
- **agents:** use version 2 of the Blackwell server study (54debdb)
- **validation:** address measurement review findings across PRs 58-67 (e75777c)

### Data

- **mlperf:** score the default against all 35 public LLM power runs (7fc3eb0)
- **orfeo:** compare the default with a lightly loaded metered server (435334e)
- **power:** add small-machine wall power and a server sensor sweep (4946f45)
- **power:** check the GPU to server conversion on a second machine (4ba49f0)
- **power:** add a 20-user load test and a liquid-cooled rack (407742b)

## [0.8.0] - 2026-12-23

- Reports show what the estimate excludes. The dashboard shows how different size assumptions affect closed-model totals.
- Compare predictions with whole-server readings and submit paired meter results. The default range missed all six power-limited tests.
- Compare model energy estimates and review disclosure data for 45 companies.

## [0.7.0] - 2026-12-19

- Added Qwen3 Coder models, typed Python interfaces and citation metadata.
- Improved keyboard access and contrast on the website and dashboard.

## [0.6.0] - 2026-12-18

- Added SDK response adapters, a Claude Code status line and imports for OpenCode and pi.

## [0.5.0] - 2026-12-18

- Use the full private startup link to open the local dashboard. Reimport sessions to include Claude subagents and Codex response records.
- **Compatibility** CLI JSON retains per-estimate provenance. Updated grid weights can change midpoint estimates.

## [0.4.0] - 2026-12-13

- Added offline usage reports for Claude Code and Codex.
- **Compatibility** Updated cache handling, input checks, zone ranges and task acceptance.

## [0.3.0] - 2026-12-05

- Added dense model benchmarks, routing-aware estimates for mixture-of-experts models and more calculator models.

## [0.2.0] - 2026-12-04

- Added hardware-specific estimates, context scaling, uncertainty ranges and facility power assumptions.

[Full historical notes through 0.8.0](https://github.com/fiacrerougieux/gramly/blob/739e4a9d0ebfd4044afe810a62910f6f291939e2/CHANGELOG.md)

### Migration notes (from `0.1.x` to `0.2.0`)
1. **`data/provider_zones.json` `btm_power` → structured `btm`:**
   - The boolean `"btm_power": true` key on provider entries is replaced by a zone-scoped `"btm"` object (`{"zones": [...], "f_btm": [lo, hi], "ef_lifecycle": [lo, mid, hi], "ef_direct": [lo, mid, hi], "fuel": "..."}`).
   - `token_carbon.provider_btm(provider) -> bool` remains backward-compatible (returns `True` whenever `btm` or legacy `btm_power` is present). Use `token_carbon.provider_btm_spec(provider)` and `token_carbon.blend_zone_intensity(grid_entry, spec)` for structured blending.
   - `router.EndpointScore` retains `btm_power: bool` and adds `btm_blended: bool` (True only when at least one candidate zone falls inside `btm["zones"]`).
2. **`data/inferencex_power.json` schema:**
   - Replaced flat pooled per-model dicts (`j_per_out_token_p10/med/p90`, mixed `hardware` lists) with `{"aliases": {...}, "models": {id: {"ix_model": ..., "rows": [...]}}}` where each row is strictly single-`gpu_family`, single-`precision`, single-`scenario`, with `gpu_j_p10/p25/p50/p75/p90`, `it_j_p10/p25/p50/p75/p90`, and binned median speed curves `curve_gpu` / `curve_it`.
3. **`token_carbon.energy()` parameters:**
   - Replaced `prefill_ratio` with `cached_in_tokens`, `prefill_mfu`, `cache_read_fraction`, `l_star`, and `l_kv`. Legacy constants `PREFILL_RATIO_BAND` and `PREFILL_TO_DECODE_RATIO` remain exported for callers importing them.
4. **`Footprint.provenance` keys:**
   - All existing keys (`grid_live_zones`, `grid_total_zones`, `grid_live_share`, `pue_source`, `quant_source`, `quant_bits`, `quant_widened_to_16bit`, `energy_source`, `has_empirical_benchmark`, `lca_scope`) are preserved.
   - New keys added: `pue_class`, `energy_tier`, `energy_basis`, `hardware_class`, `hardware_source`, `hardware_multiplier`, `inferencex_run_id`, `inferencex_scenario`, `operating_tps`, `streamed_speed_sensitivity_j`, `model_size_source`, `context_prefill_mult`, `context_decode_mult`, `uncertainty_method`, `btm_blended`.
   - `pue_source` may now be `"class:<pue_class>"` in addition to `"published"`, `"user"`, and `"default_band"`.
   - `energy_source` now reports the tier label (`"tier1_empirical_exact"` … `"tier5_parametric_h100_fallback"`) instead of static `"parametric_h100"`.
