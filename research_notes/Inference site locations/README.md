# Inference site locations

Where 12 AI hosts say they run their services, and whether they tie a place to the shared, pay-per-token API. Collected on 27 December 2026 with an AI research tool, then checked. Nothing in Gramly reads these files.

- `sites.csv`: 78 rows of data centres and cloud regions
- `services.csv`: 31 rows linking a service to a place
- `sources.csv`: 67 sources

Hosts covered: AWS Bedrock, Azure, Google Cloud Vertex, Nebius, Crusoe, CoreWeave, Together, Fireworks, DeepInfra, Groq, Cerebras and Cloudflare. The second run below covers the other hosts and some model makers.

`link_strength` says how firmly a source ties the place to the service:

- A: requests run there
- B: requests may run there
- C: the company has a site there, but does not say what runs on it
- D: only a third party says so

## What we checked

We searched for each quote on its source page. The result is in `quote_check_2026_12_27`: 96 were found, 7 were not, and 6 rows have no quote. "Not found" can mean the page needs a browser to load, or that the research tool reworded the text. Check those rows by hand before using them. A quote that was found shows the words are on the page. It does not show that the rest of the row is right.

We corrected three rows:

- CoreWeave does have a shared API. The research said it had none.
- The unnamed Nebius supplier in Canada is Axe Compute Inc.
- The Plano, Texas row had one empty column too many. Its only source is Wikipedia.

We also removed stray markers that the research tool had left inside some quotes.

## What changed in Gramly

- Groq's location grade went from 1 to 3. Its docs describe a header on each reply that names the data centre used.
- Nebius estimates now include Israel. Canada is left out because the province is not given.
- Nebius and Crusoe have clearer sources for the same grade.

No rows were copied from the data centre maps listed in `sources.csv`. They were only checked for their licences.

## Second run

The `second run` folder holds a later, wider search from the same day, checked on 28 December 2026. It covers all 27 hosts and 11 of the 20 model makers. The nine it skipped are xAI, Moonshot AI, Meta, Tencent, Baidu, NVIDIA, StepFun, AI21 Labs and Amazon Nova.

- `services.csv` (109 rows) and `sites.csv` (59 rows), with the same columns as the first run
- `coverage.csv`: what was found for each company
- `counterexamples.csv`: common assumptions about location that turn out to be wrong
- `sources.csv`, `licences.csv` and `verification.csv` (the research tool's own recheck)

All 121 quotes were on their source pages. The other 47 rows have no quote, mostly because nothing was found. "Not found" means the search did not find a location, and Gramly sometimes has a better source: DigitalOcean, Cloudflare and Neuralwatt all publish one.

It changed where Gramly assumes four companies run:

| Company | Before | Now | Why |
|---|---|---|---|
| Venice AI | United States | Global mix | Its supplier list names regions in North America, Europe and Asia, and some suppliers marked Worldwide |
| Alibaba, Singapore address | Singapore | Global mix | Requests can run on global nodes outside mainland China |
| Mistral, EU address | France | EU mix | Its docs say several data centres in EU and EFTA countries |
| DeepInfra | US and Toronto | United States | Its site says the shared service runs in US data centres |

No score changed. The EU mix does not include EFTA countries such as Norway or Switzerland.
