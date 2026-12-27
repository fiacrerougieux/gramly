# Inference site locations

Where 12 AI hosts say they run their services, and whether they tie a place to the shared, pay-per-token API. Collected on 27 December 2026 with an AI research tool, then checked. Nothing in Gramly reads these files.

- `sites.csv`: 78 rows of data centres and cloud regions
- `services.csv`: 31 rows linking a service to a place
- `sources.csv`: 67 sources

Hosts covered: AWS Bedrock, Azure, Google Cloud Vertex, Nebius, Crusoe, CoreWeave, Together, Fireworks, DeepInfra, Groq, Cerebras and Cloudflare. The other 15 hosts and all 20 model makers are not covered yet.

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
