# Smaller inference hosts: PUE, accounting, water and embodied impact

All pages accessed 24 December 2026. Result: all 18 zeros stand. No company document found earns a grade.

| company | criterion | current grade | proposed grade | confidence | evidence URL |
|---|---|---|---|---|---|
| Baseten | pue | 0 | 0 | high | https://www.baseten.co/sitemap.xml (889 pages searched) |
| Baseten | accounting | 0 | 0 | high | same |
| Baseten | water_embodied | 0 | 0 | high | same |
| Modal | pue | 0 | 0 | high | https://modal.com/sitemap.xml ; false lead: https://modal.com/resources/best-cloud-platforms-rent-l4-gpus |
| Modal | accounting | 0 | 0 | high | https://modal.com/sitemap.xml |
| Modal | water_embodied | 0 | 0 | high | same |
| Venice AI | pue | 0 | 0 | high | https://venice.ai/sitemap.xml |
| Venice AI | accounting | 0 | 0 | high | same |
| Venice AI | water_embodied | 0 | 0 | high | same |
| Parasail | pue | 0 | 0 | high | https://www.parasail.io/sitemap.xml |
| Parasail | accounting | 0 | 0 | high | nearest miss: https://www.parasail.io/blog/neuralwatt-parasail-partnership |
| Parasail | water_embodied | 0 | 0 | high | https://www.parasail.io/sitemap.xml |
| FriendliAI | pue | 0 | 0 | medium-high | https://friendli.ai/sitemap.xml |
| FriendliAI | accounting | 0 | 0 | medium-high | same |
| FriendliAI | water_embodied | 0 | 0 | medium-high | same |
| Chutes | pue | 0 | 0 | high | https://chutes.ai/sitemap.xml |
| Chutes | accounting | 0 | 0 | high | same |
| Chutes | water_embodied | 0 | 0 | high | same |

The evidence URL for an absence is the page index that was searched, not a page that states the absence.

## Method and limits

### What was checked
- 1,890 URLs were requested by script: nearly all from the companies' sitemaps, plus a few guessed pages. 1,878 returned 200. Each page's text was searched for PUE, renewable, carbon, CO2, emission, scope 1/2/3, hydro, geothermal, solar, wind power, litres, water, embodied, life cycle assessment, kWh, MWh, energy, electricity, environmental, climate, net zero, footprint, MW and GW. Matches were then read in context. A second, stricter search covered the raw HTML, including embedded page data.
- Each company's full-text docs file was searched the same way.
- Public GitHub organisations were searched by code search for "renewable energy", "power usage effectiveness", "carbon footprint" and kWh: basetenlabs, modal-labs, veniceai, parasail-ai, friendliai, chutesai, rayonlabs. No relevant result. The kWh hits were answer files for a model evaluation, certificates, lock files and client code; they were judged by file name, not opened.
- Web searches were run for each company by name.
- A `/sustainability` page was tried for all six. All returned 404.

### What was not read (not counted as absence)
- Documents held behind access requests in trust centres (SOC 2 reports, policy packs, Baseten's "Regional Deployments" and "Cloud Compute Providers").
- Model listing pages, Baseten author and library pages, text inside images, PDFs, videos, and social media posts.
- A few JavaScript-only pages, named under each company.

## Baseten

### Takeaway
All three zeros stand. Baseten says it runs across 20+ clouds and uses third-party infrastructure providers.

### Cited findings
- "Customer acknowledges that Baseten may deploy and operate compute, networking, storage, and hardware resources from third-party cloud service providers, GPU and hardware suppliers, data center and colocation operators, and chip developers" (agreement page shows 27 August 2026) [Marketplace agreement](https://www.baseten.co/baseten-cloud-marketplace-agreement/)
- "Baseten runs on more than 90 clusters across 20+ clouds" (page shows 2 November 2026) [OpenAI partnership post](https://www.baseten.co/blog/baseten-openai-partnership/)
- The trust centre lists AWS and Google Cloud as compute subprocessors, and recent additions SharonAI, Neysa and Buzz HPC. The visible page has nothing on energy or PUE. [Trust centre](https://trust.baseten.co/)
- False lead: "Carbon" on Baseten pages is a product name (Blaxel's sandbox infrastructure). [Announcing Carbon](https://www.baseten.co/blog/announcing-carbon/)
- An undated GPU comparison post explains TDP and electricity cost in general terms. It gives no Baseten figure. [GPU comparison](https://www.baseten.co/blog/comparing-gpus-across-architectures-and-tiers/)

### Checked
Sitemap pages (blog, resources, articles, legal, products, inference engineering book), [full docs text](https://docs.baseten.co/llms-full.txt), trust centre, GitHub.

### Inferences
- Baseten mostly or wholly uses other operators' sites, so it may have no PUE of its own to report. I found no sentence saying outright that it owns no hardware.

### Gaps
- Gated trust centre documents were not read.

## Modal

### Takeaway
All three zeros stand. Modal pools GPUs rented from many clouds. Its comparison guides quote other companies' PUE and renewable figures, which must not be credited to Modal.

### Cited findings
- "We aggregate GPU demand across consumers and GPU supply across providers" (24 February 2025) [GPU utilisation guide](https://modal.com/blog/gpu-utilization-guide)
- Modal calls its GPU reliability post "a guide for fellow travelers renting hyperscaler or neocloud cards" (28 December 2025) [GPU health](https://modal.com/blog/gpu-health)
- The trust centre lists AWS, Google Cloud, Azure and Oracle as cloud hosts. Updates add CoreWeave and Moonlite AI (11 December 2026), several others including Civo (13 May 2026) and Lambda (7 May 2026). [Trust centre](https://trust.modal.com/)
- False lead: "Published reference PUE figures include 1.16 for FR-PAR-2 , 1.45 for FR-PAR-1 , and 1.24 for PL-WAW-2". These are Scaleway's sites, not Modal's. [L4 guide](https://modal.com/resources/best-cloud-platforms-rent-l4-gpus)
- False lead: "Crusoe reports renewable electricity matching for Crusoe Cloud". This is about Crusoe. [Research labs guide](https://modal.com/resources/best-gpu-clouds-ai-research-labs)
- Outside these criteria: a post of 8 December 2026 measures energy per call of GPU kernels on NVIDIA VR200 and B300, with savings such as "up to 20% less energy". It is a kernel benchmark, not fleet accounting. It may matter for the energy-per-request criterion. [Reprogramming Rubin](https://modal.com/blog/reprogramming-rubin)

### Checked
Sitemap pages (blog, legal, customers, products, changelog, GPU glossary), [full docs text](https://modal.com/llms-full.txt), trust centre, GitHub, and 16 `/resources/` guides that are missing from the sitemap.

### Gaps
- `/resources/` has no index page (404), so there may be more guides than the 16 found by search.
- `security.modal.com` (a guessed address) did not respond. A few `/runtime/` pages and one simulator are JavaScript-only and were not read.

## Venice AI

### Takeaway
All three zeros stand. Venice uses a mix of its own-run models on rented GPU servers and outside inference providers.

### Cited findings
- The subprocessor list describes Akash as "GPU servers for models Venice runs itself", and lists 26 inference providers, including Baseten and Parasail (last updated 23 December 2026). [Subprocessors](https://venice.ai/subprocessors)
- The default model runs on "Venice-controlled or partner GPU infrastructure with zero data retention" (19 May 2026) [Agentic chat](https://venice.ai/blog/agentic-chat-is-now-live-on-venice)
- Stale but consistent: requests go to "a pool of GPUs running across a collection of decentralized providers" (18 July 2024) [Privacy architecture](https://venice.ai/blog/venice-ai-privacy-architecture)
- False leads: "emissions" means VVV token issuance; "Gemini 4 Carbon" is a model name; "renewable energy" appears only in example prompts and use-case lists. [Token post](https://venice.ai/blog/introducing-the-venice-token-vvv)

### Checked
Sitemap pages (blog, FAQs, legal, landing pages), [full docs text](https://docs.venice.ai/llms-full.txt), subprocessors, GitHub.

### Inferences
- "Venice-controlled" does not mean owned. The Akash entry points to rented servers.

### Gaps
- `support.venice.ai` returned 404. `help.venice.ai` and `trust.venice.ai` (guessed addresses) did not respond. No separate help centre was read.

## Parasail

### Takeaway
All three zeros stand. Parasail is the only one of the six found saying it owns GPUs, and it also rents. Its efficiency claims have no figure of its own.

### Cited findings
- "Buy + rent. We have our own GPUs and rent from a wide range of providers." (22 June 2026) [Inference commits](https://www.parasail.io/blog/inference-commits-are-broken)
- "We aggregate top AI hardware providers" [Docs welcome page](https://docs.parasail.io/parasail-docs)
- Nearest miss: Neuralwatt "routes compute toward the most energy-efficient hardware, driving more inference out of every watt" (10 June 2026). No energy, PUE, renewable or carbon figure. This is a vague efficiency claim, so 0. [Neuralwatt partnership](https://www.parasail.io/blog/neuralwatt-parasail-partnership)
- "up to 3x better energy efficiency versus traditional approaches" (8 July 2026) describes d-Matrix's Corsair chip, not Parasail's fleet. [d-Matrix post](https://www.parasail.io/blog/parasail-d-matrix-accelerators)
- "Positron's energy-efficient architecture" (19 November 2026) is supplier text with no figure. [Positron post](https://www.parasail.io/blog/parasail-adds-positron-titan)
- Site counts conflict: "Parasail operates 40 data centers across 15 global regions" (6 July 2026) against "26 data centers in 15+ countries" (7 August 2026). [Defensible infrastructure](https://www.parasail.io/blog/defensible-ai-inference-infrastructure), [Multi-region post](https://www.parasail.io/blog/multi-region-llm-deployment-gateway-architecture)

### Checked
All non-model sitemap pages (blog, customers, trust, legal, about), 42 docs pages, [full docs text](https://docs.parasail.io/llms-full.txt), GitHub.

### Inferences
- Because Parasail owns some GPUs, embodied impact is partly its own to report. It does not say who owns the buildings.

### Gaps
- `trust.parasail.io` returned 404. The public `/trust` page was read; documents behind its request form were not.

## FriendliAI

### Takeaway
All three zeros stand. FriendliAI describes itself as working on cloud providers' and partners' GPUs.

### Cited findings
- It partners "with cloud providers including AWS, OCI, and Samsung Cloud Platform on infrastructure to scale globally" (11 May 2026) [SF office post](https://friendli.ai/blog/friendliai-sf-office)
- It "routes paid inference workloads to partner GPUs" and "the partner contributes idle capacity" (12 March 2026) [InferenceSense](https://friendli.ai/blog/inferencesense)
- The trust centre names AWS as cloud provider. The visible page has nothing on energy or PUE. [Trust centre](https://trust.friendli.ai/)
- False lead: "Solar" is Upstage's model name. [Upstage customer page](https://friendli.ai/customers/upstage)

### Checked
180 site pages (blog, customers, products, news, pricing), [full docs text](https://friendli.ai/docs/llms-full.txt), trust centre, GitHub.

### Gaps
- Confidence is a step lower because `friendli.ai/models` returned 429 (rate limited), over 600,000 model listing URLs were skipped, and two pages on the promotion site are JavaScript-only (one more returned 404).
- I found no direct statement that it owns or does not own GPUs.

## Chutes

### Takeaway
All three zeros stand. Inference runs on hardware supplied by independent operators, so Chutes has no single fleet to report on. It has not published figures for them either.

### Cited findings
- Confidential models "run on compute supplied by independent operators on the Chutes subnet of the Bittensor network" (page shows 1 November 2026) [Privacy policy](https://chutes.ai/privacy/)
- "a serverless GPU platform running workloads across a network of independent miners and operators" (11 May 2026) [TEE stack post](https://chutes.ai/news/i-built-an-open-source-tee-stack-for-confidential-gpu-compute/)
- The separate compute product says "Run on Chutes' own confidential hosts" (undated). This is not explained further. [Compute](https://chutes.ai/compute/)
- False leads: "emission" means token issuance and "sustainable" means revenue. [Team statement](https://chutes.ai/news/chutes-team-statement/), [Volume to value](https://chutes.ai/news/from-volume-to-value-building-a-sustainable-ai-inference-platform-2/)

### Checked
82 site pages (news, terms, privacy, compute, verify, team), [full docs text](https://chutes.ai/llms-full.txt), the [miner README](https://github.com/chutesai/chutes-miner), GitHub code search on chutesai and rayonlabs.

### Inferences
- The current note, "No PUE disclosure possible without miner facility telemetry", is too strong. Chutes could ask operators to declare it, and it now advertises its own hosts. Suggested wording: "No PUE published. Models run on independent operators' hardware."

### Gaps
- Who owns the "own confidential hosts", and where they are, is not stated.
