# Traffic-weighted grid zones for LLM API carbon estimates (instead of median across candidate zones)

Research date: 2026-12-13. Context: the estimator lists candidate grid zones per provider and takes the median intensity. Audit example: zones at 50/400/800 gCO2e/kWh with 80/10/10 traffic give a weighted mean of 0.8*50+0.1*400+0.1*800 = 160, against a median of 400. This note collects sources and methods for weights.

## 1. Do providers disclose per-region inference traffic, capacity or energy? Finest granularity as of 2025-2026

### Takeaway
No LLM provider (Anthropic, OpenAI, Google, AWS, Azure, OpenRouter hosts) publishes per-region inference traffic or per-region inference energy. The finest public data is (a) Google's hourly-derived CFE% and grid intensity per Google Cloud region (annual aggregate, machine-readable), and (b) Microsoft's per-location data-centre electricity, first published with the 2025 report data tables and extended in 2026 (owned sites only). Neither splits out AI inference. Amazon does not break out AWS emissions. I found nothing comparable from Meta. Per-request signals exist only at coarse geography: Anthropic's `usage.inference_geo` ("us" or "global") and the Bedrock inference-profile prefix.

### Cited Findings
- Google publishes, for each Google Cloud region, an annual average of hourly "Google CFE%" plus the average grid carbon intensity (gCO2eq/kWh). The latest year on the page is 2024. The hourly grid-mix and intensity inputs come from Electricity Maps and "have not been assured". Data is on GitHub (GoogleCloudPlatform/region-carbon-info) and as a BigQuery public dataset. "Low carbon" means CFE% of at least 75%, or grid intensity of at most 200 gCO2eq/kWh where CFE% is unavailable — [Google Cloud region carbon](https://cloud.google.com/sustainability/region-carbon)
- Google 2025 Environmental Report (2024 data): global hourly CFE rose from 64% to 66%, and nine grid regions were above 80% CFE. Asia-Pacific stayed at about 12% — [eWeek](https://www.eweek.com/news/google-environmental-report-emissions-ai-clean-energy/); [Google blog](https://blog.google/outreach-initiatives/sustainability/environmental-report-2025/). GreenTech Lead gives a conflicting 64% figure — [GreenTech Lead](https://greentechlead.com/uncategorized/google-2025-environmental-report-ai-driven-growth-raises-emissions-as-company-accelerates-clean-energy-and-net-zero-strategy-52687)
- S&P Global, writing on Google's 2026 report: fleet CFE fell slightly from 66% (2024) to 65% (2025). The article has a chart of CFE across US data-centre grid regions; the page returned 403 to my fetch, so I have no values — [S&P Global](https://www.spglobal.com/energy/en/technology-ai-research-insights/blogs/googles-search-for-power-sustainability-is-yielding-results-but-ai-slows-progress); [Google 2026 report blog](https://blog.google/company-news/outreach-and-initiatives/sustainability/2026-environmental-report/)
- Microsoft first disclosed power consumption and water withdrawal by location in the data tables of its 2025 sustainability report. The 2026 fact sheet has an electricity-by-region table and a per-location data-centre table, covering Microsoft-owned data centres only (not leased capacity) — [2026 Microsoft Environmental Data Fact Sheet](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/msc/documents/presentations/CSR/2026-Microsoft-Environmental-Data-Fact-Sheet-PDF.pdf); [Axios on transparency](https://axios.com/2026/07/10/ai-big-tech-transparency-electricity-water-use); [S&P Global on Microsoft](https://www.spglobal.com/energy/en/technology-ai-research-insights/blogs/microsoft-opens-new-windows-into-renewable-investment-doubling-down-on-decarbonization) (secondary coverage; I did not open the fact-sheet tables myself)
- Amazon does not break out AWS emissions. It publishes a fleet PUE of 1.14 — [Trellis](https://trellis.net/article/ai-threatens-big-tech-clean-energy-agenda/) (secondary)
- Google's Gemini per-prompt study (May 2025 data) puts the median text prompt at 0.24 Wh and 0.03 gCO2e, using market-based emissions. The Google Cloud blog describes applying the "2024 average fleetwide grid carbon intensity". In other words, Google itself uses a fleet average, not a per-region traffic weighting, even with full internal data — [arXiv 2508.15734](https://arxiv.org/html/2508.15734v1); [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference)
- Anthropic API: `inference_geo` takes "global" (the default; "may run in any available geography") or "us". The response `usage.inference_geo` field reports where inference ran. US-only costs 1.1x on Claude 4.6+ models. On Bedrock and Google-managed Vertex the region is set by the endpoint or inference profile instead. On Microsoft Foundry, the "US Data Zone Standard" deployment keeps inference in the US. The Usage and Cost API breaks usage down by inference geo — [Claude data residency docs](https://platform.claude.com/docs/en/build-with-claude/data-residency)
- OpenAI API: regional endpoints `eu.api.openai.com` and `jp.api.openai.com`, fixed per project, with regional processing for some models in the EU, Japan, Australia and India. Regional storage does not imply regional processing. There is a 10% uplift for eligible models released on or after 2026-03-05. ChatGPT Enterprise inference residency covers EEA+CH, US and UAE — [OpenAI data residency guide](https://developers.openai.com/api/docs/guides/data-residency); [OpenAI help](https://help.openai.com/en/articles/9903489-european-data-residency); [OpenAI EU announcement (Feb 2025)](https://openai.com/index/introducing-data-residency-in-europe/)
- AWS Bedrock: geographic cross-region inference profiles (for example US or EU) route only within that geography. Global profiles (`global.` prefix) route to "supported commercial AWS Regions worldwide", where "Amazon Bedrock automatically selects the optimal commercial AWS Region". They cost about 10% less than geographic profiles. CloudWatch and CloudTrail logs stay in the source region, and the docs say nothing about logging the destination region. For IAM, `aws:RequestedRegion` is "unspecified" on the global model evaluation — [Bedrock global CRIS](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html); [Geographic CRIS](https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html); [Supported profiles and regions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html)

### Inferences
- The defensible candidate set comes from residency docs (destination-region lists per Bedrock profile, OpenAI regional endpoints, Anthropic us/global). Weights within the set have to come from proxies. No provider gives them.
- Google Cloud region CFE% and grid intensity are the only provider-published per-region carbon numbers that line up with serving regions (Vertex AI Gemini, and Claude on Vertex). They are a good per-zone intensity source for the Google rows, though they are annual figures and Electricity Maps-based.
- For Anthropic first-party traffic, the default "global" flag means the US cannot be assumed. Users who set "us" collapse the candidate set to US zones. An estimator could read `usage.inference_geo` from responses where available.
- Pricing (a 10% discount for global, a 10% premium for pinned geography) suggests providers value routing freedom. That points to load-dependent routing, not fixed shares.

### Gaps
- I found no per-region or per-site inference energy for Anthropic, OpenAI, xAI or OpenRouter upstream hosts.
- I did not read the per-data-centre CFE table in Google's 2025/2026 environmental report PDF (the per-site table shows CFE%, not MWh), nor the actual Microsoft fact-sheet per-location MWh values. Both are worth pulling directly.
- Bedrock does not document a per-request record of the destination region for global CRIS. CloudTrail fields were not confirmed.
- I found no AWS per-region electricity disclosure. Meta was not checked in a primary source.

## 2. Proxies for weights: capacity (MW), GPU counts, cloud regions, latency/geo-routing, data residency

### Takeaway
The most usable open proxy is Epoch AI's frontier data-centre dataset (CC-BY, CSV, with per-site power in MW, H100-equivalents, owner, users with confidence tags, and address). It allows provider-specific MW-weighted zone shares. It covers only large frontier sites, mostly in the US, and mixes training with inference. Combine it with residency constraints (which zones are allowed) and population or latency arguments (where requests originate) to form a prior, not a point estimate.

### Cited Findings
- Epoch AI Frontier Data Centers Hub (launched November 2025) tracks major AI data centres using satellite imagery, permits and public documents. It reports facility power at about 1.3x IT power, and average draw at about 60-80% of capacity. One page cites 75 sites with about 12 GW IT power; a later page cites 86 sites covering about 44% of global AI compute. Coverage is best for the largest sites in 2024-2028. Licence is CC-BY, and a CSV is available at epoch.ai/data/data_centers/data_centers.csv — [Epoch hub intro](https://epoch.ai/blog/introducing-the-frontier-data-centers-hub/); [Epoch AI data centers](https://epoch.ai/data/ai-data-centers); [Documentation](https://epoch.ai/data/data-centers-documentation)
- CSV columns, as downloaded 2026-12-13: Name, Current H100 equivalents, Current power (MW), Current total capital cost, Owner, Users (with #confident/#likely/#speculative tags), Selected Sources, Project, Current chip types, Investors, Construction companies, Energy companies, Country, Address. There are 101 records — [Epoch CSV](https://epoch.ai/data/data_centers/data_centers.csv)
- My aggregation of the CSV ("Current power (MW)", sites where the provider appears in Users or Owner) — [Epoch CSV](https://epoch.ai/data/data_centers/data_centers.csv):
  - **Anthropic**: about 3,453 MW across 7 sites, all in the US. Colossus 2 in Memphis TN is 1,246 MW (shared with SpaceXAI, Cursor and Reflection, all #confident; Anthropic use from June 2026 per the cited source). Anthropic-Amazon New Carlisle IN is 1,037 MW (#confident). Colossus 1 in Memphis is 340 MW (#confident). Lake Mariner NY is 210 MW (#likely). Amazon Madison and Ridgeland MS (284 and 228 MW) and AWS Berwick PA (108 MW) are #speculative.
  - **OpenAI**: about 3,100 MW across 13 sites. Stargate Abilene TX 824 MW (#confident); Microsoft Fairwater Atlanta GA 636 MW (#likely); Fairwater Wisconsin 369 MW (#likely); CoreWeave Denton TX 262; Microsoft Goodyear AZ 202; Stargate UAE 200 (#confident); Iowa 190; plus smaller CoreWeave sites (TX, VA, ND, NC, Norway).
  - **Google**: about 3,429 MW across 18 sites, all in the US. Pryor OK 368, New Albany OH 333, Columbus OH 303, Bristow VA 238, and Nebraska/Iowa at about 237 each. Most Google DeepMind user tags are #speculative.
  - **Meta**: about 2,540 MW across 14 US sites (Prometheus OH 676).
  - **Microsoft (as owner)**: about 1,677 MW, plus Nebius Finland and Sines Portugal.
- Bedrock geographic and global profiles publish destination-region lists per source region and model. These are the candidate set for Bedrock zones — [Bedrock supported profiles](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html)
- OpenAI regional endpoints use Cloudflare Regional Services, so the processing geography is fixed per project — [OpenAI data residency guide](https://developers.openai.com/api/docs/guides/data-residency)
- Jegham et al. ("How Hungry is AI?") combine API performance data with "region-specific environmental multipliers" (PUE, WUE, carbon intensity) per provider and infer hardware statistically. They note that providers do not disclose inference data. I did not extract their per-provider region and CIF choices — [arXiv 2505.09598](https://arxiv.org/abs/2505.09598v6)

### Inferences
- **MW weights for Anthropic (Epoch, current)**: #confident sites only give Memphis TN (TVA/SERC: 1,246+340) at about 60% and New Carlisle IN (MISO/PJM area; check the zone mapping) at about 40%. Adding #likely Lake Mariner NY (NYISO, low carbon) adds about 7%. Caveats: Colossus 2 is shared, so Anthropic's share of the 1,246 MW is unknown. Training and inference are not separated. Bedrock and Vertex serving for Claude runs in ordinary AWS and GCP regions, which Epoch does not track, including non-US regions.
- **Weighting rule**: share_z is proportional to MW_z × utilisation × p(serving) × confidence weight (for example confident 1.0, likely 0.6, speculative 0.25). Restrict to zones allowed by the request's residency setting. Use H100e instead of MW if hardware generation matters. In practice MW and energy are what map to grid emissions.
- **Latency and demand proxy**: interactive inference tends to be served near users. A demand-side prior (for example API users by region, or internet population by region) can be blended with the supply-side MW prior. I found no provider-published user-geography split for API traffic. That is a gap.
- Other proxies named in the brief (SemiAnalysis datacenter model, Baxtel, datacentermap, utility interconnection filings) were not checked in this pass. SemiAnalysis is paywalled. Utility filings (for example MLGW for Colossus, cited inside Epoch's sources) are the usual primary evidence behind Epoch's MW figures.

### Gaps
- There is no public split of training versus inference capacity by site for any lab.
- There is no public traffic or user-geography split for any API provider.
- OpenRouter publishes which upstream provider serves a model, but I did not find region data for those hosts in this pass.
- I did not check Epoch's methodology page for how "Users" is attributed or for site-level utilisation.

## 3. Does carbon-aware or load-following routing change the answer?

### Takeaway
Google has publicly shifted flexible batch workloads across time and location since 2020-2021, starting with media processing. I found no public evidence that any provider routes interactive LLM inference by grid carbon. Global routing (Anthropic "global", Bedrock global CRIS) is described in terms of availability, throughput and performance, not carbon. Research prototypes show large modeled savings from carbon-aware LLM routing, but these are not deployed provider behaviour. For an estimator, time-varying capacity-driven routing matters more than carbon-driven routing.

### Cited Findings
- Google's carbon-intelligent computing platform shifts "movable" compute between data centres using day-ahead forecasts of grid carbon intensity. The first application was media processing (YouTube, Photos and Drive encoding). The blog notes that privacy and legal limits still constrain placement — [Google blog, May 2021](https://blog.google/outreach-initiatives/sustainability/carbon-aware-computing-location/)
- Bedrock global CRIS: "Amazon Bedrock automatically selects the optimal commercial AWS Region". The page names cost and throughput benefits and makes no carbon claim — [Bedrock global CRIS](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)
- Anthropic "global" is described as "for optimal performance and availability" — [Claude data residency docs](https://platform.claude.com/docs/en/build-with-claude/data-residency)
- Research on carbon-aware geo-distributed LLM serving:
  - Equity-aware geographical load balancing for AI inference (Li, Yang, Wierman, Ren) — [arXiv 2307.05494](https://arxiv.org/abs/2307.05494v2)
  - Green-LLM, multi-objective allocation across data centres — [arXiv 2507.09942](https://arxiv.org/html/2507.09942v2)
  - SLIT, scheduling across TTFT, carbon, water and cost — [arXiv 2505.23554](https://arxiv.org/abs/2505.23554v1)
  - A report of about 51% lower modeled GPU-attributable emissions against round-robin, using WattTime MOER — [arXiv 2608.06188](https://arxiv.org/pdf/2608.06188)
  - A study of the carbon-SLO trade-off — [arXiv 2610.14571](https://arxiv.org/pdf/2610.14571)
  - I saw these only as search snippets, not full texts, so verify the figures before citing.
- Shifting load by average intensity can reduce the emissions allocated to the data centre while increasing total system emissions — [ElectricityEmissions.jl, arXiv 2411.06560](https://arxiv.org/html/2411.06560v2)

### Inferences
- Without disclosed carbon-aware inference routing, assume traffic shares follow capacity and latency. Carbon-aware routing would bias shares towards the low-intensity zones, so a capacity-weighted mean would be conservative (high) if providers did it.
- Routing under capacity pressure (peak US hours spilling to other regions under "global") makes shares vary by hour. That argues for hourly weights × hourly intensities where possible, or at least uncertainty bands.
- Google's fleet-average approach for Gemini (section 1) is a reasonable fallback for providers whose routing is opaque. It is a weighted mean of the fleet, not a median of zones.

### Gaps
- I found no statement from Anthropic, OpenAI or Microsoft on carbon-aware inference placement.
- I found no data on what fraction of "global" traffic leaves the US.

## 4. Methodology: average vs marginal, GHG Protocol Scope 2, hourly vs annual, uncertainty in weights

### Takeaway
For attributional footprinting ("what are this request's emissions"), the standard is location-based average intensity per GHG Protocol Scope 2. The ongoing revision pushes towards the most precise factors available, hourly where accessible, and deliverable grid regions. Marginal factors (WattTime MOER) belong to consequential questions such as shifting or siting decisions, and marginal sources disagree widely. Aggregate across zones with an energy-weighted mean, never a median. Represent weight uncertainty with a Dirichlet prior and propagate it by Monte Carlo.

### Cited Findings
- GHG Protocol Scope 2 revision:
  - The proposed location-based changes include an updated emission-factor hierarchy, a "requirement to use the most precise emission factors accessible" and a new definition of accessible data — [GHG Protocol overview](https://ghgprotocol.org/blog/upcoming-scope-2-public-consultation-overview-revisions)
  - Market-based claims would require hourly matching and deliverable grid regions — [GHG Protocol hourly matching blog](https://ghgprotocol.org/blog/upcoming-scope-2-public-consultation-hourly-matching-and-deliverability)
  - A consultation feedback summary is dated 2026-08-25 — [S2 consultation feedback summary](https://ghgprotocol.org/sites/default/files/2026-08/S2-PublicConsultationSummaryofFeedback-2026.08.25.pdf)
  - An October 2026 update presents Method 1 (hourly, deliverability, incrementality) and Method 2 (the 2015 rules). Final publication is expected in 2027 — [S2 Market-Based Method Update 2026-10-06](https://ghgprotocol.org/sites/default/files/2026-10/S2-Market-Based-Method-Update-20261006.pdf)
- Electricity Maps argues for average (flow-traced) factors for reporting and says marginal factors are not directly measurable — [Electricity Maps on marginal signals](https://www.electricitymaps.com/blog/challenges-of-validating-marginal-signals); [Electricity Maps, optimizing with marginal](https://www.electricitymaps.com/blog/optimizing-electricity-consumption-with-a-marginal-signal-may-not-reduce-its-carbon-footprint). Note that Electricity Maps is an interested party.
- WattTime says marginal rates are appropriate for the consequential impact of load shifting, siting and new renewables — [WattTime average vs marginal](https://watttime.org/?p=1737)
- A comparison of PJM operator marginal data with WattTime found differences that can exceed 1,500 gCO2/kWh — [Electricity Maps](https://www.electricitymaps.com/blog/challenges-of-validating-marginal-signals)
- A 2026 PJM paper argues that a hyperscale campus needs both a consequential signal to schedule and an attributional signal to report. It reports the marginal signal misstating 1 GW ramps in 60-83% of hours — [arXiv 2611.12056](https://arxiv.org/pdf/2611.12056) (snippet only)
- Google's per-region CFE% is computed hourly and then averaged annually. Google's "grid carbon intensity" is the average gross operational intensity (location-based) — [Google Cloud region carbon](https://cloud.google.com/sustainability/region-carbon)
- The ACEEE/DNV primer surveys average and marginal factor sources in the US — [ACEEE 2023](https://www.aceee.org/sites/default/files/pdfs/ssi23/3-127-PHILLIPS.pdf)

### Inferences (method proposal for the estimator)
- **Point estimate**: I_provider = Σ_z w_z · I_z, with w_z as energy shares (traffic × energy per request, × PUE if PUE differs by site). The median is not a sensible central estimate: it ignores weights and is insensitive to the tails that drive the mean. In the audit example it gives 400 against a weighted 160.
- **No information**: with no weights at all, a uniform mean (50/400/800 gives 417) is the maximum-entropy expectation. The median (400) only coincides with it by chance. Report a range [min, max] alongside it.
- **Dirichlet prior on weights**: w ~ Dir(α), with α_z = κ · m_z.
  - m_z is the proxy share (Epoch MW, confidence-weighted, restricted to allowed zones).
  - κ is a concentration that encodes trust in the proxy: for example κ ≈ 2-5 for speculative proxies, and κ ≈ 20-50 where disclosures or residency pins constrain things.
  - κ → 0 with uniform m gives a weak prior. Setting α_z = 1 for all z gives a uniform distribution over the simplex.
  - The mean of I is Σ m_z I_z. Var(I) = (Σ m_z I_z² − (Σ m_z I_z)²)/(κ+1), so the uncertainty band shrinks as κ grows.
  - Sample w and I_z (for example lognormal around the annual intensity, with hourly spread) jointly by Monte Carlo, and report the 5th, 50th and 95th percentiles.
- **Hourly**: where hourly zone intensities exist (Electricity Maps), use the hourly I_z(t) at request time. Annual factors are the fallback, and should be flagged as lower precision in line with the Scope 2 "most precise accessible" direction.
- **Location-based vs market-based**: keep location-based as the default. Report market-based (Google CFE%, PPAs) separately, consistent with the existing contracts layer.
- **Marginal**: offer MOER only as a separate consequential scenario ("what does one more request cause"), not as the default.

### Gaps
- I found no published standard or paper that prescribes Dirichlet weighting for grid-zone allocation. The Dirichlet scheme above is my own proposal, not a cited practice.
- The GHG Protocol's final choice between Method 1 and Method 2 was not confirmed as of October 2026.

## 5. Prior academic work estimating location shares for AI inference

### Takeaway
I found no paper that estimates actual geographic traffic shares for commercial LLM APIs. Existing work either (a) assigns one region or fleet-average factor per provider (Jegham et al.; Google's own Gemini study uses fleet-average or market-based factors), or (b) optimises hypothetical geo-distributed allocation. The closest empirical inputs are Epoch's site-level MW with user attribution and the US hyperscale data-centre emission studies.

### Cited Findings
- Jegham et al. use region-specific PUE, WUE and CIF multipliers per provider, and infer infrastructure statistically because providers do not disclose deployment — [arXiv 2505.09598](https://arxiv.org/abs/2505.09598v6)
- Google's Gemini study applies a fleet-level intensity, not per-region traffic shares — [arXiv 2508.15734](https://arxiv.org/pdf/2508.15734); [Google Cloud blog](https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference)
- Li et al. model geographic load balancing of AI inference and the regional disparities in carbon and water it creates — [arXiv 2307.05494](https://arxiv.org/abs/2307.05494v2)
- "Assessing the Carbon Emissions and Energy Consumption of U.S. Hyperscale Data Centers" (2026) and CATS (a carbon-aware task simulator for AI data centres) are possible sources of site-level energy estimates. I saw them only in search results — [arXiv 2606.05420](https://arxiv.org/pdf/2606.05420); [arXiv 2609.14775](https://arxiv.org/pdf/2609.14775)
- Epoch's "Trends in AI Supercomputers" gives the geographic distribution of AI compute (supply side) — [arXiv 2504.16026](https://arxiv.org/html/2504.16026v2)

### Inferences
- An estimator using MW-weighted, residency-constrained Dirichlet weights would be more rigorous than the literature's typical one-region assumption. It should be documented as a modelled prior, not an observation.
- Validation idea: Anthropic's `usage.inference_geo` and OpenAI or Bedrock regional endpoints give request-level ground truth only at geography level (US vs non-US). They can test whether "global" traffic is mostly US.

### Gaps
- I did not read the full texts of the 2026 arXiv papers (2606.05420, 2608.06188, 2609.14775, 2610.14571, 2611.12056). Their figures come from snippets only.
- I found no work that measures LLM API serving regions via latency or traceroute. That is a possible original measurement, for example timing time-to-first-token from probes in several continents, but I found no prior example.
