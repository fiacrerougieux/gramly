# Neoclouds and chip hosts: PUE, accounting, water and embodied zeros

All pages accessed 24 December 2026. Scope: only the zero cells for `pue`, `accounting` and `water_embodied`.

**Result: no grade changes. All 16 zeros stay at 0.** Several notes need updating, because the companies now publish more than our notes say (all of it design figures, targets or pledges).

| Company | Criterion | Current | Proposed | Confidence | Evidence URL |
|---|---|---|---|---|---|
| Crusoe | pue | 0 | 0 | High | [2025 Climate Risk Report, PDF p. 11](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6a10e919bc459cb90c97b0b6_Crusoe_2025%20Climate%20Risk%20Report.pdf) (design 1.31, Abilene) |
| CoreWeave | pue | 0 | 0 | High | [FY2025 10-K, PDF p. 12](https://s205.q4cdn.com/133937190/files/doc_financials/2025/q4/CoreWeave-Inc-FY25-10-K-7.pdf) |
| CoreWeave | water_embodied | 0 | 0 | High | [Data center development page](https://www.coreweave.com/ai-data-center-development) (pledge to report) |
| Nscale | pue | 0 | 0 | High | [Service overview](https://www.nscale.com/service-overview) (target 1.1 to 1.15) |
| Nscale | water_embodied | 0 | 0 | High | [S-1/A, 12 Nov 2026 (mirror)](https://www.boardroomalpha.com/sec/nscl-s-1-a-2026-11-12-0001193125-26-458722) |
| Groq | pue | 0 | 0 | Medium-high | [groq.com](https://groq.com/about/) (nothing found) |
| Groq | accounting | 0 | 0 | Medium-high | [groq.com](https://groq.com/about/) (nothing found) |
| Groq | water_embodied | 0 | 0 | Medium-high | [groq.com](https://groq.com/about/) (nothing found) |
| Cerebras | pue | 0 | 0 | High | [424B4 prospectus (Stifel copy)](https://www.stifel.com/prospectusfiles/PD_9290.pdf) (no PUE) |
| Cerebras | water_embodied | 0 | 0 | High | [Oklahoma City blog](https://www.cerebras.ai/blog/okc) (words only) |
| SambaNova | pue | 0 | 0 | Medium-high | [SambaManaged release](https://sambanova.ai/press/sambanova-launches-first-turnkey-ai-inference-solution-for-data-centers-deployable-in-90-days) (no figure) |
| SambaNova | accounting | 0 | 0 | Medium-high | [Argyll Q&A](https://sambanova.ai/blog/argyll-qna) (a partner's cloud) |
| SambaNova | water_embodied | 0 | 0 | Medium-high | Nothing found |
| Tenstorrent | pue | 0 | 0 | Low-medium | Main site could not be read |
| Tenstorrent | accounting | 0 | 0 | Low-medium | Main site could not be read |
| Tenstorrent | water_embodied | 0 | 0 | Low-medium | Main site could not be read |



## Crusoe: does the latest report give an operational PUE?

### Takeaway
No. Crusoe now gives a site-specific figure, 1.31 for Abilene, but defines it as an expected value from design and engineering models. The grade stays 0.

### Cited Findings
- 2025 Climate Risk Report (PDF created 22 May 2026), PDF p. 11: "ABILENE STARGATE CAMPUS* Annualized Design PUE → 1.31" and "Annualized Design WUE** → 0.00016". [Source](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6a10e919bc459cb90c97b0b6_Crusoe_2025%20Climate%20Risk%20Report.pdf)
- The same page defines the PUE: "This is the expected average PUE over a full year based on the facility's design, engineering models, local climate data, and expected operating load." This wording settles measured versus designed. [Source](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6a10e919bc459cb90c97b0b6_Crusoe_2025%20Climate%20Risk%20Report.pdf)
- Its footnote: "Annualized design figures for the Abilene Data Center Campus are for the full 8-building campus, of which two buildings are currently in operation and six are under construction." [Source](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6a10e919bc459cb90c97b0b6_Crusoe_2025%20Climate%20Risk%20Report.pdf)
- 2025 Impact Report (current PDF created mid-September 2026), PDF p. 21: "Our data centers are designed for an annualized PUE of 1.2–1.4, well below the industry average of 1.54.* Our 2026 Project Sustainability Requirements tighten that target to 1.1–1.25." [Source](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6aa975443d2a8405e214f067_Crusoe_2025_Impact%20Report2_web_optimized.pdf)
- Its GRI 302-3 row, PDF p. 62: "PUE (Power Usage Effectiveness) used as proxy: data centers designed for annualized PUE 1.2–1.4". [Source](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6aa975443d2a8405e214f067_Crusoe_2025_Impact%20Report2_web_optimized.pdf)
- The 2024 report also gave a design average, 1.2 to 1.3 (PDF p. 18; stale). [Source](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/68710273a71bb7c11049ba28_Crusoe_Impact_Report_2024.pdf)

### Inferences
- Suggested note: "Design figures only: 1.31 for Abilene (2025 Climate Risk Report), 1.2 to 1.4 across designs. Defined as expected, not measured."
- The design WUE of 0.00016 covers cooling for the IT load only and gives no unit on that page. It is not a fleet total.

### Gaps
- No PUE found for the Iceland or Norway sites that serve Crusoe Cloud.
- **Outside the assigned cells, worth a check:** Crusoe's existing `water_embodied` 1. The report's water section gives an estimate for one generic 200 MW facility, not a fleet total. The figures also conflict: the [blog summary](https://www.crusoe.ai/resources/blog/crusoes-2025-impact-report) says "approximately 910,000 gallons" a year, and the current PDF (p. 27) says "estimated to be approximately 2 million gallons per year". I did not check whether that 1 rests on other evidence, such as embodied emissions.

## CoreWeave: do its filings or site give PUE or water?

### Takeaway
No values. CoreWeave has a new, specific pledge to report water by portfolio and by site. That is a pledge, so 0 stands, but the cell should be rechecked in 2027.

### Cited Findings
- FY2025 10-K (filed 2 March 2026), PDF p. 12: "We work with our data center partners to track Power Usage Effectiveness ("PUE"), enabling us to collectively measure how efficiently data centers use energy. We are collecting the necessary PUE data with the aim of reducing both operating costs and indirect emissions." [Source](https://s205.q4cdn.com/133937190/files/doc_financials/2025/q4/CoreWeave-Inc-FY25-10-K-7.pdf)
- The same section: "We are committed to responsible water consumption." No volume follows. [Source](https://s205.q4cdn.com/133937190/files/doc_financials/2025/q4/CoreWeave-Inc-FY25-10-K-7.pdf)
- Development page (site last published 21 December 2026): "We will report annual water withdrawals, discharge and consumption across our portfolio in aggregate and at the site level for self-built facilities, distinguishing measured data from estimates." [Source](https://www.coreweave.com/ai-data-center-development)
- McLennan County page: "Reporting is a forward commitment; a project-specific publication timetable has not been established in this draft." [Source](https://www.coreweave.com/ai-data-center-development/mclennan-county-tx)
- Kenilworth page describes water by comparison only: "The one-time fill is roughly equal to two days of water used for an 18-hole golf course." [Source](https://www.coreweave.com/ai-data-center-development/kenilworth-new-jersey)
- Q3 2026 10-Q names reporting duties: Pennsylvania's annual energy and water reports "beginning July 1, 2027", and semiannual reports to the New Jersey Board of Public Utilities. It gives no PUE or water values. [Source](https://s205.q4cdn.com/133937190/files/doc_financials/2026/q3/CoreWeave-Inc-10-Q-Q3-2026.pdf)

### Inferences
- The golf course comparison has no number, covers one site and is a design expectation, so it is not a fleet total.
- Likely trigger for a change: the first portfolio water report, or the 2027 state reports.

### Gaps
- No CoreWeave SB 253 or SB 261 report turned up in one search. I did not check the California regulator's docket.

## Nscale: does any site have a measured PUE or water figure?

### Takeaway
No. The IPO filings, which our notes do not mention, define PUE but give no value. All published PUE numbers are targets or projections.

### Cited Findings
- S-1 (18 September 2026) and S-1/A (12 November 2026): PUE appears twice in each, in the glossary and here: "our data centers are strategically located in low‑cost power markets and are designed to deliver lower PUE relative to peers." No number. [S-1 mirror](https://www.boardroomalpha.com/sec/nscl-s-1-2026-09-18-0001193125-26-395475); [S-1/A mirror](https://www.boardroomalpha.com/sec/nscl-s-1-a-2026-11-12-0001193125-26-458722); [SEC index](https://www.sec.gov/Archives/edgar/data/2110365/000119312526458722/0001193125-26-458722-index.htm)
- S-1/A on water at Glomfjord: "This system recirculates coolant within a sealed environment, reducing water usage." No volume. [Source](https://www.boardroomalpha.com/sec/nscl-s-1-a-2026-11-12-0001193125-26-458722)
- S-1/A on emissions: "We are currently evaluating Scopes 1 and 2 GHG emissions from our facilities and data center operations". No inventory published. [Source](https://www.boardroomalpha.com/sec/nscl-s-1-a-2026-11-12-0001193125-26-458722)
- Blog (17 November 2025): "Our projections target Glomfjord operating at around 1.1." [Source](https://www.nscale.com/blog/redefining-sustainable-ai-infrastructure)
- Service overview (site last published 14 December 2026): "efficient power and cooling design that targets a Power Usage Effectiveness (PUE) of 1.1–1.15". [Source](https://www.nscale.com/service-overview)
- Sines release: the Start Campus site "targets an industry-leading PUE (Power Usage Effectiveness) of 1.1 and a WUE (Water Usage Effectiveness) of 0". This is the landlord's target. [Source](https://www.nscale.com/press-releases/nscale-start-campus)
- Monarch campus (planned, West Virginia): "Zero drinking water for evaporative cooling". This is not a water total. [Source](https://www.nscale.com/ai-infrastructure/monarch)
- Norwegian filings read: the energy regulator's [decision](https://webfileservice.nve.no/API/PublishedFiles/Download/6c3aaada-b591-47e6-b131-8047670a6867/202521094/3448578) and [licence](https://webfileservice.nve.no/API/PublishedFiles/Download/7c083275-d1db-4075-84ba-fd2f9de44cf1/202521094/3448577) for Narvik (8 December 2025), and the [seawater cooling plan](https://www.narvik.kommune.no/_f/p1/ic10ceebf-27b0-4a5f-88ec-6fe256625887/pla-001-planinitiativ-kjolevannslosning-bjerkvik.pdf). A keyword search found no PUE or water volume.

### Inferences
- Suggested note: "Targets only: about 1.1 projected for Glomfjord, 1.1 to 1.15 for its modular design. The S-1/A (Nov 2026) gives no PUE value."

### Gaps
- SEC pages were cut off in the reader and refused a scripted download, so the filings were read in full on a third-party mirror. Check quotes against SEC before publishing them.
- Companies House: only the first page of the [filing list](https://find-and-update.company-information.service.gov.uk/company/15749408/filing-history) for Nscale Global Holdings was viewed. The accounts PDFs were not opened, so UK energy and carbon reporting is unchecked, not absent.

## Groq: what changed in 2026, and who operates its cloud?

### Takeaway
An independent Groq still operates GroqCloud, after a licensing deal with NVIDIA. Its 2026 disclosures added power capacity but no PUE, emissions, renewable or water figures.

### Cited Findings
- 22 June 2026: "the company's current trajectory began in December 2025, when Groq entered into a non-exclusive licensing agreement with NVIDIA", and Groq is "An independent, U.S.-based company" that "partners with infrastructure and data-center operators worldwide". [Source](https://groq.com/newsroom/groq-raises-usd650m-to-scale-its-ai-inference-cloud-business)
- 17 August 2026: the operator is named as Groq LLC, with funding that "values the new Groq company at $3.5 billion after the prior company exited to NVIDIA for $17 billion in Q4 2025." [Source](https://groq.com/newsroom/groq-closes-usd350-million-series-a-building-the-world-s-leading-ai-inference-cloud)
- 2 December 2026: Sachin Gupta writes as CEO; NVIDIA Groq 3 LPX and Vera Rubin systems are planned for 2027. Adam Winter was CEO in June. [Source](https://groq.com/blog/letter-from-the-ceo-building-the-new-groq-as-the-fast-ai-cloud)
- Capacity now published: "About 54 MW live across 13 data centers." [Source](https://groq.com/about/)
- Closest environmental wording, from the Helsinki release (6 July 2025), is Equinix's: "With its sustainable energy policies, free cooling, and reliable power grid, Finland is a standout choice". This describes Finland, not Groq's supply. [Source](https://groq.com/newsroom/groq-launches-european-data-center-footprint-in-helsinki-finland)

### Inferences
- The 54 MW figure is power capacity. It earns nothing on these three criteria.

### Gaps
- Groq is private, and I found no filing that would force disclosure. The new LLC has published little, so absence rests on its website and searches.

## Cerebras: do its filings give PUE, water or emissions?

### Takeaway
No. The final prospectus and the last two quarterly reports contain no PUE, water volume or emissions figure. There is no 10-K yet, because the company listed in May 2026.

### Cited Findings
- 424B4 prospectus (filed 14 May 2026): a full-text search found no PUE. "Water" refers to chip cooling, facility conditions and natural disaster risk. [Source](https://www.stifel.com/prospectusfiles/PD_9290.pdf)
- 10-Qs of [12 August](https://www.boardroomalpha.com/sec/cbrs-10-q-2026-08-12-0001628280-26-056357) and [12 November 2026](https://www.boardroomalpha.com/sec/cbrs-10-q-2026-11-12-0001628280-26-073494) (mirror): no PUE, facility water or emissions figures. The November one says "we do not control the construction, build out or operations of these third-party facilities."
- Oklahoma City blog (22 September 2025): "Our closed-loop cooling minimizes water use, relying on outside air except on the hottest days." No figure. [Source](https://www.cerebras.ai/blog/okc)
- The next sentence supports the existing `accounting` 1, for one site: "Every kilowatt-hour consumed here is matched with renewable energy added back to the grid." [Source](https://www.cerebras.ai/blog/okc)

### Inferences
- The first 10-K, expected in 2027, is the next document to check.

### Gaps
- investors.cerebras.ai refused scripted access (HTTP 403). The 10-Q of 24 June 2026 was not read.

## SambaNova: is there anything on its own cloud?

### Takeaway
No. The renewable claims on its site describe partners' clouds, not SambaCloud.

### Cited Findings
- PUE appears once in the pages checked, without a figure: SambaManaged will let customers "maximize inference revenue while optimizing Power Usage Effectiveness (PUE)." [Source](https://sambanova.ai/press/sambanova-launches-first-turnkey-ai-inference-solution-for-data-centers-deployable-in-90-days)
- 3 December 2025, on Argyll's UK service: "the UK's first sovereign AI inference cloud — powered by 100% renewable Scottish energy". [Source](https://sambanova.ai/blog/argyll-qna)
- On SCX in Australia: "SCX will deliver onshore AI services powered entirely by renewable energy." [Source](https://sambanova.ai/press/sambanova-powers-the-ai-backbone-for-three-sovereign-ai-providers-across-australia-europe-and-the-u.k)

### Inferences
- An `accounting` 1 was considered and rejected. The claims are about services run by Argyll and SCX, and SCX's is a future statement.

### Gaps
- I found no statement of where SambaCloud is hosted or how it is powered.

## Tenstorrent: is there anything on its own cloud?

### Takeaway
Nothing found, but this is the weakest check. The main site blocked every direct read.

### Cited Findings
- tenstorrent.com returned HTTP 429 to both the page reader and scripted requests, and open.tenstorrent.com showed a browser check. These are unread pages, not absences.
- The [compliance page](https://docs.tenstorrent.com/aibs/compliance.html) was readable. It covers product rules such as RoHS, with no energy, carbon or water figures.
- A search limited to its site surfaced a [quality policy](https://tenstorrent.com/en/quality) about ISO 9001, seen as a search summary only.
- An [ECOBLOX partnership release](https://tenstorrent.com/newsroom/ecoblox-partners-with-tenstorrent-to-drive-aihpc-data-center-growth-in-the-middle-eastafrica-region) mentions renewable sources, again seen as a search summary only. It describes ECOBLOX's sites.

### Inferences
- Five searches, two limited to its own site, found no sustainability report. That supports 0 without proving it.

### Gaps
- Someone should open tenstorrent.com in a normal browser and look for a sustainability or cloud hosting page.

## What was checked

### Takeaway
The zeros rest on full-text keyword searches of company pages and filings, not only on web searches.

### Cited Findings
- 1,039 page addresses were downloaded from company sitemaps and searched for PUE, WUE and gallons or litres of water. Company-specific passes added renewable, emissions, water use and embodied terms.
  - Whole sitemap: [Nscale](https://www.nscale.com/sitemap.xml), [Groq](https://groq.com/sitemap.xml), [Cerebras](https://www.cerebras.ai/sitemap.xml).
  - Selected pages: [SambaNova](https://sambanova.ai/sitemap.xml) (English blog, press, product and resource pages), [CoreWeave](https://www.coreweave.com/sitemap.xml) and [Crusoe](https://www.crusoe.ai/sitemap.xml) (data center, energy, water and similar pages).
- Four Groq posts missing from its sitemap were read separately.
- Reports searched in full: Crusoe's 2023, 2024 and 2025 reports and 2025 Climate Risk Report; CoreWeave's 10-K, annual report and Q3 10-Q; Nscale's S-1 and S-1/A; Cerebras's 424B4 and two 10-Qs.
- Web searches covered each company by name, plus Nscale's UK and Norwegian filings and CoreWeave's California disclosures.

### Inferences
- Keyword searches can miss figures inside images or videos.

### Gaps
- EU data centre energy reporting was not searched for any company.
