# Western makers: recheck of zero cells (pue, accounting, water_embodied)

All pages accessed 24 December 2026 unless stated. "Not readable" means the page could not be read, which is not evidence of absence.

| Company | Criterion | Current | Proposed | Confidence | Evidence URL |
|---|---|---|---|---|---|
| OpenAI | pue | 0 | 0 (borderline, see section) | Medium | https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf |
| Anthropic | pue | 0 | 0 | High | https://www.anthropic.com/policy/infrastructure |
| Anthropic | accounting | 0 | 0 | Medium-high | https://www.anthropic.com/policy/infrastructure |
| Anthropic | water_embodied | 0 | 0 (projection and pledge only) | High | https://www.anthropic.com/policy/infrastructure |
| xAI | pue | 0 | 0 | Medium | https://www.spacex.com/Mid-South |
| xAI | accounting | 0 | 0 | Medium | https://www.spacex.com/Mid-South |
| xAI | water_embodied | 0 | 0 by the lower-grade rule, but a one-site figure exists (closest call here) | Low-medium | https://www.spacex.com/Mid-South |
| Mistral | pue | 0 | 0 | Medium-high | https://mistral.ai/news/mistral-compute/ |
| Mistral | accounting | 0 | 0 | Medium-high | https://mistral.ai/news/mistral-compute/ |
| NVIDIA | pue | 0 | 0 | High | https://images.nvidia.com/aem-dam/Solutions/documents/FY26-PwC-Assurance-Report-Management-Assertion_SIGNED-FINAL.pdf |
| NVIDIA | water_embodied | 0 | **1** | Medium | https://images.nvidia.com/aem-dam/Solutions/documents/FY26-PwC-Assurance-Report-Management-Assertion_SIGNED-FINAL.pdf |
| Cohere | pue | 0 | 0 | Medium-high | none found |
| Cohere | accounting | 0 | 0 | Medium-high | none found |
| Cohere | water_embodied | 0 | 0 | Medium-high | none found |
| AI21 Labs | pue | 0 | 0 | High | https://crfm.stanford.edu/fmti/December-2025/company-reports/AI21_FinalReport_FMTI2025.html |
| AI21 Labs | accounting | 0 | 0 | High | same |
| AI21 Labs | water_embodied | 0 | 0 | High | same |
| Perplexity | pue | 0 | 0 | Medium | none found |
| Perplexity | accounting | 0 | 0 | Medium | none found |
| Perplexity | water_embodied | 0 | 0 | Medium | none found |

Summary: one proposed change (NVIDIA water_embodied 0 to 1). Three other notes are out of date or wrong even though the grade holds: Anthropic (the primary pledge page is found), xAI (a company water figure exists), NVIDIA pue (the FY26 document should replace FY25).

## Applies to several companies: California SB 253

- The first Scope 1 and 2 reports were due 10 November 2026. [CARB program page](https://ww2.arb.ca.gov/our-work/programs/corporate-ghg-reporting/corporate-disclosure-climate-data)
- That page links guidance and notices but no list of submitted reports, so I could not check who filed or what they reported.
- Law-firm coverage seen only as search summaries says submissions will be made public. One vendor blog says within 90 days. I did not verify either with CARB.
- Press, August 2026: Anthropic said it was working with Watershed "to measure its company-wide footprint" and meet the law; OpenAI said it was "coordinating with its data center partners ahead of the California reporting deadline"; SpaceX did not comment. [Fortune/Bloomberg, 12 Aug 2026](https://fortune.com/2026/08/12/ai-giants-are-quiet-on-climate-in-sign-of-post-esg-wall-street/) (read through a page summariser)
- **Recheck in early 2027.** A filed report with Scope 2 figures could move Anthropic or xAI accounting, and OpenAI accounting (already 1, out of scope here).

## OpenAI

**pue: stay at 0, borderline.**

- Document: "Inference Water and Energy Use", 9 December 2026. [PDF](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf)
- It uses PUE but states no value: "PUE factors are either site-specific or provider-specific" regional averages. (Section 3; the quote is joined across a line break.)
- It does publish total and IT energy side by side: "The mean query uses 2.9 Wh, of which 2.5 Wh is IT energy."
- My inference: 2.9 / 2.5 = 1.16, an implied energy-weighted PUE for the sample. Rounding alone allows about 1.12 to 1.20. The median pair (0.33 and 0.25 Wh) should not be used, since the two medians need not be the same query.
- Why not 1: OpenAI never states a PUE, the ratio is ours, and the data covers "over 27% of our inference fleet capacity" with Codex upweighted. If derived values are allowed, this would be a 1.

Checked, no PUE: the paper and its [web summary](https://openai.com/index/how-much-water-and-electricity-does-ai-use/); [compute campus](https://openai.com/compute-campus/); [Stargate Community](https://openai.com/index/stargate-community/) (20 Jan 2026); [responsible infrastructure](https://openai.com/index/setting-new-standard-responsible-ai-infrastructure/) (5 Nov 2026); [five Stargate sites](https://openai.com/index/five-new-stargate-sites/). /sustainability, /environment, /climate and /transparency returned 404. The project-primrose campus page was seen in the sitemap but not opened.

New in 2026: the November post pledges to "publish site-level water and electricity use". That is a future pledge. Also, press reports OpenAI "has submitted a report of its emissions from energy use and operations to California" but "has yet to disclose its greenhouse gas emissions". [Insurance Journal, 11 Dec 2026](https://www.insurancejournal.com/news/national/2026/12/11/895424.htm)

## Anthropic

**The primary page our notes could not locate is https://www.anthropic.com/policy/infrastructure** ("Data Center Community Commitments"). It is undated; a third-party article says it read it on 28 Nov 2026.

**pue: 0.** The page gives no PUE.

**accounting: 0.** No inventory and no annual renewable claim.
- "Much of that new power is natural gas"
- "in regions with strong renewable resources, we're designing projects that will rely on renewable energy" (future)
- It has joined Frontier, a carbon removal group, with no tonnage given.

**water_embodied: 0.** A pledge and a projection, no reported figure:
- Pledge: "When we announce or expand a site, we plan to share important information like our emissions, local water use, and the number of construction jobs we expect it to create. After a site is up and running, we'll publish key metrics on its impacts each year. These metrics will be verified by an independent third party."
- Claim: "Our data centers require little to no water to operate."
- Projection: "in 2027 we expect all our centers with on-site power generation to use only about as much water as one car assembly plant, or the home water consumption of 10,000 people." Forward-looking, and it covers only sites with on-site generation.

Checked: the page above; [2026 Public Benefit Report PDF](https://assets.claude.com/a9ceec76a54d28d27affffcdab6faf7c142cd587.pdf) (text search for PUE, renewable, emission, carbon, climate, water, energy, electric: no hits); [electricity price post](https://www.anthropic.com/news/covering-electricity-price-increases) (11 Feb 2026); [energy investment post](https://www.anthropic.com/news/investing-in-energy-to-secure-america-s-ai-future) (15 Jul 2025); [$50bn infrastructure post](https://www.anthropic.com/news/anthropic-invests-50-billion-in-american-ai-infrastructure) (12 Nov 2025); sitemap filtered by URL keyword.

**Not readable:** the S-1 on sec.gov (403). A [third-party review](https://azvai.com/en/is-claude-sustainable/) says neither the S-1 (26 Oct 2026) nor the final prospectus (18 Nov 2026) gives emissions, energy or water figures, and that "PUE" does not appear in the S-1. Not checked by me.

## xAI (now part of SpaceX, styled SpaceXSI on its pages)

**water_embodied: the note "No water or embodied figures found" is wrong. Grade held at 0 only by the lower-grade rule.**

- Source: SpaceX's own [Mid-South page](https://www.spacex.com/Mid-South). Undated; press covered its launch on [25 Sep 2026](https://teslanorth.com/2026/09/25/spacexai-mid-south-ai-hub).
- Quote, under "What Colossus uses today": "Colossus I has a hybrid system that uses about 820,000 gallons a day, similar to other industrial users in the area, while Colossus II uses closed-loop cooling and takes only domestic water."
- How it was read: the page draws its text with JavaScript, so I read the text in the page's own script, https://www.spacex.com/4646.700e1702da257739.js (last modified 23 Dec 2026). A plain fetch shows only "SpaceX". The script address will change, so save a screenshot or archive copy before citing.
- For a 1: it is a company-stated volume in current use, and the page addresses both Memphis-area Colossus sites.
- For a 0: the rubric says "fleet total". This is one site, rounded, with no period or method, and Colossus II has no number. NVIDIA's company-wide water total is also held at 0 for not isolating data centres. I was unsure, so I propose the lower grade. The coordinator should decide this one.
- Not gradeable: the $360 million recycling plant ("up to 10 million gallons a day", "~3.64 billion gallons" a year kept in the aquifer) is planned. The Arizona figure ("up to 10 ac-ft per year") is a full build-out projection.

**pue: 0.** No PUE in the Memphis or Arizona text in that script.

**accounting: 0.** No inventory or renewable claim. The page covers turbine controls and local NO2, not CO2e. The Arizona text says additional solar "will permit" daytime renewable use, which is a future statement.
- Context, not a grade: press says xAI's Southaven permit application gives more than 6.4 million tons of greenhouse gases a year for 41 turbines. That is permitted potential, not reported emissions, and I did not open the application.

Also checked: SpaceX [EU prospectus](https://content.spacex.com/cms-assets/FINAL_Documents%20and%20Updates/SpaceX%20-%20EU%20Prospectus%20(Approved%20by%20Bafin)%20-%20June%205,%202026.pdf) (5 Jun 2026) and IPO roadshow. Text search of the prospectus found no "power usage effectiveness", "gallon", "greenhouse" or "Scope 2". Its text layer is garbled with doubled words, so this is weak evidence of absence.

**Not readable:** every x.ai page tried returned 403 (home, /colossus, /memphis, /memphis/info, /memphis/fact-v-fiction). Search summaries of those pages show only the recycling plant's planned capacity and no PUE. The SpaceX S-1 on sec.gov also returned 403.

## Mistral

**pue: 0.** No value for any Mistral site.
- A Mistral policy paper asks for "Energy efficiency (PUE <1.3)" as a criterion for public support. That is a policy proposal, not its own performance. [European AI playbook](https://europe.mistral.ai/whitepaper.pdf)

**accounting: 0.**
- Closest text: "minimizing environmental impact through the use of decarbonized energy." [Mistral Compute, 11 Jun 2025](https://mistral.ai/news/mistral-compute/). This is a launch description with no share, year or figure, so it does not count.
- The [lifecycle study](https://mistral.ai/news/our-contribution-to-a-global-environmental-standard-for-ai/) (22 Jul 2025) covers one model, recommends a location-based approach, and has no company Scope 2 total and no PUE. It is already credited under water_embodied. It is now 17 months old. Mistral promised to update its environmental reports; I found no update.

Checked: the pages above, [Mistral Compute product page](https://mistral.ai/cloud/compute/), [regional inference post](https://mistral.ai/news/regional-inference-open-models-new-compute/), /report/, /industry/energy/, /about/, legal.mistral.ai, sitemap filtered by URL keyword, English and French searches, and a search limited to Mistral's domains.
**Not readable:** trust.mistral.ai (loads by JavaScript, no text returned).

## NVIDIA

**water_embodied: propose 1, medium confidence, on embodied emissions rather than water.**

- "Scope 3 Category 2: Capital goods 954,865" mtCO2e, fiscal 2026 (27 Jan 2025 to 25 Jan 2026). [FY26 assertion and PwC report, 5 Jun 2026](https://images.nvidia.com/aem-dam/Solutions/documents/FY26-PwC-Assurance-Report-Management-Assertion_SIGNED-FINAL.pdf)
- Definition: "Indirect emissions from capital goods that NVIDIA acquires, includes external purchases and inventory for internal use."
- The [FY26 Sustainability Report](https://images.nvidia.com/aem-dam/Solutions/documents/NVIDIA-Sustainability-Report-Fiscal-Year-2026.pdf) (table p. 30) gives the same figure, with 570,175 for FY25 and 200,483 for FY24.
- Why 1: our Cloudflare row earns a 1 for "Part of Scope 3 for 2024, including bought equipment", and Crusoe's 1 also rests on Scope 3 with embodied carbon. This is the same kind of figure, and it was reviewed by PwC.
- Weakness: it is spend-based and does not say how much is data centre hardware. If that is disqualifying, NVIDIA stays at 0 and the Cloudflare row needs the same test.
- Not higher: nothing is per request. The HGX H100 and B200 footprints are per product.
- Water alone would still be 0: "Water withdrawal 451,297" m3 is company-wide with no data centre split. The report adds that FY26 water values "are not comparable to prior-year data".

**pue: 0.** The FY26 document confirms NVIDIA still uses an industry average: "For overhead emissions at colocated data centers: An average PUE value was applied, based on the industry average reported in the Uptime Institute, Global Data Center Survey Results 2024."
- The 1.56 value is stated in the [FY25 PwC document](https://images.nvidia.com/aem-dam/Solutions/documents/FY25-PwC-Assurance-Report-Management-Assertion_SIGNED-FINAL.pdf), not the FY26 one. Our note should cite FY26 as the current basis.
- "PUE" does not appear in the FY26 Sustainability Report text. Search summaries of NVIDIA blogs show PUE values for product generations (about 1.25 Blackwell, 1.1 Vera Rubin), which are design figures, not its own fleet.

New since June 2026: [SB 253 disclosure](https://www.nvidia.com/content/dam/en-zz/Solutions/csr/FY26_NVIDIA_SB253_Disclosure.pdf) (6 Nov 2026) repeats Scope 1 and 2 and adds no PUE or water. The [2026 carbon market disclosure](https://www.nvidia.com/content/dam/en-zz/Solutions/csr/2026_NVIDIA_VCMDA_Disclosure.pdf) has no PUE either.
**Not checked:** NVIDIA's CDP response. NVIDIA says it is on CDP.net; I did not obtain it, and it could contain water by facility type.

## Cohere

**All three: 0.** No PUE, inventory, renewable claim, water or embodied figure for its own operations.

- Its [efficiency primer](https://cohere.com/research/papers/efficient-ai.pdf) discusses AI's energy and water use in general and gives nothing for Cohere.
- Context, not a grade: a [Government of Canada statement](https://ised-isde.canada.ca/site/ised/en/strategic-response-fund-cohere-compute-expansion-project-public-statement), seen only in search summaries, says its compute project may indirectly raise emissions and that Cohere does not operate the facilities.
- Context: [DeSmog, 4 Nov 2026](https://www.desmog.com/2026/11/04/ai-needed-to-produce-more-gas-to-power-more-ai-tech-firm-cohere-says/) reports use of a hydro-powered Bell site. That is the press describing a supplier.

Checked: [trust centre](https://trustcenter.cohere.com/), /about, /security, /solutions/energy-and-utilities, responsible-use docs, blogs on AI efficiency and AI infrastructure, two research pages on efficiency, oil and gas e-book landing page, sitemap filtered by URL keyword, open search and a search limited to Cohere's domains. /sustainability returned 404. Documents behind a request form in the trust centre were not seen; those listed in the part I read are security certificates.

## AI21 Labs

**All three: 0, with direct support.** In its December 2025 Stanford transparency report, AI21 answered the training energy, carbon and water questions by pointing to its suppliers: "each of our compute providers have active sustainability and carbon offset programs specific to their datacenter locations and operations". Stanford scored carbon and water 0. [Report](https://crfm.stanford.edu/fmti/December-2025/company-reports/AI21_FinalReport_FMTI2025.html)

- **Trap:** the same page shows "5 x 10^3 tCO2" and "20 ML water". Those are Stanford's example answers, not AI21 data.
- Its [OECD transparency report](https://oecd.ai/en/transparency/reports/29) answers the environmental risk question with principles and no figures.

Checked: /about, Jamba docs ("responsible and sustainable way", no figure), SOC 2 post, sitemaps (posts, pages, glossary, knowledge, research, resources) filtered by URL keyword, open search and a search limited to AI21's domains. /sustainability, /esg and /trust-center returned 404.
**Not readable:** trust.ai21.com (loads by JavaScript).

## Perplexity

**All three: 0.** Nothing found.

Checked: [security page](https://www.perplexity.ai/hub/security), [docs index](https://docs.perplexity.ai/llms.txt), hub blog and site sitemaps filtered by URL keyword, open searches and a search limited to Perplexity's domains. One candidate post, [The data center moves to your machine](https://www.perplexity.ai/hub/blog/the-data-center-moves-to-your-machine), has no environmental terms. "Welcoming Carbon" is about buying a company called Carbon. /sustainability, /hub/about and /hub/faq returned 404.
**Not readable:** trust.perplexity.ai (loads by JavaScript).

- **Trap:** perplexity.ai/page/... results on AI energy are generated answers about other companies, not Perplexity disclosures.

## Gaps

- SEC filings for Anthropic and SpaceX, all x.ai pages, and three trust centres (Mistral, AI21, Perplexity) could not be read directly.
- SB 253 submissions could not be looked up.
- NVIDIA's CDP response was not obtained.
- UK Companies House accounts and EU data centre reporting were not searched for any company.
- Sitemap checks matched words in URLs, so a figure inside a page with an unrelated address could be missed.
