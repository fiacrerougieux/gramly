# Larger hosts: PUE, accounting, water and embodied zeros

As of 24 December 2026. All pages were accessed on 24 December 2026 unless stated. "Company document" means the company's own site, report or filing.

| Company | Criterion | Current | Proposed | Confidence | Evidence URL |
|---|---|---|---|---|---|
| Together AI | pue | 0 | 0 | High | [H100 price post](https://www.together.ai/blog/nvidia-h100-price) (1.3 is a cost-model input, not its fleet) |
| Together AI | accounting | 0 | 0 | High | [OpenChatKit post, 2023](https://www.together.ai/blog/openchatkit) ("carbon negative" for one zone, stale, not renewable) |
| Together AI | water_embodied | 0 | 0 | High | [Sitemap crawl](https://www.together.ai/sitemap.xml), nothing found |
| Fireworks AI | pue | 0 | 0 | High | [Sitemap crawl](https://fireworks.ai/sitemap.xml), nothing found |
| Fireworks AI | accounting | 0 | 0 | High | same |
| Fireworks AI | water_embodied | 0 | 0 | High | same |
| DeepInfra | pue | 0 | 0 | High | [Sitemap crawl](https://deepinfra.com/sitemap.xml), nothing found |
| DeepInfra | accounting | 0 | 0 | High | same |
| DeepInfra | water_embodied | 0 | 0 | High | same |
| Databricks | pue | 0 | 0 | High | [Global code of conduct](https://www.databricks.com/legal/global-code-of-conduct), policy language only |
| Databricks | accounting | 0 | 0 | Medium-high | same; a California SB 253 filing may exist but is not yet public |
| Databricks | water_embodied | 0 | 0 | High | same |
| DigitalOcean | pue | 0 | 0 | Medium-high | [Forum answer, 2023](https://www.digitalocean.com/community/questions/environmental-impact-of-digitalocean-hosting) (1.15 from a forum user, not a company document) |
| DigitalOcean | accounting | 0 | 0 | High | [Archived ESG page, Nov 2025](https://web.archive.org/web/20251113191934/https://investors.digitalocean.com/esg/environmental/), no figures |
| DigitalOcean | water_embodied | 0 | 0 | High | same |
| Cloudflare | pue | 0 | 0 | High | [Impact Report 2026](https://cfl.re/impact-report-2026) and [2025 emissions inventory](https://cfl.re/impact-team-emission-inventory-report), no PUE |

**Result: no grade changes. All 16 zeros hold.** Several of the current notes should be reworded, because there is material that a reader could mistake for a disclosure.

## Method and its limits

- For Together, Fireworks and DeepInfra, every URL in the sitemap was requested and its text searched for: PUE, usage effectiveness, renewable, carbon footprint/neutral/free/intensity, sustainability, greenhouse, GHG, Scope 1/2/3, ESG, embodied, hydro, water use, closed loop, net zero, clean energy and WUE. Exception: DeepInfra's individual model pages were left out.
- For Databricks and DigitalOcean the same search ran on selected sections, listed below, because the sitemaps hold about 42,000 and 38,000 URLs.
- The crawl read page text, not images, videos or gated documents. A figure that appears only in an image would be missed.
- SEC EDGAR was not queried, because it asks automated clients for contact details. DigitalOcean's annual reports and proxies were read from its investor-relations file host instead.

## Together AI

### Findings

- **PUE.** The only PUE on the site is a cost assumption: "~$968 for power and cooling (10.2 kW, NVIDIA's DGX H100 maximum, × 1.3 PUE × 730 hours × $0.10 per kWh)". It prices a hypothetical owned server and does not describe Together's sites. [NVIDIA H100 price in 2026](https://www.together.ai/blog/nvidia-h100-price), page modified 7 Dec 2026. Grade 0.
- **Accounting.** "Together also deeply values sustainability and has developed a green zone of the Together Decentralized Cloud which includes compute resources that are 100% carbon negative." [OpenChatKit](https://www.together.ai/blog/openchatkit), 10 Mar 2023.
- The green zone ran on flared gas, not renewables: the GPUs "are powered by Crusoe's Digital Flare Mitigation® (DFM) systems, which utilize flared natural gas". [Together and Crusoe](https://www.together.ai/blog/together-crusoe-reduce-carbon-impact-of-generative-ai), 20 Apr 2023.
- The European expansion post gives no figure: "The partnership leverages 5C's and Hypertec's sustainable data centers and operational expertise to deliver high-performance AI cloud compute with reduced environmental impact." [Together AI expands in Europe](https://www.together.ai/blog/together-ai-expands-in-europe), 12 Jun 2025.
- **Water and embodied.** Nothing found.

### Why accounting stays 0

The 2023 claim is the closest thing to a grade 1. It fails on three counts: it covers one zone and not the company, it rests on avoided methane and not renewable supply, and it is over three and a half years old with no annual restatement. **Rubric gap:** there is no step for a partial or non-renewable "carbon negative" claim.

### Checked

- 724 sitemap pages requested. One returned almost no text (`/models-providers/cohere`).
- [Trust centre](https://trust.together.ai): SOC 2, ISO 27001 and security policies are listed, nothing environmental. Some controls and policies sit behind "View more" and were not seen.
- [Docs index](https://docs.together.ai/llms.txt): no matching terms. Individual docs pages were not crawled.
- Searches for a prospectus or impact report found none.

## Fireworks AI

### Findings

- No PUE, energy, emissions, renewable, water or embodied statement was found in any page read.
- The [home page](https://fireworks.ai/) says "One endpoint, 30+ regions". Its trust centre lists 21 subprocessors, including AWS, CoreWeave and Crusoe, so many facility figures would belong to its suppliers.
- **Context only, not gradeable:** search results tie Fireworks to capacity at Crusoe, Firmus, Era4 (UK) and Forum Edge AI (Dallas). Any efficiency claims there are the suppliers'.

### Checked

- 657 sitemap pages requested; 15 failed. The failures seen were 404s on old model pages.
- [European capacity release](https://fireworks.ai/news/fireworks-expands-european-capacity-nvidia-rubin-blackwell), 3 Nov 2026: read, no energy or environmental terms.
- [News](https://fireworks.ai/news), [regions doc](https://docs.fireworks.ai/deployments/regions), [docs index](https://docs.fireworks.ai/llms.txt): nothing.
- [Trust centre](https://trust.fireworks.ai): nothing environmental. **Not read:** its FAQ page, the document "Security, Privacy, and Compliance at Fireworks", and the request-only certificates.

## DeepInfra

### Findings

- No PUE, energy, emissions, renewable, water or embodied statement was found.
- The nearest text is about reliability: "In a Tier 3 colocation facility with 99.982% uptime SLA, redundant power, cooling, and physical security." [DeepCluster](https://deepinfra.com/deepcluster), undated. It gives no efficiency figure.

### Checked

- 829 sitemap pages (blog, docs, company and top-level pages), no failures. Individual model pages were excluded.
- [Series B page](https://deepinfra.com/series-b), [media centre](https://deepinfra.com/media-center), [18M milestone post](https://deepinfra.com/blog/18m-milestone).
- [Trust centre](https://trust.deepinfra.com): policy titles only. "Physical and Environmental Security Procedure" is a security policy by its title; its contents were not opened.

## Databricks

### Is there an ESG report?

None was found. No Scope 1, 2 or 3 figure, no Scope 2 basis, no water figure and no hardware embodied figure was found in any Databricks document read.

### Findings

- "Databricks is committed to conducting its business in an environmentally responsible way that minimizes adverse impacts." [Global code of conduct](https://www.databricks.com/legal/global-code-of-conduct), PDF dated 13 Dec 2023. Policy language with no figure.
- The third-party code asks suppliers to "minimize environmental impacts within your reach". [Third-party code of conduct](https://databricks.com/legal/third-party-coc), PDF dated 3 Jan 2023.
- Databricks blog posts on emissions (for example [Dow's carbon ledger](https://www.databricks.com/blog/how-dow-built-carbon-footprint-ledger-databricks-accelerate-sustainability-scale)) describe customers' emissions.
- **Context only:** DitchCarbon, an aggregator, also says Databricks has no public emissions data ([profile](https://production.ditchcarbon.com/organizations/databricks), seen as a search extract).

### Watch item: California SB 253

- SB 253 covers US companies with over $1 billion revenue doing business in California. First Scope 1 and 2 reports were due 10 Nov 2026 ([CARB guidance](https://ww2.arb.ca.gov/sites/default/files/2026-09/2026_SB253_Reporting_Guidance.pdf), search extract).
- CARB staff said they aim to post the outcome of submissions within 90 days of the deadline, so around early February 2027 ([October 2026 board transcript](https://ww2.arb.ca.gov/sites/default/files/barcu/board/mt/2026/mt102226.pdf), search extract).
- Databricks is probably in scope by size. That is an inference; no source read confirms it.
- **Recheck in February 2027.** A Scope 2 figure on one basis only would not fit the rubric: grade 2 needs both bases and grade 1 needs a renewable claim.
- The [SB 261 climate-risk docket](https://ww2.arb.ca.gov/approved-comments?entity_id=47456) (all 5 pages) does not contain the name Databricks. A filing under another name would be missed.

### Checked

- All 638 non-careers pages under `/legal`, `/trust`, `/company` and `/security` in the sitemap, no failures. The matches were customer or partner stories and a licence page.
- `/sustainability`, `/company/esg`, `/company/sustainability`, `/company/social-impact`: all 404.
- Blog and resource URLs were screened by title only, not read in full.
- [Trust page](https://www.databricks.com/trust): nothing environmental. **Not read:** the Due Diligence Package it links to.
- Modern slavery and health and safety statements: nothing.
- Searches for a carbon reduction plan, CDP, EcoVadis, SB 253 and SB 261: nothing. Secondary reports up to November 2026 say no S-1 is public.

## DigitalOcean

### Is there an ESG report?

There was an ESG section on the investor site, but it had no numbers, and it is now gone. No Scope 1, 2 or 3 figure, no Scope 2 basis, no water figure and no embodied figure was found.

### The ESG microsite

- The [impact page](https://www.digitalocean.com/impact) still says: "DigitalOcean is working to report to key stakeholders on key Environmental, Social and Governance areas. Learn more at our new ESG microsite."
- Last archived environmental page, 13 Nov 2025: "we have a relatively light environmental footprint. Our primary consumption of resources comes from our energy usage in colocated data centers, facilities and employee travel." It also says "We strive to incorporate sustainability into our business wherever possible, from product development to data center selection." [Archived copy](https://web.archive.org/web/20251113191934/https://investors.digitalocean.com/esg/environmental/). No figures. Copies from May 2023 and July 2025 have none either.
- The live address now returns 404, and the current investor [site map](https://investors.digitalocean.com/site-map/default.aspx) has no ESG section.

### The 1.15 PUE trap

- Two forum answers dated 9 Jun 2023 say its data centers "have a power usage effectiveness (PUE) averaging at 1.15". [Answer 1](https://www.digitalocean.com/community/questions/environmental-impact-of-digitalocean-hosting), [answer 2](https://www.digitalocean.com/community/questions/green-credentials-carbon-environmental-impact-of-hosting).
- Both are by the user "alexdo". The [profile](https://www.digitalocean.com/community/users/alexdo) and answer data show no staff title. The answer cites two DigitalOcean pages. Neither page (the impact page and a 2021 Giving Tuesday post) mentions PUE.
- **Not graded.** It sits on the company's domain but is not a company document. If the author were shown to be staff speaking for the company, it would be a stale grade 1 at most.
- The company's own post mentions PUE with no value: "This helps to improve our Power Usage Effectiveness (PUE) and decrease the environmental impacts of our operations." [5th Gen Xeon post](https://www.digitalocean.com/blog/introducing-5th-gen-xeon-processors), 24 Jun 2024.

### Pledges that do not count

- IPO post: a programme "will be the vehicle to ensure that the footprint of our technology infrastructure is carbon neutral". [DigitalOcean becomes a public company](https://www.digitalocean.com/blog/digitalocean-becomes-a-public-company), published at the 2021 listing. A pledge.
- "We are currently working to determine our carbon baseline". [Announcing DO Impact](https://www.digitalocean.com/blog/announcing-do-impact), 6 Apr 2022. Repeated on [29 Jun 2022](https://www.digitalocean.com/blog/do-impact-reflecting-on-progress-and-the-path-ahead). No baseline was found.

### Filings

- [FY2025 annual report](https://s206.q4cdn.com/265192696/files/doc_financials/2025/ar/FY25-Annual-Report-as-filed.pdf): no match for PUE, renewable, carbon, greenhouse, GHG, ESG, sustainability, climate or metric tons.
- [2026 proxy](https://s206.q4cdn.com/265192696/files/doc_financials/2025/ar/2026-Proxy-Statement-as-filed.pdf): only paper-saving language. The [2023](https://s206.q4cdn.com/265192696/files/doc_financials/2022/ar/digitalocean-holdings-inc-2023-proxy-statement.pdf) and [2024](https://s206.q4cdn.com/265192696/files/doc_financials/2023/ar/digitalocean-2023-proxy_web-ready.pdf) proxies had an ESG section, without figures.
- FY2025 revenue was $901 million (press report), under the $1 billion SB 253 threshold for that year. The company may cross it later. Its name is not in the SB 261 docket.

### Do not use

A template site (canvasbusinessmodel.com) shows a PUE of 1.45 and 210,000 tCO2e for DigitalOcean with no primary source (search extract). Nothing in the company's documents supports it.

### Checked and not read

- Blog, impact, legal, trust, product, resource and press pages from the sitemap, plus forum questions with a matching title: 1,894 pages requested. 106 returned errors or almost no text, mostly forum pages refused for too many requests.
- A slower rerun of 881 of them (every non-blog, non-forum page, plus 88 forum questions about energy, data centres or the environment) had one failure, a 404 on an old article. It found no new figure.
- Tutorials were not crawled.
- The three committee charters, code of conduct and governance guidelines were listed but not opened.

## Cloudflare (pue only)

### Does the latest report give a PUE?

No. The current note cites "Impact Report" without a year; a newer one is out.

- [Impact Report 2026](https://cfl.re/impact-report-2026) (PDF created 22 Dec 2026, covers 2025): no PUE. It says "Cloudflare includes both energy efficiency and carbon intensity in its data center strategic planning" and reports 219.1 GWh for 2025.
- [Emissions Inventory 2025](https://cfl.re/impact-team-emission-inventory-report) (dated 30 Jun 2026): no PUE. Location-based Scope 2 is 73,656 t (network) plus 1,457 t (facilities); market-based is 0.
- Impact Reports 2021 to 2025, and inventories 2020 to 2024: no PUE in the text.

### Why there is none, and why it matters

The 2025 inventory says: "Cloudflare's network energy data includes compute and networking hardware under Cloudflare's operational control. The calculations do not include energy used to power data center facilities (which house PoPs) not owned or controlled by Cloudflare, nor any other equipment colocated in such a facility."

So no PUE is stated as an input, and the inventory leaves out colocation facility energy. As we read it, cooling and power losses in those sites are missing from Cloudflare's Scope 2. This is worth stating next to its accounting grade of 2.

### An assumed PUE exists, in a commissioned study

- "for the cloud functions we use the global average data centre PUE value of 1.55. This is commensurate with the fact that Cloudflare does not own its own datacentres, and works with a range of datacentre partners around the world." [Analysys Mason for Cloudflare, Sep 2023](https://cf-assets.www.cloudflare.com/slt3lc6tev37/25p5KbWP3RwWan5FdVb5ym/d9b3f9a285fe3e7e4972fee797b22ac2/Analysys-Mason-for-Cloudflare-Carbon-Savings-of-ENF-Report-Sep-2023.pdf), PDF page 26.
- **It is assumed, not measured.** It is an industry average chosen by a consultant for a product savings model, and it is not used in the emissions inventory. Proposed grade stays 0, which matches how NVIDIA's use of the Uptime 1.56 average is treated.
- An older blog mentions "our efforts to work with data centers that have superior Power Usage Effectiveness (PUE)", with no value. [The Climate and Cloudflare](https://blog.cloudflare.com/the-climate-and-cloudflare/).

### Gaps

- No CDP response published by Cloudflare was found. That is a search result, not proof that none exists.
- The 2025 Impact Report gives two totals for 2024: 182.89 GWh (GRI table) and 177.89 GWh (SASB table). The 2026 report uses 219.1 GWh in both tables for 2025.

## Suggested replacement notes

- **Together, pue:** No PUE for its sites. A 1.3 in a December 2026 pricing post is a cost-model input.
- **Together, accounting:** No renewable claim or inventory. A 2023 post called one zone, run on flared gas, "100% carbon negative".
- **Databricks, all three:** No ESG report, inventory, PUE or water figure found. Recheck when CARB posts SB 253 reports, expected around February 2027.
- **DigitalOcean, pue:** No company PUE. A 1.15 in 2023 forum answers comes from a user with no staff label.
- **DigitalOcean, accounting:** No inventory or renewable claim. The investor site's ESG page had no figures and has been removed.
- **Cloudflare, pue:** Neither the 2026 Impact Report nor the 2025 inventory gives a PUE, and the inventory leaves out colocation facility energy. A 2023 commissioned study assumes 1.55, a world average.

The current Databricks and DigitalOcean notes say "standalone" report. That wording can drop the word: no figures were found in any format.
