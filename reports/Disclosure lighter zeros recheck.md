# Most zeros hold, ByteDance's two fall

**What we did with it (24 December 2026).** Both ByteDance grades went to 1, and the notes were updated. NVIDIA stays at 0 for water and embodied, because we don't know how much of its total is for data centres. SiliconFlow's energy per request went to 1, and Modal's stays at 0. Crusoe's current report still has the embodied carbon quote behind its 1. The rest of this report is as written before those decisions.

As of 24 December 2026. We rechecked the 94 zero grades that 35 AI model makers and inference hosts hold for PUE (power usage effectiveness), energy or emissions accounting, and water or embodied impact. **We confirmed 76, propose to change 3, and could not confirm 15 because a company page we needed could not be read.** Two of the three changes are ByteDance, whose own yearly reports give a measured average PUE and a renewable share that our notes say do not exist. The third is NVIDIA's embodied emissions, which is a closer judgement. The 15 unconfirmed cells belong to xAI, Perplexity, StepFun, Novita AI and Tenstorrent. They stay at 0 for now, and a page we did not read is never evidence that a figure is absent. Notes at 21 companies need new or added wording even though the grade stays 0. All changes here are proposals for the owner to decide, and `data/disclosure.json` has not been edited.

| Result | PUE | Accounting | Water or embodied | Total |
|---|---:|---:|---:|---:|
| Zero confirmed | 29 | 22 | 25 | **76** |
| Proposed to change | 1 | 1 | 1 | **3** |
| Not confirmed, key page unread | 5 | 5 | 5 | **15** |
| Total | 35 | 28 | 31 | **94** |

**Proposed changes**

| Company | Criterion | Now | Proposed | Quote | Source and date | Confidence |
|---|---|---:|---:|---|---|---|
| ByteDance (Seed) | PUE | 0 | 1 | "2025 年自持数据中心年度运行 PUE（数据中心电源使用效率）为 1.18，优于 1.20 的设计值" (our translation: In 2025 the annual operating PUE of self-held data centres was 1.18, better than the 1.20 design value) | [2025 CSR report](https://gongyi.bytedance.com/report), printed p. 102, 27 April 2026 | High for at least 1 |
| ByteDance (Seed) | Accounting | 0 | 1 | "2024 年字节跳动中国区数据中心绿电占总电量比例超过 35%。" (our translation: In 2024 green power made up over 35% of electricity in ByteDance's China data centres.) | [2024 CSR report](https://gongyi.bytedance.com/report), PDF p. 56, PDF created 6 May 2025 | High for at least 1 |
| NVIDIA | Water or embodied | 0 | 1 | "Scope 3 Category 2: Capital goods 954,865" (mtCO2e, fiscal 2026) | [FY26 assertion and PwC report](https://images.nvidia.com/aem-dam/Solutions/documents/FY26-PwC-Assurance-Report-Management-Assertion_SIGNED-FINAL.pdf), 5 June 2026 | Medium |

**How we sorted the cells.** We count a zero as not confirmed when the researcher's confidence was medium or lower and a page of the company's own could not be read. That rule is ours. For xAI, StepFun and Tenstorrent, the main site itself was blocked or returned almost no text (9 cells). For Perplexity and Novita AI, the unread page was a trust centre, and the rest of the check was fairly thin (6 cells). A stricter reader could move those 6 to confirmed. Three other zeros have medium confidence for a different reason: OpenAI PUE, SiliconFlow PUE and ByteDance water. There the documents were read, and the doubt is about the rubric.

## Four close calls turn on what the rubric means

In each case below we separate what the company published, what we worked out, and what we think.

### ByteDance: 1 or 2

**PUE. Published:** the 1.18 average above, and one named site. For the Douyin-Chindata data centre the report says "年均 PUE 低至 1.13" (our translation: annual average PUE as low as 1.13). The [2024 report](https://gongyi.bytedance.com/report) gives a 1.19 average and 1.128 for the same site.

**Our judgement: 1.** The average is the same kind of figure that earns Alibaba, Tencent and Baidu a 1 in our data. The case for 2 is that the rubric's second step is "per region or site", and Nebius holds a 2 on two sites, "Finland-1 1.20" and "France-1 1.23", with a fleet figure of 1.25 beside them ([Nebius 2025 report](https://assets.nebius.com/assets/79cf11ba-bb23-4cb8-802e-21dc155be31c/Nebius%202025%20Sustainability%20Report.pdf?cache-buster=2026-07-31T14%3A46%3A57.627Z)). ByteDance has one site for 2025, worded "as low as" and shown as a showcase. **What decides it:** whether one named site is enough. If the owner says yes, ByteDance moves to 2. If two or more are needed, it stays at 1 and Nebius is unaffected.

**Accounting. Published:** the 2024 renewable share above. For 2025 the report instead gives a "carbon neutrality rate" of 40% for its China data centres and does not define the term. Separately, TikTok Information Technologies UK Limited files both Scope 2 bases for 2025: 2,611.14 tCO2e market-based and 22,990.49 tCO2e location-based, with 98.58% renewable electricity. The accounts say these "have been reviewed to a reasonable level of assurance by Bureau Veritas" ([Companies House, accounts filed 19 August 2026](https://find-and-update.company-information.service.gov.uk/company/10165711/filing-history), printed p. 13).

**Our judgement: 1.** Nebius's 2 rests on its own company-level Scope 2 on both bases. The TikTok filing is "calculated for the Group only", meaning the UK subsidiary's group. For 2024 that group covered 17 markets, and China, the US and Singapore were not on the list ([Sustainability on TikTok](https://issuu.com/tiktokforbusinesseu/docs/sustainability_on_tiktok), p. 6). The part of the accounts we read, the first 24 of 58 PDF pages, does not mention Seed or Volcano Engine. **What decides it:** whether a subsidiary's inventory can stand for the parent. We found no ByteDance group Scope 1 or 2 total.

Both ByteDance grades cover China only, and the PUE covers only sites ByteDance holds itself. We found no statement that the environmental data in the CSR reports is assured.

### NVIDIA: does bought equipment count as embodied impact?

**Published:** 954,865 mtCO2e for capital goods, defined as "Indirect emissions from capital goods that NVIDIA acquires, includes external purchases and inventory for internal use." The [FY26 Sustainability Report](https://images.nvidia.com/aem-dam/Solutions/documents/NVIDIA-Sustainability-Report-Fiscal-Year-2026.pdf) (p. 30) gives the same number.

**Our judgement: 1, medium confidence.** Cloudflare already holds a 1 for "Part of Scope 3 for 2024, including bought equipment", on the quote "Scope 3 2 43,071" ([Cloudflare 2024 inventory](https://cf-assets.www.cloudflare.com/slt3lc6tev37/2lg914L21Lyfpcya6weavX/1f239ca65b697e5b3b1ce89bb7141c41/Cloudflare_2024_Emissions_Inventory.pdf)). NVIDIA's figure is the same kind.

The case against is strong enough to state. The figure is spend-based and does not say how much is data centre hardware. We hold NVIDIA's water at 0 for that same reason: 451,297 cubic metres for the whole company, with no data centre share. Accepting one company-wide total and refusing the other needs an explanation. **What decides it:** whether a company-wide total passes when the data centre share is unknown. If it fails, NVIDIA stays at 0 and Cloudflare's 1 needs the same test.

### xAI: one site's water

**Published:** "Colossus I has a hybrid system that uses about 820,000 gallons a day, similar to other industrial users in the area, while Colossus II uses closed-loop cooling and takes only domestic water." This is on [SpaceX's Mid-South page](https://www.spacex.com/Mid-South), which is undated. Press covered its launch on [25 September 2026](https://teslanorth.com/2026/09/25/spacexai-mid-south-ai-hub).

**Our judgement: hold at 0 and correct the note.** The rubric asks for a "fleet total". This is one site, rounded, with no period or method, and Colossus II has no number. The case for 1 is real: it is the company's own figure for water in use now, and the page covers both Memphis-area sites. ByteDance also stays at 0 for water on a one-site figure, a WUE (water usage effectiveness) under 0.15. **What decides it:** whether one site can earn the first step. The two companies should be treated the same way.

The quote was read in the page's script, because a plain fetch shows only "SpaceX". Save a screenshot or archive copy before citing it. We also count this cell as not confirmed, because every x.ai page returned an error.

### OpenAI: an implied PUE

**Published:** "The mean query uses 2.9 Wh, of which 2.5 Wh is IT energy." The [December 2026 paper](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf) uses PUE as an input and states no value. Its data covers "over 27% of our inference fleet capacity", with Codex given extra weight.

**Our calculation:** 2.9 divided by 2.5 is 1.16. Rounding alone allows about 1.12 to 1.20. The median pair, 0.33 and 0.25 Wh, should not be used this way, because the two medians need not come from the same query.

**Our judgement: hold at 0.** OpenAI never states a PUE, and the ratio is ours. **What decides it:** whether we grade values that we derive. If the owner allows that, this becomes a 1.

## These notes need new wording even where the grade stays 0

The first group contains statements that are now wrong. The second group is out of date or incomplete. Replacement wording is ours.

| Company, criterion | Problem with the current note | Suggested note |
|---|---|---|
| **Wrong** | | |
| xAI, water | Says "No water or embodied figures found." | "One site only: SpaceX says Colossus I uses 'about 820,000 gallons a day'. No figure for Colossus II, no period or method, no fleet total." |
| ByteDance, water | Says "No water or embodied emissions figures published." | "One site only: WUE under 0.15 for 2025 at the Douyin-Chindata data centre. No fleet total." |
| SiliconFlow, accounting | Says no Scope 2 inventory was found. A [Hong Kong filing](https://www1.hkexnews.hk/app/sehk/2026/108701/documents/sehk26063002928.pdf) gives one (p. 163). | "Scope 2 of 18,059.44 kg CO2e for 2025, using provincial grid averages. Almost all computing power is leased. No market-based figure or renewable share." |
| SiliconFlow, PUE | Says "No PUE disclosure found." | "A PUE of 1.3 is used in one benchmark in the June 2026 filing. It is not described as a measured or average value." |
| Anthropic, water | Says the primary page for the pledge was not located. It is [here](https://www.anthropic.com/policy/infrastructure). | "Pledge to publish yearly site metrics checked by a third party, and a 2027 water projection. No reported figure yet." |
| Chutes, PUE | "No PUE disclosure possible" is too strong. | "No PUE published. Models run on independent operators' hardware." |
| **Out of date or incomplete** | | |
| NVIDIA, PUE | Cites the FY25 Sustainability Report. The 1.56 value is in the [FY25 PwC document](https://images.nvidia.com/aem-dam/Solutions/documents/FY25-PwC-Assurance-Report-Management-Assertion_SIGNED-FINAL.pdf), and FY26 is now the current basis. | "The FY26 PwC document applies an industry average PUE from the Uptime Institute 2024 survey to colocated sites. No PUE for its own fleet." |
| OpenAI, PUE | Leaves out the total and IT energy pair. | "PUE is an input in the December 2026 paper, with no value given. Mean total and IT energy (2.9 and 2.5 Wh) imply about 1.16 by our calculation, which we do not grade." |
| SiliconFlow, water | Can cite the company directly. | "The June 2026 filing says 'data regarding water resource usage is currently unavailable.'" |
| Crusoe, PUE | Leaves out the site figure in its [Climate Risk Report](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6a10e919bc459cb90c97b0b6_Crusoe_2025%20Climate%20Risk%20Report.pdf) (PDF p. 11). | "Design figures only: 1.31 for Abilene, 1.2 to 1.4 across designs. Crusoe defines the Abilene figure as an expected average." |
| CoreWeave, water | Leaves out a [new pledge](https://www.coreweave.com/ai-data-center-development). | "Pledge to report yearly water by portfolio and by self-built site. No values yet." |
| Nscale, PUE | Leaves out the [1.1 to 1.15 target](https://www.nscale.com/service-overview) and the IPO filings. | "Targets only: about 1.1 projected for Glomfjord, 1.1 to 1.15 in its service overview. The S-1/A (November 2026) gives no value." |
| Cerebras, PUE | Cites the S-1 only. | "No PUE in the final prospectus (May 2026) or the August and November 2026 quarterly reports." |
| Together, PUE | Can name the trap. | "No PUE for its sites. A 1.3 in a [December 2026 pricing post](https://www.together.ai/blog/nvidia-h100-price) is a cost-model input." |
| Together, accounting | Leaves out a 2023 claim. | "No renewable claim or inventory. A [2023 post](https://www.together.ai/blog/openchatkit) called one zone, run on flared gas, '100% carbon negative'." |
| Cloudflare, PUE | Does not say which report. | "No PUE in the [2026 Impact Report](https://cfl.re/impact-report-2026) or [2025 inventory](https://cfl.re/impact-team-emission-inventory-report). A [2023 commissioned study](https://cf-assets.www.cloudflare.com/slt3lc6tev37/25p5KbWP3RwWan5FdVb5ym/d9b3f9a285fe3e7e4972fee797b22ac2/Analysys-Mason-for-Cloudflare-Carbon-Savings-of-ENF-Report-Sep-2023.pdf) assumes 1.55, a world average." |
| DigitalOcean, PUE | "Standalone" suggests figures exist in another form. | "No company PUE. A 1.15 in [2023 forum answers](https://www.digitalocean.com/community/questions/environmental-impact-of-digitalocean-hosting) comes from a user with no staff label." |
| DigitalOcean, accounting | Same. | "No inventory or renewable claim. The investor site's ESG page had no figures and has been removed." |
| Databricks, PUE and accounting | Same. | "No ESG report, inventory, PUE or water figure found. Recheck when California posts SB 253 reports." |
| MiniMax, accounting | "Mostly office-scale" can be firmer. | "Scope 2 of 567.36 t for 2025, basis not stated, no renewable claim. The [prospectus](https://www1.hkexnews.hk/listedco/listconews/sehk/2025/1231/2025123100025.pdf) limits energy use to offices." |
| Moonshot AI, PUE | "No HKEX filing" needs a date. | "No PUE found. [Press](https://stock.10jqka.com.cn/20260902/c679540501.shtml) reports a confidential Hong Kong filing. No public prospectus as of 24 December 2026." |
| xAI, Perplexity, StepFun, Novita AI and Tenstorrent, all cells | The notes do not say that a key page was unread. | Add: "Not confirmed: [page] could not be read on 24 December 2026." |

If the owner declines the NVIDIA change, its water note should still mention the capital goods figure and say why it does not count.

## Items outside the 94 cells need their own check

**Crusoe's water or embodied grade of 1.** The researcher flagged two water estimates for a generic 200 MW site that do not match: "approximately 910,000 gallons" a year in the [blog summary](https://www.crusoe.ai/resources/blog/crusoes-2025-impact-report) and "approximately 2 million gallons per year" in the [current PDF](https://cdn.prod.website-files.com/6855c1aa175582ee23e0aa19/6aa975443d2a8405e214f067_Crusoe_2025_Impact%20Report2_web_optimized.pdf) (p. 27). Our data shows that the 1 rests on something else: a Scope 3 total that includes "the embodied carbon of the first two buildings at our Abilene Stargate campus". So the water conflict alone does not undo the grade. The check left to do is whether the current PDF, created in mid-September 2026, still supports that quote, which we took from [another copy](https://media.ffycdn.net/us/crusoe/PL5TuZz5apXB9pVsd3H1.pdf).

**SiliconFlow's energy per token.** Its filing says "MiniMax-M2.5 registers a per-token energy footprint of 49.2 Wh per million tokens (at datacenter level with a power usage effectiveness of 1.3)" ([p. 160](https://www1.hkexnews.hk/app/sehk/2026/108701/documents/sehk26063002928.pdf)). Its energy-per-request grade is 0, with a note that no figure or method is published. That note looks wrong, and the first step of that criterion is "one headline figure". Some search results credit these numbers to MiniMax. They are SiliconFlow's, about a MiniMax model.

**Modal's energy measurements.** A [post of 8 December 2026](https://modal.com/blog/reprogramming-rubin) measures energy per call of GPU kernels on NVIDIA VR200 and B300, with savings such as "up to 20% less energy". Its energy-per-request grade is also 0. This is a kernel benchmark, so someone needs to decide whether it says anything about a customer's request.

**Two smaller points.** Cloudflare's accounting grade of 2 cites its 2024 inventory, and the [2025 one](https://cfl.re/impact-team-emission-inventory-report) is out. It says its calculations "do not include energy used to power data center facilities (which house PoPs) not owned or controlled by Cloudflare". As we read it, cooling and power losses at those sites are missing, and the note should say so. Zhipu's two filings also disagree: the [prospectus](https://www1.hkexnews.hk/listedco/listconews/sehk/2025/1230/2025123000017.pdf) gives 82 MWh for 2024, which cannot produce its stated 438 t of Scope 2. Its zeros do not depend on this.

## The rubric leaves eight questions open

| Gap | Who it affects | Our suggestion |
|---|---|---|
| Scope 2 on one basis only earns nothing | Zhipu, MiniMax, SiliconFlow, and any one-basis SB 253 filing | Keep 0 and record the figure in the note, or add a step |
| Assured inventory from a subsidiary | ByteDance | Say whether it can stand for the parent |
| Water or WUE for one site, no fleet total | xAI, ByteDance | One rule for both |
| Number of sites needed for a PUE of 2 | ByteDance, Nebius | State a minimum |
| PUE that we derive from other figures | OpenAI | Say that the company must state the value |
| PUE used as an assumption or benchmark input | SiliconFlow, Together, NVIDIA, Cloudflare | Extend the design target rule to cover it |
| Company-wide or office totals with no data centre share | NVIDIA, Cloudflare, Zhipu, MiniMax | Say what "fleet" means |
| "Carbon negative" claims for part of a service, without renewable supply | Together | Say that these earn 0 |

The data also has no way to mark a zero as unread. A field for that would stop an unread page from looking like a checked absence.

## When to look again

| When | What | Basis |
|---|---|---|
| Now | Archive the xAI page, the SiliconFlow filing and the ByteDance reports. Open tenstorrent.com, x.ai and stepfun.com in a normal browser. | The xAI script address will change, the SiliconFlow filing is a draft that could be taken down, and ByteDance's PDF links expire |
| Early February 2027 | California SB 253 reports: Databricks, Anthropic, xAI, and OpenAI's existing accounting grade | First reports were [due 10 November 2026](https://ww2.arb.ca.gov/our-work/programs/corporate-ghg-reporting/corporate-disclosure-climate-data). Staff aim to post outcomes within 90 days ([board transcript](https://ww2.arb.ca.gov/sites/default/files/barcu/board/mt/2026/mt102226.pdf), seen only as a search extract). Databricks being covered is our inference. |
| 2027 | Cerebras's first 10-K | Expected by the researcher |
| About April 2027 | Zhipu, MiniMax and ByteDance yearly reports | Our estimate from this year's dates |
| About June 2027 | NVIDIA's next PwC document | Our estimate from this year's date |
| From 1 July 2027 | CoreWeave's Pennsylvania energy and water reports, and its first portfolio water report | [Q3 2026 10-Q](https://s205.q4cdn.com/133937190/files/doc_financials/2026/q3/CoreWeave-Inc-10-Q-Q3-2026.pdf). The portfolio report has no date. |
| About August 2027 | TikTok UK accounts | Our estimate from this year's filing date |
| When published | Moonshot AI and StepFun prospectuses, and Anthropic's first yearly site metrics | Other Chinese AI companies' filings had an environmental section |

## Status of all 35 companies

**C** means zero confirmed. **U** means zero not confirmed because a key page was unread. **0→1** is a proposed change. A number in brackets is an existing grade that was outside this check.

| Company | PUE | Accounting | Water or embodied | Not read, or other limit |
|---|:-:|:-:|:-:|---|
| **Makers** | | | | |
| OpenAI | C, close call | (1) | (2) | One campus page |
| Anthropic | C | C | C | S-1 on sec.gov (403). A third party says it has no such figures. |
| xAI | U | U | U, close call | All x.ai pages tried, S-1 on sec.gov. Prospectus text is garbled. |
| Mistral | C | C | (2) | Trust centre |
| DeepSeek | C | C | C | WeChat posts |
| Moonshot AI | C | C | C | WeChat posts |
| Z.AI (Zhipu) | C | C | C | z.ai and investor page unusable. Filings were read. |
| MiniMax | C | C | C | MiniMax-M4 model card |
| NVIDIA | C | (2) | **0→1** | CDP response |
| ByteDance (Seed) | **0→1** | **0→1** | C | 2020 and 2021 reports in part. PDF pages 25 to 58 of the TikTok accounts. |
| Cohere | C | C | C | Trust centre documents behind a request form |
| StepFun | U | U | U | stepfun.com |
| AI21 Labs | C | C | C | Trust centre |
| Perplexity | U | U | U | Trust centre |
| **Hosts** | | | | |
| Crusoe | C | (2) | (1) | None noted |
| CoreWeave | C | (1) | C | California docket |
| Nscale | C | (1) | C | UK accounts. Filings were read on a mirror site. |
| Together AI | C | C | C | Individual docs pages, part of trust centre |
| Fireworks AI | C | C | C | Trust centre FAQ and gated documents |
| DeepInfra | C | C | C | Individual model pages |
| Groq | C | C | C | None noted |
| Cerebras | C | (1) | C | Investor site (403), 10-Q of 24 June 2026 |
| SambaNova | C | C | C | Only selected site sections were searched |
| Tenstorrent | U | U | U | Main site (429) |
| Databricks | C | C | C | Due Diligence Package. Blog screened by title only. |
| DigitalOcean | C | C | C | Tutorials, governance documents |
| Cloudflare | C | (2) | (1) | None noted |
| Baseten | C | C | C | Gated trust centre documents |
| Modal | C | C | C | A few script-only pages. More guides could exist. |
| Venice AI | C | C | C | No help centre could be reached |
| Parasail | C | C | C | Gated trust documents |
| FriendliAI | C | C | C | Model listing pages (429) |
| Chutes | C | C | C | None noted |
| Novita AI | U | U | U | Trust centre, blog |
| SiliconFlow | C | C | C | Blog not read in full |

**Limits that apply across the check.** Many pages were found by keyword searches of page text or sitemaps, which miss figures in images, video or pages with unrelated addresses. EU data centre reporting was not searched for the western makers, neoclouds or chip hosts, and the other notes do not mention it. We could not look up SB 253 filings. Some sources were seen only as search extracts, and we say so where we rely on them. AI21's zeros have the most direct support: asked about energy, carbon and water, it [pointed to its compute suppliers](https://crfm.stanford.edu/fmti/December-2025/company-reports/AI21_FinalReport_FMTI2025.html).

## Conclusion

A private company can still publish a good deal. Our ByteDance PUE note begins "Privately held", yet its figures were in Chinese on its CSR report page and in a UK subsidiary's accounts. Hong Kong listing documents also held environmental sections for Zhipu, MiniMax and SiliconFlow. Those are the places to look first for StepFun and Moonshot AI.

We recommend accepting both ByteDance changes at 1 now. NVIDIA should wait until the owner decides what "fleet total" means, because the same answer settles Cloudflare's grade, and a matching rule on single sites settles xAI and ByteDance water.

## Research notes

The evidence is in five files in `research_notes/Disclosure lighter zeros recheck/`: `western_makers.md` (20 cells), `chinese_companies.md` (24), `neoclouds_and_chip_hosts.md` (16), `larger_hosts.md` (16) and `smaller_hosts.md` (18). Existing grades come from `data/disclosure.json`.
