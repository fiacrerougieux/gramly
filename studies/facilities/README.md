# Facility evidence checked on 19 December 2026

## How much electricity lies outside the server?

The Australian [NABERS public register](https://www.nabers.gov.au/ratings/find-a-current-rating) had **seven distinct data centre infrastructure ratings** valid on the check date. All had a reported PUE, with five in NSW, one in Victoria and one in WA. Six rating periods ended in 2026 and one ended in 2025.

- PUE ranged from **1.23 to 1.89**, with a site median of **1.57**. If these whole-site ratios were applied proportionally, each 100 kWh of IT electricity would correspond to 123–189 kWh at facility level.
- Five of seven ratios exceeded 1.40 and four exceeded 1.54. Those are the upper choices for neocloud and retail colocation in the [Gramly model snapshot](https://github.com/fiacrerougieux/grams-per-token/blob/f27317e74f3be4d91cb159a5e71f10bc7a229b1c/data/provider_zones.json). The register contains no mapping of these sites to Gramly classes or actual inference calls. These counts test sensitivity to possible overheads. They cannot measure class-specific coverage.
- NABERS [independently verifies PUE](https://www.nabers.gov.au/ratings/spaces-we-rate/data-centres). We used the reported PUE field directly. The small public sample has no inference-volume weights. Keep 1.57 and 1.89 as stress tests for Australian deployments until a site match and representative sample exist.

The [European Commission report COM(2026) 500, Figure 2 and notes 29–31](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=celex%3A52026DC0500#page=8) gives **1.36** across 681 sites with usable PUE and **1.64** for the 500–1,000 kW class. The EU mean weights by total facility energy. Comparing it directly with an unweighted Australian median would mix statistics, catchments and reporting years. For a ratio of pooled electricity totals, weight site PUE by IT electricity instead. The [EU dashboard](https://energy.ec.europa.eu/topics/energy-efficiency/energy-efficiency-targets-directive-and-rules/energy-efficiency-directive/energy-performance-data-centres_en) publishes aggregates.

## Which facility served a call?

A stronger first step than guessing facilities from network presence is a region actually returned by the serving platform. For Amazon Bedrock streams, [CloudTrail](https://docs.aws.amazon.com/bedrock/latest/userguide/logging-using-cloudtrail.html) links the completion event's parentRequestId to the initial requestID. Deduplicate event copies, retain the reported inferenceRegion, and keep broader uncertainty for requests involving multiple model calls. The region can differ from the API logging region and can cover several buildings. Require a provider match to a building and accounting period before applying a named site's PUE.

## Can we infer the fraction powered by on-site gas?

A screen of [EIA-923](https://www.eia.gov/electricity/data/eia923/) Page 1, final 2025 and preliminary January–September 2026, found Equinix-labelled fuel cell projects in the annual file. The plant and operator names did not establish a defensible gas fraction for xAI, OpenAI or MARA. The script uses a broad string and industry-code search, with manual review of candidate names. It misses unrecognised legal entities and does not resolve interconnections. A lack of hits says nothing about the amount generated.

A precise records lead is **MZX Tech LLC, Southaven, Mississippi, air permit 0680-00119**. The [March 2026 board minutes, page 11](https://www.mdeq.ms.gov/wp-content/uploads/2026/04/Signed-Minutes-of-the-March-2026-Permit-Board-Meeting.pdf#page=11) distinguish 41 proposed stationary turbines from 27 portable units. Do not sum their capacity as observed output or transfer this site to Memphis. A [records request](https://www.mdeq.ms.gov/about-mdeq/public-records-request/) could ask for monthly metered generation, fuel and hours by unit type, commissioning dates and any recorded grid imports or exports. No request was sent.

For a dedicated site with no battery and no exports, divide measured behind-the-meter electricity supplied to the load by total load in the same period. If storage, exports or other customers share the supply, request a reconciled flow balance. Fuel alone needs a verified conversion efficiency. The site fraction still requires evidence linking the inference workload to that site.

## Recheck

The [script](check_facilities.py) uses Python 3.11 with openpyxl 3.1.5 in a separate research environment. Run in a temporary directory containing these downloads.

- [NABERS CSV](https://nabersstorage.blob.core.windows.net/registers/RatingRegister.csv) saved as RatingRegister.csv
- [2025 EIA ZIP](https://www.eia.gov/electricity/data/eia923/xls/f923_2025.zip) and [2026 EIA ZIP](https://www.eia.gov/electricity/data/eia923/xls/f923_2026.zip) saved under their original names

Run python3 check_facilities.py from the input directory using its full script path. The register and monthly files roll forward. Compare SHA-256 values with [the recorded aggregate checks](checks.txt) before expecting identical results. The original files and raw tables are excluded.
