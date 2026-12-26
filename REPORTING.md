# Inference reporting for a buyer

Start with a single account and one billing month. Keep a local copy of the invoice, the method in force and any corrected statement. Record the component the amount covers. Account-level emissions, allocated receipts and Gramly estimates can describe the same work. Add a figure only once.

## Try a synthetic month

Open the [worksheet](https://fiacrerougieux.github.io/gramly/reporting.html) or open [docs/reporting.html](docs/reporting.html) in a local checkout. No installation is required for the example. JavaScript runs in the browser. The example is fictional.

| November 2026 | What the buyer can use |
|---|---|
| Review trigger of 100 kg CO2e | An internal decision point chosen by the buyer for this month |
| Example Cloud assigns 60 kg. A model estimates 8 kg for the same work. | Keep 60 kg. Retain 8 kg for comparison. Adding both would overstate the subtotal by 8 kg. |
| Example API has 1.5 million input and 0.5 million output tokens without an allocation. | The remaining 40 kg divided by 2,000 blocks of 1,000 tokens gives **20 g CO2e per 1,000 tokens**. Ask for this service's actual allocation. The outcome remains open. |

1. Select **Add statement** and choose the synthetic [statement.json](fixtures/usage/reporting/statement.json). It documents a fictional 35 kg ceiling on the second service. Verify the records and check the invoice box again. The combined maximum is **95 kg**, conditional on the evidence for the ceiling. The allocated subtotal is still **60 kg**.
2. Set the trigger to **95**. A ceiling equal to the trigger leaves the decision open. Only an actual allocation can show the trigger was reached. Choose **Possible overlap** on either line to block the comparison.
3. Select **Save review (JSON)**. Reopen it via **Open a file**. Every result is recalculated. Export CSV for a spreadsheet or print a copy. Only JSON can restore the working file. Keep all exports private.

The displayed intensity describes the specific mix of use without an allocation. Never apply it to another month. Where some services have limits and others have no figure, it describes all services without allocations together. Do not compare it with a meter row per output token. If activity counts are unknown, leave them blank. Neither a low result nor a missing supplier figure decides materiality, sets a reporting exemption or provides assurance.

### When the supplier gives one cloud total

In a fresh example, open **Example API**. Choose **Inside a broader total**, enter `Cloud register B` as the reference and confirm invoice coverage again. The worksheet still counts 60 kg. The two million tokens still need a separate allocation. The break-even intensity remains 20 g per 1,000 tokens. Clear either token count to see why the comparison must stay open.

The account footprint may already include this use. Do not add a model estimate to it. Keep the broader amount outside the worksheet. Never divide it by tokens or spend. Several services can cite the same statement. A reference supplies neither a limit nor a parent allocation.

Use **Request letter** to ask for the inference share and the allocation method. The reference stays private. If the supplier sends a separate allocation or limit, use **Add statement**. The import keeps the previous reference in the evidence inventory. Check for overlap before confirming the invoices again.

## Review a private bill

Select **Start blank** to enter a bill. Alternatively, generate an offline worksheet from an export. This safe example uses only the checked-in synthetic fixture.

```sh
python3 scripts/no_network.py -- python3 report.py --no-discovery \
  --openrouter-csv fixtures/usage/openrouter/activity.csv \
  --since 2026-11-01 --until 2026-11-30 --no-cache --yes \
  --procurement --out local/november
```

Open `local/november/procurement_review.html` directly. It includes the original procurement summary, styles and code. It works without a server, sends no records and keeps no autosaved copy. For a different account, run the command again with a new output directory. The website accepts `procurement_summary.json` (v1.4 or v1.3), a [receipt summary](#check-one-period-offline) or a saved review. Opening any of these replaces the current review. The two types of activity summary can describe the same work. Never merge them by default.

**Check the inputs.** This fixture leaves two calls after one duplicate, with 48,000 input tokens including 40,000 cached and 1,200 output tokens. The import shows one line per provider. A routing provider can differ from the party that bills you. Identify the invoicing supplier, add a private account alias and service or SKU, and split aggregates that span different contracts. Match each line to the original bill. Identify retries, excluded tokens, skipped records and any other unrecorded use. A date filter uses local days. The receipt summary uses UTC. Check month boundaries against the invoice. A shared export with dates rounded to weeks cannot establish the month. Older exports may lack cache coverage and token splits.

**Match the scope.** Use one month, one electricity accounting basis and only the inference electricity component, including its applicable facility overhead. Exclude training, equipment manufacture, other products and offsets. Do not use a corporate footprint, a whole cloud invoice or a combined life-cycle estimate as a service allocation. Make separate reviews for location-based and market-based figures. The model estimate uses location-based electricity and never enters the comparison.

**Record each service once.** One or more rows may point to the same parent allocation. Choose **Included in another line** and enter that allocation's unique source reference on each child. Where only part of the service is covered, split it into disjoint records first. If a reseller and a direct bill might describe the same calls, leave **Possible overlap** until you can establish the boundary. Missing counts, an unmatched parent, a duplicate service or source reference, or unresolved overlap block a conclusion. An independently evidenced maximum can bound a service without a token count, but no per-token result is available in that case.

**Check the trigger.** The worksheet sums only supplier allocations. When they reach the trigger the review flags it. Otherwise, it subtracts the sum from the trigger and divides the remaining milligrams by the number of tokens without an allocation. That ratio has the same numeric value in grams per thousand tokens. The display rounds this ratio to six significant figures. Comparisons use integer milligrams. A below-trigger result requires verified invoice coverage and either allocations for all services or documented limits for every remaining service. A model's high scenario supplies no such limit.

**Preserve evidence.** Record the private invoice reference and confirm coverage only after checking every service and the effects of any corrections. The checkbox is your assertion. Editing a line, month, basis or invoice, or importing a statement, clears it. The saved review (`gramly.review.v1`, method `1.1.0`) includes the current inputs, evidence inventory, issues, timestamp and results. Method 1.1.0 adds `broader` to the review and CSV. Earlier reviews still open with the same calculation. The supplier statement format is unchanged.

Keep the original files alongside the review. SHA-256 digests identify imported bytes when available. The embedded JSON digest refers to its escaped compact representation. Neither confirms who issued a statement. The CSV contains service rows and a separate result row. Text resembling spreadsheet formulas receives a leading apostrophe. Archive the standalone worksheet and prior reviews before revising a method or statement.

### Calculate a limit for a dedicated deployment

Choose **Limit from deployment power** for a service in a location-based review. Use this only when a dated record supports all the inputs below for the entire period. Assign the full deployment to that service, once. Do not reuse its power allowance across several services.

| Required maximum | Evidence to retain |
|---|---|
| Combined kW | An enforced all-IT input power cap covering every host and replica, or a cap on the whole facility. A rated GPU power is insufficient. |
| Hours powered | Maximum duration, including powered idle hours, warm-up, retries and failover. Use a shorter window only if there is evidence the equipment was otherwise off. |
| Facility overhead | For IT power, a maximum PUE covering every allowed site and operating state. For a facility cap, the worksheet omits the multiplier. |
| Electricity emissions | A maximum g CO2e/kWh for every permitted supply, site and hour on a consistent basis. No annual average can establish that maximum by itself. |

**Synthetic calculation.** Open the second service in the initial example. For a deployment limited to 1 kW of IT power for 50 powered hours, with PUE at most 1.4 and an electricity factor at most 500 g CO2e/kWh, the ceiling is `1 × 50 × 1.4 × 500 ÷ 1,000 = 35 kg CO2e`. Enter the evidence reference, date and method version and confirm coverage again. Together with the 60 kg allocation, the conditional maximum is **95 kg**. If the same 1 kW covered the whole facility the maximum would instead be **85 kg** in total.

Inputs must be positive decimal strings with up to six fractional digits. Retain limits at full precision or round them outwards. The worksheet rounds each calculated maximum upwards to a whole milligram. It cannot authenticate a cap. With unknown inputs, use **No supplier figure** and seek evidence. A service-wide limit cannot establish a per-token ceiling for an unknown volume.

### Add a supplier statement

Choose a supplier under **Ask for a missing allocation**. Download its **Statement template**. The worksheet exports lines marked **No supplier figure** or **Inside a broader total** for that exact supplier name. Keep only the lines the issuer covers. Share only appropriate aliases with that supplier. The template contains no usage volumes, estimates, invoice references or trigger. Complete it against the original evidence before using **Add statement**. For the first statement on an empty sheet, choose the matching basis first. File size is limited to 8 MiB and a review to 500 service lines.

The [schema](docs/reporting/statement.schema.json) requires `gramly.statement.v1`, a calendar month, location or market basis, whole-service coverage, `inference_electricity` and `kgCO2e`. Use `example: false` for actual data. Each line matches one supplier, account and service after Unicode normalisation, case folding and whitespace cleanup. Choose `reported` for an allocation or `limit` for an evidenced maximum. Provide a nonnegative decimal **string** with at most six fractional digits, a distinct source line reference, the issue date and a method including its version. Do not enter credits as negative use.

To correct a statement, use a **new** reference and add `replaces` with the prior reference for that same service. Save the original review first. Resolve any linked service coverage again. An invalid line rejects the entire import. Preserve all source versions, the reason for each change and the difference on identical activity.

### Ask for evidence and keep the reply

Download the **Request letter** and **Private log (CSV)** with the template. The letter asks whether an account total already covers the activity and how it was allocated. Before sharing a draft, verify the supplier identity and aliases. The log belongs in the buyer's private files. Each row starts as `draft`. On sending, record the date, expected reply date and reference, then use `pending`. A response can be `answered`, `partial` or `declined`. Record `no_response` only with a cutoff date. A missing public document, a confidential answer and an explicit refusal are three different observations.

#### Read a supplier note

Where a [public record](data/supplier_coverage.json) matches a supplier, open its service line to see the review date, sources and questions. The worksheet compares complete names and listed aliases after normalising Unicode, case and spacing. A partial match never selects a supplier. The public record cannot identify an account or decide whether an invoice covers a particular request.

The service or SKU must also match before the worksheet shows findings for that service. Otherwise it lists the services checked for that supplier and asks you to confirm the scope. The request letter includes matching questions. Aliases never combine recipients or change how a returned statement matches the bill.

Open **Statement details and sources** to check the scope and how the supplier assigns emissions. A conflict shows the competing sources. **Evidence not found** and **Source could not be opened** both mean the answer is unknown. Silence says nothing about whether a service is included. The notes change no amount, coverage choice or decision. They travel with the worksheet and need no connection. Only following a link opens an external source.

Keep the original request, reply and evidence references together. Record a field as held privately only if the supplier explicitly confirms its scope. Preserve a correction verbatim in the private record. Obtain separate permission and check confidentiality before publishing anything. The worksheet never sends a request or publishes a reply. A refusal cannot establish the emissions of a service.

**Proposed RFP schedule** for a buyer to adapt. Fill in the dates and the required coverage before evaluating bids.

> For each billed inference service, supply a monthly account and service allocation by [deadline], with method version, issue date, boundary, unit, evidence reference and a reconciliation to billing quantities. Separate market and location estimates and identify any amount already in an account or reseller total. Explain exclusions, retries, shared capacity, idle power and failover. State the number of covered attempts and the total number of attempts.
>
> For [required coverage] of attempts, supply the eight receipt groups in the schedule below. Keep missing fields explicit. Describe any alternative evidence, limits on use and access conditions. Do not include customer content or user identifiers. Give [notice period] before method changes, provide both versions on a common period and issue corrections with a link to the prior version within [correction period].

### Where the review fits

The buyer's reporting team needs the contract, financial year start, reporting framework, applicable reliefs and organisational boundary. Assess the purchased service separately from hardware the buyer owns or controls, leases and separately purchased electricity. Escalate mixed or unknown arrangements for classification. A token count cannot resolve that question.

| Applicable reporting basis | Where to check a purchased service |
|---|---|
| Earlier European Sustainability Reporting Standards (ESRS) | Review [E1-6, paragraphs 44 and 51, AR 46 and AR 48](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R2772-20250101). The illustrative Scope 3 table shows an optional cloud and data centre breakdown within Category 1. |
| Revised ESRS | For an applicable purchase of cloud computing or data centre services, review [E1-8, paragraph 30(c), AR 24(g), pp. 72–74](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32026R1563#page=74). The subcategory sits inside Scope 3 Category 1. Never add it a second time. |
| Unconfirmed version or boundary | Preserve the activity and evidence without assigning a filing row. Confirm whether the product actually qualifies as a cloud or data centre purchase. |

For an in-scope undertaking, financial years starting in 2026 have a choice of versions and specified transitional reliefs. Record the election. The revised standards apply to financial years starting from 1 January 2027. Check [Regulation (EU) 2026/1563, Articles 2 and 3](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32026R1563#page=3). This note was checked on 26 December 2026. Recheck the rules for the reporting period.

The [GHG Protocol Category 1 guidance, pp. 20–21](https://ghgprotocol.org/sites/default/files/2022-12/Chapter1.pdf) covers the upstream production of purchased goods and services. This worksheet covers one electricity component. Identify all other life-cycle components and remove overlaps before using wider supplier figures. The buyer remains responsible for significance, estimation choices, year-on-year changes and approval.

## Buyer log and serving receipt v1

Record **one attempt per line** as UTF-8 JSON Lines. A task that fails once and succeeds on retry has two attempt keys and one task key. Keep both. Use locally assigned opaque aliases. Keep the mapping to the supplier’s original keys private. Never put prompts, outputs, employee names, credentials, signed URLs or original request IDs into these files.

| Group | Buyer records | Supplier returns |
|---|---|---|
| 1. Identity | Attempt and task keys, supplier, account alias, service, endpoint, requested model and actual version if known | Same attempt key, supplier, account, service, actual endpoint, served model and revision |
| 2. Time | Attempt start in UTC | Serving start and end in UTC |
| 3. Location | Requested region, if any | Actual execution regions, grid zones, Wh split and completeness flag. Include failover |
| 4. Activity | Real-time or batch, outcome, input, output and cache reads and writes | Actual counters and outcome, including failed attempts |
| 5. Hardware | No inference from a fleet list | Hardware, precision and utilisation as a fraction when known |
| 6. Electricity | Keep any estimate separate | Request Wh, meter boundary (GPU, IT or facility) and measurement, allocation or model basis |
| 7. Allocation | Do not assume how idle power was treated | Window ID, total, idle pool, allocation driver, share, PUE treatment and uncertainty where available |
| 8. Evidence | Save the period totals and original versions | Method version, evidence reference, receipt revision and preceding revision |

[Activity schema](docs/reporting/activity.schema.json) · [Receipt schema](docs/reporting/receipt.schema.json) · [Synthetic activity](fixtures/usage/reporting/activity.jsonl) · [Synthetic receipts](fixtures/usage/reporting/receipts.jsonl)

Use the schemas for required fields and enumerated values. Use `null` where allowed for an unknown value. Keep observed zeroes. Input includes cache reads and writes. An absent cache count never becomes a recorded zero. Count output once. Use an array of actual execution locations. An ingress endpoint, configured pool or requested region is insufficient evidence of execution.

### Check one period offline

From a checkout with Python 3.11 or later, try the synthetic pair. Save private files in the ignored `local/` directory.

```sh
python3 scripts/no_network.py -- python3 scripts/review_receipts.py \
  --activity fixtures/usage/reporting/activity.jsonl \
  --receipts fixtures/usage/reporting/receipts.jsonl
```

Omit `--receipts` to audit activity before responses arrive. Standard output is a JSON summary. To save it, redirect output to a new private file. The checker prints no raw attempts or prompts. The aggregate still contains supplier and account aliases, service names and window references. Keep it private.

Services are grouped by the UTC month in which the attempt started. Confirm this matches the supplier’s billing convention before reconciliation. The checker requires unique attempt aliases within an activity file. Receipts must refer to one of those attempts. If revisions exist, include the chain from 1 and set `correction_of` to the previous number, or null on the first. Only the current revision counts. The identity, known model, endpoint, outcome and token counts must agree with the activity. A receipt cannot end before the attempt began. Align clocks before joining.

### Electricity rules

- A `measured` receipt is an exclusive full reading. Give the meter interval a unique `evidence_ref` within the supplier. Use that same interval key for `window.id` if recording it as shared instead.
- An `allocated` receipt needs a measured window. For the full method, use `idle_rule=full` and `idle_wh=null`. For the second, use `idle_rule=above_idle` and give the subtracted pool. Request Wh equal the remaining window Wh times the documented share. Include failed work. All allocations from the same window must use the same basis and shares must sum to at most one.
- The fixture has a 100 Wh window and shares of 25% and 75%. The full rule gives 25 and 75 Wh. Removing 40 Wh of idle energy assigns 15 and 45 Wh. The second receipt splits its 45 Wh into 20 and 25 across two regions. If only the first receipt is available, retain 15 Wh assigned, 40 Wh of idle and 45 Wh unassigned. Never redistribute the unassigned portion to this account.
- `modelled` values stay separate. If energy is missing use `basis=unknown` and `energy_wh=null`. A window without attempts stays wholly in the operator’s residual account. There is no per-token or per-request division in an empty window.
- Regional Wh must sum to the request when marked complete. Set `locations_complete=false` if an actual zone or the energy split is missing. No regional conversion should be inferred from the missing share.
- Keep IT energy, facility energy and GPU sensor readings separate. PUE can convert IT Wh to facility Wh once when the periods and sites match. Do not apply it to a board sensor or to facility energy. The checker performs no such conversion. A grid factor needs a separate source, date, geography and accounting basis.

The summary groups electricity by scope, basis and idle rule. It makes no carbon assignment. A structural check cannot authenticate a reading, establish how much the bill covers, or rule out overlap between separately supplied accounts. Use the [operator meter protocol](studies/server_meter/README.md) for physical validation.

## Measured factors

[Explore the catalogue](https://fiacrerougieux.github.io/gramly/evidence.html#factors) or use the [CSV](docs/reporting/factors.csv) and [file hashes](docs/reporting/manifest.json). Cite the edition, row ID, workload, time window, unit, scope, idle convention, evidence and hash. These research factors include prompt processing per 1,000 output tokens under the indicated conditions. Do not apply them to a mixed total of input and output tokens.

Archive the edition you used. For a correction, preserve the original, date the revision, give a reason and compare both methods on the same activity. Separate that change from a change in usage. No catalogue row guarantees a commercial endpoint’s consumption or a conclusion about materiality.
