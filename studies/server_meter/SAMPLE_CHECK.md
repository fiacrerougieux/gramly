# Check of an energy claim: Example AI Cloud

> **Sample with made-up numbers.** No real supplier, server or reading.

| Item | Detail |
|---|---|
| Claim | "Just 0.23 kWh per million tokens" |
| Source | [example.com/energy](https://example.com/energy) ([saved copy](https://example.com/saved-copy)), seen 2027-01-15 |
| Report | SAMPLE-1, issued 2027-02-22 |
| Contact | A. Tester, test lead, tester@example.com |
| Independence | Tested, funded and hosted by Example University. The supplier did not pay for, host or take part in the test. |
| Supplier's reply | We sent the draft and these questions on 2027-02-08. No reply by 2027-02-22. |

## Result

**We could not confirm or rule out this claim.** It does not say which tokens it counts or which model and server it describes.

On our server, we came within 10% of the claimed 0.23 only by counting output and all input. Counting output only, we measured 4.9× the claim. The figures depend on the request size we chose, so a different size could change the result. A match here does not confirm the claim, and a mismatch does not disprove it, because the supplier's model and server may differ from ours.

Until the supplier says which tokens it counts, 0.23 cannot be compared with another supplier's figure or multiplied by your own token use.

## Measurements

We define energy per token as electricity divided by output tokens ([our definition, version 1](ENERGY_PER_TOKEN.md)). The other two rows show common alternatives. Each figure is 4.00 kWh, the electricity the server used, divided by the tokens counted.

| Tokens counted | Number of tokens | Measured, kWh per million | Compared with the claimed 0.23 | Within 10%? |
|---|---:|---:|---:|---|
| Output only | 3,582,000 | 1.12 | 4.9× | No |
| Output and uncached input | 12,178,800 | 0.328 | 1.4× | No |
| Output and all input | 17,910,000 | 0.223 | 0.97× | Yes |

A token is a short piece of text, often part of a word. Cached input is text the server has already processed and can reuse.

Within 10% means 0.207 to 0.253 kWh per million. We chose that limit before the test, as a judgement. We have not measured how much results vary between runs, so a repeat could move a figure across it. Meter error adds ±1% to each figure.

We ran about 20 requests at once, and the software allowed 64. A fuller server would probably give lower figures than ours.

## Questions for the supplier

These answers would show whether our test is a fair comparison:

1. Which tokens does the figure count? Does it include cached input?
2. Which model, server and serving software does it describe?
3. How many requests ran at once, and how long were they?
4. Was it measured at the server's AC power inlets, or read from the GPUs?
5. Does it include idle time, failed requests and building cooling?

## Method

**Setup**

| Item | Detail |
|---|---|
| Matches the claimed setup | Unknown: the claim names no model or server |
| Model | Example 70B: open model, 70 billion parameters, 8-bit weights |
| Server | One server with eight Example GPUs, 700 W limit each, no other users |
| Software | Example Engine 1.0, up to 64 requests at once, prefix caching on |

**Workload**

| Item | Detail |
|---|---|
| Requests | A new request every 0.25 seconds, so about 20 ran at once. Each had 1,000 input tokens (400 cached) and was set to stop at exactly 250 output tokens. The prompts were random text. |
| Token counts | From the server's own log, including the cached tokens it reported |
| Response time | 5 seconds on average |
| Completed | 14,328 of 14,400. The energy of the 72 failed requests is included, but not their tokens. They timed out. |
| Reasoning tokens | None. The model does not produce them. |
| Speed | 995 output tokens per second |

**Energy**

| Item | Detail |
|---|---|
| Window | 2027-02-01 09:00 to 2027-02-01 10:00 UTC, from the first request sent to the last one finished |
| Warm-up | 10 minutes, then we let all requests finish before starting. Not included in the energy or token counts. |
| Average power | 4,000 W |
| Meter | Example Meter 2, one on each of the two AC power inlets. We used each meter's running energy total. |
| Meter error | ±1% for each meter, from the maker's specification. Last calibrated 2026-11-03. |
| Data file | None. `check_number.py` makes up the readings for this sample. |

| Power inlet | Start, Wh | End, Wh | Used, Wh |
|---|---:|---:|---:|
| Inlet A | 51,230 | 53,270 | 2,040 |
| Inlet B | 49,810 | 51,770 | 1,960 |

The energy covers the whole server, including idle time between requests. Building cooling and other building overhead are not included.

## Limits

- One run, so we cannot say how repeatable the result is.
- One model, one server and one request size.
- A steady load. Quiet periods in a live service would raise the energy per token, and this test does not include them.
