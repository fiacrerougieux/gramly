# Short server test

One server, one afternoon, three readings. It tests the biggest unknown in our estimates: how much a server's load changes the electricity behind each token. **No readings exist yet.** The [full pilot](README.md) is the longer version.

## What you need

- One server with eight H100 or H200 GPUs that nobody else uses for about three hours
- A meter on all of its power feeds (PDU or wattmeter). The server's own power sensor also helps, as weaker evidence.
- Llama 3.3 70B in fp8, on any serving engine

## Steps

Use 1,000 input tokens and 250 output tokens for every request. Turn prefix caching off. Make every prompt different.

| Reading | What to run | How long |
|---|---|---:|
| Idle | Model loaded, no requests | 15 minutes |
| Steady | 20 requests in progress at all times. Send a new one when one finishes. | 1 hour |
| Full | More requests waiting than the server can take | 30 minutes |

1. Warm up for 10 minutes, then let the queue empty.
2. Note the time and the meter's energy total (Wh). Start the reading.
3. At the end, stop sending. Wait for the last reply. Note the time and energy total again.
4. Record the number of requests, failures, input tokens and output tokens.
5. If you have time, repeat steady and full in the opposite order.

Tell us the total number of GPUs in use, the engine and its settings, and any power limit. If the model runs as several copies, say how many.

Share the totals through the [meter reading form](https://github.com/fiacrerougieux/gramly/issues/new?template=meter-reading.yml). We don't need prompts, replies or logs. Results are published, including any that show we are wrong.

## Predictions

Made on 2026-12-25 with v0.12.0, before any run. The exact values are in [three_state_predictions.json](three_state_predictions.json). Joules of server electricity per output token, input included:

| Reading | Default estimate (range) | Range for that load |
|---|---:|---:|
| Steady, H100 | 1.6 (1.0 to 3.1) | 1.5 to 3.3 |
| Full, H100 | 1.6 (1.0 to 3.1) | 0.2 to 1.1 |
| Steady, H200 | 1.3 (0.9 to 2.7) | 1.3 to 2.8 |
| Full, H200 | 1.3 (0.9 to 2.7) | 0.1 to 0.9 |

The default is the same for both loads, because it does not know the load. We make no idle prediction. That reading tells us how much of the total is spent waiting.

**How we will judge it, fixed now:**

- The default passes a reading if it is within 1.5 times.
- A load range passes if the reading falls inside it.
- If steady uses more than twice the energy per token of full, a single default without a load is not good enough for this server.

One server can show that we are wrong. It cannot show that we are right elsewhere.

## Message to send

> Hello,
>
> I maintain Gramly, an open source tool that estimates the electricity and carbon behind AI requests. Hardly any public readings show how a language model server's electricity changes with load, so I can't check my estimates properly.
>
> Do you have an eight-GPU H100 or H200 server with a power meter that I could use, or that you could run a test on, for about three hours? The test takes three readings: idle, 20 steady users, and full load. I only need energy totals and token counts. No prompts or customer data.
>
> My predictions are already public, and I will publish the result even if they are wrong. You can be credited or stay anonymous.
>
> The steps are here: https://github.com/fiacrerougieux/gramly/blob/main/studies/server_meter/SHORT_TEST.md
