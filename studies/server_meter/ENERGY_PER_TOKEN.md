# What "energy per token" means

Version 1, 2026-12-27

**Our definition:** the electricity a server draws at its AC power inlets over a stated test period, divided by the output tokens it generates in that time.

We divide by output tokens because generating one usually takes more energy than reading one. The energy spent on input is still in the total, so longer prompts give a higher figure. That is why we always state the input length.

## Five rules

Two figures are comparable only if they follow the same five rules.

| Rule | What we do | If a supplier does it differently |
|---|---|---|
| **Tokens counted** | Count output tokens, including hidden reasoning tokens. List input and cached input separately. | Counting input too gives a lower figure. With 1,000 input and 250 output tokens, counting all of both gives one fifth of ours. |
| **Where it is measured** | At the server's AC power inlets | GPU readings are lower. They miss the CPUs, memory, fans and power supply losses. |
| **Time covered** | From the first request sent to the last one finished. Idle time between requests counts. Warm-up does not. | Leaving out idle time gives a lower figure. Counting warm-up energy but not its tokens gives a higher one. |
| **Failed requests** | Count their energy, but not their tokens | Leaving out their energy gives a lower figure. |
| **Building overhead** | Leave out building cooling and power losses outside the server | Including them gives a higher figure. |

To estimate the figure with building overhead, multiply by the site's average PUE. That is the building's total electricity divided by the electricity its computers use.

## Conditions to report

Even when the rules match, differences in these conditions can explain a gap.

- **Load:** how many requests ran at once, and their input and output length. A busier server usually uses less energy per token.
- **Model:** its name, size and number format, such as 8-bit weights.
- **Server:** the type and number of GPUs or other AI chips, and any power limit.
- **Software:** the serving software, its version and its main settings.

Token counts come from the model's own tokenizer, the tool that splits text into tokens. Two models can count the same text differently.

## Example

> Example 70B with 8-bit weights used 1.12 kWh per million output tokens. It ran on one server with eight Example GPUs (700 W limit each) and Example Engine 1.0. We measured at the AC power inlets for one hour, with idle time and failed requests included. About 20 requests ran at once, each with 1,000 input tokens (400 cached) and 250 output tokens. Building cooling is not included.

The calculation: 4.00 kWh ÷ 3,582,000 output tokens × 1,000,000 = 1.12 kWh per million.

These numbers are made up. They come from our [sample check of a supplier's claim](SAMPLE_CHECK.md).

## Units

To turn kWh per million tokens into joules per token, multiply by 3.6. For example, 1.12 kWh per million is 4.0 J per token.
