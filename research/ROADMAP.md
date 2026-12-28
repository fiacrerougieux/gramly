# Scientific roadmap

The [programme targets](benchmarks/README.md) guide the next experiments. Historical reports retain their original criteria. Each hypothesis below can fail independently.

## GR-01 · Predicting energy per token · Active

**Can better throughput estimates improve joules per generated token?** We expect a learned throughput correction to outperform the analytical candidate when server power is held fixed.

Fit on [throughput references](../reports/Throughput%20references.json) and test by held-out GPU family on MLPerf AC measurements. The [hybrid study](../reports/Hybrid%20validation.md) found higher energy error than the original candidate. Hardware and workloads vary together. Next, freeze both predictions and compare paired errors on the same workload on a new server.

## GR-02 · Busy and quiet servers · First test done

**Does a saturation curve transfer across demand regimes?** We expect it to beat median throughput gains from comparable workloads.

Fit on ML.ENERGY limit sweeps with checkpoint holdouts. Test the frozen curve using peak concurrency on [Kestrel](../studies/kestrel/README.md). Empirical gain won there and in the [backlog study](../reports/Load%20validation.md). Peak concurrency and configured limits differ. Next, record active sequences at every engine step under both timed and backlogged demand.

## GR-03 · From the GPU to the grid · Active

**When does a site average misstate the electricity drawn from the grid?** We expect aligned site and supply measurements to reduce error against grid import meters compared with a fixed overhead multiplier.

Compare [facility ratings](../studies/facilities/README.md) with [provider assumptions](../data/provider_zones.json). The ratings span a wider range than some model scenarios. Sites lack request-level matches.

The first step, from GPU to server, has [paired readings](../reports/Light%20load%20validation.md#when-one-fixed-multiplier-fails). One fixed multiplier is typically within 1.07 times on busy eight-GPU servers and off by 1.63 times on quiet hours. These are few servers, and most use their own sensors. The steps after the server still lack paired readings.

Next, reconcile simultaneous IT, facility, on-site generation, storage and grid import records over an agreed interval.

## GR-04 · How wide should our ranges be? · Planned

**Do nominal 90% intervals cover unseen hardware?** We expect group-level calibration to improve coverage over pooled residuals at comparable interval width.

The [hybrid intervals](../reports/Hybrid%20validation.md) covered 12 of 18 MLPerf AC runs. Shared systems limit independent evidence. No prospective calibration result exists. Next, freeze residual quantiles on calibration systems and report coverage and width by hardware family on untouched systems.

## GR-05 · What providers publish · Active

**Which disclosures narrow an estimate most?** We expect verified execution region and measured energy to reduce scenario spread more than provider identity alone.

Use the [disclosure index](../docs/disclosure-index.html) and [minimum disclosure study](../reports/Minimum%20provider%20disclosure.md) to vary known fields one at a time. The study estimates sensitivity under assumptions. Public reporting does not confirm individual request routing. Next, compare the narrowing with independently metered endpoint records.

## GR-06 · Testing on a new server · Looking for partners

**Can the model meet the targets on an unseen dedicated server?** We expect mode plus cap to outperform cap alone under controlled arrivals. Any load-aware model must also beat constant server power.

The [pilot](../studies/server_meter/README.md) has synthetic checks only. Next, collect a randomised sweep with independently metered AC, compare paired forecasts and publish failures and exclusions. One machine cannot establish transfer. Reserve a second site for replication.
