# Policy memo: what GPU telemetry can prove

**To:** Colleagues designing usage-based compute programmes (IndiaAI Mission and comparable schemes)
**From:** Dhruva P Gowda, independent researcher; testbed: [github.com/dhruva137/compute-telemetry](https://github.com/dhruva137/compute-telemetry)
**Date:** 2026-12-18
**Re:** Evidence standards for compute subsidies and use-based rules — what GPU telemetry can and cannot prove

**Bottom line.** Do not let the programme accept operator-read GPU utilisation or instant power as evidence of what compute was used for. On a one-laptop testbed (RTX 5050, GPT-2 small, NVML, all runs pre-registered), the same fixed training work, re-timed against the counter refresh, reported 0% to 94.1% utilisation and 9 to 91 W instant power; only 1-second average power held steady (45-53 W), because it accumulates energy over time rather than sampling a moment. Require accumulating energy counters with raw values, sampled at unannounced times, and independent metering for large claims.

## Three evidence points

1. **Snapshot readings are evadable by timing alone.** NVML counters refresh about every 500 ms (2 Hz). Work scheduled between refreshes is invisible: the interface returns the previous value regardless of what the GPU is doing. Same work, only burst timing changed — utilisation 0% to 94.1%, instant power 9-91 W, 1-second average power stable at 45-53 W. The only honest reading was the integral.
2. **Trained detectors inherit the blind spot.** A random-forest classifier on all NVML counters, in the style of published detectors that report ~98% accuracy on cooperative workloads, caught normal training in 93.3% of windows but caught the timed ("strobed") variant in 0% (logistic regression: 6.7%). Removing memory features entirely did not fix the miss (~0%), so the failure sits in the power, utilisation and clock channels, which read idle-like. Accuracy on cooperative workloads is not accuracy under evasion.
3. **Evasion costs ~75% throughput, and the IndiaAI differential absorbs that.** Strobing cost 75.1%, 75.9% and 76.4% of throughput in 3/3 repeats (pre-registered threshold: at least 40% held). But with model builders' bills covered at close to 100% and most other users at about 40%, the arithmetic still favours the attacker: Rs 100 of GPU-hours run honestly in the 40% tier costs Rs 60 out of pocket; run strobed on near-fully-covered machines it costs about 4x gross (Rs 400) but only ~Rs 4 to the operator — a ~93% cut. Break-even is around a 60x slowdown; the attack costs 4x. Where the subsidy pays the bill, it also pays the cost of cheating it.

## Evidence hierarchy for compute rules

| Tier | Evidence | Defeated only by | Appropriate use |
|---|---|---|---|
| 1 | Independent physical meters (facility power, external current probe, ping-latency location check) | Physics, or visible on-site fraud | Large claims; export controls |
| 2 | Accumulating counters (energy over time), raw values, sampled at unannounced times | Deliberate driver/firmware tampering (forensically visible) | Default standard for payment and permission decisions |
| 3 | Operator point-samples (utilisation, instant power, clocks) | Pure timing; no tampering needed | Cooperative monitoring only — never adversarial claims |

Poynting's proposal to sample at secret random times helps only in Tier 2: reading a 500 ms-stale snapshot at an unpredictable moment still returns the last refreshed value. The counter itself is the problem; randomising the reader cannot recover what happened between refreshes.

## Three asks

1. **Write evidence classes into empanelment contracts.** Payment or permission decisions require accumulating energy counters with raw values; point-in-time utilisation and instant-power readings are inadmissible as evidence of what ran.
2. **Add unannounced sampling with audit rights.** The programme may read counters at times the operator cannot predict — and should verify per device that the raw accumulating counter actually works (this laptop's NVML energy counter implied ~425 W at idle and was unusable).
3. **Require independent metering above a threshold and pre-register the protocol.** Claims above, say, Rs 10 crore should carry facility-level metering or external power-probe audits (nine builders hold ~99% of used subsidy — the tail is the money). Publish what will be checked and how.

## Limits

One consumer laptop GPU, one driver; no data-centre replication yet (an NVIDIA T4 sweep is prepared but not run); the detector comparison was exploratory, not pre-registered; and an operator who controls the driver or firmware can spoof all software readings. The hierarchy raises the cost of lying — from free (timing) to forensic fraud — it does not make lying impossible.
