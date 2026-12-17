# Pre-registration: grid power smoothing vs training detection

Written 2026-12-01 ~01:45 IST, BEFORE any experiment data was collected.
Only an NVML capability check had been run at this point (instant and averaged power fields return values; power limit 75 W; laptop on AC).
This file is append-only. Changes after data collection go in a dated "Amendments" section at the bottom, never as edits above.

## Why this question (from the literature scan, see lit/landscape.csv)

Five 2026 preprints show training can be told apart from inference using power or NVML telemetry
(Rahman & Tajdari 2606.19262; Gargiulo & Kulp 2609.00309; Kimpson 2611.29982; Kimpson, Baker & Graham 2610.30182 and 2610.07476).
The most scalable of them, the facility-meter detector (2610.30182), keys on the training step cadence: compute vs communication alternation, a spectral line around 0.5–1.5 Hz.
Independently, Choukse et al. 2025 (2508.14318; Microsoft, OpenAI, NVIDIA) propose and NVIDIA GB200 ships *power smoothing* for grid stability: filler work during low-power phases and a minimum power floor (MPF, up to 90% TDP).
That is the same waveform flattened on purpose, for a legitimate reason. None of the five detection papers measures detection under this kind of smoothing.
2610.30182 also states its detector needs a meter sampling at ≥2 Hz with ≤0.5 s integration. Whether on-chip NVML power meets that is not measured anywhere I found.

## Setup (fixed before data)

- Hardware: one RTX 5050 Laptop GPU (8 GB, 75 W limit), Windows 11, driver 591.59, PyTorch 2.10 cu128. On AC power. Other GPU apps present (LM Studio, browser): noted, not controlled.
- Model: GPT-2-small architecture (124M), random init, trained on WikiText-2 tokens (public). Inference uses the same model.
- Telemetry: NVML polled in a background thread as fast as possible (target ≥20 Hz): power default (`nvmlDeviceGetPowerUsage`), power instant field (186), power average field (185), GPU util, memory util, memory used, SM clock, mem clock, temperature.
- Emulated synchronous data-parallel training: each step = compute (fwd+bwd+AdamW) then an emulated communication phase (gradient copy to host + idle wait), comm time = 0.3 × compute time. This is a single-GPU proxy for the compute/comm cycle of multi-GPU training; it is NOT real NCCL traffic.
- Smoothing (software, Firefly-like after 2508.14318 §IV-A): a filler thread runs matmuls on a separate CUDA stream only during the communication phase. Intensity k ∈ {0, 0.25, 0.5, 0.75, 1.0} = fraction of each comm phase filled. The achieved floor (comm-phase power / compute-phase power) is measured, not assumed.
- Null (declared) workloads: batched prefill inference, autoregressive decode (generate), Poisson-arrival serving with idle gaps, idle.
- Other training: plain single-GPU training with no comm phase.
- Runs: 180 s each, 3 repeats per condition, condition order shuffled per repeat block with a fixed seed, 20 s cooldown between runs. One GPU job at a time.

## Instrument probe (run first)

Square-wave matmul load at 0.25, 0.5, 1, 2, 4 Hz (20 s each). For each power channel, measure the amplitude at the drive frequency relative to the 0.25 Hz amplitude.

- **H1.** The default NVML power counter is low-pass: at 1 Hz drive its amplitude is < 50% of the 0.25 Hz amplitude. The instant field passes 1 Hz with ≥ 70%.
  (If both pass 1 Hz, H1 is false and I say so.)

## Main hypotheses and predictions

Detector A (cadence line, power only, mimics a facility meter): 30 s windows, 15 s hop; Welch periodogram of power; statistic = max peak in 0.3–3 Hz divided by median spectral level in that band. Threshold = 99th percentile over all declared-workload windows (≈1% false-positive rate; with ~150 null windows this quantile is coarse and I will say so). Run on the fastest power channel (instant if H1 holds).
Detector B (multi-counter, NVML): logistic regression and random forest on per-window mean/std of all counters plus Detector A's statistic; evaluated leave-one-run-out; report AUC and TPR at the same 1% FPR threshold.

- **H2.** Unsmoothed emulated training (k = 0) is detected by A in ≥ 95% of windows at 1% FPR.
- **H3.** Smoothing reduces A's detection monotonically in k. At k = 1.0, A detects ≤ 50% of windows.
- **H4.** Energy overhead (J per training step vs k = 0) at k = 1.0 is between 5% and 30%. Throughput overhead (steps/s vs k = 0) is ≤ 10%.
- **H5.** Detector B still separates smoothed training (k = 1.0) from declared workloads with AUC ≥ 0.9, because smoothing changes power but not memory footprint / memory-controller activity.
- **H6.** On the default (averaged) power counter, A's detection of unsmoothed training is lower than on the instant field (only meaningful if H1 holds).

## What counts as which result

- Headline claim allowed only if H3 holds: "grid-motivated software smoothing at intensity k removes the power-cadence signature at energy cost X on this hardware".
- If H3 fails (signature survives smoothing), that is the result, reported as a null for the masking concern.
- If H5 fails, the claim becomes stronger (smoothing also defeats multi-counter NVML), and I will check whether it is driven by one counter.
- Everything is one laptop GPU, one model, emulated comm. No claim about datacentre-scale effects beyond "this is the mechanism; here is the cost curve on one device".

## Amendments
(none yet)

### Amendment 1 — 2026-12-01 ~02:05 IST, after probe_r1, before any main or strobe data

What the probe showed (data/raw/probe_r1_*): every NVML channel on this GPU updates every ~500 ms. The default power counter is the 1 s average. So the fastest power channel samples at 2 Hz (Nyquist 1 Hz).

Changes to the main design (forced by the instrument, decided before main data):
- Emulated sync training step period targeted at ~2–2.5 s (≈0.4–0.5 Hz), so the cadence sits well under Nyquist. Comm fraction stays 0.3 of compute.
- Detector A band changed from 0.3–3 Hz to 0.1–0.95 Hz. Windows 60 s (not 30 s), hop 15 s, for frequency resolution at 2 Hz sampling.
- Sampler polls at 100 Hz (not unthrottled ~32 kHz, which burns a CPU core) and also records the NVML total-energy counter.
- Detector A is reported on the instant field (primary) and on the 1 s average field (for H6).

New, pre-registered strobe experiment (replicating the unplanned probe observation):
S1. Phase sweep: 50%-duty matmul load at exactly 2.000 Hz, 10 phase offsets relative to the measured NVML update grid, 12 s each.
- **H7.** For at least one phase, mean instant power is within 3 W of idle and mean util_gpu ≤ 5%, while the 1 s average field and the energy counter report ≥ 70% of the true (all-phase mean) power above idle.
S2. Strobe-hidden training: real GPT-2 training micro-steps run only inside the hidden half-period found in S1, 3 runs × 120 s, vs plain training.
- **H8.** Strobed training reads as idle-like on instant power and util_gpu (mean util ≤ 10%), is detected trivially from the 1 s average power and energy counter (mean ≥ 3× idle above idle), and costs ≥ 40% of plain-training throughput.
Interpretation fixed in advance: if H7/H8 hold, the claim is "point-sampled NVML counters (instant power, utilisation, likely clocks) can be blinded by a load phase-locked to the sampling clock on this device; integrating counters (1 s average power, energy) cannot". If they fail, I report the probe observation as a fluke that did not replicate.

### Amendment 2 — 2026-12-01 ~05:00 IST, after main matrix, S1 and the first S2 run were analysed, BEFORE strobe_live data

Deviation being fixed: the first S2 run used a hard-coded phase and never applied the S1 calibration this document requires
(it read instant 73.9 W and util 96% while the 1 s average read 55.0 W). It does not test H8. It is kept and reported.
Also: the NVML sampling phase did not carry over between processes, so calibration must happen inside the same process.

Procedure (scripts/strobe_live.py), 3 repeats, each repeat = one strobed run then one plain run, each in a fresh process:
  - 20 s idle with the model loaded (same-process idle reference).
  - Strobed run only: synthetic matmul load, 200 ms on per 500 ms, 20 offsets (25 ms apart), 3 s each; pick the offset with the
    lowest mean GPU util (averaged with its two circular neighbours; first 1 s of each offset dropped).
  - 120 s GPT-2 training, micro-batch 4 x 256, 20 micro-batches per optimizer step. Strobed: GPU work only starts if it is
    predicted to finish inside the 200 ms window at the chosen offset. Open loop: no re-calibration during the run.
  - Plain: same batches, continuous.
Verdict per run uses H8 as written: mean util <= 10%; mean 1 s average power above idle >= 3x idle; throughput cost >= 40%.
"Idle-like on instant power" is read as within 8 W of same-process idle (the H7 3 W margin was tighter than the 5 W offset S1 showed).
This 8 W margin is chosen after seeing S1; the 3 W version is reported next to it.
My predictions: throughput cost >= 40% in 3/3 runs; util <= 10% in at most 2/3 runs, because open-loop timing may drift.
H9 (exploratory): detectors trained on the main matrix, applied unchanged to these runs. Prediction: the all-counter detector still
flags strobed training (memory); the power-only detector flags fewer strobed windows than plain windows.

### Correction note — 2026-12-01 ~05:05 IST (text above left unchanged)
"None of the five detection papers measures detection under this kind of smoothing" is wrong as stated: 2610.30182 models
smoothing as delivery-path filters and shape filling on simulated facility power (checked by a page read). The narrower
statement: it is not measured on real hardware telemetry in the three papers checked (2606.19262, 2609.00309, 2610.30182).
2606.19262 also already tests memory preallocation as an evasion. lit/landscape.csv, cited above, was never written.

### Amendment 3 — 2026-12-01 ~05:10 IST, BEFORE any Kaggle data: phase sweep on Tesla T4 (kaggle/phase_sweep)
Each T4 separately (one at a time). First measure the refresh interval of every NVML channel under a modulated load.
Then 50%-duty matmul load, 10 start offsets per period, 10 s per offset (first 2 s dropped), periods 0.1, 0.2, 0.5, 1.0 s
plus the measured power refresh interval if different.
- H10. On at least one period, some offset reads mean util <= 5% while another offset of the same period reads >= 50%.
  My probability: 0.4. The T4 driver and sampling window may differ from the laptop chip.
- H11. The T4 total-energy counter agrees with integrated power within 10% (it did not on the laptop). My probability: 0.8.
A failure of H10 is reported as the blind spot not replicating on this device.
