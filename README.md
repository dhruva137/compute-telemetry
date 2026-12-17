# Can a GPU's own counters tell you it is training?

[![License: MIT](https://img.shields.io/badge/License-MIT-informational.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](docs/REPRODUCING.md)
[![GitHub stars](https://img.shields.io/github/stars/dhruva137/compute-telemetry?style=flat&color=ffcc00)](https://github.com/dhruva137/compute-telemetry/stargazers)

A GPU's built-in telemetry — utilisation, power, clocks, memory — is the cheapest available evidence of what a machine is really doing, and compute-subsidy programmes are starting to lean on it. On one consumer laptop GPU, this pre-registered testbed shows that the **same fixed workload** can report anywhere from **0% to 94.1% utilisation** and **9–91 W** of instant power depending only on when its bursts are timed against the GPU's ~500 ms counter refresh. A classifier trained on every NVML counter catches normal training in **93.3%** of windows but the timing-evading ("strobed") version **0%** of the time — and the evasion is not free, costing **75.1%–76.4%** of training throughput in 3/3 repeats.

**Testbed:** one NVIDIA RTX 5050 laptop GPU (75 W limit) · GPT-2 small (124M) trained in PyTorch · telemetry read via NVML · pre-registered in [PREREG.md](PREREG.md) with 3 amendments · append-only [RUNLOG.md](RUNLOG.md) · 32 main runs + 6 live strobe runs.

📄 Paper: [paper/report.pdf](paper/report.pdf) · source: [paper/paper.tex](paper/paper.tex) · editable Word: [paper/paper.docx](paper/paper.docx)

---

## Key findings

| Question | Measured answer |
|---|---|
| How often do NVML counters update on this GPU? | every ~500 ms (~2 Hz) |
| Same fixed work, only burst-timing changed → reported **utilisation** | **0% to 94.1%** |
| … → reported **instant power** | **9–91 W** |
| … → **1-second average power** (same sweep) | **45–53 W** (stable) |
| Matrix-trained detector (random forest, all counters) → **normal training** | caught **93.3%** of windows |
| Same detector → **strobed (timing-evading) training** | caught **0%** (logistic-regression variant: **6.7%**) |
| Detector with **all memory features removed** → strobed training | still **~0%** — the miss is power/util/clock reading idle-like, not a memory artefact |
| **Cost of evading** (throughput loss, 3/3 repeats) | **75.1% / 75.9% / 76.4%** (pre-registered ≥40% threshold held) |
| GPU **memory**: training vs inference | **~6.5 GB vs ~2.7 GB** |

Every number comes from the committed analysis outputs ([results/results.json](results/results.json), [results/live.json](results/live.json)). The detector test was exploratory — see [Limitations](#limitations).

**Fig. 1 — the timing blind spot.** Same 50%-duty load at 2.000 Hz, ten phase offsets across the ~500 ms NVML refresh grid: point-sampled counters swing from idle-like to full-load readings, while the 1-second average barely moves.

![Timing blind spot](figures/fig1_timing_blindspot.png)

**Fig. 2 — what the detector sees.** Trained on the 32-run matrix, applied unchanged to the 6 live runs.

![Detection](figures/fig2_detection.png)

**Fig. 3 — what evasion costs.** Each strobed run versus its paired plain run; the pre-registered threshold was a loss of at least 40%.

![Evasion cost](figures/fig3_evasion_cost.png)

**Fig. 4 — the one honest tell.** Training leaves a ~2.4× larger memory footprint than inference (though removing memory features does not fix the detector's miss above).

![Memory footprint](figures/fig4_memory.png)

All figures regenerate with `python scripts/make_report_figures.py` (PNG + SVG).

## Why it matters

India's IndiaAI Mission empanels ~38,000+ GPUs through cloud providers and reimburses compute after the fact: foundation-model builders have had close to 100% of their compute bills covered (Rs 1,058 cr of Rs 1,068 cr went to nine model builders, per ThePrint), while most other users receive ~40%. Whenever payment depends on *what* the compute was used for, someone has to classify the workload — and that classification will run on vendor telemetry like NVML unless its failure modes are known. This testbed prices those failure modes on hardware that fits in a backpack: blinding the point-sampled counters takes nothing but burst timing, it defeats a classifier built on all the counters, and the reading that survives it — power averaged over time — is the kind of signal verification schemes should be written around.

## Repository structure

```text
compute-telemetry/
├── PREREG.md                  # Pre-registration (H1–H6) + 3 dated amendments (H7–H11), written before each sweep
├── RUNLOG.md                  # Append-only run log: every run, outcome, deviation
├── paper/
│   ├── paper.tex              # Paper body (pastes into any shared Overleaf template)
│   ├── report.tex             # Standalone wrapper: documentclass, fonts, title block
│   ├── refs.bib               # 9 references
│   ├── report.pdf             # Rendered paper (6 pp, A4)
│   └── paper.docx             # Editable Word version
├── scripts/
│   ├── telemetry.py           # Background NVML sampler shared by every runner (module, no CLI)
│   ├── prep_data.py           # Tokenise WikiText-2 with the GPT-2 tokenizer → data/*.npy
│   ├── probe_bandwidth.py     # H1 probe: square-wave load, measures each counter's true refresh & bandwidth
│   ├── analyze_probe.py       # H1 probe analysis
│   ├── run_condition.py       # One workload condition for a fixed duration (idle / inference×3 / training / filler)
│   ├── run_matrix.py          # Main matrix: 11 conditions × 3 shuffled repeats × 180 s, then strobe S1/S2
│   ├── strobe.py              # Strobe S1 (phase sweep) and S2 (strobe-hidden training)
│   ├── strobe_live.py         # Calibrated strobe training runs (PREREG Amendment 2)
│   ├── analyze_main.py        # Pre-registered main analysis → results/results.json, results/windows.csv
│   ├── analyze_live.py        # Live-run analysis (H8, H9) → results/live.json
│   └── make_report_figures.py # Regenerates figures/*.png + .svg from the results JSONs
├── data/
│   ├── sample/                # 3 example runs, committed (see "Sample data")
│   └── raw/                   # Full raw telemetry — NOT in git (GitHub Release asset)
├── results/
│   ├── results.json           # Main-matrix + strobe S1/S2 analysis
│   ├── live.json              # Calibrated strobe runs: per-run stats, H8, H9
│   └── windows.csv            # Per-window detector features (60 s windows, 15 s hop)
├── figures/                   # fig1–fig4, generated by scripts/make_report_figures.py
├── docs/
│   ├── REPRODUCING.md         # Environment, pipeline order, validation numbers, sample quickstart
│   └── strategy/              # Compute-governance strategy notes
└── kaggle/
    └── phase_sweep/           # Prepared (not yet run) NVIDIA T4 replication (PREREG Amendment 3)
```

## Reproduce

Everything regenerates from a clean checkout on one NVIDIA-GPU machine in ~3 hours:

```bash
pip install -r requirements.txt
cd scripts && python prep_data.py && cd ..     # one-time: tokenise WikiText-2
python scripts/run_matrix.py                  # 32-run main matrix + strobe S1/S2 (~2.5 h)
cd scripts
python strobe_live.py strobe ../data/raw/live_strobe_r0 120
python strobe_live.py plain  ../data/raw/live_plain_r0  120    # repeat both for r1, r2
cd ..
python scripts/analyze_main.py                # → results/results.json, results/windows.csv
python scripts/analyze_live.py                # → results/live.json
python scripts/make_report_figures.py          # → figures/fig1–fig4 (.png + .svg)
```

Full guide — environment, NVML requirements, hardware notes, the reference numbers to validate against, and a **no-GPU sample-data quickstart**: **[docs/REPRODUCING.md](docs/REPRODUCING.md)**.

## Sample data

`data/sample/` holds three complete example runs, committed to git, that you can explore **without any GPU**:

- `strobe_s1` — the phase sweep behind Fig. 1 (recomputing its per-phase means from the raw CSV reproduces the 0–94.1% utilisation range);
- `live_plain_r0` and `live_strobe_r0` — a paired plain vs strobed training run (util 67.8% vs 0.2%, instant 52.2 W vs 8.9 W).

Each run is three files: `<name>_telemetry.csv` (all 11 NVML channels at ~100 Hz), `<name>_events.csv` (phase markers) and `<name>_meta.json`. The **full 32-run raw dataset is not in git** — it ships as the GitHub Release asset (`compute-telemetry_data-raw.zip`); download, unzip into `data/raw/`, and the whole analysis pipeline runs unchanged.

## Limitations

These are the honest limits of what this repo can claim:

- **One consumer laptop GPU, one driver.** All measurements are from a single NVIDIA RTX 5050 laptop GPU (8 GB, 75 W limit) on Windows 11, driver 591.59. Nothing here is a claim about data-centre parts.
- **The NVML total-energy counter is unusable on this laptop** (430–540 W implied at idle), so energy was integrated from 1-second average power instead.
- **The detector test was declared exploratory.** The strobe experiments and the ≥40% evasion-cost threshold were pre-registered (PREREG.md + Amendment 2); applying matrix-trained detectors to the live runs — the 93.3%-vs-0% headline — was written down in advance but labelled exploratory (Amendment 2, H9). Its prediction, that the all-counter detector would still catch strobed training through memory, failed.
- **No data-centre GPU replication yet.** An NVIDIA T4 sweep on Kaggle is prepared (`kaggle/phase_sweep/`, PREREG Amendment 3, H10–H11) but has not been run.
- **An operator who controls the driver/firmware can spoof all software readings.** This testbed measures what burst timing alone does to counters read through the ordinary NVML interface; it does not bound a determined adversary with host control (see the related work in the paper: Gargiulo & Kulp on external power probing; Poynting on whitebox evasion as the baseline).

## Roadmap

- **Data-centre replication** — run the prepared NVIDIA T4 phase sweep on Kaggle, then extend to a broader data-centre GPU matrix (H10/H11).
- **Energy-counter tamper-resistance** — the 1-second average power channel resisted timing evasion here; test whether integrated-energy counters (where usable) can anchor billing-grade verification, and how they fail.
- **Multi-GPU / multi-node** — real distributed training adds NCCL communication cadence and aggregated load; extend the strobe analysis to multi-GPU training and the facility-meter detectors it would defeat.

## Citation

If you use this repository, please cite it (GitHub's "Cite this repository" button uses the same metadata, [CITATION.cff](CITATION.cff)):

```bibtex
@software{gowda2026compute-telemetry,
  author       = {Gowda, Dhruva P},
  title        = {Can a GPU's own counters tell you it is training? A low-cost GPU-telemetry testbed},
  year         = {2026},
  month        = {12},
  publisher    = {GitHub},
  version      = {1.0.0},
  url          = {https://github.com/dhruva137/compute-telemetry},
  license      = {MIT}
}
```

## License

[MIT](LICENSE) — code, documentation and figures. The raw telemetry in the GitHub Release asset is released under the same terms.
