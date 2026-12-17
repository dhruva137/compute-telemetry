# Can a GPU's own counters tell you it is training?

[![License: MIT](https://img.shields.io/badge/License-MIT-informational.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](docs/REPRODUCING.md)
[![GitHub stars](https://img.shields.io/github/stars/dhruva137/compute-telemetry?style=flat&color=ffcc00)](https://github.com/dhruva137/compute-telemetry/stargazers)

A GPU's built-in telemetry (utilisation, power, clocks, memory) is the cheapest evidence of what a machine is doing, and compute-subsidy and export-control schemes are starting to lean on it. This project asks how far an operator who controls only software timing can make those counters misdescribe the work, and reduces the answer to one number per counter: its **coverage ρ**, the share of each refresh period the counter actually looks at.

- **Laptop RTX 5050 (ρ ≈ 0.2).** The **same fixed workload** reads anywhere from **0% to 94.1% utilisation** and **9–91 W** instant power, depending only on when its bursts land against the ~500 ms refresh. A detector that catches normal training in **93.3%** of windows catches timing-evading training in **0–6.7%**, at a cost of **75.1–76.4%** of throughput.
- **Data-centre Tesla T4 (ρ ≈ 1), pre-registered replication.** The blind spot does **not** reproduce: across 80 runs a 50%-duty load read **46.5–52.5%** at every offset, utilisation tracked the true duty within **2.3%**, and the energy counter (broken on the laptop) matched integrated power within **9.3%**.
- **The model.** A counter with coverage ρ can be made to read idle for any load with duty d ≤ 1 − ρ, can overstate light work by up to 1/ρ, and cannot be fixed by randomising *when* the verifier reads it, only by randomising *where* the counter looks or by a gap-free counter. So ρ has to be measured per counter, per chip and driver; the Kaggle kit here does it in about half an hour on free GPUs.

**Testbed:** one RTX 5050 laptop GPU (75 W) and two Kaggle Tesla T4s · GPT-2 small (124M) in PyTorch · telemetry via NVML · pre-registered in [PREREG.md](PREREG.md) (H1–H11, 3 dated amendments, with a timing caveat stated in the paper) · append-only [RUNLOG.md](RUNLOG.md) · every headline number recomputed by `scripts/check_numbers.py` in CI.

📄 Paper: [paper/report.pdf](paper/report.pdf) (14 pp) · source: [paper/paper.tex](paper/paper.tex) · Word: [paper/paper.docx](paper/paper.docx)

---

## Key findings

| Question | Measured answer |
|---|---|
| Counter refresh period | laptop **~500 ms**; T4 utilisation **203 ms**, power and energy **101 ms** |
| Coverage ρ (share of each period the counter sees) | laptop utilisation **0.195**, instant power **0.205**; T4 utilisation **≈1** |
| Laptop: same fixed work, only burst timing changed → **utilisation** | **0% to 94.1%** |
| … → **instant power** | **9–91 W** |
| … → **1-second average power** | **45–53 W** (stable) |
| Laptop detector (all counters) → normal training / timed training | **93.3%** / **0–6.7%** of windows |
| Cost of evading on the laptop (3/3 repeats) | **75.1% / 75.9% / 76.4%** of throughput |
| T4: 50%-duty load, ten offsets × four periods × two GPUs (H10) | **46.5–52.5%** everywhere: **no blind spot** |
| T4 energy counter vs integrated power, 80 runs (H11) | max **9.3%**, mean **3.0%**: held (post-hoc duty sweep: up to 24%) |
| New AI compute capacity (Epoch AI estimates) | doubling about every **9 months** |

Every number comes from the committed outputs in [results/](results/). The detector test and the window model are post hoc or exploratory; see [Limitations](#limitations).

**Fig. 1 — the timing blind spot.** Same 50%-duty load at 2.000 Hz, ten phase offsets across the ~500 ms NVML refresh grid: point-sampled counters swing from idle-like to full-load readings, while the 1-second average barely moves.

![Timing blind spot](figures/fig1_timing_blindspot.png)

**Fig. 2 — what the detector sees.** Trained on the 32-run matrix, applied unchanged to the 6 live runs.

![Detection](figures/fig2_detection.png)

**Fig. 3 — what evasion costs.** Each strobed run versus its paired plain run; the pre-registered threshold was a loss of at least 40%.

![Evasion cost](figures/fig3_evasion_cost.png)

**Fig. 4 — the one honest tell.** Training leaves a ~2.4× larger memory footprint than inference (though removing memory features does not fix the detector's miss above).

![Memory footprint](figures/fig4_memory.png)

**Fig. 5 — the coverage model** fitted to the laptop, and **Fig. 6 — where randomness has to live** (in the counter, not the reader).

![Window model](figures/fig5_window_model.png)

![Defences](figures/fig6_defences.png)

**Fig. 7 — the growth lens.** How fast a fixed verification effort falls behind the compute build-out.

![Growth](figures/fig7_growth.png)

**Fig. 8 — the T4 replication.** Left: the laptop's 0–94% swing against flat T4 readings. Right: T4 utilisation tracks the true duty cycle, as a gap-free counter should.

![T4 replication](figures/fig8_t4.png)

Figs. 1–4 regenerate with `python scripts/make_report_figures.py`; Fig. 5–6 with `scripts/model_sampling.py`, Fig. 7 with `scripts/geo_growth.py`, Fig. 8 with `scripts/analyze_t4.py --fig-from results/t4.json` (all PNG + SVG).

## Why it matters

India's IndiaAI Mission empanels ~38,000+ GPUs through cloud providers and reimburses compute after the fact: foundation-model builders have had close to 100% of their compute bills covered (Rs 1,058 cr of Rs 1,068 cr went to nine model builders, per ThePrint), while most other users receive ~40%. Whenever payment depends on *what* the compute was used for, someone has to classify the workload — and that classification will run on vendor telemetry like NVML unless its failure modes are known. This testbed prices those failure modes on hardware that fits in a backpack: blinding the point-sampled counters takes nothing but burst timing, it defeats a classifier built on all the counters, and the reading that survives it — power averaged over time — is the kind of signal verification schemes should be written around.

## Repository structure

```text
compute-telemetry/
├── PREREG.md                  # Pre-registration (H1–H6) + 3 dated amendments (H7–H11); timing caveat in the paper, §4
├── RUNLOG.md                  # Append-only run log: every run, outcome, deviation
├── paper/
│   ├── paper.tex              # Paper body (pastes into any shared Overleaf template)
│   ├── report.tex             # Standalone wrapper: documentclass, fonts, title block
│   ├── refs.bib               # 23 references
│   ├── report.pdf             # Rendered paper (14 pp, A4)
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
│   ├── make_report_figures.py # Figs 1–4 from the results JSONs
│   ├── refresh.py             # Fits a counter's refresh period from when its value changes (self-test included)
│   ├── window_fit.py          # Per-reading coverage estimator: fits each counter's window w and ρ = w/T
│   ├── model_sampling.py      # Coverage model P1–P5, closed form checked by simulation → Figs 5–6
│   ├── geo_growth.py          # Growth and Asia-Pacific arithmetic → results/geo_growth.json, Fig 7
│   ├── analyze_t4.py          # T4 replication: H10/H11 verdicts, refresh and window fits → results/t4.json, Fig 8
│   └── check_numbers.py       # Recomputes every headline number and checks it against results/ (runs in CI)
├── data/
│   ├── sample/                # 3 example runs, committed (see "Sample data")
│   └── raw/                   # Full raw telemetry — NOT in git (GitHub Release asset)
├── results/
│   ├── results.json           # Main-matrix + strobe S1/S2 analysis
│   ├── live.json              # Calibrated strobe runs: per-run stats, H8, H9
│   ├── windows.csv            # Per-window detector features (60 s windows, 15 s hop)
│   ├── model_sampling.json    # Coverage-model numbers behind Figs 5–6
│   ├── geo_growth.json        # Growth lens and Asia-Pacific numbers
│   └── t4.json                # T4 replication summary (raw T4 traces stay in the private Kaggle output)
├── figures/                   # fig1–fig8 (PNG + SVG)
├── docs/
│   ├── REPRODUCING.md         # Environment, pipeline order, validation numbers, sample quickstart
│   └── strategy/              # Compute-governance strategy notes
└── kaggle/
    ├── phase_sweep/           # Pre-registered T4 phase sweep (Amendment 3), run 18 Dec 2026
    └── duty_sweep/            # Post-hoc T4 duty sweep testing the coverage model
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

No GPU? `python scripts/check_numbers.py` recomputes every headline number (laptop sweep, H8, window fits, T4 verdicts, growth arithmetic) from the committed data and results in under a minute. To measure ρ on another GPU, run `kaggle/phase_sweep/sweep.py` and `kaggle/duty_sweep/duty_sweep.py` on it (about 30 minutes on Kaggle's free T4s), then `python scripts/analyze_t4.py --t4-dir <outputs> --out t4_full.json --compact t4.json`.

Full guide — environment, NVML requirements, hardware notes, the reference numbers to validate against, and a **no-GPU sample-data quickstart**: **[docs/REPRODUCING.md](docs/REPRODUCING.md)**.

## Sample data

`data/sample/` holds three complete example runs, committed to git, that you can explore **without any GPU**:

- `strobe_s1` — the phase sweep behind Fig. 1 (recomputing its per-phase means from the raw CSV reproduces the 0–94.1% utilisation range);
- `live_plain_r0` and `live_strobe_r0` — a paired plain vs strobed training run (util 67.8% vs 0.2%, instant 52.2 W vs 8.9 W).

Each run is three files: `<name>_telemetry.csv` (all 11 NVML channels at ~100 Hz), `<name>_events.csv` (phase markers) and `<name>_meta.json`. The **full 32-run raw dataset is not in git** — it ships as the GitHub Release asset (`compute-telemetry_data-raw.zip`); download, unzip into `data/raw/`, and the whole analysis pipeline runs unchanged.

## Limitations

These are the honest limits of what this repo can claim:

- **Small hardware sample.** The attack results come from one NVIDIA RTX 5050 laptop GPU (8 GB, 75 W limit) on Windows 11, driver 591.59. The replication used two Tesla T4s on one cloud (driver 580.178.04), and did **not** reproduce the blind spot. A100, H100, H200 and L40S were not measured here; the A100/H100 power window in the paper comes from published work.
- **The NVML total-energy counter is unusable on the laptop** (430–541 W implied at idle), so laptop energy was integrated from 1-second average power instead. On the T4 it worked (H11).
- **The coverage model is post hoc.** It was fitted after the laptop sweep; the T4 duty sweep that tests it was also decided after the pre-registered T4 run.
- **Pre-registration timing.** The hand-written registration times are later than some run timestamps for the laptop work, so their order cannot be verified; the paper (§4) and RUNLOG.md state this and report both thresholds where an amendment changed one. The T4 amendment was in the first public commit before the T4 run.
- **The detector test was declared exploratory.** The strobe experiments and the ≥40% evasion-cost threshold were pre-registered (PREREG.md + Amendment 2); applying matrix-trained detectors to the live runs — the 93.3%-vs-0% headline — was written down in advance but labelled exploratory (Amendment 2, H9). Its prediction, that the all-counter detector would still catch strobed training through memory, failed.
- **An operator who controls the driver/firmware can spoof all software readings.** This testbed measures what burst timing alone does to counters read through the ordinary NVML interface; it does not bound a determined adversary with host control (see the related work in the paper: Gargiulo & Kulp on external power probing; Poynting on whitebox evasion as the baseline).

## Roadmap

- **Measure ρ on the parts in subsidy pools** — run the Kaggle kit on A100, H100, H200 and L40S, across drivers, and publish a coverage table.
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
