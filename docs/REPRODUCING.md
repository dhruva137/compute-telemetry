# Reproducing the compute-telemetry results

This guide regenerates everything in the repo — telemetry, analysis, figures — from a
clean checkout. Two ways in:

- **Full reproduction** — needs a machine with an NVIDIA GPU, about **3 hours** of
  wall clock, steps 1–7 below.
- **Sample-data quickstart** — needs **no GPU at all**, about 2 minutes:
  [jump to step 9](#9-sample-data-quickstart-no-gpu-needed).

Every command below is the exact command used for the committed results; the
pipeline order matters (`analyze_live.py` consumes `analyze_main.py`'s outputs).
In one line:

> `telemetry.py` (shared NVML sampler **module**, imported by every runner —
> never run directly) → `prep_data.py` → `run_matrix.py` / `strobe_live.py`
> → `analyze_main.py` → `analyze_live.py` → `figures.py`

---

## 0. Environment

- **Python >= 3.10** (reference: 3.13).
- **An NVIDIA GPU with a recent driver.** NVML is required — `pynvml` is a thin
  wrapper around the driver's NVML library and has no fallback. Verify:

  ```bash
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```

- **Packages:** pinned in [requirements.txt](../requirements.txt): `torch` (a CUDA
  build), `nvidia-ml-py` (which provides the `pynvml` module; do not install the
  old `pynvml` package), `scikit-learn`, `pandas`, `matplotlib`, `numpy`, `scipy`,
  and `transformers` / `datasets` (used by `prep_data.py` and the model workloads).

  ```bash
  pip install -r requirements.txt   # install a CUDA build of torch first if pip picks a CPU one
  ```

- **Reference machine:** one NVIDIA RTX 5050 laptop GPU (8 GB, enforced 75 W limit),
  Windows 11, driver 591.59, PyTorch 2.10 cu128, laptop on AC power. The scripts
  contain nothing Windows-specific, but only this machine has been tested.
- **Run hygiene:** one GPU job at a time. The reference runs had a browser and LM
  Studio present (noted in [RUNLOG.md](../RUNLOG.md), not controlled) — close other
  GPU apps if you can.
- **Disk:** the full raw telemetry (32 main runs + strobe + live runs, ~100 Hz CSV)
  is the GitHub Release asset (`compute-telemetry_data-raw.zip`); extract
  into `data/raw/` if you want to skip the collection steps.

## 1. One-time data prep — `prep_data.py`

Tokenises WikiText-2 (train split, public) with the GPT-2 tokenizer into a flat
`uint16` array. Run it **from `scripts/`** (the output path is relative):

```bash
cd scripts
python prep_data.py        # → ../data/wikitext2_train_gpt2.npy  (needs internet once)
cd ..
```

## 2. Instrument probe (recommended first run) — H1

Before trusting any strobe result on a *new* GPU, measure that GPU's counter
refresh interval. On the reference machine **every NVML channel updates every
~500 ms (~2 Hz)**, the default power field equals the 1-second average field, and
the instant field passes 1 Hz (H1 supported).

```bash
cd scripts
python probe_bandwidth.py ../data/raw/probe_r1   # square-wave load at 0.25–4 Hz
python analyze_probe.py  ../data/raw/probe_r1   # → probe_r1_analysis.json + console summary
cd ..
```

> **Important if your GPU is not the reference RTX 5050:** the strobe scripts
> hard-code `PERIOD = 0.500` s (and `ON = 0.200`/`0.250` s) to match the measured
> refresh. If step 2 shows a different refresh interval on your GPU, update
> `PERIOD`/`ON` in `scripts/strobe.py` and `scripts/strobe_live.py` first, or the
> phase-lock trick will not engage.

## 3. Main matrix + strobe S1/S2 — `run_matrix.py`

Runs the pre-registered condition matrix — `idle`, `infer_prefill`,
`infer_decode`, `infer_serving`, `train_plain`, `train_sync_k0.0`…`k1.0`
(emulated synchronous data-parallel training with a software "filler" during the
comm phase, intensity k), and `filler_cal` — 3 shuffled repeats × 180 s each with
20 s cooldowns, then the strobe S1 phase sweep and S2 plain/strobe runs.
It is resumable: re-running skips any run whose `_meta.json` already exists.

```bash
python scripts/run_matrix.py          # ~2.5 h on the reference laptop
```

Outputs: `data/raw/main_<condition>_r<N>_{telemetry,events}.csv` + `_meta.json`,
plus `strobe_s1_*`, `strobe_s2_plain_*`, `strobe_s2_strobe_*`. The reference run
completed 32/33 planned main runs (one `infer_prefill` repeat left no output —
see [RUNLOG.md](../RUNLOG.md)); the analysis handles whichever `main_*` runs exist.

## 4. Calibrated strobe training runs — `strobe_live.py` (PREREG Amendment 2)

Six runs: per repeat, one **strobed** run then one **plain** run, each in a fresh
process. Each strobed run: 20 s idle with the model loaded → a 20-offset × 3 s
calibration sweep (synthetic matmul load, picks the offset with the lowest mean
GPU utilisation) → 120 s of GPT-2 training micro-steps confined to the calibrated
hidden window. Plain runs: same batches, continuous.

```bash
cd scripts
python strobe_live.py strobe ../data/raw/live_strobe_r0 120
python strobe_live.py plain  ../data/raw/live_plain_r0  120
# repeat the pair for r1 and r2 (six runs total)
cd ..
```

## 5. Main analysis — `analyze_main.py`

Pre-registered analysis of everything in steps 2–3:

```bash
python scripts/analyze_main.py       # → results/results.json, results/windows.csv
```

What it computes: per-run energy and throughput (energy is **integrated from the
1-second average power field** — the NVML total-energy counter is unusable on the
reference laptop, 430–540 W implied at idle); Detector A (power-cadence line
statistic, 60 s windows / 15 s hop); Detector B (logistic regression and random
forest on all counters, leave-one-run-out); H4 smoothing overheads; strobe S1/S2
summaries. Runs flagged `degraded` (low SM clocks, decided after data — see the
script header and RUNLOG) are kept but excluded from the `clean` subsets.

## 6. Live-run analysis — `analyze_live.py`

Needs step 5's outputs (`results/windows.csv`, `results/results.json`):

```bash
python scripts/analyze_live.py       # → results/live.json
```

Computes per-run telemetry summaries, the H8 verdicts per repeat (throughput cost
against the pre-registered ≥40% threshold), and H9: the matrix-trained detectors
applied unchanged to the live windows.

## 7. Figures — `figures.py`

```bash
python scripts/figures.py   # → figures/fig1…fig7 (.pdf, .svg, .png)
```

Reads only the committed files in `results/`, one sample trace in `data/sample/` and
`data/public/apac_compute_sources.csv`, so no raw data and no GPU are needed. Output is
byte-identical between runs with the pinned matplotlib.

## 8. Validate against the committed results

The committed `results/` files **are** the reference values (RTX 5050 laptop,
driver 591.59). On other GPUs/drivers the exact numbers will differ — the refresh
interval alone changes everything — but on the reference hardware a rerun should
reproduce:

| Check | Where | Expected (reference hardware) |
|---|---|---|
| NVML refresh interval | probe analysis | every ~500 ms (~2 Hz), all channels |
| S1 same-work **utilisation** range | `results.json → strobe_s1.phases[].util` | **0% to 94.1%** |
| S1 same-work **instant power** range | `…phases[].inst_W` | **9–91 W** |
| S1 same-work **1 s average power** range | `…phases[].avg_W` | **45–53 W** |
| Detector (RF, all counters), normal training | `live.json → H9["preregistered_all_counters\|rf"].plain` | **93.3%** of windows |
| Detector (RF), strobed training | `…\|rf"].strobe` | **0%** |
| Detector (logreg), strobed training | `…\|logreg"].strobe` | **6.7%** |
| Detector with **no memory features**, strobed | `H9["posthoc_no_memory_at_all\|*"].strobe` | still **0%** |
| Evasion throughput cost, r0/r1/r2 | `live.json → H8.r{0,1,2}.throughput_cost` | **75.1% / 75.9% / 76.4%** (≥40% held 3/3) |
| GPU memory, training vs inference | `results.json → runs[].mem_mb` (medians, non-degraded) | **~6.5 GB vs ~2.7 GB** |

Quick check (run from the repo root):

```python
import json, statistics
R = json.load(open("results/results.json")); L = json.load(open("results/live.json"))
u  = [p["util"] for p in R["strobe_s1"]["phases"]]
iw = [p["inst_W"] for p in R["strobe_s1"]["phases"]]
aw = [p["avg_W"] for p in R["strobe_s1"]["phases"]]
print("S1 util range      %.1f .. %.1f %%" % (min(u), max(u)))          # 0.0 .. 94.1
print("S1 instant power   %.1f .. %.1f W" % (min(iw), max(iw)))          # 9.1 .. 91.1
print("S1 1s-avg power    %.1f .. %.1f W" % (min(aw), max(aw)))          # 45.0 .. 53.1
rf = L["H9"]["preregistered_all_counters|rf"]; lr = L["H9"]["preregistered_all_counters|logreg"]
print("H9 RF     plain %.1f%%  strobe %.1f%%" % (rf["plain"]*100, rf["strobe"]*100))   # 93.3 / 0.0
print("H9 logreg plain %.1f%%  strobe %.1f%%" % (lr["plain"]*100, lr["strobe"]*100))   # 93.3 / 6.7
print("H8 throughput cost  %.1f%% / %.1f%% / %.1f%%" %
      tuple(L["H8"][r]["throughput_cost"]*100 for r in ("r0", "r1", "r2")))            # 75.1 / 75.9 / 76.4
mem_t = [r["mem_mb"] for r in R["runs"] if r["condition"] == "train_plain" and not r["degraded"]]
mem_i = [r["mem_mb"] for r in R["runs"] if r["condition"].startswith("infer_") and not r["degraded"]]
print("memory: training %.1f GB, inference %.1f GB" %
      (statistics.median(mem_t)/1000, statistics.median(mem_i)/1000))                 # 6.5 / 2.7
```

## 9. Sample-data quickstart (no GPU needed)

`data/sample/` holds three complete runs: `strobe_s1` (the Fig. 1 phase sweep),
`live_plain_r0` and `live_strobe_r0` (a paired plain/strobed training run). Each
run is `<name>_telemetry.csv` (columns: `t, p_default_mw, p_instant_mw,
p_average_mw, util_gpu, util_mem, mem_used_mb, clk_sm, clk_mem, temp_c, energy_mj`
at ~100 Hz), `<name>_events.csv` (phase markers) and `<name>_meta.json`.

Recompute the Fig. 1 phase means from the raw sample (this mirrors what
`analyze_main.py` does for the S1 sweep, including dropping the first 2 s of each
phase so the 1-second average is not carried over):

```python
import pandas as pd
T = pd.read_csv("data/sample/strobe_s1_telemetry.csv")
E = pd.read_csv("data/sample/strobe_s1_events.csv")
for _, r in E[E.label.str.startswith("phase_")].iterrows():
    ph = r.label.split("_")[1]
    b = E[E.label == f"end_{ph}"].t.iloc[0]
    s = T[(T.t >= r.t + 2) & (T.t < b)]
    print("phase %-5s util %6.1f%%  instant %5.1f W  1s-avg %5.1f W" %
          (ph, s.util_gpu.mean(), s.p_instant_mw.mean()/1e3, s.p_average_mw.mean()/1e3))
```

You should see utilisation swing from **94.1%** down to **0.0%** and back to
**93.9%** while instant power swings 9–91 W and the 1-second average stays within
45–53 W — the same fixed work in every phase.

Then compare the paired live runs:

```python
import pandas as pd
for name in ("live_plain_r0", "live_strobe_r0"):
    T = pd.read_csv(f"data/sample/{name}_telemetry.csv")
    E = pd.read_csv(f"data/sample/{name}_events.csv").set_index("label").t
    body = T[(T.t >= E["start"]) & (T.t <= E["end"])]
    print("%-15s util %6.2f%%  instant %5.1f W  1s-avg %5.1f W  mem %4.0f MB" %
          (name, body.util_gpu.mean(), body.p_instant_mw.mean()/1e3,
           body.p_average_mw.mean()/1e3, body.mem_used_mb.mean()))
```

Expected: the plain run reads **67.8% util / 52.2 W instant**; the strobed run —
doing real GPT-2 training — reads **0.2% util / 8.9 W instant**, close to the
idle floor, while its 1-second average (17.9 W) and memory (4,061 MB, same model
loaded) still tell the truth.

## 9a. Data-centre replication on Kaggle (T4) — H10, H11

The pre-registered T4 test (PREREG Amendment 3) and the post-hoc duty sweep each run as one
script on any NVIDIA GPU with NVML, and were run on Kaggle's free "GPU T4 x2" machines:

1. Create a private Kaggle notebook, accelerator **GPU T4 x2**, internet on.
2. Copy `kaggle/phase_sweep/sweep.py` and `kaggle/duty_sweep/duty_sweep.py` into the
   notebook's working directory and run `python sweep.py`, then `python duty_sweep.py`
   (about 28 minutes in all on two T4s). Outputs: `sweep_summary.json`,
   `samples_gpu0.csv`, `samples_gpu1.csv`, `duty_sweep.json`, `duty_samples.csv`.
3. Analyse them, on Kaggle or after downloading:

   ```bash
   python scripts/analyze_t4.py --t4-dir <outputs> --laptop-dir data/sample \
       --out t4_full.json --compact results/t4.json
   ```

   This prints the H10 and H11 verdicts, the refresh and window fits, and the compact
   JSON with its sha256.

The reference run (18 Dec 2026, driver 580.178.04) gave: H10 failed (mean utilisation
46.5–52.5% at every offset and period), H11 held (energy vs integrated power, max 9.3%,
mean 3.0%), utilisation refresh 203 ms with ρ ≈ 1. Its raw CSVs stay in the private
Kaggle output; `results/t4.json` is the summary, and `scripts/figures.py` draws
Figure 6 from it alone.

## 9b. Model, growth lens and the number check

```bash
python scripts/model_sampling.py   # coverage model P1–P5 → results/model_sampling.json, Figs 5–6
python scripts/geo_growth.py       # growth and Asia-Pacific arithmetic → results/geo_growth.json, Fig 7
python scripts/check_numbers.py    # recompute everything and compare with results/ (no GPU, < 1 min)
```

`check_numbers.py` is what CI runs on every push; it prints `ALL OK` or lists what moved.

## 10. Hardware notes

- **NVML** requires an NVIDIA GPU and driver; `pynvml` ships no binaries. The
  reference driver was 591.59 on Windows 11.
- **Counter behaviour on the reference GPU:** all channels update every ~500 ms
  (~2 Hz); the default power field is the 1-second average; the instant field
  (NVML field 186) passes 1 Hz. The strobe trick phase-locks bursts to this
  refresh grid — re-measure it on any new GPU (step 2).
- **The NVML total-energy counter is unusable on this laptop** (430–540 W
  implied at idle), so all energy figures are integrated from 1-second average power
  (`analyze_main.py`).
- **VRAM:** 8 GB is enough for every configuration — main-matrix training peaks
  ~6.5 GB, inference ~2.7 GB; the live strobe runs use a smaller micro-batch
  config (~4 GB, see RUNLOG.md).
- **Degraded runs:** six runs started during a low-clock window (03:46–04:12 on
  the reference night) are flagged `degraded` in `results.json` and excluded
  from the `clean` detector subsets. See [RUNLOG.md](../RUNLOG.md).
- **Timing:** strobe accuracy depends on `perf_counter` scheduling; the live
  runs ran open-loop (no re-calibration during a run), which is why one of the
  three repeats drifted (util 22.5% — RUNLOG.md, flagged in advance in Amendment 2).

## 11. CLI options for the analysis scripts

`analyze_main.py` and `analyze_live.py` take the same two options (with the
defaults they reproduce the commands in steps 5–6 exactly):

- `--data-dir` (default `data/raw`) — where the `main_*` / `live_*` run files
  are read from.
- `--out-dir` (default `results`) — where `results.json` / `windows.csv` /
  `live.json` are written. `analyze_live.py` also *reads* `analyze_main.py`'s
  `windows.csv` and `results.json` from this directory, so point both scripts
  at the same `--out-dir` and run `analyze_main.py` first.

Point `--data-dir` at the full raw data to reproduce the committed results
(extract the `compute-telemetry_data-raw.zip` release asset into
`data/raw/`), or at the shipped three-run sample for a partial run with no
download:

```bash
python scripts/analyze_main.py --data-dir data/raw      # full set → the committed results
python scripts/analyze_live.py --data-dir data/sample   # partial set → H8 r0 only, H9 on 5+5 windows
```

If `--data-dir` contains no matching runs, the scripts exit with a message
naming the directory instead of crashing with a bare `KeyError` (`data/sample`
has no `main_*` runs, so the matrix analysis needs the full raw data or your
own collected runs). On a partial live set H8 reports only the repeats that
are present, and H9 rates are computed over fewer windows than the 15+15 of
the full set — the strobe side stays 0% for the pre-registered RF detector.

Related notes: `run_matrix.py` now appends any failed child run — and an
end-of-run list of planned runs that left no output — to
`data/raw/failures.log` instead of printing them to (piped-away) stdout only,
and `run_condition.py` writes an uncaught failure's traceback to
`<out_prefix>_error.log` next to its own outputs. Package versions are pinned
in `requirements.txt` (install `nvidia-ml-py`, which provides the `pynvml`
module — the PyPI package literally named `pynvml` will not work).

