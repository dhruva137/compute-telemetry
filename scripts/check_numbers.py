"""Recompute the headline numbers from what is committed and fail if any drifts.

Runs without a GPU and without the raw release zip:
  1. The S1 phase sweep (Fig. 1) from data/sample/strobe_s1_* against results/results.json.
  2. The sample live pair (live_*_r0) against results/live.json, H8 for r0.
  3. The post-hoc window model and the growth numbers, re-run into --work-dir, against
     results/model_sampling.json and results/geo_growth.json.
  4. The refresh-period and coverage-window fitters' self-tests.
  5. The T4 replication (results/t4.json): H10 recomputed from the per-offset utilisation means,
     H11 checked against its own pre-registered 10% margin.
Usage: python scripts/check_numbers.py [--work-dir DIR]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
fails = []


def close(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got:.6g} (committed {want:.6g})")
    if not ok:
        fails.append(name)


def run(*args):
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--work-dir", default=None)
work = Path(ap.parse_args().work_dir or tempfile.mkdtemp())
work.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "results/results.json").read_text())
L = json.loads((ROOT / "results/live.json").read_text())

# 1. S1 phase means from the raw sample
T = pd.read_csv(ROOT / "data/sample/strobe_s1_telemetry.csv")
E = pd.read_csv(ROOT / "data/sample/strobe_s1_events.csv")
committed = {round(p["phase_s"], 3): p for p in R["strobe_s1"]["phases"]}
for _, r in E[E.label.str.startswith("phase_")].iterrows():
    ph = float(r.label.split("_")[1])
    end = E[E.label == f"end_{r.label.split('_')[1]}"].t.iloc[0]
    s = T[(T.t >= r.t + 2) & (T.t < end)]
    close(f"S1 util phase {ph:.3f}", s.util_gpu.mean(), committed[round(ph, 3)]["util"], 1e-6)
    close(f"S1 instant W phase {ph:.3f}", s.p_instant_mw.mean() / 1e3, committed[round(ph, 3)]["inst_W"], 1e-6)

# 2. live sample pair, through the real analysis script
res = work / "results"
res.mkdir(exist_ok=True)
for f in ("results.json", "windows.csv"):
    shutil.copy(ROOT / "results" / f, res / f)
run("scripts/analyze_live.py", "--data-dir", ROOT / "data/sample", "--out-dir", res)
S = json.loads((res / "live.json").read_text())
for k in ("util", "inst_minus_idle_W", "avg_over_idle", "throughput_cost"):
    close(f"H8 r0 {k}", S["H8"]["r0"][k], L["H8"]["r0"][k], 1e-9)

# 3. post-hoc window model and growth numbers (no raw data needed for the fit)
run("scripts/model_sampling.py", "--raw-dir", work / "no_raw", "--out", res / "model_sampling.json")
run("scripts/geo_growth.py", "--model", res / "model_sampling.json", "--out", res / "geo_growth.json")
M0 = json.loads((ROOT / "results/model_sampling.json").read_text())
M1 = json.loads((res / "model_sampling.json").read_text())
for k in ("fit_utilisation", "fit_instant_power"):
    for f in ("w_s", "theta_s", "gain", "rmse"):
        close(f"{k}.{f}", M1[k][f], M0[k][f], 1e-9)
close("seen_fraction_laptop", M1["seen_fraction_laptop"], M0["seen_fraction_laptop"], 1e-12)
G0 = json.loads((ROOT / "results/geo_growth.json").read_text())
G1 = json.loads((res / "geo_growth.json").read_text())


def leaves(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{p}/{k}")
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield p, float(d)


g1 = dict(leaves(G1))
for k, v in leaves(G0):
    close(f"geo_growth{k}", g1.get(k, np.nan), v, 1e-9 * max(1.0, abs(v)))

# 4. refresh fitter
run("scripts/refresh.py")
print("ok   refresh.py self-test")
run("scripts/window_fit.py")
print("ok   window_fit.py self-test")

# 5. T4 replication (compact results transcribed from the Kaggle analysis run)
t4p = ROOT / "results/t4.json"
if t4p.exists():
    C = json.loads(t4p.read_text())
    h10 = any(min(u) <= 5.0 and max(u) >= 50.0
              for g in C["phase_util"].values() for u in g.values())
    ok = h10 == C["H10"]["holds"]
    print(f"{'ok  ' if ok else 'FAIL'} H10 recomputed from per-offset util: holds={h10}")
    if not ok:
        fails.append("H10")
    ok = (C["H11"]["max_abs_rel_err"] <= 0.10) == C["H11"]["holds"]
    print(f"{'ok  ' if ok else 'FAIL'} H11 max |rel err| {C['H11']['max_abs_rel_err']:.4f} vs 10% margin")
    if not ok:
        fails.append("H11")
    for d, u in C["duty_util"].items():
        close(f"T4 duty {float(d):.2f} mean util / 100d", float(np.mean(u)) / (100 * float(d)), 1.0, 0.05)
else:
    print("skip results/t4.json not present")

# 6. every figure redraws from the committed results
run("scripts/figures.py", "--out-dir", work / "figures")
print("ok   figures.py drew all seven figures")

print(f"\n{'ALL OK' if not fails else f'{len(fails)} FAILED'}")
sys.exit(1 if fails else 0)
