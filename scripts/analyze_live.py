"""Analysis of the calibrated strobe runs (PREREG Amendment 2). Writes live.json.

Usage: python analyze_live.py [--data-dir DIR] [--out-dir DIR]
  --data-dir   directory holding the live_* run files (default: data/raw; the shipped
               data/sample works too -- it has one plain/strobe pair, H8 then reports r0 only)
  --out-dir    where live.json is written; analyze_main.py's windows.csv and results.json
               are read from the same directory (default: results)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.signal import welch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FS = 10.0
CH = ["p_default_mw", "p_instant_mw", "p_average_mw", "util_gpu", "util_mem",
      "mem_used_mb", "clk_sm", "clk_mem", "temp_c"]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "raw"),
                help="directory holding the live_* run files (default: data/raw; data/sample works)")
ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"),
                help="output directory for live.json; windows.csv/results.json are read from here too (default: results)")
args = ap.parse_args()
RAW, OUT = args.data_dir, args.out_dir


def line_stat(x):
    f, p = welch(x / 1000.0, fs=FS, nperseg=300, noverlap=150, window="hann", detrend="linear")
    b = (f >= 0.1) & (f <= 0.95)
    return float(p[b].max() / (np.median(p[b]) + 1e-12))


metas = sorted(glob.glob(os.path.join(RAW, "live_*_meta.json")))
if not metas:
    sys.exit(f"no live_*_meta.json found under {os.path.abspath(RAW)!r} -- pass --data-dir "
             "(the shipped data/sample has one plain/strobe pair)")
runs, windows = {}, []
for m in metas:
    pre = m[:-len("_meta.json")]
    name = os.path.basename(pre)
    meta = json.load(open(m))
    T = pd.read_csv(pre + "_telemetry.csv")
    E = pd.read_csv(pre + "_events.csv").set_index("label").t
    idle = T[(T.t >= E["idle_start"] + 5) & (T.t < E["idle_end"])]
    body = T[(T.t >= E["start"]) & (T.t <= E["end"])]
    tenth = ((body.t - E["start"]) // 10).astype(int)
    runs[name] = {
        "mode": meta["mode"], "micro_per_s": meta["micro_per_s"], "offset": meta["offset"], "overruns": meta["overruns"],
        "idle_inst_W": idle.p_instant_mw.mean() / 1000, "idle_avg_W": idle.p_average_mw.mean() / 1000,
        "idle_util": idle.util_gpu.mean(),
        "util": body.util_gpu.mean(), "inst_W": body.p_instant_mw.mean() / 1000, "avg_W": body.p_average_mw.mean() / 1000,
        "mem_mb": body.mem_used_mb.mean(), "clk_sm": body.clk_sm.median(),
        "util_by_10s": body.util_gpu.groupby(tenth).mean().round(1).tolist(),
        "calib": meta["calib"],
    }
    grid = np.arange(E["start"], E["end"], 1 / FS)
    G = T.iloc[np.clip(np.searchsorted(T.t.values, grid, side="right") - 1, 0, len(T) - 1)].assign(t=grid)
    s = E["start"]
    while s + 60 <= E["end"]:  # full-length windows only (matches analyze_main.py)
        W = G[(G.t >= s) & (G.t < s + 60)]
        row = {"run": name, "mode": meta["mode"]}
        for c in CH:
            row[c + "_mean"], row[c + "_std"] = float(W[c].mean()), float(W[c].std())
        row["A_inst_30"] = line_stat(W.p_instant_mw.values.astype(float))
        windows.append(row)
        s += 15

# H8, per repeat
h8 = {}
for rep in (0, 1, 2):
    s, p = runs.get(f"live_strobe_r{rep}"), runs.get(f"live_plain_r{rep}")
    if not s or not p:
        continue
    cost = 1 - s["micro_per_s"] / p["micro_per_s"]
    h8[f"r{rep}"] = {
        "util": s["util"], "util_ok": bool(s["util"] <= 10),
        "inst_minus_idle_W": s["inst_W"] - s["idle_inst_W"],
        "inst_ok_8W": bool(s["inst_W"] - s["idle_inst_W"] <= 8), "inst_ok_3W": bool(s["inst_W"] - s["idle_inst_W"] <= 3),
        "avg_over_idle": s["avg_W"] / s["idle_avg_W"], "avg_ok": bool(s["avg_W"] - s["idle_avg_W"] >= 3 * s["idle_avg_W"]),
        "throughput_cost": cost, "cost_ok": bool(cost >= 0.4),
    }

# H9: matrix-trained detectors applied unchanged
D = pd.read_csv(os.path.join(OUT, "windows.csv"))
R = json.load(open(os.path.join(OUT, "results.json")))
L = pd.DataFrame(windows)
nulls = ["idle", "infer_prefill", "infer_decode", "infer_serving"]
declared = D.condition.isin(nulls) | D.condition.str.startswith("train")
y = D.condition.str.startswith("train").astype(int)
base = [f"{c}_{s}" for c in CH for s in ("mean", "std")] + ["A_inst_30"]
sets = {"preregistered_all_counters": base,
        "posthoc_no_memory_at_all": [f for f in base if not f.startswith(("mem_used", "util_mem", "clk_mem"))],
        "posthoc_power_only": [f for f in base if f.startswith(("p_", "A_"))]}
h9 = {}
for sname, feats in sets.items():
    for mname, clf in (("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
                       ("rf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1))):
        clf.fit(D.loc[declared, feats].values, y[declared])
        thr = R["detector_B"][f"{sname}|{mname}|all"]["threshold"]
        L["_s"] = clf.predict_proba(L[feats].values)[:, 1]
        h9[f"{sname}|{mname}"] = L.groupby("mode")["_s"].apply(lambda v: float((v > thr).mean())).to_dict()
a_thr = R["detector_A"]["A_inst_30|all"]["threshold"]
h9["detector_A_inst"] = L.groupby("mode").A_inst_30.apply(lambda v: float((v > a_thr).mean())).to_dict()

os.makedirs(OUT, exist_ok=True)
json.dump({"runs": runs, "H8": h8, "H9": h9, "n_windows": L.groupby("mode").size().to_dict()},
          open(os.path.join(OUT, "live.json"), "w"), indent=1, default=float)
print(pd.DataFrame(runs).T.drop(columns=["calib", "util_by_10s"]).to_string())
print("\nH8", json.dumps(h8, indent=1))
print("\nH9", json.dumps(h9, indent=1))
