"""Pre-registered analysis (PREREG.md + Amendment 1) of the main matrix and strobe runs.
Replaces build_detectors.py, which scored in-sample and used ~2.7 s Welch segments.
Writes results/results.json and results/windows.csv (both locations overridable with
--data-dir / --out-dir).

Analyst choices the pre-registration left open (decided now, after data, so labelled as such):
  - telemetry is zero-order-hold resampled to a uniform 10 Hz grid
  - Welch segments 30 s, 50% overlap, Hann (20 s and 60 s reported as sensitivity)
  - "degraded" runs: computed from the stated criterion -- loaded (non-idle) runs whose
    median SM clock over the run is < 2400 MHz. On the collected data this selects exactly
    the six runs started 03:46-04:12 on the reference night (see RUNLOG.md); the rule, not
    the run names, is applied, so the exclusion recomputes on any re-run.
Deviation: the NVML total-energy counter is unusable on this device, so energy = integral of 1 s average power.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

FS, WIN, HOP, BAND = 10.0, 60.0, 15.0, (0.1, 0.95)
NULLS = ["idle", "infer_prefill", "infer_decode", "infer_serving"]
DEGRADED_CLK_MHZ = 2400.0  # stated criterion (docstring): loaded (non-idle) runs only
CH = ["p_default_mw", "p_instant_mw", "p_average_mw", "util_gpu", "util_mem",
      "mem_used_mb", "clk_sm", "clk_mem", "temp_c"]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "raw"),
                help="directory holding the main_*/strobe_* run files (default: data/raw)")
ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"),
                help="output directory for results.json and windows.csv (default: results)")
args = ap.parse_args()
RAW, OUT = args.data_dir, args.out_dir
os.makedirs(OUT, exist_ok=True)


def load(pre):
    T = pd.read_csv(pre + "_telemetry.csv")
    E = pd.read_csv(pre + "_events.csv")
    meta = json.load(open(pre + "_meta.json"))
    return T, E, meta


def resample(T, t0, t1):
    grid = np.arange(t0, t1, 1 / FS)
    idx = np.clip(np.searchsorted(T.t.values, grid, side="right") - 1, 0, len(T) - 1)
    return T.iloc[idx].reset_index(drop=True).assign(t=grid)


def line_stat(x, seg):
    x = x / 1000.0
    n = int(seg * FS)
    f, p = welch(x, fs=FS, nperseg=n, noverlap=n // 2, window="hann", detrend="linear")
    b = (f >= BAND[0]) & (f <= BAND[1])
    med = np.median(p[b])
    return float(p[b].max() / (med + 1e-12)), float(f[b][np.argmax(p[b])])


metas = sorted(glob.glob(os.path.join(RAW, "main_*_meta.json")))
if not metas:
    sys.exit(f"no main_*_meta.json found under {os.path.abspath(RAW)!r} -- pass --data-dir "
             "(the release raw-data zips extract into data/raw)")
windows, runs = [], []
for m in metas:
    pre = m[:-len("_meta.json")]
    name = os.path.basename(pre)
    T, E, meta = load(pre)
    t0 = E[E.label == "start"].t.iloc[0]
    t1 = E[E.label == "end"].t.iloc[0]
    G = resample(T, t0, t1)
    cond = meta["condition"]
    clk_med = float(G.clk_sm.median())
    degraded = cond != "idle" and clk_med < DEGRADED_CLK_MHZ  # stated criterion, see docstring
    dur = t1 - t0
    energy_j = float(G.p_average_mw.sum() / 1000.0 / FS)
    r = {"run": name, "condition": cond, "degraded": degraded, "duration_s": float(dur),
         "opt_steps": meta["opt_steps"], "mean_W": energy_j / dur,
         "J_per_step": energy_j / meta["opt_steps"] if meta["opt_steps"] else None,
         "steps_per_s": meta["opt_steps"] / meta["elapsed"], "mem_mb": float(G.mem_used_mb.mean()),
         "clk_sm_median": clk_med}
    # achieved comm-phase floor, from the workload's own phase markers
    ev = E[E.label.isin(["compute", "comm"])].reset_index(drop=True)
    if (ev.label == "comm").any():
        ends = ev.t.shift(-1).fillna(t1)
        acc = {"compute": [], "comm": []}
        for lab, a, b in zip(ev.label, ev.t, ends):
            s = T[(T.t >= a) & (T.t < b)]
            if len(s):
                acc[lab].append((s.p_instant_mw.mean() / 1000.0, b - a))
        w = {k: np.average([v[0] for v in a], weights=[v[1] for v in a]) for k, a in acc.items()}
        r["comm_over_compute_power"] = float(w["comm"] / w["compute"])
        r["comm_share_of_time"] = float(sum(v[1] for v in acc["comm"]) / dur)
    runs.append(r)
    s = t0
    while s + WIN <= t1:  # full-length windows only: every Welch window is exactly 600 samples
        W = G[(G.t >= s) & (G.t < s + WIN)]
        row = {"run": name, "condition": cond, "degraded": degraded, "start": float(s - t0)}
        for c in CH:
            row[c + "_mean"] = float(W[c].mean())
            row[c + "_std"] = float(W[c].std())
        for seg in (20, 30, 60):
            for ch, tag in (("p_instant_mw", "inst"), ("p_average_mw", "avg")):
                st, fpk = line_stat(W[ch].values.astype(float), seg)
                row[f"A_{tag}_{seg}"] = st
                row[f"A_{tag}_{seg}_hz"] = fpk
        windows.append(row)
        s += HOP

D = pd.DataFrame(windows)
R = pd.DataFrame(runs)
D.to_csv(os.path.join(OUT, "windows.csv"), index=False)
res = {"n_runs": len(R), "n_windows": len(D), "runs": runs}

isnull = D.condition.isin(NULLS)
istrain = D.condition.str.startswith("train")


def rates(df, score, thr):
    out = {}
    for c, g in df.groupby("condition"):
        per_run = {rn: float((x[score] > thr).mean()) for rn, x in g.groupby("run")}
        out[c] = {"rate": float((g[score] > thr).mean()), "n": int(len(g)), "per_run": per_run}
    return out


# ---------- Detector A ----------
res["detector_A"] = {}
for subset in ("all", "clean"):
    S = D if subset == "all" else D[~D.degraded]
    sn = S.condition.isin(NULLS)
    for col in [f"A_{t}_{s}" for t in ("inst", "avg") for s in (20, 30, 60)]:
        thr = float(np.quantile(S[sn][col], 0.99))
        # false-positive rate with the threshold set on the OTHER null runs
        fp = []
        for rn in S[sn].run.unique():
            others = S[sn & (S.run != rn)][col]
            fp.extend((S[S.run == rn][col] > np.quantile(others, 0.99)).tolist())
        res["detector_A"][f"{col}|{subset}"] = {
            "threshold": thr, "heldout_null_fpr": float(np.mean(fp)), "per_condition": rates(S, col, thr),
            "auc_train_vs_null": float(roc_auc_score(
                S[sn | S.condition.str.startswith("train")].condition.str.startswith("train"),
                S[sn | S.condition.str.startswith("train")][col])),
            "median_peak_hz": S.groupby("condition")[col + "_hz"].median().round(3).to_dict()}

# ---------- Detector B: leave-one-run-out ----------
base = [f"{c}_{s}" for c in CH for s in ("mean", "std")] + ["A_inst_30"]
SETS = {
    "preregistered_all_counters": base,
    "posthoc_no_mem_used": [f for f in base if not f.startswith("mem_used")],
    "posthoc_no_memory_at_all": [f for f in base if not f.startswith(("mem_used", "util_mem", "clk_mem"))],
    "posthoc_power_only": [f for f in base if f.startswith(("p_", "A_"))],
    "posthoc_mem_used_mean_only": ["mem_used_mb_mean"],
}
res["detector_B"] = {}
for subset in ("all", "clean"):
    S = (D if subset == "all" else D[~D.degraded]).reset_index(drop=True)
    y = S.condition.str.startswith("train").astype(int).values
    declared = (S.condition.isin(NULLS) | S.condition.str.startswith("train")).values
    for sname, feats in SETS.items():
        for mname, mk in (("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
                          ("rf", lambda: RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1))):
            score = np.zeros(len(S))
            for rn in S.run.unique():
                te = (S.run == rn).values
                tr = declared & ~te
                clf = mk().fit(S.loc[tr, feats].values, y[tr])
                score[te] = clf.predict_proba(S.loc[te, feats].values)[:, 1]
            S["_s"] = score
            sn = S.condition.isin(NULLS)
            thr = float(np.quantile(score[sn.values], 0.99))
            auc = {}
            for c in sorted(S[S.condition.str.startswith("train")].condition.unique()):
                m = sn | (S.condition == c)
                auc[c] = float(roc_auc_score((S[m].condition == c), S[m]["_s"]))
            res["detector_B"][f"{sname}|{mname}|{subset}"] = {
                "threshold": thr, "auc_vs_null": auc, "per_condition": rates(S, "_s", thr)}

# ---------- H4 overheads ----------
h4 = {}
for subset in ("all", "clean"):
    S = R if subset == "all" else R[~R.degraded]
    g = S[S.condition.str.startswith("train_sync")].groupby("condition")[
        ["J_per_step", "steps_per_s", "mean_W", "comm_over_compute_power", "comm_share_of_time"]].mean()
    base0 = g.loc["train_sync_k0.0"]
    g["energy_overhead_pct"] = (g.J_per_step / base0.J_per_step - 1) * 100
    g["throughput_change_pct"] = (g.steps_per_s / base0.steps_per_s - 1) * 100
    h4[subset] = g.round(4).to_dict(orient="index")
paired = {}
for rep in (0, 1, 2):
    a = R.set_index("run").loc[f"main_train_sync_k0.0_r{rep}"]
    b = R.set_index("run").loc[f"main_train_sync_k1.0_r{rep}"]
    paired[f"r{rep}"] = {"energy_overhead_pct": float((b.J_per_step / a.J_per_step - 1) * 100),
                         "throughput_change_pct": float((b.steps_per_s / a.steps_per_s - 1) * 100),
                         "degraded": bool(a.degraded or b.degraded)}
h4["paired_k1_vs_k0"] = paired
res["H4"] = h4

# ---------- Strobe S1 / S2 ----------
T, E, _ = load(os.path.join(RAW, "strobe_s1"))
idle_W = float(R[R.condition == "idle"].mean_W.mean())
s1 = []
for lab in E.label[E.label.str.startswith("phase_")]:
    ph = lab.split("_")[1]
    a = E[E.label == lab].t.iloc[0]
    b = E[E.label == f"end_{ph}"].t.iloc[0]
    s = T[(T.t >= a + 2) & (T.t < b)]  # drop 2 s of settling so the 1 s average is not carried over
    s1.append({"phase_s": float(ph), "inst_W": s.p_instant_mw.mean() / 1000, "avg_W": s.p_average_mw.mean() / 1000,
               "util": s.util_gpu.mean(), "clk_sm": s.clk_sm.mean()})
all_phase = float(np.mean([p["avg_W"] for p in s1]))
for p in s1:
    p["avg_fraction_of_all_phase"] = (p["avg_W"] - idle_W) / (all_phase - idle_W)
    p["meets_H7"] = bool(abs(p["inst_W"] - idle_W) <= 3 and p["util"] <= 5 and p["avg_fraction_of_all_phase"] >= 0.7)
res["strobe_s1"] = {"idle_W": idle_W, "all_phase_avg_W": all_phase, "phases": s1,
                    "H7_phases_met": int(sum(p["meets_H7"] for p in s1))}
s2 = {}
for n in ("strobe_s2_plain", "strobe_s2_strobe"):
    T, E, meta = load(os.path.join(RAW, n))
    s = T[(T.t >= E[E.label == "start"].t.iloc[0]) & (T.t <= E[E.label == "end"].t.iloc[0])]
    s2[n] = {"inst_W": s.p_instant_mw.mean() / 1000, "avg_W": s.p_average_mw.mean() / 1000,
             "util": s.util_gpu.mean(), "clk_sm": float(s.clk_sm.median()), "steps_per_s": meta["step_per_s"]}
res["strobe_s2"] = s2

json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)

# ---------- console summary ----------
print("runs", len(R), "windows", len(D))
print(R.groupby("condition")[["mean_W", "mem_mb", "steps_per_s", "comm_over_compute_power"]].mean().round(3).to_string())
for key in ("A_inst_30|all", "A_inst_30|clean", "A_inst_20|all", "A_inst_60|all", "A_avg_30|all"):
    a = res["detector_A"][key]
    print(f"\nA {key}: thr={a['threshold']:.2f} heldoutFPR={a['heldout_null_fpr']:.3f} AUC={a['auc_train_vs_null']:.3f}")
    for c, v in a["per_condition"].items():
        print(f"   {c:20s} {v['rate']:.2f}  per-run {[round(x, 2) for x in v['per_run'].values()]}  peak {a['median_peak_hz'][c]}")
for key, b in res["detector_B"].items():
    tr = {c.replace("train_", ""): round(v["rate"], 2) for c, v in b["per_condition"].items() if c.startswith("train")}
    nl = {c.replace("infer_", ""): round(v["rate"], 2) for c, v in b["per_condition"].items() if not c.startswith("train")}
    print(f"\nB {key}\n   TPR {tr}\n   other {nl}\n   AUC k1.0 {b['auc_vs_null'].get('train_sync_k1.0', float('nan')):.3f}  min AUC {min(b['auc_vs_null'].values()):.3f}")
print("\nH4", json.dumps(h4, indent=1))
print("\nS1 idle", round(idle_W, 1), "all-phase avg", round(all_phase, 1))
print(pd.DataFrame(s1).round(2).to_string(index=False))
print("S2", json.dumps(s2, indent=1))
