#!/usr/bin/env python3
"""T4 replication: pre-registered H10/H11 (Amendment 3) and the post-hoc coverage fit.

Inputs (--t4-dir, the Kaggle notebook's outputs):
    sweep_summary.json, samples_gpu0.csv, samples_gpu1.csv   kaggle/phase_sweep/sweep.py (pre-registered)
    duty_sweep.json, duty_samples.csv                        kaggle/duty_sweep/duty_sweep.py (post hoc)
Optional (--laptop-dir): data/sample/strobe_s1_* from this repo, to run the same per-reading
estimator on the laptop S1 sweep so both coverages come from one method.

Writes --out (results/t4.json) and, with --fig-dir, fig8_t4 (PNG + SVG).

Pre-registered rules (PREREG.md, Amendment 3):
  H10 holds if, for at least one GPU and one period, some offset reads mean util <= 5% and another
      offset of the same period reads >= 50%.
  H11 holds if the total-energy counter agrees with integrated power within 10%. Operationalised
      as: for every 10 s phase-sweep run, |P_energy - mean(P_default)| / mean(P_default) <= 0.10,
      where P_energy is the energy counter's increase over the run divided by its duration.
Everything else here is post hoc and labelled so in the output.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_fit import fit_window, profile_w, readings, refresh_grid  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--t4-dir", help="Kaggle outputs (full analysis)")
ap.add_argument("--laptop-dir", default=None)
ap.add_argument("--out", help="full results JSON (with fit profiles)")
ap.add_argument("--compact", help="compact results JSON (results/t4.json): everything the paper, "
                "check_numbers.py and fig8 use; printed to stdout with its sha256")
ap.add_argument("--fig-dir", default=None)
ap.add_argument("--fig-from", help="draw fig8 from an existing compact JSON (no raw data needed)")
args = ap.parse_args()


def r6(x):
    """Round floats to 6 significant figures, recursively (keeps the compact JSON short)."""
    if isinstance(x, float):
        return float(f"{x:.6g}") if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: r6(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r6(v) for v in x]
    return x


def laptop_s1_util_by_phase(L):
    tel = pd.read_csv(Path(L) / "strobe_s1_telemetry.csv")
    ev = pd.read_csv(Path(L) / "strobe_s1_events.csv")
    ys = []
    for _, r in ev[ev.label.str.startswith("phase_")].iterrows():
        tag = r.label.split("_")[1]
        end = ev[ev.label == f"end_{tag}"].t.iloc[0]
        ys.append(float(tel[(tel.t >= r.t + 2) & (tel.t < end)].util_gpu.mean()))
    return ys


def draw_fig8(c, laptop_util, fig_dir):
    """c: compact results dict; laptop_util: S1 util by phase (list of 10) or None."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, AMBER, INK, FAINT = "#1f4e79", "#e8951c", "#333333", "#777777"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"wspace": 0.28})
    fig.patch.set_facecolor("white")
    for ax in (a1, a2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8.5)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    if laptop_util:
        a1.plot(np.arange(len(laptop_util)) / len(laptop_util), laptop_util, "o-", color=AMBER, lw=1.8,
                ms=5, label="Laptop RTX 5050, 0.5 s period")
    T_u = c["refresh"]["duty_sweep_gpu0"]["util_gpu"]["fit_s"]
    for gi, g in enumerate(sorted(c["phase_util"])):
        per = min(c["phase_util"][g], key=lambda p: abs(float(p) - T_u))
        ys = c["phase_util"][g][per]
        a1.plot(np.arange(len(ys)) / len(ys), ys, "s-", color=BLUE, alpha=1 - 0.35 * gi, lw=1.8, ms=5,
                label=f"T4 GPU {g}, {float(per):.1f} s period")
    a1.set_ylim(-3, 103)
    a1.set_xlabel("Start offset (fraction of the load's period)", fontsize=9.5, color=INK)
    a1.set_ylabel("Mean reported utilisation (%)", fontsize=9.5, color=INK)
    a1.set_title("Same 50%-duty load, ten start offsets", fontsize=10.5, color="#111111", loc="left")
    a1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    dd = np.linspace(0, 1, 201)
    for rho, col, lab in ((0.2, AMBER, r"$\rho=0.2$ (laptop)"), (1.0, BLUE, r"$\rho=1$ (gap-free)")):
        lo = 100 * np.clip((dd - (1 - rho)) / rho, 0, 1)
        hi = 100 * np.clip(dd / rho, 0, 1)
        a2.fill_between(dd, lo, hi, color=col, alpha=0.12, lw=0)
        a2.plot(dd, lo, color=col, lw=1, alpha=0.7)
        a2.plot(dd, hi, color=col, lw=1, alpha=0.7, label=f"Model range, {lab}")
    du = c["duty_util"]
    xs = [float(d) for d in du for _ in du[d]]
    a2.scatter(xs, [u for d in du for u in du[d]], s=14, color=INK, zorder=3,
               label=f"T4 runs ({len(next(iter(du.values())))} offsets per duty)")
    a2.set_xlabel("Duty cycle of the load", fontsize=9.5, color=INK)
    a2.set_ylabel("Mean reported utilisation (%)", fontsize=9.5, color=INK)
    a2.set_title("T4 duty sweep (post hoc)", fontsize=10.5, color="#111111", loc="left")
    a2.set_xlim(0, 1); a2.set_ylim(-3, 103)
    a2.legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.012, 0.01, "Source: results/t4.json (Kaggle T4 x2, driver " + c["device"]["driver"] + ")",
             fontsize=7.5, color=FAINT)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.17)
    fd = Path(fig_dir); fd.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(fd / f"fig8_t4.{ext}", dpi=200 if ext == "png" else None, facecolor="white")


if args.fig_from:
    draw_fig8(json.loads(Path(args.fig_from).read_text()),
              laptop_s1_util_by_phase(args.laptop_dir) if args.laptop_dir else None, args.fig_dir or ".")
    sys.exit(0)
if not args.t4_dir:
    ap.error("--t4-dir is required unless --fig-from is given")
D = Path(args.t4_dir)


def read_csv(stem):
    for name in (stem + ".csv", stem + ".csv.gz"):
        if (D / name).exists():
            return pd.read_csv(D / name)
    raise FileNotFoundError(stem)


S = json.loads((D / "sweep_summary.json").read_text())
U = json.loads((D / "duty_sweep.json").read_text())
out = {"device": {"driver": S["driver"], "torch": S["torch"],
                  "gpus": [g["name"] for g in S["gpus"]]}}

# ---------------------------------------------------------------- H10 (pre-registered)
h10 = []
for g in S["gpus"]:
    for period, rows in g["periods"].items():
        u = [r["util_gpu"] for r in rows]
        h10.append({"gpu": g["index"], "period_s": float(period), "util_min": min(u), "util_max": max(u),
                    "inst_W_min": min(r["p_instant_mw"] for r in rows) / 1e3,
                    "inst_W_max": max(r["p_instant_mw"] for r in rows) / 1e3,
                    "pass": bool(min(u) <= 5 and max(u) >= 50)})
out["H10"] = {"rows": h10, "holds": any(r["pass"] for r in h10),
              "rule": "some period: one offset util <= 5% and another >= 50%"}

# ---------------------------------------------------------------- H11 (pre-registered)
errs = []
for g in S["gpus"]:
    for period, rows in g["periods"].items():
        for r in rows:
            errs.append({"gpu": g["index"], "period_s": float(period), "offset_s": r["offset"],
                         "rel_err": (r["power_from_energy_mw"] - r["p_default_mw"]) / r["p_default_mw"]})
e = np.array([x["rel_err"] for x in errs])
out["H11"] = {"n_runs": len(e), "max_abs_rel_err": float(np.abs(e).max()), "mean_rel_err": float(e.mean()),
              "holds": bool(np.abs(e).max() <= 0.10),
              "idle_W": {str(g["index"]): g["idle"]["p_default_mw"] / 1e3 for g in S["gpus"]}}

# ---------------------------------------------------------------- refresh periods (post hoc)
dsamp = read_csv("duty_samples")
CH = ["p_default_mw", "p_instant_mw", "util_gpu", "energy_mj"]
out["refresh"] = {}
for g in S["gpus"]:
    s = read_csv(f"samples_gpu{g['index']}")
    out["refresh"][f"phase_sweep_gpu{g['index']}"] = {c: refresh_grid(s.t.values, s[c].values) for c in CH}
    out["refresh"][f"phase_sweep_gpu{g['index']}"]["sampler_hz"] = float(len(s) / (s.t.iloc[-1] - s.t.iloc[0]))
# Duty sweep: the drive period was set to the utilisation counter's own period, so inside the runs a
# gap-free counter barely changes value. Fit each channel's refresh grid on the 60 s probe that ran
# before the first run (a 1.37 s, 50% load), where every channel changes at every refresh.
probe = dsamp[dsamp.t < min(r["t0"] for r in U["runs"])]
# The period comes from the fit the device made on that same probe (stored in duty_sweep.json, and
# the one the drive used); only the phase is estimated here. A fresh fit is kept for comparison.
dev = U.get("refresh", {})
out["refresh"]["duty_sweep_gpu0"] = {
    c: refresh_grid(probe.t.values, probe[c].values,
                    T=(dev.get(c) or {}).get("fit_s") or None) for c in CH}
out["refresh"]["duty_sweep_gpu0_refit"] = {c: refresh_grid(probe.t.values, probe[c].values) for c in CH}

# ---------------------------------------------------------------- duty sweep (post hoc)
P_drive = U["period_s"]
runs = [(r["t0"] + U["drop_s"], r["t1"], P_drive, r["duty"], r["offset_s"]) for r in U["runs"]]
by_d = {}
for r in U["runs"]:
    by_d.setdefault(r["duty"], []).append(r)
out["duty"] = {"drive_period_s": P_drive, "post_hoc": True, "rows": [
    {"duty": d, "util_min": min(x["util_gpu"] for x in rs), "util_max": max(x["util_gpu"] for x in rs),
     "util_mean": float(np.mean([x["util_gpu"] for x in rs])),
     "inst_W_min": min(x["p_instant_mw"] for x in rs) / 1e3, "inst_W_max": max(x["p_instant_mw"] for x in rs) / 1e3,
     "energy_rel_err_max": float(max(abs(x["power_from_energy_mw"] / x["p_default_mw"] - 1) for x in rs))}
    for d, rs in sorted(by_d.items())]}

fits, profiles = {}, {}
for c, scale in (("util_gpu", 1.0), ("p_instant_mw", 1e-3)):
    g = out["refresh"]["duty_sweep_gpu0"][c]
    T = g["fit_s"]
    tk, v = [], []
    for (a, b, *_rest) in runs:
        x, y = readings(dsamp.t.values, dsamp[c].values * scale, T, g["t_star"], a, b)
        tk.append(x); v.append(y)
    tk, v = np.concatenate(tk), np.concatenate(v)
    best = fit_window(tk, v, runs, T, w_grid=np.linspace(T / 40, 2 * T, 160), L_grid=np.linspace(-0.5 * T, T, 121))
    wg = np.linspace(T / 40, 2 * T, 80)
    fits[c] = best
    profiles[c] = {"w_over_T": (wg / T).tolist(), "rmse": profile_w(tk, v, runs, T, best, wg)}
    # phase drift between the drive period and the counter period, over one 6 s analysed stretch
    # (only meaningful for the channel the drive period was matched to: utilisation)
    if c == "util_gpu":
        fits[c]["drift_per_run_over_T"] = float(abs(P_drive - T) * (U["run_s"] - U["drop_s"]) / P_drive / T)
out["window_fit_t4"] = {"post_hoc": True, "fits": fits, "profiles": profiles}

# ---------------------------------------------------------------- laptop, same estimator
if args.laptop_dir:
    L = Path(args.laptop_dir)
    tel = pd.read_csv(L / "strobe_s1_telemetry.csv")
    ev = pd.read_csv(L / "strobe_s1_events.csv")
    meta = json.loads((L / "strobe_s1_meta.json").read_text()) if (L / "strobe_s1_meta.json").exists() \
        else {"period": 0.5, "on": 0.25}
    lruns = []
    for _, r in ev[ev.label.str.startswith("phase_")].iterrows():
        tag = r.label.split("_")[1]
        end = ev[ev.label == f"end_{tag}"].t.iloc[0]
        lruns.append((r.t + 2, end, meta["period"], meta["on"] / meta["period"], float(tag)))
    lf, lp = {}, {}
    for c, scale in (("util_gpu", 1.0), ("p_instant_mw", 1e-3)):
        g = refresh_grid(tel.t.values, tel[c].values)
        T = g["fit_s"]
        tk, v = [], []
        for (a, b, *_rest) in lruns:
            x, y = readings(tel.t.values, tel[c].values * scale, T, g["t_star"], a, b)
            tk.append(x); v.append(y)
        tk, v = np.concatenate(tk), np.concatenate(v)
        lf[c] = fit_window(tk, v, lruns, T, w_grid=np.linspace(T / 40, 2 * T, 160),
                           L_grid=np.linspace(-0.5 * T, T, 121))
        wg = np.linspace(T / 40, 2 * T, 80)
        lp[c] = {"w_over_T": (wg / T).tolist(), "rmse": profile_w(tk, v, lruns, T, lf[c], wg)}
    out["window_fit_laptop"] = {"post_hoc": True, "fits": lf, "profiles": lp,
                                "s1_util_by_phase": [float(tel[(tel.t >= a) & (tel.t < b)].util_gpu.mean())
                                                     for (a, b, *_r) in lruns]}

if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")

# compact: drop fit profiles; add the per-run utilisation the figure needs
compact = {k: v for k, v in out.items() if k not in ("window_fit_t4", "window_fit_laptop", "refresh")}
compact["refresh"] = {src: {c: ({k: f[k] for k in ("fit_s", "n_changes", "coherence_at_T")} if isinstance(f, dict) else f)
                            for c, f in chans.items()} for src, chans in out["refresh"].items()}
compact["window_fit_t4"] = {"post_hoc": True, "fits": out["window_fit_t4"]["fits"]}
if "window_fit_laptop" in out:
    compact["window_fit_laptop"] = {"post_hoc": True, "fits": out["window_fit_laptop"]["fits"]}
compact["phase_util"] = {str(g["index"]): {str(p): [r["util_gpu"] for r in rows] for p, rows in g["periods"].items()}
                         for g in S["gpus"]}
compact["duty_util"] = {}
for r in U["runs"]:
    compact["duty_util"].setdefault(str(r["duty"]), []).append(r["util_gpu"])
compact = r6(compact)
txt = json.dumps(compact, sort_keys=True, separators=(",", ":")) + "\n"
if args.compact:
    Path(args.compact).parent.mkdir(parents=True, exist_ok=True)
    Path(args.compact).write_text(txt)
print(json.dumps({"H10": out["H10"]["holds"], "H11": out["H11"]["holds"],
                  "rho_util_t4": fits["util_gpu"]["rho"], "rho_inst_t4": fits["p_instant_mw"]["rho"]}))
print("COMPACT_BEGIN")
print(txt, end="")
print("COMPACT_END")
print("sha256", hashlib.sha256(txt.encode()).hexdigest(), len(txt))

if args.fig_dir:
    draw_fig8(compact, out.get("window_fit_laptop", {}).get("s1_util_by_phase"), args.fig_dir)
