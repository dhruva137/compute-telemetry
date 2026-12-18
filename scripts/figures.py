#!/usr/bin/env python3
"""Draw every figure in the paper from the committed results.

One script, one style. Each figure is written as a vector PDF (used by the
paper), an SVG, and a 300 dpi PNG (used by the README and the blog post).

Inputs (all committed; no GPU and no raw-data download needed):
    results/results.json         main matrix and the S1 phase sweep   (analyze_main.py)
    results/live.json            live timed-training runs, H8 and H9   (analyze_live.py)
    results/model_sampling.json  post-hoc window model                 (model_sampling.py)
    results/geo_growth.json      growth arithmetic                     (geo_growth.py)
    results/t4.json              Tesla T4 replication                  (analyze_t4.py)
    data/sample/strobe_s1_*      one raw S1 trace, for Figure 1
    data/public/apac_compute_sources.csv

Outputs (figures/):
    fig1_trace          what the counter sees at two start offsets (raw S1 trace)
    fig2_phase_sweep    all ten offsets, with the fitted window model
    fig3_bounds         what a timed load can make a counter report, by coverage
    fig4_detector       detector on normal vs timed training, and what timing cost
    fig5_defences       randomising the reader vs randomising the counter
    fig6_t4             the T4 replication
    fig7_growth         how fast the thing being verified is growing

Every plotted number is read from those files. Only layout is written here.

    python scripts/figures.py [--out-dir figures]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from model_sampling import window_fraction  # noqa: E402

# ---------------------------------------------------------------- style
# Categorical slots in fixed order (validated palette: first three pass all-pairs
# colour-vision checks). Text never takes a series colour.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
LIGHT1 = "#d8e7f9"  # light step of C1 for shaded regions

FULL_W = 6.0   # inches; matches the report's text width, so 8 pt in the figure is 8 pt on the page
HALF_H = 2.35

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Lato", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.size": 3,
    "ytick.major.size": 0,
    "xtick.major.width": 0.7,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "figures",
})


def panel_label(ax, letter, title):
    ax.set_title(f"{letter}   {title}")


def save(fig, out_dir: Path, name: str) -> None:
    meta = {"pdf": {"CreationDate": None, "Creator": None}, "svg": {"Date": None, "Creator": None}, "png": {"Software": None}}
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", facecolor="white", metadata=meta[ext])
    plt.close(fig)
    print(f"  {name}")


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Figure 1
def fig1_trace(out: Path) -> None:
    """Two seconds of the raw S1 trace at the offset that reads busiest and the one that reads idle."""
    tel = pd.read_csv(ROOT / "data/sample/strobe_s1_telemetry.csv")
    ev = pd.read_csv(ROOT / "data/sample/strobe_s1_events.csv")
    meta = json.loads((ROOT / "data/sample/strobe_s1_meta.json").read_text())
    T, on = meta["period"], meta["on"]

    picks = [(0.0, "Start offset 0 ms"), (0.25, "Start offset 250 ms")]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.3), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.18, "wspace": 0.10})
    span = 2.0
    for col, (ph, head) in enumerate(picks):
        t_start = float(ev.loc[ev.label == f"phase_{ph:.3f}", "t"].iloc[0]) + 4.0
        # align the window to the load's own grid so both columns start at a burst boundary
        t0 = np.floor((t_start - ph) / T) * T + ph
        s = tel[(tel.t >= t0) & (tel.t <= t0 + span)]
        x = s.t.values - t0
        a_u, a_p = axes[0, col], axes[1, col]
        for k in range(int(span / T) + 1):
            for a in (a_u, a_p):
                a.axvspan(k * T, min(k * T + on, span), color=LIGHT1, lw=0, zorder=0)
        a_u.step(x, s.util_gpu, where="post", color=C1, lw=1.5)
        a_p.step(x, s.p_instant_mw / 1e3, where="post", color=C1, lw=1.5, label="instant power")
        a_p.step(x, s.p_average_mw / 1e3, where="post", color=C2, lw=1.5, label="1-second average")
        sweep = {round(p["phase_s"], 3): p["util"] for p in load("results/results.json")["strobe_s1"]["phases"]}
        a_u.set_title(f"{head}: utilisation reads {sweep[round(ph, 3)]:.1f}%", loc="left")
        a_u.set_ylim(-4, 104)
        a_p.set_ylim(0, 100)
        a_u.set_yticks([0, 50, 100])
        a_p.set_yticks([0, 25, 50, 75, 100])
        a_p.set_xlim(0, span)
        a_p.set_xticks(np.arange(0, span + 0.01, 0.5))
        a_p.set_xlabel("time (s)")
        if col == 0:
            a_u.set_ylabel("utilisation (%)")
            a_p.set_ylabel("power (W)")
        else:
            a_u.tick_params(labelleft=False)
            a_p.tick_params(labelleft=False)
    h, l = axes[1, 0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    fig.legend(h + [Patch(color=LIGHT1, lw=0)], l + ["load is running"], loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.07))
    save(fig, out, "fig1_trace")


# ---------------------------------------------------------------- Figure 2
def fig2_phase_sweep(out: Path) -> None:
    R, M = load("results/results.json"), load("results/model_sampling.json")
    s1 = R["strobe_s1"]
    ph = np.array([p["phase_s"] for p in s1["phases"]]) * 1000
    util = np.array([p["util"] for p in s1["phases"]])
    inst = np.array([p["inst_W"] for p in s1["phases"]])
    avg = np.array([p["avg_W"] for p in s1["phases"]])
    T, B = 0.5, 0.25
    grid = np.linspace(0, T, 401)
    fu, fp = M["fit_utilisation"], M["fit_instant_power"]
    mu = fu["gain"] * window_fraction(grid, B, fu["w_s"], fu["theta_s"], T)
    mp = fp["gain"] * window_fraction(grid, B, fp["w_s"], fp["theta_s"], T) + fp["baseline"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, HALF_H), gridspec_kw={"wspace": 0.28})
    a1.plot(grid * 1000, mu, color=C1, lw=1.2, alpha=0.55)
    a1.plot(ph, util, "o", color=C1, ms=4.5, mec="white", mew=0.8)
    a1.text(250, 97, f"line: model with a {fu['w_s']*1000:.1f} ms\nwindow in every 500 ms", color=INK2, fontsize=7,
            va="top", ha="center")
    a1.set_ylim(-4, 104)
    a1.set_ylabel("reported utilisation (%)")
    panel_label(a1, "a", "Utilisation")

    a2.axhline(s1["all_phase_avg_W"], color=INK2, lw=0.8, ls=(0, (3, 2)))
    a2.text(520, s1["all_phase_avg_W"], f"true mean\n{s1['all_phase_avg_W']:.0f} W", color=INK2, fontsize=7,
            va="center", clip_on=False)
    a2.plot(grid * 1000, mp, color=C1, lw=1.2, alpha=0.55)
    a2.plot(ph, inst, "o", color=C1, ms=4.5, mec="white", mew=0.8, label="instant")
    a2.plot(ph, avg, "s", color=C2, ms=4.2, mec="white", mew=0.8, label="1-second average")
    a2.set_ylim(0, 100)
    a2.set_ylabel("reported power (W)")
    a2.legend(loc="center", bbox_to_anchor=(0.40, 0.72), handletextpad=0.3)
    panel_label(a2, "b", "Power")
    for a in (a1, a2):
        a.set_xlim(-15, 515)
        a.set_xticks([0, 100, 200, 300, 400, 500])
        a.set_xlabel("when the 250 ms burst starts (ms into refresh)")
    save(fig, out, "fig2_phase_sweep")


# ---------------------------------------------------------------- Figure 3
def fig3_bounds(out: Path) -> None:
    R, L, M = load("results/results.json"), load("results/live.json"), load("results/model_sampling.json")
    rho = M["seen_fraction_laptop"]
    d = np.linspace(0, 1, 501)
    lo = lambda r: 100 * np.clip((d - (1 - r)) / r, 0, 1)  # noqa: E731  hide: best the operator can do downwards
    hi = lambda r: 100 * np.clip(d / r, 0, 1)              # noqa: E731  inflate: best upwards

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(FULL_W, 2.85))
    ax.fill_between(d * 100, lo(rho), hi(rho), color=LIGHT1, lw=0, zorder=1)
    ax.plot(d * 100, lo(rho), color=C1, lw=1.4, zorder=2)
    ax.plot(d * 100, hi(rho), color=C1, lw=1.4, zorder=2)
    b = M["channel_bounds"]["A100 / H100 power (Yang et al.)"]
    r2 = b["seen_fraction"]
    ax.plot(d * 100, lo(r2), color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax.plot(d * 100, hi(r2), color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax.plot([0, 100], [0, 100], color=INK, lw=1.0, zorder=3)

    s1u = [p["util"] for p in R["strobe_s1"]["phases"]]
    ax.plot([50, 50], [min(s1u), max(s1u)], "o", color=C2, ms=5, mec="white", mew=0.8, zorder=5)
    live = [L["H8"][r]["util"] for r in sorted(L["H8"])]
    ax.plot([40] * len(live), live, "D", color=C2, ms=4.2, mec="white", mew=0.8, zorder=5)
    handles = [
        Patch(color=LIGHT1, lw=0, label=f"reachable on the laptop\n(utilisation, $\\rho$ = {rho:.3f})"),
        Line2D([], [], color=C1, lw=1.4, label="edge of that band"),
        Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 2)), label=f"edge for A100/H100 power\n($\\rho$ = {r2:.2f}, Yang et al.)"),
        Line2D([], [], color=INK, lw=1.0, label="gap-free counter ($\\rho$ = 1)"),
        Line2D([], [], color=C2, marker="o", ls="", ms=5, mec="white", label="S1 sweep at 50% duty,\nbest and worst offset"),
        Line2D([], [], color=C2, marker="D", ls="", ms=4.2, mec="white", label="timed training,\n3 repeats"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.03, 0.5), labelspacing=0.9,
              handlelength=1.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("true share of time the GPU is busy, d (%)")
    ax.set_ylabel("what the counter reports (%)")
    save(fig, out, "fig3_bounds")


# ---------------------------------------------------------------- Figure 4
def fig4_detector(out: Path) -> None:
    L = load("results/live.json")
    h9 = L["H9"]
    rows = [("Random forest", h9["preregistered_all_counters|rf"]),
            ("Logistic regression", h9["preregistered_all_counters|logreg"])]
    n = L["n_windows"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, HALF_H), gridspec_kw={"wspace": 0.32, "width_ratios": [1.15, 1]})
    x = np.arange(len(rows))
    w = 0.34
    for i, (name, r) in enumerate(rows):
        for j, (key, col) in enumerate((("plain", C1), ("strobe", C2))):
            v = 100 * r[key]
            xi = i + (j - 0.5) * (w + 0.03)
            a1.bar(xi, max(v, 0.6), w, color=col, zorder=3)
            a1.text(xi, v + 2.5, f"{v:.0f}%" if v in (0, 100) else f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=7.5, color=INK)
    a1.set_xticks(x)
    a1.set_xticklabels([r[0] for r in rows])
    a1.tick_params(axis="x", length=0)
    a1.set_ylim(0, 132)
    a1.spines["left"].set_bounds(0, 100)
    a1.set_yticks([0, 25, 50, 75, 100])
    a1.set_ylabel("windows flagged as training (%)")
    a1.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=C1, label=f"normal ({n['plain']} windows)"),
                       Patch(color=C2, label=f"timed ({n['strobe']} windows)")],
              loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01), handlelength=1.2, columnspacing=1.2)
    panel_label(a1, "a", "Detector trained on the 32-run matrix")

    h8 = L["H8"]
    reps = sorted(h8)
    cost = [100 * h8[r]["throughput_cost"] for r in reps]
    a2.bar(range(len(reps)), cost, 0.5, color=C1, zorder=3)
    for i, c in enumerate(cost):
        a2.text(i, c + 2.5, f"{c:.1f}%", ha="center", va="bottom", fontsize=7.5, color=INK)
    a2.axhline(40, color=INK2, lw=0.8, ls=(0, (3, 2)))
    a2.text(2.32, 40, "predicted\nfloor", color=INK2, fontsize=7, ha="left", va="center", clip_on=False)
    a2.set_xticks(range(len(reps)))
    a2.set_xticklabels([f"repeat {i + 1}" for i in range(len(reps))])
    a2.tick_params(axis="x", length=0)
    a2.set_ylim(0, 100)
    a2.set_xlim(-0.45, 2.3)
    a2.set_ylabel("throughput lost (%)")
    a2.grid(axis="x", visible=False)
    panel_label(a2, "b", "What timing the training cost")
    save(fig, out, "fig4_detector")


# ---------------------------------------------------------------- Figure 5
def fig5_defences(out: Path) -> None:
    M = load("results/model_sampling.json")
    b = M["channel_bounds"]
    chans = [("RTX 5050 utilisation (fitted here)", "laptop utilisation", C1),
             ("A100 / H100 power (Yang et al.)", "A100/H100 power", C2)]
    secs = np.linspace(0, 3, 3001)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.5))
    ax.axhline(1.0, color=INK, lw=1.4)
    ax.text(3.02, 1.0, "reader picks random times:\nstays at 1 for any duty", fontsize=7, color=INK, va="center")
    for key, lab, col in chans:
        r, T = b[key]["seen_fraction"], b[key]["T_s"]
        for duty, ls in ((0.25, "-"), (0.5, (0, (3, 2)))):
            p = np.maximum(0, 1 - duty - r) ** np.floor(secs / T)
            ax.step(secs, p, where="post", color=col, lw=1.4, ls=ls)
            # label where the curve leaves the plotted range or at the right edge
            vis = p >= 1e-9
            xe = secs[vis][-1]
            ye = max(p[vis][-1], 1e-9)
            ax.text(min(xe + 0.03, 3.02), ye, f"{lab}, {int(duty * 100)}% duty", fontsize=7, color=INK,
                    va="center")
    ax.set_yscale("log")
    ax.set_ylim(4e-10, 3)
    ax.yaxis.set_major_locator(FixedLocator([1, 1e-3, 1e-6, 1e-9]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["1", "$10^{-3}$", "$10^{-6}$", "$10^{-9}$"])
    ax.set_xlim(0, 3)
    ax.set_xlabel("seconds of readings")
    ax.set_ylabel("chance every reading looks idle")
    ax.set_title("Coloured: the counter picks a random window each refresh.  Black: the reader picks random times.",
                 fontweight="normal", color=INK2, fontsize=7.5)
    save(fig, out, "fig5_defences")


# ---------------------------------------------------------------- Figure 6
def fig6_t4(out: Path) -> None:
    c, R = load("results/t4.json"), load("results/results.json")
    laptop = [p["util"] for p in R["strobe_s1"]["phases"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, HALF_H), gridspec_kw={"wspace": 0.28})
    xs = np.arange(10) / 10
    a1.plot(xs, laptop, "o-", color=C2, ms=4, mec="white", mew=0.7, lw=1.3)
    a1.text(0.5, 98, "laptop RTX 5050\n(500 ms period)", color=INK, fontsize=7, ha="center", va="top")
    T_u = c["refresh"]["duty_sweep_gpu0"]["util_gpu"]["fit_s"]
    for gi, (g, mk) in enumerate(zip(sorted(c["phase_util"]), ("s", "^"))):
        per = min(c["phase_util"][g], key=lambda p: abs(float(p) - T_u))
        ys = c["phase_util"][g][per]
        a1.plot(np.arange(len(ys)) / len(ys), ys, marker=mk, color=C1, ms=4, mec="white", mew=0.7, lw=1.3,
                alpha=1 - 0.35 * gi)
    a1.text(0.315, 37, f"both T4s\n({float(per)*1000:.0f} ms period)", color=INK, fontsize=7, va="top")
    a1.set_ylim(-4, 104)
    a1.set_xlim(-0.03, 0.93)
    a1.set_xlabel("start offset (fraction of the period)")
    a1.set_ylabel("reported utilisation (%)")
    panel_label(a1, "a", "A 50%-duty load at ten offsets")

    dd = np.linspace(0, 1, 401)
    r = 0.2
    a2.fill_between(dd * 100, 100 * np.clip((dd - (1 - r)) / r, 0, 1), 100 * np.clip(dd / r, 0, 1),
                    color="#fde3d6", lw=0, zorder=1)
    a2.plot([0, 100], [0, 100], color=INK, lw=1.0, zorder=2)
    du = c["duty_util"]
    for dkey, vals in du.items():
        a2.plot([100 * float(dkey)] * len(vals), vals, "o", color=C1, ms=3.2, mec="white", mew=0.5, zorder=3)
    a2.text(3, 86, "shaded: what a $\\rho$ = 0.2\ncounter can report", color=INK2, fontsize=7)
    a2.text(55, 30, f"T4 runs, {len(next(iter(du.values())))} offsets\nper duty cycle", color=INK, fontsize=7)
    a2.set_xlim(0, 100)
    a2.set_ylim(-4, 104)
    a2.set_xlabel("true duty cycle (%)")
    a2.set_ylabel("reported utilisation (%)")
    panel_label(a2, "b", "T4 duty sweep (post hoc)")
    save(fig, out, "fig6_t4")


# ---------------------------------------------------------------- Figure 7
def fig7_growth(out: Path) -> None:
    G = load("results/geo_growth.json")
    with (ROOT / "data/public/apac_compute_sources.csv").open(newline="", encoding="utf-8") as f:
        v = {r["key"]: float(r["value"]) for r in csv.DictReader(f)}
    g = G["growth"]["g_per_year"]
    a0, a1v = v["global_additions_q1_2024"], v["global_additions_q2_2026"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, HALF_H), gridspec_kw={"wspace": 0.30})
    t = np.linspace(2024.0, 2026.25, 100)
    a1.plot(t, a0 * np.exp(g * (t - 2024.0)), color=C1, lw=1.5)
    a1.plot([2024.0, 2026.25], [a0, a1v], "o", color=C1, ms=5, mec="white", mew=0.8)
    a1.text(2024.1, a0 * 0.86, f"Q1 2024: {a0:g}M", fontsize=7, color=INK, va="top")
    a1.text(2026.2, a1v * 1.18, f"Q2 2026: {a1v:g}M", fontsize=7, color=INK, ha="right")
    a1.text(2025.15, 1.45, f"doubling every\n{G['growth']['doubling_months']:.1f} months", fontsize=7, color=INK2)
    a1.set_yscale("log")
    a1.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8]))
    a1.yaxis.set_minor_locator(NullLocator())
    a1.set_yticklabels(["0.5", "1", "2", "4", "8"])
    a1.set_ylim(0.5, 10)
    a1.set_xticks([2024, 2025, 2026])
    a1.set_xticklabels(["2024", "2025", "2026"])
    a1.set_xlim(2023.85, 2026.45)
    a1.set_ylabel("new capacity per quarter\n(million H100-equivalents)")
    panel_label(a1, "a", "New AI compute added each quarter")

    h = np.linspace(0, 4, 200)
    eff = v["flops_per_watt_doubling"]
    a2.plot(h, 100 * np.exp(-g * h), color=C1, lw=1.5)
    a2.plot(h, 100 * 2 ** (-h / eff), color=C2, lw=1.5)
    a2.text(1.6, 26, "share of new chips\na fixed audit\nbudget covers", fontsize=7,
            color=INK, va="bottom")
    a2.text(1.5, 100 * 2 ** (-1.5 / eff) + 5, "power a fixed amount\nof compute draws", fontsize=7, color=INK,
            va="bottom")
    a2.set_xlim(0, 4)
    a2.set_ylim(0, 105)
    a2.set_xticks([0, 1, 2, 3, 4])
    a2.set_xlabel("years after mid-2026")
    a2.set_ylabel("relative to mid-2026 (%)")
    panel_label(a2, "b", "What a fixed check keeps up with")
    save(fig, out, "fig7_growth")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"writing to {args.out_dir}/")
    for f in (fig1_trace, fig2_phase_sweep, fig3_bounds, fig4_detector, fig5_defences, fig6_t4, fig7_growth):
        f(args.out_dir)


if __name__ == "__main__":
    main()
