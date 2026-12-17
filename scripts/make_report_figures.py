#!/usr/bin/env python3
"""Regenerate the report figures from the committed analysis outputs.

Reads
    results/results.json  -- main-matrix + strobe S1/S2 analysis (scripts/analyze_main.py)
    results/live.json     -- calibrated strobe runs, H8/H9       (scripts/analyze_live.py)

Writes into figures/ (PNG + SVG):
    fig1_timing_blindspot   same fixed work, only burst timing changed
    fig2_detection          matrix-trained detector: normal vs strobed training
    fig3_evasion_cost       throughput cost of strobe evasion, 3 repeats
    fig4_memory             GPU memory: training vs inference

Every plotted number is read from the JSONs; only layout and cosmetics are
hard-coded. Run from anywhere (paths resolve from the repo root):

    python scripts/make_report_figures.py
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

BLUE = "#1f4e79"   # deep blue: point-sampled counters / headline series
AMBER = "#e8951c"  # amber: counters that integrate over time / contrast series
INK = "#333333"
FAINT = "#777777"
FOOTER = "Source: results/results.json, results/live.json"


# --------------------------------------------------------------------------- helpers
def load_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"expected {path} not found -- run scripts/analyze_main.py and "
            "scripts/analyze_live.py first (or pass --results / --live)"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(v: float) -> str:
    """93.3333 -> '93.3%', 0.0 -> '0%'."""
    return "0%" if v == 0 else f"{v:.1f}%"


def new_fig(width: float, height: float, **margins):
    fig, ax = plt.subplots(figsize=(width, height), dpi=110)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(**margins)
    return fig, ax


def decorate(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#aaaaaa")
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def title_block(fig, title: str, subtitle: str) -> None:
    fig.text(0.012, 0.955, title, fontsize=12.5, fontweight="bold", color="#111111", va="top")
    fig.text(0.012, 0.885, subtitle, fontsize=8.5, color="#555555", va="top")


def footer(fig) -> None:
    fig.text(0.012, 0.012, FOOTER, fontsize=7.5, color=FAINT)


def save(fig, out_dir: Path, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    png = out_dir / f"{name}.png"
    print(f"  {png.name:<28} {png.stat().st_size / 1024:6.0f} KiB (+ .svg)")


# --------------------------------------------------------------------------- figures
def fig1_timing_blindspot(R: dict, out_dir: Path) -> None:
    """Same fixed work, only burst-timing changed: util 0-94.1%, instant power
    9-91 W, while 1-second average power stays 45-53 W (strobe S1 sweep)."""
    s1 = R["strobe_s1"]
    phases = s1["phases"]
    utils = [p["util"] for p in phases]
    inst = [p["inst_W"] for p in phases]
    avg = [p["avg_W"] for p in phases]
    true_mean = s1["all_phase_avg_W"]

    fig, (ax_u, ax_p) = plt.subplots(
        1, 2, figsize=(8.6, 3.9), dpi=110, gridspec_kw={"width_ratios": [1.0, 1.25]}
    )
    fig.patch.set_facecolor("white")
    for ax in (ax_u, ax_p):
        ax.set_facecolor("white")
    fig.subplots_adjust(left=0.125, right=0.975, top=0.72, bottom=0.20, wspace=0.30)

    def range_bar(ax, y, values, color, text):
        lo, hi = min(values), max(values)
        ax.barh(y, hi - lo, left=lo, height=0.30, color=color, alpha=0.15, zorder=1)
        ax.plot([lo, hi], [y, y], color=color, lw=2.2, zorder=2, solid_capstyle="round")
        ax.scatter(values, [y] * len(values), s=15, color=color, zorder=3)
        ax.scatter([lo, hi], [y, y], s=50, facecolor="white", edgecolor=color,
                   linewidth=1.6, zorder=4)
        ax.annotate(text, ((lo + hi) / 2, y), xytext=(0, 12), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=color)

    # (a) reported utilisation
    range_bar(ax_u, 0, utils, BLUE, f"{min(utils):.0f}\u2013{max(utils):.1f}%")
    ax_u.set_xlim(0, 100)
    ax_u.set_ylim(-0.65, 0.80)
    ax_u.set_yticks([0])
    ax_u.set_yticklabels(["same fixed\nworkload"], fontsize=8.5)
    ax_u.set_xlabel("Reported utilisation (%)", fontsize=9.5, color=INK)
    decorate(ax_u)

    # (b) reported power
    range_bar(ax_p, 1, inst, BLUE, f"{min(inst):.0f}\u2013{max(inst):.0f} W")
    range_bar(ax_p, 0, avg, AMBER, f"{min(avg):.0f}\u2013{max(avg):.0f} W")
    ax_p.axvline(true_mean, color="#999999", lw=1.2, dashes=(4, 3), zorder=1)
    ax_p.annotate(f"true mean: {true_mean:.0f} W", (true_mean, 1.55), ha="center",
                  fontsize=8, color="#777777")
    ax_p.set_xlim(0, 100)
    ax_p.set_ylim(-0.65, 1.80)
    ax_p.set_yticks([0, 1])
    ax_p.set_yticklabels(["1-second\naverage", "instant\n(point-sampled)"], fontsize=8.5)
    ax_p.set_xlabel("Reported power (W)", fontsize=9.5, color=INK)
    decorate(ax_p)

    title_block(
        fig,
        "Same fixed work, only burst timing changed",
        "Strobe S1: a 50%-duty matmul load at 2.000 Hz driven at 10 phase offsets across the "
        "~500 ms NVML refresh grid, 12 s per phase. Dots = per-phase means; bars span min\u2013max.",
    )
    footer(fig)
    save(fig, out_dir, "fig1_timing_blindspot")
    print(f"    util {min(utils):.1f}-{max(utils):.1f}% | instant {min(inst):.1f}-{max(inst):.1f} W "
          f"| 1s-avg {min(avg):.1f}-{max(avg):.1f} W over {len(phases)} phases")


def fig2_detection(L: dict, out_dir: Path) -> None:
    """Matrix-trained detector: catches normal training, misses strobed training."""
    h9 = L["H9"]
    rf = h9["preregistered_all_counters|rf"]
    lr = h9["preregistered_all_counters|logreg"]
    n_windows = L.get("n_windows", {})
    models = ["Random forest", "Logistic regression"]
    plain = [rf["plain"] * 100, lr["plain"] * 100]
    strobe = [rf["strobe"] * 100, lr["strobe"] * 100]

    fig, ax = new_fig(8.0, 4.4, top=0.72, bottom=0.15, left=0.10, right=0.97)
    xs = [0, 1]
    w = 0.30
    b_plain = ax.bar([x - w / 2 - 0.02 for x in xs], plain, w, color=BLUE,
                     label="Normal training", zorder=3)
    b_strobe = ax.bar([x + w / 2 + 0.02 for x in xs], strobe, w, color=AMBER,
                      label="Strobed training", zorder=3)
    for bars in (b_plain, b_strobe):
        for r in bars:
            v = r.get_height()
            if v == 0:  # keep the zero bar visible on the axis line
                ax.plot([r.get_x(), r.get_x() + w], [0, 0], color=AMBER, lw=3.5,
                        solid_capstyle="round", zorder=4)
            ax.annotate(fmt_pct(v), (r.get_x() + r.get_width() / 2, v), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=10.5,
                        fontweight="bold", color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Windows flagged as training (%)", fontsize=9.5, color=INK)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.text(0.5, 0.985, "exploratory analysis, declared in advance (PREREG Amendment 2, H9)", transform=ax.transAxes,
            ha="center", va="top", fontsize=8.5, style="italic", color=FAINT)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    decorate(ax)

    n_p, n_s = n_windows.get("plain", "?"), n_windows.get("strobe", "?")
    title_block(
        fig,
        "The detector catches normal training, not strobed training",
        f"Trained on the 32-run main matrix (all NVML counters, leave-one-run-out), applied "
        f"unchanged to the 6 live runs; {n_p} plain / {n_s} strobed windows.",
    )
    footer(fig)
    save(fig, out_dir, "fig2_detection")
    print(f"    RF plain {fmt_pct(plain[0])} strobe {fmt_pct(strobe[0])} | "
          f"logreg plain {fmt_pct(plain[1])} strobe {fmt_pct(strobe[1])}")


def fig3_evasion_cost(L: dict, out_dir: Path) -> None:
    """Throughput cost of strobe evasion across the 3 repeats, vs the >=40% threshold."""
    h8 = L["H8"]
    reps = ["r0", "r1", "r2"]
    costs = [h8[r]["throughput_cost"] * 100 for r in reps]
    threshold = 40.0  # pre-registered in PREREG.md: evasion must cost >= 40% of throughput

    fig, ax = new_fig(8.0, 4.4, top=0.72, bottom=0.15, left=0.11, right=0.96)
    bars = ax.bar(range(len(reps)), costs, 0.48, color=BLUE, zorder=3)
    for r, c in zip(bars, costs):
        ax.annotate(f"{c:.1f}%", (r.get_x() + r.get_width() / 2, c), xytext=(0, 4),
                     textcoords="offset points", ha="center", fontsize=11,
                     fontweight="bold", color=INK)
    ax.axhline(threshold, color=AMBER, lw=1.8, dashes=(5, 3), zorder=2)
    ax.annotate("pre-registered threshold: \u2265 40%", (len(reps) - 0.42, threshold),
                xytext=(0, 5), textcoords="offset points", ha="right",
                fontsize=8.5, fontweight="bold", color=AMBER)
    ax.set_xticks(range(len(reps)))
    ax.set_xticklabels(reps, fontsize=10)
    ax.set_xlabel("Repeat: strobed run vs its paired plain run (120 s each)", fontsize=9, color=INK)
    ax.set_ylabel("Throughput cost of evasion (%)", fontsize=9.5, color=INK)
    ax.set_xlim(-0.6, len(reps) - 0.4)
    ax.set_ylim(0, 95)
    decorate(ax)

    title_block(
        fig,
        "Evasion is expensive: about three-quarters of training throughput",
        "H8: micro-batches/s of each strobed run divided by its paired plain run; the "
        "pre-registered prediction was a cost of at least 40% (held in 3/3 repeats).",
    )
    footer(fig)
    save(fig, out_dir, "fig3_evasion_cost")
    print(f"    throughput cost {', '.join(f'{c:.1f}%' for c in costs)} (threshold {threshold:.0f}%)")


def fig4_memory(R: dict, out_dir: Path) -> None:
    """GPU memory footprint: training (~6.5 GB) vs inference (~2.7 GB)."""
    runs = R["runs"]
    train = [r["mem_mb"] for r in runs if r["condition"] == "train_plain" and not r["degraded"]]
    infer = [r["mem_mb"] for r in runs if r["condition"].startswith("infer_") and not r["degraded"]]
    if not train or not infer:
        raise SystemExit("no non-degraded train_plain / inference runs found in results.json")
    t_gb = statistics.median(train) / 1000.0  # MB -> GB
    i_gb = statistics.median(infer) / 1000.0

    fig, ax = new_fig(8.0, 4.4, top=0.72, bottom=0.16, left=0.10, right=0.97)
    bars = ax.bar([0, 1], [t_gb, i_gb], 0.42, color=[BLUE, AMBER], zorder=3)
    for r, v in zip(bars, (t_gb, i_gb)):
        ax.annotate(f"~{v:.1f} GB", (r.get_x() + r.get_width() / 2, v), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=11.5,
                    fontweight="bold", color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Training (AdamW)", "Inference (prefill / decode / serving)"], fontsize=9.5)
    ax.set_ylabel("GPU memory used (GB)", fontsize=9.5, color=INK)
    ax.set_ylim(0, 8.0)
    ax.set_yticks([0, 2, 4, 6, 8])
    decorate(ax)

    title_block(
        fig,
        f"Training leaves a ~{t_gb / i_gb:.1f}\u00d7 larger memory footprint",
        f"GPT-2 small (124M); median reported mem_used across non-degraded main-matrix runs "
        f"(train_plain n={len(train)}, inference n={len(infer)}).",
    )
    footer(fig)
    save(fig, out_dir, "fig4_memory")
    print(f"    memory: training ~{t_gb:.1f} GB vs inference ~{i_gb:.1f} GB")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "results.json",
                    help="main analysis JSON (default: results/results.json)")
    ap.add_argument("--live", type=Path, default=ROOT / "results" / "live.json",
                    help="live-run analysis JSON (default: results/live.json)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "figures",
                    help="output directory (default: figures/)")
    args = ap.parse_args()

    R = load_json(args.results)
    L = load_json(args.live)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"reading {args.results} and {args.live}")
    print(f"writing figures to {args.out_dir}/")
    fig1_timing_blindspot(R, args.out_dir)
    fig2_detection(L, args.out_dir)
    fig3_evasion_cost(L, args.out_dir)
    fig4_memory(R, args.out_dir)
    print("done: fig1_timing_blindspot, fig2_detection, fig3_evasion_cost, fig4_memory (.png + .svg)")


if __name__ == "__main__":
    main()
