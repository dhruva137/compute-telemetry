#!/usr/bin/env python3
"""Growth and Asia-Pacific scale arithmetic for the paper's policy section.

Post-hoc, desk-based analysis. Every input is a published figure listed with
its source in data/public/apac_compute_sources.csv; every output is simple
arithmetic on those inputs, plus the channel bounds from
results/model_sampling.json. Assumptions that are not in a source are named
in ASSUMPTIONS below and written into the output.

Outputs:
    results/geo_growth.json
    figures/fig7_growth.{png,svg}

Run from anywhere:  python scripts/geo_growth.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, AMBER, GREEN, INK, FAINT = "#1f4e79", "#e8951c", "#3a7d44", "#333333", "#777777"

# Not from a source: stated here so every derived number shows what it rests on.
ASSUMPTIONS = {
    "usd_per_datacentre_gpu_low": 25_000,
    "usd_per_datacentre_gpu_high": 40_000,
    "hours_per_year": 8_760,
    "no_retirements_in_stock_estimate": True,
}


def load_sources(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as f:
        return {row["key"]: row for row in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", default=str(ROOT / "data" / "public" / "apac_compute_sources.csv"))
    ap.add_argument("--model", default=str(ROOT / "results" / "model_sampling.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "geo_growth.json"))
    ap.add_argument("--fig-dir", default=str(ROOT / "figures"))
    args = ap.parse_args()

    src = load_sources(Path(args.sources))
    v = {k: float(r["value"]) for k, r in src.items()}
    model = json.loads(Path(args.model).read_text())
    bounds = model["channel_bounds"]

    # ---- growth: rate, speed, acceleration -------------------------------
    years = 2.25  # Q1 2024 -> Q2 2026 is nine quarters
    g = math.log(v["global_additions_q2_2026"] / v["global_additions_q1_2024"]) / years
    annual_rate_now = 4 * v["global_additions_q2_2026"]        # million H100e per year
    stock_now = annual_rate_now / g                              # exponential stock, no retirements
    growth = {
        "g_per_year": g,
        "doubling_months": 12 * math.log(2) / g,
        "annual_factor": math.exp(g),
        "g_2023_per_year": math.log(v["global_growth_2023"]),
        "speed_now_million_h100e_per_year": annual_rate_now,
        "acceleration_now_million_h100e_per_year2": g * annual_rate_now,
        "implied_stock_now_million_h100e": stock_now,
        "implied_stock_caveat": "overstates the stock: growth before 2024 was faster than g; not used in the paper",
        "note": "speed = yearly additions; acceleration = how fast those additions grow; "
                "relative growth fell from ~6x/yr (2023) to ~2.5x/yr while absolute additions kept rising",
    }

    # ---- the moving target for verification ------------------------------
    eff_doubling = v["flops_per_watt_doubling"]
    tighten = 1 - 2 ** (-1 / eff_doubling)
    horizon = np.linspace(0, 4, 49)  # years after mid-2026
    target = {
        "fixed_audit_share_of_new_compute_after_1y": math.exp(-g),
        "fixed_audit_share_after_4y": math.exp(-4 * g),
        "power_threshold_must_tighten_per_year": tighten,
        "flop_per_fixed_watt_anomaly_after_4y": 2 ** (4 / eff_doubling),
    }

    # ---- Asia-Pacific scale ----------------------------------------------
    gpus = v["indiaai_gpus"]
    full_use_inr_crore = gpus * ASSUMPTIONS["hours_per_year"] * v["indiaai_rate"] / 1e7
    div_lo = v["sea_diversion_alleged"] * 1e9 / ASSUMPTIONS["usd_per_datacentre_gpu_high"]
    div_hi = v["sea_diversion_alleged"] * 1e9 / ASSUMPTIONS["usd_per_datacentre_gpu_low"]
    h100 = bounds["A100 / H100 power (Yang et al.)"]
    laptop = bounds["RTX 5050 utilisation (fitted here)"]
    apac = {
        "indiaai_full_use_inr_crore_per_year": full_use_inr_crore,
        "indiaai_outlay_inr_crore_per_year": v["indiaai_outlay"] / 5,
        "indiaai_min_duty_to_read_busy_laptop_model": laptop["min_duty_to_read_full"],
        "indiaai_min_duty_to_read_busy_h100_power_model": h100["min_duty_to_read_full"],
        "sea_alleged_diversion_gpus_range": [div_lo, div_hi],
        "sea_alleged_diversion_vs_indiaai_pool": [div_lo / gpus, div_hi / gpus],
        "sea_hidden_duty_upper_bound_h100_power_model": h100["max_hidden_duty"],
        "sea_hideable_gpu_equivalents_range": [div_lo * h100["max_hidden_duty"],
                                               div_hi * h100["max_hidden_duty"]],
        "huawei_share_of_nvidia_compute_2026": v["huawei_compute_2026"] / v["nvidia_compute_2026"],
        "china_voucher_total_billion_cny": v["china_vouchers_total"],
        "tsmc_foundry_share_pct": v["tsmc_foundry_share"],
    }

    out = {
        "note": "Desk arithmetic on published figures; see data/public/apac_compute_sources.csv.",
        "assumptions": ASSUMPTIONS,
        "growth": growth,
        "moving_target": target,
        "asia_pacific": apac,
        "sources": {k: {"value": r["value"], "unit": r["unit"], "url": r["url"]} for k, r in src.items()},
    }
    Path(args.out).write_text(json.dumps(out, indent=1))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9), dpi=110)
    ax = axes[0]
    q = np.linspace(0, 9, 100)  # quarters after Q1 2024
    adds = v["global_additions_q1_2024"] * np.exp(g * q / 4)
    t = 2024.0 + q / 4
    ax.plot(t, adds, color=BLUE, lw=1.8, label="new capacity per quarter (fit)")
    ax.scatter([2024.0, 2026.25], [v["global_additions_q1_2024"], v["global_additions_q2_2026"]],
               color="black", s=24, zorder=3, label="Epoch AI estimates")
    ax.set_yscale("log")
    ax.set_ylabel("million H100-equivalents")
    ax.set_xlabel("year")
    ax.set_title(f"Speed: new capacity doubles every {growth['doubling_months']:.0f} months",
                 fontsize=10, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = axes[1]
    yrs = 2026.5 + horizon
    ax.plot(yrs, np.exp(-g * horizon), color=BLUE, lw=1.8,
            label="share of each year's new chips a fixed audit team covers")
    ax.plot(yrs, 2 ** (-horizon / eff_doubling), color=AMBER, lw=1.8, ls="--",
            label="power anomaly that hides the same compute")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("year")
    ax.set_ylabel("relative to mid-2026")
    ax.set_title("The verification target moves every year", fontsize=10, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(0.01, 0.01, "Source: results/geo_growth.json; inputs in data/public/apac_compute_sources.csv "
             "(Epoch AI capacity and hardware trends)", fontsize=7, color=FAINT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig7_growth.{ext}")
    plt.close(fig)

    print(json.dumps({"growth": growth, "moving_target": target, "asia_pacific": apac}, indent=1))


if __name__ == "__main__":
    main()
