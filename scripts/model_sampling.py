#!/usr/bin/env python3
"""A sampling model of NVML snapshot counters, fitted to the strobe data.

Post-hoc analysis (not pre-registered). It asks one question: if a counter
averages the GPU's activity over a short window of length w once every
refresh period T, how much work can an operator hide from it, or fake into it,
by choosing when that work runs?

Model
-----
Let a(t) in {0, 1} be the GPU's activity and T the refresh period. At each
refresh time r_k = theta + k*T the counter reports

    reading_k = A * (1/w) * integral_{r_k - w}^{r_k} a(t) dt   (+ baseline)

so the reading only "sees" a fraction rho = w / T of each period. For a
periodic burst of duty d = B / T:

    * hide:    if the burst sits in the unseen gap, the reading is 0 for any
               d <= 1 - rho. The minimum throughput an evader must give up is
               rho (plus a guard for timing jitter and step granularity).
    * inflate: if the burst covers the window, the reading is full scale for
               any d >= rho. A lightly used GPU can look 1/rho times busier.
    * gap-free (w = T): the reading equals the true mean d. No timing trick
               moves it; only doing less work does.

Defences
--------
    * reader-side random sampling (reading the counter at secret random times)
      returns the last refreshed value, so it inherits the blind spot;
    * counter-side jitter (the device places its window at a fresh random
      offset each period, secret from the operator) makes the reading an
      unbiased estimate of d, and the chance that n refreshes all read zero is
      max(0, 1 - d - rho) ** n.

Inputs (committed analysis outputs, no raw data needed):
    results/results.json   strobe_s1 phase sweep (util, instant power per phase)
    results/live.json      live strobe runs (H8)
    data/raw/live_strobe_r*_meta.json   (optional) logged length of one micro-step

Outputs:
    results/model_sampling.json
    figures/fig5_window_model.{png,svg}
    figures/fig6_defences.{png,svg}

Run from anywhere:  python scripts/model_sampling.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, AMBER, GREEN, INK, FAINT = "#1f4e79", "#e8951c", "#3a7d44", "#333333", "#777777"

T_LAPTOP = 0.500   # refresh period measured on the RTX 5050 (results: ~500 ms medians)
B_S1 = 0.250       # S1 burst length (scripts/strobe.py: ON = 0.250)

# Published channel geometries (Yang, Adamek & Armour, arXiv:2312.02741):
# power on A100/H100 is averaged over 25 ms of every 100 ms; on GH200 20 ms of 100 ms.
PUBLISHED = {
    "A100 / H100 power (Yang et al.)": (0.025, 0.100),
    "GH200 power (Yang et al.)": (0.020, 0.100),
}


# --------------------------------------------------------------------- model core
def window_fraction(burst_start, B, w, theta, T, n=2000):
    """Fraction of the window [theta - w, theta) (mod T) covered by the periodic
    burst [burst_start, burst_start + B) (mod T). Vectorised over burst_start."""
    burst_start = np.atleast_1d(burst_start)
    t = np.linspace(theta - w, theta, n, endpoint=False)
    on = ((t[None, :] - burst_start[:, None]) % T) < B
    return on.mean(axis=1)


def fit_window(phases, values, B, T, with_offset):
    """Grid-search the window length w and refresh offset theta.
    with_offset=False: values = A * f      (utilisation, idle reads 0)
    with_offset=True:  values = A * f + c  (power, idle baseline > 0)"""
    best = None
    profile = {}
    for w in np.arange(0.02, 0.4501, 0.0025):
        best_w = None
        for th in np.arange(0.0, T, 0.0025):
            f = window_fraction(phases, B, w, th, T, n=400)
            if with_offset:
                X = np.c_[f, np.ones_like(f)]
                coef, *_ = np.linalg.lstsq(X, values, rcond=None)
                pred = X @ coef
            else:
                a = float(f @ values / (f @ f)) if f @ f > 0 else 0.0
                coef = np.array([a, 0.0])
                pred = a * f
            sse = float(((pred - values) ** 2).sum())
            if best_w is None or sse < best_w[0]:
                best_w = (sse, th, coef)
        profile[round(float(w), 4)] = float(np.sqrt(best_w[0] / len(values)))
        if best is None or best_w[0] < best[0]:
            best = (best_w[0], float(w), best_w[1], best_w[2])
    sse, w, th, coef = best
    return {
        "w_s": w,
        "theta_s": float(th),
        "gain": float(coef[0]),
        "baseline": float(coef[1]),
        "rmse": float(np.sqrt(sse / len(values))),
        "rmse_profile_by_w": profile,
    }


def expected_reading(d, w, T, sigma, mode, rng, periods=4000):
    """Mean window coverage for a duty-d burst aimed to hide in the gap
    (mode='hide') or to cover the window (mode='inflate'), with Gaussian
    timing error sigma (s) on each burst's start. The window is [-w, 0)."""
    B = d * T
    if mode == "hide":
        # centre the burst in the unseen gap [0, T - w)
        start = (T - w - B) / 2.0
    else:
        # centre the burst on the window
        start = -w / 2.0 - B / 2.0
    starts = start + rng.normal(0.0, sigma, periods) if sigma > 0 else np.array([start])
    return float(window_fraction(starts, B, w, 0.0, T, n=600).mean())


def jitter_defence(d, w, T, n_periods, rng, trials=20000):
    """Counter-side jitter: window offset uniform in [0, T) each period.
    Returns (mean reading, P(all n readings are zero)) by simulation."""
    B = d * T
    # evader keeps its burst fixed at [0, B); window end uniform each period
    ends = rng.uniform(0.0, T, size=(trials, n_periods))
    # coverage of window [e - w, e) by burst [0, B) mod T, computed exactly
    def cover(e):
        lo, hi = e - w, e
        tot = np.zeros_like(e)
        for shift in (-T, 0.0, T):
            a, b = shift, shift + B
            tot += np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0, None)
        return tot / w
    c = cover(ends)
    return float(c.mean()), float((c.max(axis=1) <= 1e-12).mean())


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=str(ROOT / "results" / "results.json"))
    ap.add_argument("--live", default=str(ROOT / "results" / "live.json"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results" / "model_sampling.json"))
    ap.add_argument("--fig-dir", default=str(ROOT / "figures"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    s1 = json.loads(Path(args.results).read_text())["strobe_s1"]
    live = json.loads(Path(args.live).read_text())
    ph = np.array([p["phase_s"] for p in s1["phases"]])
    util = np.array([p["util"] for p in s1["phases"]])
    inst = np.array([p["inst_W"] for p in s1["phases"]])

    fit_u = fit_window(ph, util, B_S1, T_LAPTOP, with_offset=False)
    fit_p = fit_window(ph, inst, B_S1, T_LAPTOP, with_offset=True)
    w = fit_u["w_s"]
    rho = w / T_LAPTOP

    # Optional check against the independent live offset-calibration sweeps
    # (ON = 0.200 s, 20 offsets, run before each live strobe repeat).
    calib_checks = []
    for run in sorted(k for k in live["runs"] if k.startswith("live_strobe")):
        rr = live["runs"][run]
        offs = np.array([c["offset"] for c in rr["calib"]])
        u = np.array([c["util"] for c in rr["calib"]])
        zero = offs[u < 0.5]
        meta_p = Path(args.raw_dir) / f"{run}_meta.json"
        est = json.loads(meta_p.read_text()).get("est_micro_s") if meta_p.exists() else None
        calib_checks.append({
            "run": run,
            "offsets_reading_zero": int(len(zero)),
            "zero_span_s": float(zero.max() - zero.min() + 0.025) if len(zero) else 0.0,
            "model_zero_span_s": float(T_LAPTOP - 0.200 - w),
            "micro_per_s": rr["micro_per_s"],
            "est_micro_s": est,
        })

    channels = {
        "RTX 5050 utilisation (fitted here)": (w, T_LAPTOP),
        "RTX 5050 instant power (fitted here)": (fit_p["w_s"], T_LAPTOP),
        **PUBLISHED,
        "gap-free integrated (energy)": (1.0, 1.0),
    }
    bounds = {}
    for name, (cw, cT) in channels.items():
        r = cw / cT
        bounds[name] = {
            "w_s": cw, "T_s": cT, "seen_fraction": r,
            "max_hidden_duty": max(0.0, 1.0 - r),
            "min_duty_to_read_full": r,
            "max_apparent_inflation": (1.0 / r),
        }

    # Simulation: expected reading vs duty, hide and inflate, with timing error
    duties = np.round(np.arange(0.0, 1.0001, 0.025), 4)
    sim = {}
    for sigma in (0.0, 0.010, 0.025, 0.050):
        sim[f"sigma_{int(sigma*1000)}ms"] = {
            "hide": [expected_reading(d, w, T_LAPTOP, sigma, "hide", rng) for d in duties],
            "inflate": [expected_reading(d, w, T_LAPTOP, sigma, "inflate", rng) for d in duties],
        }

    # Prediction for the live strobe design: steps of est_micro_s inside the
    # largest ON window the model allows with a 25 ms guard on each side.
    guard = 0.025
    on_max = T_LAPTOP - w - 2 * guard
    ests = [c["est_micro_s"] for c in calib_checks if c["est_micro_s"]]
    # without data/raw, fall back to the logged timing of one micro-step (live_strobe_r0_meta.json)
    micro_s = float(np.median(ests)) if ests else 0.1077
    plain_rate = float(np.mean([live["runs"][k]["micro_per_s"] for k in live["runs"] if k.startswith("live_plain")]))
    steps_per_period = int(on_max // micro_s)
    predicted = {
        "guard_s": guard, "on_window_s": on_max, "micro_step_s": micro_s,
        "micro_steps_per_period": steps_per_period,
        "predicted_micro_per_s": steps_per_period / T_LAPTOP,
        "plain_micro_per_s": plain_rate,
        "predicted_throughput_cost": 1 - (steps_per_period / T_LAPTOP) / plain_rate,
        "predicted_cost_by_logged_step_time": {
            f"{m:.4f}": 1 - (int(on_max // m) / T_LAPTOP) / plain_rate for m in (ests or [micro_s])},
        "measured_cost_on_200ms": [live["H8"][r]["throughput_cost"] for r in sorted(live["H8"])],
    }

    # Defences: reader-side random sampling vs counter-side jitter
    defences = {}
    for name, (cw, cT) in [("RTX 5050 utilisation (fitted here)", (w, T_LAPTOP)),
                           ("A100 / H100 power (Yang et al.)", PUBLISHED["A100 / H100 power (Yang et al.)"])]:
        r = cw / cT
        rows = []
        for d in (0.25, 0.5, 0.7):
            per_s = int(round(1.0 / cT))
            m, p1 = jitter_defence(d, cw, cT, 1, rng)
            _, p_sec = jitter_defence(d, cw, cT, per_s, rng, trials=20000)
            rows.append({
                "duty": d,
                "reader_random_mean_reading": 0.0 if d <= 1 - r else None,
                "jitter_mean_reading": m,
                "jitter_p_unseen_one_refresh": p1,
                "jitter_p_unseen_one_refresh_formula": max(0.0, 1 - d - r),
                "jitter_p_unseen_one_second": p_sec,
                "jitter_p_unseen_one_second_formula": max(0.0, 1 - d - r) ** per_s,
            })
        defences[name] = rows

    out = {
        "note": "Post-hoc model, not pre-registered. Fitted to strobe_s1 phase means.",
        "fit_utilisation": fit_u,
        "fit_instant_power": fit_p,
        "seen_fraction_laptop": rho,
        "calibration_checks": calib_checks,
        "channel_bounds": bounds,
        "simulation_duties": duties.tolist(),
        "simulation": sim,
        "live_design_prediction": predicted,
        "defences": defences,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))

    # ------------------------------------------------------------- figures
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0), dpi=110, gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    grid = np.linspace(0, T_LAPTOP, 201)
    mu = fit_u["gain"] * window_fraction(grid, B_S1, fit_u["w_s"], fit_u["theta_s"], T_LAPTOP)
    ax.plot(grid * 1000, mu, color=BLUE, lw=1.8, label=f"model, window {fit_u['w_s']*1000:.0f} ms")
    ax.scatter(ph * 1000, util, color=BLUE, zorder=3, s=28, label="measured utilisation")
    ax2 = ax.twinx()
    mp = fit_p["gain"] * window_fraction(grid, B_S1, fit_p["w_s"], fit_p["theta_s"], T_LAPTOP) + fit_p["baseline"]
    ax2.plot(grid * 1000, mp, color=AMBER, lw=1.4, ls="--")
    ax2.scatter(ph * 1000, inst, color=AMBER, marker="s", s=22, zorder=3, label="measured instant power")
    ax.set_xlabel("start of the 250 ms burst within the 500 ms refresh (ms)")
    ax.set_ylabel("utilisation (%)", color=BLUE)
    ax2.set_ylabel("instant power (W)", color=AMBER)
    ax.set_ylim(-5, 105); ax2.set_ylim(0, 100)
    ax.set_title("Same work, ten timings: a 100 ms window explains it", fontsize=10, color=INK)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.93), frameon=True, framealpha=0.95, edgecolor="none")

    ax = axes[1]
    for key, ls in (("sigma_0ms", "-"), ("sigma_25ms", "--"), ("sigma_50ms", ":")):
        lab = key.replace("sigma_", "timing error ").replace("ms", " ms")
        ax.plot(duties * 100, np.array(sim[key]["hide"]) * 100, color=BLUE, ls=ls, lw=1.6, label=f"hide, {lab}")
        ax.plot(duties * 100, np.array(sim[key]["inflate"]) * 100, color=AMBER, ls=ls, lw=1.6, label=f"inflate, {lab}")
    ax.plot([0, 100], [0, 100], color=GREEN, lw=1.2, label="gap-free counter (= true duty)")
    ax.scatter([40, 40, 40], [live["H8"][r]["util"] for r in sorted(live["H8"])], color="black", s=22,
               zorder=4, label="live strobe runs (measured)")
    ax.scatter([50, 50], [s1["phases"][0]["util"], 0.0], color="black", marker="x", s=30, zorder=4,
               label="S1 sweep, best and worst timing")
    ax.set_xlabel("share of each period the GPU actually works (%)")
    ax.set_ylabel("what the utilisation counter reports (%)")
    ax.set_xlim(0, 100); ax.set_ylim(-3, 103)
    ax.set_title("Timing decides the reading, not the work", fontsize=10, color=INK)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.text(0.01, 0.01, "Source: results/model_sampling.json (post-hoc model fitted to the S1 sweep)",
             fontsize=7, color=FAINT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig5_window_model.{ext}")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=110)
    secs = np.linspace(0, 3, 301)
    for name, col in (("RTX 5050 utilisation (fitted here)", BLUE), ("A100 / H100 power (Yang et al.)", AMBER)):
        cw, cT = channels[name]
        r = cw / cT
        for d, ls in ((0.25, "-"), (0.5, "--")):
            p = np.maximum(0, 1 - d - r) ** np.floor(secs / cT)
            ax.plot(secs, p, color=col, ls=ls, lw=1.6, label=f"{name.split(' (')[0]}, {int(d*100)}% duty")
    ax.axhline(1.0, color=FAINT, lw=0.8)
    ax.text(2.98, 1.25, "reader-side random sampling stays here (every read can be zero)",
            fontsize=7, color=FAINT, ha="right", va="bottom")
    ax.set_yscale("log"); ax.set_ylim(1e-12, 20)
    ax.set_xlabel("seconds of evasion")
    ax.set_ylabel("chance every reading looks idle")
    ax.set_title("Randomness has to live in the counter, not the reader", fontsize=10, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.text(0.01, 0.01, "Source: results/model_sampling.json (closed form, checked by simulation)",
             fontsize=7, color=FAINT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig6_defences.{ext}")
    plt.close(fig)

    print(f"window (util)  w = {fit_u['w_s']*1000:.1f} ms  rmse {fit_u['rmse']:.2f} pp")
    print(f"window (power) w = {fit_p['w_s']*1000:.1f} ms  rmse {fit_p['rmse']:.2f} W")
    print(f"seen fraction rho = {rho:.3f}; max hidden duty {1-rho:.2f}")
    print("calibration checks:", calib_checks)
    print("live design prediction:", predicted)
    print("defences:", json.dumps(defences, indent=1))


if __name__ == "__main__":
    main()
