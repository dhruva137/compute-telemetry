"""H1 analysis: true update interval of each NVML channel and its amplitude response to a square-wave load.
Update interval: the pre-registered median gap between value changes, plus the phase-coherence fit from
refresh.py, which is robust to repeated values and duplicated changes (the median is not).
Amplitude = |DFT at drive frequency| of the channel resampled to 200 Hz over the segment, normalised to the 0.25 Hz value.
Reference = the commanded on/off square wave (from event markers), same DFT."""
import json
import sys

import numpy as np
import pandas as pd

from refresh import fit_refresh

pre = sys.argv[1]
T = pd.read_csv(pre + "_telemetry.csv")
E = pd.read_csv(pre + "_events.csv")
chans = ["p_default_mw", "p_instant_mw", "p_average_mw", "util_gpu", "clk_sm"]
out = {"update_interval_ms": {}, "response": {}}

for c in chans:
    v = T[c].to_numpy()
    ch = np.flatnonzero(np.diff(v) != 0) + 1
    gaps = np.diff(T["t"].to_numpy()[ch]) * 1000
    out["update_interval_ms"][c] = {"median": float(np.median(gaps)), "p10": float(np.percentile(gaps, 10)),
                                    "p90": float(np.percentile(gaps, 90)), "n_changes": int(len(ch))}
    fit = fit_refresh(T["t"], v)
    if fit:
        out["update_interval_ms"][c].update({"fit": fit["fit_s"] * 1000, "fit_coherence": fit["coherence"],
                                             "fit_resid_ms_sd": fit["resid_ms_sd"]})

fs = 200.0
for _, r in E[E.label.str.startswith("start_")].iterrows():
    f = float(r.label.split("_")[1])
    t0 = r.t
    t1 = E[(E.label == f"end_{f}")].t.iloc[0]
    grid = np.arange(t0, t1, 1 / fs)
    # commanded square wave
    on = E[(E.t >= t0) & (E.t <= t1) & E.label.isin(["on", "off"])]
    cmd = np.where(np.searchsorted(on.t.to_numpy(), grid, side="right") > 0,
                   (on.label.to_numpy() == "on")[np.clip(np.searchsorted(on.t.to_numpy(), grid, side="right") - 1, 0, None)], 0).astype(float)
    seg = T[(T.t >= t0) & (T.t <= t1)]
    ph = np.exp(-2j * np.pi * f * (grid - t0))
    ref = abs(np.mean((cmd - cmd.mean()) * ph))
    resp = {}
    for c in chans:
        x = np.interp(grid, seg.t, seg[c])
        resp[c] = float(abs(np.mean((x - x.mean()) * ph)) / ref)  # channel units per unit of commanded duty
    resp["mean_instant_W"] = float(seg.p_instant_mw.mean() / 1000)
    out["response"][str(f)] = resp

base = out["response"]["0.25"]
out["relative_to_0.25Hz"] = {f: {c: out["response"][f][c] / base[c] for c in chans} for f in out["response"]}
json.dump(out, open(pre + "_analysis.json", "w"), indent=1)
print(json.dumps(out["update_interval_ms"], indent=1))
print(pd.DataFrame(out["relative_to_0.25Hz"]).T.round(3))
print(pd.DataFrame(out["response"]).T.round(1))
