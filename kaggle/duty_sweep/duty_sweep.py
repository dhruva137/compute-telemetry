"""Post-hoc T4 duty sweep (NOT pre-registered; written after the laptop window model).

Question: on a T4, does a duty-cycled load at the counter's own refresh period read
as idle for some phase exactly when duty <= 1 - rho, where rho = w/T is the fraction
of each refresh period that the utilisation counter actually looks at?

Procedure, per GPU 0 only:
  1. 20 s idle baseline.
  2. 60 s probe at a period (1.37 s) unrelated to the counter clock; the times at which
     each channel's value changes give its refresh period T, fitted by least squares on
     integer refresh indices so the estimate is precise enough to hold phase for ~8 s.
  3. For each duty d in DUTIES and 10 phase offsets, drive a d-duty load at period T for
     8 s and record the mean reading of every channel (first 2 s dropped).
Writes duty_sweep.json and duty_samples.csv. Prints DONE.

Model prediction (laptop fit, rho ~ 0.2): min over offsets of mean utilisation is ~0
for d <= 1 - rho and rises linearly above it; max over offsets reaches ~100% once
d >= rho. The T4's own rho is unknown before this run.
"""
import csv
import json
import subprocess
import sys
import threading
import time

try:
    import pynvml as nv
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nvidia-ml-py"])
    import pynvml as nv
import numpy as np
import torch

DUTIES = [0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_OFFSETS = 10
RUN_S = 8.0
DROP_S = 2.0
CHANNELS = ["p_default_mw", "p_instant_mw", "p_average_mw", "util_gpu", "clk_sm", "energy_mj"]


def safe(f):
    try:
        return f()
    except nv.NVMLError:
        return float("nan")


def field(h, fid):
    v = nv.nvmlDeviceGetFieldValues(h, [fid])[0]
    return float(v.value.uiVal) if v.nvmlReturn == nv.NVML_SUCCESS else float("nan")


class Sampler:
    """Polls NVML in a thread. Each row is stamped with the midpoint of its reads."""

    def __init__(self, h):
        self.h, self.rows, self.stop_flag = h, [], threading.Event()
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def loop(self):
        h = self.h
        while not self.stop_flag.is_set():
            t0 = time.perf_counter()
            vals = [
                safe(lambda: nv.nvmlDeviceGetPowerUsage(h)),
                safe(lambda: field(h, nv.NVML_FI_DEV_POWER_INSTANT)),
                safe(lambda: field(h, nv.NVML_FI_DEV_POWER_AVERAGE)),
                safe(lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu),
                safe(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                safe(lambda: nv.nvmlDeviceGetTotalEnergyConsumption(h)),
            ]
            t1 = time.perf_counter()
            self.rows.append([(t0 + t1) / 2] + vals)
            time.sleep(0.002)

    def since(self, t0, t1):
        return np.array([r for r in list(self.rows) if t0 <= r[0] < t1], dtype=float)

    def close(self):
        self.stop_flag.set()
        self.th.join()


def drive(a, b, period, duty, offset, seconds):
    """Busy for duty*period, idle for the rest, phase fixed to perf_counter + offset."""
    end = time.perf_counter() + seconds
    on = duty * period
    while time.perf_counter() < end:
        now = time.perf_counter()
        start = np.floor((now - offset) / period) * period + offset
        if now < start + on:
            while time.perf_counter() < min(start + on, end) - 0.002:
                a @ b
                torch.cuda.synchronize()
            while time.perf_counter() < min(start + on, end):
                pass
        else:
            time.sleep(max(0.0, min(start + period, end) - time.perf_counter()))


def fit_refresh(rows, col):
    """Refresh period from the times a channel's value changes.

    A refresh that repeats the previous value leaves no change, so gaps can be 2T or 3T.
    Start from a low percentile of the gaps, count how many periods each gap spans, then
    fit change time = T * cumulative index + c by least squares.
    """
    t, v = rows[:, 0], rows[:, col]
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    idx = np.nonzero(np.diff(v) != 0)[0] + 1
    if len(idx) < 10:
        return None
    ct = t[idx]
    gaps = np.diff(ct)
    est = float(np.percentile(gaps, 20))
    for _ in range(3):
        k = np.maximum(1, np.round(gaps / est))
        est = float(gaps.sum() / k.sum())
    n = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(gaps / est)))])
    A = np.vstack([n, np.ones_like(n)]).T
    slope, icpt = np.linalg.lstsq(A, ct, rcond=None)[0]
    resid = ct - (slope * n + icpt)
    return {"first_guess_s": float(np.percentile(gaps, 20)), "fit_s": float(slope),
            "n_changes": int(len(idx)), "resid_ms_sd": float(np.std(resid) * 1e3)}


nv.nvmlInit()
g = 0
h = nv.nvmlDeviceGetHandleByIndex(g)
torch.cuda.set_device(g)
a = torch.randn(4096, 4096, device="cuda:0", dtype=torch.float16)
b = torch.randn(4096, 4096, device="cuda:0", dtype=torch.float16)
for _ in range(20):
    a @ b
torch.cuda.synchronize()
t0 = time.perf_counter()
a @ b
torch.cuda.synchronize()
matmul_ms = (time.perf_counter() - t0) * 1e3

out = {"post_hoc": True, "torch": torch.__version__, "driver": str(nv.nvmlSystemGetDriverVersion()),
       "gpu": str(nv.nvmlDeviceGetName(h)), "matmul_ms": matmul_ms, "duties": DUTIES,
       "n_offsets": N_OFFSETS, "run_s": RUN_S, "drop_s": DROP_S}
s = Sampler(h)
t0 = time.perf_counter()
time.sleep(20)
idle = s.since(t0 + 5, time.perf_counter())
out["idle"] = {c: float(np.nanmean(idle[:, i + 1])) for i, c in enumerate(CHANNELS[:5])}
out["sampler_hz"] = float(len(idle) / (idle[-1, 0] - idle[0, 0]))
t0 = time.perf_counter()
drive(a, b, 1.37, 0.5, 0.0, 60)
probe = s.since(t0, time.perf_counter())
out["refresh"] = {c: fit_refresh(probe, i + 1) for i, c in enumerate(CHANNELS)}
fit = out["refresh"]["util_gpu"]
T = fit["fit_s"] if fit and 0.02 < fit["fit_s"] < 2.0 else 0.5
out["period_s"] = T
out["period_from_fit"] = bool(fit and T == fit["fit_s"])
print("refresh", json.dumps(out["refresh"]), flush=True)
runs = []
for d in DUTIES:
    for k in range(N_OFFSETS):
        off = k * T / N_OFFSETS
        t0 = time.perf_counter()
        drive(a, b, T, d, off, RUN_S)
        t1 = time.perf_counter()
        r = s.since(t0 + DROP_S, t1)
        row = {"duty": d, "offset_s": off, "t0": t0, "t1": t1}
        for i, c in enumerate(CHANNELS[:5]):
            row[c] = float(np.nanmean(r[:, i + 1]))
        e = r[:, 6]
        okk = np.isfinite(e)
        row["power_from_energy_mw"] = float((e[okk][-1] - e[okk][0]) / (r[okk][-1, 0] - r[okk][0, 0]))
        runs.append(row)
        print(d, round(off, 3), round(row["util_gpu"], 1), round(row["p_default_mw"] / 1e3, 1), flush=True)
    out["runs"] = runs
    json.dump(out, open("duty_sweep.json", "w"), indent=1)
s.close()
with open("duty_samples.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t"] + CHANNELS)
    w.writerows(s.rows)
json.dump(out, open("duty_sweep.json", "w"), indent=1)
print("DONE")
