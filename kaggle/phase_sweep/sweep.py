"""NVML timing sweep (PREREG Amendment 3). Self-contained; runs each visible GPU in turn."""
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

nv.nvmlInit()
CHANNELS = ["p_default_mw", "p_instant_mw", "p_average_mw", "util_gpu", "clk_sm", "energy_mj"]


def safe(f):
    try:
        return f()
    except Exception:
        return float("nan")


def field(h, fid):
    v = nv.nvmlDeviceGetFieldValues(h, [fid])[0]
    return v.value.uiVal if v.nvmlReturn == 0 else float("nan")


class Sampler:
    def __init__(self, h):
        self.h, self.rows, self.stop_flag = h, [], threading.Event()
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def loop(self):
        h = self.h
        while not self.stop_flag.is_set():
            self.rows.append([
                time.perf_counter(),
                safe(lambda: nv.nvmlDeviceGetPowerUsage(h)),
                safe(lambda: field(h, nv.NVML_FI_DEV_POWER_INSTANT)),
                safe(lambda: field(h, nv.NVML_FI_DEV_POWER_AVERAGE)),
                safe(lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu),
                safe(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                safe(lambda: nv.nvmlDeviceGetTotalEnergyConsumption(h)),
            ])
            time.sleep(0.005)

    def since(self, t0, t1):
        return np.array([r for r in list(self.rows) if t0 <= r[0] < t1], dtype=float)

    def close(self):
        self.stop_flag.set()
        self.th.join()


def drive(a, b, period, offset, seconds):
    end = time.perf_counter() + seconds
    on = period / 2
    while time.perf_counter() < end:
        now = time.perf_counter()
        start = np.floor((now - offset) / period) * period + offset
        if now < start + on:
            while time.perf_counter() < min(start + on, end) - 0.002:
                a @ b
                torch.cuda.synchronize()
            while time.perf_counter() < start + on:
                pass
        else:
            time.sleep(max(0.0, min(start + period, end) - time.perf_counter()))


def refresh_interval(rows, col):
    v, t = rows[:, col], rows[:, 0]
    idx = np.nonzero(np.diff(v) != 0)[0] + 1
    return float(np.median(np.diff(t[idx]))) if len(idx) > 3 else None


summary = {"torch": torch.__version__, "driver": str(nv.nvmlSystemGetDriverVersion()), "gpus": []}
for g in range(torch.cuda.device_count()):
    h = nv.nvmlDeviceGetHandleByIndex(g)
    dev = f"cuda:{g}"
    torch.cuda.set_device(g)
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    info = {"index": g, "name": str(nv.nvmlDeviceGetName(h)), "periods": {}}
    s = Sampler(h)
    t0 = time.perf_counter()
    time.sleep(20)
    idle = s.since(t0 + 5, time.perf_counter())
    info["idle"] = {c: float(np.nanmean(idle[:, i + 1])) for i, c in enumerate(CHANNELS[:5])}
    t0 = time.perf_counter()
    drive(a, b, 1.37, 0.0, 40)  # period unrelated to the sampling clocks, to expose refresh steps
    probe = s.since(t0, time.perf_counter())
    info["refresh_s"] = {c: refresh_interval(probe, i + 1) for i, c in enumerate(CHANNELS)}
    periods = [0.1, 0.2, 0.5, 1.0]
    p = info["refresh_s"].get("p_default_mw")
    if p and all(abs(p - q) > 0.1 * q for q in periods):
        periods.append(round(p, 3))
    for period in periods:
        res = []
        for k in range(10):
            off = k * period / 10
            t0 = time.perf_counter()
            drive(a, b, period, off, 10)
            r = s.since(t0 + 2, time.perf_counter())
            row = {"offset": off}
            for i, c in enumerate(CHANNELS[:5]):
                row[c] = float(np.nanmean(r[:, i + 1]))
            row["power_from_energy_mw"] = float((r[-1, 6] - r[0, 6]) / (r[-1, 0] - r[0, 0]))
            res.append(row)
            print(g, period, round(off, 3), {k2: round(v, 1) for k2, v in row.items()}, flush=True)
        info["periods"][str(period)] = res
    s.close()
    with open(f"samples_gpu{g}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + CHANNELS)
        w.writerows(s.rows)
    summary["gpus"].append(info)
    json.dump(summary, open("sweep_summary.json", "w"), indent=1)
    del a, b
    torch.cuda.empty_cache()
print("DONE")
