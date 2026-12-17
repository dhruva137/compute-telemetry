"""Instrument probe (H1): drive a square-wave matmul load at several frequencies and record all NVML power channels.
Usage: python probe_bandwidth.py <out_prefix>"""
import json
import sys
import time

import torch

from telemetry import Sampler

out = sys.argv[1]
freqs = [0.25, 0.5, 1.0, 2.0, 4.0]
seg = 20.0
dev = "cuda"
a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
for _ in range(5):
    a @ b
torch.cuda.synchronize()

s = Sampler().start()
time.sleep(5)
s.mark("idle_end")
for f in freqs:
    half = 0.5 / f
    s.mark(f"start_{f}")
    t_end = time.perf_counter() + seg
    while time.perf_counter() < t_end:
        t_on = time.perf_counter() + half
        s.mark("on")
        while time.perf_counter() < t_on:
            a @ b
            torch.cuda.synchronize()
        s.mark("off")
        time.sleep(half)
    s.mark(f"end_{f}")
    time.sleep(3)
s.stop()
s.save(out)
n, dur = len(s.rows), s.rows[-1][0] - s.rows[0][0]
json.dump({"freqs": freqs, "seg_s": seg, "n_samples": n, "duration_s": dur, "rate_hz": n / dur},
          open(out + "_meta.json", "w"), indent=1)
print(f"samples={n} rate={n / dur:.1f} Hz")
