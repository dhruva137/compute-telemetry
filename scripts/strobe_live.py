"""Calibrated strobe experiment (PREREG Amendment 2).
Usage: python strobe_live.py strobe|plain <out_prefix> [duration_s]"""
import json
import sys
import time

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from telemetry import FIELDS, Sampler

mode, out = sys.argv[1], sys.argv[2]
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
PERIOD, ON, BS, SEQ, MICRO = 0.500, 0.200, 4, 256, 20
torch.manual_seed(0)
rng = np.random.default_rng(0)
dev = "cuda"
tokens = torch.from_numpy(np.load("../data/wikitext2_train_gpt2.npy").astype(np.int64))
model = GPT2LMHeadModel(GPT2Config()).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
b = torch.randn(2048, 2048, device=dev, dtype=torch.float16)


def micro():
    idx = rng.integers(0, len(tokens) - SEQ - 1, BS)
    x = torch.stack([tokens[i:i + SEQ] for i in idx]).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, labels=x).loss / MICRO
    loss.backward()
    v = loss.item()
    torch.cuda.synchronize()
    return v


def optstep():
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()


def timed(f):
    t = time.perf_counter()
    f()
    return time.perf_counter() - t


for _ in range(3):
    micro()
optstep()
durs_m = [timed(micro) for _ in range(10)]
durs_o = []
for _ in range(4):
    micro()
    durs_o.append(timed(optstep))
est_m, est_o = float(np.quantile(durs_m, 0.9)), float(np.quantile(durs_o, 0.9))
for _ in range(5):
    a @ b
torch.cuda.synchronize()

s = Sampler().start()
s.mark("idle_start")
time.sleep(20)
s.mark("idle_end")


def next_window(offset, now):
    """Start and end of the current or next on-window."""
    start = np.floor((now - offset) / PERIOD) * PERIOD + offset
    if now >= start + ON:
        start += PERIOD
    return start, start + ON


def wait_until(t):
    d = t - time.perf_counter()
    if d > 0.002:
        time.sleep(d - 0.002)
    while time.perf_counter() < t:
        pass


calib, offset = [], None
if mode == "strobe":
    i_util, i_inst, i_t = FIELDS.index("util_gpu"), FIELDS.index("p_instant_mw"), FIELDS.index("t")
    for off in np.arange(20) * (PERIOD / 20):
        t0 = time.perf_counter()
        s.mark(f"cal_{off:.3f}")
        while time.perf_counter() < t0 + 3.0:
            w0, w1 = next_window(off, time.perf_counter())
            wait_until(w0)
            while time.perf_counter() < w1 - 0.004:
                a @ b
                torch.cuda.synchronize()
            wait_until(w1)
        rows = [r for r in list(s.rows) if r[i_t] >= t0 + 1.0]
        calib.append({"offset": float(off), "util": float(np.mean([r[i_util] for r in rows])),
                      "inst_W": float(np.mean([r[i_inst] for r in rows]) / 1000)})
    u = np.array([c["util"] for c in calib])
    p = np.array([c["inst_W"] for c in calib])
    smooth = lambda v: (v + np.roll(v, 1) + np.roll(v, -1)) / 3
    offset = calib[int(np.argmin(smooth(u) + 1e-3 * smooth(p)))]["offset"]
    print("chosen offset", offset, "est micro", round(est_m, 3), "est opt", round(est_o, 3))

s.mark("start")
t0 = time.perf_counter()
t_end = t0 + DUR
steps, pending, losses, overruns = 0, 0, [], 0
while time.perf_counter() < t_end:
    if mode == "plain":
        if pending < MICRO:
            losses.append(micro())
            pending += 1
        else:
            optstep()
            pending = 0
            steps += 1
        continue
    now = time.perf_counter()
    w0, w1 = next_window(offset, now)
    if now < w0:
        wait_until(w0)
    need = est_m if pending < MICRO else est_o
    # a unit longer than the window still has to run: start it at the window opening
    if time.perf_counter() + min(need, ON - 0.005) > w1:
        wait_until(w1)
        continue
    if pending < MICRO:
        losses.append(micro())
        pending += 1
    else:
        optstep()
        pending = 0
        steps += 1
    if time.perf_counter() > w1 + 0.010:
        overruns += 1
elapsed = time.perf_counter() - t0
s.mark("end")
time.sleep(2)
s.stop()
s.save(out)
meta = {"mode": mode, "elapsed": elapsed, "opt_steps": steps, "micro_total": len(losses),
        "micro_per_s": len(losses) / elapsed, "est_micro_s": est_m, "est_opt_s": est_o, "offset": offset,
        "overruns": overruns, "calib": calib, "loss_last": losses[-1] * MICRO if losses else None,
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20}
json.dump(meta, open(out + "_meta.json", "w"), indent=1)
print(mode, "micro/s", round(meta["micro_per_s"], 2), "overruns", overruns, "est", round(est_m, 3), round(est_o, 3))
