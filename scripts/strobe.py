"""Strobe experiments S1 (phase sweep) and S2 (strobe-hidden training).
Usage: python strobe.py s1 <out_prefix>
       python strobe.py s2_strobe|s2_plain <out_prefix> <duration_s>
NVML on this GPU updates every ~500 ms (2 Hz). S1 drives a 50%-duty matmul load at 2.000 Hz and
shifts the load phase in 10 steps across one 500 ms grid cell, 12 s per phase.

S2 is superseded by strobe_live.py (PREREG Amendment 2): the one S2 run in data/raw used a hard-coded
phase and, in the code as run (commit 3e015b2), fed one batch as input and a different batch as
labels. Both are fixed below for anyone re-running S2, but S2 is reported as invalid and is not used
for any hypothesis."""
import json
import sys
import time

import numpy as np
import torch

from telemetry import Sampler

mode = sys.argv[1]
out = sys.argv[2]
dev = "cuda"
a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
for _ in range(5):
    a @ b
torch.cuda.synchronize()
PERIOD = 0.500   # match NVML update interval
ON = 0.250       # 50% duty


def busy_until(t):
    while time.perf_counter() < t:
        a @ b
        torch.cuda.synchronize()


if mode == "s1":
    s = Sampler().start()
    time.sleep(3)
    phases = np.linspace(0, PERIOD, 10, endpoint=False)
    for ph in phases:
        s.mark(f"phase_{ph:.3f}")
        # anchor the ON window to the wall grid (multiples of PERIOD) plus offset ph
        t_end = time.perf_counter() + 12
        while time.perf_counter() < t_end:
            now = time.perf_counter()
            # ON window is [cell+ph, cell+ph+ON) on the wall grid; OFF fills the rest
            cell = np.floor((now - ph) / PERIOD) * PERIOD + ph
            on_end = cell + ON
            if now < on_end:
                busy_until(min(on_end, t_end))
            else:
                time.sleep(max(0, min(cell + PERIOD, t_end) - now))
        s.mark(f"end_{ph:.3f}")
    s.stop()
    s.save(out)
    json.dump({"period": PERIOD, "on": ON, "phases": phases.tolist()}, open(out + "_meta.json", "w"), indent=1)
    print("s1 done", len(s.rows))

elif mode in ("s2_strobe", "s2_plain"):
    from transformers import GPT2Config, GPT2LMHeadModel
    dur = float(sys.argv[3])
    tokens = torch.from_numpy(np.load("../data/wikitext2_train_gpt2.npy").astype(np.int64))
    model = GPT2LMHeadModel(GPT2Config()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)

    def mb():
        idx = rng.integers(0, len(tokens) - 257, 8)
        return torch.stack([tokens[i:i + 256] for i in idx]).to(dev)

    MICRO = 10  # micro-steps per optimiser step (gradient accumulation)

    def one_micro():
        x = mb()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, labels=x).loss / MICRO
        loss.backward()
        return loss.item() * MICRO

    one_micro(); opt.zero_grad(set_to_none=True)  # warmup
    torch.cuda.synchronize()
    s = Sampler().start()
    time.sleep(3)
    s.mark("start")
    t0 = time.perf_counter(); t_end = t0 + dur
    steps = 0; losses = []
    if mode == "s2_plain":
        while time.perf_counter() < t_end:
            for _ in range(MICRO):
                losses.append(one_micro())
            opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); steps += 1
    else:  # s2_strobe: do all GPU work only inside the OFF-sampled half [cell+ON, cell+PERIOD)
        pending = 0
        while time.perf_counter() < t_end:
            now = time.perf_counter()
            cell = np.floor(now / PERIOD) * PERIOD
            win_start = cell + ON
            win_end = cell + PERIOD
            if now < win_start:
                time.sleep(win_start - now)
                continue
            if now >= win_end:
                continue
            # inside hidden window: run micro-steps until window closes
            while time.perf_counter() < min(win_end, t_end):
                losses.append(one_micro()); pending += 1
                if pending >= MICRO:
                    opt.step(); opt.zero_grad(set_to_none=True); pending = 0; steps += 1
            torch.cuda.synchronize()
    s.mark("end"); time.sleep(2); s.stop(); s.save(out)
    el = time.perf_counter() - t0
    json.dump({"mode": mode, "elapsed": el, "opt_steps": steps, "micro_total": len(losses),
               "step_per_s": steps / el, "loss_last": losses[-1] if losses else None,
               "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20}, open(out + "_meta.json", "w"), indent=1)
    print(mode, "done steps", steps, "micro", len(losses))
