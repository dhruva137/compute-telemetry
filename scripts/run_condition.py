"""Run one workload condition for a fixed duration with NVML telemetry.

Usage: python run_condition.py <condition> <out_prefix> <duration_s> [--micro M] [--filler_ratio R]

Conditions
  idle                  nothing on the GPU (model loaded)
  infer_prefill         batched forward passes, bs 16 x 256 tokens, no grad
  infer_decode          generate(), bs 8, 64-token prompt, 128 new tokens, back to back
  infer_serving         Poisson arrivals (1.5 req/s), each request bs 1, 64-token prompt, 32 new tokens
  train_plain           AdamW training, M micro-batches (bs 8 x 256) per optimizer step, no comm phase
  train_sync_k{K}       as train_plain, then an emulated communication phase of 0.3 x compute time
                        (params copied to pinned host memory, then wait). During the comm phase a filler
                        (4096^2 fp16 matmuls in short bursts) runs at duty = K * filler_ratio, so that the
                        comm-phase power is pulled toward idle + K * (compute power - idle).
  filler_cal            continuous filler only (to calibrate filler_ratio)
"""
import argparse
import json
import random
import sys
import time
import traceback

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from telemetry import Sampler

ap = argparse.ArgumentParser()
ap.add_argument("condition")
ap.add_argument("out")
ap.add_argument("duration", type=float)
ap.add_argument("--micro", type=int, default=16)
ap.add_argument("--filler_ratio", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


def _persist_uncaught(exc_type, exc, tb):
    """Persist any uncaught failure to <out>_error.log: stderr may be piped away and lost
    (that is how the infer_prefill r1 failure went undiagnosed -- see RUNLOG.md)."""
    try:
        with open(a.out + "_error.log", "w") as fh:
            fh.write("".join(traceback.format_exception(exc_type, exc, tb)))
    except Exception:
        pass  # never let the hook itself hide the original failure
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _persist_uncaught

torch.manual_seed(a.seed)
random.seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"
SEQ, BS = 256, 8
tokens = torch.from_numpy(np.load("../data/wikitext2_train_gpt2.npy").astype(np.int64))
model = GPT2LMHeadModel(GPT2Config()).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
host_buf = [torch.empty_like(p, device="cpu").pin_memory() for p in model.parameters()]
fa = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
fb = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
rng = np.random.default_rng(a.seed)


def batch(bs):
    idx = rng.integers(0, len(tokens) - SEQ - 1, bs)
    return torch.stack([tokens[i:i + SEQ] for i in idx]).to(dev, non_blocking=True)


def micro_step():
    x = batch(BS)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, labels=x).loss / a.micro
    loss.backward()
    return loss.item() * a.micro


def compute_phase():
    model.train()
    losses = [micro_step() for _ in range(a.micro)]
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return float(np.mean(losses))


def filler_for(seconds, duty):
    """Run 4096^2 fp16 matmul bursts with the given duty cycle (period 20 ms) for `seconds`."""
    t_end = time.perf_counter() + seconds
    if duty <= 0:
        time.sleep(max(0.0, seconds))
        return
    period = 0.02
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        on_until = t0 + duty * period
        while time.perf_counter() < on_until:
            fa @ fb
            torch.cuda.synchronize()
        rest = t0 + period - time.perf_counter()
        if rest > 0 and duty < 1:
            time.sleep(min(rest, max(0.0, t_end - time.perf_counter())))


@torch.no_grad()
def generate(bs, new):
    model.eval()
    x = batch(bs)[:, :64]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model.generate(x, max_new_tokens=new, min_new_tokens=new, do_sample=False, pad_token_id=0)
    torch.cuda.synchronize()


# warm-up (not recorded)
if a.condition.startswith("train"):
    compute_phase()
elif a.condition.startswith("infer"):
    generate(2, 8)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(batch(16))
fa @ fb
torch.cuda.synchronize()

meta = {"condition": a.condition, "duration": a.duration, "micro": a.micro, "filler_ratio": a.filler_ratio,
        "seed": a.seed, "bs": BS, "seq": SEQ, "torch": torch.__version__,
        "started_local": time.strftime("%Y-%m-%d %H:%M:%S")}
s = Sampler().start()
time.sleep(3.0)  # telemetry lead-in
s.mark("start")
t_start = time.perf_counter()
t_end = t_start + a.duration
steps, toks, losses, comp_times, reqs = 0, 0, [], [], 0

if a.condition == "idle":
    time.sleep(a.duration)
elif a.condition == "filler_cal":
    filler_for(a.duration, 1.0)
elif a.condition == "infer_prefill":
    model.eval()
    with torch.no_grad():
        while time.perf_counter() < t_end:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(batch(16))
            torch.cuda.synchronize()
            toks += 16 * SEQ
elif a.condition == "infer_decode":
    while time.perf_counter() < t_end:
        generate(8, 128)
        toks += 8 * 128
elif a.condition == "infer_serving":
    next_arrival = t_start + rng.exponential(1 / 1.5)
    while time.perf_counter() < t_end:
        now = time.perf_counter()
        if now < next_arrival:
            time.sleep(min(next_arrival - now, t_end - now))
            continue
        generate(1, 32)
        reqs += 1
        toks += 32
        next_arrival += rng.exponential(1 / 1.5)
elif a.condition.startswith("train"):
    k = float(a.condition.split("_k")[1]) if "_k" in a.condition else None
    while time.perf_counter() < t_end:
        s.mark("compute")
        c0 = time.perf_counter()
        losses.append(compute_phase())
        tc = time.perf_counter() - c0
        comp_times.append(tc)
        steps += 1
        toks += a.micro * BS * SEQ
        if k is not None:
            s.mark("comm")
            m0 = time.perf_counter()
            for p, hb in zip(model.parameters(), host_buf):
                hb.copy_(p.detach(), non_blocking=True)
            torch.cuda.synchronize()
            filler_for(0.3 * tc - (time.perf_counter() - m0), min(1.0, k * a.filler_ratio))
else:
    raise SystemExit(f"unknown condition {a.condition}")

elapsed = time.perf_counter() - t_start
s.mark("end")
time.sleep(2.0)
s.stop()
s.save(a.out)
meta.update({"elapsed": elapsed, "opt_steps": steps, "tokens": toks, "train_tok_per_s": toks / elapsed if a.condition.startswith("train") else None,
             "tok_per_s": toks / elapsed, "requests": reqs, "mean_compute_s": float(np.mean(comp_times)) if comp_times else None,
             "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
             "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20, "n_samples": len(s.rows)})
json.dump(meta, open(a.out + "_meta.json", "w"), indent=1)
print(json.dumps({k: meta[k] for k in ["condition", "elapsed", "opt_steps", "tok_per_s", "mean_compute_s", "loss_last", "n_samples"]}))
