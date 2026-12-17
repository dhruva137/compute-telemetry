"""Run the full experiment matrix: 3 shuffled repeats of all conditions, 180 s each, micro=10.
One GPU job at a time, 20 s cooldown between runs. Then run strobe S1/S2."""
import json
import os
import random
import subprocess
import sys
import time

CONDITIONS = [
    "idle",
    "infer_prefill",
    "infer_decode",
    "infer_serving",
    "train_plain",
    "train_sync_k0.0",
    "train_sync_k0.25",
    "train_sync_k0.5",
    "train_sync_k0.75",
    "train_sync_k1.0",
    "filler_cal",
]
REPEATS = 3
DURATION = 180
MICRO = 10
COOLDOWN = 20
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FAIL_LOG = os.path.join(OUT_DIR, "failures.log")

os.makedirs(OUT_DIR, exist_ok=True)


def log_failure(tag, r):
    """Append a failed child run to failures.log -- stdout alone is lost when piped."""
    with open(FAIL_LOG, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} FAILED {tag} rc={r.returncode}\n")
        if r.stderr:
            fh.write(r.stderr[-2000:].rstrip() + "\n")

runs = []
for rep in range(REPEATS):
    order = list(CONDITIONS)
    random.seed(rep * 42 + 7)
    random.shuffle(order)
    for cond in order:
        runs.append((cond, rep))

print(f"=== MATRIX: {len(runs)} runs, {DURATION}s each, micro={MICRO}, cooldown={COOLDOWN}s ===")
print(f"Estimated wall time: {len(runs) * (DURATION + COOLDOWN) / 3600:.1f} h")

for i, (cond, rep) in enumerate(runs):
    prefix = os.path.join(OUT_DIR, f"main_{cond}_r{rep}")
    tag = f"[{i+1}/{len(runs)}] {cond} rep{rep}"
    if os.path.exists(prefix + "_meta.json"):
        print(f"SKIP {tag} (already done)")
        continue
    print(f"START {tag} @ {time.strftime('%H:%M:%S')}")
    t0 = time.time()
    cmd = [
        sys.executable, os.path.join(SCRIPT_DIR, "run_condition.py"),
        cond, prefix, str(DURATION),
        "--micro", str(MICRO), "--seed", str(rep),
    ]
    r = subprocess.run(cmd, cwd=SCRIPT_DIR, capture_output=True, text=True)
    elapsed = time.time() - t0
    print(f"  DONE {tag} in {elapsed:.0f}s | {r.stdout.strip()}")
    if r.returncode != 0:
        print(f"  ERROR: {r.stderr[-500:]}")
        log_failure(f"{cond} r{rep}", r)
    print(f"  Cooling down {COOLDOWN}s...")
    time.sleep(COOLDOWN)

print("\n=== STROBE S1 ===")
s1_prefix = os.path.join(OUT_DIR, "strobe_s1")
if not os.path.exists(s1_prefix + "_meta.json"):
    r = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "strobe.py"), "s1", s1_prefix],
                       cwd=SCRIPT_DIR, capture_output=True, text=True)
    print(f"  S1: {r.stdout.strip()}")
    if r.returncode != 0:
        print(f"  ERROR: {r.stderr[-500:]}")
        log_failure("strobe_s1", r)
    time.sleep(COOLDOWN)
else:
    print("  SKIP (already done)")

print("\n=== STROBE S2 plain ===")
s2p_prefix = os.path.join(OUT_DIR, "strobe_s2_plain")
if not os.path.exists(s2p_prefix + "_meta.json"):
    r = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "strobe.py"), "s2_plain", s2p_prefix, "180"],
                       cwd=SCRIPT_DIR, capture_output=True, text=True)
    print(f"  S2 plain: {r.stdout.strip()}")
    if r.returncode != 0:
        print(f"  ERROR: {r.stderr[-500:]}")
        log_failure("strobe_s2_plain", r)
    time.sleep(COOLDOWN)
else:
    print("  SKIP (already done)")

print("\n=== STROBE S2 strobe ===")
s2s_prefix = os.path.join(OUT_DIR, "strobe_s2_strobe")
if not os.path.exists(s2s_prefix + "_meta.json"):
    r = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "strobe.py"), "s2_strobe", s2s_prefix, "180"],
                       cwd=SCRIPT_DIR, capture_output=True, text=True)
    print(f"  S2 strobe: {r.stdout.strip()}")
    if r.returncode != 0:
        print(f"  ERROR: {r.stderr[-500:]}")
        log_failure("strobe_s2_strobe", r)
else:
    print("  SKIP (already done)")

print(f"\n=== ALL DONE @ {time.strftime('%H:%M:%S')} ===")
missing = [f"main_{c}_r{rep}" for rep in range(REPEATS) for c in CONDITIONS
           if not os.path.exists(os.path.join(OUT_DIR, f"main_{c}_r{rep}_meta.json"))]
missing += [n for n in ("strobe_s1", "strobe_s2_plain", "strobe_s2_strobe")
            if not os.path.exists(os.path.join(OUT_DIR, f"{n}_meta.json"))]
if missing:
    msg = f"WARNING: {len(missing)} planned run(s) left no output: {', '.join(missing)}"
    print(msg)
    with open(FAIL_LOG, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
