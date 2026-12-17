"""Estimate a counter's refresh period from the times its value changes.

The obvious estimate, the median gap between value changes, is biased on real traces: a refresh
that repeats the previous value is missed (gap doubles), and on some drivers one refresh shows up
as two changes a fraction of a millisecond apart (gap near zero). On the RTX 5050 probe both happen.

fit_refresh merges changes closer than min_frac of a first guess, then picks the period T that makes
the change times most phase-coherent, |mean(exp(2 pi i t / T))|. Missing changes do not move that
statistic and a few stray ones barely do. kaggle/duty_sweep/duty_sweep.py carries a copy of this
function because Kaggle downloads that script as a single file.
"""
import numpy as np


def fit_refresh(t, v, min_frac=0.2):
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    ct = t[np.nonzero(np.diff(v) != 0)[0] + 1]
    if len(ct) < 10:
        return None
    guess = float(np.median(np.diff(ct)))
    keep = np.concatenate([[True], np.diff(ct) > min_frac * guess])
    ct = ct[keep]
    gaps = np.diff(ct)
    guess = float(np.median(gaps[(gaps > 0.5 * guess) & (gaps < 1.5 * guess)]))
    span = ct[-1] - ct[0]

    def coherence(T):
        return float(np.abs(np.exp(2j * np.pi * ct / T).mean()))

    # Coarse-to-fine: the coherence peak has width ~ T^2 / span, so search a +-20% band using the
    # first stretch of changes (short span, wide peak, few grid points), then narrow the band and
    # lengthen the span by 8x per stage until it covers the whole trace. Keeps the cost near
    # linear in the number of changes even for fast channels over long traces.
    lo, hi = 0.8 * guess, 1.2 * guess
    sub = min(span, 50 * 1.2 * guess)
    while True:
        cts = ct[ct <= ct[0] + sub]
        step = 0.05 * guess ** 2 / max(cts[-1] - cts[0], guess)
        grid = np.arange(lo, hi, step)
        R = np.abs(np.exp(2j * np.pi * cts[None, :] / grid[:, None]).mean(axis=1)) if len(grid) * len(cts) < 2e7 \
            else np.array([float(np.abs(np.exp(2j * np.pi * cts / T).mean())) for T in grid])
        T0 = float(grid[np.argmax(R)])
        if sub >= span:
            break
        lo, hi = T0 - 4 * step, T0 + 4 * step
        sub = min(span, sub * 8)
    fine = np.linspace(T0 - step, T0 + step, 201)
    Rf = np.array([coherence(T) for T in fine])
    T = float(fine[np.argmax(Rf)])
    phase = np.angle(np.exp(2j * np.pi * ct / T).mean())
    resid = ((ct / T - phase / (2 * np.pi) + 0.5) % 1 - 0.5) * T
    return {"median_gap_s": guess, "fit_s": T, "coherence": float(Rf.max()),
            "n_changes": int(len(ct)), "resid_ms_sd": float(np.std(resid) * 1e3)}


if __name__ == "__main__":  # self-test on synthetic changes with gaps and duplicates
    rng = np.random.default_rng(0)
    for T in (0.1, 1 / 6, 0.5, 1.0):
        k = np.arange(0, int(120 / T))
        k = k[rng.random(len(k)) > 0.3]                      # 30% of refreshes repeat the value
        t = 0.123 + k * T + rng.normal(0, 0.002, len(k))
        t = np.sort(np.concatenate([t, t[::7] + 3e-4]))        # some refreshes appear twice
        v = np.arange(len(t)) % 2
        r = fit_refresh(t, v)
        assert abs(r["fit_s"] - T) < 1e-4, (T, r)
        print(f"T={T:.5f}  fit={r['fit_s']:.5f}  coherence={r['coherence']:.3f}")
    print("ok")
