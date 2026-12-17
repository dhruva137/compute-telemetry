"""Per-reading estimate of a counter's look window w and lag L (post hoc).

Model (paper Sec. 6): a counter refreshes on a grid t_k = t* + kT and publishes
    reading_k = a + b * busy_fraction([t_k - L - w, t_k - L]).
Coverage is rho = min(1, w / T). A gap-free counter has w >= T.

The phase-mean fit in model_sampling.py uses ten numbers per sweep. This estimator uses every
published reading, with the busy schedule known exactly from the drive code: the GPU is busy when
((t - offset) mod P) < d * P inside a run. Phase drift between the drive period P and the counter
period T does not bias it; drift only spreads the readings across more phases, which helps.

Used for the laptop S1 sweep (data/sample) and the T4 duty sweep (data/kaggle_t4) alike, so the two
coverages come from the same estimator.
"""
import numpy as np

from refresh import fit_refresh


def busy_integral(t, P, d, off):
    """Busy seconds in [off, t] (can be negative) for a load busy (t-off) mod P < d*P."""
    u = np.asarray(t, float) - off
    n = np.floor(u / P)
    return n * d * P + np.minimum(u - n * P, d * P)


def busy_fraction(x, y, P, d, off):
    return (busy_integral(y, P, d, off) - busy_integral(x, P, d, off)) / (y - x)


def refresh_grid(t, v, T=None):
    """Refresh period T and the time of one refresh, from the value-change times.

    With T given (e.g. the period fitted on the device during the run), only the phase is
    estimated; the result still reports how coherent the changes are at that period.
    """
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(v)
    tt, vv = t[ok], v[ok]
    ct = tt[np.nonzero(np.diff(vv) != 0)[0] + 1]
    if T is None:
        fit = fit_refresh(t, v)
        if fit is None:
            return None
        T = fit["fit_s"]
    else:
        if len(ct) < 10:
            return None
        fit = {"fit_s": float(T), "given": True, "n_changes": int(len(ct))}
    z = np.exp(2j * np.pi * ct / T).mean()
    fit["coherence_at_T"] = float(abs(z))
    fit["t_star"] = float(T * np.angle(z) / (2 * np.pi))
    return fit


def readings(t, v, T, t_star, lo, hi):
    """One published value per refresh in [lo, hi]: the first sample after each refresh."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    k0, k1 = int(np.ceil((lo - t_star) / T)), int(np.floor((hi - t_star) / T))
    tk = t_star + T * np.arange(k0, k1 + 1)
    i = np.searchsorted(t, tk + 0.002)
    ok = i < len(t)
    i, tk = i[ok], tk[ok]
    ok = (t[i] < tk + 0.5 * T) & np.isfinite(v[i])
    return tk[ok], v[i][ok]


def _schedule(tk, runs):
    P = np.full_like(tk, np.nan); D = np.full_like(tk, np.nan); O = np.full_like(tk, np.nan)
    for (t0, t1, p, d, off) in runs:
        m = (tk >= t0) & (tk <= t1)
        P[m], D[m], O[m] = p, d, off
    assert np.isfinite(P).all(), "every reading must lie in a run"
    return P, D, O


def _ab(f, val, b_max):
    """Least squares val ~ a + b f with 0 <= b <= b_max.

    The bound matters: with a 50% duty, 'idle fraction' over a window equals 'busy fraction' over the
    window shifted half a period, so an unconstrained fit can pick b < 0; and a long window with a
    huge b can mimic a short one. b is a gain (util per unit busy, or watts per unit busy), so it is
    positive and no larger than the spread of the readings allows.
    """
    fv = f - f.mean()
    den = float(fv @ fv)
    b = float(fv @ (val - val.mean()) / den) if den > 1e-12 else 0.0
    b = min(max(b, 0.0), b_max)
    return float(val.mean() - b * f.mean()), b


def fit_window(tk, val, runs, T, w_grid=None, L_grid=None):
    """Grid search over (w, L) with a, b by least squares at each point.

    runs: list of (t0, t1, P, d, off); every tk must lie in exactly one run, with its longest
    window inside it (the caller guarantees this by dropping the start of each run).
    """
    w_grid = np.linspace(T / 40, 2 * T, 80) if w_grid is None else w_grid
    L_grid = np.linspace(-0.5 * T, T, 61) if L_grid is None else L_grid
    tk, val = np.asarray(tk, float), np.asarray(val, float)
    P, D, O = _schedule(tk, runs)
    b_max = 1.5 * float(np.subtract(*np.percentile(val, [99, 1])))
    best = None
    for L in L_grid:
        for w in w_grid:
            f = busy_fraction(tk - L - w, tk - L, P, D, O)
            coef = _ab(f, val, b_max)
            rmse = float(np.sqrt(np.mean((coef[0] + coef[1] * f - val) ** 2)))
            if best is None or rmse < best["rmse"]:
                best = {"w_s": float(w), "lag_s": float(L), "a": float(coef[0]), "b": float(coef[1]),
                        "rmse": rmse}
    sd = float(np.std(val))
    best.update({"T_s": float(T), "rho": float(min(1.0, best["w_s"] / T)), "n_readings": int(len(tk)),
                 "r2": float(1 - best["rmse"] ** 2 / sd ** 2) if sd > 0 else float("nan")})
    return best


def profile_w(tk, val, runs, T, best, w_grid):
    """RMSE as a function of w at the best lag (for the figure)."""
    P, D, O = _schedule(tk, runs)
    b_max = 1.5 * float(np.subtract(*np.percentile(val, [99, 1])))
    out = []
    for w in w_grid:
        f = busy_fraction(tk - best["lag_s"] - w, tk - best["lag_s"], P, D, O)
        a, b = _ab(f, val, b_max)
        out.append(float(np.sqrt(np.mean((a + b * f - val) ** 2))))
    return out


if __name__ == "__main__":  # self-test: synthetic counter with known w and lag
    rng = np.random.default_rng(1)
    for T, w, L in ((0.5, 0.1, 0.03), (0.2, 0.2, 0.01), (0.1, 0.025, 0.0)):
        runs, tk_all, v_all = [], [], []
        t = 100.0
        for d in (0.25, 0.5, 0.75):
            for k in range(10):
                off = k * T / 10 + 0.37
                P = T * (1 + 3e-4)  # small drive/counter mismatch, as on real hardware
                runs.append((t, t + 8, P, d, off))
                tk = np.arange(np.ceil((t + 2) / T), np.floor((t + 8) / T)) * T
                f = busy_fraction(tk - L - w, tk - L, P, d, off)
                tk_all.append(tk); v_all.append(100 * f + rng.normal(0, 1, len(f)))
                t += 8.5
        tk, v = np.concatenate(tk_all), np.concatenate(v_all)
        r = fit_window(tk, v, runs, T)
        assert abs(r["rho"] - min(1, w / T)) < 0.05, (T, w, L, r)
        if w < 0.9 * T:  # a window of a whole period reads the same at every phase, so L is not identified
            assert abs(r["w_s"] - w) < T / 30 and abs(r["lag_s"] - L) < T / 30, (T, w, L, r)
        print(f"T={T} w={w} L={L} -> w={r['w_s']:.4f} L={r['lag_s']:.4f} rho={r['rho']:.3f}")
    print("ok")
