"""Sanity checks for the simulator and the two oracles.

Run from the repo root:  python scripts/check_oracles.py
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stpsim import (  # noqa: E402
    IDEConfig,
    IDEModel,
    KalmanOracle,
    OwnPastOracle,
    conditional_linear_predictor,
    cross_cov,
    make_windows,
)

HORIZONS = [1, 6, 12, 24]
results = []


def report(name, ok, detail):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}")


def check_model_basics(cfg, rng):
    m = IDEModel.build(cfg, rng)
    rho = m.spectral_radius()
    ok = abs(rho - cfg.persistence) < 1e-8
    report(
        "0. spectral radius of M equals persistence",
        ok,
        f"rho(M) = {rho:.10f}, persistence = {cfg.persistence}; Matern Q min/max eigenvalue ratio = {m.q_min_eig_ratio:.2e}",
    )


def check_all_le_own(base, L):
    cfgs = {
        "base": base,
        "no wind": replace(base, v=(0.0, 0.0)),
        "fast wind": replace(base, v=(0.15, 0.05)),
        "high noise": replace(base, obs_var=1.0),
        "long range": replace(base, eta_range=0.3),
    }
    worst = -np.inf
    lines = []
    for name, cfg in cfgs.items():
        m = IDEModel.build(cfg, np.random.default_rng(1))
        R_all = KalmanOracle(m, L, HORIZONS).theory_mse
        R_own = OwnPastOracle(m, L, HORIZONS).theory_mse
        G = R_own - R_all
        worst = max(worst, (-G / R_own).max())
        lines.append(f"{name:>10}: mean G by h = " + ", ".join(f"{g:.3f}" for g in G.mean(0)))
    report(
        "1. R_all <= R_own for every station and horizon (theory)",
        worst < 1e-9,
        f"largest relative violation = {worst:.2e}\n       " + "\n       ".join(lines),
    )


def check_empirical_vs_theory(cfg, L, T, stride):
    rng = np.random.default_rng(7)
    m = IDEModel.build(cfg, rng)
    t0 = time.time()
    kal = KalmanOracle(m, L, HORIZONS)
    own = OwnPastOracle(m, L, HORIZONS)
    t_build = time.time() - t0
    Z = m.simulate(T, rng)["Z"]
    ctx, tgt, origins = make_windows(Z, L, HORIZONS, stride)  # tgt (W, H, n)
    t0 = time.time()
    f_all = kal.forecast(ctx)                                  # (W, n, H)
    f_own = own.forecast(ctx)
    t_fc = time.time() - t0
    t0 = time.time()
    f_run = kal.forecast_running(Z, origins)
    t_run = time.time() - t0
    d_run = np.abs(f_run - f_all).max() / np.abs(f_all).max()
    report(
        "2b. running Kalman pass equals windowed filter (fast path used in sweeps)",
        d_run < 1e-6,
        f"max relative difference = {d_run:.1e}; windowed {t_fc:.1f}s vs running {t_run:.1f}s",
    )
    y = tgt.transpose(0, 2, 1)                                 # (W, n, H)
    e_all = ((f_all - y) ** 2).mean(axis=(0, 1))
    e_own = ((f_own - y) ** 2).mean(axis=(0, 1))
    th_all = kal.theory_mse.mean(0)
    th_own = own.theory_mse.mean(0)
    r_all, r_own = e_all / th_all, e_own / th_own
    G_emp, G_th = e_own - e_all, th_own - th_all
    ok = np.all(np.abs(r_all - 1) < 0.1) and np.all(np.abs(r_own - 1) < 0.1)
    detail = (
        f"W = {len(ctx)} windows, L = {L}, N = {m.N} grid cells, n = {m.n} stations; "
        f"Kalman gains converged at step {kal.converged_at}; build {t_build:.1f}s, forecast {t_fc:.1f}s\n"
        + "       h      : " + "  ".join(f"{h:>7}" for h in HORIZONS) + "\n"
        + "       emp/th all: " + "  ".join(f"{r:7.3f}" for r in r_all) + "\n"
        + "       emp/th own: " + "  ".join(f"{r:7.3f}" for r in r_own) + "\n"
        + "       G theory  : " + "  ".join(f"{g:7.3f}" for g in G_th) + "\n"
        + "       G empir.  : " + "  ".join(f"{g:7.3f}" for g in G_emp)
    )
    report("2. empirical MSE matches theoretical MSE (within 10%)", ok, detail)


def check_independent(base, L):
    cfg = replace(base, v=(0.0, 0.0), ell=1e-3, eta_range=0.0)
    m = IDEModel.build(cfg, np.random.default_rng(3))
    R_all = KalmanOracle(m, L, HORIZONS).theory_mse
    R_own = OwnPastOracle(m, L, HORIZONS).theory_mse
    rel = np.abs(R_own - R_all).max() / R_own.min()
    offdiag = np.abs(m.M - np.diag(np.diag(m.M))).max()
    report(
        "3. no wind + no spatial correlation -> G = 0",
        rel < 1e-8,
        f"max |R_own - R_all| / R_own = {rel:.2e} (max off-diagonal |M| = {offdiag:.1e})",
    )


def check_exact_small():
    cfg = IDEConfig(grid_size=6, n_stations=3, v=(0.17, 0.05), ell=0.15, eta_range=0.3, obs_var=0.2, buffer=0.0)
    rng = np.random.default_rng(11)
    m = IDEModel.build(cfg, rng)
    L, hs = 10, [1, 3]
    kal = KalmanOracle(m, L, hs, tol=0.0)
    own = OwnPastOracle(m, L, hs)
    ctx, _, _ = make_windows(m.simulate(400, rng)["Z"], L, hs, stride=7)
    f_kal, f_own = kal.forecast(ctx), own.forecast(ctx)
    flat = ctx.reshape(len(ctx), -1)                           # time-major, oldest first
    d_fc, d_mse, d_own_fc, d_own_mse = 0.0, 0.0, 0.0, 0.0
    for a, h in enumerate(hs):
        Wt, mse = conditional_linear_predictor(m, L, h)
        d_fc = max(d_fc, np.abs(flat @ Wt.T - f_kal[:, :, a]).max())
        d_mse = max(d_mse, np.abs(mse - kal.theory_mse[:, a]).max())
        for i in range(m.n):
            Wi, msei = conditional_linear_predictor(m, L, h, stations=[i])
            d_own_fc = max(d_own_fc, np.abs(ctx[:, :, i] @ Wi[i] - f_own[:, i, a]).max())
            d_own_mse = max(d_own_mse, abs(msei[i] - own.theory_mse[i, a]))
    ok = max(d_fc, d_mse, d_own_fc, d_own_mse) < 1e-8
    report(
        "4. oracles equal brute-force Gaussian conditioning (small model)",
        ok,
        f"Kalman: max |forecast diff| = {d_fc:.1e}, |MSE diff| = {d_mse:.1e}; "
        f"own-past: |forecast diff| = {d_own_fc:.1e}, |MSE diff| = {d_own_mse:.1e}",
    )


def info_advective_lag(cfg):
    m = IDEModel.build(cfg, np.random.default_rng(5))
    v = np.asarray(cfg.v)
    vhat = v / np.linalg.norm(v)
    xy = m.station_xy
    best = None
    for i in range(m.n):
        for j in range(m.n):
            d = xy[i] - xy[j]                                  # j upwind of i if d . vhat > 0
            par = d @ vhat
            perp = abs(d[0] * vhat[1] - d[1] * vhat[0])
            if par > 0.1 and perp < 0.06 and (best is None or par > best[2]):
                best = (i, j, par, perp)
    if best is None:
        print("[INFO] 5. no station pair aligned with the wind in this layout")
        return
    i, j, par, perp = best
    C = cross_cov(m, 80)
    g = np.array([np.diag(C[0])]).ravel()
    ccf = C[:, i, j] / np.sqrt(g[i] * g[j])
    k = int(np.argmax(ccf))
    print(
        f"[INFO] 5. advective lag: downwind station {i}, upwind station {j}, along-wind distance {par:.2f}, "
        f"cross-wind {perp:.2f}\n       expected lag ~ {par / np.linalg.norm(v):.1f} steps, "
        f"argmax cross-correlation at lag {k} (corr {ccf[k]:.2f}; lag 0 corr {ccf[0]:.2f})"
    )


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    base = IDEConfig()
    L = 128 if quick else 256
    T = 6000 if quick else 20000
    t0 = time.time()
    check_model_basics(base, np.random.default_rng(0))
    check_all_le_own(base, L)
    check_empirical_vs_theory(base, L, T, stride=10)
    check_independent(base, L)
    check_exact_small()
    info_advective_lag(base)
    n_fail = sum(not ok for _, ok in results)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed in {time.time() - t0:.0f}s")
    sys.exit(1 if n_fail else 0)
