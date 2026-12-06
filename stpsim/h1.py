"""Dedicated H1 experiment: vary the advective lag tau by station distance, not by wind speed.

World: a 40 x 12 grid (spacing 0.05) elongated along the wind, wind = exactly one cell per
step along +x, persistence 0.98, small diffusion. Four station pairs on rows y = 1, 4, 7, 10:
an upwind station A at x-cell 4 and a downwind target B at x-cell 4 + tau, so a signal
seen at A reaches B after exactly tau steps. Only the B stations are scored.

Chronos-2 runs in three modes on the same windows:
- uni:      each B alone
- grp:      B stations as joint targets, A stations as past-only covariates
- aligned:  as grp, but each A series shifted forward by tau, A'(t) = A(t - tau). The part
            of A' that falls in the forecast window is already observed (for s <= tau) and is
            passed as a known future covariate, NaN beyond. Same information as grp, rearranged
            so that the useful values of A sit at the same patch index as the B values they predict.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from .metrics import quantile_crps
from .oracles import KalmanOracle, OwnPastOracle
from .simulator import IDEConfig, IDEModel, build_innovation_cov, build_transition


@dataclass
class H1Config:
    gx: int = 40
    gy: int = 12
    spacing: float = 0.05
    rows: tuple = (1, 4, 7, 10)
    x_upwind: int = 4
    persistence: float = 0.98
    ell: float = 0.035
    eta_range: float = 0.1
    eta_nu: float = 1.5
    eta_var: float = 1.0
    noise_ratio: float = 0.1


def build_h1_model(tau: int, c: H1Config):
    """IDEModel with stations [A_1..A_k, B_1..B_k]; returns (model, A positions, B positions)."""
    ix, iy = np.meshgrid(np.arange(c.gx), np.arange(c.gy), indexing="xy")
    coords = np.column_stack([(ix.ravel() + 0.5) * c.spacing, (iy.ravel() + 0.5) * c.spacing])

    def cell(x, y):
        return y * c.gx + x

    if c.x_upwind + tau >= c.gx:
        raise ValueError(f"tau={tau} does not fit on a grid of length {c.gx}")
    A = [cell(c.x_upwind, r) for r in c.rows]
    B = [cell(c.x_upwind + tau, r) for r in c.rows]
    idx = np.array(A + B)
    M = build_transition(coords, (c.spacing, 0.0), c.ell, c.persistence)
    Q, Q_sqrt, ratio = build_innovation_cov(coords, c.eta_range, c.eta_nu, c.eta_var)
    Sigma_X = solve_discrete_lyapunov(M, Q)
    Sigma_X = 0.5 * (Sigma_X + Sigma_X.T)
    obs_var = float(c.noise_ratio * np.diag(Sigma_X)[idx].mean())
    cfg = IDEConfig(grid_size=c.gx, n_stations=len(idx), v=(c.spacing, 0.0), ell=c.ell,
                    persistence=c.persistence, eta_range=c.eta_range, eta_nu=c.eta_nu,
                    eta_var=c.eta_var, noise_ratio=c.noise_ratio, buffer=0.0)
    model = IDEModel(cfg, coords, idx, M, Q, Q_sqrt, Sigma_X, ratio, np.zeros(0, int), obs_var)
    k = len(c.rows)
    return model, np.arange(k), np.arange(k, 2 * k)


class H1Setting:
    """Model + oracles for one tau (layout is fixed, so they are built once and reused across seeds)."""

    def __init__(self, tau: int, c: H1Config, L: int, horizons):
        self.tau, self.L, self.horizons = tau, L, np.asarray(horizons)
        self.model, self.A, self.B = build_h1_model(tau, c)
        self.kal = KalmanOracle(self.model, L, self.horizons)
        self.own = OwnPastOracle(self.model, L, self.horizons)


def run_h1_one(st: H1Setting, seed: int, n_windows: int, stride: int, max_tau: int, runner=None) -> dict:
    t_start = time.time()
    L, hs = st.L, st.horizons
    hmax = int(hs.max())
    first = L - 1 + max_tau                  # same origins for every tau
    T = first + stride * (n_windows - 1) + hmax + 1
    Z = st.model.simulate(T, np.random.default_rng(200000 + seed))["Z"]
    origins = first + stride * np.arange(n_windows)
    ctx = np.stack([Z[t0 - L + 1: t0 + 1] for t0 in origins])                   # (W, L, n)
    y = np.stack([Z[origins + h] for h in hs], axis=2)                          # (W, n, H)
    B, A = st.B, st.A

    f_all = st.kal.forecast_running(Z, origins) if st.kal.converged_at is not None else st.kal.forecast(ctx)
    f_own = st.own.forecast(ctx)
    res = {
        "tau": st.tau, "seed": seed, "horizons": hs.tolist(), "n_windows": int(n_windows),
        "kalman_converged_at": st.kal.converged_at,
        "theory": {"own": st.own.theory_mse[B].tolist(), "all": st.kal.theory_mse[B].tolist()},
        "mse": {"own": ((f_own - y) ** 2).mean(0)[B].tolist(), "all": ((f_all - y) ** 2).mean(0)[B].tolist()},
        "crps": {},
    }
    if runner is not None:
        hidx = hs - 1
        med_i = int(np.argmin(np.abs(runner.levels - 0.5)))
        tau = st.tau
        # shifted upwind series: past part A(t - tau) and the already observed future part
        a_past = np.stack([Z[t0 - tau - L + 1: t0 - tau + 1][:, A] for t0 in origins])   # (W, L, k)
        a_fut = np.full((len(origins), hmax, len(A)), np.nan)
        s_known = min(tau, hmax)
        a_fut[:, :s_known] = np.stack([Z[t0 - tau + 1: t0 - tau + 1 + s_known][:, A] for t0 in origins])

        def grouped(past, fut=None):
            inputs = []
            for w in range(len(origins)):
                d = {"target": ctx[w][:, B].T.astype(np.float32),
                     "past_covariates": {f"a{j}": past[w, :, j].astype(np.float32) for j in range(len(A))}}
                if fut is not None:
                    d["future_covariates"] = {f"a{j}": fut[w, :, j].astype(np.float32) for j in range(len(A))}
                inputs.append(d)
            return np.stack(runner._predict(inputs, hmax))                     # (W, k, Q, hmax)

        t0c = time.time()
        q = {"uni": runner.univariate(ctx[:, :, B], hmax),
             "grp": grouped(ctx[:, :, A]),
             "aligned": grouped(a_past, a_fut)}
        yb = y[:, B, :]
        for mode, qq in q.items():
            qq = qq[..., hidx]
            res["mse"][mode] = ((qq[:, :, med_i, :] - yb) ** 2).mean(0).tolist()
            res["crps"][mode] = quantile_crps(np.moveaxis(qq, 2, -1), runner.levels, yb).mean(0).tolist()
        res["seconds_chronos"] = time.time() - t0c
    res["seconds_total"] = time.time() - t_start
    return res
