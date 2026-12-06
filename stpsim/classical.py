"""Classical space-time tools for the real-data part (course lectures 2, 7-10).

All predictors work on deseasonalised residuals e = y - mu(s, t) and are Gaussian
linear predictors built from a cross-covariance sequence C[k] = Cov(e_{t+k}, e_t):

- own-past AR (lecture 8): per station, empirical autocovariance, AR order by AIC from
  the Levinson-Durbin innovation variances, h-step predictor from Gamma_p phi = gamma_h.
- VAR via multivariate Yule-Walker (lecture 7): the same projection on the last p lags
  of all stations, with the empirical cross-covariances (asymmetric in time, so lead-lag
  from advection is kept).
- space-time kriging (lectures 2, 10): the same projection with a fitted parametric
  covariance, separable (exp x exp) or nonseparable Gneiting (2002). Both are isotropic
  and symmetric in time, so they cannot represent lead-lag.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_toeplitz
from scipy.optimize import least_squares


# ---------------------------------------------------------------- seasonality
def harmonic_design(time: np.ndarray, k_day: int = 3, k_year: int = 2) -> np.ndarray:
    """[1, daily harmonics, annual harmonics], shape (T, 1 + 2 k_day + 2 k_year)."""
    t_h = (time - time[0]).astype("timedelta64[h]").astype(float)
    hour = (time.astype("datetime64[h]").astype(int) % 24).astype(float)
    cols = [np.ones_like(t_h)]
    for k in range(1, k_day + 1):
        cols += [np.cos(2 * np.pi * k * hour / 24), np.sin(2 * np.pi * k * hour / 24)]
    for k in range(1, k_year + 1):
        cols += [np.cos(2 * np.pi * k * t_h / 8766), np.sin(2 * np.pi * k * t_h / 8766)]
    return np.column_stack(cols)


class Deseasonaliser:
    """Per-station OLS on harmonics, fitted on the training period."""

    def fit(self, y: np.ndarray, X: np.ndarray, train: np.ndarray):
        n = y.shape[1]
        self.beta = np.zeros((X.shape[1], n))
        for i in range(n):
            ok = train & ~np.isnan(y[:, i])
            self.beta[:, i] = np.linalg.lstsq(X[ok], y[ok, i], rcond=None)[0]
        return self

    def mean(self, X: np.ndarray) -> np.ndarray:
        return X @ self.beta


# ---------------------------------------------------------------- covariances
def empirical_cross_cov(e: np.ndarray, maxlag: int) -> np.ndarray:
    """C[k][i, j] = mean_t e_i(t+k) e_j(t) over pairs observed at both times, k = 0..maxlag."""
    ok = ~np.isnan(e)
    e0 = np.where(ok, e, 0.0)
    okf = ok.astype(float)
    T, n = e.shape
    C = np.empty((maxlag + 1, n, n))
    for k in range(maxlag + 1):
        S = e0[k:].T @ e0[: T - k]
        N = okf[k:].T @ okf[: T - k]
        C[k] = S / np.maximum(N, 1)
    return C


def time_asymmetry(C: np.ndarray) -> float:
    """sum |C_ij(k) - C_ji(k)| / sum |C_ij(k)| over i != j and k >= 1 (0 = symmetric in time)."""
    D = np.abs(C[1:] - np.transpose(C[1:], (0, 2, 1)))
    off = ~np.eye(C.shape[1], dtype=bool)
    return float(D[:, off].sum() / np.abs(C[1:][:, off]).sum())


def cov_separable(d, u, th):
    s2, a_s, a_t, nug = th
    return s2 * np.exp(-d / a_s) * np.exp(-u / a_t) + nug * ((d == 0) & (u == 0))


def cov_gneiting(d, u, th):
    """Gneiting (2002, eq. 16) with gamma = 1/2 (exponential in space), d = 2:
    C = s2 / psi^(delta + beta) * exp(-c d / psi^(beta / 2)),  psi = a |u|^(2 alpha) + 1.
    beta in [0, 1] is the space-time interaction; beta = 0 is separable."""
    s2, a, alpha, delta, beta, c, nug = th
    psi = a * np.abs(u) ** (2 * alpha) + 1.0
    return s2 / psi ** (delta + beta) * np.exp(-c * d / psi ** (beta / 2)) + nug * ((d == 0) & (u == 0))


MODELS = {
    # name: (function, names, initial values, lower bounds, upper bounds)
    "separable": (cov_separable, ["sigma2", "range_space_km", "range_time_h", "nugget"],
                  [0.5, 30.0, 30.0, 0.05], [1e-4, 0.5, 0.5, 0.0], [10.0, 1e4, 1e4, 5.0]),
    "gneiting": (cov_gneiting, ["sigma2", "a", "alpha", "delta", "beta", "c_per_km", "nugget"],
                 [0.5, 0.1, 0.5, 1.0, 0.5, 0.03, 0.05], [1e-4, 1e-5, 0.05, 0.0, 0.0, 1e-5, 0.0],
                 [10.0, 100.0, 1.0, 20.0, 1.0, 10.0, 5.0]),
}


def fit_cov_model(name: str, C_emp: np.ndarray, D: np.ndarray, maxlag: int | None = None) -> dict:
    """Least-squares fit of a parametric C(d, u) to the time-symmetrised empirical covariances.

    Points: all station pairs i <= j (incl. i = j) and lags 0..maxlag.
    """
    f, names, x0, lo, hi = MODELS[name]
    K = C_emp.shape[0] if maxlag is None else maxlag + 1
    Csym = 0.5 * (C_emp[:K] + np.transpose(C_emp[:K], (0, 2, 1)))
    iu = np.triu_indices(D.shape[0])
    d = np.tile(D[iu], K)
    u = np.repeat(np.arange(K, dtype=float), len(iu[0]))
    c = np.concatenate([Csym[k][iu] for k in range(K)])
    res = least_squares(lambda th: f(d, u, th) - c, x0, bounds=(lo, hi))
    return {"model": name, "params": dict(zip(names, map(float, res.x))), "theta": res.x.tolist(),
            "rmse": float(np.sqrt(np.mean(res.fun**2))), "n_points": int(len(c))}


def model_cross_cov(name: str, theta, D: np.ndarray, maxlag: int) -> np.ndarray:
    f = MODELS[name][0]
    return np.stack([f(D, np.full_like(D, float(k)), theta) for k in range(maxlag + 1)])


# ---------------------------------------------------------------- linear predictors
def window_predictor(C: np.ndarray, p: int, h: int, ridge: float = 1e-8):
    """Best linear predictor of e_{t0+h} (all n) from [e_{t0-p+1}, ..., e_{t0}] (oldest first).

    C: (>= p + h, n, n), C[k] = Cov(e_{t+k}, e_t). Returns weights (n, p*n) and MSE (n,).
    A ridge is added if the plug-in block-Toeplitz matrix is not positive definite.
    """
    n = C.shape[1]
    S = np.empty((p * n, p * n))
    for a in range(p):
        for b in range(p):
            S[a * n:(a + 1) * n, b * n:(b + 1) * n] = C[a - b] if a >= b else C[b - a].T
    Stw = np.concatenate([C[h + p - 1 - a] for a in range(p)], axis=1)       # (n, p n)
    scale = np.trace(S) / S.shape[0]
    lam = ridge
    while True:
        try:
            cf = cho_factor(S + lam * scale * np.eye(len(S)))
            break
        except np.linalg.LinAlgError:
            lam = max(lam * 10, 1e-8)
    Wt = cho_solve(cf, Stw.T)
    mse = np.diag(C[0]) - np.sum(Stw * Wt.T, axis=1)
    return Wt.T, np.maximum(mse, 1e-12)


class JointLinear:
    """Window predictor over all stations (VAR-YW or kriging, depending on C)."""

    def __init__(self, C: np.ndarray, p: int, horizons):
        self.p, self.horizons = p, list(horizons)
        out = [window_predictor(C, p, h) for h in self.horizons]
        self.W = [w for w, _ in out]
        self.mse = np.stack([m for _, m in out], axis=1)                          # (n, H)

    def forecast(self, ewin: np.ndarray) -> np.ndarray:
        """ewin: (W, p, n) oldest first. Returns (W, n, H)."""
        flat = ewin[:, -self.p:, :].reshape(len(ewin), -1)
        return np.stack([flat @ w.T for w in self.W], axis=2)


def levinson_aic(gamma: np.ndarray, pmax: int, N: int) -> int:
    """AR order by AIC from Levinson-Durbin innovation variances (lecture 7/8)."""
    v = gamma[0]
    phi = np.zeros(0)
    best, best_p = N * np.log(v), 0
    for k in range(1, pmax + 1):
        kk = (gamma[k] - phi @ gamma[1:k][::-1]) / v
        phi = np.concatenate([phi - kk * phi[::-1], [kk]])
        v = v * (1 - kk**2)
        if v <= 0:
            break
        aic = N * np.log(v) + 2 * k
        if aic < best:
            best, best_p = aic, k
    return max(best_p, 1)


class OwnPastLinear:
    """Per-station h-step predictor from the station's own last p values (plug-in Durbin-Levinson)."""

    def __init__(self, C: np.ndarray, horizons, pmax: int, N: int):
        self.horizons = list(horizons)
        n = C.shape[1]
        gam = np.stack([np.diag(C[k]) for k in range(C.shape[0])], axis=1)     # (n, K)
        self.p = [levinson_aic(gam[i], pmax, N) for i in range(n)]
        self.phi, self.mse = [], np.zeros((n, len(self.horizons)))
        for i in range(n):
            p = self.p[i]
            rhs = np.stack([gam[i, h:h + p] for h in self.horizons], axis=1)
            ph = solve_toeplitz(gam[i, :p] * (1 + 1e-10 * (np.arange(p) == 0)), rhs)
            self.phi.append(ph)
            self.mse[i] = gam[i, 0] - np.sum(rhs * ph, axis=0)

    def forecast(self, ewin: np.ndarray) -> np.ndarray:
        W, _, n = ewin.shape
        out = np.zeros((W, n, len(self.horizons)))
        for i in range(n):
            rev = ewin[:, ::-1, i][:, : self.p[i]]                                  # lag 0 first
            out[:, i, :] = rev @ self.phi[i]
        return out


# ---------------------------------------------------------------- lead-lag and advection
def wind_regime(u: np.ndarray, v: np.ndarray, calm: float = 1.0) -> np.ndarray:
    """Label each hour by the direction the network-mean wind blows FROM: N, S, E, W or calm."""
    um, vm = np.nanmean(u, axis=1), np.nanmean(v, axis=1)
    lab = np.full(len(um), "calm", dtype=object)
    strong = np.hypot(um, vm) >= calm
    ns = np.abs(vm) >= np.abs(um)
    lab[strong & ns & (vm < 0)] = "N"          # blowing toward south = northerly
    lab[strong & ns & (vm >= 0)] = "S"
    lab[strong & ~ns & (um < 0)] = "E"
    lab[strong & ~ns & (um >= 0)] = "W"
    lab[np.isnan(um) | np.isnan(vm)] = "missing"
    return lab


def ccf(e: np.ndarray, i: int, j: int, lags, sel: np.ndarray) -> np.ndarray:
    """corr(e_i(t+k), e_j(t)) using origins t with sel[t] True."""
    T = len(e)
    out = []
    for k in lags:
        t = np.arange(max(0, -k), min(T, T - k))
        t = t[sel[t]]
        a, b = e[t + k, i], e[t, j]
        ok = ~np.isnan(a) & ~np.isnan(b)
        out.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 30 else np.nan)
    return np.array(out)


def peak_lag(c: np.ndarray, lags) -> float:
    """Lag of the maximum, refined by a parabola through the peak and its neighbours."""
    lags = np.asarray(lags, dtype=float)
    k = int(np.nanargmax(c))
    if 0 < k < len(c) - 1 and np.all(np.isfinite(c[k - 1:k + 2])):
        y0, y1, y2 = c[k - 1], c[k], c[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            return float(lags[k] + 0.5 * (y0 - y2) / den)
    return float(lags[k])


def lead_lag_by_regime(e, u, v, xy, regimes=("N", "S", "E", "W"), maxlag=12, min_corr=0.3):
    """For each wind regime: peak lags of all station pairs and the fitted advection velocity.

    Model: lag*_ij = (s_i - s_j) . w, with slowness w = v / |v|^2 (h/km); v in km/h.
    """
    lags = np.arange(-maxlag, maxlag + 1)
    lab = wind_regime(u, v)
    n = e.shape[1]
    out = {}
    for r in regimes:
        sel = lab == r
        rows, ks, wts = [], [], []
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                c = ccf(e, i, j, lags, sel)
                if not np.isfinite(c).any() or np.nanmax(c) < min_corr:
                    continue
                k = peak_lag(c, lags)
                rows.append(xy[i] - xy[j])
                ks.append(k)
                wts.append(np.nanmax(c))
                pairs.append({"i": i, "j": j, "peak_lag_h": k, "peak_corr": float(np.nanmax(c)),
                              "lag0_corr": float(c[maxlag])})
        res = {"hours": int(sel.sum()), "pairs": pairs,
               "mean_wind_toward_kmh": [float(np.nanmean(u[sel]) * 3.6), float(np.nanmean(v[sel]) * 3.6)]}
        if len(rows) >= 3:
            A, b, wv = np.array(rows), np.array(ks), np.sqrt(np.array(wts))
            w = np.linalg.lstsq(A * wv[:, None], b * wv, rcond=None)[0]
            res["slowness_h_per_km"] = w.tolist()
            res["advection_kmh"] = (w / max(w @ w, 1e-12)).tolist() if np.linalg.norm(w) > 1e-6 else [0.0, 0.0]
            res["median_abs_peak_lag_h"] = float(np.median(np.abs(b)))
        out[r] = res
    return out
