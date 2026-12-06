"""Exact (Bayes-optimal under squared loss) forecasts for the IDE model.

Both oracles see the same finite window as Chronos-2: the last L observations.

- KalmanOracle (R_all): uses the past L values of all n stations. The filter starts
  at the window's first time point from the stationary prior N(0, Sigma_X), so its
  forecast equals E[Z_{t0+h} | window] exactly.
- OwnPastOracle (R_own): uses only station i's last L values. The h-step best
  linear predictor solves the Toeplitz system Gamma_L phi = gamma[h : h+L]
  (Levinson-Durbin recursion via scipy.linalg.solve_toeplitz).
- conditional_linear_predictor: brute-force Gaussian conditioning on the joint
  covariance of the stacked window. Used to verify the two oracles, and later
  (Q3) to read off the optimal weight on each station x lag.

All theoretical MSEs are exact because the model is linear Gaussian with known
parameters, and the gains do not depend on the data.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_toeplitz

from .simulator import IDEModel


def _station_rows_of_powers(model: IDEModel, kmax: int) -> list[np.ndarray]:
    """[(M^k)[idx, :] for k = 0..kmax], each (n, N)."""
    B = np.eye(model.N)[model.idx]
    out = [B]
    for _ in range(kmax):
        B = B @ model.M
        out.append(B)
    return out


def cross_cov(model: IDEModel, kmax: int) -> np.ndarray:
    """C[k] = Cov(Z_{t+k}, Z_t) for k = 0..kmax, shape (kmax+1, n, n).

    C[k] = (M^k Sigma_X)[idx][:, idx] (+ obs_var I at k = 0).
    """
    rows = _station_rows_of_powers(model, kmax)
    S_cols = model.Sigma_X[:, model.idx]
    C = np.stack([B @ S_cols for B in rows])
    C[0] += model.obs_var * np.eye(model.n)
    return C


class KalmanOracle:
    """Finite-window Kalman filter forecasts using all stations."""

    def __init__(self, model: IDEModel, L: int, horizons, tol: float = 1e-12):
        self.model = model
        self.L = int(L)
        self.horizons = np.asarray(horizons, dtype=int)
        M, Q, idx, R = model.M, model.Q, model.idx, model.obs_var
        n = model.n

        # Data-independent gain sequence over the window.
        P = model.Sigma_X.copy()
        gains = []
        converged_at = None
        for k in range(self.L):
            PHt = P[:, idx]                       # (N, n)
            S = PHt[idx] + R * np.eye(n)          # (n, n)
            K = cho_solve(cho_factor(S), PHt.T).T  # (N, n)
            P_filt = P - K @ PHt.T
            P_filt = 0.5 * (P_filt + P_filt.T)
            gains.append(K)
            if k > 0 and converged_at is None and np.max(np.abs(K - gains[-2])) < tol:
                converged_at = k
                # The remaining gains equal K up to tol; P_filt is stationary as well.
                gains.extend([K] * (self.L - k - 1))
                break
            P = M @ P_filt @ M.T + Q
        self.gains = gains
        self.converged_at = converged_at
        self.P_filt = P_filt

        # Forecast operators and exact forecast variances for each horizon.
        hmax = int(self.horizons.max())
        rows = _station_rows_of_powers(model, hmax)
        self.MH = {int(h): rows[h] for h in self.horizons}      # (n, N): Z-forecast = MH x_filt
        V = P_filt.copy()
        var = {}
        for j in range(1, hmax + 1):
            V = M @ V @ M.T + Q
            if j in self.MH:
                var[j] = np.diag(V)[idx] + R
        self.theory_mse = np.stack([var[int(h)] for h in self.horizons], axis=1)  # (n, H)

    def forecast(self, ctx: np.ndarray) -> np.ndarray:
        """ctx: (W, L, n) station windows. Returns mean forecasts (W, n, H)."""
        W, L, n = ctx.shape
        assert L == self.L and n == self.model.n
        Mt = self.model.M.T
        idx = self.model.idx
        x = np.zeros((W, self.model.N))
        for k in range(L):
            x_pred = x @ Mt if k > 0 else x
            innov = ctx[:, k, :] - x_pred[:, idx]
            x = x_pred + innov @ self.gains[k].T
        return np.stack([x @ self.MH[int(h)].T for h in self.horizons], axis=2)

    def forecast_running(self, Z: np.ndarray, origins: np.ndarray) -> np.ndarray:
        """Fast path: one filter pass over the whole series Z (T, n), read off at `origins`.

        The pass starts from the same stationary prior, so its gain sequence is the
        windowed one; after the gains converge (before step L) both filters have the same
        error covariance, and the windowed and running forecasts agree to ~tol. Requires
        converged_at < L. Returns (W, n, H) like `forecast`.
        """
        if self.converged_at is None:
            raise RuntimeError("Kalman gains did not converge within L; use forecast() instead")
        Mt = self.model.M.T
        idx = self.model.idx
        want = {int(t): w for w, t in enumerate(origins)}
        xs = np.zeros((len(origins), self.model.N))
        x = np.zeros(self.model.N)
        last = len(self.gains) - 1
        for t in range(int(max(origins)) + 1):
            x_pred = x @ Mt if t > 0 else x
            x = x_pred + (Z[t] - x_pred[idx]) @ self.gains[min(t, last)].T
            if t in want:
                xs[want[t]] = x
        return np.stack([xs @ self.MH[int(h)].T for h in self.horizons], axis=2)


class OwnPastOracle:
    """Best linear h-step predictor of station i from its own last L values."""

    def __init__(self, model: IDEModel, L: int, horizons):
        self.model = model
        self.L = int(L)
        self.horizons = np.asarray(horizons, dtype=int)
        hmax = int(self.horizons.max())
        C = cross_cov(model, self.L + hmax)              # (K, n, n)
        gam = np.stack([np.diag(C[k]) for k in range(C.shape[0])], axis=1)  # (n, K)
        self.gamma = gam
        n, H = model.n, len(self.horizons)
        self.phi = np.zeros((n, self.L, H))              # phi[i, j, h] weights lag j (0 = most recent)
        self.theory_mse = np.zeros((n, H))
        for i in range(n):
            col = gam[i, : self.L]
            rhs = np.stack([gam[i, h : h + self.L] for h in self.horizons], axis=1)  # (L, H)
            phi = solve_toeplitz(col, rhs)
            self.phi[i] = phi
            self.theory_mse[i] = gam[i, 0] - np.sum(rhs * phi, axis=0)

    def forecast(self, ctx: np.ndarray) -> np.ndarray:
        """ctx: (W, L, n). Returns (W, n, H)."""
        W, L, n = ctx.shape
        rev = ctx[:, ::-1, :]                            # lag 0 first
        return np.einsum("wjn,njh->wnh", rev, self.phi)


def conditional_linear_predictor(model: IDEModel, L: int, h: int, stations=None):
    """Gaussian conditioning on the stacked window of `stations` (default: all).

    Window vector ordering: time-major, oldest first, i.e. [Z_{t0-L+1}, ..., Z_{t0}],
    each block over `stations`. Returns (weights (n, L*m), mse (n,)) for predicting
    all n stations at t0 + h.
    """
    n = model.n
    stations = np.arange(n) if stations is None else np.asarray(stations)
    m = len(stations)
    C = cross_cov(model, L + h)                          # Cov(Z_{t+k}, Z_t)
    Sww = np.zeros((L * m, L * m))
    for a in range(L):
        for b in range(L):
            blk = C[a - b] if a >= b else C[b - a].T
            Sww[a * m : (a + 1) * m, b * m : (b + 1) * m] = blk[np.ix_(stations, stations)]
    # Cov(Z_{t0+h}, Z_{t0-L+1+a}) = C[h + L - 1 - a][:, stations]
    Stw = np.concatenate([C[h + L - 1 - a][:, stations] for a in range(L)], axis=1)  # (n, L*m)
    cf = cho_factor(Sww)
    Wt = cho_solve(cf, Stw.T)                            # (L*m, n)
    mse = np.diag(C[0]) - np.sum(Stw * Wt.T, axis=1)
    return Wt.T, mse
