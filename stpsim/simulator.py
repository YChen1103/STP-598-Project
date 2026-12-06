"""Linear Gaussian integro-difference (IDE) space-time simulator.

The latent field lives on a G x G grid over the unit square (cell centres), and
the n stations observe n distinct grid cells:

    X_t = M X_{t-1} + eta_t,        eta_t ~ N(0, Q),   Q = Matern(range=phi)
    Z_t = X_t[stations] + eps_t,    eps_t ~ N(0, sigma_eps^2 I)

    M[a, b] = persistence * softmax_b( -|g_a - g_b - v|^2 / (2 ell^2) )

Row a of M is a Gaussian kernel centred at the upwind point g_a - v, so the field
moves downwind by v per step and spreads by about ell per step. Each row sums to
`persistence`, hence the spectral radius of M equals `persistence` (< 1) and
||M^k||_inf = persistence^k, so the process is stable with no transient blow-up.

Why a latent grid and not a field on the stations only (proposal eq. 1): with
the state on n ~ 12 stations, the field can only "jump" between stations, so an
upwind station leads a downwind one by one step at most, whatever the wind speed.
A grid finer than |v| lets a signal travel d / |v| steps between stations, which
is the multi-step advective lag that H1 is about.

The domain is not periodic. Stations are placed inside [buffer, 1 - buffer]^2,
away from the edges; near the upwind edge the row-normalised kernel falls back
on the nearest cells (a zero-gradient inflow boundary).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import gamma as gamma_fn
from scipy.special import kv


@dataclass
class IDEConfig:
    grid_size: int = 20                 # G, grid spacing = 1 / G
    n_stations: int = 12
    v: tuple[float, float] = (0.05, 0.0)  # advection per time step (domain units)
    ell: float = 0.05                   # kernel width: diffusion per step
    persistence: float = 0.95           # spectral radius of M
    eta_range: float = 0.1              # Matern range phi; 0 -> independent cells
    eta_nu: float = 1.5                 # Matern smoothness
    eta_var: float = 1.0                # Matern marginal variance
    obs_var: float = 0.1                # sigma_eps^2 (ignored when noise_ratio is set)
    noise_ratio: float | None = None    # sigma_eps^2 / mean Var(X) over interior cells
    n_distractors: int = 0              # independent series added to the group
    buffer: float = 0.2                 # stations kept this far from the edges
    min_station_sep: float = 0.0        # minimum distance between stations

    def to_dict(self) -> dict:
        return asdict(self)


def grid_coords(grid_size: int) -> np.ndarray:
    """Cell centres of a G x G grid on the unit square, shape (G*G, 2)."""
    c = (np.arange(grid_size) + 0.5) / grid_size
    xx, yy = np.meshgrid(c, c, indexing="xy")
    return np.column_stack([xx.ravel(), yy.ravel()])


def matern(d: np.ndarray, range_: float, nu: float, var: float) -> np.ndarray:
    """Matern covariance, C(d) = var * 2^(1-nu)/Gamma(nu) * (sqrt(2 nu) d / range)^nu K_nu(.)."""
    d = np.asarray(d, dtype=float)
    if range_ <= 0:
        return np.where(d == 0, var, 0.0)
    s = np.sqrt(2.0 * nu) * d / range_
    if nu == 0.5:
        return var * np.exp(-s)
    if nu == 1.5:
        return var * (1.0 + s) * np.exp(-s)
    if nu == 2.5:
        return var * (1.0 + s + s**2 / 3.0) * np.exp(-s)
    out = np.empty_like(s)
    pos = s > 0
    out[pos] = var * 2.0 ** (1.0 - nu) / gamma_fn(nu) * s[pos] ** nu * kv(nu, s[pos])
    out[~pos] = var
    return out


def build_transition(coords: np.ndarray, v, ell: float, persistence: float) -> np.ndarray:
    """M[a, b] = persistence * softmax_b(-|g_a - g_b - v|^2 / (2 ell^2))."""
    diff = coords[:, None, :] - coords[None, :, :] - np.asarray(v, dtype=float)
    logw = -np.sum(diff**2, axis=-1) / (2.0 * ell**2)
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(axis=1, keepdims=True)
    return persistence * w


def build_innovation_cov(coords: np.ndarray, range_: float, nu: float, var: float):
    """Matern covariance of eta on the grid, projected to PSD.

    Returns (Q, Q_sqrt, min_eig_ratio) with Q = Q_sqrt @ Q_sqrt.T exactly.
    """
    d = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1))
    Q = matern(d, range_, nu, var)
    Q = 0.5 * (Q + Q.T)
    lam, U = np.linalg.eigh(Q)
    min_ratio = lam.min() / lam.max()
    lam = np.clip(lam, 0.0, None)
    Q_sqrt = U * np.sqrt(lam)
    Q = (U * lam) @ U.T
    return 0.5 * (Q + Q.T), Q_sqrt, min_ratio


def place_stations(cfg: IDEConfig, coords: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Pick n distinct grid cells inside [buffer, 1-buffer]^2 with a minimum separation."""
    inside = np.where(np.all((coords >= cfg.buffer) & (coords <= 1.0 - cfg.buffer), axis=1))[0]
    if len(inside) < n:
        raise ValueError(f"only {len(inside)} interior cells for {n} stations; lower buffer or raise grid_size")
    for _ in range(1000):
        idx = rng.choice(inside, size=n, replace=False)
        if cfg.min_station_sep <= 0 or n == 1:
            return idx
        p = coords[idx]
        dmin = np.sqrt(np.sum((p[:, None] - p[None]) ** 2, axis=-1))[np.triu_indices(n, 1)].min()
        if dmin >= cfg.min_station_sep:
            return idx
    raise RuntimeError("could not place stations with the requested min_station_sep")


@dataclass
class IDEModel:
    """The state-space model in matrix form; oracles read M, Q, Sigma_X, idx, obs_var."""

    cfg: IDEConfig
    coords: np.ndarray            # (N, 2) grid cell centres
    idx: np.ndarray               # (n,) station cells
    M: np.ndarray                 # (N, N)
    Q: np.ndarray                 # (N, N)
    Q_sqrt: np.ndarray            # (N, N)
    Sigma_X: np.ndarray           # (N, N) stationary covariance of X
    q_min_eig_ratio: float = 0.0
    distractor_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    obs_var_value: float = 0.0

    @classmethod
    def build(cls, cfg: IDEConfig, rng: np.random.Generator) -> "IDEModel":
        """Station (and distractor) cells are drawn from `rng` first, so the same seed
        gives the same layout across settings (common random numbers)."""
        coords = grid_coords(cfg.grid_size)
        idx = place_stations(cfg, coords, rng, cfg.n_stations)
        # Distractors are read from an independent field run, so their cells need no separation.
        d_cfg = replace(cfg, min_station_sep=0.0)
        d_idx = place_stations(d_cfg, coords, rng, cfg.n_distractors) if cfg.n_distractors > 0 else np.zeros(0, int)
        M = build_transition(coords, cfg.v, cfg.ell, cfg.persistence)
        Q, Q_sqrt, ratio = build_innovation_cov(coords, cfg.eta_range, cfg.eta_nu, cfg.eta_var)
        Sigma_X = solve_discrete_lyapunov(M, Q)
        Sigma_X = 0.5 * (Sigma_X + Sigma_X.T)
        if cfg.noise_ratio is not None:
            inside = np.all((coords >= cfg.buffer) & (coords <= 1.0 - cfg.buffer), axis=1)
            obs_var = float(cfg.noise_ratio * np.diag(Sigma_X)[inside].mean())
        else:
            obs_var = float(cfg.obs_var)
        return cls(cfg, coords, idx, M, Q, Q_sqrt, Sigma_X, ratio, d_idx, obs_var)

    @property
    def n(self) -> int:
        return len(self.idx)

    @property
    def N(self) -> int:
        return self.M.shape[0]

    @property
    def obs_var(self) -> float:
        return self.obs_var_value

    @property
    def station_xy(self) -> np.ndarray:
        return self.coords[self.idx]

    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.M))))

    def _run_field(self, T: int, rng: np.random.Generator, cells: np.ndarray, chunk: int = 2048) -> np.ndarray:
        """Simulate the latent field from its stationary law and return X_t at `cells`, shape (T, len(cells))."""
        N = self.N
        lam, U = np.linalg.eigh(self.Sigma_X)
        x = (U * np.sqrt(np.clip(lam, 0, None))) @ rng.standard_normal(N)
        out = np.empty((T, len(cells)))
        Mt = self.M.T
        t = 0
        while t < T:
            m = min(chunk, T - t)
            noise = rng.standard_normal((m, N)) @ self.Q_sqrt.T
            for s in range(m):
                x = x @ Mt + noise[s]
                out[t + s] = x[cells]
            t += m
        return out

    def simulate(self, T: int, rng: np.random.Generator) -> dict:
        """Return dict with Z (T, n) station observations and D (T, k) distractor series.

        Distractors are station-like series read from an independent run of the same field,
        so they look like real neighbours but carry no information about Z.
        """
        X = self._run_field(T, rng, self.idx)
        Z = X + np.sqrt(self.obs_var) * rng.standard_normal(X.shape)
        out = {"Z": Z}
        if len(self.distractor_idx) > 0:
            Xd = self._run_field(T, rng, self.distractor_idx)
            out["D"] = Xd + np.sqrt(self.obs_var) * rng.standard_normal(Xd.shape)
        else:
            out["D"] = np.zeros((T, 0))
        return out


def make_windows(series: np.ndarray, L: int, horizons, stride: int, start: int | None = None):
    """Rolling forecast origins.

    series: (T, k). Returns contexts (W, L, k), targets (W, H, k), origins (W,).
    The origin t0 is the last observed index; targets are series[t0 + h].
    """
    horizons = np.asarray(horizons)
    T = series.shape[0]
    hmax = int(horizons.max())
    first = L - 1 if start is None else start
    origins = np.arange(first, T - hmax, stride)
    ctx = np.stack([series[t0 - L + 1 : t0 + 1] for t0 in origins])
    tgt = np.stack([series[t0 + horizons] for t0 in origins])
    return ctx, tgt, origins
