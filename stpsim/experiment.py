"""Sweep definition (YAML) and a single (setting, seed) run.

A run = one simulated dataset (fixed layout and data seed) scored by the two oracles
and by Chronos-2 in univariate and grouped mode. Grouped mode is run as one
multivariate call per window, which gives the same forecasts as the past-covariate
call (see README) at 1/n of the cost.

Random numbers: the station layout comes from default_rng(seed) and the data from
default_rng(100000 + seed), so a given seed uses the same layout and the same
innovation draws in every setting (common random numbers across the regime map).
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import fields

import numpy as np
import yaml

from .metrics import coverage, gaussian_crps, quantile_crps
from .oracles import KalmanOracle, OwnPastOracle
from .simulator import IDEConfig, IDEModel, make_windows

IDE_FIELDS = {f.name for f in fields(IDEConfig)}
SHORT = {"wind_speed": "v", "eta_range": "phi", "noise_ratio": "nsr", "n_distractors": "k"}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def setting_id(params: dict, id_keys: list[str]) -> str:
    return "_".join(f"{SHORT.get(k, k)}{params[k]:g}" for k in id_keys)


def expand_settings(cfg: dict) -> dict[str, dict]:
    """{setting_id: {"params": {...}, "sweeps": [names]}}, deduplicated across sweeps."""
    base, id_keys = cfg["base"], cfg["id_keys"]
    out: dict[str, dict] = {}
    for sw in cfg["sweeps"]:
        keys = list(sw["grid"])
        for combo in itertools.product(*(sw["grid"][k] for k in keys)):
            p = dict(base)
            p.update(dict(zip(keys, combo)))
            sid = setting_id(p, id_keys)
            out.setdefault(sid, {"params": p, "sweeps": []})["sweeps"].append(sw["name"])
    return out


def to_ide_config(params: dict) -> IDEConfig:
    p = dict(params)
    speed = float(p.pop("wind_speed", 0.0))
    angle = math.radians(float(p.pop("wind_angle_deg", 0.0)))
    p["v"] = (speed * math.cos(angle), speed * math.sin(angle))
    unknown = set(p) - IDE_FIELDS
    if unknown:
        raise KeyError(f"unknown simulator parameters: {sorted(unknown)}")
    return IDEConfig(**p)


def upwind_lags(xy: np.ndarray, v, max_cross: float = 0.1) -> np.ndarray:
    """For each station, along-wind distance to its nearest upwind station / |v| (steps).

    Only stations within `max_cross` of the wind line count; NaN if none (inf if v = 0).
    """
    v = np.asarray(v, dtype=float)
    speed = np.linalg.norm(v)
    if speed == 0:
        return np.full(len(xy), np.inf)
    vh = v / speed
    lags = np.full(len(xy), np.nan)
    for i in range(len(xy)):
        d = xy[i] - xy                                   # j upwind of i if d . vh > 0
        par = d @ vh
        perp = np.abs(d[:, 0] * vh[1] - d[:, 1] * vh[0])
        ok = (par > 0) & (perp < max_cross)
        if ok.any():
            lags[i] = par[ok].min() / speed
    return lags


def run_one(params: dict, exp: dict, seed: int, runner=None) -> dict:
    t_start = time.time()
    cfg = to_ide_config(params)
    L, stride, nw = int(exp["L"]), int(exp["stride"]), int(exp["n_windows"])
    horizons = np.asarray(exp["horizons"], dtype=int)
    hmax = int(horizons.max())

    model = IDEModel.build(cfg, np.random.default_rng(seed))
    proxy = exp.get("proxy")                                 # optional plug-in AR / VAR, as on Beijing
    offset = int(proxy["train_hours"]) if proxy else 0
    T = offset + (L - 1) + stride * (nw - 1) + hmax + 1
    sim = model.simulate(T, np.random.default_rng(100000 + seed))
    n = model.n
    both = np.concatenate([sim["Z"], sim["D"]], axis=1)
    ctx_all, tgt_all, origins = make_windows(both, L, horizons, stride, start=offset + L - 1)
    ctx, dctx = ctx_all[:, :, :n], ctx_all[:, :, n:]
    y = tgt_all[:, :, :n].transpose(0, 2, 1)             # (W, n, H)
    t_sim = time.time() - t_start

    t0 = time.time()
    kal = KalmanOracle(model, L, horizons)
    own = OwnPastOracle(model, L, horizons)
    if exp.get("oracle_mode", "running") == "running" and kal.converged_at is not None:
        f_all = kal.forecast_running(sim["Z"], origins)
    else:
        f_all = kal.forecast(ctx)
    f_own = own.forecast(ctx)
    t_oracle = time.time() - t0

    def sq(f):
        return ((f - y) ** 2).mean(axis=0)               # (n, H)

    res = {
        "seed": seed,
        "params": params,
        "horizons": horizons.tolist(),
        "n_windows": int(len(ctx)),
        "obs_var": model.obs_var,
        "station_xy": model.station_xy.tolist(),
        "v": list(cfg.v),
        "upwind_lag": upwind_lags(model.station_xy, cfg.v).tolist(),
        "kalman_converged_at": kal.converged_at,
        "theory": {"own": own.theory_mse.tolist(), "all": kal.theory_mse.tolist()},
        "mse": {"own": sq(f_own).tolist(), "all": sq(f_all).tolist()},
    }
    sd_all = np.sqrt(kal.theory_mse)[None]
    sd_own = np.sqrt(own.theory_mse)[None]
    res["crps"] = {
        "own": gaussian_crps(f_own, sd_own, y).mean(0).tolist(),
        "all": gaussian_crps(f_all, sd_all, y).mean(0).tolist(),
    }
    res["coverage"] = {
        f"{m}_{lvl}": coverage(f - z * s, f + z * s, y).tolist()
        for m, f, s in [("own", f_own, sd_own), ("all", f_all, sd_all)]
        for lvl, z in [(80, 1.2815515655446004), (90, 1.6448536269514722)]
    }
    if proxy:
        # Same estimators as the Beijing analysis, fitted on the first `train_hours` of the series
        # (zero-mean, no seasonality here): own-past AR by Yule-Walker + AIC, VAR by multivariate YW.
        from .classical import JointLinear, OwnPastLinear, empirical_cross_cov

        Ztr = sim["Z"][:offset]
        p_joint, pmax = int(proxy.get("p_joint", 24)), int(proxy.get("pmax_ar", 48))
        C = empirical_cross_cov(Ztr, max(p_joint, pmax) + hmax + 1)
        P_need = max(p_joint, pmax)
        ewin = np.stack([sim["Z"][t0 - P_need + 1: t0 + 1] for t0 in origins])
        ar = OwnPastLinear(C, horizons.tolist(), pmax, offset)
        var = JointLinear(C, p_joint, horizons.tolist())
        res["mse"]["ar_proxy"] = sq(ar.forecast(ewin)).tolist()
        res["mse"]["var_proxy"] = sq(var.forecast(ewin)).tolist()

    t_chronos = {}
    if runner is not None:
        hidx = horizons - 1
        lv = runner.levels
        qi = {q: int(np.argmin(np.abs(lv - q))) for q in (0.05, 0.1, 0.5, 0.9, 0.95)}
        for mode in ("uni", "grp"):
            t0 = time.time()
            if mode == "uni":
                q = runner.univariate(ctx, hmax)
            else:
                q = runner.multivariate(ctx, hmax, dctx=dctx)
            t_chronos[mode] = time.time() - t0
            q = q[..., hidx]                              # (W, n, Q, H)
            med = q[:, :, qi[0.5], :]
            res["mse"][mode] = sq(med).tolist()
            res["crps"][mode] = quantile_crps(np.moveaxis(q, 2, -1), lv, y).mean(0).tolist()
            res["coverage"][f"{mode}_80"] = coverage(q[:, :, qi[0.1]], q[:, :, qi[0.9]], y).tolist()
            res["coverage"][f"{mode}_90"] = coverage(q[:, :, qi[0.05]], q[:, :, qi[0.95]], y).tolist()

        ctrl = exp.get("control")
        if ctrl:
            # Cross-learning controls: groups of the same size and dynamics that carry no spatial
            # information about the target. Their gain over "uni" is cross-learning, and the gain of
            # "grp" over them is the part of rho that comes from the real neighbors.
            W = len(ctx)
            for mode in ctrl.get("modes", ["ctrl", "ctrl_shift"]):
                t0 = time.time()
                if mode == "ctrl":
                    # target i with the other stations taken from an independent run of the same field
                    sim2 = model.simulate(T, np.random.default_rng(200000 + seed))
                    ctx2, _, o2 = make_windows(sim2["Z"], L, horizons, stride, start=offset + L - 1)
                    assert np.array_equal(o2, origins)
                    groups = np.repeat(ctx2[:, None], n, axis=1)            # (W, target, L, n)
                    for i in range(n):
                        groups[:, i, :, i] = ctx[:, :, i]
                    q = runner.multivariate(groups.reshape(W * n, L, n), hmax)   # (W*n, n, Q, Hmax)
                    q = q.reshape(W, n, n, *q.shape[2:])
                    q = q[:, np.arange(n), np.arange(n)]                     # series i of group i
                elif mode == "ctrl_shift":
                    # one group per window: member j is station j at an origin k*j windows later,
                    # so members are days apart and independent; every member is a target
                    k = int(ctrl.get("shift_windows", 5))
                    if W <= k * (n - 1):
                        raise ValueError(f"ctrl_shift needs n_windows > {k * (n - 1)}")
                    idx = (np.arange(W)[:, None] + k * np.arange(n)[None]) % W   # (W, n)
                    xs = np.stack([ctx[idx[:, j], :, j] for j in range(n)], axis=-1)
                    qs = runner.multivariate(xs, hmax)                       # member j of group w
                    q = np.empty_like(qs)
                    q[idx, np.arange(n)[None]] = qs                          # back to (window, station)
                else:
                    raise ValueError(f"unknown control mode {mode}")
                t_chronos[mode] = time.time() - t0
                q = q[..., hidx]
                med = q[:, :, qi[0.5], :]
                res["mse"][mode] = sq(med).tolist()
                res["crps"][mode] = quantile_crps(np.moveaxis(q, 2, -1), lv, y).mean(0).tolist()

    res["seconds"] = {"sim": t_sim, "oracle": t_oracle, **{f"chronos_{k}": v for k, v in t_chronos.items()},
                      "total": time.time() - t_start}
    return res
