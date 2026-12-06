"""Beijing real-data analysis (Q4): EDA, space-time covariance fits, lead-lag by wind regime,
and a rolling forecast comparison of classical methods and Chronos-2.

    python scripts/beijing_run.py --download --device cuda
    python scripts/beijing_run.py --no-chronos          # classical parts only (CPU)

Outputs in results/beijing/: eda.json, covariance.json, leadlag.json, metrics.csv,
table.txt, forecasts.npz, figures/*.png
Target: y = log(1 + PM2.5). Train: 2013-03 to 2016-02 (deseasonalising, covariances, AR / VAR /
kriging fits). Test: forecast origins every 24 h from 2016-03 to 2017-02, horizons 1, 6, 12, 24 h.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stpsim import beijing as bj  # noqa: E402
from stpsim import classical as cl  # noqa: E402
from stpsim.metrics import coverage, gaussian_crps, quantile_crps  # noqa: E402

HORIZONS = [1, 6, 12, 24]
Z80, Z90 = 1.2815515655446004, 1.6448536269514722


def gaussian_scores(mean, var, y):
    sd = np.sqrt(var)
    m = ~np.isnan(y)
    yy = np.where(m, y, 0.0)
    out = {
        "mse": np.where(m, (mean - yy) ** 2, np.nan),
        "mae": np.where(m, np.abs(mean - yy), np.nan),
        "crps": np.where(m, gaussian_crps(mean, sd, yy), np.nan),
        "cov80": np.where(m, ((yy >= mean - Z80 * sd) & (yy <= mean + Z80 * sd)).astype(float), np.nan),
        "cov90": np.where(m, ((yy >= mean - Z90 * sd) & (yy <= mean + Z90 * sd)).astype(float), np.nan),
    }
    return out


def quantile_scores(q, levels, y):
    """q: (W, n, Q, H)."""
    m = ~np.isnan(y)
    yy = np.where(m, y, 0.0)
    levels = np.asarray(levels, dtype=float)
    li = {t: int(np.argmin(np.abs(levels - t))) for t in (0.05, 0.1, 0.5, 0.9, 0.95)}
    has90 = abs(levels[li[0.05]] - 0.05) < 1e-6 and abs(levels[li[0.95]] - 0.95) < 1e-6
    med = q[:, :, li[0.5], :]
    out = {
        "mse": np.where(m, (med - yy) ** 2, np.nan),
        "mae": np.where(m, np.abs(med - yy), np.nan),
        "crps": np.where(m, quantile_crps(np.moveaxis(q, 2, -1), levels, yy), np.nan),
        "cov80": np.where(m, ((yy >= q[:, :, li[0.1], :]) & (yy <= q[:, :, li[0.9], :])).astype(float), np.nan),
        "cov90": (np.where(m, ((yy >= q[:, :, li[0.05], :]) & (yy <= q[:, :, li[0.95], :])).astype(float), np.nan)
                  if has90 else np.full(yy.shape, np.nan)),
    }
    return out, med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "beijing"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "beijing"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--no-chronos", action="store_true")
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--p-joint", type=int, default=24, help="lags of all stations used by VAR / kriging")
    ap.add_argument("--pmax-ar", type=int, default=48)
    ap.add_argument("--cov-maxlag", type=int, default=48, help="lags used to fit parametric covariances")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ------------------------------------------------------------ data
    if args.download:
        bj.download(args.data)
    P = bj.load(args.data)
    y, n, T = P.y, P.n, len(P.time)
    train = P.train_mask
    xy = bj.xy_km(P.stations)
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))

    X = cl.harmonic_design(P.time)
    ds = cl.Deseasonaliser().fit(y, X, train)
    mu = ds.mean(X)
    e = y - mu
    r2 = [float(1 - np.nanvar(e[train, i]) / np.nanvar(y[train, i])) for i in range(n)]

    pm_tr, pm_te = P.pm25[train], P.pm25[~train]
    eda = {
        "stations": P.stations, "xy_km": xy.tolist(), "T": T,
        "time_range": [str(P.time[0]), str(P.time[-1])],
        "n_train_hours": int(train.sum()), "n_test_hours": int((~train).sum()),
        "pm25_mean_train": np.nanmean(pm_tr, 0).tolist(), "pm25_mean_test": np.nanmean(pm_te, 0).tolist(),
        "pm25_median_all": np.nanmedian(P.pm25, 0).tolist(),
        "pm25_p95_all": np.nanpercentile(P.pm25, 95, axis=0).tolist(),
        "raw_missing_frac": P.raw_missing_frac.tolist(), "filled_frac": P.filled_frac.tolist(),
        "remaining_missing_frac": np.isnan(y).mean(0).tolist(),
        "harmonic_r2_train": r2,
        "distance_km": {"min": float(D[D > 0].min()), "median": float(np.median(D[D > 0])), "max": float(D.max())},
        "lag0_corr_y": np.ma.corrcoef(np.ma.masked_invalid(y).T).filled(np.nan).tolist(),
        "wind_speed_mean_ms": float(np.nanmean(P.wspm)),
    }

    # ------------------------------------------------------------ covariances (train)
    hmax = max(HORIZONS)
    K = max(args.cov_maxlag, args.p_joint + hmax, args.pmax_ar + hmax) + 1
    C_emp = cl.empirical_cross_cov(e[train], K)
    fits = {name: cl.fit_cov_model(name, C_emp, D, args.cov_maxlag) for name in cl.MODELS}
    cov = {"time_asymmetry_index": cl.time_asymmetry(C_emp[: args.cov_maxlag + 1]),
           "fits": fits,
           "empirical": {"lags": list(range(args.cov_maxlag + 1)),
                         "distance_km": D[np.triu_indices(n)].tolist(),
                         "cov_sym": [(0.5 * (C_emp[k] + C_emp[k].T))[np.triu_indices(n)].tolist()
                                     for k in range(args.cov_maxlag + 1)]}}

    # ------------------------------------------------------------ lead-lag by wind regime (all data)
    leadlag = cl.lead_lag_by_regime(e, P.u, P.v, xy)
    leadlag["stations"] = P.stations

    # ------------------------------------------------------------ forecasts
    P_need = max(args.pmax_ar, args.p_joint)
    origins = bj.test_origins(P, stride=args.stride, need=P_need, L=args.L, hmax=hmax)
    W = len(origins)
    hs = np.asarray(HORIZONS)
    Y = np.stack([y[origins + h] for h in hs], axis=2)                      # (W, n, H)
    MU = np.stack([mu[origins + h] for h in hs], axis=2)
    ewin = np.stack([e[t0 - P_need + 1: t0 + 1] for t0 in origins])         # (W, P_need, n)

    means, scores = {}, {}
    # persistence, with the train h-step error variance
    var_pers = np.stack([np.nanvar(y[train][h:] - y[train][:-h], axis=0) for h in hs], axis=1)
    means["persistence"] = np.repeat(y[origins][:, :, None], len(hs), axis=2)
    scores["persistence"] = gaussian_scores(means["persistence"], var_pers[None], Y)
    # seasonal mean
    means["seasonal_mean"] = MU
    scores["seasonal_mean"] = gaussian_scores(MU, np.diag(C_emp[0])[None, :, None] + 0 * MU, Y)
    # own-past AR (Durbin-Levinson / Yule-Walker)
    ar = cl.OwnPastLinear(C_emp, HORIZONS, args.pmax_ar, int(train.sum()))
    means["ar_own"] = MU + ar.forecast(ewin)
    scores["ar_own"] = gaussian_scores(means["ar_own"], ar.mse[None], Y)
    # VAR via multivariate Yule-Walker
    var_model = cl.JointLinear(C_emp, args.p_joint, HORIZONS)
    means["var_yw"] = MU + var_model.forecast(ewin)
    scores["var_yw"] = gaussian_scores(means["var_yw"], var_model.mse[None], Y)
    # space-time kriging with fitted parametric covariances
    for name, fit in fits.items():
        Cm = cl.model_cross_cov(name, fit["theta"], D, args.p_joint + hmax)
        km = cl.JointLinear(Cm, args.p_joint, HORIZONS)
        means[f"kriging_{name}"] = MU + km.forecast(ewin)
        scores[f"kriging_{name}"] = gaussian_scores(means[f"kriging_{name}"], km.mse[None], Y)

    timings = {"classical_s": time.time() - t_start}
    if not args.no_chronos:
        from stpsim.chronos_runner import ChronosRunner

        runner = ChronosRunner(args.model, device=args.device, batch_size=args.batch_size)
        ctx = np.stack([y[t0 - args.L + 1: t0 + 1] for t0 in origins])     # (W, L, n), NaN allowed
        wind = np.stack([np.stack([np.nanmean(P.u[t0 - args.L + 1: t0 + 1], axis=1),
                                   np.nanmean(P.v[t0 - args.L + 1: t0 + 1], axis=1)], axis=1)
                         for t0 in origins])                                 # (W, L, 2) network-mean wind
        hidx = hs - 1
        t0c = time.time()
        for name, fn in [
            ("chronos_uni", lambda: runner.univariate(ctx, hmax)),
            ("chronos_grp", lambda: runner.multivariate(ctx, hmax)),
            ("chronos_grp_wind", lambda: runner.multivariate(ctx, hmax, past_cov=wind)),
        ]:
            q = fn()[..., hidx]
            scores[name], means[name] = quantile_scores(q, runner.levels, Y)
        timings["chronos_s"] = time.time() - t0c

    # ------------------------------------------------------------ summaries
    rows = []
    for meth, sc in scores.items():
        for a, h in enumerate(HORIZONS):
            for i, st in enumerate(P.stations + ["ALL"]):
                sl = (slice(None), i, a) if st != "ALL" else (slice(None), slice(None), a)
                rows.append({"method": meth, "h": h, "station": st,
                             **{k: float(np.nanmean(v[sl])) for k, v in sc.items()},
                             "n": int(np.sum(~np.isnan(sc["mse"][sl])))})
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def overall(meth, key):
        return np.array([np.nanmean(scores[meth][key][:, :, a]) for a in range(len(HORIZONS))])

    lines = [f"Beijing, W = {W} origins x {n} stations, horizons {HORIZONS}; log(1+PM2.5) scale",
             f"{'method':<20}" + "".join(f"{'MSE h=' + str(h):>11}" for h in HORIZONS)
             + "".join(f"{'CRPS h=' + str(h):>12}" for h in HORIZONS) + f"{'cov80 h=1':>11}"]
    for meth in scores:
        lines.append(f"{meth:<20}" + "".join(f"{v:>11.4f}" for v in overall(meth, "mse"))
                     + "".join(f"{v:>12.4f}" for v in overall(meth, "crps"))
                     + f"{overall(meth, 'cov80')[0]:>11.3f}")
    rho = None
    if "chronos_grp" in scores:
        G = overall("ar_own", "mse") - overall("var_yw", "mse")
        gain = overall("chronos_uni", "mse") - overall("chronos_grp", "mse")
        gain_w = overall("chronos_uni", "mse") - overall("chronos_grp_wind", "mse")
        rho = {"G_proxy": G.tolist(), "gain_grp": gain.tolist(), "rho_grp": (gain / G).tolist(),
               "gain_grp_wind": gain_w.tolist(), "rho_grp_wind": (gain_w / G).tolist()}
        lines.append("G_proxy = MSE(ar_own) - MSE(var_yw): " + ", ".join(f"{g:.4f}" for g in G))
        lines.append("rho_real (grouped)      : " + ", ".join(f"{r:.3f}" for r in gain / G))
        lines.append("rho_real (grouped+wind) : " + ", ".join(f"{r:.3f}" for r in gain_w / G))
    lines.append(f"time asymmetry index of empirical cross-covariance: {cov['time_asymmetry_index']:.3f}")
    for name, fit in fits.items():
        lines.append(f"{name} fit: rmse {fit['rmse']:.4f}, " + ", ".join(f"{k}={v:.4g}" for k, v in fit["params"].items()))
    for r in ("N", "S", "E", "W"):
        ll = leadlag[r]
        if "advection_kmh" in ll:
            lines.append(f"wind {r}: {ll['hours']} h, mean wind toward (km/h) {np.round(ll['mean_wind_toward_kmh'], 1).tolist()}, "
                         f"fitted advection (km/h) {np.round(ll['advection_kmh'], 1).tolist()}, "
                         f"median |peak lag| {ll['median_abs_peak_lag_h']:.1f} h, {len(ll['pairs'])} pairs")
    timings["total_s"] = time.time() - t_start
    lines.append("timings (s): " + ", ".join(f"{k} {v:.0f}" for k, v in timings.items()))
    table = "\n".join(lines)
    print(table)
    (out / "table.txt").write_text(table + "\n")

    json.dump(eda, open(out / "eda.json", "w"), indent=1)
    json.dump(cov, open(out / "covariance.json", "w"), indent=1)
    json.dump(leadlag, open(out / "leadlag.json", "w"), indent=1)
    json.dump({"rho": rho, "timings": timings, "args": vars(args), "W": W,
               "ar_orders": ar.p}, open(out / "summary.json", "w"), indent=1)
    np.savez_compressed(out / "forecasts.npz", origins=origins, time=P.time[origins].astype(str), Y=Y,
                        **{f"mean_{k}": v for k, v in means.items()})
    make_figures(out, P, xy, D, cov, leadlag, scores)


def make_figures(out, P, xy, D, cov, leadlag, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = out / "figures"
    # station map
    plt.figure(figsize=(5, 5))
    plt.scatter(xy[:, 0], xy[:, 1], c="k", s=15)
    for (x, yv), s in zip(xy, P.stations):
        plt.annotate(s, (x, yv), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("east (km)"); plt.ylabel("north (km)"); plt.gca().set_aspect("equal")
    plt.tight_layout(); plt.savefig(fig / "stations.png", dpi=200); plt.close()

    # empirical vs fitted covariance against distance at a few lags
    from stpsim.classical import MODELS
    iu = np.triu_indices(len(xy))
    d = D[iu]
    plt.figure(figsize=(6, 4))
    grid = np.linspace(0, d.max(), 100)
    for k, col in zip([0, 6, 24], ["C0", "C1", "C2"]):
        c = np.array(cov["empirical"]["cov_sym"][k])
        sel = d > 0
        plt.scatter(d[sel], c[sel], s=8, color=col, label=f"empirical, lag {k} h")
        for name, ls in [("separable", "--"), ("gneiting", "-")]:
            f = MODELS[name][0]
            plt.plot(grid, f(grid + 1e-9, np.full_like(grid, float(k)), cov["fits"][name]["theta"]), ls, color=col,
                     lw=1, label=f"{name}, lag {k} h" if k == 0 else None)
    plt.xlabel("distance (km)"); plt.ylabel("covariance of residual log PM2.5")
    plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(fig / "covariance_fit.png", dpi=200); plt.close()

    # lead-lag: peak lag against along-wind distance, by regime
    plt.figure(figsize=(6, 4))
    for r, col in zip(["N", "S", "E", "W"], ["C0", "C1", "C2", "C3"]):
        ll = leadlag[r]
        if "advection_kmh" not in ll:
            continue
        v = np.array(ll["mean_wind_toward_kmh"]); vh = v / max(np.linalg.norm(v), 1e-9)
        par = [(xy[p["i"]] - xy[p["j"]]) @ vh for p in ll["pairs"]]
        lag = [p["peak_lag_h"] for p in ll["pairs"]]
        plt.scatter(par, lag, s=10, color=col, label=f"wind from {r} ({ll['hours']} h)")
    plt.axhline(0, color="gray", lw=0.5); plt.axvline(0, color="gray", lw=0.5)
    plt.xlabel("along-wind separation of the pair (km)"); plt.ylabel("peak lag of cross-correlation (h)")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(fig / "leadlag.png", dpi=200); plt.close()

    # MSE by horizon
    plt.figure(figsize=(6, 4))
    for meth, sc in scores.items():
        m = [np.nanmean(sc["mse"][:, :, a]) for a in range(len(HORIZONS))]
        plt.plot(HORIZONS, m, marker="o", label=meth)
    plt.xlabel("horizon (h)"); plt.ylabel("MSE of log(1+PM2.5)")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(fig / "mse_by_horizon.png", dpi=200); plt.close()


if __name__ == "__main__":
    main()
