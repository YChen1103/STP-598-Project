"""Summarise a sweep: one row per (setting, horizon) in results/<name>/summary.csv.

    python scripts/aggregate.py results/main

rho = mean_seeds[ mean_stations(R_uni - R_grp) ] / mean_seeds[ mean_stations(G_theory) ]
The denominator uses the exact G, so it carries no Monte Carlo noise. rho_se is the
standard error of the per-seed ratios. Rows with G_rel = G / R_own below 0.05 are
flagged: there is too little spatial information for rho to be read.

If the runs carry the cross-learning controls (experiment.control in the config), rho splits as
rho = rho_cross + rho_spatial with rho_cross = (R_uni - R_ctrl) / G and rho_spatial = (R_ctrl - R_grp) / G.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SMALL_G = 0.05


def main(root: str):
    root = Path(root)
    meta = json.load(open(root / "settings.json"))
    settings = meta["settings"]
    runs = defaultdict(list)
    for p in sorted((root / "runs").glob("*/seed*.json")):
        r = json.load(open(p))
        runs[r["setting_id"]].append(r)

    rows = []
    for sid, rs in runs.items():
        hs = rs[0]["horizons"]
        has_chronos = "grp" in rs[0]["mse"]

        def m(key, sub):                                   # (seeds, H): station mean
            return np.array([np.mean(r[key][sub], axis=0) for r in rs])

        th_own, th_all = m("theory", "own"), m("theory", "all")
        G = th_own - th_all
        lag = np.array([np.nanmedian(r["upwind_lag"]) if np.any(np.isfinite(r["upwind_lag"])) else np.nan
                        for r in rs])
        p = settings[sid]["params"]
        for a, h in enumerate(hs):
            row = {
                "setting_id": sid,
                "sweeps": "+".join(settings[sid]["sweeps"]),
                "wind_speed": p["wind_speed"], "eta_range": p["eta_range"],
                "noise_ratio": p["noise_ratio"], "n_distractors": p["n_distractors"],
                "h": h, "n_seeds": len(rs),
                "upwind_lag_median": float(np.nanmedian(lag)) if np.any(np.isfinite(lag)) else float("inf"),
                "R_own_th": th_own[:, a].mean(), "R_all_th": th_all[:, a].mean(),
                "R_own": m("mse", "own")[:, a].mean(), "R_all": m("mse", "all")[:, a].mean(),
                "G_th": G[:, a].mean(), "G_rel": G[:, a].mean() / th_own[:, a].mean(),
                "crps_all": m("crps", "all")[:, a].mean(),
                "cov80_all": m("coverage", "all_80")[:, a].mean(),
            }
            if has_chronos:
                uni, grp = m("mse", "uni")[:, a], m("mse", "grp")[:, a]
                per_seed = (uni - grp) / G[:, a]
                row.update({
                    "R_uni": uni.mean(), "R_grp": grp.mean(),
                    "rho": (uni - grp).mean() / G[:, a].mean(),
                    "rho_se": per_seed.std(ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else float("nan"),
                    "temporal_gap": uni.mean() - th_own[:, a].mean(),
                    "crps_uni": m("crps", "uni")[:, a].mean(), "crps_grp": m("crps", "grp")[:, a].mean(),
                    "cov80_uni": m("coverage", "uni_80")[:, a].mean(), "cov80_grp": m("coverage", "grp_80")[:, a].mean(),
                })
            for c in ("ctrl", "ctrl_shift"):                   # cross-learning controls
                if has_chronos and c in rs[0]["mse"]:
                    uni, grp, ctl = m("mse", "uni")[:, a], m("mse", "grp")[:, a], m("mse", c)[:, a]
                    sp, cl = (ctl - grp) / G[:, a], (uni - ctl) / G[:, a]
                    se = (lambda x: x.std(ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else float("nan"))
                    row.update({
                        f"R_{c}": ctl.mean(),
                        f"rho_spatial_{c}": (ctl - grp).mean() / G[:, a].mean(), f"rho_spatial_{c}_se": se(sp),
                        f"rho_cross_{c}": (uni - ctl).mean() / G[:, a].mean(), f"rho_cross_{c}_se": se(cl),
                    })
            if "ar_proxy" in rs[0]["mse"]:
                arp, varp = m("mse", "ar_proxy")[:, a], m("mse", "var_proxy")[:, a]
                row.update({"R_ar_proxy": arp.mean(), "R_var_proxy": varp.mean(),
                            "G_proxy": arp.mean() - varp.mean()})
                if has_chronos:
                    row["rho_proxy"] = (row["R_uni"] - row["R_grp"]) / row["G_proxy"]
            row["small_G"] = bool(row["G_rel"] < SMALL_G)
            rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    print(f"{len(runs)} settings, {sum(len(v) for v in runs.values())} runs -> {root / 'summary.csv'}")
    has_proxy = any("rho_proxy" in r for r in rows)
    has_ctrl = any("rho_spatial_ctrl" in r for r in rows)
    print(f"{'setting':<28}{'h':>4}{'seeds':>6}{'lag':>7}{'G_th':>8}{'G_rel':>7}{'rho':>10}{'se':>10}"
          + (f"{'G_proxy':>9}{'rho_proxy':>10}" if has_proxy else "")
          + (f"{'rho_sp':>8}{'se':>7}{'rho_cl':>8}{'sp_shift':>9}{'cl_shift':>9}" if has_ctrl else ""))
    for r in rows:
        rho = r.get("rho", float("nan"))
        se = r.get("rho_se", float("nan"))
        flag = "  small G" if r["small_G"] else ""
        print(f"{r['setting_id']:<28}{r['h']:>4}{r['n_seeds']:>6}{r['upwind_lag_median']:>7.1f}"
              f"{r['G_th']:>8.3f}{r['G_rel']:>7.3f}{rho:>10.3g}{se:>10.3g}"
              + (f"{r.get('G_proxy', float('nan')):>9.3f}{r.get('rho_proxy', float('nan')):>10.3g}" if has_proxy else "")
              + (f"{r.get('rho_spatial_ctrl', float('nan')):>8.3f}{r.get('rho_spatial_ctrl_se', float('nan')):>7.3f}"
                 f"{r.get('rho_cross_ctrl', float('nan')):>8.3f}{r.get('rho_spatial_ctrl_shift', float('nan')):>9.3f}"
                 f"{r.get('rho_cross_ctrl_shift', float('nan')):>9.3f}" if has_ctrl else "")
              + flag)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/main")
