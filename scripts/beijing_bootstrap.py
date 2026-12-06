"""Block-bootstrap uncertainty for the share rho measured on Beijing (Section 4.4, Appendix D).

Uses the saved Beijing forecasts (summaries/beijing/forecasts.npz): squared errors per test
origin, site and horizon. Each replicate resamples blocks of consecutive test origins with replacement,
recomputes every MSE and then
    rho = (R_chronos_uni - R_chronos_X) / (R_AR - R_VAR),   X = grp or grp_wind.

    python scripts/beijing_bootstrap.py [--block 7] [--reps 4000]
Writes summaries/beijing/bootstrap.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "summaries" / "beijing" / "forecasts.npz"
OUT = ROOT / "summaries" / "beijing" / "bootstrap.json"
H = [1, 6, 12, 24]
KEYS = ["ar_own", "var_yw", "chronos_uni", "chronos_grp", "chronos_grp_wind"]


def load():
    d = np.load(NPZ, allow_pickle=True)
    Y = d["Y"]
    ok = ~np.isnan(Y)
    E = {}
    for k in KEYS:
        e = (d[f"mean_{k}"].astype(float) - Y) ** 2
        e[~ok] = 0.0
        E[k] = e
    return E, ok


def rho(E, ok, idx):
    n = ok[idx].sum((0, 1))
    R = {k: E[k][idx].sum((0, 1)) / n for k in KEYS}
    G = R["ar_own"] - R["var_yw"]
    return {"grp": (R["chronos_uni"] - R["chronos_grp"]) / G,
            "grp_wind": (R["chronos_uni"] - R["chronos_grp_wind"]) / G}


def bootstrap(E, ok, block, reps, seed=0):
    T = ok.shape[0]
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    out = {"grp": [], "grp_wind": []}
    for _ in range(reps):
        starts = rng.integers(0, T - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        r = rho(E, ok, idx)
        for k in out:
            out[k].append(r[k])
    return {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--reps", type=int, default=4000)
    args = ap.parse_args()
    E, ok = load()
    point = rho(E, ok, np.arange(ok.shape[0]))
    res = {"block_days": args.block, "reps": args.reps, "horizons": H, "point": {}, "se": {}, "ci95": {},
           "sensitivity": {}}
    B = bootstrap(E, ok, args.block, args.reps)
    for k in B:
        res["point"][k] = point[k].round(4).tolist()
        res["se"][k] = B[k].std(0).round(4).tolist()
        res["ci95"][k] = np.percentile(B[k], [2.5, 97.5], axis=0).T.round(4).tolist()
    for blk in (1, 14):
        Bs = bootstrap(E, ok, blk, args.reps, seed=1)
        res["sensitivity"][f"block_{blk}"] = {k: np.percentile(Bs[k], [2.5, 97.5], axis=0).T.round(4).tolist()
                                              for k in Bs}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    for k in ("grp", "grp_wind"):
        for j, h in enumerate(H[:2]):
            lo, hi = res["ci95"][k][j]
            print(f"{k:9s} h={h}: rho {res['point'][k][j]:.3f}  se {res['se'][k][j]:.3f}  95% [{lo:.2f}, {hi:.2f}]")
    for blk, v in res["sensitivity"].items():
        print(blk, {k: [[round(x, 2) for x in v[k][j]] for j in range(2)] for k in v})


if __name__ == "__main__":
    main()
