"""H1 sweep: rho against the advective lag tau (set by station distance), with and without
aligning the upwind series by tau.

    python scripts/run_h1.py --device cuda                       # 5 taus x 20 seeds
    python scripts/run_h1.py --shard 0 --num-shards 4 --device cuda
    python scripts/run_h1.py --aggregate                         # summary only

Output: results/h1/runs/tau<k>/seed<s>.json, results/h1/summary.csv, results/h1/table.txt
rho = mean_seeds[R_uni - R_mode] / G_theory over the downwind (B) stations; G is exact.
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

from stpsim.h1 import H1Config, H1Setting, run_h1_one  # noqa: E402

TAUS = [4, 8, 16, 24, 32]
HORIZONS = [1, 6, 12, 24]


def aggregate(out: Path):
    rows = []
    for d in sorted((out / "runs").glob("tau*"), key=lambda p: int(p.name[3:])):
        rs = [json.load(open(p)) for p in sorted(d.glob("seed*.json"))]
        if not rs:
            continue
        tau = rs[0]["tau"]

        def m(key, sub):
            return np.array([np.mean(r[key][sub], axis=0) for r in rs])   # (seeds, H)

        G = m("theory", "own") - m("theory", "all")
        has = "grp" in rs[0]["mse"]
        for a, h in enumerate(rs[0]["horizons"]):
            row = {"tau": tau, "tau_over_patch": tau / 16, "h": h, "n_seeds": len(rs),
                   "R_own_th": m("theory", "own")[:, a].mean(), "R_all_th": m("theory", "all")[:, a].mean(),
                   "G_th": G[:, a].mean(), "G_rel": G[:, a].mean() / m("theory", "own")[:, a].mean()}
            if has:
                uni = m("mse", "uni")[:, a]
                for mode in ("grp", "aligned"):
                    x = m("mse", mode)[:, a]
                    row[f"R_{mode}"] = x.mean()
                    row[f"rho_{mode}"] = (uni - x).mean() / G[:, a].mean()
                    per = (uni - x) / G[:, a]
                    row[f"se_{mode}"] = per.std(ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else float("nan")
                row["R_uni"] = uni.mean()
            rows.append(row)
    if not rows:
        print("no runs yet")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    lines = [f"{'tau':>4}{'h':>4}{'seeds':>6}{'G_th':>8}{'G_rel':>7}{'rho_grp':>9}{'se':>7}{'rho_align':>10}{'se':>7}"]
    for r in rows:
        lines.append(f"{r['tau']:>4}{r['h']:>4}{r['n_seeds']:>6}{r['G_th']:>8.3f}{r['G_rel']:>7.3f}"
                     f"{r.get('rho_grp', np.nan):>9.3f}{r.get('se_grp', np.nan):>7.3f}"
                     f"{r.get('rho_aligned', np.nan):>10.3f}{r.get('se_aligned', np.nan):>7.3f}")
    table = "\n".join(lines)
    (out / "table.txt").write_text(table + "\n")
    print(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "h1"))
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--taus", default=",".join(map(str, TAUS)))
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--n-windows", type=int, default=200)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--no-chronos", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.aggregate:
        aggregate(out)
        return
    taus = [int(t) for t in args.taus.split(",")]
    s0, s1 = map(int, args.seeds.split("-"))
    jobs = [(t, s) for t in taus for s in range(s0, s1 + 1)]
    jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    todo = [(t, s) for t, s in jobs if not (out / "runs" / f"tau{t}" / f"seed{s}.json").exists()]
    print(f"{len(jobs)} runs in shard {args.shard}/{args.num_shards}, {len(todo)} to do", flush=True)
    runner = None
    if todo and not args.no_chronos:
        from stpsim.chronos_runner import ChronosRunner
        runner = ChronosRunner(args.model, device=args.device, batch_size=args.batch_size)
    cfg, settings, t_start = H1Config(), {}, time.time()
    for k, (tau, s) in enumerate(todo):
        if tau not in settings:
            settings[tau] = H1Setting(tau, cfg, args.L, HORIZONS)
        res = run_h1_one(settings[tau], s, args.n_windows, args.stride, max(TAUS), runner)
        path = out / "runs" / f"tau{tau}" / f"seed{s}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(path, "w"))
        el = time.time() - t_start
        print(f"[{k + 1}/{len(todo)}] tau {tau} seed {s}: {res['seconds_total']:.1f}s | elapsed {el / 60:.1f} min",
              flush=True)
    if args.num_shards == 1:
        aggregate(out)


if __name__ == "__main__":
    main()
