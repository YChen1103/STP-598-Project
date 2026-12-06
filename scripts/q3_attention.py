"""Q3: compare Chronos-2's group-attention weights with the optimal (kriging / Kalman) weights.

For each setting of a sweep (default: the regime map of configs/sweep_main.yaml) and a few seeds:
- optimal linear weights on the last p_opt lags of every station (Gaussian conditioning on the
  exact model covariance), summarised per (target i, source j): signed sum S_ij, absolute sum A_ij,
  and the share of negative weight mass on other stations (screening);
- Chronos-2 group-attention weights at the forecast tokens, per layer, averaged over heads,
  windows and forecast patches;
- R_grp with learned attention and with uniform pooling (all group members weighted equally).

    python scripts/q3_attention.py --device cuda
    python scripts/q3_attention.py --shard 0 --num-shards 4 --device cuda
    python scripts/q3_attention.py --aggregate
Output: results/q3/runs/<setting>/seed<k>.json, results/q3/summary.csv, results/q3/table.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stpsim.experiment import expand_settings, load_config, to_ide_config  # noqa: E402
from stpsim.oracles import KalmanOracle, OwnPastOracle, conditional_linear_predictor  # noqa: E402
from stpsim.simulator import IDEModel, make_windows  # noqa: E402

HORIZONS = [1, 6, 12, 24]
OPT_H = [1, 6]


def weight_summary(model, p, h):
    W, _ = conditional_linear_predictor(model, p, h)              # (n, p*n), time-major, oldest first
    n = model.n
    w = W.reshape(n, p, n)                                          # (target, lag block, source)
    S, A = w.sum(1), np.abs(w).sum(1)
    off = ~np.eye(n, dtype=bool)
    neg = np.clip(-w, 0, None).sum(1)
    neg_frac = float(neg[off].sum() / max(A[off].sum(), 1e-12))
    return S, A, neg_frac


def run(params, exp, seed, runner, p_opt, n_windows, per_head=False):
    t0 = time.time()
    cfg = to_ide_config(params)
    L, stride = int(exp["L"]), int(exp["stride"])
    hs = np.asarray(HORIZONS)
    hmax = int(hs.max())
    model = IDEModel.build(cfg, np.random.default_rng(seed))
    T = (L - 1) + stride * (n_windows - 1) + hmax + 1
    Z = model.simulate(T, np.random.default_rng(100000 + seed))["Z"]
    ctx, tgt, _ = make_windows(Z, L, hs, stride)
    y = tgt.transpose(0, 2, 1)
    n = model.n
    own, kal = OwnPastOracle(model, L, hs), KalmanOracle(model, L, hs)
    res = {"seed": seed, "params": params, "horizons": HORIZONS, "n_windows": len(ctx),
           "station_xy": model.station_xy.tolist(), "v": list(cfg.v),
           "theory": {"own": own.theory_mse.tolist(), "all": kal.theory_mse.tolist()},
           "opt": {}, "mse": {}}
    for h in OPT_H:
        S, A, nf = weight_summary(model, p_opt, h)
        res["opt"][str(h)] = {"S": S.tolist(), "A": A.tolist(), "neg_frac": nf}

    if runner is not None:
        from stpsim.attention import GroupAttentionProbe

        hidx = hs - 1
        med = int(np.argmin(np.abs(runner.levels - 0.5)))
        n_last = math.ceil(hmax / runner.patch_size)

        def mse(q):
            return ((q[..., hidx][:, :, med, :] - y) ** 2).mean(0).tolist()

        res["mse"]["uni"] = mse(runner.univariate(ctx, hmax))
        bs = runner.batch_size
        runner.batch_size = n                                       # one window per forward batch
        try:
            with GroupAttentionProbe(runner.pipe, "record", n_last, keep_heads=per_head) as pr:
                res["mse"]["grp"] = mse(runner.multivariate(ctx, hmax))
            shapes = {tuple(r.shape) for rec in pr.records for r in rec}
            if len(shapes) == 1 and next(iter(shapes))[0] == n_last and next(iter(shapes))[-2:] == (n, n):
                att = pr.stacked().numpy()                          # (layers, W, n_last, [heads,] n, n)
                if per_head:
                    res["attention_heads"] = att.mean(axis=(1, 2)).tolist()     # (layers, heads, n, n)
                    att = att.mean(axis=3)
                res["attention"] = att.mean(axis=(1, 2)).tolist()   # (layers, n, n)
                res["attention_by_patch"] = att.mean(axis=1).tolist()
            else:
                res["attention_error"] = f"unexpected record shapes {sorted(shapes)}"
            with GroupAttentionProbe(runner.pipe, "uniform", n_last):
                res["mse"]["uniform"] = mse(runner.multivariate(ctx, hmax))
        finally:
            runner.batch_size = bs
    res["seconds"] = time.time() - t0
    return res


def summarise(r):
    """Per-run scalars: rho (learned / uniform), attention-vs-optimal rank agreement, self share."""
    th_own, th_all = np.array(r["theory"]["own"]), np.array(r["theory"]["all"])
    G = (th_own - th_all).mean(0)
    out = {"G_th": G.tolist(), "G_rel": (G / th_own.mean(0)).tolist()}
    if "grp" in r["mse"]:
        uni = np.array(r["mse"]["uni"]).mean(0)
        for mode in ("grp", "uniform"):
            out[f"rho_{mode}"] = ((uni - np.array(r["mse"][mode]).mean(0)) / G).tolist()
    out["neg_frac"] = {h: r["opt"][h]["neg_frac"] for h in r["opt"]}
    if "attention" in r:
        att = np.array(r["attention"])                               # (layers, n, n)
        n = att.shape[1]
        off = ~np.eye(n, dtype=bool)
        out["self_share"] = att[:, np.arange(n), np.arange(n)].mean(1).tolist()
        out["spearman"] = {}
        for h in r["opt"]:
            A = np.array(r["opt"][h]["A"])
            rho_l = []
            for l in range(att.shape[0]):
                vals = [spearmanr(att[l, i, off[i]], A[i, off[i]]).statistic for i in range(n)]
                rho_l.append(float(np.nanmean(vals)))
            out["spearman"][h] = rho_l
    return out


def aggregate(out: Path):
    meta = json.load(open(out / "settings.json"))
    rows = []
    for d in sorted((out / "runs").iterdir()):
        rs = [json.load(open(p)) for p in sorted(d.glob("seed*.json"))]
        if not rs:
            continue
        ss = [summarise(r) for r in rs]
        p = meta["settings"][d.name]["params"]
        for a, h in enumerate(HORIZONS):
            row = {"setting_id": d.name, "wind_speed": p["wind_speed"], "eta_range": p["eta_range"], "h": h,
                   "n_seeds": len(rs), "G_rel": np.mean([s["G_rel"][a] for s in ss])}
            for mode in ("grp", "uniform"):
                if f"rho_{mode}" in ss[0]:
                    row[f"rho_{mode}"] = np.mean([s[f"rho_{mode}"][a] for s in ss])
            hk = str(h)
            if hk in ss[0]["neg_frac"]:
                row["neg_frac"] = np.mean([s["neg_frac"][hk] for s in ss])
                if "spearman" in ss[0]:
                    sp = np.array([s["spearman"][hk] for s in ss])           # (seeds, layers)
                    row["spearman_mean_layers"] = float(sp.mean())
                    row["spearman_best_layer"] = int(sp.mean(0).argmax())
                    row["spearman_best"] = float(sp.mean(0).max())
            if "self_share" in ss[0]:
                row["self_share_mean_layers"] = float(np.mean([s["self_share"] for s in ss]))
            rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    lines = [f"{'setting':<24}{'h':>3}{'G_rel':>7}{'rho':>8}{'rho_unif':>9}{'neg_frac':>9}{'spear':>7}{'self':>7}"]
    for r in rows:
        if r["h"] not in OPT_H:
            continue
        lines.append(f"{r['setting_id']:<24}{r['h']:>3}{r['G_rel']:>7.3f}{r.get('rho_grp', np.nan):>8.3f}"
                     f"{r.get('rho_uniform', np.nan):>9.3f}{r.get('neg_frac', np.nan):>9.3f}"
                     f"{r.get('spearman_mean_layers', np.nan):>7.3f}{r.get('self_share_mean_layers', np.nan):>7.3f}")
    # does screening (negative optimal weights) go with low rho? across settings with enough G
    for h in OPT_H:
        sel = [r for r in rows if r["h"] == h and r["G_rel"] >= 0.05 and "rho_grp" in r]
        if len(sel) >= 4:
            c = spearmanr([r["neg_frac"] for r in sel], [r["rho_grp"] for r in sel]).statistic
            lines.append(f"h={h}: Spearman(neg_frac, rho_grp) across {len(sel)} settings with G_rel >= 0.05: {c:.3f}")
    table = "\n".join(lines)
    (out / "table.txt").write_text(table + "\n")
    print(table)


def upwind_sets(xy, v, eps=0.02):
    """For target i: stations upwind (along-wind separation > eps) and downwind (< -eps)."""
    v = np.asarray(v, float)
    if np.linalg.norm(v) == 0:
        return None
    vh = v / np.linalg.norm(v)
    par = (xy[:, None, :] - xy[None, :, :]) @ vh          # par[i, j] > 0: j is upwind of i
    return par > eps, par < -eps


def head_scores(r, h):
    """Per (layer, head): mean over targets of Spearman(attention to neighbours, optimal |weight|),
    and the upwind share of attention; plus the upwind share of the optimal weights."""
    att = np.array(r["attention_heads"])                    # (layers, heads, n, n)
    A = np.array(r["opt"][str(h)]["A"])
    n = A.shape[0]
    off = ~np.eye(n, dtype=bool)
    Lh = att.shape[:2]
    sp = np.full(Lh, np.nan)
    for l in range(Lh[0]):
        for k in range(Lh[1]):
            sp[l, k] = np.nanmean([spearmanr(att[l, k, i, off[i]], A[i, off[i]]).statistic for i in range(n)])
    out = {"spearman": sp}
    sets = upwind_sets(np.array(r["station_xy"]), r["v"])
    if sets is not None:
        up, down = sets
        ok = up.any(1) & down.any(1)
        def share(Wm):
            return np.mean([Wm[..., i, up[i]].sum(-1) / Wm[..., i, off[i]].sum(-1) for i in np.where(ok)[0]], axis=0)
        out["att_upwind"] = share(att)                     # (layers, heads)
        out["opt_upwind"] = float(share(A))
        out["chance_upwind"] = float(np.mean([up[i].sum() / off[i].sum() for i in np.where(ok)[0]]))
    return out


def aggregate_heads(out: Path):
    """Pick the best (layer, head) on even seeds, evaluate it on odd seeds (avoids selection bias)."""
    lines = [f"{'setting':<24}{'h':>3}{'best(l,hd)':>11}{'sp_sel':>8}{'sp_eval':>8}{'sp_all':>8}"
             f"{'att_up':>8}{'best_up':>8}{'opt_up':>8}{'chance':>8}"]
    for d in sorted((out / "runs").iterdir()):
        rs = [json.load(open(p)) for p in sorted(d.glob("seed*.json"))]
        rs = [r for r in rs if "attention_heads" in r]
        if len(rs) < 2:
            continue
        for h in OPT_H:
            sc = [head_scores(r, h) for r in rs]
            sel = np.nanmean([s["spearman"] for r, s in zip(rs, sc) if r["seed"] % 2 == 0], axis=0)
            ev = np.nanmean([s["spearman"] for r, s in zip(rs, sc) if r["seed"] % 2 == 1], axis=0)
            l, k = np.unravel_index(np.nanargmax(sel), sel.shape)
            row = f"{d.name:<24}{h:>3}{f'({l},{k})':>11}{sel[l, k]:>8.3f}{ev[l, k]:>8.3f}" \
                  f"{np.nanmean([s['spearman'] for s in sc]):>8.3f}"
            if "att_upwind" in sc[0]:
                au = np.mean([s["att_upwind"] for s in sc], axis=0)
                row += f"{au.mean():>8.3f}{au[l, k]:>8.3f}{np.mean([s['opt_upwind'] for s in sc]):>8.3f}" \
                       f"{np.mean([s['chance_upwind'] for s in sc]):>8.3f}"
            lines.append(row)
    lines.append("sp_*: Spearman(attention, optimal |weight|) over neighbours, averaged over targets; "
                 "sel = even seeds (head chosen here), eval = odd seeds; sp_all = mean over all heads. "
                 "att_up / best_up: share of neighbour attention on upwind stations (all heads / chosen head); "
                 "opt_up: same share for the optimal weights; chance: share of neighbours that are upwind.")
    table = "\n".join(lines)
    (out / "table_heads.txt").write_text(table + "\n")
    print(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "sweep_main.yaml"))
    ap.add_argument("--sweep", default="regime")
    ap.add_argument("--out", default=str(ROOT / "results" / "q3"))
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--n-windows", type=int, default=50)
    ap.add_argument("--p-opt", type=int, default=48)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--no-chronos", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--per-head", action="store_true", help="also store per-head attention (layers, heads, n, n)")
    ap.add_argument("--only", default=None, help="comma-separated setting ids to run")
    ap.add_argument("--aggregate-heads", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.aggregate:
        aggregate(out)
        return
    if args.aggregate_heads:
        aggregate_heads(out)
        return
    cfg = load_config(args.config)
    settings = {k: v for k, v in expand_settings(cfg).items() if args.sweep in v["sweeps"]}
    if args.only:
        keep = set(args.only.split(","))
        settings = {k: v for k, v in settings.items() if k in keep}
    (out / "runs").mkdir(parents=True, exist_ok=True)
    if args.shard == 0:
        json.dump({"settings": settings, "args": vars(args)}, open(out / "settings.json", "w"), indent=1)
    s0, s1 = map(int, args.seeds.split("-"))
    jobs = [(sid, s) for sid in settings for s in range(s0, s1 + 1)]
    jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    todo = [(sid, s) for sid, s in jobs if not (out / "runs" / sid / f"seed{s}.json").exists()]
    print(f"{len(settings)} settings; shard {args.shard}/{args.num_shards}: {len(todo)} runs to do", flush=True)
    runner = None
    if todo and not args.no_chronos:
        from stpsim.chronos_runner import ChronosRunner
        runner = ChronosRunner(args.model, device=args.device)
    t_start = time.time()
    for k, (sid, s) in enumerate(todo):
        r = run(settings[sid]["params"], cfg["experiment"], s, runner, args.p_opt, args.n_windows, args.per_head)
        path = out / "runs" / sid / f"seed{s}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(r, open(path, "w"))
        print(f"[{k + 1}/{len(todo)}] {sid} seed{s}: {r['seconds']:.1f}s | elapsed {(time.time() - t_start) / 60:.1f} min"
              + (f" | {r['attention_error']}" if "attention_error" in r else ""), flush=True)
    if args.num_shards == 1:
        aggregate(out)
        if args.per_head:
            aggregate_heads(out)


if __name__ == "__main__":
    main()
