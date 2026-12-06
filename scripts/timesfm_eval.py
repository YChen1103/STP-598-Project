"""TimesFM 2.5 univariate as a second foundation model (proposal baseline).

A) Beijing: same origins, horizons and scores as scripts/beijing_run.py; compared with chronos_uni.
B) Synthetic: three regime-map settings x 20 seeds, same data as the main sweep (same seeds);
   the temporal gap R_uni - R_own of TimesFM next to Chronos-2's (read from results/main).

    python scripts/timesfm_eval.py --device cuda
Outputs: results/beijing/timesfm_metrics.csv, results/timesfm/table.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from beijing_run import HORIZONS, quantile_scores  # noqa: E402
from stpsim import beijing as bj  # noqa: E402
from stpsim.experiment import expand_settings, load_config, to_ide_config  # noqa: E402
from stpsim.oracles import OwnPastOracle  # noqa: E402
from stpsim.simulator import IDEModel, make_windows  # noqa: E402
from stpsim.timesfm_runner import TimesFMRunner  # noqa: E402

SYN_SETTINGS = ["v0.05_phi0.1_nsr0.1_k0", "v0.2_phi0.1_nsr0.1_k0", "v0.02_phi0.2_nsr0.1_k0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "beijing"))
    ap.add_argument("--model", default="google/timesfm-2.5-200m-pytorch")
    ap.add_argument("--random-init", action="store_true", help="offline code check only")
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--skip-beijing", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "timesfm"))
    ap.add_argument("--max-origins", type=int, default=None, help="testing: first k Beijing origins only")
    ap.add_argument("--n-windows", type=int, default=None, help="testing: windows per synthetic run")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hs = np.asarray(HORIZONS)
    hmax = int(hs.max())
    runner = TimesFMRunner(args.model, max_context=args.L, max_horizon=32, random_init=args.random_init)
    lines = []

    # ---------------------------------------------------------------- A) Beijing
    if not args.skip_beijing:
        P = bj.load(args.data)
        origins = bj.test_origins(P, stride=args.stride, need=48, L=args.L, hmax=hmax)[: args.max_origins]
        Y = np.stack([P.y[origins + h] for h in hs], axis=2)
        ctx = np.stack([P.y[t0 - args.L + 1: t0 + 1] for t0 in origins])
        q = runner.univariate(ctx, hmax)[..., hs - 1]
        sc, _ = quantile_scores(q, runner.levels, Y)
        rows = []
        for a, h in enumerate(HORIZONS):
            for i, st in enumerate(P.stations + ["ALL"]):
                sl = (slice(None), i, a) if st != "ALL" else (slice(None), slice(None), a)
                rows.append({"method": "timesfm_uni", "h": h, "station": st,
                             **{k: float(np.nanmean(v[sl])) for k, v in sc.items()},
                             "n": int(np.sum(~np.isnan(sc["mse"][sl])))})
        bdir = ROOT / "results" / "beijing" if args.max_origins is None else out
        bdir.mkdir(parents=True, exist_ok=True)
        with open(bdir / "timesfm_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        ref = {}
        if (bdir / "metrics.csv").exists():
            for r in csv.DictReader(open(bdir / "metrics.csv")):
                if r["station"] == "ALL" and r["method"] in ("chronos_uni", "ar_own", "persistence"):
                    ref.setdefault(r["method"], {})[int(r["h"])] = (float(r["mse"]), float(r["crps"]))
        lines.append(f"Beijing, W = {len(origins)} origins; MSE / CRPS on log(1+PM2.5) (TimesFM CRPS from deciles only)")
        lines.append(f"{'method':<14}" + "".join(f"{'MSE h=' + str(h):>11}" for h in HORIZONS)
                     + "".join(f"{'CRPS h=' + str(h):>12}" for h in HORIZONS))
        tf = {r["h"]: (r["mse"], r["crps"]) for r in rows if r["station"] == "ALL"}
        for name, d in [("timesfm_uni", tf), *ref.items()]:
            lines.append(f"{name:<14}" + "".join(f"{d[h][0]:>11.4f}" for h in HORIZONS)
                         + "".join(f"{d[h][1]:>12.4f}" for h in HORIZONS))

    # ---------------------------------------------------------------- B) synthetic
    if not args.skip_synthetic:
        cfg = load_config(str(ROOT / "configs" / "sweep_main.yaml"))
        exp = dict(cfg["experiment"])
        if args.n_windows:
            exp["n_windows"] = args.n_windows
        settings = expand_settings(cfg)
        s0, s1 = map(int, args.seeds.split("-"))
        lines.append("")
        lines.append("Synthetic (main-sweep data, same seeds): temporal gap R_uni - R_own_theory, station mean")
        lines.append(f"{'setting':<26}{'h':>3}{'R_own_th':>10}{'R_uni_chr':>11}{'R_uni_tfm':>11}{'gap_chr':>9}{'gap_tfm':>9}")
        for sid in SYN_SETTINGS:
            p = settings[sid]["params"]
            own_th, tfm, chr_ = [], [], []
            for s in range(s0, s1 + 1):
                c = to_ide_config(p)
                model = IDEModel.build(c, np.random.default_rng(s))
                T = (exp["L"] - 1) + exp["stride"] * (exp["n_windows"] - 1) + hmax + 1
                Z = model.simulate(T, np.random.default_rng(100000 + s))["Z"]
                ctx, tgt, _ = make_windows(Z, exp["L"], hs, exp["stride"])
                y = tgt.transpose(0, 2, 1)
                q = runner.univariate(ctx, hmax)[..., hs - 1]
                tfm.append(((q[:, :, runner.median_idx, :] - y) ** 2).mean(axis=(0, 1)))
                own_th.append(OwnPastOracle(model, exp["L"], hs).theory_mse.mean(0))
                f = ROOT / "results" / "main" / "runs" / sid / f"seed{s}.json"
                if f.exists():
                    chr_.append(np.mean(json.load(open(f))["mse"]["uni"], axis=0))
            own_th, tfm = np.mean(own_th, 0), np.mean(tfm, 0)
            chr_m = np.mean(chr_, 0) if chr_ else np.full(len(hs), np.nan)
            for a, h in enumerate(HORIZONS):
                lines.append(f"{sid:<26}{h:>3}{own_th[a]:>10.3f}{chr_m[a]:>11.3f}{tfm[a]:>11.3f}"
                             f"{chr_m[a] - own_th[a]:>9.3f}{tfm[a] - own_th[a]:>9.3f}")
    table = "\n".join(lines)
    (out / "table.txt").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
