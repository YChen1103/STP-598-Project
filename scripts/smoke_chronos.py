"""End-to-end smoke test: simulate -> oracles -> Chronos-2 (uni / grouped / multivariate) -> rho.

Real model (needs huggingface.co):   python scripts/smoke_chronos.py
On GPU:                              python scripts/smoke_chronos.py --device cuda
Offline pipeline check with the tiny dummy model from the chronos-forecasting repo:
    python scripts/smoke_chronos.py --model /path/to/chronos-forecasting/test/dummy-chronos2-model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stpsim import IDEConfig, IDEModel, KalmanOracle, OwnPastOracle, make_windows  # noqa: E402
from stpsim.chronos_runner import ChronosRunner  # noqa: E402
from stpsim.metrics import gaussian_crps, quantile_crps  # noqa: E402

HORIZONS = [1, 6, 12, 24]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-stations", type=int, default=8)
    ap.add_argument("--n-distractors", type=int, default=0)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--n-windows", type=int, default=40)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "results" / "smoke_chronos.json"))
    args = ap.parse_args()

    cfg = replace(IDEConfig(), n_stations=args.n_stations, n_distractors=args.n_distractors)
    rng = np.random.default_rng(args.seed)
    model = IDEModel.build(cfg, rng)
    hmax = max(HORIZONS)
    T = args.L + args.stride * args.n_windows + hmax
    sim = model.simulate(T, rng)
    both = np.concatenate([sim["Z"], sim["D"]], axis=1)
    ctx_all, tgt_all, _ = make_windows(both, args.L, HORIZONS, args.stride)
    n = model.n
    ctx, dctx = ctx_all[:, :, :n], ctx_all[:, :, n:]
    y = tgt_all[:, :, :n].transpose(0, 2, 1)                   # (W, n, H)
    W = len(ctx)

    # Oracles
    kal, own = KalmanOracle(model, args.L, HORIZONS), OwnPastOracle(model, args.L, HORIZONS)
    f_all, f_own = kal.forecast(ctx), own.forecast(ctx)
    R = {
        "own": ((f_own - y) ** 2).mean(axis=(0, 1)),
        "all": ((f_all - y) ** 2).mean(axis=(0, 1)),
    }
    G_th = (own.theory_mse - kal.theory_mse).mean(0)
    crps = {"all": gaussian_crps(f_all, np.sqrt(kal.theory_mse)[None], y).mean(axis=(0, 1))}

    # Chronos-2
    t0 = time.time()
    runner = ChronosRunner(args.model, device=args.device, batch_size=args.batch_size)
    t_load = time.time() - t0
    hidx = np.asarray(HORIZONS) - 1
    times, q = {}, {}
    for mode in ["uni", "grp", "mv"]:
        t0 = time.time()
        if mode == "uni":
            out = runner.univariate(ctx, hmax)
        elif mode == "grp":
            out = runner.grouped(ctx, hmax, dctx=dctx)
        else:
            out = runner.multivariate(ctx, hmax, dctx=dctx)
        times[mode] = time.time() - t0
        q[mode] = out[..., hidx]                                # (W, n, Q, H)
        med = q[mode][:, :, runner.median_idx, :]
        R[mode] = ((med - y) ** 2).mean(axis=(0, 1))
        crps[mode] = quantile_crps(np.moveaxis(q[mode], 2, -1), runner.levels, y).mean(axis=(0, 1))

    rho_grp = (R["uni"] - R["grp"]) / G_th
    rho_mv = (R["uni"] - R["mv"]) / G_th
    grp_vs_mv = float(np.abs(q["grp"] - q["mv"]).max())

    print(f"model = {args.model}, device = {args.device}, patch size = {runner.patch_size}, "
          f"model context length = {runner.context_length}")
    print(f"W = {W} windows x n = {n} stations, L = {args.L}, distractors = {args.n_distractors}")
    print(f"load {t_load:.1f}s; uni {times['uni']:.1f}s, grouped {times['grp']:.1f}s, multivariate {times['mv']:.1f}s")
    print("h          : " + "  ".join(f"{h:>8}" for h in HORIZONS))
    for k in ["own", "all", "uni", "grp", "mv"]:
        print(f"MSE {k:<7}: " + "  ".join(f"{v:8.3f}" for v in R[k]))
    print("G theory   : " + "  ".join(f"{v:8.3f}" for v in G_th))
    print("rho grouped: " + "  ".join(f"{v:8.3f}" for v in rho_grp))
    print("rho multiv.: " + "  ".join(f"{v:8.3f}" for v in rho_mv))
    for k in ["all", "uni", "grp"]:
        print(f"CRPS {k:<6}: " + "  ".join(f"{v:8.3f}" for v in crps[k]))
    print(f"max |grouped - multivariate| quantile difference = {grp_vs_mv:.2e}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "args": vars(args),
            "config": cfg.to_dict(),
            "horizons": HORIZONS,
            "mse": {k: v.tolist() for k, v in R.items()},
            "G_theory": G_th.tolist(),
            "rho_grouped": rho_grp.tolist(),
            "rho_multivariate": rho_mv.tolist(),
            "crps": {k: v.tolist() for k, v in crps.items()},
            "grouped_vs_multivariate_maxdiff": grp_vs_mv,
            "seconds": {"load": t_load, **times},
        },
        open(args.out, "w"),
        indent=2,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
