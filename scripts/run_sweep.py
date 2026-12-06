"""Run a sweep: every (setting, seed) pair in a YAML config, one JSON per run.

    python scripts/run_sweep.py --config configs/sweep_main.yaml --device cuda
    python scripts/run_sweep.py --config configs/sweep_main.yaml --shard 0 --num-shards 4   # SLURM array
    python scripts/run_sweep.py --config configs/smoke.yaml --model PATH --device cpu      # offline check

Finished runs are skipped, so a killed job can be resubmitted as is.
Output: results/<name>/runs/<setting_id>/seed<k>.json and results/<name>/settings.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stpsim.experiment import expand_settings, load_config, run_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="default: results/<config name>")
    ap.add_argument("--model", default=None, help="override chronos.model (HF id or local path)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--no-chronos", action="store_true", help="oracles only")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many new runs")
    ap.add_argument("--seeds", default=None, help="override seed range, e.g. 0-4")
    ap.add_argument("--status", action="store_true", help="print finished/total runs and exit")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out or ROOT / "results" / cfg["name"])
    (out / "runs").mkdir(parents=True, exist_ok=True)
    settings = expand_settings(cfg)
    if args.shard == 0:
        json.dump({"config": cfg, "settings": settings}, open(out / "settings.json", "w"), indent=2)

    s0, s1 = map(int, args.seeds.split("-")) if args.seeds else cfg["seeds"]
    jobs = [(sid, s) for sid in settings for s in range(s0, s1 + 1)]
    jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    todo = [(sid, s) for sid, s in jobs if not (out / "runs" / sid / f"seed{s}.json").exists()]
    print(f"{len(settings)} settings x {s1 - s0 + 1} seeds; shard {args.shard}/{args.num_shards}: "
          f"{len(jobs)} runs, {len(todo)} to do", flush=True)
    if args.status:
        all_jobs = [(sid, s) for sid in settings for s in range(s0, s1 + 1)]
        done = sum((out / "runs" / sid / f"seed{s}.json").exists() for sid, s in all_jobs)
        print(f"{cfg['name']}: {done}/{len(all_jobs)} runs finished ({out})")
        return
    if args.max_runs is not None:
        todo = todo[: args.max_runs]

    runner = None
    if not args.no_chronos and todo:
        from stpsim.chronos_runner import ChronosRunner

        ch = cfg.get("chronos", {})
        runner = ChronosRunner(args.model or ch.get("model", "amazon/chronos-2"), device=args.device,
                               batch_size=args.batch_size or ch.get("batch_size", 256))

    t_start = time.time()
    for k, (sid, s) in enumerate(todo):
        res = run_one(settings[sid]["params"], cfg["experiment"], s, runner)
        res["setting_id"] = sid
        path = out / "runs" / sid / f"seed{s}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        json.dump(res, open(tmp, "w"))
        tmp.replace(path)
        sec = res["seconds"]
        el = time.time() - t_start
        print(f"[{k + 1}/{len(todo)}] {sid} seed{s}: " + ", ".join(f"{a} {b:.1f}s" for a, b in sec.items())
              + f" | elapsed {el / 60:.1f} min, eta {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
