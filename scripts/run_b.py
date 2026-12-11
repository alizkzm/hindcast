"""Benchmark B command line.

  python scripts/run_b.py gt      --config configs/bench_b.yaml --models moment-small
  python scripts/run_b.py score   --config configs/bench_b.yaml --models moment-small
  python scripts/run_b.py analyse --config configs/bench_b.yaml

Every stage is resumable. --cells takes cell ids or prefixes (for example: long, long/ETTh1, imputation/ETTm2/0.25, anomaly/SMD),
which is the way to split the work across GPUs.
"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hindcast import analyse_b, bench_b, data_b
from hindcast.models import MODELS
from hindcast.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gt", "score", "analyse", "all", "cells"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--cells", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (yaml values)")
    args = ap.parse_args()
    import yaml
    cfg = load_config(args.config, {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)})
    args.out = args.out or cfg.get("out", f"results/{cfg.get('name', 'bench_b')}")
    args.models = args.models or cfg["models"]
    unknown = [m for m in args.models if m not in MODELS]
    if unknown: sys.exit(f"unknown models: {unknown}")
    if args.stage == "cells":
        for c in bench_b._cells(cfg, args): print(c)
        return
    os.makedirs(args.out, exist_ok=True)
    if args.stage in ("gt", "all"): bench_b.stage_gt(cfg, args)
    if args.stage in ("score", "all"): bench_b.stage_score(cfg, args)
    if args.stage in ("analyse", "all"):
        analyse_b.analyse_b(cfg, args.out)
        print(open(f"{args.out}/report.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
