"""Benchmark A command line.

  python scripts/run_a.py gt      --config configs/bench_a.yaml --models chronos-bolt-small chronos-bolt-base
  python scripts/run_a.py score   --config configs/bench_a.yaml --models chronos-bolt-small chronos-bolt-base
  python scripts/run_a.py meta    --config configs/bench_a.yaml            (after gt and score of all models)
  python scripts/run_a.py analyse --config configs/bench_a.yaml

Every stage is resumable. Use --datasets / --horizons to split work across GPUs.
"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hindcast import analyse_a, pipeline_a
from hindcast.models import MODELS
from hindcast.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gt", "score", "meta", "analyse", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--horizons", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (yaml values)")
    args = ap.parse_args()
    import yaml
    cfg = load_config(args.config, {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)})
    args.out = args.out or cfg.get("out", f"results/{cfg.get('name', 'bench_a')}")
    args.models = args.models or cfg["models"]
    unknown = [m for m in args.models if m not in MODELS]
    if unknown: sys.exit(f"unknown models: {unknown}")
    os.makedirs(args.out, exist_ok=True)
    if args.stage in ("gt", "all"): pipeline_a.stage_gt(cfg, args)
    if args.stage in ("score", "all"): pipeline_a.stage_score(cfg, args)
    if args.stage in ("meta", "all"): pipeline_a.stage_meta(cfg, args)
    if args.stage in ("analyse", "all"):
        res = analyse_a.analyse(cfg, args.out)
        print(open(f"{args.out}/report.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
