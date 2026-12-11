"""Check that every dataset of a config can be read, and print its size and number of windows.

  python scripts/check_data.py --config configs/bench_a.yaml
  python scripts/check_data.py --config configs/bench_b.yaml
"""
import argparse, os, sys, traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from hindcast.utils import load_config


def check_a(cfg):
    from hindcast import data as D
    bad = 0
    for ds in cfg["data"]["datasets"]:
        try:
            series, freq = D.load_series(cfg["data"], ds)
            lens = [len(s) for s in series]
            print(f"{ds:15s} freq={freq:5s} season={D.seasonality(freq):4d} series={len(series):4d} length min/median/max="
                  f"{min(lens)}/{int(np.median(lens))}/{max(lens)}")
            for hz in cfg["data"]["horizons"]:
                t = D.tasks_for(cfg, ds, hz)
                if t is None:
                    print(f"    {hz:7s} too short for context {cfg['data']['horizons'][hz][0]} + horizon "
                          f"{cfg['data']['horizons'][hz][1]}: this cell is skipped"); continue
                P, F = t.split(cfg["hindcast"]["future_frac"], t.H, cfg["hindcast"]["max_future_windows"])
                print(f"    {hz:7s} C={t.C:5d} H={t.H:4d} train={len(t.train):5d} test={len(t.test):5d}  P={len(P):5d} F={len(F):4d}")
        except Exception:
            traceback.print_exc(); bad += 1
    return bad


def check_b(cfg):
    from hindcast import data_b as DB
    from hindcast.bench_b import split_pf
    bad = 0
    for cell, kind, d, s in DB.cells(cfg):
        try:
            t = DB.task_for(cfg, cell)
            P, F = split_pf(t, cfg["hindcast"]["future_frac"], None, cfg["hindcast"]["max_future_windows"])
            extra = f"K={t.K} C={t.meta['channels']} L={t.L}" if kind == "classification" else f"L={t.L} H={t.H}"
            print(f"{cell:32s} {extra:22s} train={t.n('train'):6d} test={t.n('test'):6d}  P={len(P):6d} F={len(F):4d}")
            DB._CACHE.pop(cell, None)
        except Exception as e:
            print(f"{cell:32s} FAILED: {type(e).__name__}: {e}"); bad += 1
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    bad = check_b(cfg) if "tasks" in cfg else check_a(cfg)
    print("all datasets read" if not bad else f"{bad} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
