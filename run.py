"""One command for everything. Paths come from paths.env (edit it once).

  python run.py smoke       CPU test of the whole pipeline: toy models, synthetic data, no downloads (a few minutes)
  python run.py download    models, GIFT-Eval and TabPFN weights (needs internet)
  python run.py infer       Benchmark A without fine-tuning: scores only, against TimeTic's published ground truth (Table C)
  python run.py a           Benchmark A: checks, then fine-tuning and scores of every model on all GPUs, TimeTic, analysis
  python run.py b           Benchmark B: the same for the new-head benchmark
  python run.py all         a, then b

Options: --gpus 0,1 (default: every visible GPU; 'cpu' for the CPU), --models m1 m2 (default: the config), --skip-failed (drop models that do
not load instead of stopping), --set key=value (config overrides, e.g. --set gt.recipes=[base]).
Everything is resumable: run the same command again after a crash. Logs are in logs/, results in results/.
"""
import argparse, glob, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(HERE, ".venv", "bin", "python")
if os.path.exists(VENV_PY) and os.path.realpath(sys.prefix) != os.path.realpath(os.path.join(HERE, ".venv")):
    os.execv(VENV_PY, [VENV_PY] + sys.argv)
PY = sys.executable
CFG = {"a": "configs/bench_a.yaml", "b": "configs/bench_b.yaml", "infer": "configs/infer_a.yaml"}
SCRIPT = {"a": "scripts/run_a.py", "b": "scripts/run_b.py", "infer": "scripts/run_a.py"}
STAGES = {"a": ["gt", "score"], "b": ["score", "gt"], "infer": ["score"]}


def load_paths():
    p = os.path.join(HERE, "paths.env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = (x.strip() for x in line.split("=", 1))
                if v and k not in os.environ: os.environ[k] = os.path.expanduser(v)
    if not os.environ.get("TABPFN_MODEL_PATH"):
        hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
        hits = sorted(glob.glob(os.path.join(hub, "models--Prior-Labs--TabPFN-v2-reg", "snapshots", "*", "*.ckpt")))
        if hits: os.environ["TABPFN_MODEL_PATH"] = hits[-1]


def run(args, log=None, gpu=None, wait=True, fresh=False):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if gpu is not None: env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    out = open(os.path.join(HERE, log), "w" if fresh else "a") if log else None
    p = subprocess.Popen([PY] + args, cwd=HERE, env=env, stdout=out, stderr=subprocess.STDOUT if out else None)
    return p.wait() if wait else p


def reason(log):
    """The error line of a log (the last line that names an exception), shortened."""
    try:
        lines = [l.strip() for l in open(os.path.join(HERE, log), encoding="utf-8", errors="ignore").read().splitlines() if l.strip()]
    except OSError:
        return "no log"
    err = [l for l in lines if ("Error" in l or "Exception" in l) and not l.startswith(("File ", "raise "))]
    msg = (err or lines or ["no output"])[-1]
    return msg if len(msg) <= 160 else msg[:157] + "..."


def versions():
    from importlib.metadata import version
    out = [f"python {sys.version.split()[0]}"]
    for p in ("torch", "numpy", "pyarrow", "transformers"):
        try: out.append(f"{p} {version(p)}")
        except Exception: out.append(f"{p} missing")
    return " | ".join(out)


def check(bench, models, gpu, skip_failed):
    print(f"== checks ({bench})   {versions()}")
    if run(["scripts/check_data.py", "--config", CFG[bench]], f"logs/check_data_{bench}.log", fresh=True):
        sys.exit(f"some datasets cannot be read ({reason(f'logs/check_data_{bench}.log')}); see logs/check_data_{bench}.log")
    ok = []
    for m in models:
        log = f"logs/check_{m}.log"
        good = run(["scripts/check_models.py", m] + (["--b"] if bench == "b" else []), log, gpu, fresh=True) == 0
        print(f"  {m:20s} {'ok' if good else 'FAILED  ' + reason(log)}", flush=True)
        if good: ok.append(m)
    bad = [m for m in models if m not in ok]
    if bad and not skip_failed:
        sys.exit(f"{len(bad)} models do not load (full errors in logs/check_<model>.log). "
                 f"Fix them, or add --skip-failed to run without them.")
    if bad: print(f"  WARNING: running without {' '.join(bad)}")
    return ok


def last_step(log):
    """The last progress line of a model's log (the stages print 'HH:MM:SS what model cell')."""
    try:
        lines = open(os.path.join(HERE, log), encoding="utf-8", errors="ignore").read().splitlines()
    except OSError:
        return ""
    steps = [l for l in lines if len(l) > 9 and l[2] == ":" and l[5] == ":"]
    return steps[-1] if steps else ""


def per_model(bench, models, gpus, extra, every=60):
    """Every per-model stage, one model per GPU at a time; a progress line per running model every `every` seconds."""
    queue, running, failed, shown = list(models), {}, [], time.time()
    while queue or running:
        for g in gpus:
            if g not in running and queue:
                m = queue.pop(0)
                print(f"  start   {m}" + ("" if g is None else f" on GPU {g}"), flush=True)
                running[g] = (m, run([__file__, "_one", bench, m, "--config", CFG[bench]] + extra, f"logs/{bench}_{m}.log", g, wait=False))
        time.sleep(5)
        if time.time() - shown >= every:
            shown = time.time()
            for g, (m, _) in running.items():
                print(f"  ...     {m:20s} {last_step(f'logs/{bench}_{m}.log')}", flush=True)
        for g, (m, p) in list(running.items()):
            if p.poll() is not None:
                del running[g]
                log = f"logs/{bench}_{m}.log"
                print(f"  {'done    ' + m if p.returncode == 0 else 'FAILED  ' + m + '  ' + reason(log)}", flush=True)
                if p.returncode: failed.append(m)
    if failed:
        sys.exit(f"failed: {' '.join(failed)} (full errors in logs/{bench}_<model>.log). Run the same command again after "
                 f"fixing; finished work is kept.")


def bench(name, args, gpus, extra):
    models = check(name, args.models or _models(name), gpus[0], args.skip_failed)
    where = "CPU" if gpus == [None] else "GPUs " + ",".join(map(str, gpus))
    print(f"== {'Benchmark A, inference only' if name == 'infer' else 'Benchmark ' + name.upper()}: {len(models)} models on {where}")
    per_model(name, models, gpus, extra)
    if name == "a":
        print("== TimeTic and meta-learner")
        if run([SCRIPT["a"], "meta", "--config", CFG["a"], "--models"] + models + extra, "logs/a_meta.log", gpus[0]):
            sys.exit(f"meta stage failed: {reason('logs/a_meta.log')}; see logs/a_meta.log")
    run([SCRIPT[name], "analyse", "--config", CFG[name], "--models"] + models + extra)


def _models(name):
    import yaml
    return yaml.safe_load(open(os.path.join(HERE, CFG[name]), encoding="utf-8"))["models"]


def status(name):
    """Cells done per model, from the result files (which is also what a restart skips), the last step of each log, and
    a rough time left from the mean time per finished cell."""
    import json, yaml
    cfg = yaml.safe_load(open(os.path.join(HERE, CFG[name]), encoding="utf-8"))
    out = os.path.join(HERE, cfg.get("out", f"results/{name}"))
    if name == "b":
        sys.path.insert(0, HERE)
        from hindcast.data_b import cells
        total = len(cells(cfg))
    else:
        total = len(cfg["data"]["datasets"]) * len(cfg["data"]["horizons"])
    done, secs = {}, []
    path = os.path.join(out, "scores.jsonl")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try: r = json.loads(line)
            except ValueError: continue
            if r.get("stage") == "hc":
                done.setdefault(r["model"], set()).add(r["key"])
                if "seconds" in r: secs.append(r["seconds"])
    print(f"== {name}: Hindcast cells done per model (of {total}; a few cells may be skipped as too short)   results in {out}")
    left = 0
    for m in cfg["models"]:
        n = len(done.get(m, ()))
        left += max(total - n, 0)
        print(f"  {m:20s} {n:3d}/{total}   {last_step(f'logs/{name}_{m}.log')}")
    if secs:
        per = sum(secs) / len(secs)
        print(f"  mean Hindcast time per cell {per / 60:.1f} min (without the feature baselines and variants); "
              f"roughly {left * per / 3600:.1f} GPU-hours left for the Hindcast part")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["smoke", "download", "infer", "a", "b", "all", "_one"])
    ap.add_argument("rest", nargs="*", help=argparse.SUPPRESS)
    ap.add_argument("--gpus")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--skip-failed", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--config", help="another config for a or b (for example configs/smoke.yaml)")
    args = ap.parse_args()
    if args.config and args.what in ("a", "b", "infer"): CFG[args.what] = args.config
    os.chdir(HERE)
    os.makedirs("logs", exist_ok=True)
    load_paths()
    extra = ["--set"] + args.set if args.set else []

    if args.what == "_one":
        b, m = args.rest
        if args.config: CFG[b] = args.config
        for st in STAGES[b]:
            rc = run([SCRIPT[b], st, "--config", CFG[b], "--models", m] + extra)
            if rc: sys.exit(rc)
        return
    if args.what == "smoke":
        for b, c in (("a", "configs/smoke.yaml"), ("b", "configs/smoke_b.yaml")):
            if run([SCRIPT[b], "all", "--config", c]): sys.exit(f"smoke test {b} failed")
        print("smoke test passed: results/smoke/report.md, results/smoke_b/report.md (toy numbers, meaningless)")
        return
    if args.what == "download":
        sys.exit(run(["scripts/download.py", "--models", "all", "--gift-eval", "--tabpfn", "--repos"]))

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    import torch
    if args.gpus == "cpu":
        gpus = [None]
    elif args.gpus:
        gpus = args.gpus.split(",")
    else:
        if torch.cuda.device_count() == 0:
            sys.exit(f"PyTorch sees no GPU (torch {torch.__version__}, built for CUDA {torch.version.cuda}, in {sys.prefix}). "
                     "Check nvidia-smi and CUDA_VISIBLE_DEVICES; if the driver is older than this build, rerun setup.sh with "
                     "TORCH_INDEX (see README). To run on the CPU anyway: --gpus cpu")
        gpus = list(range(torch.cuda.device_count()))
    if args.what == "infer": bench("infer", args, gpus, extra)
    if args.what in ("a", "all"): bench("a", args, gpus, extra)
    if args.what in ("b", "all"): bench("b", args, gpus, extra)


if __name__ == "__main__":
    main()
