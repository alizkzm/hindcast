"""Download every model and dataset that can be fetched automatically, so that all runs can be offline.

Run it on a machine with internet access (the server, if its DNS works, or a laptop), with the same HF_HOME as the runs:

  export HF_HOME=/path/to/hf_cache            # models go to $HF_HOME/hub
  export GIFT_EVAL=/path/to/gift_eval         # GIFT-Eval subsets for Benchmark A
  python scripts/download.py --models all --gift-eval --tabpfn

If you download on another machine, copy $HF_HOME and $GIFT_EVAL to the server and set the same variables there. Then every
run uses HF_HUB_OFFLINE=1 (the run scripts set it), and nothing is fetched at run time.

Not downloaded here (see README): the TSLib and UEA datasets of Benchmark B, and the Timer and Timer-XL checkpoints.
"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hindcast.data import GIFT_KEYS
from hindcast.models import MODELS

TABPFN_REPO = "Prior-Labs/TabPFN-v2-reg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], help="model names, or 'all' / 'a' / 'b'")
    ap.add_argument("--gift-eval", action="store_true", help="the ten GIFT-Eval subsets of Benchmark A into $GIFT_EVAL")
    ap.add_argument("--datasets", nargs="*", help="GIFT-Eval dataset names (default: all ten)")
    ap.add_argument("--tabpfn", action="store_true", help="the TabPFN regressor weights used by TimeTic")
    ap.add_argument("--repos", action="store_true", help="clone TEMPLATE's code and UniTS, fetch the UniTS checkpoints")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    hf = {n: k["hf_id"] for n, (_, k) in MODELS.items() if "hf_id" in k}
    a = [n for n in hf if not n.startswith(("moment", "timer"))]
    b = [n for n in hf if n.startswith(("moment", "timer"))]
    want = []
    for m in args.models:
        want += {"all": list(hf), "a": a, "b": b}.get(m, [m])
    for name in dict.fromkeys(want):
        if name not in hf: print(f"skip {name}: not a Hugging Face model"); continue
        print(f"model {name}: {hf[name]}", flush=True)
        snapshot_download(hf[name])
    if args.gift_eval:
        root = os.environ.get("GIFT_EVAL") or sys.exit("set GIFT_EVAL")
        names = args.datasets or list(GIFT_KEYS)
        pats = []
        for n in names:
            k = GIFT_KEYS[n]
            pats += [f"{k}/*", f"{k}/**"]
        print(f"GIFT-Eval -> {root}: {', '.join(GIFT_KEYS[n] for n in names)}", flush=True)
        snapshot_download("Salesforce/GiftEval", repo_type="dataset", local_dir=root, allow_patterns=pats)
    if args.tabpfn:
        p = snapshot_download(TABPFN_REPO)
        print(f"TabPFN weights in {p}. Set TABPFN_MODEL_PATH to the .ckpt file in that folder for offline runs.")
    if args.repos:
        repos()


REPOS = {"TEMPLATE_REPO": "https://github.com/iLearn-Lab/NeurIPS25-TEMPLATE.git", "UNITS": "https://github.com/mims-harvard/UniTS.git"}
UNITS_CKPT = "https://github.com/mims-harvard/UniTS/releases/download/ckpt/{}"


def repos():
    """Clone TEMPLATE's code (Timer, Timer-XL) and UniTS, and fetch the UniTS checkpoints of its 'ckpt' release."""
    import subprocess, urllib.request
    for var, url in REPOS.items():
        dst = os.environ.get(var)
        if not dst: print(f"skip {url}: set {var}"); continue
        if os.path.isdir(dst): print(f"{var} exists: {dst}"); continue
        print(f"clone {url} -> {dst}", flush=True)
        subprocess.call(["git", "clone", "--depth", "1", url, dst])
    ck = os.environ.get("HINDCAST_CKPT")
    if not ck: return
    os.makedirs(ck, exist_ok=True)
    for f in ("units_x32_pretrain_checkpoint.pth", "units_x64_pretrain_checkpoint.pth", "units_x128_pretrain_checkpoint.pth"):
        p = os.path.join(ck, f)
        if os.path.exists(p): continue
        try:
            urllib.request.urlretrieve(UNITS_CKPT.format(f), p); print(f"UniTS checkpoint -> {p}")
        except Exception as e:
            print(f"UniTS checkpoint {f} not available ({e}); set its name in configs/repo_models.yaml")
    print("Timer and Timer-XL checkpoints are not linked by TEMPLATE's code: put timer_small.pth, timer_base.pth, "
          f"timerxl_small.pth, timerxl_base.pth in {ck} (THUML releases, see README)")


if __name__ == "__main__":
    main()
