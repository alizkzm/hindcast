"""Small helpers: configuration, seeding, devices, and a resumable JSON-lines store."""
import hashlib, json, os, random, time
from contextlib import contextmanager

import numpy as np
import torch
import yaml


def load_config(path, overrides=None):
    """Read a YAML config. Environment variables in strings (for example ${GIFT_EVAL}) are expanded."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = _expand(cfg)
    for k, v in (overrides or {}).items():
        node = cfg
        keys = k.split(".")
        for kk in keys[:-1]:
            node = node.setdefault(kk, {})
        node[keys[-1]] = v
    return cfg


def _expand(x):
    if isinstance(x, dict): return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list): return [_expand(v) for v in x]
    if isinstance(x, str): return os.path.expandvars(x)
    return x


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def key_of(*parts):
    return "|".join(str(p) for p in parts)


class Store:
    """Append-only JSON-lines file. Each record has a 'key'; finished keys are skipped on restart."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.done = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.done[r["key"]] = r

    def has(self, key):
        return key in self.done

    def get(self, key):
        return self.done.get(key)

    def add(self, record):
        line = json.dumps(record, default=_jsonable) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            _lock(f)
            try:
                f.write(line); f.flush()
            finally:
                _unlock(f)
        self.done[record["key"]] = record

    def records(self):
        return list(self.done.values())


try:
    import fcntl

    def _lock(f): fcntl.flock(f, fcntl.LOCK_EX)
    def _unlock(f): fcntl.flock(f, fcntl.LOCK_UN)
except ImportError:
    def _lock(f): pass
    def _unlock(f): pass


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)): return x.item()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    raise TypeError(type(x))


@contextmanager
def timer(out, name):
    t = time.time()
    yield
    out[name] = out.get(name, 0.0) + time.time() - t


def stable_hash(s):
    return int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)
