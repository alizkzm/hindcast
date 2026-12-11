"""Backbones loaded from a local clone of a repository, for TEMPLATE's models that are not on Hugging Face: Timer and Timer-XL
from TEMPLATE's own code (github.com/iLearn-Lab/NeurIPS25-TEMPLATE, models/timer.py and models/timer_xl.py), UniTS from
github.com/mims-harvard/UniTS. Benchmark B only (new head).

Each model is described in configs/repo_models.yaml (or the file in $HINDCAST_REPO_MODELS): the repository folder, the module and
class of the model, the checkpoint, the constructor arguments, and how to call it. These descriptions were written from the
repositories' documentation and were NOT run against the checkpoints: run scripts/check_models.py on each one first. The check
prints the missing and unexpected checkpoint keys; a long list means the arguments do not match the checkpoint.
"""
import importlib, os, sys
from types import SimpleNamespace

import torch
import yaml

from .base import Adapter

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_FILE = os.environ.get("HINDCAST_REPO_MODELS", os.path.join(HERE, "..", "..", "configs", "repo_models.yaml"))


class RepoBackbone(Adapter):
    family = "repo"

    def __init__(self, device="cpu", spec=None):
        super().__init__(device)
        with open(SPEC_FILE, encoding="utf-8") as f:
            S = yaml.safe_load(f)[spec]
        S = {k: os.path.expandvars(v) if isinstance(v, str) else v for k, v in S.items()}
        self.spec = S
        sys.path.insert(0, S["repo"])
        mod = importlib.import_module(S["module"])
        args = SimpleNamespace(**S.get("args", {}))
        cls = getattr(mod, S["class"])
        self.module = cls(args, S["configs_list"]) if "configs_list" in S else cls(args)
        sd = torch.load(S["ckpt"], map_location="cpu")
        for k in ("model", "state_dict", "model_state_dict"):
            if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict): sd = sd[k]
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        own = self.module.state_dict()
        shape_mismatch = [k for k, v in sd.items() if k in own and tuple(own[k].shape) != tuple(v.shape)]
        sd = {k: v for k, v in sd.items() if k not in shape_mismatch}
        missing, unexpected = self.module.load_state_dict(sd, strict=False)
        self.load_report = dict(missing=list(missing), unexpected=list(unexpected), shape_mismatch=shape_mismatch)
        if missing or unexpected or shape_mismatch:
            print(f"[{spec}] checkpoint: {len(missing)} missing, {len(unexpected)} unexpected, {len(shape_mismatch)} shape-mismatched keys "
                  f"(missing: {list(missing)[:5]}, mismatched: {shape_mismatch[:5]})", flush=True)
        self.module.to(self.device).float()
        for p in self.module.parameters():
            p.requires_grad_(True)
        self.patch = int(S.get("patch", 1))
        self.max_context = S.get("max_context")

    @torch.no_grad()
    def encode(self, x):
        x = x.to(self.device, torch.float32)
        pad = (-x.shape[-1]) % self.patch
        if pad: x = torch.cat([x[:, :1].expand(-1, pad), x], -1)
        call = self.spec.get("call", "tslib")
        if call == "tslib":
            self.module(x[:, :, None], None, None, None)
        elif call == "openltm":
            self.module(x[:, :, None], None, None)
        elif call == "units":
            self.module(x[:, :, None], None, None, None, task_id=self.spec.get("task_id", 0),
                        task_name=self.spec.get("task_name", "long_term_forecast"))
        else:
            raise ValueError(call)

    def loss(self, ctx, fut):
        raise NotImplementedError("used with a new head (Benchmark B)")

    def forecast_once(self, ctx, h):
        raise NotImplementedError("used with a new head (Benchmark B)")
