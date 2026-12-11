"""Model registry: name -> (adapter class path, its arguments). All models run in one environment (requirements.txt)."""
import importlib

MODELS = {
    # ---- Benchmark A: the TimeTic zoo ----
    "chronos-t5-tiny":    ("hindcast.models.chronos_t5:ChronosT5", dict(hf_id="amazon/chronos-t5-tiny")),
    "chronos-t5-mini":    ("hindcast.models.chronos_t5:ChronosT5", dict(hf_id="amazon/chronos-t5-mini")),
    "chronos-bolt-small": ("hindcast.models.chronos_bolt:ChronosBolt", dict(hf_id="amazon/chronos-bolt-small")),
    "chronos-bolt-base":  ("hindcast.models.chronos_bolt:ChronosBolt", dict(hf_id="amazon/chronos-bolt-base")),
    "timesfm-1.0-200m":   ("hindcast.models.timesfm:TimesFM", dict(hf_id="google/timesfm-1.0-200m-pytorch", version="1.0")),
    "timesfm-2.0-500m":   ("hindcast.models.timesfm:TimesFM", dict(hf_id="google/timesfm-2.0-500m-pytorch", version="2.0")),
    "moirai-small":       ("hindcast.models.moirai:Moirai", dict(hf_id="Salesforce/moirai-1.1-R-small")),
    "moirai-base":        ("hindcast.models.moirai:Moirai", dict(hf_id="Salesforce/moirai-1.1-R-base")),
    "timemoe-50m":        ("hindcast.models.timemoe:TimeMoE", dict(hf_id="Maple728/TimeMoE-50M")),
    "timemoe-200m":       ("hindcast.models.timemoe:TimeMoE", dict(hf_id="Maple728/TimeMoE-200M")),
    # ---- Benchmark B: TEMPLATE's pool ----
    "moment-small":       ("hindcast.models.moment:Moment", dict(hf_id="AutonLab/MOMENT-1-small")),
    "moment-base":        ("hindcast.models.moment:Moment", dict(hf_id="AutonLab/MOMENT-1-base")),
    "moment-large":       ("hindcast.models.moment:Moment", dict(hf_id="AutonLab/MOMENT-1-large")),
    "timer-small":        ("hindcast.models.repo:RepoBackbone", dict(spec="timer-small")),
    "timer-base":         ("hindcast.models.repo:RepoBackbone", dict(spec="timer-base")),
    "timerxl-small":      ("hindcast.models.repo:RepoBackbone", dict(spec="timerxl-small")),
    "timerxl-base":       ("hindcast.models.repo:RepoBackbone", dict(spec="timerxl-base")),
    "units-small":        ("hindcast.models.repo:RepoBackbone", dict(spec="units-small")),
    "units-base":         ("hindcast.models.repo:RepoBackbone", dict(spec="units-base")),
    "units-large":        ("hindcast.models.repo:RepoBackbone", dict(spec="units-large")),
    "timer-84m":          ("hindcast.models.timer:TimerXL", dict(hf_id="thuml/timer-base-84m")),
    # ---- smoke tests ----
    "toy-small":          ("hindcast.models.toy:Toy", dict(hidden=32, layers=2, pretrain_steps=150, seed=0)),
    "toy-wide":           ("hindcast.models.toy:Toy", dict(hidden=96, layers=2, pretrain_steps=300, seed=1)),
    "toy-deep":           ("hindcast.models.toy:Toy", dict(hidden=48, layers=4, pretrain_steps=300, seed=2)),
    "toy-untrained":      ("hindcast.models.toy:Toy", dict(hidden=48, layers=2, pretrain_steps=0, seed=3)),
}


def load_adapter(name, device="cpu"):
    path, kwargs = MODELS[name]
    mod, cls = path.split(":")
    adapter = getattr(importlib.import_module(mod), cls)(device=device, **kwargs)
    adapter.name = name
    return adapter
