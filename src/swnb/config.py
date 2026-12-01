"""Configuration loading and agent construction."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .baselines import Banditron, ContextualThompson, LinUCB, RandomPolicy
from .neuralbandit import NeuralBandit1, NeuralBandit2, NeuralBandit3

AGENTS = {
    "random": RandomPolicy,
    "nb1": NeuralBandit1,
    "nb2": NeuralBandit2,
    "nb3": NeuralBandit3,
    "linucb": LinUCB,
    "cts": ContextualThompson,
    "banditron": Banditron,
}

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def _deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_setting(setting: str, scale: str, config_dir=CONFIG_DIR) -> dict:
    """Resolve configs/<setting>.yaml with the chosen scale's overrides applied."""
    cfg = load_yaml(Path(config_dir) / f"{setting}.yaml")
    scales = cfg.pop("scales")
    if scale not in scales:
        raise KeyError(f"scale {scale!r} not in {list(scales)}")
    cfg = _deep_update(cfg, scales[scale])
    p = cfg.get("data", {}).get("path")
    if p and not Path(p).is_absolute():
        cfg["data"]["path"] = str(REPO_ROOT / p)
    cfg["scale"] = scale
    cfg["setting"] = setting
    return cfg


def load_methods(config_dir=CONFIG_DIR) -> dict:
    return load_yaml(Path(config_dir) / "methods.yaml")


def method_spec(name: str, methods_cfg: dict) -> dict:
    """Full parameter dict of a method: type defaults <- method overrides."""
    if name not in methods_cfg["methods"]:
        raise KeyError(f"unknown method {name!r}; see configs/methods.yaml")
    spec = copy.deepcopy(methods_cfg["methods"][name])
    typ = spec["type"]
    base = methods_cfg.get("defaults", {}).get(typ, {})
    full = _deep_update(base, spec)
    return full


def group_methods(group: str, methods_cfg: dict) -> list[str]:
    groups = methods_cfg.get("groups", {})
    if group not in groups:
        raise KeyError(f"unknown group {group!r}; available: {list(groups)}")
    return list(groups[group])


def build_agent(spec: dict, n_features: int, n_actions: int, seed, horizon: int | None = None):
    spec = dict(spec)
    typ = spec.pop("type")
    spec.pop("label", None)
    cls = AGENTS[typ]
    if typ in ("nb1", "nb2", "nb3"):
        return cls(n_features, n_actions, seed=seed, horizon=horizon, **spec)
    return cls(n_features, n_actions, seed=seed, **spec)
