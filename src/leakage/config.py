"""Config loading. Every scenario knob lives in config/*.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

from .data import Network, load_network, scale_hurdles
from .model import ModelOptions

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "config/base.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(path)
    return cfg


def rel(path: str | Path) -> str:
    """Path relative to the repo root when inside it (for display and LATEST.txt).

    Forward slashes on every platform, since run outputs are committed and read anywhere."""
    path = Path(path)
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def network_from_config(cfg: dict) -> Network:
    """The data folder, with the trade-friction dial `data.hurdle_scale` applied (default 1)."""
    d = cfg["data"]
    net = load_network(resolve(d["dir"]), label=d.get("label", ""))
    k = float(d.get("hurdle_scale", 1.0))
    return net if k == 1.0 else scale_hurdles(net, k)


def options_from_config(cfg: dict) -> ModelOptions:
    return ModelOptions.from_config(cfg)


def scc(cfg: dict, tau: float) -> float:
    """tau_s, the social cost of carbon used to score outcomes (default: the carbon price)."""
    v = cfg["policy"].get("social_cost_of_carbon")
    return float(tau if v is None else v)
