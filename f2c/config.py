"""Configuration: configs/base.yaml, overridden by configs/<dataset>.yaml, then by command-line
`key.sub=value` pairs (e.g. `train.lr=0.0005 model.n_layers=2`)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(dataset: str, overrides: list[str] | None = None) -> dict:
    """Load the merged config for `dataset` (name of a file in configs/, without .yaml)."""
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))
    ds_file = CONFIG_DIR / f"{dataset}.yaml"
    if not ds_file.exists():
        raise FileNotFoundError(f"No config for dataset '{dataset}': {ds_file}")
    cfg = _merge(base, yaml.safe_load(ds_file.read_text(encoding="utf-8")))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got '{item}'")
        key, raw = item.split("=", 1)
        _set_dotted(cfg, key, yaml.safe_load(raw))  # yaml parses numbers, bools, lists
    root = Path(cfg["data"]["root"])
    cfg["data"]["root"] = str(root if root.is_absolute() else PROJECT_ROOT / root)
    return cfg
