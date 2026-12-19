"""Configuration loading, dotted overrides, and stable hashing for frozen runs."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def parse_override(s: str) -> tuple[str, Any]:
    """'retrieval.mode=dense' -> ('retrieval.mode', 'dense'); values parsed as YAML."""
    key, _, raw = s.partition("=")
    return key.strip(), yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: list[str] | dict | None = None) -> dict:
    """Load configs/default.yaml, then an optional variant file, then dotted overrides.

    A variant file may contain `base: <file>` to inherit from another config.
    """
    default_path = ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(default_path.read_text())
    if path:
        path = Path(path)
        if not path.is_absolute() and not path.exists():
            path = ROOT / path
        var = yaml.safe_load(path.read_text()) or {}
        if path.resolve() != default_path.resolve():
            cfg = deep_update(cfg, {k: v for k, v in var.items() if k != "base"})
    if isinstance(overrides, dict):
        cfg = deep_update(cfg, overrides)
    elif overrides:
        for o in overrides:
            k, v = parse_override(o)
            set_dotted(cfg, k, v)
    return cfg


def resolve(cfg: dict, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
