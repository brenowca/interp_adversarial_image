"""YAML-backed config loading and merging helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_dicts(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries."""
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def dict_to_namespace(obj: Any) -> Any:
    """Convert nested dictionaries to SimpleNamespace for dot access."""
    if isinstance(obj, Mapping):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [dict_to_namespace(v) for v in obj]
    return obj


def load_config(*paths: str | Path, **kw_paths: str | Path) -> SimpleNamespace:
    """Load and merge multiple YAML configs into a namespace."""
    config: dict[str, Any] = {}
    for path in paths:
        if path is None:
            continue
        cfg_part = load_yaml(path)
        config = merge_dicts(config, cfg_part)
    for key, path in kw_paths.items():
        if path is None:
            continue
        cfg_part = load_yaml(path)
        config = merge_dicts(config, {key: cfg_part})
    return dict_to_namespace(config)


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    """Persist a config mapping to disk."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)
