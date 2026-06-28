"""配置加载：支持 extends 合并 YAML。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k == "extends":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(name: str = "default.yaml") -> dict[str, Any]:
    path = ROOT / "configs" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "extends" in cfg:
        parent = load_config(cfg["extends"])
        cfg = _deep_merge(parent, cfg)
    cfg["_config_path"] = str(path)
    cfg["project_root"] = str(ROOT / cfg.get("project_root", "."))
    local_path = ROOT / "configs" / "local.yaml"
    if local_path.is_file() and name == "default.yaml":
        with open(local_path, encoding="utf-8") as lf:
            local_cfg = yaml.safe_load(lf) or {}
        cfg = _deep_merge(cfg, local_cfg)
    root = Path(cfg["project_root"])
    for section in ("paths",):
        if section in cfg:
            cfg[section] = {k: str(root / v) for k, v in cfg[section].items()}
    return cfg
