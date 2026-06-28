"""参考图选择：用户自建索引 + 调色用参考。"""
from __future__ import annotations

from pathlib import Path

from configs.loader import load_config


def user_index_ready(cfg: dict | None = None) -> bool:
    cfg = cfg or load_config("default.yaml")
    paths = cfg.get("paths", {})
    idx = Path(cfg["project_root"]) / paths.get("user_faiss_index", "")
    meta = Path(cfg["project_root"]) / paths.get("user_faiss_meta", "")
    return idx.is_file() and meta.is_file()


def should_use_user_index(cfg: dict | None = None) -> bool:
    cfg = cfg or load_config("default.yaml")
    ret = cfg.get("retrieval", {})
    if ret.get("use_user_index", False):
        return True
    if ret.get("auto_user_index", True):
        return user_index_ready(cfg)
    return False


def pick_grade_reference(refs: list[dict]) -> str:
    """调色优先用用户自建参考图，其次同场景参考。"""
    if not refs:
        return ""
    for r in refs:
        rt = str(r.get("ref_type") or "")
        if rt.startswith("user") and r.get("path"):
            return str(r["path"])
    for r in refs:
        if r.get("same_scene") and r.get("path"):
            return str(r["path"])
    return str(refs[0].get("path") or "")
