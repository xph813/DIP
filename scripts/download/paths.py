"""Project root resolution for download scripts."""
from __future__ import annotations

from pathlib import Path

_ROOT: Path | None = None


def default_root() -> Path:
    """Default to repository root (parent of scripts/)."""
    return Path(__file__).resolve().parents[2]


def get_root() -> Path:
    return _ROOT if _ROOT is not None else default_root()


def set_root(root: Path) -> Path:
    global _ROOT
    _ROOT = root.expanduser().resolve()
    _ROOT.mkdir(parents=True, exist_ok=True)
    return _ROOT
