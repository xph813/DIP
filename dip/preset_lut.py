"""预设风格 LUT（无需训练）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from configs.loader import ROOT

PRESETS = {
    "原图": None,
    "清新": "fresh",
    "日系": "japanese",
    "胶片": "film",
    "电影感": "cinematic",
    "黑白": "mono",
}


def load_preset_names() -> list[str]:
    names = list(PRESETS.keys())
    path = ROOT / "configs" / "user_presets.yaml"
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for label in (data.get("presets") or {}).keys():
            if label not in names:
                names.append(label)
    return names


def apply_preset(bgr: np.ndarray, name: str) -> np.ndarray:
    key = PRESETS.get(name)
    if key is None:
        path = ROOT / "configs" / "user_presets.yaml"
        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            key = (data.get("presets") or {}).get(name)
    if key is None:
        return bgr.copy()
    img = bgr.astype(np.float32) / 255.0
    if key == "fresh":
        img = _sat(img, 1.15)
        img = _gamma(img, 0.95)
    elif key == "japanese":
        img = _lift_shadows(img, 0.06)
        img = _sat(img, 0.85)
        img = _tint(img, warm=0.02)
    elif key == "film":
        img = _gamma(img, 1.08)
        img = _sat(img, 0.9)
        img = _fade(img, 0.04)
    elif key == "cinematic":
        img = _gamma(img, 1.12)
        img = _sat(img, 1.05)
        img = _crush_blacks(img, 0.03)
        img = _tint(img, warm=0.015)
    elif key == "mono":
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _gamma(img, g):
    return np.power(np.clip(img, 0, 1), g)


def _sat(img, s):
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0


def _lift_shadows(img, amount):
    return np.clip(img + amount * (1 - img), 0, 1)


def _fade(img, amount):
    return img * (1 - amount) + amount


def _crush_blacks(img, amount):
    return np.clip((img - amount) / (1 - amount), 0, 1)


def _tint(img, warm=0.0):
    out = img.copy()
    out[:, :, 2] = np.clip(out[:, :, 2] + warm, 0, 1)
    out[:, :, 0] = np.clip(out[:, :, 0] - warm * 0.5, 0, 1)
    return out
