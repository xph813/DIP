"""编辑会话：原图 → 多步预览栈（内存，支持跳转/撤销）。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EditStep:
    label: str
    image: np.ndarray
    recipe_entry: dict | None = None


@dataclass
class EditSession:
    original: np.ndarray | None = None
    steps: list[EditStep] = field(default_factory=list)

    def set_original(self, bgr: np.ndarray | None) -> None:
        self.original = bgr.copy() if bgr is not None else None
        self.steps.clear()

    def clear(self) -> None:
        self.original = None
        self.steps.clear()

    def push(self, bgr: np.ndarray, label: str, recipe_entry: dict | None = None) -> None:
        self.steps.append(EditStep(label=label, image=bgr.copy(), recipe_entry=recipe_entry))

    def recipe_entries(self) -> list[dict]:
        return [s.recipe_entry for s in self.steps if s.recipe_entry]

    def current(self) -> np.ndarray | None:
        if self.steps:
            return self.steps[-1].image
        return self.original

    def base_image(self, fallback: np.ndarray | None = None) -> np.ndarray | None:
        """当前编辑底图；避免对 ndarray 使用 `or`。"""
        cur = self.current()
        if cur is not None:
            return cur
        return fallback

    def undo(self) -> bool:
        if self.steps:
            self.steps.pop()
            return True
        return False

    def reset(self) -> None:
        self.steps.clear()

    def jump_to(self, index: int) -> np.ndarray | None:
        """index=0 原图，index=i 表示保留前 i 步。"""
        if self.original is None:
            return None
        if index <= 0:
            self.steps.clear()
            return self.original
        if index > len(self.steps):
            index = len(self.steps)
        self.steps = self.steps[:index]
        return self.steps[-1].image if self.steps else self.original

    def history_labels(self) -> list[str]:
        labels = ["原图"]
        for i, step in enumerate(self.steps, 1):
            labels.append(f"步骤{i}: {step.label}")
        return labels

    @property
    def depth(self) -> int:
        return len(self.steps)
