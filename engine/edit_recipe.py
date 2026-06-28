"""编辑配方：可序列化、跨图复用、批量应用。"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from engine.edit_pipeline import EditOptions, apply_edits


@dataclass
class RecipeStep:
    kind: str  # "options" | "instruction"
    label: str = ""
    options: EditOptions | None = None
    instruction: str = ""

    def to_dict(self) -> dict:
        if self.kind == "options" and self.options:
            return {
                "kind": "options",
                "label": self.label,
                "options": asdict(self.options),
            }
        return {"kind": "instruction", "label": self.label, "instruction": self.instruction}

    @staticmethod
    def from_dict(d: dict) -> "RecipeStep":
        if d.get("kind") == "options":
            opts = EditOptions(**{k: v for k, v in d.get("options", {}).items() if k in EditOptions.__dataclass_fields__})
            return RecipeStep("options", d.get("label", ""), options=opts)
        return RecipeStep("instruction", d.get("label", ""), instruction=d.get("instruction", ""))


@dataclass
class EditRecipe:
    name: str = "未命名配方"
    steps: list[RecipeStep] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "name": self.name,
            "steps": [s.to_dict() for s in self.steps],
        }

    @staticmethod
    def from_dict(d: dict) -> "EditRecipe":
        steps = [RecipeStep.from_dict(s) for s in d.get("steps", [])]
        return EditRecipe(d.get("name", "配方"), steps, d.get("version", 1))


def apply_recipe(bgr, recipe: EditRecipe) -> tuple[object, list[str]]:
    import numpy as np
    out = bgr.copy()
    all_steps: list[str] = []
    for step in recipe.steps:
        if step.kind == "options" and step.options:
            out, msgs = apply_edits(out, step.options)
            all_steps.extend(msgs)
        elif step.kind == "instruction" and step.instruction:
            opts = EditOptions(instruction=step.instruction)
            out, msgs = apply_edits(out, opts)
            all_steps.extend(msgs)
    return np.ascontiguousarray(out), all_steps


def save_recipe(path: str | Path, recipe: EditRecipe) -> Path:
    p = Path(path)
    p.write_text(json.dumps(recipe.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_recipe(path: str | Path) -> EditRecipe:
    return EditRecipe.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def recipe_from_session_entries(entries: list[dict]) -> EditRecipe:
    steps = [RecipeStep.from_dict(e) for e in entries if e]
    return EditRecipe("当前编辑栈", steps)


def entry_from_options(opts: EditOptions, label: str) -> dict:
    return RecipeStep("options", label, options=opts).to_dict()


def entry_from_instruction(instruction: str, label: str) -> dict:
    return RecipeStep("instruction", label, instruction=instruction).to_dict()
