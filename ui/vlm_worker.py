"""VLM 点评后台线程。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from configs.loader import load_config
from engine.coach_report import CoachReport
from engine.diagnosis import DiagnosisResult
from engine.vlm_prompt import build_vlm_prompt, format_vlm_json_for_ui, parse_vlm_json
from models.vlm import QwenVLCoach


class VlmWorker(QThread):
    finished = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        image_path: str,
        diagnosis: DiagnosisResult,
        *,
        coach_report: CoachReport | None = None,
        references: list[dict] | None = None,
    ):
        super().__init__()
        self.image_path = image_path
        self.diagnosis = diagnosis
        self.coach_report = coach_report
        self.references = references or []

    def run(self) -> None:
        coach = None
        try:
            cfg = load_config("default.yaml")
            inf = cfg.get("inference", {})
            if not inf.get("use_vlm", True):
                raise RuntimeError("VLM 已在配置中关闭")
            vlm_dir = Path(cfg["paths"]["qwen_vl"])
            if not vlm_dir.is_dir():
                raise RuntimeError(f"未找到 Qwen 权重: {vlm_dir}")
            coach = QwenVLCoach(vlm_dir, load_4bit=inf.get("vlm_4bit", True))
            prompt = build_vlm_prompt(
                self.diagnosis, self.coach_report, self.references,
            )
            ref_path = None
            if self.references and Path(self.references[0]["path"]).is_file():
                ref_path = self.references[0]["path"]
            raw = coach.generate(self.image_path, prompt, ref_path=ref_path)
            parsed = parse_vlm_json(raw)
            text = format_vlm_json_for_ui(parsed) if parsed else raw
            self.finished.emit(text)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if coach:
                coach.close()
