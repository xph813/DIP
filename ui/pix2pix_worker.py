"""按自然语言指令改图（编辑 Tab 用规则引擎；创意 Tab 可选生成式 Pix2Pix）。"""
from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from dip.image_io import read_bgr

from configs.loader import load_config
from engine.instruction_edit import apply_instruction


def bgr_to_qimage(bgr) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class Pix2PixWorker(QThread):
    finished = Signal(object)
    error = Signal(str)
    status = Signal(str)

    def __init__(self, image_path: str, instruction: str, *, force_generative: bool = False):
        super().__init__()
        self.image_path = image_path
        self.instruction = instruction
        self.force_generative = force_generative

    def run(self) -> None:
        editor = None
        try:
            cfg = load_config("default.yaml")
            inf = cfg.get("inference", {})
            generative = self.force_generative or inf.get("use_pix2pix_generative", False)

            if generative:
                from engine.pix2pix_prompt import translate_pix2pix_prompt
                from models.instruct_pix2pix import InstructPix2PixEditor

                if not inf.get("use_pix2pix", True):
                    raise RuntimeError("创意改图已在配置中关闭")
                model_dir = Path(cfg["paths"]["instruct_pix2pix"])
                if not model_dir.is_dir():
                    raise RuntimeError(f"未找到生成式模型: {model_dir}")
                en_prompt = translate_pix2pix_prompt(self.instruction)
                self.status.emit(f"生成式改图: {en_prompt}")
                editor = InstructPix2PixEditor(model_dir)
                bgr = editor.edit(
                    self.image_path,
                    en_prompt,
                    steps=int(inf.get("pix2pix_steps", 20)),
                    max_side=int(inf.get("pix2pix_max_side", 512)),
                    guidance_scale=float(inf.get("pix2pix_guidance", 8.0)),
                    image_guidance_scale=float(inf.get("pix2pix_image_guidance", 1.0)),
                )
            else:
                bgr = read_bgr(self.image_path)
                if bgr is None:
                    raise RuntimeError("无法读取图片")
                bgr, steps = apply_instruction(bgr, self.instruction)
                self.status.emit("已应用：" + "；".join(steps))

            self.finished.emit(bgr_to_qimage(bgr))
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if editor:
                editor.close()
