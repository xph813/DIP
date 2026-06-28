"""InstructPix2Pix 一句话改图（diffusers，按需加载）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


class InstructPix2PixEditor:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._pipe = None

    def _ensure(self) -> None:
        if self._pipe is not None:
            return
        if not self.model_dir.is_dir():
            raise FileNotFoundError(self.model_dir)
        from diffusers import StableDiffusionInstructPix2PixPipeline

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            str(self.model_dir),
            torch_dtype=dtype,
            safety_checker=None,
            local_files_only=True,
        )
        if torch.cuda.is_available():
            self._pipe.to("cuda")
        self._pipe.set_progress_bar_config(disable=True)

    @staticmethod
    def _resize_for_edit(pil: Image.Image, max_side: int) -> Image.Image:
        w, h = pil.size
        scale = max_side / max(w, h)
        if scale >= 1.0:
            return pil
        nw, nh = int(w * scale), int(h * scale)
        nw = max(64, nw - nw % 8)
        nh = max(64, nh - nh % 8)
        return pil.resize((nw, nh), Image.Resampling.LANCZOS)

    def edit(
        self,
        image_path: str,
        instruction: str,
        *,
        steps: int = 15,
        max_side: int = 512,
        guidance_scale: float = 7.5,
        image_guidance_scale: float = 1.2,
    ) -> np.ndarray:
        self._ensure()
        pil_in = Image.open(image_path).convert("RGB")
        orig_size = pil_in.size
        pil = self._resize_for_edit(pil_in, max_side)
        with torch.inference_mode():
            out = self._pipe(
                prompt=instruction.strip(),
                image=pil,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                image_guidance_scale=image_guidance_scale,
            ).images[0]
        if out.size != orig_size:
            out = out.resize(orig_size, Image.Resampling.LANCZOS)
        bgr = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
        return bgr

    def close(self) -> None:
        self._pipe = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
