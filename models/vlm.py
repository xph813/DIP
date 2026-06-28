"""Qwen2.5-VL 自然语言点评（4-bit 按需加载）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch


class QwenVLCoach:
    def __init__(self, model_dir: str | Path, load_4bit: bool = True):
        self.model_dir = Path(model_dir)
        self.load_4bit = load_4bit
        self._model = None
        self._processor = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        if not self.model_dir.is_dir():
            raise FileNotFoundError(self.model_dir)
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        kwargs: dict = {"device_map": "auto", "torch_dtype": torch.bfloat16}
        if self.load_4bit:
            try:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError:
                pass
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(self.model_dir), **kwargs)
        self._processor = AutoProcessor.from_pretrained(str(self.model_dir))

    def generate(
        self,
        image_path: str,
        prompt: str,
        *,
        ref_path: str | None = None,
        max_new_tokens: int = 768,
    ) -> str:
        self._ensure()
        from qwen_vl_utils import process_vision_info

        content: list[dict] = [{"type": "image", "image": image_path}]
        if ref_path and Path(ref_path).is_file():
            content.append({"type": "image", "image": ref_path})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)
        with torch.inference_mode():
            out_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def close(self) -> None:
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
