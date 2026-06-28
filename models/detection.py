"""RT-DETR 目标检测（Ultralytics，按需加载）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np


# COCO 类名子集 → 中文
COCO_ZH = {
    "person": "人物",
    "bicycle": "自行车",
    "car": "汽车",
    "dog": "狗",
    "cat": "猫",
    "bird": "鸟",
    "horse": "马",
    "sheep": "羊",
    "cow": "牛",
    "elephant": "大象",
    "bear": "熊",
    "zebra": "斑马",
    "giraffe": "长颈鹿",
    "backpack": "背包",
    "umbrella": "伞",
    "handbag": "手提包",
    "tie": "领带",
    "suitcase": "行李箱",
    "frisbee": "飞盘",
    "skis": "滑雪板",
    "snowboard": "单板",
    "sports ball": "球",
    "kite": "风筝",
    "baseball bat": "球棒",
    "skateboard": "滑板",
    "surfboard": "冲浪板",
    "tennis racket": "球拍",
    "bottle": "瓶子",
    "wine glass": "酒杯",
    "cup": "杯子",
    "fork": "叉子",
    "knife": "刀",
    "spoon": "勺子",
    "bowl": "碗",
    "banana": "香蕉",
    "apple": "苹果",
    "orange": "橙子",
    "broccoli": "西兰花",
    "carrot": "胡萝卜",
    "pizza": "披萨",
    "donut": "甜甜圈",
    "cake": "蛋糕",
    "chair": "椅子",
    "couch": "沙发",
    "potted plant": "盆栽",
    "bed": "床",
    "dining table": "餐桌",
    "toilet": "马桶",
    "tv": "电视",
    "laptop": "笔记本",
    "mouse": "鼠标",
    "remote": "遥控器",
    "keyboard": "键盘",
    "cell phone": "手机",
    "book": "书",
    "clock": "钟",
    "vase": "花瓶",
    "scissors": "剪刀",
    "teddy bear": "玩具熊",
}


class RTDetrDetector:
    def __init__(self, weights: str | Path, conf: float = 0.35):
        self.weights = Path(weights)
        self.conf = conf
        self._model = None

    def _ensure(self):
        if self._model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        from ultralytics import RTDETR
        self._model = RTDETR(str(self.weights))

    def detect(self, bgr: np.ndarray) -> list[dict[str, Any]]:
        self._ensure()
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = self._model.predict(rgb, conf=self.conf, verbose=False)
        if not results:
            return []
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return []
        h, w = bgr.shape[:2]
        names = r0.names or {}
        dets = []
        for box in r0.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = names.get(cls_id, str(cls_id))
            cx = (xyxy[0] + xyxy[2]) / 2 / w
            cy = (xyxy[1] + xyxy[3]) / 2 / h
            dets.append({
                "class": name,
                "label_zh": COCO_ZH.get(name, name),
                "conf": conf,
                "bbox": xyxy.tolist(),
                "centroid_x": float(cx),
                "centroid_y": float(cy),
            })
        dets.sort(key=lambda d: d["conf"], reverse=True)
        return dets

    def close(self) -> None:
        self._model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
