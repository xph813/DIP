#!/usr/bin/env python3
"""从用户本地文件夹构建参考图 FAISS 索引（目标风格库）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.loader import load_config
from data.places365_scene import SCENE_ZH
from models.retrieval_features import build_retrieval_vector, color_hist_feature
from models.swin_aesthetic import load_aesthetic_model
from models.swin_composition import load_composition_model
from models.swin_scene import load_scene_model

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description="用户自建参考图索引")
    ap.add_argument("--folder", required=True, help="参考图文件夹")
    ap.add_argument("--config", default="default.yaml")
    ap.add_argument("--output-dir", default="indexes/user_refs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    inf = cfg.get("inference", {})
    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"文件夹不存在: {folder}")

    out_dir = Path(cfg["project_root"]) / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in _IMAGE_EXTS)
    if not files:
        raise SystemExit("未找到图片")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(cfg["project_root"]) / inf["checkpoint"]
    comp_ckpt = Path(cfg["paths"].get("composition_checkpoint", ""))
    scene_ckpt = Path(cfg["paths"].get("scene_checkpoint", ""))
    aes = load_aesthetic_model(str(ckpt), device)
    comp = load_composition_model(str(comp_ckpt), device) if comp_ckpt.is_file() else None
    scene_model = load_scene_model(str(scene_ckpt), device) if scene_ckpt.is_file() else None
    rs, cs = cfg["model"]["resize_short"], cfg["model"]["input_size"]

    feats, paths, scores, scene_labels, comp_tags = [], [], [], [], []
    for fp in tqdm(files, desc="提特征"):
        try:
            pil = Image.open(fp)
            bgr = cv2.imread(str(fp))
            if bgr is None:
                continue
            score, _ = aes.predict_image(pil, device, rs, cs)
            scene_label = "indoor"
            if scene_model:
                scene_label, _, _ = scene_model.predict_image(pil, device, rs, cs)
            rules: list[str] = []
            comp_p = None
            if comp:
                rules, comp_p = comp.predict_image(pil, device, rs, cs)
            vec = build_retrieval_vector(aes.extract_features(pil, device, rs, cs), comp_p, color_hist_feature(bgr))
            feats.append(vec)
            paths.append(str(fp.resolve()))
            scores.append(float(score))
            scene_labels.append(scene_label)
            comp_tags.append(rules[:3])
        except Exception:
            continue

    if not feats:
        raise SystemExit("特征提取失败")

    import faiss
    mat = np.vstack(feats).astype(np.float32)
    faiss.normalize_L2(mat)
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    faiss.write_index(index, str(out_dir / "index.faiss"))

    meta = {
        "paths": paths,
        "scores": scores,
        "scene_labels": scene_labels,
        "scene_zh": [SCENE_ZH.get(s, s) for s in scene_labels],
        "composition_tags": comp_tags,
        "dim": mat.shape[1],
        "count": len(paths),
        "source": "user_folder",
        "folder": str(folder.resolve()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成: {len(paths)} 张 → {out_dir}")
    print("启用: configs/default.yaml 中 retrieval.use_user_index: true")


if __name__ == "__main__":
    main()
