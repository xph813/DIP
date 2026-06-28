#!/usr/bin/env python3
"""AVA 分层建 FAISS 索引：美学+构图+色彩特征，按场景配额采样。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.loader import load_config
from data.ava_dataset import distribution_mean, load_ava_table, load_test_ids
from data.places365_scene import SCENE_ZH
from models.retrieval_features import build_retrieval_vector, color_hist_feature
from models.swin_aesthetic import load_aesthetic_model
from models.swin_composition import load_composition_model
from models.swin_scene import load_scene_model


def _stratified_sample(rows: list[tuple], max_per_scene: int, max_total: int) -> list[tuple]:
    """rows: (mean, path, scene_label, comp_rules)"""
    by_scene: dict[str, list] = defaultdict(list)
    for row in rows:
        by_scene[row[2]].append(row)
    picked: list[tuple] = []
    for scene in sorted(by_scene.keys()):
        group = sorted(by_scene[scene], key=lambda x: x[0], reverse=True)[:max_per_scene]
        picked.extend(group)
    picked.sort(key=lambda x: x[0], reverse=True)
    return picked[:max_total]


def main() -> None:
    ap = argparse.ArgumentParser(description="构建 FAISS 参考图索引（场景分层）")
    ap.add_argument("--config", default="default.yaml")
    ap.add_argument("--min-score", type=float, default=7.0)
    ap.add_argument("--max-images", type=int, default=8000)
    ap.add_argument("--max-per-scene", type=int, default=400)
    ap.add_argument("--output-dir", default="indexes/faiss_ava")
    args = ap.parse_args()

    cfg = load_config(args.config)
    inf = cfg.get("inference", {})
    out_dir = Path(cfg["project_root"]) / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    table = load_ava_table(cfg["paths"]["ava_meta"])
    test_ids = load_test_ids(cfg["paths"]["ava_test_list"])
    img_dir = Path(cfg["paths"]["ava_images"])
    ckpt = Path(cfg["project_root"]) / inf["checkpoint"]
    comp_ckpt = Path(cfg["paths"].get("composition_checkpoint", ""))
    scene_ckpt = Path(cfg["paths"].get("scene_checkpoint", ""))

    candidates: list[tuple[float, str]] = []
    for _, row in table.iterrows():
        iid = int(row.ImageId)
        if iid in test_ids:
            continue
        votes = np.array([row[f"r{k}"] for k in range(1, 11)], dtype=np.float64)
        mean = distribution_mean(votes / max(votes.sum(), 1))
        if mean < args.min_score:
            continue
        p = img_dir / f"{iid}.jpg"
        if p.is_file():
            candidates.append((mean, str(p)))
    if not candidates:
        raise SystemExit("没有符合条件的参考图")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aes = load_aesthetic_model(str(ckpt), device)
    comp = load_composition_model(str(comp_ckpt), device) if comp_ckpt.is_file() else None
    scene_model = None
    if scene_ckpt.is_file():
        scene_model = load_scene_model(str(scene_ckpt), device)

    rs, cs = cfg["model"]["resize_short"], cfg["model"]["input_size"]
    tagged: list[tuple] = []
    for mean, path in tqdm(candidates, desc="场景打标"):
        try:
            pil = Image.open(path)
            scene_label = "indoor"
            if scene_model is not None:
                scene_label, _, _ = scene_model.predict_image(pil, device, rs, cs)
            comp_rules: list[str] = []
            if comp is not None:
                comp_rules, _ = comp.predict_image(pil, device, rs, cs)
            tagged.append((mean, path, scene_label, comp_rules))
        except Exception:
            continue

    rows = _stratified_sample(tagged, args.max_per_scene, args.max_images)
    print(f"分层采样: {len(tagged)} 候选 → {len(rows)} 入库")

    feats, paths, scores, scene_labels, comp_tags_list = [], [], [], [], []
    for mean, path, scene_label, comp_rules in tqdm(rows, desc="提特征"):
        try:
            pil = Image.open(path)
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            aes_f = aes.extract_features(pil, device, rs, cs)
            comp_p = None
            if comp is not None:
                _, comp_p = comp.predict_image(pil, device, rs, cs)
            vec = build_retrieval_vector(aes_f, comp_p, color_hist_feature(bgr))
            feats.append(vec)
            paths.append(path)
            scores.append(mean)
            scene_labels.append(scene_label)
            comp_tags_list.append(comp_rules[:3])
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

    scene_counts: dict[str, int] = defaultdict(int)
    for s in scene_labels:
        scene_counts[s] += 1

    meta = {
        "paths": paths,
        "scores": scores,
        "scene_labels": scene_labels,
        "scene_zh": [SCENE_ZH.get(s, s) for s in scene_labels],
        "composition_tags": comp_tags_list,
        "dim": mat.shape[1],
        "count": len(paths),
        "feature": "aesthetic+composition+color",
        "scene_counts": dict(scene_counts),
        "max_per_scene": args.max_per_scene,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成: {len(paths)} 张, dim={mat.shape[1]} → {out_dir}")
    print("场景分布:", dict(scene_counts))


if __name__ == "__main__":
    main()
