#!/usr/bin/env python3
"""从 Coach 会话 JSON 导出 VLM 微调 JSONL。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.vlm_prompt import build_vlm_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/coach_vlm_train.jsonl"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("w", encoding="utf-8") as fout:
        for fp in sorted(args.sessions_dir.glob("*.json")):
            try:
                payload = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            img = payload.get("image_path", "")
            vlm = (payload.get("vlm_text") or "").strip()
            if not img or not vlm or not Path(img).is_file():
                continue
            diag_raw = payload.get("diagnosis") or {}
            coach_raw = payload.get("coach_report")
            try:
                from engine.diagnosis import DiagnosisResult
                diag = DiagnosisResult(**{k: v for k, v in diag_raw.items()
                    if k in DiagnosisResult.__dataclass_fields__}) if diag_raw else None
            except Exception:
                diag = None
            prompt = build_vlm_prompt(diag, coach_raw) if diag else "摄影教练 JSON 点评"
            line = {"image": img, "prompt": prompt, "response": vlm}
            fout.write(json.dumps(line, ensure_ascii=False) + "\n")
            count += 1
    print(f"导出 {count} 条 → {args.out}")


if __name__ == "__main__":
    main()
