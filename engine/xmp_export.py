"""导出 Coach 元数据为 XMP 侧车文件。"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape


def write_xmp_sidecar(
    image_path: str | Path,
    *,
    aesthetic: float | None = None,
    scene_zh: str = "",
    coach_summary: str = "",
    recipe_name: str = "",
    radar: dict | None = None,
) -> Path:
    img = Path(image_path)
    xmp_path = img.with_suffix(img.suffix + ".xmp")
    radar_str = ""
    if radar:
        radar_str = " | ".join(f"{k}={v:.1f}" for k, v in radar.items())
    body = f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:coach="http://dip.project/coach/1.0/"
      coach:AestheticScore="{aesthetic or ''}"
      coach:Scene="{escape(scene_zh)}"
      coach:Radar="{escape(radar_str)}"
      coach:Recipe="{escape(recipe_name)}"
      coach:Summary="{escape(coach_summary[:500])}"/>
  </rdf:RDF>
</x:xmpmeta>
"""
    xmp_path.write_text(body, encoding="utf-8")
    return xmp_path
