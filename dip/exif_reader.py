"""EXIF 读取与拍摄建议（含 RAW 嵌入缩略图）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from PIL.ExifTags import TAGS

from dip.image_io import is_raw, read_thumbnail_pil


@dataclass
class ExifInfo:
    iso: int | None = None
    shutter: str | None = None
    shutter_sec: float | None = None
    aperture: str | None = None
    focal_mm: float | None = None
    camera: str | None = None
    lens: str | None = None
    tips: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = []
        if self.camera:
            parts.append(self.camera)
        if self.focal_mm:
            parts.append(f"{self.focal_mm:.0f}mm")
        if self.aperture:
            parts.append(f"f/{self.aperture}")
        if self.shutter:
            parts.append(f"{self.shutter}s")
        if self.iso:
            parts.append(f"ISO {self.iso}")
        return " · ".join(parts) if parts else "无 EXIF"


def _ratio_to_float(val) -> float | None:
    try:
        if hasattr(val, "numerator"):
            return float(val.numerator) / max(float(val.denominator), 1)
        if isinstance(val, tuple) and len(val) == 2:
            return float(val[0]) / max(float(val[1]), 1)
        return float(val)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _parse_pil_exif(exif) -> ExifInfo:
    info = ExifInfo()
    if not exif:
        return info
    tagged = {TAGS.get(k, k): v for k, v in exif.items()}
    info.iso = tagged.get("ISOSpeedRatings") or tagged.get("PhotographicSensitivity")
    if isinstance(info.iso, tuple):
        info.iso = info.iso[0]
    info.iso = int(info.iso) if info.iso else None

    exp = _ratio_to_float(tagged.get("ExposureTime"))
    if exp:
        info.shutter_sec = exp
        info.shutter = f"{exp:.4f}".rstrip("0").rstrip(".") if exp >= 1 else f"1/{int(round(1/exp))}"

    ap = _ratio_to_float(tagged.get("FNumber"))
    if ap:
        info.aperture = f"{ap:.1f}".rstrip("0").rstrip(".")

    focal = _ratio_to_float(tagged.get("FocalLength"))
    if focal:
        info.focal_mm = focal

    info.camera = tagged.get("Model") or tagged.get("CameraModel")
    info.lens = tagged.get("LensModel")
    info.tips = _build_exif_tips(info)
    return info


def read_exif(image_path: str | Path) -> ExifInfo:
    path = Path(image_path)
    try:
        if is_raw(path):
            thumb = read_thumbnail_pil(path)
            if thumb is not None:
                return _parse_pil_exif(thumb.getexif())
            try:
                import rawpy
                with rawpy.imread(str(path)) as raw:
                    make = getattr(raw, "camera_make", None) or ""
                    model = getattr(raw, "camera_model", None) or ""
                    info = ExifInfo(camera=f"{make} {model}".strip() or None)
                    info.tips = _build_exif_tips(info)
                    return info
            except Exception:
                return ExifInfo()
        return _parse_pil_exif(Image.open(path).getexif())
    except Exception:
        return ExifInfo()


def _build_exif_tips(info: ExifInfo) -> list[str]:
    tips: list[str] = []
    if info.shutter_sec and info.focal_mm:
        min_shutter = 1.0 / max(info.focal_mm, 24)
        if info.shutter_sec > min_shutter * 1.5:
            tips.append(
                f"快门 {info.shutter}s 偏慢（{info.focal_mm:.0f}mm 建议 ≥1/{int(round(1/min_shutter))}s 或三脚架）"
            )
    if info.iso and info.iso > 3200:
        tips.append(f"ISO {info.iso} 较高，噪点风险大，可降 ISO 或补光")
    elif info.iso and info.iso > 1600:
        tips.append(f"ISO {info.iso} 偏高，后期注意降噪")
    if info.aperture:
        try:
            f = float(info.aperture)
            if f >= 8:
                tips.append(f"f/{info.aperture} 小光圈，景深大，适合风光/建筑")
            elif f <= 2.8:
                tips.append(f"f/{info.aperture} 大光圈，注意对焦平面与景深")
        except ValueError:
            pass
    if info.focal_mm:
        if info.focal_mm <= 24:
            tips.append(f"{info.focal_mm:.0f}mm 广角，注意边缘透视与畸变")
        elif info.focal_mm >= 85:
            tips.append(f"{info.focal_mm:.0f}mm 中长焦，适合压缩背景与人像")
    return tips[:4]
