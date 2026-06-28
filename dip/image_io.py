"""统一读图：JPG/PNG + Sony/Nikon/Canon/DJI 等 RAW（LibRaw/rawpy）。"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# 常见 RAW 扩展名（LibRaw 支持的主流厂商）
RAW_EXTENSIONS = frozenset({
    ".arw", ".srf", ".sr2",           # Sony
    ".nef", ".nrw",                    # Nikon
    ".cr2", ".cr3", ".crm",            # Canon
    ".dng",                            # Adobe / DJI / 通用
    ".raf",                            # Fujifilm
    ".orf",                            # Olympus / OM System
    ".rw2",                            # Panasonic / Lumix
    ".pef", ".ptx",                    # Pentax
    ".srw",                            # Samsung
    ".3fr",                            # Hasselblad
    ".rwl",                            # Leica
    ".iiq",                            # Phase One
    ".raw",                            # 通用
})

STANDARD_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
})

ALL_IMAGE_EXTENSIONS = STANDARD_EXTENSIONS | RAW_EXTENSIONS

FILE_DIALOG_FILTER = (
    "照片与 RAW ("
    "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff "
    "*.arw *.nef *.nrw *.cr2 *.cr3 *.dng *.raf *.orf *.rw2 *.pef *.srw"
    ");;"
    "RAW 原片 (*.arw *.nef *.nrw *.cr2 *.cr3 *.dng *.raf *.orf *.rw2 *.pef *.srw);;"
    "常见图片 (*.jpg *.jpeg *.png *.bmp *.webp)"
)

SAVE_DIALOG_FILTER = "JPEG (*.jpg);;PNG (*.png);;TIFF (*.tif)"


def is_raw(path: str | Path) -> bool:
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in ALL_IMAGE_EXTENSIONS


def _read_raw_bgr(path: Path, *, max_side: int = 8192) -> np.ndarray | None:
    try:
        import rawpy
    except ImportError as e:
        raise RuntimeError(
            "读取 RAW 需要 rawpy：pip install rawpy（Linux 需系统 LibRaw）"
        ) from e
    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                output_bps=8,
                no_auto_bright=False,
                half_size=False,
            )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            bgr = cv2.resize(
                bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA,
            )
        return np.ascontiguousarray(bgr)
    except Exception as e:
        raise RuntimeError(f"RAW 解码失败 ({path.name}): {e}") from e


def read_bgr(path: str | Path, *, max_side: int = 8192) -> np.ndarray | None:
    """读取为 OpenCV BGR；RAW 经 rawpy 解码。"""
    p = Path(path)
    if not p.is_file():
        return None
    if is_raw(p):
        return _read_raw_bgr(p, max_side=max_side)
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        bgr = cv2.resize(
            bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA,
        )
    return bgr


def is_valid_bgr(bgr: np.ndarray | None, *, min_side: int = 2) -> bool:
    """BGR 图像可用于 OpenCV 处理（非空且尺寸足够）。"""
    if bgr is None or not isinstance(bgr, np.ndarray):
        return False
    if bgr.size == 0 or bgr.ndim < 2:
        return False
    h, w = bgr.shape[:2]
    return h >= min_side and w >= min_side


def ensure_uint8_bgr(bgr: np.ndarray) -> np.ndarray:
    """统一为 contiguous uint8 BGR（OpenCV / imencode 安全）。"""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
    elif bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"不支持的图像 shape: {getattr(bgr, 'shape', None)}")
    if bgr.dtype == np.uint8:
        return np.ascontiguousarray(bgr)
    arr = np.asarray(bgr, dtype=np.float64)
    if np.nanmax(arr) <= 1.0 + 1e-6:
        arr = arr * 255.0
    return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))


def is_blank_bgr(bgr: np.ndarray | None, *, std_threshold: float = 1.5) -> bool:
    """近乎单色（全黑/全白/空）视为无效输出。"""
    if not is_valid_bgr(bgr):
        return True
    if float(np.std(bgr)) < std_threshold:
        return True
    return False


def require_valid_bgr(bgr: np.ndarray | None, *, label: str = "图片") -> np.ndarray:
    if not is_valid_bgr(bgr):
        raise ValueError(f"{label}无效或尺寸过小，请重新上传")
    return bgr


def open_pil(path: str | Path) -> Image.Image:
    """PIL RGB 图像（模型推理用）。"""
    p = Path(path)
    if is_raw(p):
        bgr = read_bgr(p)
        if bgr is None:
            raise RuntimeError(f"无法读取 RAW: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    return Image.open(p).convert("RGB")


def read_thumbnail_pil(path: str | Path) -> Image.Image | None:
    """从 RAW 嵌入缩略图读取（用于快速 EXIF / 预览）。"""
    p = Path(path)
    if not is_raw(p):
        return None
    try:
        import rawpy
        with rawpy.imread(str(p)) as raw:
            thumb = raw.extract_thumb()
        if thumb.format == rawpy.ThumbFormat.JPEG:
            return Image.open(BytesIO(thumb.data))
        if thumb.format == rawpy.ThumbFormat.BITMAP:
            arr = np.frombuffer(thumb.data, dtype=np.uint8)
            # BITMAP thumb: 通常 RGB 或 BGR 裸数据，尺寸见 raw.sizes
            return None
    except Exception:
        return None
    return None
