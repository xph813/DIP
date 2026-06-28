"""全局主题与中文字体。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent
STYLES_DIR = ROOT / "styles"

CJK_FONT_FAMILY = "Noto Sans CJK SC"

_FONT_CANDIDATES = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "Microsoft YaHei",
    "PingFang SC",
    "SimHei",
]

_FONT_FILES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]

_mpl_font_path: str | None = None
_mpl_font_ready = False


def matplotlib_cjk_font_path() -> str | None:
    """返回可用于 matplotlib FontProperties(fname=...) 的 CJK 字体路径。"""
    global _mpl_font_path
    if _mpl_font_path:
        return _mpl_font_path
    for path in _FONT_FILES:
        if Path(path).is_file():
            _mpl_font_path = path
            return path
    return None


def setup_matplotlib_cjk() -> str:
    """配置 matplotlib 中文字体（不依赖 QApplication）。"""
    global _mpl_font_ready
    if _mpl_font_ready:
        return CJK_FONT_FAMILY

    import matplotlib
    from matplotlib import font_manager

    path = matplotlib_cjk_font_path()
    if path:
        try:
            font_manager.fontManager.addfont(path)
        except Exception:
            pass
        # TTC 在 matplotlib 中常注册为 JP 族名，但覆盖全部 CJK 汉字
        matplotlib.rcParams["font.sans-serif"] = [
            "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans", "sans-serif",
        ]
    else:
        available = {f.name for f in font_manager.fontManager.ttflist}
        for name in _FONT_CANDIDATES:
            if name in available:
                matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
                break

    matplotlib.rcParams["axes.unicode_minus"] = False
    _mpl_font_ready = True
    return CJK_FONT_FAMILY


def get_matplotlib_fontproperties():
    """雷达图轴标签用 FontProperties（避免 TTC 族名匹配失败）。"""
    from matplotlib import rcParams
    from matplotlib.font_manager import FontProperties
    path = matplotlib_cjk_font_path()
    if path:
        return FontProperties(fname=path)
    setup_matplotlib_cjk()
    return FontProperties(family=rcParams["font.sans-serif"][0])


def _resolve_qt_cjk_font() -> str:
    for path in _FONT_FILES:
        if Path(path).is_file():
            fid = QFontDatabase.addApplicationFont(path)
            if fid >= 0:
                families = QFontDatabase.applicationFontFamilies(fid)
                for fam in families:
                    if "SC" in fam or "CJK" in fam:
                        return fam
                if families:
                    return families[0]
    for name in _FONT_CANDIDATES:
        if QFontDatabase.hasFamily(name):
            return name
    return QApplication.font().family()


def apply_theme(app: QApplication) -> str:
    """应用深色主题 + 全局中文字体。"""
    family = _resolve_qt_cjk_font()
    font = QFont(family, 10)
    font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    app.setFont(font)

    qss_path = STYLES_DIR / "coach.qss"
    if qss_path.is_file():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

    setup_matplotlib_cjk()
    return family
