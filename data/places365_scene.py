"""Places365 → 摄影场景粗分类（8 类）。"""
from __future__ import annotations

from pathlib import Path

SCENE_LABELS = (
    "landscape",      # 风光
    "portrait",       # 人像/人物
    "night",          # 夜景
    "street",         # 街景
    "food",           # 美食
    "architecture",   # 建筑
    "nature",         # 自然/植物
    "indoor",         # 室内/其他
)

SCENE_ZH = {
    "landscape": "风光",
    "portrait": "人像",
    "night": "夜景",
    "street": "街景",
    "food": "美食",
    "architecture": "建筑",
    "nature": "自然",
    "indoor": "室内",
}


def _load_index_to_name(categories_file: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    with open(categories_file, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                mapping[int(parts[-1])] = parts[0].strip("/")
    return mapping


def coarse_scene_from_name(name: str) -> int:
    n = name.lower().replace("_", " ")
    if any(k in n for k in (
        "restaurant", "food", "kitchen", "dining", "bakery", "cafe", "coffee",
        "bar", "pub", "fastfood", "buffet", "food_court",
    )):
        return SCENE_LABELS.index("food")
    if any(k in n for k in ("night", "dark", "moon", "firework")):
        return SCENE_LABELS.index("night")
    if any(k in n for k in (
        "street", "road", "highway", "crosswalk", "downtown", "alley",
        "bridge", "parking", "gas_station", "market/outdoor",
    )):
        return SCENE_LABELS.index("street")
    if any(k in n for k in (
        "building", "architecture", "church", "mosque", "palace", "tower",
        "skyscraper", "house", "apartment", "hotel", "museum", "library",
        "castle", "temple", "arch", "facade",
    )):
        return SCENE_LABELS.index("architecture")
    if any(k in n for k in (
        "person", "portrait", "face", "crowd", "parade", "wedding",
        "locker", "dressing", "runway",
    )):
        return SCENE_LABELS.index("portrait")
    if any(k in n for k in (
        "mountain", "valley", "cliff", "beach", "coast", "lake", "river",
        "waterfall", "desert", "field", "plain", "canyon", "volcano",
        "sky", "sunset", "sunrise", "ocean", "sea", "harbor", "marina",
    )):
        return SCENE_LABELS.index("landscape")
    if any(k in n for k in (
        "forest", "jungle", "tree", "flower", "garden", "park", "meadow",
        "botanical", "bamboo", "rainforest", "swamp", "marsh",
    )):
        return SCENE_LABELS.index("nature")
    return SCENE_LABELS.index("indoor")


def build_coarse_mapping(categories_file: Path) -> dict[int, int]:
    idx_to_name = _load_index_to_name(categories_file)
    return {i: coarse_scene_from_name(n) for i, n in idx_to_name.items()}
