"""FAISS 相似图检索：同场景 + 跨场景灵感 + 构图加权 + MMR。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


class FaissRetriever:
    def __init__(self, index_path: str | Path, meta_path: str | Path):
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self._index = None
        self._paths: list[str] = []
        self._scores: list[float] = []
        self._scene_labels: list[str] = []
        self._scene_zh: list[str] = []
        self._composition_tags: list[list[str]] = []
        self._hub_paths: set[str] = set()

    def _ensure(self) -> bool:
        if self._index is not None:
            return True
        if not self.index_path.is_file() or not self.meta_path.is_file():
            return False
        import faiss
        self._index = faiss.read_index(str(self.index_path))
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self._paths = meta.get("paths", [])
        self._scores = meta.get("scores", [])
        n = len(self._paths)
        self._scene_labels = meta.get("scene_labels", ["indoor"] * n)
        self._scene_zh = meta.get("scene_zh", self._scene_labels)
        self._composition_tags = meta.get("composition_tags", [[] for _ in range(n)])
        self._hub_paths = self._detect_hubs()
        return True

    def _detect_hubs(self, top_n: int = 5) -> set[str]:
        if not self._paths:
            return set()
        cnt = Counter(self._paths)
        return {p for p, _ in cnt.most_common(top_n) if cnt[p] > 1}

    @property
    def ready(self) -> bool:
        return self.index_path.is_file() and self.meta_path.is_file()

    def _build_candidates(
        self,
        feat: np.ndarray,
        *,
        exclude_paths: set[str] | None = None,
        exclude_path: str = "",
        scene_label: str | None = None,
        composition_rules: list[str] | None = None,
        pool: int = 120,
    ) -> tuple[list[dict], list[np.ndarray]]:
        if not self._ensure():
            return [], []
        q = feat.astype(np.float32).reshape(1, -1)
        import faiss
        faiss.normalize_L2(q)

        fetch = min(max(20, pool), self._index.ntotal)
        dists, idxs = self._index.search(q, fetch)
        exclude: set[str] = set(exclude_paths or [])
        if exclude_path:
            exclude.add(str(Path(exclude_path).resolve()))
        rules = set(composition_rules or [])
        want_rot = "RoT" not in rules  # 用户缺三分 → 优先推 RoT 参考

        cands: list[dict] = []
        cands_feat: list[np.ndarray] = []
        for dist, idx in zip(dists[0], idxs[0]):
            if idx < 0 or idx >= len(self._paths):
                continue
            p = self._paths[idx]
            rp = str(Path(p).resolve())
            if rp in exclude:
                continue
            sl = self._scene_labels[idx] if idx < len(self._scene_labels) else "indoor"
            szh = self._scene_zh[idx] if idx < len(self._scene_zh) else sl
            tags = self._composition_tags[idx] if idx < len(self._composition_tags) else []
            hub_pen = 0.12 if p in self._hub_paths else 0.0
            scene_bonus = 0.08 if scene_label and sl == scene_label else 0.0
            comp_bonus = 0.0
            if rules and tags:
                overlap = len(rules & set(tags))
                comp_bonus = 0.04 * overlap
            elif want_rot and "RoT" in tags:
                comp_bonus = 0.06
            adj_dist = float(dist) + scene_bonus + comp_bonus - hub_pen
            cands.append({
                "path": p,
                "idx": int(idx),
                "score": float(self._scores[idx]) if idx < len(self._scores) else 0.0,
                "distance": adj_dist,
                "raw_distance": float(dist),
                "scene_label": sl,
                "scene_zh": szh,
                "composition_tags": tags,
                "same_scene": bool(scene_label and sl == scene_label),
                "ref_type": "same_scene",
            })
            cands_feat.append(self._index.reconstruct(int(idx)))
        return cands, cands_feat

    @staticmethod
    def _mmr_select(cands: list[dict], cands_feat: list[np.ndarray], k: int) -> list[dict]:
        if k <= 0 or not cands:
            return []
        selected: list[dict] = []
        sel_feats: list[np.ndarray] = []
        remaining = list(range(len(cands)))
        while len(selected) < k and remaining:
            best_i, best_val = -1, -1e9
            for i in remaining:
                mmr = 0.65 * cands[i]["distance"]
                if sel_feats:
                    div_pen = max(float(np.dot(cands_feat[i], sf)) for sf in sel_feats)
                    mmr -= 0.35 * div_pen
                if mmr > best_val:
                    best_val, best_i = mmr, i
            selected.append(cands[best_i])
            sel_feats.append(cands_feat[best_i])
            remaining.remove(best_i)
        return selected

    def search(
        self,
        feat: np.ndarray,
        k: int = 3,
        exclude_path: str = "",
        *,
        scene_label: str | None = None,
        composition_rules: list[str] | None = None,
        exclude_paths: set[str] | None = None,
        pool: int = 80,
        diverse: bool = True,
    ) -> list[dict]:
        cands, cands_feat = self._build_candidates(
            feat, exclude_path=exclude_path, exclude_paths=exclude_paths,
            scene_label=scene_label, composition_rules=composition_rules, pool=pool,
        )
        if not cands:
            return []
        if scene_label:
            same = [c for c in cands if c["same_scene"]]
            other = [c for c in cands if not c["same_scene"]]
            cands = same + other
            cands_feat = [self._index.reconstruct(c["idx"]) for c in cands]
        if not diverse or k <= 1:
            out = cands[:k]
        else:
            out = self._mmr_select(cands, cands_feat, k)
        return [{k_: val for k_, val in c.items() if k_ != "idx"} for c in out]

    def search_mixed(
        self,
        feat: np.ndarray,
        *,
        same_k: int = 3,
        inspire_k: int = 2,
        exclude_path: str = "",
        exclude_paths: set[str] | None = None,
        scene_label: str | None = None,
        composition_rules: list[str] | None = None,
        pool: int = 120,
    ) -> list[dict]:
        """同场景 same_k + 跨场景灵感 inspire_k。"""
        cands, cands_feat = self._build_candidates(
            feat, exclude_path=exclude_path, exclude_paths=exclude_paths,
            scene_label=scene_label, composition_rules=composition_rules, pool=pool,
        )
        if not cands:
            return []

        same_pool = [c for c in cands if c["same_scene"]]
        cross_pool = [c for c in cands if not c["same_scene"]]
        same_feats = [self._index.reconstruct(c["idx"]) for c in same_pool]
        cross_feats = [self._index.reconstruct(c["idx"]) for c in cross_pool]

        selected = self._mmr_select(same_pool, same_feats, same_k)
        used_paths = {c["path"] for c in selected}
        cross_filtered = [c for c in cross_pool if c["path"] not in used_paths]
        cross_filtered_feats = [cross_feats[cross_pool.index(c)] for c in cross_filtered]
        inspire = self._mmr_select(cross_filtered, cross_filtered_feats, inspire_k)
        for c in selected:
            c["ref_type"] = "same_scene"
        for c in inspire:
            c["ref_type"] = "inspire"
        return [{k_: val for k_, val in c.items() if k_ != "idx"} for c in selected + inspire]

    def search_from_paths(
        self,
        primary: tuple[str, str],
        secondary: tuple[str, str] | None,
        feat: np.ndarray,
        **kwargs,
    ) -> list[dict]:
        """主索引 + 可选用户自建索引合并。"""
        refs = FaissRetriever(*primary).search_mixed(feat, **kwargs)
        if not secondary or not Path(secondary[0]).is_file():
            return refs
        user = FaissRetriever(*secondary)
        if not user.ready:
            return refs
        user_refs = user.search_mixed(feat, same_k=1, inspire_k=1, **kwargs)
        for r in user_refs:
            r["ref_type"] = "user_" + r.get("ref_type", "inspire")
            r["scene_zh"] = r.get("scene_zh", "我的参考")
        merged = refs + user_refs
        seen: set[str] = set()
        out: list[dict] = []
        for r in merged:
            if r["path"] in seen:
                continue
            seen.add(r["path"])
            out.append(r)
        return out[: kwargs.get("same_k", 3) + kwargs.get("inspire_k", 2) + 2]
