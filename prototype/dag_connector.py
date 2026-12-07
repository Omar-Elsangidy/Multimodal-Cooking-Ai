"""Connects YOLO object detections directly to the CaptainCook4D DAG Recipe Engine.

Uses a sliding recency window, ingredient-first confidence gating, and stove/prep
context so fleeting background detections don't lock onto unrelated recipes.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Set, Tuple

from prototype.kitchen_classes import map_yolo_labels_to_dag

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def _resolve_cc4d_root() -> Path:
    """Locate Anas's captaincook4d_project folder inside or next to the workspace."""
    for candidate in (
        WORKSPACE_ROOT / "captaincook4d_project",
        WORKSPACE_ROOT.parent / "captaincook4d_project",
    ):
        if (candidate / "src").exists():
            return candidate
    raise FileNotFoundError(
        f"captaincook4d_project/src not found at {WORKSPACE_ROOT / 'captaincook4d_project'} "
        f"or {WORKSPACE_ROOT.parent / 'captaincook4d_project'}."
    )


def _load_cc4d_classes() -> Tuple[Path, Any, Any]:
    """Dynamically load CaptainCookDAGLoader and CaptainCookRecipeEngine from captaincook4d_project."""
    cc4d_root = _resolve_cc4d_root()
    cc4d_src = str(cc4d_root / "src")
    if cc4d_src not in sys.path:
        sys.path.insert(0, cc4d_src)
    dag_loader_mod = importlib.import_module("dag_loader")
    recipe_engine_mod = importlib.import_module("recipe_engine")
    return cc4d_root, dag_loader_mod.CaptainCookDAGLoader, recipe_engine_mod.CaptainCookRecipeEngine

INGREDIENT_TERMS: Set[str] = {
    "egg", "tomato", "onion", "garlic", "carrot", "potato", "pepper", "cheese", "mozzarella",
    "bread", "meat", "meatball", "sausage", "bacon", "tofu", "tuna", "avocado", "banana",
    "zucchini", "zoodles", "cucumber", "broccoli", "mushroom", "lettuce", "corn", "noodles",
    "pasta", "coffee", "chocolate", "milk", "butter",
}
VESSEL_TERMS: Set[str] = {"pan", "skillet", "pot", "blender", "kettle", "microwave"}
HERO_TERMS: Set[str] = INGREDIENT_TERMS | VESSEL_TERMS
TOOL_TERMS: Set[str] = {"knife", "cutting board", "spatula", "whisk", "stove", "peeler", "grater"}
TABLEWARE_TERMS: Set[str] = {"cup", "mug", "bowl", "plate", "spoon", "fork", "jar", "ramekin"}

STOVE_KEYWORDS = ("heat ", "saute", "fry", "boil", "pan", "skillet", "pot", "medium heat", "simmer")
CHOP_KEYWORDS = ("cut", "chop", "slice", "dice", "mince", "peel", "spiralize")


def _term_weight(term: str) -> float:
    if term in HERO_TERMS:
        return 3.0
    if term in TOOL_TERMS:
        return 1.5
    if term in TABLEWARE_TERMS:
        return 0.35
    return 1.0


def _enrich_recipe_objects(recipes: Dict[str, Any]) -> None:
    """Supplement CaptainCook4D's extracted objects with keywords missed by KITCHEN_VOCAB."""
    extra_vocab = ("zucchini", "carrot", "meat", "pot", "stove")
    for dag in recipes.values():
        step_text = " ".join(
            desc for sid, desc in dag.steps.items() if sid not in (dag.start_id, dag.end_id)
        ).lower()
        for word in extra_vocab:
            if re.search(rf"\b{word}s?\b", step_text):
                dag.expected_objects.add(word)
        if any(kw in step_text for kw in STOVE_KEYWORDS):
            dag.expected_objects.add("stove")
        if any(kw in step_text for kw in CHOP_KEYWORDS):
            dag.expected_objects.update({"knife", "cutting board"})


@dataclass
class DagMatchState:
    """Recipe-identification snapshot produced from recent YOLO detections."""

    selected_recipe_id: str
    selected_recipe_name: str
    confidence: float
    is_confident: bool
    locked: bool
    top_k_candidates: List[Tuple[str, str, float]]
    observed_yolo_labels: List[str]
    matched_recipe_objects: List[str]
    missing_recipe_objects: List[str]
    next_steps: List[Tuple[int, str]]
    total_steps: int


class YoloDagConnector:
    """Bridges live YOLO detections to CaptainCook4D recipe selection & DAG state."""

    MIN_DISPLAY_CONFIDENCE = 0.35
    STRONG_SINGLE_ING_HITS = 6

    def __init__(
        self,
        min_confirm_frames: int = 3,
        min_yolo_conf: float = 0.35,
        min_ingredient_conf: float = 0.45,
        window_size: int = 60,
        auto_lock_confidence: float = 0.55,
        auto_lock_streak: int = 10,
        forced_recipe_id: Optional[str] = None,
        dag_api_url: Optional[str] = None,
    ) -> None:
        cc4d_root, dag_loader_cls, recipe_engine_cls = _load_cc4d_classes()
        annot_root = cc4d_root / "annotations-main"
        self.recipes: Dict[str, Any] = dag_loader_cls.load_all(
            annot_root / "task_graphs",
            annot_root / "annotation_json" / "complete_step_annotations.json",
        )
        _enrich_recipe_objects(self.recipes)
        self.engine = recipe_engine_cls(self.recipes, obj_weight=1.0)

        self.min_confirm_frames = max(1, min_confirm_frames)
        self.min_yolo_conf = min_yolo_conf
        self.min_ingredient_conf = min_ingredient_conf
        self.window_size = max(5, window_size)
        self.auto_lock_confidence = auto_lock_confidence
        self.auto_lock_streak = auto_lock_streak
        self.dag_api_url = dag_api_url.rstrip("/") if dag_api_url else None

        # Sliding window keeps recipe matching focused on what is on the counter NOW
        self._window: Deque[Dict[str, float]] = deque(maxlen=self.window_size)
        self._top_streak_id: Optional[str] = None
        self._top_streak_count: int = 0
        self._manual_recipe_id: Optional[str] = None
        self._synced_api_recipe: Optional[str] = None

        if forced_recipe_id:
            self.set_recipe(forced_recipe_id)

    def reset(self) -> None:
        """Reset recent detection window, recipe lock, and candidate scores."""
        self.engine.reset()
        self._window.clear()
        self._top_streak_id = None
        self._top_streak_count = 0
        self._synced_api_recipe = None
        if self._manual_recipe_id:
            self.engine._locked_recipe_id = self._manual_recipe_id

    def set_recipe(self, recipe_id: Optional[str]) -> None:
        """Manually pin a recipe ID, or pass None/empty string to return to auto-detect."""
        rid = recipe_id.strip() if recipe_id else None
        if rid and rid not in self.recipes:
            raise KeyError(f"Unknown recipe_id {rid!r}. Valid keys: {sorted(self.recipes)}")
        self._manual_recipe_id = rid
        self.engine._locked_recipe_id = rid
        if rid:
            self._sync_http_session(rid)

    def _sync_http_session(self, recipe_id: str) -> None:
        """If `--dag-url` is configured, initialize the session on Anas's FastAPI server."""
        if not self.dag_api_url or self._synced_api_recipe == recipe_id:
            return
        try:
            req = urllib.request.Request(
                f"{self.dag_api_url}/session/start",
                data=json.dumps({"recipe_id": recipe_id}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.5):
                self._synced_api_recipe = recipe_id
        except (urllib.error.URLError, TimeoutError):
            pass

    def _recent_stats(self) -> Tuple[Counter, Dict[str, float]]:
        """Aggregate hit counts and peak recent confidence from the sliding window."""
        hits: Counter = Counter()
        peak_conf: Dict[str, float] = {}
        for frame_map in self._window:
            for lbl, conf in frame_map.items():
                hits[lbl] += 1
                if conf > peak_conf.get(lbl, 0.0):
                    peak_conf[lbl] = conf
        return hits, peak_conf

    def _score_recipes_weighted(
        self,
        confirmed_weights: Dict[str, float],
        recent_hits: Counter,
        peak_conf: Dict[str, float],
    ) -> List[Tuple[str, float, int, int]]:
        """Rank recipes using 1 score per YOLO label, returning (rid, score, ing_matches, max_ing_hits)."""
        stove_active = any(recent_hits.get(lbl, 0) >= self.min_confirm_frames for lbl in ("pan", "pot", "hob"))
        chop_active = (
            recent_hits.get("knife", 0) >= self.min_confirm_frames
            and recent_hits.get("cutting_board", 0) >= self.min_confirm_frames
        )

        obs_w = 0.0
        label_mapped: List[Tuple[str, Set[str], float]] = []
        for lbl, freq_w in confirmed_weights.items():
            terms = map_yolo_labels_to_dag([lbl])
            if not terms:
                continue
            max_tw = max(_term_weight(t) for t in terms)
            obs_w += max_tw * freq_w
            label_mapped.append((lbl, terms, freq_w))

        ranking: List[Tuple[str, float, int, int]] = []
        for rid, dag in self.recipes.items():
            expected = dag.expected_objects
            if not expected or not label_mapped:
                ranking.append((rid, 0.0, 0, 0))
                continue

            total_w = sum(_term_weight(t) for t in expected)
            matched_w = 0.0
            ing_matches = 0
            max_ing_hits = 0

            for lbl, terms, freq_w in label_mapped:
                overlap = terms & expected
                if not overlap:
                    continue
                is_ing = bool(overlap & INGREDIENT_TERMS)
                if is_ing and peak_conf.get(lbl, 1.0) < self.min_ingredient_conf:
                    continue
                best_tw = max(_term_weight(t) for t in overlap)
                matched_w += best_tw * freq_w
                if is_ing:
                    ing_matches += 1
                    max_ing_hits = max(max_ing_hits, recent_hits.get(lbl, 0))

            obs_precision = matched_w / max(1e-6, obs_w)
            recipe_recall = matched_w / max(1e-6, total_w)
            score = 0.65 * obs_precision + 0.35 * min(1.0, recipe_recall)

            # Dampen generic tool-only matches when no real recipe ingredient matched
            if ing_matches == 0:
                score *= 0.50
            elif ing_matches == 1 and max_ing_hits < self.STRONG_SINGLE_ING_HITS:
                score *= 0.72

            if stove_active and not ({"pan", "skillet", "pot", "stove"} & expected):
                score *= 0.25
            if chop_active and not ({"knife", "cutting board"} & expected):
                score *= 0.45

            ranking.append((rid, round(min(1.0, score), 4), ing_matches, max_ing_hits))

        ranking.sort(key=lambda x: x[1], reverse=True)
        return ranking

    def update(self, frame_input: Iterable[str] | Iterable[object], top_k: int = 3) -> DagMatchState:
        """Ingest one frame's labels or `Detection` objects, rank recipes, and return state."""
        frame_map: Dict[str, float] = {}
        for item in frame_input:
            if hasattr(item, "label") and hasattr(item, "conf"):
                conf = float(item.conf)
                if conf < self.min_yolo_conf:
                    continue
                lbl = str(item.label).lower().strip()
            else:
                conf = 1.0
                lbl = str(item).lower().strip()
            if lbl and conf > frame_map.get(lbl, 0.0):
                frame_map[lbl] = conf

        self._window.append(frame_map)
        recent_hits, peak_conf = self._recent_stats()

        confirmed_labels: Set[str] = set()
        confirmed_weights: Dict[str, float] = {}
        dag_terms: Set[str] = set()
        for lbl, count in recent_hits.items():
            if count >= self.min_confirm_frames:
                confirmed_labels.add(lbl)
                confirmed_weights[lbl] = min(1.0, count / float(self.min_confirm_frames + 3))
                dag_terms.update(map_yolo_labels_to_dag([lbl]))

        self.engine.update(yolo_objects=dag_terms, top_k=top_k)

        ranking = self._score_recipes_weighted(confirmed_weights, recent_hits, peak_conf)
        best_rid, best_score, best_ing_matches, best_ing_hits = ranking[0]

        strong_ingredient = (best_ing_matches >= 2) or (
            best_ing_matches >= 1 and best_ing_hits >= self.STRONG_SINGLE_ING_HITS
        )
        is_confident = (
            self.engine._locked_recipe_id is not None
            or (best_score >= self.MIN_DISPLAY_CONFIDENCE and strong_ingredient)
        )

        # Auto-lock only on strong repeated ingredient evidence
        if self.engine._locked_recipe_id is None and confirmed_labels and strong_ingredient:
            if best_rid == self._top_streak_id and best_score >= self.auto_lock_confidence:
                self._top_streak_count += 1
            else:
                self._top_streak_id = best_rid
                self._top_streak_count = 1 if best_score >= self.auto_lock_confidence else 0

            if self._top_streak_count >= self.auto_lock_streak:
                self.engine._locked_recipe_id = best_rid
                self._sync_http_session(best_rid)
                is_confident = True

        active_rid = self.engine._locked_recipe_id or best_rid
        active_dag = self.recipes[active_rid]
        matched = sorted(dag_terms & active_dag.expected_objects)
        missing = sorted(active_dag.expected_objects - dag_terms)

        top_candidates = [
            (cand_id, self.recipes[cand_id].recipe_name, round(float(score), 3))
            for cand_id, score, _, _ in ranking[:top_k]
        ]
        next_steps = [(sid, desc) for sid, desc in active_dag.get_ready_steps()]
        total_steps = max(0, len(active_dag.steps) - 2)

        return DagMatchState(
            selected_recipe_id=active_rid,
            selected_recipe_name=active_dag.recipe_name,
            confidence=round(best_score, 3),
            is_confident=is_confident,
            locked=self.engine._locked_recipe_id is not None,
            top_k_candidates=top_candidates,
            observed_yolo_labels=sorted(confirmed_labels),
            matched_recipe_objects=matched,
            missing_recipe_objects=missing,
            next_steps=next_steps,
            total_steps=total_steps,
        )
