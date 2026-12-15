"""Stage 3.3 Wave 2 book intelligence: reranker, transfer, gallery, jobs."""

from __future__ import annotations

import math
import threading
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from typolith.proofread.book_state import BookState, _norm_tokens, reconstruct_nbest_candidates


FEATURE_NAMES = (
    "delta_opt",
    "delta_lm",
    "mean_log1p_distinct_pages",
    "confirmed_pair_bonus",
    "abs_len_ratio_diff",
    "script_purity",
    "expert_agree",
)

_BASE_WEIGHTS = np.array([1.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _nfc(value: Any) -> str:
    return unicodedata.normalize("NFC", "" if value is None else str(value))


def _script_of(ch: str) -> str:
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "other"
    if "CYRILLIC" in name:
        return "cyrillic"
    if "LATIN" in name:
        return "latin"
    if "GREEK" in name:
        return "greek"
    return "other"


def _dominant_script(text: str) -> str:
    counts: dict[str, int] = {}
    for ch in text:
        if ch.isalpha():
            s = _script_of(ch)
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def extract_candidate_features(
    cand: Mapping[str, Any],
    base_cand: Mapping[str, Any],
    state: BookState | None = None,
    *,
    exclude_pages: set[str] | None = None,
) -> np.ndarray:
    c_text = _nfc(cand.get("text", ""))
    b_text = _nfc(base_cand.get("text", ""))
    delta_opt = float(cand.get("opt_score", 0.0) or 0.0) - float(base_cand.get("opt_score", 0.0) or 0.0)
    delta_lm = float(cand.get("lm_score", 0.0) or 0.0) - float(base_cand.get("lm_score", 0.0) or 0.0)
    mean_pages = 0.0
    if state is not None:
        toks = _norm_tokens(c_text)
        if toks:
            vals: list[float] = []
            for t in toks:
                pgs = state.word_pages.get(t, set())
                if exclude_pages:
                    pgs = pgs - exclude_pages
                vals.append(math.log1p(len(pgs)) if len(pgs) >= 2 else 0.0)
            mean_pages = float(sum(vals) / len(vals))
    pair_bonus = 0.0
    if state is not None:
        bt = _norm_tokens(b_text)
        ct = _norm_tokens(c_text)
        if len(bt) == len(ct):
            for b, c in zip(bt, ct):
                if b != c:
                    cnt = state.confirmed_pairs.get((b, c), 0)
                    if exclude_pages:
                        for ep in exclude_pages:
                            cnt -= state._page_pairs.get(ep, {}).get((b, c), 0)
                    if cnt > 0:
                        pair_bonus += math.log1p(cnt)
    len_diff = abs(len(c_text) - len(b_text)) / max(1.0, float(len(b_text)))
    dom = _dominant_script(b_text)
    alpha = [ch for ch in c_text if ch.isalpha()]
    if not alpha or not dom:
        purity = 1.0
    else:
        purity = sum(1 for ch in alpha if _script_of(ch) == dom) / float(len(alpha))
    agree = 1.0 if (cand.get("agree") or cand.get("source") in ("cascade", "consensus")) else 0.0
    return np.array(
        [delta_opt, delta_lm, mean_pages, pair_bonus, len_diff, purity, agree],
        dtype=np.float64,
    )


@dataclass
class PairwiseExample:
    page_id: str
    line_id: str
    gold_text: str
    base_text: str
    candidates: list[dict[str, Any]]


def _as_example(item: Any) -> PairwiseExample:
    if isinstance(item, PairwiseExample):
        return item
    return PairwiseExample(
        page_id=str(item.get("page_id", "")),
        line_id=str(item.get("line_id", "")),
        gold_text=_nfc(item.get("gold_text", "")),
        base_text=_nfc(item.get("base_text", "")),
        candidates=[dict(c) for c in item.get("candidates", [])],
    )


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def _base_cand_for_example(ex: PairwiseExample) -> dict[str, Any]:
    for c in ex.candidates:
        if _nfc(c.get("text", "")) == ex.base_text:
            return {
                "text": ex.base_text,
                "opt_score": float(c.get("opt_score", 0.0) or 0.0),
                "lm_score": float(c.get("lm_score", 0.0) or 0.0),
            }
    return {"text": ex.base_text, "opt_score": 0.0, "lm_score": 0.0}


class PairwiseBeamReranker:
    def __init__(self, l2: float = 1.0) -> None:
        self.weights = _BASE_WEIGHTS.copy()
        self.l2 = float(l2)

    def score_candidate(self, features: np.ndarray) -> float:
        return float(np.dot(self.weights, features))

    def _build_pairs(
        self,
        examples: Sequence[Any],
        state: BookState | None,
        *,
        exclude_pages: set[str] | None = None,
    ) -> np.ndarray:
        rows: list[np.ndarray] = []
        for raw in examples:
            ex = _as_example(raw)
            gold = None
            negatives: list[Mapping[str, Any]] = []
            for c in ex.candidates:
                if _nfc(c.get("text", "")) == ex.gold_text:
                    gold = c
                else:
                    negatives.append(c)
            if gold is None and len(ex.candidates) >= 2:
                scored = [
                    (_levenshtein(_nfc(c.get("text", "")), ex.gold_text), c)
                    for c in ex.candidates
                ]
                min_ed = min(ed for ed, _ in scored)
                best_cs = [c for ed, c in scored if ed == min_ed]
                negatives = [c for ed, c in scored if ed > min_ed]
                if negatives:
                    gold = best_cs[0]
            if gold is None or not negatives:
                continue
            base = _base_cand_for_example(ex)
            gold_feat = extract_candidate_features(gold, base, state, exclude_pages=exclude_pages)
            for neg in negatives:
                if neg is gold:
                    continue
                neg_feat = extract_candidate_features(neg, base, state, exclude_pages=exclude_pages)
                rows.append(gold_feat - neg_feat)
        if not rows:
            return np.zeros((0, 7), dtype=np.float64)
        return np.vstack(rows)

    def fit(
        self,
        examples: Sequence[Any],
        state: BookState | None = None,
        *,
        l2: float = 1.0,
        max_iter: int = 120,
        exclude_pages: set[str] | None = None,
    ) -> dict[str, Any]:
        self.l2 = float(l2)
        diffs = self._build_pairs(examples, state, exclude_pages=exclude_pages)
        n = int(diffs.shape[0])
        if n == 0:
            self.weights = np.zeros(7, dtype=np.float64)
            return {"n_pairs": 0, "loss": 0.0, "weights": self.weights.tolist()}
        w = np.zeros(7, dtype=np.float64)
        reg = float(l2)
        for _ in range(max_iter):
            margins = diffs @ w
            probs = 1.0 / (1.0 + np.exp(np.clip(margins, -40.0, 40.0)))
            grad = -(diffs.T @ probs) / n + reg * w
            weights = probs * (1.0 - probs)
            hess = (diffs.T @ (diffs * weights[:, None])) / n + reg * np.eye(7)
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = grad
            # Damped step.
            loss_now = float(np.mean(np.log1p(np.exp(np.clip(-margins, -40.0, 40.0)))) + 0.5 * reg * np.dot(w, w))
            improved = False
            alpha = 1.0
            for _k in range(8):
                w_new = w - alpha * step
                m_new = diffs @ w_new
                loss_new = float(np.mean(np.log1p(np.exp(np.clip(-m_new, -40.0, 40.0)))) + 0.5 * reg * np.dot(w_new, w_new))
                if loss_new <= loss_now:
                    w = w_new
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break
            if float(np.linalg.norm(alpha * step)) < 1e-7:
                break
        self.weights = w
        final_margins = diffs @ w
        loss = float(np.mean(np.log1p(np.exp(np.clip(-final_margins, -40.0, 40.0)))) + 0.5 * reg * np.dot(w, w))
        return {"n_pairs": n, "loss": loss, "weights": w.tolist()}

    def predict_best(
        self,
        candidates: Sequence[Mapping[str, Any]],
        base_cand: Mapping[str, Any],
        state: BookState | None = None,
    ) -> dict[str, Any]:
        best: Mapping[str, Any] | None = None
        best_score = -float("inf")
        for c in candidates:
            feat = extract_candidate_features(c, base_cand, state)
            score = self.score_candidate(feat)
            if score > best_score:
                best_score = score
                best = c
        if best is None:
            return dict(base_cand)
        out = dict(best)
        out["rerank_score"] = float(best_score)
        return out


def _eval_ranking_counts(
    examples: Sequence[PairwiseExample],
    weights: np.ndarray,
    state: BookState | None,
    *,
    exclude_pages: set[str] | None = None,
) -> tuple[int, int, int, int]:
    if not examples:
        return 0, 0, 0, 0
    top1_hits = 0
    total_edits = 0
    total_chars = 0
    for ex in examples:
        if not ex.candidates:
            continue
        base = _base_cand_for_example(ex)
        best_c = None
        best_s = -float("inf")
        for c in ex.candidates:
            f = extract_candidate_features(c, base, state, exclude_pages=exclude_pages)
            s = float(np.dot(weights, f))
            if s > best_s:
                best_s = s
                best_c = c
        pred = _nfc((best_c or {}).get("text", ""))
        if pred == ex.gold_text:
            top1_hits += 1
        total_edits += _levenshtein(pred, ex.gold_text)
        total_chars += max(1, len(ex.gold_text))
    return top1_hits, len(examples), total_edits, max(1, total_chars)


def _eval_ranking(
    examples: Sequence[PairwiseExample],
    weights: np.ndarray,
    state: BookState | None,
) -> tuple[float, float]:
    hits, n, edits, chars = _eval_ranking_counts(examples, weights, state)
    if n == 0:
        return 0.0, 0.0
    return hits / float(n), edits / float(max(1, chars))


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def evaluate_reranker_group_cv(
    examples: Sequence[Any],
    state: BookState | None = None,
    *,
    n_folds: int = 5,
    l2: float = 1.0,
) -> dict[str, Any]:
    exs = [_as_example(e) for e in examples]
    if len(exs) < 2:
        return {
            "accepted": False, "n_groups": 0, "n_folds": 0,
            "baseline_top1": 0.0, "reranked_top1": 0.0, "heldout_top1_gain": 0.0,
            "baseline_cer": 0.0, "reranked_cer": 0.0, "heldout_cer_delta": 0.0,
            "weights": _BASE_WEIGHTS.tolist(),
        }
    n = len(exs)
    uf = _UnionFind(n)
    page_first: dict[str, int] = {}
    text_first: dict[str, int] = {}
    for i, ex in enumerate(exs):
        if ex.page_id:
            if ex.page_id in page_first:
                uf.union(i, page_first[ex.page_id])
            else:
                page_first[ex.page_id] = i
        for key_text in (ex.gold_text, ex.base_text):
            if key_text:
                if key_text in text_first:
                    uf.union(i, text_first[key_text])
                else:
                    text_first[key_text] = i
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    cluster_list = [groups[k] for k in sorted(groups.keys())]
    if len(cluster_list) < 2:
        return {
            "accepted": False, "n_groups": len(cluster_list), "n_folds": 0,
            "baseline_top1": 0.0, "reranked_top1": 0.0, "heldout_top1_gain": 0.0,
            "baseline_cer": 0.0, "reranked_cer": 0.0, "heldout_cer_delta": 0.0,
            "weights": _BASE_WEIGHTS.tolist(),
        }
    k = max(2, min(int(n_folds), len(cluster_list)))
    fold_map: dict[int, int] = {}
    for idx, cluster in enumerate(cluster_list):
        fold_map[idx] = idx % k
    baseline_hits = 0
    reranked_hits = 0
    base_edits = 0
    reranked_edits = 0
    total_chars = 0
    total_lines = 0
    for fold in range(k):
        train: list[PairwiseExample] = []
        test: list[PairwiseExample] = []
        for idx, cluster in enumerate(cluster_list):
            target = test if fold_map[idx] == fold else train
            for i in cluster:
                target.append(exs[i])
        if not test:
            continue
        test_pages = {ex.page_id for ex in test if ex.page_id}
        reranker = PairwiseBeamReranker(l2=l2)
        reranker.fit(train, state, l2=l2, exclude_pages=test_pages)
        b_hits, b_lines, b_edits, b_chars = _eval_ranking_counts(
            test, _BASE_WEIGHTS, state, exclude_pages=test_pages
        )
        r_hits, r_lines, r_edits, r_chars = _eval_ranking_counts(
            test, reranker.weights, state, exclude_pages=test_pages
        )
        baseline_hits += b_hits
        reranked_hits += r_hits
        base_edits += b_edits
        reranked_edits += r_edits
        total_chars += b_chars
        total_lines += b_lines
    baseline_top1 = baseline_hits / float(max(1, total_lines))
    reranked_top1 = reranked_hits / float(max(1, total_lines))
    baseline_cer = base_edits / float(max(1, total_chars))
    reranked_cer = reranked_edits / float(max(1, total_chars))
    top1_gain = reranked_top1 - baseline_top1
    cer_delta = reranked_cer - baseline_cer
    accepted = (cer_delta < -1e-6) or (top1_gain > 0 and cer_delta <= 1e-6)
    weights = _BASE_WEIGHTS.tolist()
    if accepted:
        final = PairwiseBeamReranker(l2=l2)
        final.fit(exs, state, l2=l2)
        weights = final.weights.tolist()
    return {
        "accepted": bool(accepted),
        "n_groups": int(len(cluster_list)),
        "n_folds": int(k),
        "baseline_top1": float(baseline_top1),
        "reranked_top1": float(reranked_top1),
        "heldout_top1_gain": float(top1_gain),
        "baseline_cer": float(baseline_cer),
        "reranked_cer": float(reranked_cer),
        "heldout_cer_delta": float(cer_delta),
        "weights": [float(w) for w in weights],
    }


def build_pairwise_examples_from_state(
    state: BookState,
    *,
    include_gold_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Build pairwise reranking examples from confirmed or user-edited lines in BookState."""
    examples: list[dict[str, Any]] = []
    for key in sorted(state.lines.keys()):
        line = state.lines[key]
        is_confirmed = bool(
            line.locked
            or line.status in ("verified", "confirmed", "manual", "edited")
            or (line.base_text and line.text != line.base_text)
        )
        if not is_confirmed or not line.text.strip():
            continue
        base_text = line.base_text or line.text
        cands = reconstruct_nbest_candidates(
            base_text,
            line.nbest_patches,
            base_opt_score=line.opt_score,
            base_lm_score=line.lm_score,
        )
        gold_norm = _nfc(line.text)
        seen = {_nfc(c.get("text", "")) for c in cands if c.get("text")}
        if include_gold_fallback and gold_norm not in seen:
            cands.append({
                "text": gold_norm,
                "opt_score": float(line.opt_score),
                "lm_score": float(line.lm_score),
                "source": "verified",
            })
            seen.add(gold_norm)
        if len(seen) >= 2:
            examples.append({
                "page_id": line.page_id,
                "line_id": line.line_id,
                "base_text": base_text,
                "gold_text": gold_norm,
                "candidates": cands,
            })
    return examples


def _extract_rules(donor_profile: Mapping[str, Any]) -> list[tuple[str, str, float, int]]:
    raw = (
        donor_profile.get("rules")
        or donor_profile.get("word_rules")
        or donor_profile.get("confusions")
        or donor_profile.get("replacements")
        or []
    )
    rules: list[tuple[str, str, float, int]] = []
    if isinstance(raw, Mapping):
        items: list[Any] = []
        for src, dst in raw.items():
            if isinstance(dst, Mapping):
                items.append({"src": src, **dst})
            else:
                items.append({"src": src, "dst": dst, "count": 1})
    else:
        items = list(raw)
    for item in items:
        if isinstance(item, Mapping):
            src = _nfc(item.get("src", item.get("from", "")))
            dst = _nfc(item.get("dst", item.get("to", "")))
            count = int(item.get("count", 1) or 1)
            precision = item.get("precision")
            if precision is None:
                precision = min(0.95, 0.70 + 0.05 * math.log1p(max(0, count)))
            rules.append((src, dst, float(precision), count))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            src = _nfc(item[0])
            dst = _nfc(item[1])
            count = int(item[2]) if len(item) > 2 else 1
            precision = item[3] if len(item) > 3 else min(0.95, 0.70 + 0.05 * math.log1p(max(0, count)))
            rules.append((src, dst, float(precision), count))
    return [(s, d, p, c) for (s, d, p, c) in rules if s and d and s != d]


def bayesian_profile_transfer(
    donor_profile: Mapping[str, Any],
    state: BookState,
    *,
    prior_strength: float = 6.0,
    shadow_sample_size: int = 40,
    min_posterior_precision: float = 0.80,
    max_conflict_rate: float = 0.15,
) -> dict[str, Any]:
    rules = _extract_rules(donor_profile)
    sorted_lines = sorted(state.lines.values(), key=lambda s: (not s.locked, s.page_id, s.line_id))
    sample_size = min(max(int(shadow_sample_size), 1), len(sorted_lines))
    shadow = sorted_lines[:sample_size]
    confirmed_lines = [s for s in shadow if s.locked]
    confirmed_shadow = len(confirmed_lines)
    accepted_rules: list[dict[str, Any]] = []
    rejected_rules: list[dict[str, Any]] = []
    total_pos = 0
    total_neg = 0
    pair_lookup = state.confirmed_pairs
    for src, dst, p0, count in rules:
        src_l = src.lower()
        dst_l = dst.lower()
        k_pos = 0
        k_neg = 0
        for s in confirmed_lines:
            b = _norm_tokens(s.base_text)
            c = _norm_tokens(s.text)
            if len(b) == len(c):
                for bt, ct in zip(b, c):
                    if bt == src_l and ct == dst_l:
                        k_pos += 1
                    elif bt == src_l and ct == src_l:
                        k_neg += 1
                    elif bt == src_l and ct != dst_l and ct != src_l:
                        k_neg += 1
            else:
                for ct in c:
                    if ct == src_l and src_l != dst_l:
                        k_neg += 1
        # Explicit pair count provides additional positive evidence.
        if pair_lookup.get((src_l, dst_l), 0) > k_pos:
            k_pos = int(pair_lookup.get((src_l, dst_l), 0))
        alpha0 = prior_strength * p0
        beta0 = prior_strength * (1.0 - p0)
        alpha = alpha0 + k_pos
        beta = beta0 + k_neg
        mean = alpha / (alpha + beta) if (alpha + beta) > 0 else 0.0
        std = math.sqrt((alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))) if (alpha + beta) > 0 else 0.0
        lower = max(0.0, mean - 1.645 * std)
        rule_info = {
            "src": src, "dst": dst, "prior_precision": float(p0),
            "k_pos": int(k_pos), "k_neg": int(k_neg),
            "posterior_mean": float(mean), "posterior_lower": float(lower),
            "count": int(count),
        }
        total_pos += k_pos
        total_neg += k_neg
        if lower >= min_posterior_precision * 0.75 and mean >= min_posterior_precision and (k_neg == 0 or k_neg <= k_pos * 0.25):
            accepted_rules.append(rule_info)
        else:
            rejected_rules.append(rule_info)
    shadow_obs = total_pos + total_neg
    conflict_rate = total_neg / float(max(1, shadow_obs))
    if confirmed_shadow < 10 and total_neg == 0:
        status = "shadow_only"
    elif conflict_rate > max_conflict_rate or not accepted_rules:
        status = "rejected"
    else:
        status = "accepted"
    return {
        "status": status,
        "shadow_lines_checked": int(len(shadow)),
        "confirmed_shadow_lines": int(confirmed_shadow),
        "shadow_observations": int(shadow_obs),
        "conflict_rate": float(conflict_rate),
        "accepted_rules": accepted_rules,
        "rejected_rules": rejected_rules,
    }


def extract_visual_descriptor(
    image: Image.Image,
    *,
    grid_h: int = 16,
    grid_w: int = 32,
) -> np.ndarray:
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    ink = 1.0 - arr
    mask = ink > 0.15
    crop = ink
    if mask.any():
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - 1)
        y1 = min(ink.shape[0], int(ys.max()) + 2)
        x0 = max(0, int(xs.min()) - 1)
        x1 = min(ink.shape[1], int(xs.max()) + 2)
        crop = ink[y0:y1, x0:x1]
    crop_img = Image.fromarray((crop * 255.0).astype(np.uint8), mode="L")
    resized = crop_img.resize((int(grid_w), int(grid_h)), Image.Resampling.BILINEAR)
    grid = np.asarray(resized, dtype=np.float32) / 255.0
    row_profile = grid.mean(axis=1)
    col_profile = grid.mean(axis=0)
    vec = np.concatenate([grid.reshape(-1), row_profile, col_profile]).astype(np.float32)
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return vec.astype(np.float32)


class VisualPrototypeGallery:
    def __init__(self) -> None:
        self._descriptors: list[np.ndarray] = []
        self._meta: list[dict[str, Any]] = []

    def add_prototype(
        self,
        label: str,
        image: Image.Image,
        *,
        page_id: str = "",
        line_id: str = "",
        token: str = "",
        bbox: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        vec = extract_visual_descriptor(image)
        self._descriptors.append(vec)
        meta = {
            "label": str(label),
            "page_id": str(page_id),
            "line_id": str(line_id),
            "token": str(token),
            "bbox": list(bbox) if bbox is not None else None,
        }
        self._meta.append(meta)
        return dict(meta)

    def query(
        self,
        image: Image.Image,
        *,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[dict[str, Any]]:
        if not self._descriptors:
            return []
        q = extract_visual_descriptor(image)
        mat = np.vstack(self._descriptors).astype(np.float32)
        sims = mat @ q
        order = np.argsort(-sims)
        results: list[dict[str, Any]] = []
        for idx in order[: max(1, int(top_k))]:
            sim = float(sims[idx])
            if sim < min_similarity:
                continue
            meta = self._meta[int(idx)]
            results.append({
                "label": meta["label"],
                "similarity": sim,
                "page_id": meta["page_id"],
                "line_id": meta["line_id"],
                "token": meta["token"],
                "bbox": meta["bbox"],
            })
        return results

    def size(self) -> int:
        return len(self._descriptors)

    def to_summary(self) -> dict[str, Any]:
        labels: dict[str, int] = {}
        for m in self._meta:
            labels[m["label"]] = labels.get(m["label"], 0) + 1
        return {"size": self.size(), "labels": labels}


@dataclass
class JobRecord:
    job_id: str
    kind: str
    created_seq: int = 0
    status: str = "queued"
    progress: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    cancel_requested: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "progress": dict(self.progress),
            "result": self.result,
            "error": self.error,
            "cancel_requested": bool(self.cancel_requested),
        }


class BookIntelJobManager:
    def __init__(self, *, max_jobs: int = 32) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._max_jobs = max(1, int(max_jobs))
        self._seq: int = 0

    def _prune(self) -> None:
        if len(self._jobs) <= self._max_jobs:
            return
        finished = [j for j in self._jobs.values() if j.status in ("completed", "failed", "cancelled")]
        finished.sort(key=lambda j: j.created_seq)
        while len(self._jobs) > self._max_jobs and finished:
            rec = finished.pop(0)
            self._jobs.pop(rec.job_id, None)

    def submit(
        self,
        kind: str,
        fn: Callable[[threading.Event, Callable[[int, int, str], None]], Any],
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._seq += 1
            rec = JobRecord(job_id=job_id, kind=str(kind), created_seq=self._seq)
            self._jobs[job_id] = rec
            self._prune()

        def _progress(done: int, total: int, message: str = "") -> None:
            with self._lock:
                rec.progress = {"done": int(done), "total": int(total), "message": str(message)}

        def _run() -> None:
            with self._lock:
                if rec.cancel_event.is_set():
                    rec.status = "cancelled"
                    return
                rec.status = "running"
            try:
                result = fn(rec.cancel_event, _progress)
            except BaseException as exc:  # noqa: BLE001
                with self._lock:
                    rec.error = f"{type(exc).__name__}: {exc}"
                    rec.status = "failed"
                return
            with self._lock:
                if rec.cancel_event.is_set():
                    rec.status = "cancelled"
                else:
                    rec.result = result
                    rec.status = "completed"

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        return rec.to_dict()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(str(job_id))
            return rec.to_dict() if rec is not None else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            records = list(self._jobs.values())
        records.sort(key=lambda j: j.created_seq, reverse=True)
        return [r.to_dict() for r in records[: max(1, int(limit))]]

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(str(job_id))
            if rec is None:
                return None
            rec.cancel_requested = True
            rec.cancel_event.set()
            if rec.status in ("queued", "running"):
                rec.status = "cancelled"
            return rec.to_dict()
