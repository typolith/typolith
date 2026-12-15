"""Stage 3.3 Wave 2 book-level state and deterministic review helpers."""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from typolith.proofread.clusters import tokenize_words
from typolith.proofread.pass1_cache import load_pass1_cache


@dataclass(frozen=True)
class NBestPatch:
    start: int
    end: int
    replacement: str
    opt_score: float
    lm_score: float = 0.0
    source: str = "beam"


def _nfc(value: Any) -> str:
    return unicodedata.normalize("NFC", "" if value is None else str(value))


def _norm_tokens(text: str) -> list[str]:
    norm = _nfc(text)
    return [tok.lower() for tok, _s, _e in tokenize_words(norm) if tok]


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _span_against(base: str, cand: str) -> tuple[int, int, str]:
    if base == cand:
        return 0, len(base), ""
    n = min(len(base), len(cand))
    start = 0
    while start < n and base[start] == cand[start]:
        start += 1
    end_b = len(base)
    end_c = len(cand)
    while end_b > start and end_c > start and base[end_b - 1] == cand[end_c - 1]:
        end_b -= 1
        end_c -= 1
    return start, end_b, cand[start:end_c]


def encode_nbest_patches(
    base_text: str,
    candidates: Sequence[Mapping[str, Any]],
    max_k: int = 8,
) -> list[dict[str, Any]]:
    """Encode candidate texts as minimal-span patches against base_text."""
    base = _nfc(base_text)
    best: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        text = _nfc(cand.get("text", ""))
        if not text or text == base:
            continue
        opt = float(cand.get("opt_score", 0.0) or 0.0)
        lm = float(cand.get("lm_score", 0.0) or 0.0)
        src = str(cand.get("source", "beam"))
        prev = best.get(text)
        if prev is not None and opt <= prev["_opt"] and (opt < prev["_opt"] or lm <= prev["_lm"]):
            continue
        start, end, repl = _span_against(base, text)
        best[text] = {
            "start": int(start),
            "end": int(end),
            "replacement": repl,
            "opt_score": opt,
            "lm_score": lm,
            "source": src,
            "_opt": opt,
            "_lm": lm,
        }
    ordered = sorted(
        best.values(),
        key=lambda p: (-(p["opt_score"] + 0.25 * p["lm_score"]), p["start"], p["end"], p["replacement"]),
    )
    out: list[dict[str, Any]] = []
    for p in ordered[: max(1, int(max_k))]:
        out.append({
            "start": p["start"],
            "end": p["end"],
            "replacement": p["replacement"],
            "opt_score": p["opt_score"],
            "lm_score": p["lm_score"],
            "source": p["source"],
        })
    return out


def build_pass1_wave2_fields(
    base_text: str,
    *,
    conf: float = 0.0,
    hypotheses: Sequence[Any] | None = None,
    review_spans: Sequence[Any] | None = None,
    lexical_edits: Sequence[Any] | None = None,
    stu_pred: str = "",
    skep_pred: str = "",
    stu_min_char_conf: float = 0.0,
    skep_min_char_conf: float = 0.0,
    char_lm: Any | None = None,
    max_k: int = 8,
) -> dict[str, Any]:
    """Compute opt_score, lm_score and compact nbest_patches for Pass-1 cache."""
    base = _nfc(base_text)
    score_fn = getattr(char_lm, "score_text", None) if char_lm is not None else None

    def _lm_norm(text: str) -> float:
        if not callable(score_fn) or not text.strip():
            return 0.0
        try:
            return round(float(score_fn(text)) / max(1, len(text)), 5)
        except Exception:
            return 0.0

    base_conf = max(1e-4, min(1.0, float(conf or 0.0)))
    base_opt = round(math.log(base_conf), 5)
    base_lm = _lm_norm(base)
    candidates: list[dict[str, Any]] = []

    for h in hypotheses or ():
        txt = _nfc(_field(h, "text", ""))
        if not txt or txt == base:
            continue
        h_conf = _field(h, "conf", None)
        opt = math.log(max(1e-4, min(1.0, float(h_conf)))) if h_conf is not None else (base_opt - 0.15)
        candidates.append({
            "text": txt,
            "opt_score": round(opt, 5),
            "lm_score": _lm_norm(txt),
            "source": str(_field(h, "source", "hyp")),
        })

    for pred_text, min_cc, src_name in (
        (stu_pred, stu_min_char_conf, "student"),
        (skep_pred, skep_min_char_conf, "skeptic"),
    ):
        txt = _nfc(pred_text)
        if not txt or txt == base:
            continue
        eff_conf = float(min_cc) if float(min_cc or 0.0) > 0.0 else base_conf * 0.9
        opt = math.log(max(1e-4, min(1.0, eff_conf)))
        candidates.append({
            "text": txt,
            "opt_score": round(opt, 5),
            "lm_score": _lm_norm(txt),
            "source": src_name,
        })

    for sp in review_spans or ():
        try:
            off = int(_field(sp, "offset", 0))
            length = int(_field(sp, "length", 0))
        except (TypeError, ValueError):
            continue
        if off < 0 or length <= 0 or off + length > len(base):
            continue
        risk = float(_field(sp, "risk", 0.2) or 0.2)
        cands = list(_field(sp, "candidates", None) or ())[:3]
        span_opt = round(base_opt - max(0.05, 0.35 * (1.0 - min(1.0, risk))), 5)
        for cand in cands:
            alt = _nfc(base[:off] + str(cand) + base[off + length:])
            if alt and alt != base:
                candidates.append({
                    "text": alt,
                    "opt_score": span_opt,
                    "lm_score": _lm_norm(alt),
                    "source": "review_span",
                })

    for ed in lexical_edits or ():
        try:
            off = int(_field(ed, "offset", 0))
            length = int(_field(ed, "length", 0))
        except (TypeError, ValueError):
            continue
        orig = str(_field(ed, "original", "") or "")
        if not orig or off < 0 or length <= 0 or off + length > len(base):
            continue
        v_delta = float(_field(ed, "visual_delta", 0.0) or 0.0)
        alt = _nfc(base[:off] + orig + base[off + length:])
        if alt and alt != base:
            candidates.append({
                "text": alt,
                "opt_score": round(base_opt + v_delta, 5),
                "lm_score": _lm_norm(alt),
                "source": "pre_lexical",
            })

    patches = encode_nbest_patches(base, candidates, max_k=max_k)
    return {
        "opt_score": base_opt,
        "lm_score": base_lm,
        "nbest_patches": patches,
    }


def reconstruct_nbest_candidates(
    base_text: str,
    patches: Sequence[Mapping[str, Any]],
    *,
    base_opt_score: float = 0.0,
    base_lm_score: float = 0.0,
) -> list[dict[str, Any]]:
    base = _nfc(base_text)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in patches:
        try:
            s = int(p.get("start", 0))
            e = int(p.get("end", 0))
        except (TypeError, ValueError):
            continue
        s = max(0, min(s, len(base)))
        e = max(s, min(e, len(base)))
        text = _nfc(base[:s] + _nfc(p.get("replacement", "")) + base[e:])
        if not text or text in seen:
            continue
        seen.add(text)
        out.append({
            "text": text,
            "opt_score": float(p.get("opt_score", 0.0) or 0.0),
            "lm_score": float(p.get("lm_score", 0.0) or 0.0),
            "source": str(p.get("source", "beam")),
        })
    if base not in seen:
        out.insert(0, {
            "text": base,
            "opt_score": float(base_opt_score),
            "lm_score": float(base_lm_score),
            "source": "base",
        })
    return out


@dataclass
class LineState:
    page_id: str
    line_id: str
    text: str
    base_text: str
    status: str
    locked: bool
    confidence: float
    opt_score: float
    lm_score: float
    nbest_patches: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _page_pass1_records(
    pass1_cache: Mapping[str, Any] | None,
    page_id: str,
) -> dict[str, Mapping[str, Any]]:
    if not pass1_cache:
        return {}
    out: dict[str, Mapping[str, Any]] = {}
    nested = pass1_cache.get(page_id)
    if isinstance(nested, Mapping):
        for lid, rec in nested.items():
            if isinstance(rec, Mapping):
                out[str(lid)] = rec
    prefix = f"{page_id}::"
    for key, rec in pass1_cache.items():
        if isinstance(key, str) and key.startswith(prefix) and isinstance(rec, Mapping):
            out[key[len(prefix):]] = rec
    return out


@dataclass
class BookState:
    lines: dict[tuple[str, str], LineState] = field(default_factory=dict)
    page_line_ids: dict[str, list[str]] = field(default_factory=dict)
    word_pages: dict[str, set[str]] = field(default_factory=dict)
    word_counts: dict[str, int] = field(default_factory=dict)
    confirmed_pairs: dict[tuple[str, str], int] = field(default_factory=dict)
    state_version: int = 0
    _page_counts: dict[str, dict[str, int]] = field(default_factory=dict, repr=False)
    _page_pairs: dict[str, dict[tuple[str, str], int]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_pages(
        cls,
        pages: Mapping[str, Sequence[Any]] | Sequence[Any],
        pass1_cache: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> "BookState":
        state = cls()
        cache = pass1_cache or {}
        if isinstance(pages, Mapping):
            for page_id in sorted(pages.keys(), key=str):
                pid = str(page_id)
                state.update_page(pid, pages[page_id], _page_pass1_records(cache, pid))
            return state
        for page in pages:
            pid = str(_field(page, "id", ""))
            lines: list[Any] = []
            regions = list(_field(page, "regions", []) or [])
            regions.sort(key=lambda r: int(_field(r, "reading_order", 0) or 0))
            for reg in regions:
                rlines = list(_field(reg, "lines", []) or [])
                rlines.sort(key=lambda ln: int(_field(ln, "reading_order", 0) or 0))
                lines.extend(rlines)
            state.update_page(pid, lines, _page_pass1_records(cache, pid))
        return state

    @classmethod
    def from_project(cls, project: Any) -> "BookState":
        manifest = project.load_manifest()
        pass1 = load_pass1_cache(project)
        pages: dict[str, Sequence[Any]] = {}
        for pid in list(getattr(manifest, "pages", []) or []):
            pages[str(pid)] = project.get_page(str(pid)).regions
        # Convert region structures into line lists.
        flat: dict[str, list[Any]] = {}
        for pid, regions in pages.items():
            lines: list[Any] = []
            rs = list(regions or [])
            rs.sort(key=lambda r: int(_field(r, "reading_order", 0) or 0))
            for reg in rs:
                rls = list(_field(reg, "lines", []) or [])
                rls.sort(key=lambda ln: int(_field(ln, "reading_order", 0) or 0))
                lines.extend(rls)
            flat[pid] = lines
        return cls.from_pages(flat, pass1)

    def remove_page(self, page_id: str) -> None:
        pid = str(page_id)
        for line_id in list(self.page_line_ids.get(pid, [])):
            self.lines.pop((pid, line_id), None)
        self.page_line_ids.pop(pid, None)
        for tok, count in self._page_counts.pop(pid, {}).items():
            self.word_counts[tok] = self.word_counts.get(tok, 0) - int(count)
            pages_set = self.word_pages.get(tok)
            if pages_set is not None:
                pages_set.discard(pid)
                if not pages_set:
                    self.word_pages.pop(tok, None)
            if self.word_counts[tok] <= 0:
                self.word_counts.pop(tok, None)
                self.word_pages.pop(tok, None)
        for pair, count in self._page_pairs.pop(pid, {}).items():
            self.confirmed_pairs[pair] = self.confirmed_pairs.get(pair, 0) - int(count)
            if self.confirmed_pairs[pair] <= 0:
                self.confirmed_pairs.pop(pair, None)

    def _derive_pairs(self, base_text: str, cur_text: str, locked: bool) -> dict[tuple[str, str], int]:
        if not locked:
            return {}
        b = _norm_tokens(base_text)
        c = _norm_tokens(cur_text)
        if not b or not c or b == c:
            return {}
        if len(b) == len(c):
            out: dict[tuple[str, str], int] = {}
            for bt, ct in zip(b, c):
                if bt != ct:
                    out[(bt, ct)] = out.get((bt, ct), 0) + 1
            return out
        out = {}
        sm = difflib.SequenceMatcher(a=b, b=c)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "replace" and (i2 - i1) == (j2 - j1):
                for k in range(i2 - i1):
                    bt = b[i1 + k]
                    ct = c[j1 + k]
                    if bt != ct:
                        out[(bt, ct)] = out.get((bt, ct), 0) + 1
        return out

    def update_page(
        self,
        page_id: str,
        lines: Sequence[Any],
        pass1_page_records: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        pid = str(page_id)
        self.remove_page(pid)
        counts: dict[str, int] = {}
        pairs: dict[tuple[str, str], int] = {}
        ids: list[str] = []
        recs = pass1_page_records or {}
        for line in lines:
            lid = str(_field(line, "id", ""))
            if not lid:
                continue
            text = _nfc(_field(line, "text", "") or "")
            rec = recs.get(lid) if isinstance(recs, Mapping) else None
            hypothesis_rows = list(_field(line, "hypotheses", []) or [])
            base_text = _field(line, "baseline_ocr", None)
            if base_text is None or base_text == "":
                base_text = text
                for h in hypothesis_rows:
                    if str(_field(h, "source", "")) == "cascade":
                        base_text = _nfc(_field(h, "text", "") or text)
                        break
            else:
                base_text = _nfc(base_text)
            status = str(_field(line, "status", "ok") or "ok")
            origin = _field(line, "last_edit_origin", None)
            explicit_locked = _field(line, "locked", None)
            if isinstance(explicit_locked, bool):
                locked = explicit_locked
            else:
                locked = (
                    status == "verified"
                    or (str(origin) == "user" and text != base_text)
                    or status in ("confirmed", "manual", "edited")
                )
            conf_val = _field(line, "conf", None)
            confidence = float(conf_val) if conf_val is not None else 0.0
            opt_score = float((rec or {}).get("opt_score", 0.0) or 0.0)
            lm_score = float((rec or {}).get("lm_score", 0.0) or 0.0)
            patches_raw = (rec or {}).get("nbest_patches") or []
            patches = [dict(p) for p in patches_raw if isinstance(p, Mapping)]
            line_state = LineState(
                page_id=pid,
                line_id=lid,
                text=text,
                base_text=base_text,
                status=status,
                locked=bool(locked),
                confidence=confidence,
                opt_score=opt_score,
                lm_score=lm_score,
                nbest_patches=patches,
                extra={"origin": origin},
            )
            self.lines[(pid, lid)] = line_state
            ids.append(lid)
            for tok in _norm_tokens(text):
                counts[tok] = counts.get(tok, 0) + 1
            for pair, cnt in self._derive_pairs(base_text, text, bool(locked)).items():
                pairs[pair] = pairs.get(pair, 0) + cnt
        self.page_line_ids[pid] = ids
        self._page_counts[pid] = counts
        self._page_pairs[pid] = pairs
        for tok, cnt in counts.items():
            self.word_counts[tok] = self.word_counts.get(tok, 0) + cnt
            self.word_pages.setdefault(tok, set()).add(pid)
        for pair, cnt in pairs.items():
            self.confirmed_pairs[pair] = self.confirmed_pairs.get(pair, 0) + cnt
        self.state_version += 1

    def fingerprint(self) -> str:
        payload = {
            "lines": [
                [
                    s.page_id, s.line_id, s.text, s.base_text, s.status, bool(s.locked),
                    round(float(s.confidence), 6), round(float(s.opt_score), 6),
                    round(float(s.lm_score), 6), s.nbest_patches,
                ]
                for s in sorted(self.lines.values(), key=lambda s: (s.page_id, s.line_id))
            ],
            "word_pages": [
                [tok, sorted(self.word_pages[tok])]
                for tok in sorted(self.word_pages.keys())
            ],
            "word_counts": [[tok, int(self.word_counts[tok])] for tok in sorted(self.word_counts.keys())],
            "confirmed_pairs": [
                [list(pair), int(self.confirmed_pairs[pair])]
                for pair in sorted(self.confirmed_pairs.keys())
            ],
        }
        blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def summary(self) -> dict[str, Any]:
        multi = sum(1 for pages in self.word_pages.values() if len(pages) >= 2)
        return {
            "state_version": int(self.state_version),
            "pages_count": int(len(self.page_line_ids)),
            "lines_count": int(len(self.lines)),
            "locked_lines": int(sum(1 for s in self.lines.values() if s.locked)),
            "unique_words": int(len(self.word_counts)),
            "multi_page_words": int(multi),
            "confirmed_pair_types": int(len(self.confirmed_pairs)),
            "fingerprint": self.fingerprint(),
        }


def verify_incremental_equivalence(full_state: BookState, inc_state: BookState) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []

    def _cmp_lines() -> None:
        fk = set(full_state.lines.keys())
        ik = set(inc_state.lines.keys())
        for k in sorted(fk - ik):
            diffs.append({"kind": "line_missing", "key": list(k), "source": "incremental"})
        for k in sorted(ik - fk):
            diffs.append({"kind": "line_missing", "key": list(k), "source": "full"})
        for k in sorted(fk & ik):
            a = full_state.lines[k]
            b = inc_state.lines[k]
            if (a.text, a.base_text, a.status, a.locked) != (b.text, b.base_text, b.status, b.locked):
                diffs.append({"kind": "line_mismatch", "key": list(k)})

    _cmp_lines()
    if full_state.word_pages != inc_state.word_pages:
        diffs.append({"kind": "word_pages_mismatch"})
    if full_state.word_counts != inc_state.word_counts:
        diffs.append({"kind": "word_counts_mismatch"})
    if full_state.confirmed_pairs != inc_state.confirmed_pairs:
        diffs.append({"kind": "confirmed_pairs_mismatch"})
    return {
        "equivalent": len(diffs) == 0,
        "diffs": diffs[:20],
        "full_fingerprint": full_state.fingerprint(),
        "inc_fingerprint": inc_state.fingerprint(),
    }


def select_active_review_lines(
    state: BookState,
    *,
    limit: int = 20,
    min_limit: int = 15,
) -> list[dict[str, Any]]:
    candidates: list[LineState] = [
        s for s in state.lines.values()
        if not s.locked and s.text.strip()
    ]
    if not candidates:
        return []
    target = min(max(1, int(limit)), len(candidates))
    scored: dict[tuple[str, str], dict[str, Any]] = {}
    for s in candidates:
        base_for_cands = s.base_text or s.text
        cands = reconstruct_nbest_candidates(
            base_for_cands,
            s.nbest_patches,
            base_opt_score=s.opt_score,
            base_lm_score=s.lm_score,
        )
        conf_u = min(1.0, max(0.0, -math.log(max(1e-4, min(1.0, float(s.confidence))))))
        other_opts = [
            float(c.get("opt_score", 0.0) or 0.0)
            for c in cands
            if c.get("text") and str(c.get("text")) != s.text
        ]
        margin_u = (
            math.exp(-15.0 * max(0.0, float(s.opt_score) - max(other_opts)))
            if other_opts
            else 0.0
        )
        lm_rival = 0.0
        for c in cands:
            c_text = str(c.get("text") or "")
            if not c_text or c_text == s.text:
                continue
            d_opt = float(c.get("opt_score", 0.0) or 0.0) - float(s.opt_score)
            d_lm = float(c.get("lm_score", 0.0) or 0.0) - float(s.lm_score)
            if d_opt > -0.10 and d_lm > 0.0:
                lm_rival = max(
                    lm_rival,
                    min(1.0, d_lm * 2.0) * math.exp(-10.0 * max(0.0, -d_opt)),
                )
        raw_u = conf_u * 4.0 + margin_u * 1.5 + lm_rival * 0.8
        display_u = float(raw_u / (1.0 + raw_u))
        tok_set = set(_norm_tokens(s.text))
        contested: set[str] = set()
        for c in cands:
            c_text = str(c.get("text") or "")
            if not c_text or c_text == s.text:
                continue
            contested.update(tok_set ^ set(_norm_tokens(c_text)))
        if contested:
            c_impact = min(
                3.0,
                sum(
                    math.log1p(len(state.word_pages.get(tok, set())))
                    for tok in contested
                    if len(state.word_pages.get(tok, set())) >= 2
                ) / max(1.0, float(len(contested))),
            )
        else:
            c_impact = 0.0
        scored[(s.page_id, s.line_id)] = {
            "line": s,
            "raw_u": raw_u,
            "uncertainty": display_u,
            "base_impact": c_impact,
            "contested": contested,
        }
    chosen: list[dict[str, Any]] = []
    remaining = dict(scored)
    page_picks: dict[str, int] = {}
    seen_contested: set[str] = set()
    while len(chosen) < target and remaining:
        best_key = None
        best_score = -1.0
        best_novel = 0.0
        for key, rec in remaining.items():
            cont = rec["contested"]
            novel_frac = (
                len(cont - seen_contested) / max(1.0, float(len(cont))) if cont else 0.0
            )
            novel_impact = rec["base_impact"] * novel_frac
            page_id = rec["line"].page_id
            denom = 1.0 + 0.15 * page_picks.get(page_id, 0)
            score = (rec["raw_u"] + 0.01) * (1.0 + 0.25 * novel_impact) / denom
            if score > best_score:
                best_score = score
                best_key = key
                best_novel = novel_impact
        if best_key is None:
            break
        rec = remaining.pop(best_key)
        s: LineState = rec["line"]
        page_picks[s.page_id] = page_picks.get(s.page_id, 0) + 1
        seen_contested.update(rec["contested"])
        contested_sorted = sorted(rec["contested"])[:4]
        reason = "uncertain"
        if rec["uncertainty"] > 0.5:
            reason = "high_uncertainty"
        elif best_novel > 1.0:
            reason = "book_impact"
        elif page_picks.get(s.page_id, 0) == 1:
            reason = "diverse_page"
        chosen.append({
            "page_id": s.page_id,
            "line_id": s.line_id,
            "text": s.text,
            "expected_fixes": float(best_score),
            "uncertainty": float(rec["uncertainty"]),
            "distinct_page_impact": float(best_novel),
            "contested_tokens": contested_sorted,
            "reason": reason,
        })
    return chosen


def _book_support(
    text: str,
    state: BookState,
    min_distinct_pages: int,
    base_text: str | None = None,
) -> tuple[float, list[str]]:
    toks = _norm_tokens(text)
    if not toks:
        return 0.0, []
    total = 0.0
    distinct: list[str] = []
    for tok in toks:
        pages = state.word_pages.get(tok, set())
        if len(pages) >= min_distinct_pages:
            total += math.log1p(len(pages))
            if tok not in distinct:
                distinct.append(tok)
    mean_sup = total / float(len(toks))
    pair_bonus = 0.0
    if base_text is not None:
        bt = _norm_tokens(base_text)
        if len(bt) == len(toks):
            changed = sum(1 for b, c in zip(bt, toks) if b != c)
            pair_sum = 0.0
            for b, c in zip(bt, toks):
                if b != c:
                    cnt = state.confirmed_pairs.get((b, c), 0)
                    if cnt > 0:
                        pair_sum += math.log1p(cnt)
            if changed > 0:
                pair_bonus = 0.5 * (pair_sum / float(changed))
    return mean_sup + pair_bonus, distinct


def single_pass_m7_rerank(
    state: BookState,
    *,
    min_distinct_pages: int = 2,
    alpha_opt: float = 1.0,
    beta_lm: float = 0.25,
    gamma_book: float = 0.35,
    min_score_gain: float = 0.15,
    max_opt_drop: float = 0.05,
    min_lm_delta: float = -0.05,
    require_same_token_count: bool = True,
) -> dict[str, Any]:
    proposals: list[dict[str, Any]] = []
    evaluated = 0
    skipped = 0
    for key in sorted(state.lines.keys()):
        line = state.lines[key]
        if line.locked:
            skipped += 1
            continue
        if not line.text.strip():
            continue
        evaluated += 1
        base_text = line.base_text or line.text
        cur_tokens = _norm_tokens(line.text)
        candidates = reconstruct_nbest_candidates(
            base_text, line.nbest_patches,
            base_opt_score=line.opt_score, base_lm_score=line.lm_score,
        )
        current_support, _ = _book_support(line.text, state, min_distinct_pages, base_text=base_text)
        current_score = alpha_opt * line.opt_score + beta_lm * line.lm_score + gamma_book * current_support
        best = None
        best_score = current_score
        best_support = 0.0
        best_distinct: list[str] = []
        for cand in candidates:
            if cand["text"] == line.text:
                continue
            if require_same_token_count and len(_norm_tokens(cand["text"])) != len(cur_tokens):
                continue
            if float(cand["opt_score"]) - float(line.opt_score) < -float(max_opt_drop):
                continue
            if float(cand["lm_score"]) - float(line.lm_score) < float(min_lm_delta):
                continue
            c_support, c_distinct = _book_support(cand["text"], state, min_distinct_pages, base_text=base_text)
            if c_support <= current_support + 1e-6:
                continue
            c_score = alpha_opt * cand["opt_score"] + beta_lm * cand["lm_score"] + gamma_book * c_support
            if c_score > best_score:
                best = cand
                best_score = c_score
                best_support = c_support
                best_distinct = c_distinct
        if best is None:
            continue
        gain = best_score - current_score
        if gain >= min_score_gain:
            proposals.append({
                "page_id": line.page_id,
                "line_id": line.line_id,
                "current_text": line.text,
                "proposed_text": best["text"],
                "score_gain": float(gain),
                "opt_score": float(best["opt_score"]),
                "lm_score": float(best["lm_score"]),
                "book_support": float(best_support),
                "distinct_page_tokens": best_distinct,
            })
    return {
        "proposals": proposals,
        "evaluated_lines": evaluated,
        "skipped_locked": skipped,
        "state_fingerprint": state.fingerprint(),
    }
