"""Cross-reference resolution and diagnostics for dictionary entries."""

from __future__ import annotations

import inspect
import re
import unicodedata
from typing import Any, Mapping, Sequence

_SUPERSCRIPTS = "¹²³⁴⁵⁶⁷⁸⁹⁰"
_PROTECT = {ch: chr(0xE000 + i) for i, ch in enumerate("йёўїѷ")}
_RESTORE = {v: k for k, v in _PROTECT.items()}
_ORTHO = str.maketrans({"ѣ": "е", "і": "и", "ї": "и", "ѳ": "ф", "ѵ": "и", "ѷ": "и"})
_NOTE_RE = re.compile(r"\s*\([^()]{1,32}\)\s*$")
_WS_RE = re.compile(r"\s+")


def _edge_char(ch: str) -> bool:
    """True for whitespace, digits, superscripts, and punctuation."""

    return (
        ch.isspace()
        or ch.isdigit()
        or ch in _SUPERSCRIPTS
        or unicodedata.category(ch).startswith("P")
    )


def _trim(text: str) -> str:
    """Strip edge punctuation, digits, superscripts, and whitespace."""

    lo, hi = 0, len(text)
    while lo < hi and _edge_char(text[lo]):
        lo += 1
    while hi > lo and _edge_char(text[hi - 1]):
        hi -= 1
    return text[lo:hi]


def _clean(text: str) -> str:
    """Collapse whitespace and strip edge punctuation and homonym notes."""

    text = _WS_RE.sub(" ", text).strip()
    for _ in range(2):
        trimmed = _trim(text)
        cleaned = _trim(_NOTE_RE.sub("", trimmed))
        if cleaned == trimmed:
            return _WS_RE.sub(" ", trimmed).strip()
        text = cleaned
    return _WS_RE.sub(" ", _trim(text)).strip()


def _fold_accents(text: str) -> str:
    """Strip combining marks while preserving precomposed distinct letters."""

    protected = "".join(_PROTECT.get(ch, ch) for ch in text)
    decomposed = unicodedata.normalize("NFKD", protected)
    kept = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return "".join(_RESTORE.get(ch, ch) for ch in kept)


def _fold_ortho(text: str) -> str:
    """Apply historical letter equivalents and drop word-final hard signs."""

    tokens: list[str] = []
    for token in text.translate(_ORTHO).split(" "):
        if len(token) >= 2 and token.endswith("ъ"):
            token = token[:-1]
        tokens.append(token)
    return " ".join(tokens)


def normalize_xref_key(
    text: str,
    *,
    fold_accents: bool = False,
    fold_orthography: bool = False,
) -> str:
    """Return a stable normalized cross-reference lookup key."""

    norm = _clean(unicodedata.normalize("NFC", str(text or "")))
    norm = unicodedata.normalize("NFC", norm.casefold())
    if fold_accents or fold_orthography:
        norm = _fold_accents(norm)
    if fold_orthography:
        norm = _fold_ortho(norm)
    return norm


def _bounded_damerau_levenshtein(a: str, b: str, max_dist: int) -> int:
    """Return optimum string alignment distance, capped at max_dist + 1."""

    if max_dist < 0:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    if max_dist == 0:
        return 1
    inf = max_dist + 1
    prev = [inf] * (lb + 1)
    prev[0] = 0
    for j in range(1, min(lb, max_dist) + 1):
        prev[j] = j
    prev2: list[int] | None = None
    for i in range(1, la + 1):
        curr = [inf] * (lb + 1)
        if i <= max_dist:
            curr[0] = i
        j_start = max(1, i - max_dist)
        j_end = min(lb, i + max_dist)
        ai = a[i - 1]
        ai_prev = a[i - 2] if i > 1 else ""
        for j in range(j_start, j_end + 1):
            cost = 0 if ai == b[j - 1] else 1
            value = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if (
                i > 1
                and j > 1
                and ai == b[j - 2]
                and ai_prev == b[j - 1]
                and prev2 is not None
            ):
                value = min(value, prev2[j - 2] + 1)
            curr[j] = value
        if min(curr) > max_dist:
            return max_dist + 1
        prev2, prev = prev, curr
    result = prev[lb]
    return result if result <= max_dist else max_dist + 1


class _XrefIndex:
    """Inverted gram index of accent-folded headword keys."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self._by_key: dict[str, list[tuple[str, str]]] = {}
        self._grams: dict[str, set[str]] = {}
        self._short: set[str] = set()
        self._first: dict[str, set[str]] = {}
        for rec in records:
            key = normalize_xref_key(rec["headword"], fold_accents=True)
            if not key:
                continue
            pair = (rec["id"], rec["headword"])
            bucket = self._by_key.setdefault(key, [])
            if pair not in bucket:
                bucket.append(pair)
        for key in self._by_key:
            n = len(key)
            if n <= 3:
                self._short.add(key)
                self._first.setdefault(key[:1], set()).add(key)
            if n >= 2:
                for i in range(n - 1):
                    self._grams.setdefault("2:" + key[i : i + 2], set()).add(key)
            if n >= 5:
                for i in range(n - 2):
                    self._grams.setdefault("3:" + key[i : i + 3], set()).add(key)

    def candidates(self, target: str, max_dist: int) -> set[str]:
        """Collect length-bounded candidate keys via grams and fallbacks."""

        keys: set[str] = set()
        n = len(target)
        if n <= 3:
            keys.update(self._short)
            keys.update(self._first.get(target[:1], ()))
        if n >= 2:
            for i in range(n - 1):
                keys.update(self._grams.get("2:" + target[i : i + 2], ()))
        if n >= 5:
            for i in range(n - 2):
                keys.update(self._grams.get("3:" + target[i : i + 3], ()))
        return {k for k in keys if abs(len(k) - n) <= max_dist}

    def suggest(
        self, target: str, *, max_suggestions: int, max_edit_distance: int
    ) -> list[dict[str, Any]]:
        """Return nearest indexed headwords for a normalized target."""

        if not target or max_suggestions <= 0:
            return []
        eff_max = (
            min(1, max_edit_distance) if len(target) <= 4 else max_edit_distance
        )
        if eff_max < 0:
            return []
        best: dict[tuple[str, str], tuple[int, str, str]] = {}
        for key in self.candidates(target, eff_max):
            dist = _bounded_damerau_levenshtein(target, key, eff_max)
            if dist > eff_max:
                continue
            for eid, hw in self._by_key.get(key, []):
                dedupe = (hw, eid)
                prev = best.get(dedupe)
                if prev is None or dist < prev[0]:
                    best[dedupe] = (dist, hw, eid)
        ordered = sorted(best.values(), key=lambda t: (t[0], t[1], t[2]))
        return [
            {"entry_id": eid, "headword": hw, "distance": d}
            for d, hw, eid in ordered[:max_suggestions]
        ]


def _coerce_variants(value: Any) -> list[str]:
    """Convert optional variants into a list of strings."""

    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    try:
        return [str(item) for item in value if item is not None and str(item)]
    except TypeError:
        return []


def _coerce_cross_refs(value: Any) -> list[dict[str, str]]:
    """Convert cross_refs into marker/target dictionaries."""

    if value is None:
        return []
    result: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, Mapping):
            marker = str(item.get("marker", "") or "").strip()
            target = str(item.get("target", "") or "").strip()
        else:
            marker = ""
            target = str(item or "").strip()
        result.append({"marker": marker, "target": target})
    return result


def _coerce_entries(
    entries_or_project: Any,
    *,
    alphabet_profile: str | None,
    layout_mode: str | None,
    exclude_apparatus: bool | None,
) -> list[dict[str, Any]]:
    """Extract entry dictionaries from a sequence, mapping, or project."""

    obj = entries_or_project
    if isinstance(obj, Mapping):
        return list(obj.get("entries") or [])
    if isinstance(obj, (list, tuple)):
        return list(obj)
    if hasattr(obj, "manifest") or hasattr(obj, "get_page"):
        from typolith.proofread.dictionary import parse_project_dictionary

        try:
            params = inspect.signature(parse_project_dictionary).parameters
        except (TypeError, ValueError):
            params = {}
        kwargs: dict[str, Any] = {}
        for name, value in (
            ("alphabet_profile", alphabet_profile),
            ("layout_mode", layout_mode),
            ("exclude_apparatus", exclude_apparatus),
        ):
            if value is not None and name in params:
                kwargs[name] = value
        parsed = parse_project_dictionary(obj, **kwargs)
        if isinstance(parsed, Mapping) and "entries" in parsed:
            return list(parsed.get("entries") or [])
        return list(parsed or [])
    try:
        return list(obj)
    except TypeError:
        return []


def _entry_records(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize raw entry dictionaries into internal records."""

    out: list[dict[str, Any]] = []
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        out.append(
            {
                "id": str(raw.get("id", "") or "").strip(),
                "headword": str(raw.get("headword", "") or ""),
                "variants": _coerce_variants(raw.get("variants")),
                "page_id": raw.get("page_id"),
                "line_id": raw.get("line_id"),
                "cross_refs": _coerce_cross_refs(raw.get("cross_refs")),
            }
        )
    return out


def _append_map(mapping: dict[str, list[int]], key: str, index: int) -> None:
    """Append an index to a lookup map when the key is non-empty."""

    if key:
        mapping.setdefault(key, []).append(index)


def _other_targets(
    mapping: dict[str, list[int]],
    key: str,
    source_id: str,
    records: Sequence[dict[str, Any]],
) -> list[str]:
    """Return unique target IDs excluding the source entry ID."""

    ids: list[str] = []
    if not key:
        return ids
    for idx in mapping.get(key, []):
        tid = records[idx]["id"]
        if tid != source_id and tid not in ids:
            ids.append(tid)
    return ids


def _has_id(
    mapping: dict[str, list[int]],
    key: str,
    source_id: str,
    records: Sequence[dict[str, Any]],
) -> bool:
    """Return True if a lookup key resolves to the source entry ID."""

    if not key:
        return False
    return any(records[idx]["id"] == source_id for idx in mapping.get(key, []))


def _resolve_one_ref(
    raw_target: str,
    source_id: str,
    maps: dict[str, dict[str, list[int]]],
    records: Sequence[dict[str, Any]],
) -> tuple[str, list[str]] | None:
    """Resolve one target against lookup maps using the priority chain."""

    exact_key = normalize_xref_key(raw_target)
    accent_key = normalize_xref_key(raw_target, fold_accents=True)
    ortho_key = normalize_xref_key(raw_target, fold_orthography=True)

    ids = _other_targets(maps["exact"], exact_key, source_id, records)
    if ids:
        return "exact", ids
    ids = _other_targets(maps["accent"], accent_key, source_id, records)
    if ids:
        return "accent_folded", ids

    variant_ids: list[str] = []
    for m, key in ((maps["var_exact"], exact_key), (maps["var_accent"], accent_key)):
        for tid in _other_targets(m, key, source_id, records):
            if tid not in variant_ids:
                variant_ids.append(tid)
    if variant_ids:
        return "variant", variant_ids

    ids = _other_targets(maps["ortho"], ortho_key, source_id, records)
    if ids:
        return "ortho_fold", ids

    if any(
        _has_id(maps[name], key, source_id, records)
        for name, key in (
            ("exact", exact_key),
            ("accent", accent_key),
            ("var_exact", exact_key),
            ("var_accent", accent_key),
            ("ortho", ortho_key),
        )
    ):
        return "self", [source_id]
    return None


def _suspect_ocr(
    all_broken: Sequence[dict[str, Any]],
    suggest_for: Any,
) -> list[dict[str, Any]]:
    """Detect likely OCR headword errors cited by multiple entries."""

    groups: dict[str, dict[str, Any]] = {}
    for ref in all_broken:
        norm_target = ref["normalized_target"]
        if len(norm_target) < 2:
            continue
        group = groups.setdefault(
            norm_target, {"citing": [], "raw": ref["raw_target"]}
        )
        if ref["source_entry_id"] not in group["citing"]:
            group["citing"].append(ref["source_entry_id"])

    suspects: list[dict[str, Any]] = []
    for norm_target, group in groups.items():
        citing = group["citing"]
        if len(citing) < 2:
            continue
        one = [
            s
            for s in suggest_for(norm_target)
            if s["distance"] == 1 and len(s["headword"]) >= 3
        ]
        if len(one) != 1:
            continue
        cand = one[0]
        suspects.append(
            {
                "suspected_entry_id": cand["entry_id"],
                "suspected_headword": cand["headword"],
                "suggested_headword": group["raw"],
                "normalized_target": norm_target,
                "citing_count": len(citing),
                "citing_entry_ids": citing,
                "distance": 1,
                "confidence": "high",
            }
        )
    suspects.sort(key=lambda s: (-s["citing_count"], s["suspected_headword"]))
    return suspects


def _build_maps(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, list[int]]]:
    """Index headwords and variants under each normalization level."""

    maps: dict[str, dict[str, list[int]]] = {
        "exact": {},
        "accent": {},
        "var_exact": {},
        "var_accent": {},
        "ortho": {},
    }
    for idx, rec in enumerate(records):
        hw = rec["headword"]
        _append_map(maps["exact"], normalize_xref_key(hw), idx)
        _append_map(maps["accent"], normalize_xref_key(hw, fold_accents=True), idx)
        _append_map(maps["ortho"], normalize_xref_key(hw, fold_orthography=True), idx)
        for variant in rec["variants"]:
            _append_map(maps["var_exact"], normalize_xref_key(variant), idx)
            _append_map(
                maps["var_accent"], normalize_xref_key(variant, fold_accents=True), idx
            )
            _append_map(
                maps["ortho"], normalize_xref_key(variant, fold_orthography=True), idx
            )
    return maps


def resolve_dictionary_xrefs(
    entries_or_project: Any,
    *,
    alphabet_profile: str | None = None,
    layout_mode: str | None = None,
    exclude_apparatus: bool | None = None,
    max_broken: int = 200,
    max_suggestions: int = 3,
    max_edit_distance: int = 2,
) -> dict[str, Any]:
    """Resolve cross-references across dictionary entries."""

    raw = _coerce_entries(
        entries_or_project,
        alphabet_profile=alphabet_profile,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
    )
    records = _entry_records(raw)
    maps = _build_maps(records)
    index = _XrefIndex(records)
    cache: dict[str, list[dict[str, Any]]] = {}

    def suggest_for(norm_target: str) -> list[dict[str, Any]]:
        if norm_target not in cache:
            cache[norm_target] = index.suggest(
                norm_target,
                max_suggestions=max_suggestions,
                max_edit_distance=max_edit_distance,
            )
        return cache[norm_target]

    resolved: list[dict[str, Any]] = []
    broken: list[dict[str, Any]] = []
    incoming: dict[str, int] = {}
    by_kind = {
        "exact": 0,
        "accent_folded": 0,
        "variant": 0,
        "ortho_fold": 0,
        "self": 0,
    }
    total_refs = 0
    self_count = 0
    resolved_count = 0
    ambiguous_count = 0

    for rec in records:
        source_id = rec["id"]
        for xref in rec["cross_refs"]:
            marker = xref["marker"]
            raw_target = xref["target"]
            total_refs += 1
            outcome = _resolve_one_ref(raw_target, source_id, maps, records)
            if outcome is None:
                norm_target = normalize_xref_key(raw_target, fold_accents=True)
                broken.append(
                    {
                        "source_entry_id": source_id,
                        "source_headword": rec["headword"],
                        "source_page_id": rec["page_id"],
                        "source_line_id": rec["line_id"],
                        "marker": marker,
                        "raw_target": raw_target,
                        "normalized_target": norm_target,
                        "suggestions": suggest_for(norm_target),
                    }
                )
                continue

            kind, target_ids = outcome
            by_kind[kind] = by_kind.get(kind, 0) + 1
            primary = target_ids[0]
            ambiguous = len(target_ids) > 1
            if kind == "self":
                self_count += 1
            else:
                resolved_count += 1
                incoming[primary] = incoming.get(primary, 0) + 1
                if ambiguous:
                    ambiguous_count += 1
            resolved.append(
                {
                    "source_entry_id": source_id,
                    "source_headword": rec["headword"],
                    "source_page_id": rec["page_id"],
                    "source_line_id": rec["line_id"],
                    "marker": marker,
                    "raw_target": raw_target,
                    "target_entry_ids": list(target_ids),
                    "primary_target_entry_id": primary,
                    "match_kind": kind,
                    "ambiguous": ambiguous,
                }
            )

    limit = max(0, int(max_broken))
    broken_shown = broken[:limit]
    suspects = _suspect_ocr(broken, suggest_for)
    incoming_sorted = dict(
        sorted(
            ((eid, count) for eid, count in incoming.items() if count >= 1),
            key=lambda item: (-item[1], item[0]),
        )
    )
    rate = round(
        (resolved_count + self_count) / total_refs, 4
    ) if total_refs else 1.0
    summary = {
        "total_entries": len(records),
        "total_refs": total_refs,
        "resolved_count": resolved_count,
        "self_ref_count": self_count,
        "broken_count": len(broken),
        "ambiguous_count": ambiguous_count,
        "resolution_rate": rate,
        "by_match_kind": by_kind,
        "suspect_headwords_count": len(suspects),
        "total_broken_refs": len(broken),
        "shown_broken_refs": len(broken_shown),
        "truncated_broken_refs": max(0, len(broken) - len(broken_shown)),
    }
    return {
        "resolved_refs": resolved,
        "broken_refs": broken_shown,
        "suspect_ocr_headwords": suspects,
        "incoming_ref_counts": incoming_sorted,
        "summary": summary,
    }


def build_xref_lookup(graph: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Build a lookup table keyed by source entry, marker, and raw target."""

    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ref in graph.get("resolved_refs", []) or []:
        key = (ref["source_entry_id"], ref["marker"], ref["raw_target"])
        lookup[key] = {
            "target_entry_id": ref["primary_target_entry_id"],
            "target_entry_ids": list(ref["target_entry_ids"]),
            "match_kind": ref["match_kind"],
            "ambiguous": bool(ref["ambiguous"]),
        }
    return lookup


def _md_cell(value: Any) -> str:
    """Render a value as a single-line Markdown table cell."""

    return str(value).replace("|", "\\|").replace("\n", " ")


def format_xref_report_markdown(graph: dict[str, Any]) -> str:
    """Render a concise Markdown report for a cross-reference graph."""

    summary = graph.get("summary") or {}
    lines: list[str] = ["# Cross-Reference Report", "", "## Summary", ""]
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    for name in (
        "total_entries",
        "total_refs",
        "resolved_count",
        "self_ref_count",
        "broken_count",
        "resolution_rate",
        "suspect_headwords_count",
    ):
        lines.append(f"| {name} | {_md_cell(summary.get(name, 0))} |")
    lines.append("")

    suspects = graph.get("suspect_ocr_headwords") or []
    if suspects:
        lines.append("## Suspected OCR Headwords")
        lines.append("")
        lines.append(
            "| Suspected | Suggested | Citations | Confidence | Distance |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for item in suspects:
            lines.append(
                "| {hw} | {suggested} | {count} | {conf} | {dist} |".format(
                    hw=_md_cell(item.get("suspected_headword", "")),
                    suggested=_md_cell(item.get("suggested_headword", "")),
                    count=_md_cell(item.get("citing_count", 0)),
                    conf=_md_cell(item.get("confidence", "")),
                    dist=_md_cell(item.get("distance", "")),
                )
            )
        lines.append("")

    broken = graph.get("broken_refs") or []
    lines.append("## Broken Cross-References")
    lines.append("")
    truncated = int(summary.get("truncated_broken_refs", 0) or 0)
    if truncated > 0:
        lines.append(
            f"_{truncated} additional broken reference(s) not shown._"
        )
        lines.append("")
    if broken:
        lines.append("| Source | Marker | Target | Suggestions |")
        lines.append("| --- | --- | --- | --- |")
        for ref in broken:
            suggestions = ref.get("suggestions") or []
            rendered = ", ".join(
                f"{s.get('headword', '')} ({s.get('distance', '')})"
                for s in suggestions
            )
            lines.append(
                "| {source} | {marker} | {target} | {sug} |".format(
                    source=_md_cell(ref.get("source_headword", "")),
                    marker=_md_cell(ref.get("marker", "")),
                    target=_md_cell(ref.get("raw_target", "")),
                    sug=_md_cell(rendered or "—"),
                )
            )
    else:
        lines.append("_No broken cross-references._")
    lines.append("")
    return "\n".join(lines)
