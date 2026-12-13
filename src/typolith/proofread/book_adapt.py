"""Book-specific correction lexicon learned from verified user edits."""

from __future__ import annotations

import datetime
import difflib
import json
import os
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.engines.decoder import BlendedCharLM, CharNgramLM
from typolith.ir.models import ColorSpan
from typolith.proofread.clusters import tokenize_words
from typolith.proofread.edit_journal import begin_journal_op, snapshot_line_full
from typolith.proofread.live_book_safety import (
    check_homograph_guard,
    compute_rejected_words,
    evaluate_word_rule_stats,
    load_keep_as_is_signals,
)

BOOK_LM_FILENAME = "book.charlm.json.gz"
BOOK_LM_META_FILENAME = "book.charlm.meta.json"
DEFAULT_BOOK_LM_MIN_PAGES = 5
DEFAULT_BOOK_LM_WEIGHT = 0.45

BOOK_ADAPTER_FILENAME = "book.optical_adapter.npz"
BOOK_ADAPTER_META_FILENAME = "book.optical_adapter.meta.json"
DEFAULT_BOOK_ADAPTER_MIN_LINES = 8
DEFAULT_BOOK_ADAPTER_MAX_LINES = 320

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def _levenshtein(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la

    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        ch_b = b[j - 1]
        cur = [j]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == ch_b else 1
            cur.append(min(cur[i - 1] + 1, prev[i] + 1, prev[i - 1] + cost))
        prev = cur
    return prev[la]


def _adjust_styles_for_replacement(
    styles: list[ColorSpan],
    start: int,
    end: int,
    repl_len: int,
    new_text_len: int,
) -> list[ColorSpan]:
    """Shift and clamp inline ``ColorSpan`` offsets after replacing ``[start, end)``."""
    if not styles:
        return []
    delta = repl_len - (end - start)
    updated: list[ColorSpan] = []
    for sp in styles:
        sp_end = sp.offset + sp.length
        if sp_end <= start:
            new_start, new_end = sp.offset, sp_end
        elif sp.offset >= end:
            new_start, new_end = sp.offset + delta, sp_end + delta
        else:
            new_start = sp.offset if sp.offset < start else start
            new_end = (sp_end + delta) if sp_end >= end else min(sp_end, start + repl_len)
        new_start = max(0, min(new_text_len, new_start))
        new_end = max(0, min(new_text_len, new_end))
        if new_end > new_start:
            updated.append(
                ColorSpan(
                    offset=new_start,
                    length=new_end - new_start,
                    color=sp.color,
                    kind=sp.kind,
                )
            )
    return updated


def learn_book_lexicon(
    project: TypolithProject,
    *,
    min_verified_pages: int = 3,
    min_count: int = 2,
    min_precision: float = 0.85,
    max_preview_matches: int = 120,
) -> dict[str, Any]:
    """Learn high-precision word replacements from verified edits and preview unverified hits."""
    if min_verified_pages < 1:
        raise ValueError("min_verified_pages must be >= 1")
    if min_count < 1:
        raise ValueError("min_count must be >= 1")
    if not (0.0 < min_precision <= 1.0):
        raise ValueError("min_precision must be in (0.0, 1.0]")

    verified_pages = 0
    verified_lines_with_optical = 0
    unchanged_counts: dict[str, int] = defaultdict(int)
    repl_counts: dict[tuple[str, str], int] = defaultdict(int)
    examples_by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)

    verified_vocab: set[str] = set()
    dismissals = load_keep_as_is_signals(project)
    rejected_words = compute_rejected_words(
        [
            {"src": str(w), "count": int(c), "unchanged_count": 0}
            for w, c in dismissals["by_original"].items()
        ]
    )

    loaded_pages = []
    for pid in project.manifest.pages:
        page = project.get_page(pid)
        loaded_pages.append(page)
        page_has_verified = False
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if ln.status != "verified" or not ln.text.strip():
                    continue
                page_has_verified = True
                ver_toks = [
                    tok
                    for tok, _s, _e in tokenize_words(unicodedata.normalize("NFC", ln.text))
                ]
                verified_vocab.update(ver_toks)
                if getattr(ln, "last_edit_origin", None) in {"live", "canon", "lexicon", "quick"}:
                    continue
                baseline_text = ln.baseline_ocr
                if baseline_text is None or not baseline_text.strip():
                    baseline_text = next(
                        (
                            h.text
                            for h in ln.hypotheses
                            if h.source == "optical" and h.text.strip()
                        ),
                        None,
                    )
                if baseline_text is None or not baseline_text.strip():
                    continue
                verified_lines_with_optical += 1
                opt_toks = [
                    tok
                    for tok, _s, _e in tokenize_words(
                        unicodedata.normalize("NFC", baseline_text)
                    )
                ]
                sm = difflib.SequenceMatcher(a=opt_toks, b=ver_toks, autojunk=False)
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag == "equal":
                        for tok in opt_toks[i1:i2]:
                            unchanged_counts[tok] += 1
                    elif tag == "replace" and (i2 - i1) == (j2 - j1):
                        for src, dst in zip(opt_toks[i1:i2], ver_toks[j1:j2]):
                            if src == dst or len(src) < 2 or len(dst) < 2:
                                continue
                            if _levenshtein(src, dst) > max(3, len(src) // 2):
                                continue
                            pair = (src, dst)
                            repl_counts[pair] += 1
                            ex_list = examples_by_pair[pair]
                            if len(ex_list) < 5:
                                ex_list.append({"page_id": page.id, "line_id": ln.id})
        if page_has_verified:
            verified_pages += 1

    repl_by_src: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (src, dst), cnt in repl_counts.items():
        repl_by_src[src].append((dst, cnt))

    raw_rules: list[dict[str, Any]] = []
    for src, candidates in repl_by_src.items():
        candidates.sort(key=lambda item: (-item[1], item[0]))
        best_dst, best_cnt = candidates[0]
        total_repl_for_src = sum(c for _d, c in candidates)
        kept_cnt = unchanged_counts.get(src, 0)
        total_seen = kept_cnt + total_repl_for_src
        if total_seen <= 0:
            continue
        precision = best_cnt / total_seen
        if src in rejected_words:
            continue
        blocked, _reason = check_homograph_guard(
            src, best_dst, verified_vocab=verified_vocab
        )
        if blocked:
            continue
        dismissed_cnt = int(dismissals["by_pair"].get((src, best_dst), 0)) + int(
            dismissals["by_pair"].get((src, ""), 0)
        )
        try:
            stats = evaluate_word_rule_stats(
                count=best_cnt,
                unchanged_count=kept_cnt,
                dismissed_count=dismissed_cnt,
                min_count=min_count,
                min_precision=min_precision,
            )
        except TypeError:
            stats = evaluate_word_rule_stats(
                count=best_cnt,
                unchanged_count=kept_cnt,
                dismissed_count=dismissed_cnt,
            )
        accepted = bool(stats["is_strong"]) or (
            kept_cnt + dismissed_cnt == 0
            and best_cnt >= min_count
            and float(stats["beta_lb"]) >= 0.40
            and float(stats["precision"]) >= min_precision
        )
        if not accepted:
            continue
        raw_rules.append(
            {
                "src": src,
                "dst": best_dst,
                "count": best_cnt,
                "unchanged_count": kept_cnt,
                "precision": round(precision, 4),
                "wilson_lb": stats["wilson_lb"],
                "beta_lb": stats["beta_lb"],
                "unverified_hits": 0,
                "examples": examples_by_pair[(src, best_dst)],
            }
        )

    raw_rules.sort(key=lambda r: (-r["count"], -r["precision"], r["src"]))
    rule_map = {r["src"]: r["dst"] for r in raw_rules}
    rule_by_src = {r["src"]: r for r in raw_rules}

    matches: list[dict[str, Any]] = []
    total_matches = 0
    if rule_map:
        for page in loaded_pages:
            for reg in sorted(page.regions, key=lambda r: r.reading_order):
                for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                    if ln.status == "verified" or not ln.text:
                        continue
                    norm_text = unicodedata.normalize("NFC", ln.text)
                    hits = [
                        (start, end, tok, rule_map[tok])
                        for tok, start, end in tokenize_words(norm_text)
                        if tok in rule_map
                    ]
                    if not hits:
                        continue
                    total_matches += 1
                    applied_rules: list[dict[str, str]] = []
                    seen_pairs: set[tuple[str, str]] = set()
                    buf = norm_text
                    for start, end, tok, repl in reversed(hits):
                        buf = buf[:start] + repl + buf[end:]
                        rule_by_src[tok]["unverified_hits"] += 1
                        pair = (tok, repl)
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            applied_rules.append({"src": tok, "dst": repl})
                    applied_rules.reverse()
                    after_text = unicodedata.normalize("NFC", buf)
                    if len(matches) < max_preview_matches:
                        matches.append(
                            {
                                "page_id": page.id,
                                "page_index": page.index,
                                "line_id": ln.id,
                                "before": norm_text,
                                "after": after_text,
                                "applied_rules": applied_rules,
                            }
                        )

    return {
        "ready": verified_pages >= min_verified_pages,
        "min_verified_pages": min_verified_pages,
        "verified_pages": verified_pages,
        "verified_lines_with_optical": verified_lines_with_optical,
        "rules_count": len(raw_rules),
        "rules": raw_rules,
        "total_matches": total_matches,
        "matches": matches,
        "truncated_matches": max(0, total_matches - len(matches)),
    }


def apply_book_lexicon(
    project: TypolithProject,
    *,
    rules: list[tuple[str, str]] | None = None,
    page_ids: list[str] | None = None,
    min_verified_pages: int = 3,
    min_count: int = 2,
    min_precision: float = 0.85,
) -> dict[str, Any]:
    """Apply learned or selected word replacement rules strictly to unverified lines."""
    if rules is None:
        learned = learn_book_lexicon(
            project,
            min_verified_pages=min_verified_pages,
            min_count=min_count,
            min_precision=min_precision,
        )
        raw_pairs = [(r["src"], r["dst"]) for r in learned["rules"]]
    else:
        raw_pairs = list(rules)

    rule_map: dict[str, str] = {}
    for src, dst in raw_pairs:
        s_norm = unicodedata.normalize("NFC", src.strip())
        d_norm = unicodedata.normalize("NFC", dst.strip())
        if not s_norm or not d_norm or s_norm == d_norm:
            continue
        if rules is not None:
            blocked, _reason = check_homograph_guard(s_norm, d_norm, verified_vocab=None)
            if blocked:
                continue
        rule_map[s_norm] = d_norm

    known_pages = set(project.manifest.pages)
    if page_ids is not None:
        for pid in page_ids:
            if pid not in known_pages:
                raise KeyError(f"Unknown page_id: {pid}")
        targets = list(page_ids)
    else:
        targets = list(project.manifest.pages)

    from typolith.storage.project import _shift_spans_after_replace

    pages_changed = 0
    lines_changed = 0
    occurrences_replaced = 0
    skipped_verified = 0
    op_id: str | None = None
    journal_entries: list[dict[str, Any]] = []
    dirty_pages: list[Any] = []

    if rule_map:
        with project._lock:
            for pid in targets:
                page = project.get_page(pid)
                page_dirty = False
                for reg in page.regions:
                    for ln in reg.lines:
                        if not ln.text:
                            continue
                        norm_text = unicodedata.normalize("NFC", ln.text)
                        hits = [
                            (start, end, rule_map[tok])
                            for tok, start, end in tokenize_words(norm_text)
                            if tok in rule_map
                        ]
                        if not hits:
                            continue
                        if ln.status == "verified":
                            skipped_verified += 1
                            continue
                        cur_styles = list(ln.styles)
                        cur_reviews = list(ln.review_spans)
                        buf = norm_text
                        for start, end, repl in reversed(hits):
                            buf = buf[:start] + repl + buf[end:]
                            cur_styles, cur_reviews = _shift_spans_after_replace(
                                cur_styles,
                                cur_reviews,
                                start=start,
                                end=end,
                                replacement_len=len(repl),
                                drop_span_idx=-1,
                            )
                        new_text = unicodedata.normalize("NFC", buf)
                        journal_entries.append(
                            snapshot_line_full(page.id, ln, after_text=new_text)
                        )
                        if ln.baseline_ocr is None:
                            ln.baseline_ocr = norm_text
                        ln.last_edit_origin = "lexicon"
                        ln.text = new_text
                        ln.styles = cur_styles
                        ln.review_spans = cur_reviews
                        page_dirty = True
                        lines_changed += 1
                        occurrences_replaced += len(hits)
                if page_dirty:
                    dirty_pages.append(page)

            if journal_entries:
                op_id = begin_journal_op(
                    project,
                    origin="lexicon",
                    entries=journal_entries,
                    label="apply_book_lexicon",
                )
            for page in dirty_pages:
                project.save_page(page)
                pages_changed += 1

    return {
        "op_id": op_id,
        "rules_applied": len(rule_map),
        "pages_changed": pages_changed,
        "lines_changed": lines_changed,
        "occurrences_replaced": occurrences_replaced,
        "skipped_verified": skipped_verified,
        "stats": project.index.get_stats(),
    }


def _book_lm_paths(project: TypolithProject) -> tuple[Path, Path]:
    models_dir = project.root / "models"
    return models_dir / BOOK_LM_FILENAME, models_dir / BOOK_LM_META_FILENAME


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(raw)
    try:
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _collect_verified_book_lines(project: TypolithProject) -> tuple[int, list[str]]:
    verified_pages = 0
    lines: list[str] = []
    for pid in project.manifest.pages:
        page = project.get_page(pid)
        page_has_verified = False
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if ln.status != "verified":
                    continue
                norm = unicodedata.normalize("NFC", ln.text).strip()
                if not norm:
                    continue
                page_has_verified = True
                lines.append(norm)
        if page_has_verified:
            verified_pages += 1
    return verified_pages, lines


def get_book_lm_status(
    project: TypolithProject,
    *,
    min_verified_pages: int = DEFAULT_BOOK_LM_MIN_PAGES,
) -> dict[str, Any]:
    """Return adaptive book language model readiness, metadata, and file status."""
    verified_pages, lines = _collect_verified_book_lines(project)
    lm_path, meta_path = _book_lm_paths(project)
    exists = lm_path.is_file()
    size_bytes = lm_path.stat().st_size if exists else 0

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}

    enabled = bool(exists and meta.get("enabled", True))
    return {
        "exists": exists,
        "enabled": enabled,
        "ready_to_train": verified_pages >= min_verified_pages,
        "min_verified_pages": int(min_verified_pages),
        "verified_pages": verified_pages,
        "verified_lines": len(lines),
        "trained_at": meta.get("trained_at"),
        "trained_pages": int(meta.get("trained_pages", 0)) if exists else 0,
        "trained_lines": int(meta.get("trained_lines", 0)) if exists else 0,
        "order": int(meta.get("order", 5)) if exists else 5,
        "min_count": int(meta.get("min_count", 2)) if exists else 2,
        "vocab_size": int(meta.get("vocab_size", 0)) if exists else 0,
        "book_weight": float(meta.get("book_weight", DEFAULT_BOOK_LM_WEIGHT)) if exists else DEFAULT_BOOK_LM_WEIGHT,
        "size_bytes": size_bytes,
        "path": str(lm_path) if exists else None,
    }


def train_book_char_lm(
    project: TypolithProject,
    *,
    min_verified_pages: int = DEFAULT_BOOK_LM_MIN_PAGES,
    order: int = 5,
    min_count: int = 2,
    book_weight: float = DEFAULT_BOOK_LM_WEIGHT,
    force: bool = False,
) -> dict[str, Any]:
    """Train and persist an adaptive book-specific CharNgramLM from verified pages."""
    if min_verified_pages < 1:
        raise ValueError("min_verified_pages must be >= 1")
    if not (0.0 <= book_weight <= 1.0):
        raise ValueError("book_weight must be in [0.0, 1.0]")

    verified_pages, lines = _collect_verified_book_lines(project)
    if not lines:
        raise ValueError("No verified lines available to build a book language model")
    if verified_pages < min_verified_pages and not (force and len(lines) >= 10):
        raise ValueError(
            f"Need at least {min_verified_pages} verified pages (got {verified_pages}); "
            "or verify at least 10 lines and pass force=True."
        )

    lm = CharNgramLM.train_from_texts(
        lines,
        order=max(2, min(8, int(order))),
        min_count=max(1, int(min_count)),
        normalize_unicode="NFC",
    )
    lm_path, meta_path = _book_lm_paths(project)
    lm_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=lm_path.parent, prefix=f".{lm_path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_lm = Path(tf.name)
    try:
        lm.save(tmp_lm)
        os.replace(tmp_lm, lm_path)
    except BaseException:
        if tmp_lm.exists():
            tmp_lm.unlink()
        raise

    meta_payload = {
        "version": 1,
        "enabled": True,
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "trained_pages": verified_pages,
        "trained_lines": len(lines),
        "order": lm.order,
        "min_count": lm.min_count,
        "vocab_size": lm.vocab_size,
        "book_weight": round(float(book_weight), 4),
    }
    _atomic_write_json(meta_path, meta_payload)
    return get_book_lm_status(project, min_verified_pages=min_verified_pages)


def set_book_lm_enabled(project: TypolithProject, enabled: bool) -> dict[str, Any]:
    """Enable or disable a previously trained adaptive book language model."""
    lm_path, meta_path = _book_lm_paths(project)
    if not lm_path.is_file():
        raise FileNotFoundError("Book language model has not been built yet")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}
    meta["enabled"] = bool(enabled)
    _atomic_write_json(meta_path, meta)
    return get_book_lm_status(project)


def delete_book_char_lm(project: TypolithProject) -> dict[str, Any]:
    """Remove persisted adaptive book language model and metadata files."""
    lm_path, meta_path = _book_lm_paths(project)
    for fp in (lm_path, meta_path):
        if fp.is_file():
            fp.unlink()
    return get_book_lm_status(project)


def load_active_book_lm(project: TypolithProject) -> tuple[CharNgramLM, float] | None:
    """Return ``(CharNgramLM, book_weight)`` if a trained book LM exists and is enabled."""
    lm_path, meta_path = _book_lm_paths(project)
    if not lm_path.is_file():
        return None
    enabled = True
    weight = DEFAULT_BOOK_LM_WEIGHT
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                enabled = bool(meta.get("enabled", True))
                weight = float(meta.get("book_weight", DEFAULT_BOOK_LM_WEIGHT))
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    if not enabled:
        return None
    try:
        lm = CharNgramLM.load(lm_path)
    except Exception:
        return None
    return lm, max(0.0, min(1.0, weight))


def _book_adapter_paths(project: TypolithProject) -> tuple[Path, Path]:
    models_dir = project.root / "models"
    return models_dir / BOOK_ADAPTER_FILENAME, models_dir / BOOK_ADAPTER_META_FILENAME


def _collect_verified_lines_detailed(
    project: TypolithProject,
    *,
    exclude_page_ids: set[str] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    excluded = set(exclude_page_ids or set())
    verified_pages = 0
    items: list[dict[str, Any]] = []
    for pid in project.manifest.pages:
        if pid in excluded:
            continue
        try:
            page = project.get_page(pid)
        except Exception:
            continue
        page_has_verified = False
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if ln.status != "verified":
                    continue
                norm_ver = unicodedata.normalize("NFC", ln.text or "").strip()
                if not norm_ver:
                    continue
                page_has_verified = True
                opt = next(
                    (h for h in ln.hypotheses if h.source == "optical" and h.text.strip()),
                    None,
                )
                norm_opt = unicodedata.normalize("NFC", opt.text).strip() if opt is not None else None
                is_corrected = bool(norm_opt is not None and norm_ver != norm_opt)
                items.append(
                    {
                        "page_id": page.id,
                        "line_id": ln.id,
                        "line": ln,
                        "text": norm_ver,
                        "is_corrected": is_corrected,
                    }
                )
        if page_has_verified:
            verified_pages += 1
    return verified_pages, items


def _uniform_subsample(seq: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or not seq:
        return []
    if len(seq) <= limit:
        return list(seq)
    if limit == 1:
        return [seq[0]]
    n = len(seq)
    picked: list[dict[str, Any]] = []
    seen_idx: set[int] = set()
    for step in range(limit):
        idx = int((step * (n - 1)) // (limit - 1))
        if idx not in seen_idx:
            seen_idx.add(idx)
            picked.append(seq[idx])
    return picked


def _select_prioritized_lines(items: list[dict[str, Any]], max_lines: int) -> list[dict[str, Any]]:
    if max_lines <= 0 or not items:
        return []
    if len(items) <= max_lines:
        return list(items)
    corrected = [it for it in items if it.get("is_corrected")]
    clean = [it for it in items if not it.get("is_corrected")]
    chosen_corr = _uniform_subsample(corrected, max_lines)
    rem = max(0, max_lines - len(chosen_corr))
    chosen_clean = _uniform_subsample(clean, rem) if rem > 0 else []
    selected_ids = {(it["page_id"], it["line_id"]) for it in chosen_corr} | {
        (it["page_id"], it["line_id"]) for it in chosen_clean
    }
    return [it for it in items if (it["page_id"], it["line_id"]) in selected_ids]


def _model_fingerprint_from_path(model_path: str | Path | None) -> dict[str, Any] | None:
    if not model_path:
        return None
    p = Path(model_path)
    if not p.is_file():
        return None
    from typolith.engines.optical import OnnxModelMeta, compute_alphabet_sha, resolve_model_meta_path

    meta_p = resolve_model_meta_path(p)
    if not meta_p.is_file():
        return None
    try:
        meta = OnnxModelMeta.model_validate_json(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return {
        "model_name": p.name,
        "vocab_size": len(meta.alphabet),
        "blank_index": int(meta.blank_index),
        "alphabet_sha": compute_alphabet_sha(meta.alphabet),
    }


def get_book_adapter_status(
    project: TypolithProject,
    *,
    model_path: str | Path | None = None,
    min_verified_lines: int = DEFAULT_BOOK_ADAPTER_MIN_LINES,
) -> dict[str, Any]:
    """Return persisted book optical adapter readiness, metrics, and compatibility."""
    verified_pages, items = _collect_verified_lines_detailed(project)
    corrected_lines = sum(1 for it in items if it.get("is_corrected"))
    adapter_path, meta_path = _book_adapter_paths(project)
    exists = adapter_path.is_file()
    size_bytes = adapter_path.stat().st_size if exists else 0

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}

    enabled = bool(exists and meta.get("enabled", True))
    compatible: bool | None = None
    if exists and model_path:
        fp = _model_fingerprint_from_path(model_path)
        if fp is not None:
            saved_sha = meta.get("alphabet_sha")
            saved_vocab = meta.get("vocab_size")
            saved_blank = meta.get("blank_index")
            compatible = bool(
                (saved_sha is None or str(saved_sha) == str(fp["alphabet_sha"]))
                and (saved_vocab is None or int(saved_vocab) == int(fp["vocab_size"]))
                and (saved_blank is None or int(saved_blank) == int(fp["blank_index"]))
            )

    trained_lines = int(meta.get("trained_lines", 0)) if exists else 0
    stale_new_verified_lines = max(0, len(items) - trained_lines) if exists else 0
    return {
        "exists": exists,
        "enabled": enabled,
        "compatible": compatible,
        "ready_to_train": len(items) >= int(min_verified_lines),
        "min_verified_lines": int(min_verified_lines),
        "verified_pages": verified_pages,
        "verified_lines": len(items),
        "corrected_lines": corrected_lines,
        "stale_new_verified_lines": stale_new_verified_lines,
        "trained_at": meta.get("trained_at") if exists else None,
        "trained_pages": int(meta.get("trained_pages", 0)) if exists else 0,
        "trained_lines": trained_lines,
        "trained_corrected_lines": int(meta.get("trained_corrected_lines", 0)) if exists else 0,
        "trained_page_ids": list(meta.get("trained_page_ids", [])) if exists else [],
        "model_name": meta.get("model_name") if exists else None,
        "alphabet_sha": meta.get("alphabet_sha") if exists else None,
        "calibrated": bool(meta.get("calibrated", False)) if exists else False,
        "safety_passed": bool(meta.get("safety_passed", True)) if exists else True,
        "safety_gated_noop": bool(meta.get("safety_gated_noop", False)) if exists else False,
        "base_cer_pct": meta.get("base_cer_pct") if exists else None,
        "adapted_cer_pct": meta.get("adapted_cer_pct") if exists else None,
        "cer_delta_pct": meta.get("cer_delta_pct") if exists else None,
        "selected_lambda": meta.get("selected_lambda") if exists else None,
        "selected_alpha": meta.get("selected_alpha") if exists else None,
        "active_classes": int(meta.get("active_classes", 0)) if exists else 0,
        "total_frames": int(meta.get("total_frames", 0)) if exists else 0,
        "error_frames": int(meta.get("error_frames", 0)) if exists else 0,
        "size_bytes": size_bytes,
        "path": str(adapter_path) if exists else None,
    }


def train_book_optical_adapter(
    project: TypolithProject,
    *,
    model_path: str | Path,
    backend: str = "auto",
    device: str = "auto",
    power_mode: str = "normal",
    min_verified_lines: int = DEFAULT_BOOK_ADAPTER_MIN_LINES,
    max_lines: int = DEFAULT_BOOK_ADAPTER_MAX_LINES,
    rubric_preprocess: str = "auto",
    normalize_dark: bool = False,
    restore_scan: str = "off",
    engine: Any | None = None,
) -> dict[str, Any]:
    """Fit, calibrate, and persist a book optical adapter from verified project lines."""
    from PIL import Image

    from typolith.engines.cascade_12in1 import BookAdapterSample, fit_and_calibrate_book_adapter
    from typolith.engines.optical import dewarp_baseline_crop, load_optical_engine

    if min_verified_lines < 1:
        raise ValueError("min_verified_lines must be >= 1")
    _, items = _collect_verified_lines_detailed(project)
    if len(items) < int(min_verified_lines):
        raise ValueError(
            f"Need at least {min_verified_lines} verified lines (got {len(items)}) to adapt optical recognition."
        )

    eff_engine = engine or load_optical_engine(
        model_path=Path(model_path),
        backend=backend,
        power_mode=power_mode,  # type: ignore[arg-type]
        device=device,
    )
    if not getattr(eff_engine, "has_enc_feat_output", False) or getattr(eff_engine, "book_adapter", None) is None:
        raise ValueError("Selected model does not support optical book adaptation.")

    selected = _select_prioritized_lines(items, max(int(min_verified_lines), int(max_lines)))
    by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in selected:
        by_page[it["page_id"]].append(it)

    samples: list[BookAdapterSample] = []
    trained_page_ids: list[str] = []
    for pid, page_items in by_page.items():
        img_path = project.effective_page_image_path(pid)
        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")
            rgb_img.load()
        page_used = False
        for it in page_items:
            crop, _ = dewarp_baseline_crop(rgb_img, it["line"])
            extracted = eff_engine.extract_teacher_features_for_crop(
                crop,
                rubric_preprocess=rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
            )
            if extracted is None:
                continue
            lg_2d, ef_2d = extracted
            samples.append(
                BookAdapterSample(
                    enc_feat=ef_2d,
                    base_logits=lg_2d,
                    text=it["text"],
                    line_id=f"{pid}:{it['line_id']}",
                    is_corrected=bool(it.get("is_corrected", False)),
                )
            )
            page_used = True
        if page_used:
            trained_page_ids.append(pid)

    if len(samples) < int(min_verified_lines):
        raise ValueError(
            f"Only {len(samples)} verified line(s) could be aligned for optical adaptation (need {min_verified_lines})."
        )

    adapter, report = fit_and_calibrate_book_adapter(
        samples,
        vocab_size=len(eff_engine.meta.alphabet),
        alphabet=eff_engine.meta.alphabet,
        blank_index=eff_engine.meta.blank_index,
        normalize_unicode=eff_engine.meta.normalize_unicode,
    )
    eff_engine._book_adapter = adapter

    adapter_path, meta_path = _book_adapter_paths(project)
    fp = eff_engine.model_adapter_fingerprint()
    extra_meta = {
        **fp,
        "trained_page_ids": trained_page_ids,
        "trained_lines": int(report["total_lines"]),
        "trained_corrected_lines": int(report["corrected_lines"]),
    }
    eff_engine.save_book_adapter_file(adapter_path, extra_meta=extra_meta)

    meta_payload = {
        "version": 1,
        "enabled": True,
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "trained_pages": len(trained_page_ids),
        "trained_page_ids": trained_page_ids,
        "trained_lines": int(report["total_lines"]),
        "trained_corrected_lines": int(report["corrected_lines"]),
        **fp,
        **report,
    }
    _atomic_write_json(meta_path, meta_payload)
    return get_book_adapter_status(
        project,
        model_path=model_path,
        min_verified_lines=min_verified_lines,
    )


def set_book_adapter_enabled(project: TypolithProject, enabled: bool) -> dict[str, Any]:
    """Enable or disable a previously trained optical book adapter."""
    adapter_path, meta_path = _book_adapter_paths(project)
    if not adapter_path.is_file():
        raise FileNotFoundError("Book optical adapter has not been built yet")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}
    meta["enabled"] = bool(enabled)
    _atomic_write_json(meta_path, meta)
    return get_book_adapter_status(project)


def delete_book_optical_adapter(project: TypolithProject) -> dict[str, Any]:
    """Remove persisted optical book adapter and metadata files."""
    adapter_path, meta_path = _book_adapter_paths(project)
    for fp in (adapter_path, meta_path):
        if fp.is_file():
            fp.unlink()
    return get_book_adapter_status(project)


def load_active_book_adapter_path(project: TypolithProject) -> tuple[Path, dict[str, Any]] | None:
    """Return ``(adapter_path, meta)`` if a book optical adapter exists and is enabled."""
    adapter_path, meta_path = _book_adapter_paths(project)
    if not adapter_path.is_file():
        return None
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}
    if not bool(meta.get("enabled", True)):
        return None
    return adapter_path, meta


def _is_manually_edited_line(ln: Any) -> bool:
    """Return True when a line carries an explicit human edit that must survive re-recognition."""
    if getattr(ln, "last_edit_origin", None) == "user":
        return True
    hyps = getattr(ln, "hypotheses", None) or []
    if any(getattr(h, "source", None) == "manual" for h in hyps):
        return True
    baseline = getattr(ln, "baseline_ocr", None)
    if baseline is None:
        baseline = next(
            (
                h.text
                for h in hyps
                if getattr(h, "source", None) == "optical" and h.text.strip()
            ),
            None,
        )
    if baseline is not None:
        cur = unicodedata.normalize("NFC", str(getattr(ln, "text", "") or ""))
        if cur != unicodedata.normalize("NFC", str(baseline)):
            return True
    return False


def run_book_self_adaptation(
    project: TypolithProject,
    *,
    model_path: str | Path | None = None,
    backend: str = "auto",
    device: str = "auto",
    power_mode: str = "normal",
    train_optical: bool = True,
    train_lm: bool = True,
    refine_flagged: bool = False,
    page_ids: list[str] | None = None,
    review_strictness: str | float | None = None,
    low_conf_threshold: float = 0.85,
    detect_rubric: bool = True,
    rubric_preprocess: str = "auto",
    normalize_dark: bool = False,
    restore_scan: str | None = None,
) -> dict[str, Any]:
    """Run unified 1-click book adaptation: optical calibration + book LM + lexicon + optional flagged re-check."""
    from PIL import Image

    from typolith.engines.lex_checker import DocumentLexiconPrior
    from typolith.engines.optical import load_optical_engine
    from typolith.engines.preprocess import DEFAULT_RESTORE_MODE
    from typolith.storage.project import _accepts_kwarg, _line_snapshot

    resolved_model = Path(model_path) if model_path else None
    engine: Any | None = None
    if resolved_model is not None and (train_optical or refine_flagged):
        engine = load_optical_engine(
            model_path=resolved_model,
            backend=backend,
            power_mode=power_mode,  # type: ignore[arg-type]
            device=device,
        )

    optical_skipped_reason: str | None = None
    if train_optical:
        if resolved_model is None or engine is None:
            optical_skipped_reason = "No local optical model selected"
            optical_status = get_book_adapter_status(project)
        else:
            try:
                optical_status = train_book_optical_adapter(
                    project,
                    model_path=resolved_model,
                    backend=backend,
                    device=device,
                    power_mode=power_mode,
                    rubric_preprocess=rubric_preprocess,
                    normalize_dark=normalize_dark,
                    restore_scan=restore_scan if (restore_scan and restore_scan != "off") else "off",
                    engine=engine,
                )
            except ValueError as exc:
                optical_skipped_reason = str(exc)
                optical_status = get_book_adapter_status(project, model_path=resolved_model)
    else:
        optical_status = get_book_adapter_status(project, model_path=resolved_model)

    lm_skipped_reason: str | None = None
    if train_lm:
        _, verified_lines = _collect_verified_book_lines(project)
        if len(verified_lines) >= 10:
            try:
                book_lm_status = train_book_char_lm(project, force=True)
            except ValueError as exc:
                lm_skipped_reason = str(exc)
                book_lm_status = get_book_lm_status(project)
        else:
            lm_skipped_reason = f"Need at least 10 verified lines to build book language model (got {len(verified_lines)})."
            book_lm_status = get_book_lm_status(project)
    else:
        book_lm_status = get_book_lm_status(project)

    lex_preview = learn_book_lexicon(project, min_verified_pages=1, min_count=2, min_precision=0.85)
    lex_summary = {
        "ready": bool(lex_preview.get("ready")),
        "rules_count": int(lex_preview.get("rules_count", 0)),
        "total_matches": int(lex_preview.get("total_matches", 0)),
    }

    refinement: dict[str, int] | None = None
    if refine_flagged:
        if engine is None:
            raise ValueError("An optical model is required to refine flagged lines.")
        if getattr(engine, "book_adapter", None) is not None and not engine.book_adapter.is_ready:
            project._warm_start_book_adapter(engine)

        full_doc_prior = DocumentLexiconPrior()
        all_pages = []
        for existing_pid in project.manifest.pages:
            try:
                ex_pg = project.get_page(existing_pid)
                all_pages.append(ex_pg)
                full_doc_prior.observe_page(ex_pg)
                for reg in ex_pg.regions:
                    for ln in reg.lines:
                        if ln.status == "ok" and ln.text and ln.conf is not None:
                            full_doc_prior.observe_line(
                                ln.text,
                                float(ln.conf),
                                float(ln.conf),
                                verified=False,
                            )
            except Exception:
                continue

        extra_lm: dict[str, Any] = {}
        active_book_lm = load_active_book_lm(project)
        if active_book_lm is not None and _accepts_kwarg(engine.recognize_lines, "char_lm_override"):
            book_lm, book_weight = active_book_lm
            base_lm = getattr(engine, "char_lm", None)
            extra_lm["char_lm_override"] = (
                BlendedCharLM(base_lm, book_lm, book_weight) if base_lm is not None else book_lm
            )

        supports_only_ids = _accepts_kwarg(engine.recognize_lines, "only_line_ids")
        supports_doc_prior = _accepts_kwarg(engine.recognize_lines, "doc_prior")
        supports_page_img = _accepts_kwarg(engine.recognize_lines, "page_image")
        supports_fast_draft = _accepts_kwarg(engine.recognize_lines, "fast_draft")
        supports_review_strictness = _accepts_kwarg(engine.recognize_lines, "review_strictness")
        supports_book_m7 = _accepts_kwarg(engine.recognize_lines, "book_m7_context")
        book_m7_context = None
        if all_pages and supports_book_m7:
            from typolith.engines.book_m7_arbiter import build_book_m7_context_from_pages

            eng_meta = getattr(engine, "meta", None)
            norm_u = str(getattr(eng_meta, "normalize_unicode", "NFC") or "NFC")
            book_m7_context = build_book_m7_context_from_pages(
                all_pages,
                normalize_unicode=norm_u,
                override_book_lm=active_book_lm[0] if active_book_lm is not None else None,
                override_book_weight=active_book_lm[1] if active_book_lm is not None else None,
            )
            if not bool(getattr(book_m7_context, "active", True)):
                book_m7_context = None
        eff_restore = DEFAULT_RESTORE_MODE if restore_scan is None else restore_scan
        target_ids = list(page_ids) if page_ids is not None else list(project.manifest.pages)

        pages_touched = 0
        lines_refined = 0
        lines_resolved = 0
        still_flagged = 0
        skipped_manual = 0
        for pid in target_ids:
            pg = project.get_page(pid)
            all_lines = [ln for reg in pg.regions for ln in reg.lines]
            flagged_ids: set[str] = set()
            for ln in all_lines:
                if ln.status not in ("disagree", "low_conf"):
                    continue
                if _is_manually_edited_line(ln):
                    skipped_manual += 1
                else:
                    flagged_ids.add(ln.id)
            if not flagged_ids:
                continue
            pages_touched += 1
            lines_refined += len(flagged_ids)
            xml_mtime_before = project._xml_mtime(pid)
            snapshot = _line_snapshot(pg)
            p_restore = eff_restore
            enh_info = project.page_enhance_info(pid)
            if enh_info["enhanced"] and p_restore == "neural" and enh_info.get("mode") == "deep":
                p_restore = "off"
            kw: dict[str, Any] = {**extra_lm}
            if p_restore != "off":
                kw["restore_scan"] = p_restore
            if supports_doc_prior:
                kw["doc_prior"] = full_doc_prior
            if supports_fast_draft:
                kw["fast_draft"] = False
            if review_strictness is not None and supports_review_strictness:
                kw["review_strictness"] = review_strictness
            if book_m7_context is not None and supports_book_m7:
                kw["book_m7_context"] = book_m7_context
            if supports_page_img:
                with Image.open(project.effective_page_image_path(pid)) as im:
                    rgb = im.convert("RGB")
                    rgb.load()
                kw["page_image"] = rgb
            if supports_only_ids:
                kw["only_line_ids"] = flagged_ids
                target_input = all_lines
            else:
                target_input = [ln for ln in all_lines if ln.id in flagged_ids]

            refined = engine.recognize_lines(
                image_path=project.effective_page_image_path(pid),
                lines=target_input,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=detect_rubric,
                rubric_preprocess=rubric_preprocess,
                normalize_dark=normalize_dark,
                **kw,
            )
            by_id = {ln.id: ln for ln in refined}
            for reg in pg.regions:
                new_reg_lines = []
                for old_ln in reg.lines:
                    if (
                        old_ln.id in flagged_ids
                        and old_ln.id in by_id
                        and not _is_manually_edited_line(old_ln)
                    ):
                        upd_ln = by_id[old_ln.id]
                        if upd_ln.status in ("ok", "verified"):
                            lines_resolved += 1
                        else:
                            still_flagged += 1
                        if upd_ln.baseline_ocr is None:
                            upd_ln.baseline_ocr = upd_ln.text
                        upd_ln.last_edit_origin = "ocr"
                        new_reg_lines.append(upd_ln)
                    else:
                        new_reg_lines.append(old_ln)
                reg.lines = new_reg_lines
            project._commit_ocr_result(pg, xml_mtime_before, snapshot)

        refinement = {
            "pages_touched": pages_touched,
            "lines_refined": lines_refined,
            "lines_resolved": lines_resolved,
            "still_flagged": still_flagged,
            "skipped_manual": skipped_manual,
        }

    return {
        "optical_adapter": optical_status,
        "optical_skipped_reason": optical_skipped_reason,
        "book_lm": book_lm_status,
        "lm_skipped_reason": lm_skipped_reason,
        "lexicon": lex_summary,
        "refinement": refinement,
        "stats": project.index.get_stats(),
    }
