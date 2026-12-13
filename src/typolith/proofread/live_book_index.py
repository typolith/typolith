"""Incremental per-page signal index and O(1) state stamp cache for live book proofreading."""

from __future__ import annotations

import difflib
import json
import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Mapping

from typolith.engines.book_m7_arbiter import _script_counts, compute_structural_penalty
from typolith.proofread.clusters import tokenize_words
from typolith.proofread.edit_journal import get_latest_line_origins, journal_path
from typolith.proofread.live_book_safety import dismissals_path, load_keep_as_is_signals
from typolith.proofread.pass1_cache import (
    legacy_pass1_cache_path,
    load_pass1_cache,
    pass1_cache_dir,
)

LIVE_SIGNALS_INDEX_FILENAME = "book.live_signals_index.json"
LIVE_STATUS_CACHE_FILENAME = "book.live_status_cache.json"
_INDEX_VERSION = 1
_AUTO_ORIGINS = frozenset({"live", "canon", "lexicon", "quick"})

_INDEX_CACHE: dict[str, dict[str, Any]] = {}
_STATUS_CACHE: dict[str, tuple[str, Any]] = {}


def live_signals_index_path(project: Any) -> Path:
    """Return path to the incremental per-page live signal index."""
    return Path(project.root) / "models" / LIVE_SIGNALS_INDEX_FILENAME


def live_status_cache_path(project: Any) -> Path:
    """Return path to the O(1) cached Live Intelligence status JSON."""
    return Path(project.root) / "models" / LIVE_STATUS_CACHE_FILENAME


def _safe_mtime_ns(path: Path) -> int | None:
    try:
        return int(os.stat(path).st_mtime_ns)
    except OSError:
        return None


def _stat_sig(path: Path, *, want_size: bool) -> tuple[int, ...] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    if want_size:
        return (int(st.st_mtime_ns), int(st.st_size))
    return (int(st.st_mtime_ns),)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _extract_char_edits_nfd(src: str, dst: str) -> list[tuple[str, str, bool]]:
    """Extract compact character/diacritic edit operations between NFC tokens ``src`` and ``dst``."""
    s_nfd = unicodedata.normalize("NFD", src)
    d_nfd = unicodedata.normalize("NFD", dst)
    if s_nfd == d_nfd:
        return []
    sm = difflib.SequenceMatcher(a=s_nfd, b=d_nfd, autojunk=False)
    ops: list[tuple[str, str, bool]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        s_sub = s_nfd[i1:i2]
        d_sub = d_nfd[j1:j2]
        if len(s_sub) > 2 or len(d_sub) > 2:
            continue
        is_comb = all(unicodedata.combining(ch) != 0 for ch in (s_sub + d_sub) if ch)
        ops.append((s_sub, d_sub, is_comb))
    return ops


def _find_optical_baseline_text(line: Any) -> str | None:
    """Return optical baseline text in NFC from line.baseline_ocr or optical hypothesis."""
    base = getattr(line, "baseline_ocr", None)
    if isinstance(base, str) and base.strip():
        return unicodedata.normalize("NFC", base)
    for hyp in getattr(line, "hypotheses", ()) or ():
        if getattr(hyp, "source", None) == "optical" and str(getattr(hyp, "text", "") or "").strip():
            return unicodedata.normalize("NFC", str(hyp.text))
    return None


def _journal_sig(page_origins: Mapping[str, str]) -> str:
    if not page_origins:
        return ""
    return "|".join(f"{lid}={page_origins[lid]}" for lid in sorted(page_origins))


def _extract_page_slice(page: Any, page_origins: Mapping[str, str]) -> dict[str, Any]:
    """Compute local signal counters for one page with exact parity to full extraction."""
    verified_lines = 0
    edited_lines = 0
    unchanged_counts: Counter[str] = Counter()
    repl_counts: Counter[tuple[str, str]] = Counter()
    examples_by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)

    verified_vocab: Counter[str] = Counter()
    user_confirmed_words: Counter[str] = Counter()
    book_vocab: Counter[str] = Counter()
    lm_texts: list[str] = []
    char_confusion_counts: Counter[tuple[str, str, bool]] = Counter()
    char_confusion_examples: dict[tuple[str, str, bool], list[dict[str, str]]] = defaultdict(list)
    nfd_kept_substrings: Counter[str] = Counter()

    all_cyr = 0
    all_lat = 0
    conf_cyr = 0
    conf_lat = 0

    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        for ln in sorted(reg.lines, key=lambda item: item.reading_order):
            if not ln.text or not ln.text.strip():
                continue
            norm_cur = unicodedata.normalize("NFC", ln.text)
            cyr, lat = _script_counts(norm_cur)
            all_cyr += cyr
            all_lat += lat
            if ln.conf is not None and float(ln.conf) >= 0.88:
                conf_cyr += cyr
                conf_lat += lat

            opt_text = _find_optical_baseline_text(ln)
            is_verified = ln.status == "verified"
            eff_origin = getattr(ln, "last_edit_origin", None) or page_origins.get(ln.id)
            is_auto_origin = eff_origin in _AUTO_ORIGINS
            is_edited = bool(opt_text is not None and norm_cur != opt_text and not is_auto_origin)
            if is_verified:
                verified_lines += 1
            if is_edited:
                edited_lines += 1

            cur_toks = [tok for tok, _s, _e in tokenize_words(norm_cur)]

            if is_verified or is_edited:
                lm_weight_rep = 2 if (is_verified and is_edited) else 1
                stripped = norm_cur.strip()
                if len(stripped) >= 6:
                    for _ in range(lm_weight_rep):
                        lm_texts.append(stripped)
                if is_verified:
                    for tok in cur_toks:
                        verified_vocab[tok] += 1
                        user_confirmed_words[tok] += 1
                        book_vocab[tok] += 2

                if opt_text is not None:
                    opt_toks = [tok for tok, _s, _e in tokenize_words(opt_text)]
                    sm = difflib.SequenceMatcher(a=opt_toks, b=cur_toks, autojunk=False)
                    for tag, i1, i2, j1, j2 in sm.get_opcodes():
                        if tag == "equal":
                            for tok in opt_toks[i1:i2]:
                                unchanged_counts[tok] += 1
                                user_confirmed_words[tok] += 1
                                for ch in unicodedata.normalize("NFD", tok):
                                    nfd_kept_substrings[ch] += 1
                        elif tag == "replace" and (i2 - i1) == (j2 - j1):
                            for src, dst in zip(opt_toks[i1:i2], cur_toks[j1:j2]):
                                if src == dst or len(src) < 1 or len(dst) < 1:
                                    continue
                                pair = (src, dst)
                                repl_counts[pair] += 1
                                user_confirmed_words[dst] += 1
                                book_vocab[dst] += 2
                                ex = examples_by_pair[pair]
                                if len(ex) < 5:
                                    ex.append({"page_id": page.id, "line_id": ln.id})
                                for s_sub, d_sub, is_comb in _extract_char_edits_nfd(src, dst):
                                    if not s_sub and not d_sub:
                                        continue
                                    ckey = (s_sub, d_sub, is_comb)
                                    char_confusion_counts[ckey] += 1
                                    cex = char_confusion_examples[ckey]
                                    if len(cex) < 4:
                                        cex.append({"src": src, "dst": dst})
            elif ln.status == "ok":
                conf_val = float(ln.conf) if ln.conf is not None else 0.0
                if conf_val >= 0.88:
                    for tok in cur_toks:
                        if len(tok) >= 2 and compute_structural_penalty(tok) <= 0.0:
                            book_vocab[tok] += 1
                    stripped = norm_cur.strip()
                    if conf_val >= 0.90 and len(stripped) >= 6:
                        lm_texts.append(stripped)

    return {
        "verified_lines": verified_lines,
        "edited_lines": edited_lines,
        "unchanged_counts": unchanged_counts,
        "repl_counts": repl_counts,
        "examples_by_pair": dict(examples_by_pair),
        "verified_vocab": verified_vocab,
        "user_confirmed_words": user_confirmed_words,
        "book_vocab": book_vocab,
        "lm_texts": lm_texts,
        "char_confusion_counts": char_confusion_counts,
        "char_confusion_examples": dict(char_confusion_examples),
        "nfd_kept_substrings": nfd_kept_substrings,
        "script_counts": (all_cyr, all_lat, conf_cyr, conf_lat),
    }


def _encode_slice(s: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "verified_lines": int(s["verified_lines"]),
        "edited_lines": int(s["edited_lines"]),
        "unchanged_counts": dict(s["unchanged_counts"]),
        "repl_counts": [[k[0], k[1], int(v)] for k, v in s["repl_counts"].items()],
        "examples_by_pair": [[k[0], k[1], list(v)] for k, v in s["examples_by_pair"].items()],
        "verified_vocab": dict(s["verified_vocab"]),
        "user_confirmed_words": dict(s["user_confirmed_words"]),
        "book_vocab": dict(s["book_vocab"]),
        "lm_texts": list(s["lm_texts"]),
        "char_confusion_counts": [
            [k[0], k[1], bool(k[2]), int(v)] for k, v in s["char_confusion_counts"].items()
        ],
        "char_confusion_examples": [
            [k[0], k[1], bool(k[2]), list(v)] for k, v in s["char_confusion_examples"].items()
        ],
        "nfd_kept_substrings": dict(s["nfd_kept_substrings"]),
        "script_counts": [int(x) for x in s["script_counts"]],
    }


def _decode_slice(raw: Mapping[str, Any]) -> dict[str, Any]:
    sc = raw.get("script_counts") or [0, 0, 0, 0]
    return {
        "verified_lines": int(raw.get("verified_lines", 0)),
        "edited_lines": int(raw.get("edited_lines", 0)),
        "unchanged_counts": Counter(raw.get("unchanged_counts") or {}),
        "repl_counts": Counter({(k[0], k[1]): int(k[2]) for k in (raw.get("repl_counts") or [])}),
        "examples_by_pair": {
            (k[0], k[1]): list(k[2]) for k in (raw.get("examples_by_pair") or [])
        },
        "verified_vocab": Counter(raw.get("verified_vocab") or {}),
        "user_confirmed_words": Counter(raw.get("user_confirmed_words") or {}),
        "book_vocab": Counter(raw.get("book_vocab") or {}),
        "lm_texts": list(raw.get("lm_texts") or []),
        "char_confusion_counts": Counter(
            {(k[0], k[1], bool(k[2])): int(k[3]) for k in (raw.get("char_confusion_counts") or [])}
        ),
        "char_confusion_examples": {
            (k[0], k[1], bool(k[2])): list(k[3])
            for k in (raw.get("char_confusion_examples") or [])
        },
        "nfd_kept_substrings": Counter(raw.get("nfd_kept_substrings") or {}),
        "script_counts": (int(sc[0]), int(sc[1]), int(sc[2]), int(sc[3])),
    }


def _load_index_from_disk(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    empty = {"version": _INDEX_VERSION, "pages": {}}
    if not path.exists():
        return empty, {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty, {}
    if not isinstance(raw, dict) or not isinstance(raw.get("pages"), dict):
        return empty, {}
    decoded: dict[str, dict[str, Any]] = {}
    for pid, entry in raw["pages"].items():
        if isinstance(entry, dict) and isinstance(entry.get("slice"), dict):
            try:
                decoded[str(pid)] = _decode_slice(entry["slice"])
            except (TypeError, ValueError, KeyError, IndexError):
                pass
    return raw, decoded


def _aggregate_slices(
    decoded_slices: Mapping[str, dict[str, Any]],
    page_ids: list[str],
) -> dict[str, Any]:
    verified_lines = 0
    edited_lines = 0
    unchanged_counts: Counter[str] = Counter()
    repl_counts: Counter[tuple[str, str]] = Counter()
    examples_by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    verified_vocab: Counter[str] = Counter()
    user_confirmed_words: Counter[str] = Counter()
    book_vocab: Counter[str] = Counter()
    lm_texts: list[str] = []
    char_confusion_counts: Counter[tuple[str, str, bool]] = Counter()
    char_confusion_examples: dict[tuple[str, str, bool], list[dict[str, str]]] = defaultdict(list)
    nfd_kept_substrings: Counter[str] = Counter()

    all_cyr = 0
    all_lat = 0
    conf_cyr = 0
    conf_lat = 0

    for pid in page_ids:
        s = decoded_slices.get(pid)
        if not s:
            continue
        verified_lines += s["verified_lines"]
        edited_lines += s["edited_lines"]
        if s["unchanged_counts"]:
            unchanged_counts.update(s["unchanged_counts"])
        if s["repl_counts"]:
            repl_counts.update(s["repl_counts"])
        for pair, items in s["examples_by_pair"].items():
            bucket = examples_by_pair[pair]
            if len(bucket) < 5:
                bucket.extend(items[: 5 - len(bucket)])
        if s["verified_vocab"]:
            verified_vocab.update(s["verified_vocab"])
        if s["user_confirmed_words"]:
            user_confirmed_words.update(s["user_confirmed_words"])
        if s["book_vocab"]:
            book_vocab.update(s["book_vocab"])
        if s["lm_texts"]:
            lm_texts.extend(s["lm_texts"])
        if s["char_confusion_counts"]:
            char_confusion_counts.update(s["char_confusion_counts"])
        for ckey, items in s["char_confusion_examples"].items():
            cbucket = char_confusion_examples[ckey]
            if len(cbucket) < 4:
                cbucket.extend(items[: 4 - len(cbucket)])
        if s["nfd_kept_substrings"]:
            nfd_kept_substrings.update(s["nfd_kept_substrings"])
        ac, al, cc, cl = s["script_counts"]
        all_cyr += ac
        all_lat += al
        conf_cyr += cc
        conf_lat += cl

    lines_meta_for_script: list[dict[str, Any]] = []
    if conf_cyr or conf_lat:
        lines_meta_for_script.append({"text": ("а" * conf_cyr) + ("a" * conf_lat), "conf": 0.99})
    rem_cyr = max(0, all_cyr - conf_cyr)
    rem_lat = max(0, all_lat - conf_lat)
    if rem_cyr or rem_lat:
        lines_meta_for_script.append({"text": ("а" * rem_cyr) + ("a" * rem_lat), "conf": 0.50})

    return {
        "verified_lines": verified_lines,
        "edited_lines": edited_lines,
        "unchanged_counts": unchanged_counts,
        "repl_counts": repl_counts,
        "examples_by_pair": examples_by_pair,
        "verified_vocab": verified_vocab,
        "user_confirmed_words": user_confirmed_words,
        "book_vocab": book_vocab,
        "lm_texts": lm_texts,
        "char_confusion_counts": char_confusion_counts,
        "char_confusion_examples": char_confusion_examples,
        "nfd_kept_substrings": nfd_kept_substrings,
        "lines_meta_for_script": lines_meta_for_script,
    }


class _LazyPagesSequence(Sequence):
    """Sequence wrapper reusing loaded pages and lazily reading remaining pages on access."""

    def __init__(self, project: Any, page_ids: list[str], loaded_by_id: Mapping[str, Any]) -> None:
        self._project = project
        self._page_ids = list(page_ids)
        self._loaded = dict(loaded_by_id)

    def __len__(self) -> int:
        return len(self._page_ids)

    def _get(self, pid: str) -> Any:
        page = self._loaded.get(pid)
        if page is None:
            page = self._project.get_page(pid)
            self._loaded[pid] = page
        return page

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            return [self._get(self._page_ids[i]) for i in range(*idx.indices(len(self._page_ids)))]
        if idx < 0:
            idx += len(self._page_ids)
        if not 0 <= idx < len(self._page_ids):
            raise IndexError(idx)
        return self._get(self._page_ids[idx])

    def __iter__(self) -> Iterator[Any]:
        for pid in self._page_ids:
            yield self._get(pid)


def extract_local_book_signals_incremental(
    project: Any,
    *,
    pass1_cache: Mapping[str, Mapping[str, Any]] | None = None,
    include_pages: bool = True,
) -> dict[str, Any]:
    """Incrementally extract book-wide proofreading signals without re-parsing unchanged XML."""
    root_key = str(Path(project.root).resolve())
    index_path = live_signals_index_path(project)
    disk_mtime = _safe_mtime_ns(index_path)

    mem = _INDEX_CACHE.get(root_key)
    if mem is not None and disk_mtime is not None and mem.get("mtime") == disk_mtime:
        data = mem["data"]
        decoded_slices = mem["decoded_slices"]
    else:
        data, decoded_slices = _load_index_from_disk(index_path)
        _INDEX_CACHE[root_key] = {
            "mtime": disk_mtime,
            "data": data,
            "decoded_slices": decoded_slices,
        }

    index_pages = data.setdefault("pages", {})
    journal_origins = get_latest_line_origins(project)
    per_page_origins: dict[str, dict[str, str]] = defaultdict(dict)
    for (pid, lid), origin in journal_origins.items():
        per_page_origins[str(pid)][str(lid)] = str(origin)

    manifest_pages = list(project.manifest.pages)
    manifest_set = set(manifest_pages)
    loaded_by_id: dict[str, Any] = {}
    dirty = disk_mtime is None or (len(index_pages) != len(decoded_slices))

    for pid in manifest_pages:
        p_origins = per_page_origins.get(pid) or {}
        jsig = _journal_sig(p_origins)
        xml_path = project.page_xml_dir / f"{pid}.xml"
        try:
            st = os.stat(xml_path)
            mt, sz = int(st.st_mtime_ns), int(st.st_size)
        except OSError:
            mt, sz = None, None
        entry = index_pages.get(pid)
        if (
            entry is not None
            and pid in decoded_slices
            and entry.get("mtime_ns") == mt
            and entry.get("size") == sz
            and entry.get("journal_sig") == jsig
        ):
            continue
        page = project.get_page(pid)
        loaded_by_id[pid] = page
        sl = _extract_page_slice(page, p_origins)
        decoded_slices[pid] = sl
        index_pages[pid] = {
            "mtime_ns": mt,
            "size": sz,
            "journal_sig": jsig,
            "slice": _encode_slice(sl),
        }
        dirty = True

    for pid in list(index_pages.keys()):
        if pid not in manifest_set:
            del index_pages[pid]
            decoded_slices.pop(pid, None)
            dirty = True

    if dirty:
        _atomic_write_json(index_path, data)
        _INDEX_CACHE[root_key] = {
            "mtime": _safe_mtime_ns(index_path),
            "data": data,
            "decoded_slices": decoded_slices,
        }

    result = _aggregate_slices(decoded_slices, manifest_pages)
    result["keep_as_is"] = load_keep_as_is_signals(project)
    result["pass1_cache"] = (
        dict(pass1_cache) if pass1_cache is not None else load_pass1_cache(project)
    )
    if include_pages:
        result["pages"] = _LazyPagesSequence(project, manifest_pages, loaded_by_id)
    else:
        result["pages"] = [loaded_by_id[pid] for pid in manifest_pages if pid in loaded_by_id]
    return result


def compute_live_state_stamp(project: Any, min_confidence: float) -> tuple[Any, ...]:
    """Compute a fixed-cost O(1) stat stamp across project inputs affecting Live Intelligence."""
    models = Path(project.root) / "models"
    return (
        _stat_sig(Path(project.manifest_path), want_size=True),
        _stat_sig(Path(project.page_xml_dir), want_size=False),
        _stat_sig(journal_path(project), want_size=True),
        _stat_sig(models / "book.font_profile.json", want_size=True),
        _stat_sig(dismissals_path(project), want_size=True),
        _stat_sig(pass1_cache_dir(project), want_size=False),
        _stat_sig(legacy_pass1_cache_path(project), want_size=True),
        _stat_sig(live_signals_index_path(project), want_size=True),
        round(float(min_confidence), 4),
        len(project.manifest.pages),
    )


def _stamp_key(stamp: tuple[Any, ...]) -> str:
    return json.dumps(stamp, sort_keys=True, default=list)


def store_cached_live_status(project: Any, min_confidence: float, status: Any) -> None:
    """Persist cached Live Intelligence status keyed by the current O(1) state stamp."""
    stamp = _stamp_key(compute_live_state_stamp(project, min_confidence))
    _atomic_write_json(live_status_cache_path(project), {"stamp": stamp, "status": status})
    _STATUS_CACHE[str(Path(project.root).resolve())] = (stamp, status)


def get_cached_live_status(project: Any, min_confidence: float) -> Any | None:
    """Return cached Live Intelligence status in O(1) if project state stamp still matches."""
    cur_stamp = _stamp_key(compute_live_state_stamp(project, min_confidence))
    root_key = str(Path(project.root).resolve())
    memo = _STATUS_CACHE.get(root_key)
    if memo is not None and memo[0] == cur_stamp:
        return memo[1]
    path = live_status_cache_path(project)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict) or raw.get("stamp") != cur_stamp:
        return None
    status = raw.get("status")
    _STATUS_CACHE[root_key] = (cur_stamp, status)
    return status
