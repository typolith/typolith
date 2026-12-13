"""Safety checks for live book proofreading."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import time
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def _strip_diacritics_lower(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", stripped).lower()


_HISTORICAL_HOMOGRAPH_BASE: tuple[tuple[str, str], ...] = (
    ("миръ", "міръ"),
    ("мир", "мір"),
    ("есть", "ѣсть"),
    ("лечу", "лѣчу"),
    ("все", "всѣ"),
    ("ели", "ѣли"),
    ("семя", "сѣмя"),
    ("век", "вѣк"),
    ("векъ", "вѣкъ"),
    ("мел", "мѣл"),
    ("мелъ", "мѣлъ"),
    ("беда", "бѣда"),
    ("прийти", "прійти"),
    ("пребывать", "прибывать"),
    ("предать", "придать"),
    ("вести", "вѣсти"),
    ("ведать", "вѣдать"),
    ("призрѣти", "презрѣти"),
    ("преступати", "приступати"),
    ("гласъ", "глазъ"),
    ("плодъ", "плотъ"),
    ("родъ", "ротъ"),
    ("лукъ", "лук"),
    ("плачъ", "плащъ"),
    ("даръ", "жаръ"),
    ("сынъ", "сонъ"),
)

HISTORICAL_HOMOGRAPH_PAIRS: frozenset[tuple[str, str]] = frozenset(
    pair
    for a, b in _HISTORICAL_HOMOGRAPH_BASE
    for pair in ((a, b), (b, a))
)

_MINIMAL_PAIR_SUBS: frozenset[tuple[str, str]] = frozenset(
    {
        ("е", "ѣ"),
        ("ѣ", "е"),
        ("и", "і"),
        ("і", "и"),
        ("и", "ї"),
        ("ї", "и"),
        ("ъ", "ь"),
        ("ь", "ъ"),
        ("ф", "ѳ"),
        ("ѳ", "ф"),
    }
)


def is_prereform_minimal_pair(src: str, dst: str) -> bool:
    a = _strip_diacritics_lower(src)
    b = _strip_diacritics_lower(dst)
    if not a or not b or a == b:
        return False

    if len(a) == len(b):
        diffs = [(ac, bc) for ac, bc in zip(a, b) if ac != bc]
        return bool(diffs) and all(pair in _MINIMAL_PAIR_SUBS for pair in diffs)

    if abs(len(a) - len(b)) == 1:
        longer, shorter = (a, b) if len(a) > len(b) else (b, a)
        return (
            longer[-1] in {"ъ", "ь"}
            and longer[:-1] == shorter
            and len(shorter) >= 2
        )

    return False


def _lookup_vocab_hit(
    word: str,
    verified_vocab: Mapping[str, int] | set[str] | frozenset[str] | None,
) -> bool:
    if verified_vocab is None:
        return False

    word_nfc = unicodedata.normalize("NFC", word)
    if isinstance(verified_vocab, Mapping):
        value = verified_vocab.get(word_nfc)
        if value is None:
            return False
        try:
            return int(value) >= 1
        except (TypeError, ValueError):
            return False

    return word_nfc in verified_vocab


def check_homograph_guard(
    src: str,
    dst: str,
    *,
    verified_vocab: Mapping[str, int] | set[str] | frozenset[str] | None = None,
    context_verified: bool = False,
) -> tuple[bool, str | None]:
    if _lookup_vocab_hit(src, verified_vocab):
        return True, "verified_veto"

    stripped_pair = (_strip_diacritics_lower(src), _strip_diacritics_lower(dst))
    if stripped_pair in HISTORICAL_HOMOGRAPH_PAIRS and not context_verified:
        return True, "historical_homograph"

    if is_prereform_minimal_pair(src, dst) and not context_verified:
        return True, "prereform_minimal_pair"

    return False, None


def wilson_lower_bound(successes: int, trials: int, z: float = 1.96) -> float:
    if trials <= 0 or successes <= 0:
        return 0.0

    k = min(successes, trials)
    p = k / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = p + z2 / (2.0 * trials)
    rad = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    return max(0.0, min(1.0, (center - rad) / denom))


def beta_lower_bound(
    successes: int,
    trials: int,
    alpha: float = 1.0,
    beta: float = 1.0,
    z: float = 1.645,
) -> float:
    if trials <= 0:
        return 0.0

    k = max(0, min(successes, trials))
    a = alpha + k
    b = beta + (trials - k)
    s = a + b
    mean = a / s
    var = (a * b) / (s * s * (s + 1.0))
    return max(0.0, min(1.0, mean - z * math.sqrt(var)))


def evaluate_word_rule_stats(
    count: int,
    unchanged_count: int,
    dismissed_count: int = 0,
) -> dict[str, Any]:
    trials = (
        max(0, int(count))
        + max(0, int(unchanged_count))
        + max(0, int(dismissed_count))
    )
    precision = (count / float(trials)) if trials > 0 else 0.0
    w_lb = wilson_lower_bound(count, trials)
    b_lb = beta_lower_bound(count, trials)
    neg = max(0, int(unchanged_count)) + max(0, int(dismissed_count))
    is_strong = bool(
        count >= 2
        and w_lb >= 0.45
        and precision >= 0.85
        and (neg == 0 or (count >= 4 and w_lb >= 0.60))
    )
    return {
        "trials": trials,
        "precision": round(precision, 4),
        "wilson_lb": round(w_lb, 4),
        "beta_lb": round(b_lb, 4),
        "is_strong": is_strong,
    }


MIN_REJECTIONS_FOR_BLACKLIST = 3


def compute_rejected_words(
    word_rules: Iterable[Mapping[str, Any]],
    *,
    min_rejections: int = MIN_REJECTIONS_FOR_BLACKLIST,
    verified_vocab: Mapping[str, int] | set[str] | frozenset[str] | None = None,
    dismissed_by_src: Mapping[str, int] | None = None,
) -> set[str]:
    rejected: set[str] = set()
    dismissed = dismissed_by_src or {}

    for rule in word_rules:
        src = str(rule["src"])
        count = int(rule.get("count", 0))
        unchanged_count = int(rule.get("unchanged_count", 0))
        if count < min_rejections:
            continue
        if unchanged_count != 0:
            continue
        if dismissed.get(src, 0) != 0:
            continue
        if _lookup_vocab_hit(src, verified_vocab):
            continue
        rejected.add(src)

    return rejected


def dismissals_path(project: Any) -> Path:
    return Path(project.root) / "models" / "live_dismissals.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _preserve_corrupt(path: Path, *, timestamped: bool) -> Path | None:
    if not path.exists():
        return None

    stamp = int(time.time())
    if timestamped:
        target = path.with_name(f"{path.name}.corrupt.{stamp}")
    else:
        target = path.with_name(f"{path.name}.corrupt")
        if target.exists():
            target = path.with_name(f"{path.name}.corrupt.{stamp}")

    suffix = 0
    while target.exists():
        suffix += 1
        target = path.with_name(f"{path.name}.corrupt.{stamp}.{suffix}")

    try:
        os.replace(path, target)
    except OSError:
        return None
    return target


def _read_events(
    path: Path,
    *,
    preserve_corrupt: bool,
    timestamped: bool,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        if preserve_corrupt:
            _preserve_corrupt(path, timestamped=timestamped)
        return []

    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, Mapping):
        items = raw.get("events", [])
    else:
        items = None

    if not isinstance(items, list):
        if preserve_corrupt:
            _preserve_corrupt(path, timestamped=timestamped)
        return []

    return [dict(event) for event in items if isinstance(event, Mapping)]


def _event_key(event: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(event.get("page_id", "")),
        str(event.get("line_id", "")),
        unicodedata.normalize("NFC", str(event.get("original", ""))),
        unicodedata.normalize("NFC", str(event.get("replacement", ""))),
    )


def _event_timestamp(event: Mapping[str, Any]) -> float:
    try:
        return float(event.get("timestamp", 0.0))
    except (TypeError, ValueError):
        return 0.0


def record_keep_as_is(
    project: Any,
    *,
    page_id: str,
    line_id: str,
    original: str,
    replacement: str,
    reason: str = "user_keep",
) -> dict[str, Any]:
    lock = getattr(project, "_lock", None)
    lock_context = lock if lock is not None else contextlib.nullcontext()

    with lock_context:
        path = dismissals_path(project)
        events = _read_events(path, preserve_corrupt=True, timestamped=True)

        orig_nfc = unicodedata.normalize("NFC", original)
        repl_nfc = unicodedata.normalize("NFC", replacement)
        event = {
            "page_id": str(page_id),
            "line_id": str(line_id),
            "original": orig_nfc,
            "replacement": repl_nfc,
            "reason": str(reason),
            "timestamp": time.time(),
        }

        merged: list[dict[str, Any]] = []
        positions: dict[tuple[str, str, str, str], int] = {}
        for item in [*events, event]:
            key = _event_key(item)
            if key in positions:
                index = positions[key]
                if _event_timestamp(item) >= _event_timestamp(merged[index]):
                    merged[index] = item
            else:
                positions[key] = len(merged)
                merged.append(item)

        _atomic_write_json(path, {"events": merged})
        return {"recorded": True, "total_events": len(merged), "path": str(path)}


def _empty_signals() -> dict[str, Any]:
    return {
        "events": [],
        "by_pair": Counter(),
        "by_original": Counter(),
        "dismissed_keys": set(),
    }


def load_keep_as_is_signals(
    project: Any,
    *,
    preserve_corrupt: bool = True,
) -> dict[str, Any]:
    path = dismissals_path(project)
    events = _read_events(
        path,
        preserve_corrupt=preserve_corrupt,
        timestamped=False,
    )
    if not events:
        return _empty_signals()

    by_pair: Counter[tuple[str, str]] = Counter()
    by_original: Counter[str] = Counter()
    dismissed_keys: set[tuple[str, str, str, str]] = set()

    for event in events:
        page_id = str(event.get("page_id", ""))
        line_id = str(event.get("line_id", ""))
        original = unicodedata.normalize("NFC", str(event.get("original", "")))
        replacement = unicodedata.normalize("NFC", str(event.get("replacement", "")))
        by_pair[(original, replacement)] += 1
        by_original[original] += 1
        dismissed_keys.add((page_id, line_id, original, replacement))

    return {
        "events": events,
        "by_pair": by_pair,
        "by_original": by_original,
        "dismissed_keys": dismissed_keys,
    }


def make_proposal_id(
    page_id: str,
    line_id: str,
    start: int,
    end: int,
    original: str,
    replacement: str,
    line_text: str,
) -> str:
    canonical = (
        str(page_id),
        str(line_id),
        int(start),
        int(end),
        unicodedata.normalize("NFC", original),
        unicodedata.normalize("NFC", replacement),
        unicodedata.normalize("NFC", line_text),
    )
    encoded = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return "prop_" + hashlib.sha256(encoded).hexdigest()[:24]
