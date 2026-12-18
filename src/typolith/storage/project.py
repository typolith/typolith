"""Typolith project workspace management (manifest, images, PAGE XML, SQLite cache)."""

from __future__ import annotations

import functools
import hashlib
import inspect
import io
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import zipfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence, TypeVar

from PIL import Image, ImageDraw, ImageSequence

from typolith.ir.models import (
    ColorSpan,
    EditOrigin,
    Hypothesis,
    LineStatus,
    Page,
    PageStatus,
    Point,
    ProjectManifest,
    RegionType,
    ReviewSpan,
    TextLine,
    TextRegion,
)

if TYPE_CHECKING:
    from typolith.engines.base import OpenAIVLMConfig
from typolith.storage.alto_import import is_alto_xml, read_alto_xml
from typolith.storage.iiif import fetch_iiif_image_rgb, load_iiif_manifest
from typolith.storage.index import ProjectIndex
from typolith.storage.pagexml import _sync_hypotheses, read_page_xml, write_page_xml
from typolith.storage.state_db import (
    ProjectStateDB,
    merge_ocr_preserving_verified,
)
from typolith.storage.processing_log import (
    append_processing_log,
    make_log_entry,
    read_processing_log,
    summarize_processing_log,
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_VALID_SCRIPT_PROFILES = {"cu-synodal", "pre-1918", "belarusian-hist", "polytonic", "en-liturgical"}
_EDITABLE_REGION_TYPES: tuple[str, ...] = (
    "paragraph",
    "heading",
    "header",
    "page-number",
    "marginalia",
    "footnote",
    "drop-capital",
    "ornament",
    "table",
    "separator",
    "catchword",
)
_EDITABLE_REGION_TYPE_SET = set(_EDITABLE_REGION_TYPES)

_PROFILE_KEY_CHARS: dict[str, list[str]] = {
    "cu-synodal": ["ѣ", "ꙋ", "ѿ", "ѡ", "ѧ", "ꙗ", "ѯ", "ѱ", "ѕ", "\u0483", "\u0486", "\u0301"],
    "pre-1918": ["ѣ", "і", "ѳ", "ѵ", "ъ"],
    "belarusian-hist": ["ў", "і", "ѣ", "ꙋ", "ѿ", "ѡ", "ѧ", "ꙗ", "ˢ", "\u0483", "ł", "◊"],
    "polytonic": ["ἀ", "ἁ", "ἐ", "ἡ", "ῖ", "ῦ", "ῶ", "ς", "\u0314", "\u0313", "\u0342"],
    "en-liturgical": [
        "\U0001f540",
        "\U0001f541",
        "\U0001f542",
        "\U0001f543",
        "\U0001f544",
        "\U0001f545",
        "—",
        "–",
        "…",
        "’",
        "“",
        "”",
        "†",
        "æ",
        "œ",
    ],
}

_LATIN_CONFUSABLES = set("aceopxyABCEHKMOPTX")
_CYRILLIC_RE_MIN = 0x0400
_STUB_SAFE_RE = re.compile(r"^[\dIVXLCDMivxlcdm.,;:—–\-()\[\]·]+$")
_WORD_TOKEN_RE = re.compile(r"[^\s.,;:!?—–\-()\[\]\"'«»„“·/\\]+")
_WS_COLLAPSE_RE = re.compile(r"\s+")


_F = TypeVar("_F", bound=Callable[..., Any])

_PROJECT_LOCKS: dict[Path, threading.RLock] = {}
_PROJECT_LOCKS_GUARD = threading.Lock()

_ZIP_MAX_ENTRIES = 5000
_ZIP_MAX_TOTAL_BYTES = 2 * 1024**3
_ZIP_CHUNK = 64 * 1024


def _project_lock(root: Path) -> threading.RLock:
    """Return the process-wide re-entrant lock shared by every handle on the same project root."""
    key = root.resolve()
    with _PROJECT_LOCKS_GUARD:
        lock = _PROJECT_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PROJECT_LOCKS[key] = lock
        return lock


def _locked(fn: _F) -> _F:
    """Run a TypolithProject method while holding the per-project re-entrant lock."""

    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return fn(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


def _natural_sort_key(s: str) -> list[tuple[int, int | str]]:
    """Sort key so that `scan_2` precedes `scan_10`."""
    return [(0, int(tok)) if tok.isdigit() else (1, tok.lower()) for tok in re.split(r"(\d+)", s)]


def _line_snapshot(page: Page) -> dict[str, tuple[Any, ...]]:
    return {
        ln.id: (
            ln.text,
            ln.status,
            tuple((s.offset, s.length, s.color, s.kind) for s in ln.styles),
        )
        for r in page.regions
        for ln in r.lines
    }


def _is_cyrillic_char(ch: str) -> bool:
    code = ord(ch)
    return (0x0400 <= code <= 0x052F) or (0x2DE0 <= code <= 0x2DFF) or (0xA640 <= code <= 0xA69F)


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == kwarg or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def _base_letter_count(word: str) -> int:
    """Count Unicode base letters (excluding combining marks) in a word."""
    return sum(
        1
        for ch in unicodedata.normalize("NFD", word)
        if unicodedata.category(ch).startswith("L")
    )


def _shift_spans_after_replace(
    styles: list[ColorSpan],
    review_spans: list[ReviewSpan],
    *,
    start: int,
    end: int,
    replacement_len: int,
    drop_span_idx: int,
) -> tuple[list[ColorSpan], list[ReviewSpan]]:
    """Shift style and review spans after replacing text[start:end]."""
    delta = replacement_len - (end - start)
    next_styles: list[ColorSpan] = []
    for s in styles:
        s_end = s.offset + s.length
        if s.offset >= end:
            next_styles.append(s.model_copy(update={"offset": s.offset + delta}))
        elif s_end <= start:
            next_styles.append(s.model_copy())
        else:
            new_len = max(0, s.length + delta)
            if new_len > 0:
                next_styles.append(s.model_copy(update={"length": new_len}))

    next_reviews: list[ReviewSpan] = []
    for idx, r in enumerate(review_spans):
        if idx == drop_span_idx:
            continue
        r_end = r.offset + r.length
        if r.offset < end and r_end > start:
            continue
        if r.offset >= end:
            next_reviews.append(r.model_copy(update={"offset": r.offset + delta}))
        else:
            next_reviews.append(r.model_copy())
    return next_styles, next_reviews


def _crop_review_span_window(
    rgb_img: Image.Image,
    line: TextLine,
    span: ReviewSpan,
    *,
    pad_y: int = 8,
) -> Image.Image:
    """Crop a padded word-window around ``span`` from the page image using char positions or proportional bounds."""
    w, h = rgb_img.size
    pts = line.polygon or line.baseline
    if not pts:
        return rgb_img.copy()

    xs = [int(p[0]) for p in pts]
    ys = [int(p[1]) for p in pts]
    lx0, lx1 = max(0, min(xs)), min(w, max(xs))
    ly0, ly1 = max(0, min(ys) - pad_y), min(h, max(ys) + pad_y)
    if lx1 <= lx0:
        lx0, lx1 = 0, w
    if ly1 <= ly0:
        ly0, ly1 = 0, h

    lw = max(1, lx1 - lx0)
    nfc_text = unicodedata.normalize("NFC", line.text or "")
    n_ch = max(1, len(nfc_text))
    s_off = max(0, min(n_ch, int(span.offset)))
    s_end = max(s_off + 1, min(n_ch, int(span.offset + span.length)))

    if (
        line.char_positions is not None
        and len(line.char_positions) == len(nfc_text)
        and s_end <= len(line.char_positions)
    ):
        sub_pos = line.char_positions[s_off:s_end]
        f0 = max(0.0, min(1.0, float(min(sub_pos))))
        f1 = max(f0, min(1.0, float(max(sub_pos))))
        # Account for single-character or tight center-aligned spans by expanding half a char step.
        char_pad = 0.5 / float(n_ch)
        f0 = max(0.0, f0 - char_pad)
        f1 = min(1.0, f1 + char_pad)
    else:
        f0 = max(0.0, float(s_off) / float(n_ch))
        f1 = min(1.0, float(s_end) / float(n_ch))

    wx0 = int(round(lx0 + f0 * lw))
    wx1 = int(round(lx0 + f1 * lw))
    if wx1 <= wx0:
        wx1 = wx0 + max(16, int(round(lw / float(n_ch))))
    span_w = max(20, wx1 - wx0)
    pad_x = max(28, int(round(0.9 * span_w)))
    x0 = max(lx0, wx0 - pad_x)
    x1 = min(lx1, wx1 + pad_x)
    if x1 <= x0:
        x0, x1 = lx0, lx1
    return rgb_img.crop((x0, y0 := ly0, max(x0 + 1, x1), max(y0 + 1, ly1)))


def _build_span_context(
    lines_in_region: list[TextLine],
    line_idx: int,
    span: ReviewSpan,
    *,
    max_chars: int = 180,
) -> str:
    """Build compact surrounding context around ``[[word]]`` with previous and next non-empty lines."""
    cur_raw = unicodedata.normalize("NFC", lines_in_region[line_idx].text or "")
    s0 = max(0, min(len(cur_raw), int(span.offset)))
    s1 = max(s0, min(len(cur_raw), int(span.offset + span.length)))
    marked = f"{cur_raw[:s0]}[[{cur_raw[s0:s1]}]]{cur_raw[s1:]}"
    marked = _WS_COLLAPSE_RE.sub(" ", marked).strip()

    prev_tail = ""
    for j in range(line_idx - 1, -1, -1):
        ptxt = _WS_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", lines_in_region[j].text or "")).strip()
        if ptxt:
            prev_tail = ptxt[-35:] if len(ptxt) > 35 else ptxt
            break

    next_head = ""
    for j in range(line_idx + 1, len(lines_in_region)):
        ntxt = _WS_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", lines_in_region[j].text or "")).strip()
        if ntxt:
            next_head = ntxt[:35] if len(ntxt) > 35 else ntxt
            break

    parts: list[str] = []
    if prev_tail:
        parts.append(prev_tail)
    parts.append(marked)
    if next_head:
        parts.append(next_head)
    joined = " / ".join(parts)
    if len(joined) <= max_chars:
        return joined

    # Trim symmetrically around [[word]] so the bracketed target always survives.
    anchor_start = joined.find("[[")
    anchor_end = joined.find("]]", max(0, anchor_start)) + 2 if anchor_start >= 0 else len(joined)
    if anchor_start < 0 or (anchor_end - anchor_start) >= max_chars:
        return marked[:max_chars]
    slack = max_chars - (anchor_end - anchor_start)
    left_keep = slack // 2
    right_keep = slack - left_keep
    lo = max(0, anchor_start - left_keep)
    hi = min(len(joined), anchor_end + right_keep)
    return joined[lo:hi].strip()


def parse_page_range(spec: str, total_pages: int) -> list[int]:
    """Parse 1-based page range spec like '1-5, 8, 12-15' into sorted unique 0-based indices."""
    if total_pages <= 0:
        raise ValueError("Project has no pages")
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("Page range cannot be empty")
    indices: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty token in page range: {spec!r}")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(f"Invalid range token: {token!r}")
            try:
                start_i = int(bounds[0].strip())
                end_i = int(bounds[1].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid page numbers in range token: {token!r}") from exc
            if start_i <= 0 or end_i <= 0 or start_i > end_i or end_i > total_pages:
                raise ValueError(
                    f"Range {token!r} is out of valid page bounds (1..{total_pages})"
                )
            for idx in range(start_i - 1, end_i):
                indices.add(idx)
        else:
            try:
                num = int(token)
            except ValueError as exc:
                raise ValueError(f"Invalid page number: {token!r}") from exc
            if num <= 0 or num > total_pages:
                raise ValueError(
                    f"Page number {num} is out of valid bounds (1..{total_pages})"
                )
            indices.add(num - 1)
    return sorted(indices)


def _extract_zip_safely(zip_path: Path, dst_dir: Path) -> None:
    """Extract a ZIP archive into dst_dir after verifying against zip-slip path traversal."""
    dst_resolved = dst_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        if len(members) > _ZIP_MAX_ENTRIES:
            raise ValueError(f"ZIP archive has too many entries ({len(members)} > {_ZIP_MAX_ENTRIES})")
        total_written = 0
        for member in members:
            name = member.filename
            if not name or "\x00" in name or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
                raise ValueError(f"Unsafe path in ZIP archive: {name!r}")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symbolic link in ZIP archive is not allowed: {name}")
            member_path = (dst_resolved / name).resolve()
            if member_path != dst_resolved and not str(member_path).startswith(str(dst_resolved) + os.sep):
                raise ValueError(f"Unsafe path in ZIP archive: {name}")
            if member.is_dir():
                member_path.mkdir(parents=True, exist_ok=True)
                continue
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_fh, open(member_path, "wb") as out_fh:
                while True:
                    chunk = src_fh.read(_ZIP_CHUNK)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > _ZIP_MAX_TOTAL_BYTES:
                        raise ValueError("ZIP archive exceeds the maximum uncompressed size limit")
                    out_fh.write(chunk)


def compute_alphabet_coverage(
    texts: list[str],
    script_profile: str,
    min_recommended: int = 10,
) -> dict[str, Any]:
    """Compute per-character occurrence counts and profile coverage for training diagnostics."""
    counts: Counter[str] = Counter()
    for txt in texts:
        norm = unicodedata.normalize("NFC", txt)
        for ch in norm:
            if not ch.isspace():
                counts[ch] += 1

    ready_chars = sum(1 for cnt in counts.values() if cnt >= min_recommended)
    all_rare = [
        {"char": ch, "count": cnt, "codepoint": f"U+{ord(ch):04X}"}
        for ch, cnt in counts.items()
        if cnt < min_recommended
    ]
    all_rare.sort(key=lambda item: (int(item["count"]), str(item["char"])))
    rare_capped = all_rare[:40]

    missing_profile_chars = [
        {"char": ch, "codepoint": f"U+{ord(ch):04X}"}
        for ch in _PROFILE_KEY_CHARS.get(script_profile, [])
        if counts.get(ch, 0) == 0
    ]

    return {
        "unique_chars": len(counts),
        "ready_chars": ready_chars,
        "min_recommended": min_recommended,
        "rare_chars": rare_capped,
        "rare_chars_truncated": max(0, len(all_rare) - len(rare_capped)),
        "missing_profile_chars": missing_profile_chars,
    }


class TypolithProject:
    """Manages a portable on-disk Typolith project directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.manifest_path = self.root / "project.typolith.json"
        self.pages_dir = self.root / "pages"
        self.enhanced_dir = self.root / ".enhanced"
        self.geometry_backup_dir = self.root / ".geometry_originals"
        self.page_xml_dir = self.root / "page"
        self.db_path = self.root / "project.typolith.db"
        self._manifest: ProjectManifest | None = None
        self._lock = _project_lock(self.root)
        self.index = ProjectIndex(self.db_path)
        self.state_db = ProjectStateDB(self.db_path)
        self.last_arbitration_report: dict[str, Any] | None = None
        self.last_routing_report: dict[str, Any] | None = None
        self.last_runtime_info: dict[str, Any] | None = None
        self.last_aux_styled_line_ids: set[str] = set()
        self.last_aux_styled_line_ids_by_page: dict[str, set[str]] = {}

    @classmethod
    def create_project(
        cls,
        root: Path,
        name: str,
        script_profile: str = "cu-synodal",
        raise_top_px: int = 52,
        auto_raise_top: bool = True,
    ) -> TypolithProject:
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        (root / "pages").mkdir(exist_ok=True)
        (root / "page").mkdir(exist_ok=True)
        manifest = ProjectManifest(
            name=name,
            script_profile=script_profile,
            raise_top_px=raise_top_px,
            auto_raise_top=auto_raise_top,
            pages=[],
        )
        project = cls(root)
        project._write_manifest(manifest)
        return project

    @classmethod
    def open_project(cls, root: Path) -> TypolithProject:
        project = cls(root)
        if not project.manifest_path.is_file():
            raise FileNotFoundError(f"Not a Typolith project (missing {project.manifest_path})")
        project.load_manifest()
        return project

    def load_manifest(self) -> ProjectManifest:
        self._manifest = ProjectManifest.model_validate_json(
            self.manifest_path.read_text(encoding="utf-8")
        )
        return self._manifest

    @property
    def manifest(self) -> ProjectManifest:
        if self._manifest is None:
            return self.load_manifest()
        return self._manifest

    def _write_manifest(self, manifest: ProjectManifest) -> None:
        with self._lock:
            tmp = self.manifest_path.with_name(f".{self.manifest_path.name}.tmp")
            tmp.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.manifest_path)
            self._manifest = manifest

    def _next_page_number(self) -> int:
        existing = self.manifest.pages
        nums = []
        for pid in existing:
            m = re.match(r"^p(\d+)", pid)
            if m:
                nums.append(int(m.group(1)))
        return (max(nums) + 1) if nums else 1

    def _register_pil_image(self, rgb: Image.Image, page_id: str | None = None) -> Page:
        manifest = self.manifest
        if page_id is None:
            num = self._next_page_number()
            page_id = f"p{num:04d}"
        image_filename = f"{page_id}.png"
        dst_img = self.pages_dir / image_filename
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.page_xml_dir.mkdir(parents=True, exist_ok=True)

        width, height = rgb.size
        tmp_img = dst_img.with_name(f".{dst_img.name}.tmp")
        rgb.save(tmp_img, format="PNG", optimize=True)
        os.replace(tmp_img, dst_img)

        page_idx = len(manifest.pages)
        page = Page(
            id=page_id,
            index=page_idx,
            image_filename=image_filename,
            width=width,
            height=height,
            regions=[],
            status="new",
        )
        xml_path = self.page_xml_dir / f"{page_id}.xml"
        write_page_xml(page, xml_path)
        manifest.pages.append(page_id)
        self._write_manifest(manifest)
        self.index.upsert_page(
            page,
            xml_mtime=xml_path.stat().st_mtime,
            script_profile=manifest.script_profile,
        )
        return page

    @staticmethod
    def _load_rgb_frames(img_path: Path) -> list[Image.Image]:
        """Load every frame of an image (multi-page TIFF aware) as fully decoded RGB images."""
        frames: list[Image.Image] = []
        with Image.open(img_path) as im:
            if getattr(im, "n_frames", 1) > 1:
                for frame in ImageSequence.Iterator(im):
                    rgb = frame.convert("RGB")
                    rgb.load()
                    frames.append(rgb)
            else:
                rgb = im.convert("RGB")
                rgb.load()
                frames.append(rgb)
        return frames

    def _register_image(self, img_path: Path) -> Page:
        return self._register_images(img_path)[0]

    def _register_images(self, img_path: Path) -> list[Page]:
        return [self._register_pil_image(rgb) for rgb in self._load_rgb_frames(img_path)]

    def _register_pil_maybe_split(
        self,
        rgb: Image.Image,
        *,
        split_spreads: bool = False,
        reading_direction: Literal["ltr", "rtl"] = "ltr",
        min_aspect: float = 1.25,
    ) -> list[Page]:
        if split_spreads:
            from typolith.engines.spread import detect_spread_gutter, split_spread_image

            det = detect_spread_gutter(rgb, min_aspect=min_aspect)
            if det.is_spread:
                first_img, second_img, _ = split_spread_image(
                    rgb,
                    split_x=det.split_x,
                    reading_direction=reading_direction,
                    min_aspect=min_aspect,
                )
                return [
                    self._register_pil_image(first_img),
                    self._register_pil_image(second_img),
                ]
        return [self._register_pil_image(rgb)]

    def _register_image_maybe_split(
        self,
        img_path: Path,
        *,
        split_spreads: bool = False,
        reading_direction: Literal["ltr", "rtl"] = "ltr",
        min_aspect: float = 1.25,
    ) -> list[Page]:
        frames = self._load_rgb_frames(img_path)
        pages: list[Page] = []
        for rgb in frames:
            pages.extend(
                self._register_pil_maybe_split(
                    rgb,
                    split_spreads=split_spreads,
                    reading_direction=reading_direction,
                    min_aspect=min_aspect,
                )
            )
        return pages

    def import_source(
        self,
        source: Path,
        dpi: int = 300,
        mark_verified: bool = False,
        split_spreads: bool = False,
        reading_direction: Literal["ltr", "rtl"] = "ltr",
    ) -> list[Page]:
        """Import image file(s), PAGE XML folder/ZIP, PDF, or DjVu volume into canonical PNG + PAGE XML pages."""
        src = source.resolve()
        if not src.exists():
            raise FileNotFoundError(f"Import source not found: {src}")

        imported: list[Page] = []
        if src.is_dir():
            has_candidate_xml = any(
                p.is_file()
                and not p.name.startswith(".")
                and "__MACOSX" not in p.parts
                and p.name.lower() not in {"mets.xml", "metadata.xml"}
                for p in src.rglob("*.xml")
            )
            if has_candidate_xml:
                for xml_importer in (self.import_pagexml_bundle, self.import_alto_bundle):
                    try:
                        return xml_importer(src, mark_verified=mark_verified)
                    except ValueError:
                        pass
            for child in sorted(src.iterdir(), key=lambda p: _natural_sort_key(p.name)):
                if child.is_file() and child.suffix.lower() in _IMAGE_EXTS:
                    imported.extend(
                        self._register_image_maybe_split(
                            child,
                            split_spreads=split_spreads,
                            reading_direction=reading_direction,
                        )
                    )
            return imported

        suffix = src.suffix.lower()
        if suffix in _IMAGE_EXTS:
            imported.extend(
                self._register_image_maybe_split(
                    src,
                    split_spreads=split_spreads,
                    reading_direction=reading_direction,
                )
            )
            return imported

        if suffix == ".json":
            res = self.import_iiif(
                src,
                split_spreads=split_spreads,
                reading_direction=reading_direction,
            )
            return [self.get_page(pid) for pid in res["imported"]]

        if suffix == ".zip":
            for xml_importer in (self.import_pagexml_bundle, self.import_alto_bundle):
                try:
                    return xml_importer(src, mark_verified=mark_verified)
                except ValueError:
                    pass
            with tempfile.TemporaryDirectory() as td:
                    td_path = Path(td)
                    _extract_zip_safely(src, td_path)
                    for img_p in sorted(
                        td_path.rglob("*"),
                        key=lambda p: _natural_sort_key(str(p.relative_to(td_path))),
                    ):
                        if (
                            img_p.is_file()
                            and not img_p.name.startswith(".")
                            and "__MACOSX" not in img_p.parts
                            and img_p.suffix.lower() in _IMAGE_EXTS
                        ):
                            imported.extend(
                                self._register_image_maybe_split(
                                    img_p,
                                    split_spreads=split_spreads,
                                    reading_direction=reading_direction,
                                )
                            )
            if not imported:
                raise ValueError(f"No images or XML pairs found in ZIP archive: {src}")
            return imported

        if suffix == ".pdf":
            with tempfile.TemporaryDirectory() as td:
                prefix = Path(td) / "page"
                try:
                    subprocess.run(
                        ["pdftoppm", "-png", "-r", str(dpi), str(src), str(prefix)],
                        check=True,
                        capture_output=True,
                        timeout=300,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(f"pdftoppm timed out after 300 s while rasterizing {src.name}") from exc
                for png_path in sorted(Path(td).glob("page-*.png"), key=lambda p: _natural_sort_key(p.name)):
                    imported.extend(
                        self._register_image_maybe_split(
                            png_path,
                            split_spreads=split_spreads,
                            reading_direction=reading_direction,
                        )
                    )
            return imported

        if suffix == ".djvu":
            try:
                res = subprocess.run(
                    ["djvused", "-e", "n", str(src)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"djvused timed out after 60 s while reading {src.name}") from exc
            n_pages = int(res.stdout.strip())
            with tempfile.TemporaryDirectory() as td:
                for p_num in range(1, n_pages + 1):
                    try:
                        ppm = subprocess.run(
                            ["ddjvu", "-format=ppm", f"-page={p_num}", str(src)],
                            check=True,
                            capture_output=True,
                            timeout=120,
                        ).stdout
                    except subprocess.TimeoutExpired as exc:
                        raise RuntimeError(
                            f"ddjvu timed out after 120 s on page {p_num} of {src.name}"
                        ) from exc
                    tmp_png = Path(td) / f"p{p_num:04d}.png"
                    with Image.open(io.BytesIO(ppm)) as im:
                        im.convert("RGB").save(tmp_png, format="PNG")
                    imported.extend(
                        self._register_image_maybe_split(
                            tmp_png,
                            split_spreads=split_spreads,
                            reading_direction=reading_direction,
                        )
                    )
            return imported

        raise ValueError(f"Unsupported import format: {src.suffix}")

    def page_image_path(self, page_id: str) -> Path:
        page = self.get_page(page_id)
        return self.pages_dir / page.image_filename

    def _enhanced_paths(self, page_id: str) -> tuple[Path, Path]:
        return self.enhanced_dir / f"{page_id}.png", self.enhanced_dir / f"{page_id}.json"

    def _invalidate_page_thumbs(self, page_id: str) -> None:
        thumbs_dir = self.root / ".thumbs"
        if not thumbs_dir.is_dir():
            return
        for thumb in thumbs_dir.glob(f"{page_id}_*.png"):
            try:
                thumb.unlink()
            except OSError:
                pass

    def page_enhance_info(self, page_id: str) -> dict[str, Any]:
        """Return current non-destructive enhancement state for ``page_id``."""
        orig_path = self.page_image_path(page_id)
        enh_img, enh_meta = self._enhanced_paths(page_id)
        empty = {
            "page_id": page_id,
            "enhanced": False,
            "mode": None,
            "used_neural": False,
            "updated_at": None,
            "bg_luma_before": None,
            "bg_luma_after": None,
            "discrepancy": None,
        }
        if not enh_img.is_file() or not enh_meta.is_file():
            return empty
        try:
            meta = json.loads(enh_meta.read_text(encoding="utf-8"))
        except Exception:
            return empty
        if not isinstance(meta, dict) or meta.get("mode") not in ("light", "deep", "cleanup"):
            return empty
        src_mtime = meta.get("source_mtime")
        if src_mtime is not None and orig_path.is_file():
            if abs(float(src_mtime) - float(orig_path.stat().st_mtime)) > 1e-3:
                return empty
        return {
            "page_id": page_id,
            "enhanced": True,
            "mode": meta.get("mode"),
            "used_neural": bool(meta.get("used_neural")),
            "updated_at": meta.get("updated_at"),
            "bg_luma_before": meta.get("bg_luma_before"),
            "bg_luma_after": meta.get("bg_luma_after"),
            "discrepancy": meta.get("discrepancy"),
        }

    def enhanced_image_path(self, page_id: str) -> Path | None:
        info = self.page_enhance_info(page_id)
        if not info["enhanced"]:
            return None
        enh_img, _ = self._enhanced_paths(page_id)
        return enh_img if enh_img.is_file() else None

    def archival_page_image_path(self, page_id: str) -> Path:
        """Return archival scan image path when rectified, else the current page image path."""
        info = self.page_geometry_info(page_id)
        if info.get("rectified"):
            meta_path = self._geometry_meta_path(page_id)
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                b_rel = meta.get("backup_image") if isinstance(meta, dict) else None
                if isinstance(b_rel, str) and b_rel:
                    cand = self.geometry_backup_dir / b_rel
                    if cand.is_file():
                        return cand
            except Exception:
                pass
        return self.page_image_path(page_id)

    def effective_page_image_path(self, page_id: str, *, prefer_enhanced: bool = True) -> Path:
        if prefer_enhanced:
            enh = self.enhanced_image_path(page_id)
            if enh is not None:
                return enh
        return self.page_image_path(page_id)

    def _write_enhanced_layer_atomic(
        self,
        page_id: str,
        out_img: Image.Image,
        *,
        mode: str,
        used_neural: bool,
        bg_luma_before: float | None,
        bg_luma_after: float | None,
        source_mtime: float,
        discrepancy: dict[str, Any] | None = None,
    ) -> None:
        self.enhanced_dir.mkdir(parents=True, exist_ok=True)
        enh_img_path, enh_meta_path = self._enhanced_paths(page_id)
        tmp_img = enh_img_path.with_name(f".{enh_img_path.name}.tmp")
        out_img.save(tmp_img, format="PNG", optimize=True)
        os.replace(tmp_img, enh_img_path)
        meta_payload = {
            "page_id": page_id,
            "mode": mode,
            "used_neural": bool(used_neural),
            "bg_luma_before": bg_luma_before,
            "bg_luma_after": bg_luma_after,
            "source_mtime": source_mtime,
            "discrepancy": discrepancy,
            "updated_at": round(time.time(), 3),
        }
        self._write_json_atomic(enh_meta_path, meta_payload)

    def enhance_page(
        self,
        page_id: str,
        *,
        mode: Literal["auto", "light", "deep"],
        power_mode: Literal["quiet", "normal", "max"] = "normal",
    ) -> dict[str, Any]:
        """Generate or replace a non-destructive cleaned image in ``.enhanced/`` from the original scan."""
        from typolith.engines.preprocess import enhance_page_image

        if mode not in ("auto", "light", "deep"):
            raise ValueError(f"Unsupported page enhance mode: {mode!r}")

        orig_path = self.page_image_path(page_id)
        if not orig_path.is_file():
            raise FileNotFoundError(f"Missing page image: {orig_path}")

        self.enhanced_dir.mkdir(parents=True, exist_ok=True)
        enh_img_path, enh_meta_path = self._enhanced_paths(page_id)

        # Fingerprint of the source taken BEFORE it is read, so a concurrent geometry change
        # (which rewrites the original) cannot be paired with a stale enhanced image.
        src_mtime_before = orig_path.stat().st_mtime
        with Image.open(orig_path) as im:
            rgb = im.convert("RGB")
            rgb.load()

        t0 = time.perf_counter()
        out_img, metrics = enhance_page_image(rgb, mode=mode, power_mode=power_mode)
        elapsed_sec = time.perf_counter() - t0
        actual_mode = str(metrics.get("mode") or mode)
        used_neural = bool(metrics.get("used_neural"))
        rt_info = {
            "backend": "restore-onnx" if used_neural else "enhance-classical",
            "model_id": "typolith_restore" if used_neural else f"enhance_{actual_mode}",
            "model_file": None,
            "device": "cpu",
            "providers": ["CPUExecutionProvider"] if used_neural else ["Classical"],
        }
        self.last_runtime_info = rt_info
        append_processing_log(
            self.root,
            make_log_entry(
                operation="enhance",
                engine=rt_info["backend"],
                elapsed_sec=elapsed_sec,
                page_id=page_id,
                runtime_info=rt_info,
                details={
                    "requested_mode": mode,
                    "applied_mode": actual_mode,
                    "used_neural": used_neural,
                    "power_mode": power_mode,
                },
            ),
        )
        with self._lock:
            if not (orig_path.is_file() and orig_path.stat().st_mtime == src_mtime_before):
                # The original changed while we were computing: discard the stale result.
                return self.page_enhance_info(page_id)
            if actual_mode == "none":
                return self.clear_page_enhancement(page_id)
            self._write_enhanced_layer_atomic(
                page_id,
                out_img,
                mode=metrics["mode"],
                used_neural=bool(metrics["used_neural"]),
                bg_luma_before=metrics["bg_luma_before"],
                bg_luma_after=metrics["bg_luma_after"],
                source_mtime=src_mtime_before,
                discrepancy=metrics.get("discrepancy"),
            )

        self._invalidate_page_thumbs(page_id)
        return self.page_enhance_info(page_id)

    def clear_page_enhancement(self, page_id: str) -> dict[str, Any]:
        """Remove any non-destructive enhanced image for ``page_id`` and revert to original."""
        self.get_page(page_id)
        enh_img_path, enh_meta_path = self._enhanced_paths(page_id)
        removed = False
        for target in (enh_img_path, enh_meta_path):
            if target.is_file():
                try:
                    target.unlink()
                    removed = True
                except OSError:
                    pass
        self._invalidate_page_thumbs(page_id)
        info = self.page_enhance_info(page_id)
        info["cleared"] = removed
        return info

    def analyze_page_quality(self, page_id: str) -> dict[str, Any]:
        """Analyze scan quality on the archival original and merge current enhancement status."""
        from typolith.engines.preprocess import analyze_page_scan_quality

        orig_path = self.page_image_path(page_id)
        if not orig_path.is_file():
            raise FileNotFoundError(f"Missing page image: {orig_path}")
        with Image.open(orig_path) as im:
            rgb = im.convert("RGB")
            rgb.load()
        quality = analyze_page_scan_quality(rgb)
        info = self.page_enhance_info(page_id)
        return {**info, **quality}

    def _geometry_meta_path(self, page_id: str) -> Path:
        return self.geometry_backup_dir / f"{page_id}.json"

    def _cleanup_geometry_backup(self, page_id: str) -> None:
        meta_path = self._geometry_meta_path(page_id)
        targets: list[Path] = [meta_path, self.geometry_backup_dir / f"{page_id}.xml"]
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    for key in ("backup_image", "backup_xml"):
                        val = meta.get(key)
                        if isinstance(val, str) and val:
                            targets.append(self.geometry_backup_dir / val)
            except Exception:
                pass
        if self.geometry_backup_dir.is_dir():
            for img_cand in self.geometry_backup_dir.glob(f"{page_id}.orig.*"):
                targets.append(img_cand)
        for target in targets:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass

    def page_geometry_info(self, page_id: str) -> dict[str, Any]:
        """Return non-destructive geometry rectification state for ``page_id``."""
        orig_path = self.page_image_path(page_id)
        if not orig_path.is_file():
            raise FileNotFoundError(f"Missing page image: {orig_path}")
        meta_path = self._geometry_meta_path(page_id)
        empty = {
            "page_id": page_id,
            "rectified": False,
            "applied_steps": [],
            "updated_at": None,
            "transform": None,
            "metrics": None,
            "archival_width": None,
            "archival_height": None,
            "manual_quad": None,
        }
        if not meta_path.is_file():
            return empty
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return empty
        if not isinstance(meta, dict):
            return empty
        backup_rel = meta.get("backup_image")
        if not isinstance(backup_rel, str) or not backup_rel:
            return empty
        if not (self.geometry_backup_dir / backup_rel).is_file():
            return empty
        transform_meta = meta.get("transform") if isinstance(meta.get("transform"), dict) else None
        metrics_meta = meta.get("metrics") if isinstance(meta.get("metrics"), dict) else None
        # A ``pending`` record means an earlier run died mid-way: the archival backup is the
        # source of truth, so the page counts as rectified and is restored from the backup.
        return {
            "page_id": page_id,
            "rectified": True,
            "status": str(meta.get("status") or "applied"),
            "applied_steps": list(meta.get("applied_steps") or []),
            "updated_at": meta.get("updated_at"),
            "transform": meta.get("transform"),
            "metrics": meta.get("metrics"),
            "archival_width": transform_meta.get("orig_w") if transform_meta else None,
            "archival_height": transform_meta.get("orig_h") if transform_meta else None,
            "manual_quad": metrics_meta.get("manual_quad") if metrics_meta else None,
        }

    def analyze_page_geometry(self, page_id: str) -> dict[str, Any]:
        """Analyze geometric distortion on ``page_id`` and merge current rectification state."""
        from typolith.engines.dewarp import analyze_page_geometry as _analyze_geom

        orig_path = self.page_image_path(page_id)
        if not orig_path.is_file():
            raise FileNotFoundError(f"Missing page image: {orig_path}")
        page = self.get_page(page_id)
        with Image.open(orig_path) as im:
            rgb = im.convert("RGB")
            rgb.load()
        diag = _analyze_geom(rgb, page=page)
        info = self.page_geometry_info(page_id)
        merged = {**diag, **info}
        if not merged.get("archival_width"):
            merged["archival_width"] = rgb.width
        if not merged.get("archival_height"):
            merged["archival_height"] = rgb.height
        return merged

    @staticmethod
    def _save_image_atomic_same_format(
        out_img: Image.Image,
        target_path: Path,
        *,
        source_save_meta: Mapping[str, Any] | None = None,
    ) -> None:
        ext = target_path.suffix.lower()
        fmt = "PNG"
        save_kw: dict[str, Any] = {}
        if ext in {".jpg", ".jpeg"}:
            fmt = "JPEG"
            save_kw["quality"] = 95
        elif ext in {".tif", ".tiff"}:
            fmt = "TIFF"
        elif ext == ".webp":
            fmt = "WEBP"
            save_kw["quality"] = 95
        elif ext == ".bmp":
            fmt = "BMP"
        else:
            save_kw["optimize"] = True
        if source_save_meta:
            for key in ("dpi", "icc_profile"):
                if key in source_save_meta and source_save_meta[key] is not None:
                    save_kw[key] = source_save_meta[key]
            if fmt == "TIFF" and source_save_meta.get("compression"):
                save_kw["compression"] = source_save_meta["compression"]
        tmp_path = target_path.with_name(f".{target_path.name}.tmp")
        try:
            out_img.save(tmp_path, format=fmt, **save_kw)
        except Exception:
            if fmt == "TIFF" and "compression" in save_kw:
                fallback_kw = {k: v for k, v in save_kw.items() if k != "compression"}
                out_img.save(tmp_path, format=fmt, **fallback_kw)
            else:
                raise
        os.replace(tmp_path, target_path)

    @staticmethod
    def _capture_live_line_edits(page: Page) -> dict[str, dict[str, Any]]:
        edits: dict[str, dict[str, Any]] = {}
        for reg in page.regions:
            for ln in reg.lines:
                edits[ln.id] = {
                    "text": ln.text,
                    "status": ln.status,
                    "styles": ln.styles,
                    "hypotheses": ln.hypotheses,
                    "lexical_edits": ln.lexical_edits,
                    "review_spans": ln.review_spans,
                    "conf": ln.conf,
                    "char_positions": ln.char_positions,
                }
        return edits

    @staticmethod
    def _restore_live_line_edits(page: Page, edits: Mapping[str, dict[str, Any]]) -> Page:
        if not edits:
            return page
        new_regions: list[TextRegion] = []
        for reg in page.regions:
            new_lines: list[TextLine] = []
            for ln in reg.lines:
                if ln.id in edits:
                    new_lines.append(ln.model_copy(update=edits[ln.id]))
                else:
                    new_lines.append(ln)
            new_regions.append(reg.model_copy(update={"lines": new_lines}))
        return page.model_copy(update={"regions": new_regions})

    @staticmethod
    def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def _live_xml_sha1(self, page_id: str) -> str | None:
        xml_path = self.page_xml_dir / f"{page_id}.xml"
        if not xml_path.is_file():
            return None
        return hashlib.sha1(xml_path.read_bytes()).hexdigest()

    def _live_space_transform(
        self,
        page_id: str,
        meta: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Describe the coordinate space of the live PAGE XML according to the geometry record.

        Returns the stored transform dict (live XML is rectified), ``{}`` when the live XML is known
        to be in archival space, or ``None`` when the record has no usable transform.
        """
        if not isinstance(meta, Mapping):
            return None
        tdict: Any = meta.get("transform")
        if str(meta.get("status") or "applied") == "pending":
            pre_sha = meta.get("pre_xml_sha1")
            if pre_sha and self._live_xml_sha1(page_id) != pre_sha:
                # The interrupted run already saved the XML in its target space.
                tdict = meta.get("pending_transform")
            if not tdict:
                return {}
        if isinstance(tdict, Mapping) and tdict:
            return dict(tdict)
        return None

    def _live_page_to_archival(
        self,
        page_id: str,
        live_page: Page,
        meta: Mapping[str, Any] | None,
    ) -> Page | None:
        """Map the live page (every line, incl. added/split/merged/recognized ones) into archival scan space.

        Returns ``None`` when ``meta`` carries no usable ``transform`` (callers then fall back to the
        archival XML snapshot plus a replay of text edits).
        """
        from typolith.engines.dewarp import PageGeometryTransform, remap_page_geometry

        tdict = self._live_space_transform(page_id, meta)
        if tdict is None:
            return None
        if not tdict:
            return live_page
        try:
            transform = PageGeometryTransform.from_dict(tdict)
        except (KeyError, TypeError, ValueError):
            return None
        return remap_page_geometry(live_page, transform, inverse=True)

    def _rectify_page_geometry_unlocked(
        self,
        page_id: str,
        *,
        mode: Literal["auto", "force"] = "auto",
        deskew: bool = True,
        dewarp: bool = True,
        perspective: bool = True,
        cleanup_shadows: bool = False,
        suppress_bleedthrough: bool = False,
        manual_quad: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        from dataclasses import asdict
        import numpy as np
        from typolith.engines.dewarp import (
            apply_geometry_transform_to_image,
            dewarp_page_image,
            remap_page_geometry,
        )
        from typolith.engines.enhance_guard import (
            assess_enhanced_discrepancy,
            extract_image_save_metadata,
        )

        live_page = self.get_page(page_id)
        orig_path = self.page_image_path(page_id)
        if not orig_path.is_file():
            raise FileNotFoundError(f"Missing page image: {orig_path}")

        prev_enh_info = self.page_enhance_info(page_id)
        prev_enh_img: Image.Image | None = None
        prev_enh_meta: dict[str, Any] | None = None
        if prev_enh_info.get("enhanced"):
            enh_img_path, enh_meta_path = self._enhanced_paths(page_id)
            try:
                if enh_img_path.is_file() and enh_meta_path.is_file():
                    with Image.open(enh_img_path) as eim:
                        prev_enh_img = eim.convert("RGB")
                        prev_enh_img.load()
                    loaded_em = json.loads(enh_meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_em, dict):
                        prev_enh_meta = loaded_em
            except Exception:
                prev_enh_img = None
                prev_enh_meta = None

        prev_info = self.page_geometry_info(page_id)
        previously_rectified = bool(prev_info.get("rectified"))
        meta_path = self._geometry_meta_path(page_id)

        source_img_path = orig_path
        source_page = live_page
        backup_image_name = f"{page_id}.orig{orig_path.suffix}"
        backup_xml_name = f"{page_id}.xml"

        prev_meta: dict[str, Any] | None = None
        # Lines edited after the first rectification (added, split, merged, recognized, proofread)
        # are carried over by mapping the live page back into archival space, not by an XML replay.
        live_edits: dict[str, dict[str, Any]] = {}
        if previously_rectified and meta_path.is_file():
            try:
                loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                prev_meta = loaded_meta if isinstance(loaded_meta, dict) else None
                b_img_rel = prev_meta.get("backup_image") if prev_meta else None
                if isinstance(b_img_rel, str) and (self.geometry_backup_dir / b_img_rel).is_file():
                    backup_image_name = b_img_rel
                    source_img_path = self.geometry_backup_dir / b_img_rel
            except Exception:
                prev_meta = None
                source_img_path = orig_path

        if prev_meta is not None:
            b_xml_rel = prev_meta.get("backup_xml")
            if isinstance(b_xml_rel, str) and b_xml_rel:
                backup_xml_name = b_xml_rel
            archival_live_page = self._live_page_to_archival(page_id, live_page, prev_meta)
            if archival_live_page is not None:
                source_page = archival_live_page
            else:
                # No usable stored transform: legacy fallback via the archival XML snapshot.
                try:
                    if isinstance(b_xml_rel, str) and (self.geometry_backup_dir / b_xml_rel).is_file():
                        source_page = read_page_xml(
                            self.geometry_backup_dir / b_xml_rel,
                            page_id=page_id,
                            index=live_page.index,
                        )
                        live_edits = self._capture_live_line_edits(live_page)
                except Exception:
                    source_page = live_page
                    live_edits = {}

        with Image.open(source_img_path) as im:
            source_save_meta = extract_image_save_metadata(source_img_path, im)
            orig_rgb = im.convert("RGB")
            orig_rgb.load()

        t0 = time.perf_counter()
        out_img, transform, metrics = dewarp_page_image(
            orig_rgb,
            mode=mode,
            page=source_page,
            deskew=deskew,
            dewarp=dewarp,
            perspective=perspective,
            cleanup_shadows=cleanup_shadows,
            suppress_bleedthrough=suppress_bleedthrough,
            separate_cleanup_layer=True,
            manual_quad=manual_quad,
        )
        elapsed_sec = time.perf_counter() - t0
        enhanced_img: Image.Image | None = metrics.pop("enhanced_image", None)
        applied_ops = list(metrics.get("applied_ops") or [])
        geo_ops = [op for op in applied_ops if op not in ("spine_shadow", "bleedthrough")]

        def _bg_luma_p90(img: Image.Image) -> float:
            from typolith.engines.memory_budget import compute_downsampled_luma_p90

            return compute_downsampled_luma_p90(img, max_side=1024)

        if not metrics.get("applied"):
            if previously_rectified:
                rev = self._revert_page_geometry_unlocked(page_id)
                return {**rev, "applied": False, "metrics": metrics}
            return {
                "applied": False,
                "metrics": metrics,
                **self.analyze_page_geometry(page_id),
            }

        if not geo_ops and enhanced_img is not None:
            if previously_rectified:
                self._revert_page_geometry_unlocked(page_id)
                live_page = self.get_page(page_id)
            self._write_enhanced_layer_atomic(
                page_id,
                enhanced_img,
                mode="cleanup",
                used_neural=False,
                bg_luma_before=_bg_luma_p90(orig_rgb),
                bg_luma_after=_bg_luma_p90(enhanced_img),
                source_mtime=orig_path.stat().st_mtime,
                discrepancy=(metrics.get("cleanup") or {}).get("discrepancy"),
            )
            self._invalidate_page_thumbs(page_id)
            self._invalidate_pass1_cache_safe(page_id)
            rt_info = {
                "backend": "enhance-classical",
                "model_id": "enhance_cleanup",
                "model_file": None,
                "device": "cpu",
                "providers": ["Classical"],
            }
            self.last_runtime_info = rt_info
            append_processing_log(
                self.root,
                make_log_entry(
                    operation="enhance",
                    engine="enhance-classical",
                    elapsed_sec=elapsed_sec,
                    page_id=page_id,
                    runtime_info=rt_info,
                    details={
                        "action": "cleanup_layer",
                        "mode": mode,
                        "applied_steps": applied_ops,
                    },
                ),
            )
            diag = self.analyze_page_geometry(page_id)
            return {
                **diag,
                "applied": True,
                "page": live_page.model_dump(),
                "metrics": metrics,
                "stats": self.index.get_stats(),
            }

        # Transactional order: (1) archival backups, (2) ``pending`` record, (3) replace the image,
        # (4) save the remapped XML, (5) flip the record to ``applied``.
        self.geometry_backup_dir.mkdir(parents=True, exist_ok=True)
        backup_img_path = self.geometry_backup_dir / backup_image_name
        backup_xml_path = self.geometry_backup_dir / backup_xml_name
        if not backup_img_path.is_file():
            tmp_bimg = backup_img_path.with_name(f".{backup_img_path.name}.tmp")
            shutil.copy2(orig_path, tmp_bimg)
            os.replace(tmp_bimg, backup_img_path)
        live_xml_path = self.page_xml_dir / f"{page_id}.xml"
        if not backup_xml_path.is_file() and live_xml_path.is_file():
            tmp_bxml = backup_xml_path.with_name(f".{backup_xml_path.name}.tmp")
            shutil.copy2(live_xml_path, tmp_bxml)
            os.replace(tmp_bxml, backup_xml_path)

        transform_dict = (
            transform.to_dict()
            if hasattr(transform, "to_dict")
            else asdict(transform)
        )
        # Transform describing the live XML as it is right now (``None`` = archival coordinates).
        prev_transform = (self._live_space_transform(page_id, prev_meta) or None) if prev_meta else None
        meta_base: dict[str, Any] = {
            "page_id": page_id,
            "backup_image": backup_image_name,
            "backup_xml": backup_xml_name if backup_xml_path.is_file() else None,
        }
        self._write_json_atomic(
            meta_path,
            {
                **meta_base,
                "status": "pending",
                "applied_steps": list((prev_meta or {}).get("applied_steps") or []),
                "transform": prev_transform,
                "pending_transform": transform_dict,
                "pre_xml_sha1": self._live_xml_sha1(page_id),
                "metrics": (prev_meta or {}).get("metrics"),
                "updated_at": round(time.time(), 3),
            },
        )

        self._save_image_atomic_same_format(
            out_img,
            orig_path,
            source_save_meta=source_save_meta,
        )
        new_orig_mtime = orig_path.stat().st_mtime

        remapped = remap_page_geometry(source_page, transform)
        remapped = self._restore_live_line_edits(remapped, live_edits)
        remapped.width = out_img.width
        remapped.height = out_img.height
        saved = self.save_page(remapped)

        if enhanced_img is not None:
            self._write_enhanced_layer_atomic(
                page_id,
                enhanced_img,
                mode="cleanup",
                used_neural=False,
                bg_luma_before=_bg_luma_p90(out_img),
                bg_luma_after=_bg_luma_p90(enhanced_img),
                source_mtime=new_orig_mtime,
                discrepancy=(metrics.get("cleanup") or {}).get("discrepancy"),
            )
        elif prev_enh_img is not None and prev_enh_meta is not None:
            warped_enh = apply_geometry_transform_to_image(prev_enh_img, transform)
            discrepancy = assess_enhanced_discrepancy(out_img, warped_enh)
            self._write_enhanced_layer_atomic(
                page_id,
                warped_enh,
                mode=str(prev_enh_meta.get("mode") or "light"),
                used_neural=bool(prev_enh_meta.get("used_neural")),
                bg_luma_before=prev_enh_meta.get("bg_luma_before"),
                bg_luma_after=prev_enh_meta.get("bg_luma_after"),
                source_mtime=new_orig_mtime,
                discrepancy=discrepancy,
            )
        else:
            self.clear_page_enhancement(page_id)

        self._invalidate_page_thumbs(page_id)
        self._invalidate_pass1_cache_safe(page_id)

        self._write_json_atomic(
            meta_path,
            {
                **meta_base,
                "status": "applied",
                "applied_steps": applied_ops,
                "transform": transform_dict,
                "metrics": metrics,
                "updated_at": round(time.time(), 3),
            },
        )

        rt_info = {
            "backend": "geometry-classical",
            "model_id": "dewarp_v1",
            "model_file": None,
            "device": "cpu",
            "providers": ["Classical"],
        }
        self.last_runtime_info = rt_info
        append_processing_log(
            self.root,
            make_log_entry(
                operation="enhance",
                engine="geometry-classical",
                elapsed_sec=elapsed_sec,
                page_id=page_id,
                runtime_info=rt_info,
                details={
                    "action": "geometry",
                    "mode": mode,
                    "applied_steps": list(metrics.get("applied_ops") or []),
                },
            ),
        )

        diag = self.analyze_page_geometry(page_id)
        return {
            **diag,
            "applied": True,
            "page": saved.model_dump(),
            "metrics": metrics,
            "stats": self.index.get_stats(),
        }

    @_locked
    def rectify_page_geometry(
        self,
        page_id: str,
        *,
        mode: Literal["auto", "force"] = "auto",
        deskew: bool = True,
        dewarp: bool = True,
        perspective: bool = True,
        cleanup_shadows: bool = False,
        suppress_bleedthrough: bool = False,
        manual_quad: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        """Rectify geometry non-destructively, backing up the archival image and PAGE XML."""
        return self._rectify_page_geometry_unlocked(
            page_id,
            mode=mode,
            deskew=deskew,
            dewarp=dewarp,
            perspective=perspective,
            cleanup_shadows=cleanup_shadows,
            suppress_bleedthrough=suppress_bleedthrough,
            manual_quad=manual_quad,
        )

    def _revert_page_geometry_unlocked(self, page_id: str) -> dict[str, Any]:
        live_page = self.get_page(page_id)
        orig_path = self.page_image_path(page_id)
        info = self.page_geometry_info(page_id)
        if not info.get("rectified"):
            return {
                "reverted": False,
                **self.analyze_page_geometry(page_id),
            }

        meta_path = self._geometry_meta_path(page_id)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        backup_img_path = self.geometry_backup_dir / str(meta["backup_image"])
        backup_xml_rel = meta.get("backup_xml")
        backup_xml_path = (
            self.geometry_backup_dir / str(backup_xml_rel)
            if isinstance(backup_xml_rel, str) and backup_xml_rel
            else None
        )

        # Map the live page (all lines, incl. new/split/merged/recognized ones) back to archival
        # space via the stored transform; legacy records without a transform replay text edits
        # onto the archival XML snapshot instead.
        archival_page = self._live_page_to_archival(page_id, live_page, meta)

        t0 = time.perf_counter()
        # Mark the revert as in-flight so an interruption can be recovered without double-mapping.
        self._write_json_atomic(
            meta_path,
            {
                **meta,
                "status": "pending",
                "pending_transform": None,
                "pre_xml_sha1": self._live_xml_sha1(page_id),
                "transform": self._live_space_transform(page_id, meta) or None,
                "updated_at": round(time.time(), 3),
            },
        )
        tmp_img = orig_path.with_name(f".{orig_path.name}.tmp")
        shutil.copy2(backup_img_path, tmp_img)
        os.replace(tmp_img, orig_path)

        with Image.open(orig_path) as im:
            restored_w, restored_h = im.size

        if archival_page is not None:
            restored_page = archival_page
        elif backup_xml_path is not None and backup_xml_path.is_file():
            live_edits = self._capture_live_line_edits(live_page)
            restored_page = read_page_xml(
                backup_xml_path,
                page_id=page_id,
                index=live_page.index,
            )
            restored_page = self._restore_live_line_edits(restored_page, live_edits)
        else:
            restored_page = live_page

        restored_page.width = restored_w
        restored_page.height = restored_h
        saved = self.save_page(restored_page)

        self._cleanup_geometry_backup(page_id)
        self.clear_page_enhancement(page_id)
        self._invalidate_page_thumbs(page_id)
        self._invalidate_pass1_cache_safe(page_id)
        elapsed_sec = time.perf_counter() - t0

        append_processing_log(
            self.root,
            make_log_entry(
                operation="enhance",
                engine="geometry-classical",
                elapsed_sec=elapsed_sec,
                page_id=page_id,
                details={"action": "geometry_revert"},
            ),
        )

        diag = self.analyze_page_geometry(page_id)
        return {
            **diag,
            "reverted": True,
            "page": saved.model_dump(),
            "stats": self.index.get_stats(),
        }

    @_locked
    def revert_page_geometry(self, page_id: str) -> dict[str, Any]:
        """Restore archival image and coordinates from ``.geometry_originals/`` while preserving text edits."""
        return self._revert_page_geometry_unlocked(page_id)

    def rectify_book_geometry(
        self,
        page_ids: list[str] | None = None,
        *,
        mode: Literal["auto", "force"] = "auto",
        deskew: bool = True,
        dewarp: bool = True,
        perspective: bool = True,
        cleanup_shadows: bool = False,
        suppress_bleedthrough: bool = False,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Batch-rectify geometry across selected or all pages, skipping clean pages in auto mode."""
        known = set(self.manifest.pages)
        if page_ids is not None:
            for pid in page_ids:
                if pid not in known:
                    raise KeyError(f"Unknown page_id: {pid}")
            targets = list(page_ids)
        else:
            targets = list(self.manifest.pages)

        t0 = time.perf_counter()
        rectified_pages: list[str] = []
        skipped_pages: list[str] = []
        per_page: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        cancelled = False
        processed = 0
        total_targets = len(targets)

        # The project lock is taken page by page (inside ``rectify_page_geometry``) so that other
        # editors are not blocked for the whole batch; one broken page never aborts the rest.
        for pid in targets:
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            if progress_cb is not None:
                progress_cb(
                    {
                        "done": processed,
                        "total": total_targets,
                        "current_page_id": pid,
                        "rectified_count": len(rectified_pages),
                        "skipped_count": len(skipped_pages),
                        "error_count": len(errors),
                    }
                )
            try:
                res = self.rectify_page_geometry(
                    pid,
                    mode=mode,
                    deskew=deskew,
                    dewarp=dewarp,
                    perspective=perspective,
                    cleanup_shadows=cleanup_shadows,
                    suppress_bleedthrough=suppress_bleedthrough,
                )
            except (FileNotFoundError, OSError, ValueError) as exc:
                errors.append({"page_id": pid, "error": str(exc)})
                processed += 1
                if progress_cb is not None:
                    progress_cb(
                        {
                            "done": processed,
                            "total": total_targets,
                            "current_page_id": pid,
                            "rectified_count": len(rectified_pages),
                            "skipped_count": len(skipped_pages),
                            "error_count": len(errors),
                        }
                    )
                continue
            was_applied = bool(res.get("applied"))
            if was_applied:
                rectified_pages.append(pid)
            else:
                skipped_pages.append(pid)
            per_page.append(
                {
                    "page_id": pid,
                    "applied": was_applied,
                    "applied_steps": list(res.get("applied_steps") or []),
                    "severity": res.get("severity"),
                    "skew_deg": res.get("skew_deg"),
                    "max_curl_px": res.get("max_curl_px"),
                    "keystone_ratio": res.get("keystone_ratio"),
                }
            )
            processed += 1
            if progress_cb is not None:
                progress_cb(
                    {
                        "done": processed,
                        "total": total_targets,
                        "current_page_id": pid,
                        "rectified_count": len(rectified_pages),
                        "skipped_count": len(skipped_pages),
                        "error_count": len(errors),
                    }
                )

        elapsed_sec = round(time.perf_counter() - t0, 3)
        return {
            "processed": processed,
            "rectified_count": len(rectified_pages),
            "skipped_count": len(skipped_pages),
            "rectified_pages": rectified_pages,
            "skipped_pages": skipped_pages,
            "cancelled": cancelled,
            "elapsed_sec": elapsed_sec,
            "pages": per_page,
            "errors": errors,
            "stats": self.index.get_stats(),
        }

    def analyze_medieval_layout(self, page_id: str) -> dict[str, Any]:
        """Run unified medieval layout analysis on ``page_id`` using its effective page image."""
        from typolith.engines.medieval_layout import analyze_medieval_page

        page = self.get_page(page_id)
        img_path = self.effective_page_image_path(page_id)
        rgb: Image.Image | None = None
        if img_path.is_file():
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.load()
        return analyze_medieval_page(page, image=rgb)

    @_locked
    def promote_implicit_table(self, page_id: str, line_ids: list[str]) -> dict[str, Any]:
        """Promote a group of existing lines into a dedicated ``table`` region and reconstruct it."""
        from typolith.proofread.tables import reconstruct_table_region

        unique_ids = list(dict.fromkeys(str(lid or "").strip() for lid in line_ids if str(lid or "").strip()))
        if len(unique_ids) < 2:
            raise ValueError("At least 2 line_ids are required to promote a table")
        target_set = set(unique_ids)

        page = self.get_page(page_id)
        moved_lines: list[TextLine] = []
        kept_regions: list[TextRegion] = []
        insert_order: int | None = None

        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            remaining: list[TextLine] = []
            for ln in reg.lines:
                if ln.id in target_set:
                    moved_lines.append(ln)
                    if insert_order is None:
                        insert_order = reg.reading_order
                else:
                    remaining.append(ln)
            if remaining:
                kept_regions.append(reg.model_copy(update={"lines": remaining}))
            elif not reg.lines:
                # Regions that were already empty before the move are never dropped.
                kept_regions.append(reg)

        if len(moved_lines) < 2:
            raise ValueError(f"Only {len(moved_lines)} matching lines found on page {page_id}; need at least 2")

        def _line_sort_key(ln: TextLine) -> tuple[int, int]:
            pts = ln.polygon or ln.baseline
            if not pts:
                return (0, 0)
            return (min(p[1] for p in pts), min(p[0] for p in pts))

        moved_lines.sort(key=_line_sort_key)
        all_pts = [pt for ln in moved_lines for pt in (ln.polygon or ln.baseline or [])]
        if all_pts:
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            poly = [(min(xs), min(ys)), (max(xs), min(ys)), (max(xs), max(ys)), (min(xs), max(ys))]
        else:
            poly = []

        existing_reg_ids = {r.id for r in kept_regions}
        tbl_idx = 1
        new_reg_id = f"{page_id}_tbl_{tbl_idx}"
        while new_reg_id in existing_reg_ids:
            tbl_idx += 1
            new_reg_id = f"{page_id}_tbl_{tbl_idx}"

        new_region = TextRegion(
            id=new_reg_id,
            reading_order=insert_order if insert_order is not None else len(kept_regions),
            region_type="table",
            polygon=poly,
            lines=moved_lines,
        )

        # Insert before or at insert_order, then normalize reading_order sequentially
        combined: list[TextRegion] = []
        inserted = False
        for reg in kept_regions:
            if not inserted and reg.reading_order >= new_region.reading_order:
                combined.append(new_region)
                inserted = True
            combined.append(reg)
        if not inserted:
            combined.append(new_region)

        normalized_regions: list[TextRegion] = []
        global_line_order = 0
        final_table_region: TextRegion | None = None
        for r_idx, reg in enumerate(combined):
            norm_lines: list[TextLine] = []
            for ln in reg.lines:
                norm_lines.append(ln.model_copy(update={"reading_order": global_line_order}))
                global_line_order += 1
            norm_reg = reg.model_copy(update={"reading_order": r_idx, "lines": norm_lines})
            normalized_regions.append(norm_reg)
            if norm_reg.id == new_reg_id:
                final_table_region = norm_reg

        page.regions = normalized_regions
        saved = self.save_page(page)

        img_path = self.effective_page_image_path(page_id)
        rgb: Image.Image | None = None
        if img_path.is_file():
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.load()

        reconstructed = reconstruct_table_region(
            final_table_region or new_region,
            page_id=page_id,
            image=rgb,
        )
        return {
            "page": saved.model_dump(),
            "region_id": new_reg_id,
            "table": reconstructed,
            "stats": self.index.get_stats(),
        }

    @_locked
    def split_spreads(
        self,
        page_ids: list[str] | None = None,
        *,
        dry_run: bool = False,
        force: bool = False,
        split_x: int | None = None,
        min_aspect: float = 1.25,
        reading_direction: Literal["ltr", "rtl"] = "ltr",
        overlap_px: int = 0,
        overwrite_verified: bool = False,
    ) -> dict[str, Any]:
        """Detect and split 2-page spread scans into separate logical pages while backing up originals."""
        from typolith.engines.spread import detect_spread_gutter

        known = set(self.manifest.pages)
        if page_ids is not None:
            for pid in page_ids:
                if pid not in known:
                    raise KeyError(f"Unknown page_id: {pid}")
            targets = list(page_ids)
        else:
            targets = list(self.manifest.pages)

        candidates: list[dict[str, Any]] = []
        detected_count = 0
        for pid in targets:
            img_path = self.page_image_path(pid)
            with Image.open(img_path) as im:
                det = detect_spread_gutter(im, min_aspect=min_aspect)
            page_obj = self.get_page(pid)
            has_verified = any(
                ln.status == "verified"
                for reg in page_obj.regions
                for ln in reg.lines
            )
            if det.is_spread:
                detected_count += 1
            entry = {
                "page_id": pid,
                **det.to_dict(),
                "has_verified": has_verified,
            }
            candidates.append(entry)

        if dry_run:
            return {
                "dry_run": True,
                "candidates": candidates,
                "detected_count": detected_count,
                "split_pages": [],
                "created_pages": [],
                "skipped_pages": [],
                "stats": self.index.get_stats(),
            }

        split_pages: list[str] = []
        created_pages: list[str] = []
        skipped_pages: list[dict[str, str]] = []
        manifest_pages = list(self.manifest.pages)
        used_ids = set(manifest_pages)
        backup_dir = self.root / ".spread_originals"
        explicit_split_x = split_x if (split_x is not None and len(targets) == 1) else None
        created_files: list[Path] = []
        obsolete_files: list[Path] = []
        parents_to_clear: list[str] = []

        def _alloc_child_ids(parent_id: str) -> tuple[str, str]:
            id_a = f"{parent_id}a"
            id_b = f"{parent_id}b"
            if id_a not in used_ids and id_b not in used_ids:
                used_ids.add(id_a)
                used_ids.add(id_b)
                return id_a, id_b
            # Fallback to unique sequential pNNNN ids if suffix already exists
            nums = []
            for pid_item in used_ids:
                m = re.match(r"^p(\d+)", pid_item)
                if m:
                    nums.append(int(m.group(1)))
            nxt = (max(nums) + 1) if nums else 1
            while f"p{nxt:04d}" in used_ids:
                nxt += 1
            first_id = f"p{nxt:04d}"
            used_ids.add(first_id)
            while f"p{nxt:04d}" in used_ids:
                nxt += 1
            second_id = f"p{nxt:04d}"
            used_ids.add(second_id)
            return first_id, second_id

        try:
            self._split_spread_candidates(
                candidates,
                force=force,
                overwrite_verified=overwrite_verified,
                explicit_split_x=explicit_split_x,
                overlap_px=overlap_px,
                reading_direction=reading_direction,
                min_aspect=min_aspect,
                manifest_pages=manifest_pages,
                alloc_child_ids=_alloc_child_ids,
                backup_dir=backup_dir,
                split_pages=split_pages,
                created_pages=created_pages,
                skipped_pages=skipped_pages,
                created_files=created_files,
                obsolete_files=obsolete_files,
                parents_to_clear=parents_to_clear,
            )
            if split_pages:
                new_manifest = self.manifest.model_copy(deep=True)
                new_manifest.pages = manifest_pages
                self._write_manifest(new_manifest)
        except BaseException:
            for created in created_files:
                try:
                    created.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        if split_pages:
            for parent_id in parents_to_clear:
                try:
                    self.clear_page_enhancement(parent_id)
                except (OSError, KeyError, FileNotFoundError):
                    pass
            for obsolete in obsolete_files:
                try:
                    obsolete.unlink(missing_ok=True)
                except OSError:
                    pass
            self.reindex()

        return {
            "dry_run": False,
            "candidates": candidates,
            "detected_count": detected_count,
            "split_pages": split_pages,
            "created_pages": created_pages,
            "skipped_pages": skipped_pages,
            "stats": self.index.get_stats(),
        }

    def _split_spread_candidates(
        self,
        candidates: list[dict[str, Any]],
        *,
        force: bool,
        overwrite_verified: bool,
        explicit_split_x: int | None,
        overlap_px: int,
        reading_direction: Literal["ltr", "rtl"],
        min_aspect: float,
        manifest_pages: list[str],
        alloc_child_ids: Callable[[str], tuple[str, str]],
        backup_dir: Path,
        split_pages: list[str],
        created_pages: list[str],
        skipped_pages: list[dict[str, str]],
        created_files: list[Path],
        obsolete_files: list[Path],
        parents_to_clear: list[str],
    ) -> None:
        """Write all child images/XML for the given candidates; the caller commits or rolls back."""
        from typolith.engines.spread import split_spread_image

        _alloc_child_ids = alloc_child_ids
        for cand in candidates:
            pid = str(cand["page_id"])
            if not (bool(cand["is_spread"]) or force):
                continue
            if bool(cand["has_verified"]) and not overwrite_verified:
                skipped_pages.append({"page_id": pid, "reason": "verified"})
                continue

            orig_path = self.page_image_path(pid)
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = backup_dir / f"{pid}.png"
            if not backup_path.is_file():
                backup_path.write_bytes(orig_path.read_bytes())

            with Image.open(orig_path) as im:
                rgb = im.convert("RGB")
                rgb.load()

            use_x = explicit_split_x if explicit_split_x is not None else int(cand["split_x"])
            first_img, second_img, _ = split_spread_image(
                rgb,
                split_x=use_x,
                overlap_px=overlap_px,
                reading_direction=reading_direction,
                min_aspect=min_aspect,
            )

            id_a, id_b = _alloc_child_ids(pid)
            pos = manifest_pages.index(pid)
            manifest_pages[pos : pos + 1] = [id_a, id_b]

            for child_id, child_img in ((id_a, first_img), (id_b, second_img)):
                child_png = self.pages_dir / f"{child_id}.png"
                tmp_png = child_png.with_name(f".{child_png.name}.tmp")
                created_files.append(child_png)
                child_img.save(tmp_png, format="PNG", optimize=True)
                os.replace(tmp_png, child_png)

                child_page = Page(
                    id=child_id,
                    index=0,
                    image_filename=f"{child_id}.png",
                    width=child_img.width,
                    height=child_img.height,
                    regions=[],
                    status="new",
                )
                child_xml = self.page_xml_dir / f"{child_id}.xml"
                created_files.append(child_xml)
                write_page_xml(child_page, child_xml)

            parents_to_clear.append(pid)
            obsolete_files.extend([orig_path, self.page_xml_dir / f"{pid}.xml"])
            split_pages.append(pid)
            created_pages.extend([id_a, id_b])

    def _page_index_map(self, manifest: ProjectManifest | None = None) -> dict[str, int]:
        m = self.manifest if manifest is None else manifest
        cache_pages = getattr(self, "_cached_page_index_pages", None)
        cache_map = getattr(self, "_cached_page_index_map", None)
        if cache_pages is m.pages and isinstance(cache_map, dict) and len(cache_map) == len(m.pages):
            return cache_map
        idx_map = {pid: idx for idx, pid in enumerate(m.pages)}
        self._cached_page_index_pages = m.pages
        self._cached_page_index_map = idx_map
        return idx_map

    def _prior_candidate_page_ids(self, *, exclude_page_ids: set[str] | None = None) -> list[str]:
        """Return manifest page IDs that may contain verified lines without loading unverified XMLs."""
        excluded = exclude_page_ids or set()
        pages = self.manifest.pages
        state_db = getattr(self, "state_db", None)
        if state_db is not None and hasattr(state_db, "list_verified_and_all_snapshot_page_ids"):
            try:
                ver_ids, all_snap_ids = state_db.list_verified_and_all_snapshot_page_ids()
                ver_set = set(ver_ids)
                return [
                    pid
                    for pid in pages
                    if pid not in excluded and (pid in ver_set or pid not in all_snap_ids)
                ]
            except Exception:
                pass
        elif state_db is not None and hasattr(state_db, "list_verified_snapshot_page_ids"):
            try:
                snap_count, cand_pids = state_db.list_verified_snapshot_page_ids()
                if snap_count == len(pages):
                    return [pid for pid in cand_pids if pid not in excluded]
            except Exception:
                pass
        return [pid for pid in pages if pid not in excluded]

    def get_page(self, page_id: str) -> Page:
        manifest = self.manifest
        page_index = self._page_index_map(manifest).get(page_id)
        if page_index is None:
            raise KeyError(f"Unknown page_id: {page_id}")
        xml_path = self.page_xml_dir / f"{page_id}.xml"
        snap = self.state_db.load_page_snapshot(page_id)
        if snap is not None:
            snap_page, meta = snap
            snap_page.index = page_index
            if meta.get("xml_synced") == 0 or not xml_path.is_file():
                try:
                    write_page_xml(snap_page, xml_path)
                    xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
                    self.state_db.mark_xml_synced(page_id, xml_sha)
                except OSError:
                    pass
                return snap_page
            stored_sha = meta.get("xml_sha256")
            if stored_sha:
                try:
                    has_ctrl = any(
                        ord(ch) < 32 and ch not in "\t\n\r"
                        for reg in snap_page.regions
                        for ln in reg.lines
                        for ch in ln.text
                    )
                    if not has_ctrl:
                        disk_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
                        if disk_sha == stored_sha:
                            return snap_page
                except OSError:
                    pass
            try:
                return read_page_xml(xml_path, page_id=page_id, index=page_index)
            except Exception:
                try:
                    write_page_xml(snap_page, xml_path)
                    xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
                    self.state_db.mark_xml_synced(page_id, xml_sha)
                except OSError:
                    pass
                return snap_page
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing PAGE XML file: {xml_path}")
        return read_page_xml(xml_path, page_id=page_id, index=page_index)

    @_locked
    def save_page(self, page: Page) -> Page:
        manifest = self.manifest
        if page.id not in manifest.pages:
            manifest.pages.append(page.id)
            self._write_manifest(manifest)
        page.index = manifest.pages.index(page.id)
        for region in page.regions:
            for line in region.lines:
                line.hypotheses = _sync_hypotheses(line)
        xml_path = self.page_xml_dir / f"{page.id}.xml"
        prev_snap = self.state_db.load_page_snapshot(page.id)
        self.state_db.save_page_snapshot(page, xml_synced=False)
        try:
            write_page_xml(page, xml_path)
        except OSError:
            if prev_snap is not None:
                prev_page, prev_meta = prev_snap
                try:
                    self.state_db.save_page_snapshot(
                        prev_page,
                        xml_sha256=prev_meta.get("xml_sha256"),
                        xml_synced=bool(prev_meta.get("xml_synced")),
                    )
                except Exception:
                    pass
            else:
                try:
                    self.state_db.delete_page_snapshots([page.id])
                except Exception:
                    pass
            raise
        xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
        self.state_db.mark_xml_synced(page.id, xml_sha)
        self.index.upsert_page(
            page,
            xml_mtime=xml_path.stat().st_mtime,
            script_profile=manifest.script_profile,
        )
        return page

    def sqlite_diagnostics(self) -> dict[str, Any]:
        """Return SQLite runtime safety, journal mode, synchronous, and integrity diagnostics."""
        return self.state_db.diagnostics()

    @_locked
    def backup_project(self, dst_dir: Path) -> dict[str, Any]:
        """Create a portable copy of the project using the SQLite online backup API."""
        dst = Path(dst_dir).resolve()
        if dst == self.root or dst.is_relative_to(self.root):
            raise ValueError("backup destination must be outside the source project directory")
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.manifest_path, dst / self.manifest_path.name)
        for rel_dir in ("pages", "page", "models"):
            src_sub = self.root / rel_dir
            if src_sub.is_dir():
                shutil.copytree(
                    src_sub,
                    dst / rel_dir,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.tmp", ".*.tmp"),
                )
        db_report = self.state_db.backup_to(dst / self.db_path.name)
        return {
            "ok": True,
            "dst_dir": str(dst),
            "pages_count": len(self.manifest.pages),
            "db_backup": db_report,
        }

    @_locked
    def delete_pages(self, page_ids: list[str]) -> dict[str, Any]:
        """Delete one or more pages, removing images, PAGE XML, caches, and updating manifest/index."""
        unique_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in page_ids:
            pid = str(raw_id or "").strip()
            if pid and pid not in seen:
                seen.add(pid)
                unique_ids.append(pid)
        if not unique_ids:
            raise ValueError("page_ids cannot be empty")

        manifest = self.manifest
        known = set(manifest.pages)
        for pid in unique_ids:
            if pid not in known:
                raise KeyError(f"Unknown page_id: {pid}")

        pages_root = self.pages_dir.resolve()
        images_to_unlink: list[Path] = []
        for pid in unique_ids:
            candidates = [self.pages_dir / f"{pid}.png"]
            xml_path = self.page_xml_dir / f"{pid}.xml"
            if xml_path.is_file():
                try:
                    page_obj = read_page_xml(xml_path, page_id=pid, index=0)
                    if page_obj.image_filename:
                        candidates.append(self.pages_dir / page_obj.image_filename)
                except Exception:
                    pass
            for cand in candidates:
                resolved = cand.resolve()
                if resolved.is_relative_to(pages_root) and resolved not in images_to_unlink:
                    images_to_unlink.append(resolved)

        target_set = set(unique_ids)
        new_manifest = manifest.model_copy(deep=True)
        new_manifest.pages = [pid for pid in manifest.pages if pid not in target_set]
        self._write_manifest(new_manifest)

        for img_path in images_to_unlink:
            try:
                img_path.unlink(missing_ok=True)
            except OSError:
                pass

        for pid in unique_ids:
            xml_path = self.page_xml_dir / f"{pid}.xml"
            try:
                xml_path.unlink(missing_ok=True)
            except OSError:
                pass
            enh_img, enh_meta = self._enhanced_paths(pid)
            for enh_target in (enh_img, enh_meta):
                try:
                    enh_target.unlink(missing_ok=True)
                except OSError:
                    pass
            self._cleanup_geometry_backup(pid)
            self._invalidate_page_thumbs(pid)

        self.state_db.delete_page_snapshots(unique_ids)
        self._invalidate_pass1_cache_pages_safe(unique_ids)
        self.reindex()
        return {
            "deleted": unique_ids,
            "remaining_pages": len(new_manifest.pages),
            "stats": self.index.get_stats(),
        }

    @_locked
    def delete_page(self, page_id: str) -> dict[str, Any]:
        """Delete a single page by ID."""
        return self.delete_pages([page_id])

    @_locked
    def update_line(
        self,
        page_id: str,
        line_id: str,
        text: str | None = None,
        status: LineStatus | None = None,
        styles: list[ColorSpan] | None = None,
        review_spans: list[ReviewSpan] | None = None,
        origin: EditOrigin | None = "user",
    ):
        page = self.get_page(page_id)
        for region in page.regions:
            for line in region.lines:
                if line.id == line_id:
                    if text is not None:
                        norm_new = unicodedata.normalize("NFC", text)
                        norm_old = unicodedata.normalize("NFC", line.text or "")
                        if norm_new != norm_old:
                            if line.baseline_ocr is None:
                                opt_hyp = next(
                                    (
                                        unicodedata.normalize("NFC", h.text)
                                        for h in line.hypotheses
                                        if h.source == "optical" and str(h.text or "").strip()
                                    ),
                                    None,
                                )
                                if opt_hyp is not None:
                                    line.baseline_ocr = opt_hyp
                                elif norm_old.strip():
                                    line.baseline_ocr = norm_old
                            if origin == "user":
                                from typolith.proofread.edit_journal import record_user_line_edit

                                record_user_line_edit(
                                    self,
                                    page_id=page_id,
                                    ln_before=line,
                                    after_text=norm_new,
                                )
                            if origin is not None:
                                line.last_edit_origin = origin
                        line.text = norm_new
                    if status is not None:
                        line.status = status
                    if styles is not None:
                        line.styles = styles
                    if review_spans is not None:
                        line.review_spans = review_spans
                    elif status == "verified":
                        line.review_spans = []
                    self.save_page(page)
                    return line
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    @_locked
    def revert_line_lexical_edit(
        self,
        page_id: str,
        line_id: str,
        edit_index: int | None = None,
    ) -> TextLine:
        """Revert one or all lexical-checker edits on a saved line and persist PAGE XML."""
        from typolith.engines.lex_checker import revert_lexical_edit

        page = self.get_page(page_id)
        for region in page.regions:
            for idx, line in enumerate(region.lines):
                if line.id == line_id:
                    reverted = revert_lexical_edit(line, edit_index=edit_index)
                    region.lines[idx] = reverted
                    self.save_page(page)
                    return reverted
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def crop_line_png(
        self,
        page_id: str,
        line_id: str,
        pad: int = 8,
        view: Literal["auto", "original", "enhanced"] = "auto",
    ) -> bytes:
        page = self.get_page(page_id)
        target = None
        for region in page.regions:
            for line in region.lines:
                if line.id == line_id:
                    target = line
                    break
            if target is not None:
                break
        if target is None:
            raise KeyError(f"Line {line_id} not found on page {page_id}")

        img_path = self.effective_page_image_path(page_id, prefer_enhanced=(view != "original"))
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            pts = target.polygon or target.baseline
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0 = max(0, min(xs) - pad)
                y0 = max(0, min(ys) - pad)
                x1 = min(w, max(xs) + pad)
                y1 = min(h, max(ys) + pad)
                if target.polygon and len(target.polygon) >= 3:
                    mask = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
                    shifted = [(px - x0, py - y0) for px, py in target.polygon]
                    ImageDraw.Draw(mask).polygon(shifted, fill=255)
                    bg = Image.new("RGB", mask.size, (255, 255, 255))
                    bg.paste(rgb.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))), (0, 0), mask)
                    crop = bg
                else:
                    crop = rgb.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
            else:
                crop = rgb
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            return buf.getvalue()

    def crop_word_png(
        self,
        page_id: str,
        line_id: str,
        *,
        start: int,
        end: int,
        pad_x: int = 14,
        pad_y: int = 8,
        view: Literal["auto", "original", "enhanced"] = "auto",
    ) -> bytes:
        """Crop a padded word box from `page_id` / `line_id` using `char_positions` or proportional bounds."""
        from typolith.proofread.clusters import estimate_word_crop_box

        page = self.get_page(page_id)
        target = None
        for region in page.regions:
            for line in region.lines:
                if line.id == line_id:
                    target = line
                    break
            if target is not None:
                break
        if target is None:
            raise KeyError(f"Line {line_id} not found on page {page_id}")

        img_path = self.effective_page_image_path(page_id, prefer_enhanced=(view != "original"))
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            box = estimate_word_crop_box(
                target,
                int(start),
                int(end),
                page_width=w,
                page_height=h,
                pad_x=pad_x,
                pad_y=pad_y,
            )
            crop = rgb.crop(box) if box is not None else rgb
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            return buf.getvalue()

    def reindex(self) -> dict[str, int]:
        return self.index.rebuild_from_xml(
            self.page_xml_dir,
            self.manifest.pages,
            script_profile=self.manifest.script_profile,
        )

    def segment_page(
        self,
        page_id: str,
        backend: str = "auto",
        raise_top_px: int | None = None,
        auto_raise_top: bool | None = None,
        overwrite_verified: bool = False,
        preserve_proofread: bool = False,
        layout_model_path: Path | None = None,
        eynollah_models_dir: Path | None = None,
        device: str = "auto",
    ) -> tuple[Page, str]:
        """Run layout segmentation on a page and persist updated PAGE XML + index."""
        from typolith.engines.layout import get_layout_engine
        from typolith.engines.layout_editor import match_lines_preserve_text

        page = self.get_page(page_id)
        has_verified = any(
            line.status == "verified"
            for region in page.regions
            for line in region.lines
        )
        if has_verified and not overwrite_verified and not preserve_proofread:
            raise ValueError("Page contains verified lines; pass overwrite_verified=True to re-segment")

        effective_raise = self.manifest.raise_top_px if raise_top_px is None else raise_top_px
        effective_auto = self.manifest.auto_raise_top if auto_raise_top is None else auto_raise_top
        t0 = time.perf_counter()
        layout_kw: dict[str, Any] = {"backend": backend}
        if _accepts_kwarg(get_layout_engine, "layout_model_path"):
            layout_kw["layout_model_path"] = layout_model_path
        if _accepts_kwarg(get_layout_engine, "eynollah_models_dir"):
            eff_eyn_dir = eynollah_models_dir
            if eff_eyn_dir is None and self.manifest.eynollah_models_dir:
                eff_eyn_dir = Path(self.manifest.eynollah_models_dir)
            layout_kw["eynollah_models_dir"] = eff_eyn_dir
        if _accepts_kwarg(get_layout_engine, "device"):
            layout_kw["device"] = device
        engine = get_layout_engine(**layout_kw)
        regions = engine.segment_page(
            image_path=self.effective_page_image_path(page.id),
            page_id=page.id,
            raise_top_px=effective_raise,
            auto_raise_top=effective_auto,
        )
        elapsed_sec = time.perf_counter() - t0
        rt_fn = getattr(engine, "runtime_info", None)
        rt_info = rt_fn() if callable(rt_fn) else {
            "backend": engine.name,
            "model_id": engine.name,
            "device": device,
            "providers": [],
        }
        self.last_runtime_info = rt_info
        if preserve_proofread and page.regions:
            regions, _preserve_summary = match_lines_preserve_text(
                page,
                regions,
                protect_verified=True,
            )
        page.regions = regions
        page.status = "segmented"
        saved = self.save_page(page)
        line_count = sum(len(r.lines) for r in saved.regions)
        append_processing_log(
            self.root,
            make_log_entry(
                operation="segment",
                engine=engine.name,
                elapsed_sec=elapsed_sec,
                page_id=page_id,
                runtime_info=rt_info,
                lines_processed=line_count,
                details={
                    "requested_backend": backend,
                    "regions": len(saved.regions),
                    "requested_device": device,
                },
            ),
        )
        return saved, engine.name

    def _discover_local_optical_models(self) -> tuple[list[str], Any]:
        """Discover non-companion optical models across project and repo folders plus registry."""
        from typolith.engines.registry import load_model_registry
        from typolith.engines.router import is_companion_optical_artifact

        proj_models_dir = self.root / "models"
        repo_models_dir = Path(__file__).resolve().parents[3] / "models"
        seen_paths: set[str] = set()
        seen_names: set[str] = set()
        local_models: list[str] = []
        for mdir in (proj_models_dir, repo_models_dir):
            if not mdir.is_dir():
                continue
            for item in sorted(mdir.iterdir()):
                if not item.is_file() or item.suffix.lower() not in {".onnx", ".safetensors", ".mlmodel"}:
                    continue
                if is_companion_optical_artifact(item):
                    continue
                res = item.resolve()
                s = str(res)
                nk = item.name.lower()
                if s in seen_paths or nk in seen_names:
                    continue
                seen_paths.add(s)
                seen_names.add(nk)
                local_models.append(s)
        registry = load_model_registry(proj_models_dir, repo_models_dir, local_models)
        return local_models, registry

    def resolve_auto_script_models(self, default_model_path: Path | None = None) -> dict[str, Path]:
        """Discover local OCR models and map them by script profile/filename for routing."""
        from typolith.engines.router import auto_resolve_script_models

        local_models, registry = self._discover_local_optical_models()
        return auto_resolve_script_models(
            local_models,
            registry=registry,
            default_model_path=default_model_path,
        )

    def recommend_pack_for_page(
        self,
        page_id: str,
        *,
        max_sample_lines: int = 20,
        power_mode: str = "normal",
        style_model_path: Path | None = None,
    ) -> dict[str, Any]:
        """Recommend an installed optical pack (and auxiliary bilingual packs) from a page's lines."""
        from typolith.engines.router import infer_pack_family, recommend_pack_for_lines

        page = self.get_page(page_id)
        img_path = self.effective_page_image_path(page_id)
        lines = [ln for reg in page.regions for ln in reg.lines]
        local_models, registry = self._discover_local_optical_models()
        preferred_family = infer_pack_family(getattr(self.manifest, "script_profile", "") or "", "")
        return recommend_pack_for_lines(
            img_path,
            lines,
            local_models,
            registry=registry,
            preferred_family=preferred_family,
            style_model_path=style_model_path,
            power_mode=power_mode,  # type: ignore[arg-type]
            max_sample_lines=max_sample_lines,
        )

    def recommend_pack_for_pages(
        self,
        page_ids: list[str] | None = None,
        *,
        max_pages: int = 5,
        max_sample_lines: int = 24,
        power_mode: str = "normal",
        style_model_path: Path | None = None,
    ) -> dict[str, Any]:
        """Recommend an optical pack across one or more segmented pages of the project."""
        from typolith.engines.router import infer_pack_family, recommend_pack_for_pages

        page_items: list[tuple[str, Path, list[TextLine]]] = []
        if page_ids:
            for pid in page_ids:
                pg = self.get_page(pid)
                lns = [ln for reg in pg.regions for ln in reg.lines]
                page_items.append((pid, self.effective_page_image_path(pid), lns))
        else:
            segmented: list[tuple[str, Path, list[TextLine]]] = []
            for pid in self.manifest.pages:
                pg = self.get_page(pid)
                lns = [ln for reg in pg.regions for ln in reg.lines]
                if any(ln.polygon or ln.baseline for ln in lns):
                    segmented.append((pid, self.effective_page_image_path(pid), lns))
            if max_pages > 0 and len(segmented) > max_pages:
                n_seg = len(segmented)
                page_items = [segmented[int(i * n_seg / max_pages)] for i in range(max_pages)]
            else:
                page_items = segmented

        local_models, registry = self._discover_local_optical_models()
        preferred_family = infer_pack_family(getattr(self.manifest, "script_profile", "") or "", "")
        return recommend_pack_for_pages(
            page_items,
            local_models,
            registry=registry,
            preferred_family=preferred_family,
            style_model_path=style_model_path,
            power_mode=power_mode,  # type: ignore[arg-type]
            max_sample_lines=max_sample_lines,
        )

    def _xml_mtime(self, page_id: str) -> int:
        xml_path = self.page_xml_dir / f"{page_id}.xml"
        return xml_path.stat().st_mtime_ns if xml_path.is_file() else 0

    def _warm_start_book_adapter(
        self,
        optical_engine: Any,
        *,
        exclude_page_ids: set[str] | None = None,
        max_lines: int = 96,
        weight: float = 4.0,
    ) -> int:
        """Warm-start the engine's analytical book adapter from persisted weights and verified lines."""
        adapter = getattr(optical_engine, "book_adapter", None)
        observe_fn = getattr(optical_engine, "observe_verified_crop", None)
        if adapter is None or not callable(observe_fn):
            return 0

        from typolith.engines.optical import dewarp_baseline_crop
        from typolith.proofread.book_adapt import (
            _collect_verified_lines_detailed,
            _select_prioritized_lines,
            load_active_book_adapter_path,
        )

        excluded = set(exclude_page_ids or set())
        loaded_from_disk = False
        active_saved = load_active_book_adapter_path(self)
        if active_saved is not None:
            adapter_path, saved_meta = active_saved
            trained_pids = {str(p) for p in (saved_meta.get("trained_page_ids") or [])}
            load_fn = getattr(optical_engine, "load_book_adapter_file", None)
            if callable(load_fn) and not (excluded & trained_pids):
                if load_fn(adapter_path):
                    loaded_from_disk = True
                    adapter = getattr(optical_engine, "book_adapter", None)

        if adapter is None:
            return 0

        observed_ids = set(getattr(adapter, "_observed_line_ids", set()) or set())
        _, verified_items = _collect_verified_lines_detailed(self, exclude_page_ids=excluded)
        unseen_items = [
            it
            for it in verified_items
            if f"{it['page_id']}:{it['line_id']}" not in observed_ids
        ]
        selected_items = _select_prioritized_lines(unseen_items, max_lines)
        supports_line_id = _accepts_kwarg(observe_fn, "line_id")

        used_lines = 0
        total_observed_frames = 0
        by_page: dict[str, list[dict[str, Any]]] = {}
        for it in selected_items:
            by_page.setdefault(it["page_id"], []).append(it)

        for pid, page_items in by_page.items():
            try:
                img_path = self.effective_page_image_path(pid)
                with Image.open(img_path) as im:
                    rgb_img = im.convert("RGB")
                    rgb_img.load()
            except Exception:
                continue
            for it in page_items:
                try:
                    crop, _ = dewarp_baseline_crop(rgb_img, it["line"])
                    obs_kw: dict[str, Any] = {"weight": weight, "recompute": False}
                    if supports_line_id:
                        obs_kw["line_id"] = f"{pid}:{it['line_id']}"
                    obs = observe_fn(crop, it["text"], **obs_kw)
                except Exception:
                    continue
                total_observed_frames += int(obs or 0)
                used_lines += 1

        if total_observed_frames > 0:
            recompute_fn = getattr(optical_engine, "recompute_book_adapter", None)
            if callable(recompute_fn):
                recompute_fn()
            else:
                adapter.recompute()
        elif loaded_from_disk and used_lines == 0:
            return len(getattr(adapter, "_observed_line_ids", set()) or set())
        return used_lines

    def _invalidate_pass1_cache_pages_safe(self, page_ids: list[str]) -> None:
        if not page_ids:
            return
        try:
            from typolith.proofread.pass1_cache import invalidate_pass1_cache_pages

            invalidate_pass1_cache_pages(self, page_ids)
        except OSError:
            pass

    def _invalidate_pass1_cache_safe(self, page_id: str) -> None:
        self._invalidate_pass1_cache_pages_safe([page_id])

    def _persist_pass1_cache(self, page_id: str, records: Any) -> None:
        if not isinstance(records, dict) or not records:
            return
        from typolith.proofread.live_book import save_pass1_cache

        with self._lock:
            save_pass1_cache(self, page_id, records)

    def _commit_ocr_result(
        self,
        page: Page,
        xml_mtime_before: int,
        snapshot: dict[str, tuple[Any, ...]],
    ) -> Page:
        """Save OCR output, keeping lines that were verified or edited on disk during inference."""
        _ = xml_mtime_before
        with self._lock:
            disk_page = self.get_page(page.id)
            has_disk_lines = any(len(r.lines) > 0 for r in disk_page.regions)
            if has_disk_lines:
                page, _merge_stats = merge_ocr_preserving_verified(
                    disk_page,
                    page,
                    base_snapshot=snapshot,
                    overwrite_verified=False,
                )
            else:
                has_lines = any(len(r.lines) > 0 for r in page.regions)
                all_verified = has_lines and all(
                    ln.status == "verified" for r in page.regions for ln in r.lines
                )
                page.status = "verified" if all_verified else "ocr"
            return self.save_page(page)

    def recognize_page(
        self,
        page_id: str,
        model_path: Path,
        backend: str = "auto",
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: Literal["off", "auto", "restore", "neural"] | None = None,
        power_mode: Literal["quiet", "normal", "max"] = "normal",
        secondary_model_path: Path | None = None,
        secondary_backend: str = "auto",
        auto_verify_agree: bool = False,
        auto_verify_min_conf: float = 0.90,
        page_image: Image.Image | None = None,
        script_models: Mapping[str, str | Path] | None = None,
        auto_route_scripts: bool = False,
        route_min_conf: float = 0.65,
        use_book_lm: bool = True,
        device: str = "auto",
        fast_draft: bool = False,
        review_strictness: str | float | None = None,
        recognition_mode: Literal["auto", "fast", "quality"] = "auto",
    ) -> tuple[Page, str]:
        """Run optical CTC recognition (with optional 2-model arbitration or per-line script routing)."""
        from typolith.engines.decoder import BlendedCharLM
        from typolith.engines.optical import arbitrate_optical_lines, load_optical_engine
        from typolith.engines.preprocess import DEFAULT_RESTORE_MODE
        from typolith.engines.router import normalize_script_models, route_and_recognize_lines
        from typolith.proofread.book_adapt import load_active_book_lm

        if secondary_model_path is not None and (script_models or auto_route_scripts):
            raise ValueError("Cannot combine secondary_model_path arbitration with per-line script routing")

        eff_restore = DEFAULT_RESTORE_MODE if restore_scan is None else restore_scan
        self.last_aux_styled_line_ids = set()
        page = self.get_page(page_id)
        xml_mtime_before = self._xml_mtime(page_id)
        snapshot = _line_snapshot(page)
        lines = [line for region in page.regions for line in region.lines]
        if not lines:
            raise ValueError(f"Page {page_id} has no segmented lines; run segment first")

        primary_path = Path(model_path)
        image_path = self.effective_page_image_path(page_id)
        enh_info = self.page_enhance_info(page_id)
        if enh_info["enhanced"] and eff_restore == "neural" and enh_info.get("mode") == "deep":
            eff_restore = "off"

        eff_script_models: dict[str, Path] | None = None
        if script_models:
            eff_script_models = normalize_script_models(script_models)
        elif auto_route_scripts:
            eff_script_models = self.resolve_auto_script_models(primary_path)

        active_book_lm = load_active_book_lm(self) if use_book_lm else None

        def _book_lm_extra(eng: Any) -> dict[str, Any]:
            if active_book_lm is None or not _accepts_kwarg(eng.recognize_lines, "char_lm_override"):
                return {}
            book_lm, book_weight = active_book_lm
            base_lm = getattr(eng, "char_lm", None)
            return {
                "char_lm_override": (
                    BlendedCharLM(base_lm, book_lm, book_weight) if base_lm is not None else book_lm
                )
            }

        t0 = time.perf_counter()
        rt_info: dict[str, Any] | None = None
        extra_kw: dict[str, Any] = {"restore_scan": eff_restore} if eff_restore != "off" else {}
        if eff_script_models is not None or auto_route_scripts:
            self.last_arbitration_report = None
            recognized, routing_report = route_and_recognize_lines(
                image_path=image_path,
                lines=lines,
                default_model_path=primary_path,
                script_models=eff_script_models or {},
                backend=backend,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=detect_rubric,
                rubric_preprocess=rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=eff_restore,
                power_mode=power_mode,
                device=device,
                min_script_conf=route_min_conf,
                page_image=page_image,
                book_char_lm=active_book_lm,
                recognition_mode=recognition_mode,
            )
            self.last_routing_report = routing_report
            if routing_report.get("enabled") and routing_report.get("models_used"):
                engine_label = f"routed({','.join(sorted(set(routing_report['models_used'].values())))})"
                rts = routing_report.get("runtimes") or []
                rt_info = rts[0] if rts else {"backend": engine_label, "model_id": primary_path.stem, "model_file": primary_path.name, "device": device, "providers": []}
            else:
                engine_label = backend if backend != "auto" else "onnx-ctc"
                rt_info = routing_report.get("runtime") or {"backend": engine_label, "model_id": primary_path.stem, "model_file": primary_path.name, "device": device, "providers": []}
        elif secondary_model_path is None:
            self.last_arbitration_report = None
            self.last_routing_report = None
            engine = load_optical_engine(
                model_path=primary_path,
                backend=backend,
                power_mode=power_mode,
                device=device,
            )
            self._warm_start_book_adapter(engine, exclude_page_ids={page_id})
            if _accepts_kwarg(engine.recognize_lines, "doc_prior"):
                from typolith.engines.lex_checker import DocumentLexiconPrior

                shared_doc_prior = DocumentLexiconPrior()
                for existing_pid in self._prior_candidate_page_ids(exclude_page_ids={page_id}):
                    try:
                        existing_pg = self.get_page(existing_pid)
                        shared_doc_prior.observe_page(existing_pg)
                    except Exception:
                        continue
                extra_kw["doc_prior"] = shared_doc_prior
            if page_image is not None and _accepts_kwarg(engine.recognize_lines, "page_image"):
                extra_kw["page_image"] = page_image
            if fast_draft and _accepts_kwarg(engine.recognize_lines, "fast_draft"):
                extra_kw["fast_draft"] = True
            if review_strictness is not None and _accepts_kwarg(engine.recognize_lines, "review_strictness"):
                extra_kw["review_strictness"] = review_strictness
            if recognition_mode != "auto" and _accepts_kwarg(engine.recognize_lines, "recognition_mode"):
                extra_kw["recognition_mode"] = recognition_mode
            extra_kw.update(_book_lm_extra(engine))
            recognized = engine.recognize_lines(
                image_path=image_path,
                lines=lines,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=detect_rubric,
                rubric_preprocess=rubric_preprocess,
                normalize_dark=normalize_dark,
                **extra_kw,
            )
            self._persist_pass1_cache(page_id, getattr(engine, "last_pass1_line_records", None))
            self.last_aux_styled_line_ids = set(getattr(engine, "last_aux_styled_line_ids", set()))
            self.last_aux_styled_line_ids_by_page[page_id] = set(self.last_aux_styled_line_ids)
            engine_label = engine.name
            rt_fn = getattr(engine, "runtime_info", None)
            rt_info = rt_fn() if callable(rt_fn) else {
                "backend": engine_label,
                "model_id": primary_path.stem,
                "model_file": primary_path.name,
                "device": device,
                "providers": [],
            }
        else:
            self.last_routing_report = None
            sec_path = Path(secondary_model_path)
            if sec_path.resolve() == primary_path.resolve():
                raise ValueError("Secondary optical model must differ from the primary model")
            engine_a = load_optical_engine(
                model_path=primary_path,
                backend=backend,
                power_mode=power_mode,
                device=device,
            )
            engine_b = load_optical_engine(
                model_path=sec_path,
                backend=secondary_backend,
                power_mode=power_mode,
                device=device,
            )
            supports_page_a = _accepts_kwarg(engine_a.recognize_lines, "page_image")
            supports_page_b = _accepts_kwarg(engine_b.recognize_lines, "page_image")
            shared_page_image: Image.Image | None = None
            if page_image is not None:
                shared_page_image = page_image
            elif supports_page_a or supports_page_b:
                with Image.open(image_path) as im:
                    shared_page_image = im.convert("RGB")
                    shared_page_image.load()
            extra_a = {
                **extra_kw,
                **_book_lm_extra(engine_a),
                **({"page_image": shared_page_image} if supports_page_a else {}),
            }
            extra_b = {
                **extra_kw,
                **_book_lm_extra(engine_b),
                **({"page_image": shared_page_image} if supports_page_b else {}),
            }
            primary_lines = engine_a.recognize_lines(
                image_path=image_path,
                lines=lines,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=detect_rubric,
                rubric_preprocess=rubric_preprocess,
                normalize_dark=normalize_dark,
                **extra_a,
            )
            secondary_lines = engine_b.recognize_lines(
                image_path=image_path,
                lines=lines,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=False,
                rubric_preprocess=rubric_preprocess,
                normalize_dark=normalize_dark,
                **extra_b,
            )
            recognized, report = arbitrate_optical_lines(
                lines,
                primary_lines,
                secondary_lines,
                low_conf_threshold=low_conf_threshold,
                auto_verify_agree=auto_verify_agree,
                auto_verify_min_conf=auto_verify_min_conf,
            )
            self.last_arbitration_report = report
            engine_label = f"{engine_a.name}+{engine_b.name}"
            rt_a = engine_a.runtime_info() if hasattr(engine_a, "runtime_info") else {}
            rt_info = {
                "backend": engine_label,
                "model_id": f"{rt_a.get('model_id', primary_path.stem)}+{sec_path.stem}",
                "model_file": primary_path.name,
                "device": rt_a.get("device", device),
                "providers": rt_a.get("providers", []),
                "precision": rt_a.get("precision", "fp32"),
                "is_12in1": bool(rt_a.get("is_12in1", False)),
            }

        elapsed_sec = time.perf_counter() - t0
        self.last_runtime_info = rt_info
        by_id = {line.id: line for line in recognized}
        for region in page.regions:
            region.lines = [by_id.get(line.id, line) for line in region.lines]

        saved_page = self._commit_ocr_result(page, xml_mtime_before, snapshot)
        append_processing_log(
            self.root,
            make_log_entry(
                operation="ocr",
                engine=engine_label,
                elapsed_sec=elapsed_sec,
                page_id=page_id,
                runtime_info=rt_info,
                lines_processed=len(lines),
                details={
                    "power_mode": power_mode,
                    "requested_device": device,
                    "precision": (rt_info or {}).get("precision"),
                    "is_12in1": bool((rt_info or {}).get("is_12in1", False)),
                    "restore_scan": eff_restore,
                    "recognition_mode": recognition_mode,
                },
            ),
        )
        return saved_page, engine_label

    def get_processing_log(
        self,
        *,
        page_id: str | None = None,
        operation: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Return project/page processing log entries and aggregate hardware/model summary."""
        return {
            "entries": read_processing_log(
                self.root,
                page_id=page_id,
                operation=operation,
                limit=limit,
            ),
            "summary": summarize_processing_log(self.root),
        }

    def recognize_book_two_pass(
        self,
        page_ids: list[str] | None = None,
        *,
        model_path: Path,
        backend: str = "auto",
        device: str = "auto",
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: Literal["off", "auto", "restore", "neural"] | None = None,
        power_mode: Literal["quiet", "normal", "max"] = "normal",
        use_book_lm: bool = True,
        review_strictness: str | float | None = None,
        recognition_mode: Literal["auto", "fast", "quality"] = "auto",
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        continue_on_error: bool = False,
        on_page_error: Callable[[str, Exception], None] | None = None,
    ) -> dict[str, Any]:
        """Run 2-pass book recognition: Pass 1 fast draft builds full-book prior -> Pass 2 refines only flagged lines."""
        import time

        from typolith.engines.decoder import BlendedCharLM
        from typolith.engines.lex_checker import DocumentLexiconPrior
        from typolith.engines.optical import load_optical_engine
        from typolith.engines.preprocess import DEFAULT_RESTORE_MODE
        from typolith.proofread.book_adapt import load_active_book_lm

        t0 = time.monotonic()
        eff_restore = DEFAULT_RESTORE_MODE if restore_scan is None else restore_scan
        target_ids = list(page_ids) if page_ids is not None else list(self.manifest.pages)
        primary_path = Path(model_path)
        engine = load_optical_engine(
            model_path=primary_path,
            backend=backend,
            power_mode=power_mode,
            device=device,
        )
        supports_fast_draft = _accepts_kwarg(engine.recognize_lines, "fast_draft")
        supports_only_ids = _accepts_kwarg(engine.recognize_lines, "only_line_ids")
        supports_doc_prior = _accepts_kwarg(engine.recognize_lines, "doc_prior")
        supports_page_img = _accepts_kwarg(engine.recognize_lines, "page_image")
        supports_review_strictness = _accepts_kwarg(engine.recognize_lines, "review_strictness")
        supports_book_m7 = _accepts_kwarg(engine.recognize_lines, "book_m7_context")
        supports_recognition_mode = _accepts_kwarg(engine.recognize_lines, "recognition_mode")

        active_book_lm = load_active_book_lm(self) if use_book_lm else None
        extra_lm: dict[str, Any] = {}
        if active_book_lm is not None and _accepts_kwarg(engine.recognize_lines, "char_lm_override"):
            book_lm, book_weight = active_book_lm
            base_lm = getattr(engine, "char_lm", None)
            extra_lm["char_lm_override"] = (
                BlendedCharLM(base_lm, book_lm, book_weight) if base_lm is not None else book_lm
            )

        # Warm-start book adapter before Pass 1 when verified pages or persisted adapter exist
        self._warm_start_book_adapter(engine)

        # Pass 1: fast draft (or direct full-line Teacher in quality mode) across all segmented pages
        self.last_aux_styled_line_ids_by_page = {}
        cancelled = False
        pass1_pages = 0
        pass1_lines = 0
        pass1_records: dict[str, dict[str, Any]] = {}
        for pid in target_ids:
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            try:
                pg = self.get_page(pid)
                lines = [ln for reg in pg.regions for ln in reg.lines]
                if not lines:
                    continue
                pass1_pages += 1
                pass1_lines += len(lines)
                xml_mtime_before = self._xml_mtime(pid)
                snapshot = _line_snapshot(pg)
                p_restore = eff_restore
                enh_info = self.page_enhance_info(pid)
                if enh_info["enhanced"] and p_restore == "neural" and enh_info.get("mode") == "deep":
                    p_restore = "off"
                kw: dict[str, Any] = {**extra_lm}
                if p_restore != "off":
                    kw["restore_scan"] = p_restore
                if supports_fast_draft and recognition_mode != "quality":
                    kw["fast_draft"] = True
                if supports_recognition_mode and recognition_mode != "auto":
                    kw["recognition_mode"] = recognition_mode
                if review_strictness is not None and supports_review_strictness:
                    kw["review_strictness"] = review_strictness
                recognized = engine.recognize_lines(
                    image_path=self.effective_page_image_path(pid),
                    lines=lines,
                    low_conf_threshold=low_conf_threshold,
                    detect_rubric=detect_rubric,
                    rubric_preprocess=rubric_preprocess,
                    normalize_dark=normalize_dark,
                    **kw,
                )
                eng_p1_recs = getattr(engine, "last_pass1_line_records", None)
                if isinstance(eng_p1_recs, dict) and eng_p1_recs:
                    pass1_records.update(eng_p1_recs)
                    self._persist_pass1_cache(pid, eng_p1_recs)
                aux_ids = set(getattr(engine, "last_aux_styled_line_ids", set()) or set())
                self.last_aux_styled_line_ids_by_page[pid] = aux_ids
                by_id = {ln.id: ln for ln in recognized}
                for reg in pg.regions:
                    reg.lines = [by_id.get(ln.id, ln) for ln in reg.lines]
                self._commit_ocr_result(pg, xml_mtime_before, snapshot)
                if progress_cb is not None:
                    progress_cb(
                        {
                            "stage": "pass1",
                            "page_id": pid,
                            "lines": len(lines),
                            "aux_ids": aux_ids,
                        }
                    )
            except Exception as exc:
                if continue_on_error:
                    if on_page_error is not None:
                        on_page_error(pid, exc)
                    continue
                raise

        # Build whole-book lexicon prior from every page after Pass 1 (verified + confident ok lines)
        full_doc_prior = DocumentLexiconPrior()
        all_pages: list[Page] = []
        for existing_pid in self.manifest.pages:
            try:
                ex_pg = self.get_page(existing_pid)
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
        book_vocab_terms = int(len(getattr(full_doc_prior, "_counts", {})))

        book_m7_context = None
        pass2_extra_lm = dict(extra_lm)
        if use_book_lm and all_pages:
            from typolith.engines.book_m7_arbiter import build_book_m7_context_from_pages

            eng_meta = getattr(engine, "meta", None)
            norm_u = str(getattr(eng_meta, "normalize_unicode", "NFC") or "NFC")
            ov_lm = active_book_lm[0] if active_book_lm is not None else None
            ov_w = active_book_lm[1] if active_book_lm is not None else None
            book_m7_context = build_book_m7_context_from_pages(
                all_pages,
                pass1_records=pass1_records or None,
                normalize_unicode=norm_u,
                override_book_lm=ov_lm,
                override_book_weight=ov_w,
                script_profile=(
                    getattr(eng_meta, "script_profile", None)
                    or getattr(self.manifest, "script_profile", None)
                ),
                disable_lexicon_neighbors=bool(
                    getattr(eng_meta, "m7_disable_lexicon_neighbors", False)
                ),
            )
            if not bool(getattr(book_m7_context, "active", True)):
                book_m7_context = None
            elif (
                "char_lm_override" not in pass2_extra_lm
                and book_m7_context.book_lm is not None
                and _accepts_kwarg(engine.recognize_lines, "char_lm_override")
            ):
                base_lm = getattr(engine, "char_lm", None)
                bw = max(0.0, min(0.50, float(book_m7_context.rel_info.get("book_lm_weight", 0.20) or 0.0)))
                if bw > 0.0:
                    pass2_extra_lm["char_lm_override"] = (
                        BlendedCharLM(base_lm, book_m7_context.book_lm, bw)
                        if base_lm is not None
                        else book_m7_context.book_lm
                    )

        self._warm_start_book_adapter(engine)

        # Pass 2: target ONLY pages/lines that still need heavy arbitration
        pass2_pages_touched = 0
        pass2_lines_refined = 0
        lines_resolved = 0
        still_flagged = 0

        if not cancelled:
            for pid in target_ids:
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break
                try:
                    pg = self.get_page(pid)
                    all_lines = [ln for reg in pg.regions for ln in reg.lines]
                    flagged_ids = {ln.id for ln in all_lines if ln.status in ("disagree", "low_conf")}
                    if not flagged_ids:
                        continue
                    pass2_pages_touched += 1
                    pass2_lines_refined += len(flagged_ids)
                    xml_mtime_before = self._xml_mtime(pid)
                    snapshot = _line_snapshot(pg)
                    p_restore = eff_restore
                    enh_info = self.page_enhance_info(pid)
                    if enh_info["enhanced"] and p_restore == "neural" and enh_info.get("mode") == "deep":
                        p_restore = "off"
                    kw = {**pass2_extra_lm}
                    if p_restore != "off":
                        kw["restore_scan"] = p_restore
                    if supports_doc_prior:
                        kw["doc_prior"] = full_doc_prior
                    if supports_fast_draft:
                        kw["fast_draft"] = False
                    if supports_recognition_mode and recognition_mode != "auto":
                        kw["recognition_mode"] = recognition_mode
                    if review_strictness is not None and supports_review_strictness:
                        kw["review_strictness"] = review_strictness
                    if book_m7_context is not None and supports_book_m7:
                        kw["book_m7_context"] = book_m7_context
                    if supports_page_img:
                        with Image.open(self.effective_page_image_path(pid)) as im:
                            rgb = im.convert("RGB")
                            rgb.load()
                        kw["page_image"] = rgb

                    if supports_only_ids:
                        kw["only_line_ids"] = flagged_ids
                        target_input = all_lines
                    else:
                        target_input = [ln for ln in all_lines if ln.id in flagged_ids]

                    refined = engine.recognize_lines(
                        image_path=self.effective_page_image_path(pid),
                        lines=target_input,
                        low_conf_threshold=low_conf_threshold,
                        detect_rubric=detect_rubric,
                        rubric_preprocess=rubric_preprocess,
                        normalize_dark=normalize_dark,
                        **kw,
                    )
                    aux_ids = set(getattr(engine, "last_aux_styled_line_ids", set()) or set())
                    if aux_ids:
                        self.last_aux_styled_line_ids_by_page.setdefault(pid, set()).update(aux_ids)
                    by_id = {ln.id: ln for ln in refined}
                    for reg in pg.regions:
                        new_reg_lines: list[TextLine] = []
                        for old_ln in reg.lines:
                            if old_ln.id in flagged_ids and old_ln.id in by_id:
                                upd_ln = by_id[old_ln.id]
                                if upd_ln.status in ("ok", "verified"):
                                    lines_resolved += 1
                                else:
                                    still_flagged += 1
                                new_reg_lines.append(upd_ln)
                            else:
                                new_reg_lines.append(old_ln)
                        reg.lines = new_reg_lines
                    self._commit_ocr_result(pg, xml_mtime_before, snapshot)
                    if progress_cb is not None:
                        progress_cb({"stage": "pass2", "page_id": pid})
                except Exception as exc:
                    if continue_on_error:
                        if on_page_error is not None:
                            on_page_error(pid, exc)
                        continue
                    raise

        autoclear = self.autoclear_book_review_spans(page_ids=target_ids)
        lines_resolved += autoclear["lines_autocleared"]
        still_flagged = max(0, still_flagged - autoclear["lines_autocleared"])

        return {
            "pass1_pages": pass1_pages,
            "pass1_lines": pass1_lines,
            "book_vocab_terms": book_vocab_terms,
            "pass2_pages_touched": pass2_pages_touched,
            "pass2_lines_refined": pass2_lines_refined,
            "lines_resolved": lines_resolved,
            "still_flagged": still_flagged,
            "review_spans_autocleared": autoclear["review_spans_autocleared"],
            "lines_autocleared": autoclear["lines_autocleared"],
            "cancelled": bool(cancelled),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    @_locked
    def autoclear_book_review_spans(
        self,
        page_ids: list[str] | None = None,
        *,
        min_verified_count: int = 2,
        min_ok_count: int = 12,
        max_verified_letter_risk: float = 0.35,
        max_ok_stratum_a_risk: float = 0.45,
    ) -> dict[str, int]:
        """Auto-clear low-risk repeated review highlights matching confirmed words in the book."""
        from typolith.engines.decoder import compute_structural_penalty
        from typolith.engines.lex_checker import _WORD_SPAN_RE

        verified_counts: Counter[str] = Counter()
        ok_counts: Counter[str] = Counter()

        for pid in self.manifest.pages:
            try:
                pg = self.get_page(pid)
            except FileNotFoundError:
                continue
            for reg in pg.regions:
                for ln in reg.lines:
                    txt = unicodedata.normalize("NFC", ln.text or "")
                    if not txt:
                        continue
                    is_verified = ln.status == "verified"
                    is_conf_ok = ln.status == "ok" and (
                        ln.conf is None or float(ln.conf) >= 0.90
                    )
                    if not (is_verified or is_conf_ok):
                        continue
                    flagged_intervals = [
                        (sp.offset, sp.offset + sp.length) for sp in ln.review_spans
                    ]
                    for m in _WORD_SPAN_RE.finditer(txt):
                        w = m.group(0)
                        if _base_letter_count(w) < 3 or compute_structural_penalty(w) > 0.0:
                            continue
                        key = w.strip().casefold()
                        if is_verified:
                            verified_counts[key] += 1
                        else:
                            w_start, w_end = m.start(), m.end()
                            if any(
                                fs < w_end and fe > w_start for fs, fe in flagged_intervals
                            ):
                                continue
                            ok_counts[key] += 1

        target_ids = list(page_ids) if page_ids is not None else list(self.manifest.pages)
        pages_updated = 0
        lines_autocleared = 0
        review_spans_autocleared = 0

        for pid in target_ids:
            pg = self.get_page(pid)
            page_dirty = False
            for reg in pg.regions:
                for ln in reg.lines:
                    if ln.status == "verified" or not ln.review_spans:
                        continue
                    txt = unicodedata.normalize("NFC", ln.text or "")
                    kept: list[ReviewSpan] = []
                    for sp in ln.review_spans:
                        if (
                            sp.offset < 0
                            or sp.length <= 0
                            or sp.offset + sp.length > len(txt)
                        ):
                            kept.append(sp)
                            continue
                        word_slice = txt[sp.offset : sp.offset + sp.length]
                        if (
                            _base_letter_count(word_slice) < 3
                            or compute_structural_penalty(word_slice) > 0.0
                        ):
                            kept.append(sp)
                            continue
                        key = word_slice.strip().casefold()
                        v_cnt = verified_counts[key]
                        ok_cnt = ok_counts[key]
                        has_cands = bool(sp.candidates)
                        clear_by_verified = (v_cnt >= min_verified_count) and (
                            sp.severity == "minor"
                            or (float(sp.risk) <= max_verified_letter_risk and not has_cands)
                        )
                        clear_by_ok = (ok_cnt >= min_ok_count) and (
                            sp.severity == "minor"
                            or (
                                sp.stratum == "A"
                                and float(sp.risk) <= max_ok_stratum_a_risk
                                and not has_cands
                            )
                        )
                        if clear_by_verified or clear_by_ok:
                            review_spans_autocleared += 1
                        else:
                            kept.append(sp)
                    if len(kept) != len(ln.review_spans):
                        ln.review_spans = kept
                        if not kept and ln.status in ("low_conf", "disagree"):
                            ln.status = "ok"
                            lines_autocleared += 1
                        page_dirty = True
            if page_dirty:
                self.save_page(pg)
                pages_updated += 1

        return {
            "pages_updated": pages_updated,
            "lines_autocleared": lines_autocleared,
            "review_spans_autocleared": review_spans_autocleared,
        }

    @_locked
    def resolve_review_word_across_book(
        self,
        target_word: str,
        replacement: str | None = None,
        *,
        include_minor: bool = True,
        case_sensitive: bool = True,
    ) -> dict[str, Any]:
        """Dismiss or replace all matching highlighted review spans for a word across the book."""
        norm_target = unicodedata.normalize("NFC", str(target_word or "")).strip()
        if not norm_target:
            raise ValueError("target_word must not be empty")
        norm_repl: str | None = None
        if replacement is not None:
            norm_repl = unicodedata.normalize("NFC", str(replacement))
            if not norm_repl.strip():
                raise ValueError("replacement must not be empty")

        pages_updated = 0
        lines_updated = 0
        spans_resolved = 0

        for pid in self.manifest.pages:
            pg = self.get_page(pid)
            page_dirty = False
            for reg in pg.regions:
                for ln in reg.lines:
                    if ln.status == "verified" or not ln.review_spans:
                        continue
                    cur_text = unicodedata.normalize("NFC", ln.text or "")
                    cur_styles = list(ln.styles)
                    cur_spans = list(ln.review_spans)
                    matched_indices: list[tuple[int, int]] = []
                    for idx, sp in enumerate(cur_spans):
                        if (
                            sp.offset < 0
                            or sp.length <= 0
                            or sp.offset + sp.length > len(cur_text)
                        ):
                            continue
                        if not include_minor and sp.severity != "letter":
                            continue
                        slice_w = cur_text[sp.offset : sp.offset + sp.length]
                        matches = (
                            slice_w == norm_target
                            if case_sensitive
                            else slice_w.casefold() == norm_target.casefold()
                        )
                        if matches:
                            matched_indices.append((sp.offset, idx))
                    if not matched_indices:
                        continue
                    for _, idx in sorted(matched_indices, key=lambda item: item[0], reverse=True):
                        if idx >= len(cur_spans):
                            continue
                        sp = cur_spans[idx]
                        start = sp.offset
                        end = sp.offset + sp.length
                        if norm_repl is None:
                            cur_spans = [r for j, r in enumerate(cur_spans) if j != idx]
                        else:
                            cur_text = cur_text[:start] + norm_repl + cur_text[end:]
                            cur_styles, cur_spans = _shift_spans_after_replace(
                                cur_styles,
                                cur_spans,
                                start=start,
                                end=end,
                                replacement_len=len(norm_repl),
                                drop_span_idx=idx,
                            )
                        spans_resolved += 1

                    ln.text = unicodedata.normalize("NFC", cur_text)
                    ln.styles = cur_styles
                    ln.review_spans = cur_spans
                    if not cur_spans and ln.status in ("low_conf", "disagree"):
                        ln.status = "ok"
                    lines_updated += 1
                    page_dirty = True
            if page_dirty:
                self.save_page(pg)
                pages_updated += 1

        return {
            "target_word": norm_target,
            "replacement": norm_repl,
            "pages_updated": pages_updated,
            "lines_updated": lines_updated,
            "spans_resolved": spans_resolved,
            "stats": self.index.get_stats(),
        }

    def export_dual_layer_text(self, *, pack_dir: Path | None = None) -> dict[str, Any]:
        """Export paired diplomatic text and normalized modern search text per line and page."""
        from typolith.proofread.domain_profile import load_domain_profile, normalize_for_search

        profile = load_domain_profile(self.manifest.script_profile, pack_dir=pack_dir)
        pages_out: list[dict[str, Any]] = []
        dip_blocks: list[str] = []
        norm_blocks: list[str] = []

        for pid in self.manifest.pages:
            pg = self.get_page(pid)
            lines_out: list[dict[str, Any]] = []
            page_dip: list[str] = []
            page_norm: list[str] = []
            for reg in sorted(pg.regions, key=lambda r: r.reading_order):
                for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                    raw_txt = ln.text or ""
                    norm_txt = normalize_for_search(raw_txt, profile)
                    lines_out.append(
                        {
                            "line_id": ln.id,
                            "text": raw_txt,
                            "normalized_text": norm_txt,
                            "polygon": ln.polygon,
                            "status": ln.status,
                            "conf": ln.conf,
                        }
                    )
                    if raw_txt:
                        page_dip.append(raw_txt)
                    if norm_txt:
                        page_norm.append(norm_txt)
            pages_out.append({"page_id": pg.id, "index": pg.index, "lines": lines_out})
            if page_dip:
                dip_blocks.append("\n".join(page_dip))
            if page_norm:
                norm_blocks.append("\n".join(page_norm))

        return {
            "project": self.manifest.name,
            "script_profile": self.manifest.script_profile,
            "domain_profile_id": profile["id"],
            "pages": pages_out,
            "diplomatic_text": "\n\n".join(dip_blocks),
            "normalized_text": "\n\n".join(norm_blocks),
        }

    def segment_and_recognize_pages(
        self,
        page_ids: list[str],
        *,
        layout_backend: str = "auto",
        layout_model_path: Path | None = None,
        eynollah_models_dir: Path | None = None,
        raise_top_px: int | None = None,
        auto_raise_top: bool | None = None,
        overwrite_verified: bool = False,
        model_path: Path,
        ocr_backend: str = "auto",
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: Literal["off", "auto", "restore", "neural"] | None = None,
        power_mode: Literal["quiet", "normal", "max"] = "normal",
        device: str = "auto",
        script_models: Mapping[str, str | Path] | None = None,
        auto_route_scripts: bool = False,
        route_min_conf: float = 0.65,
        use_book_lm: bool = True,
        fast_draft: bool = False,
        review_strictness: str | float | None = None,
        recognition_mode: Literal["auto", "fast", "quality"] = "auto",
        on_page_done: Callable[[Page, str, set[str]], None] | None = None,
        on_stage: Callable[[str, str | None], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        continue_on_error: bool = False,
        on_page_error: Callable[[str, Exception], None] | None = None,
    ) -> list[tuple[Page, str]]:
        """Run layout segmentation and OCR across pages with 3-stage layout/OCR/save overlap."""
        from concurrent.futures import ThreadPoolExecutor

        from typolith.engines.decoder import BlendedCharLM
        from typolith.engines.layout import get_layout_engine
        from typolith.engines.optical import load_optical_engine
        from typolith.engines.preprocess import DEFAULT_RESTORE_MODE
        from typolith.engines.router import normalize_script_models, route_and_recognize_lines
        from typolith.proofread.book_adapt import load_active_book_lm

        if not page_ids:
            self.last_aux_styled_line_ids_by_page = {}
            return []

        self.last_aux_styled_line_ids_by_page = {}

        eff_raise = self.manifest.raise_top_px if raise_top_px is None else raise_top_px
        eff_auto = self.manifest.auto_raise_top if auto_raise_top is None else auto_raise_top
        eff_restore = DEFAULT_RESTORE_MODE if restore_scan is None else restore_scan
        primary_path = Path(model_path)

        eff_script_models: dict[str, Path] | None = None
        if script_models:
            eff_script_models = normalize_script_models(script_models)
        elif auto_route_scripts:
            eff_script_models = self.resolve_auto_script_models(primary_path)

        use_routing = eff_script_models is not None or auto_route_scripts
        agg_routing: dict[str, Any] | None = (
            {
                "enabled": False,
                "total_lines": 0,
                "skipped_verified": 0,
                "routed_by_script": {},
                "models_used": {},
            }
            if use_routing
            else None
        )

        layout_kw: dict[str, Any] = {"backend": layout_backend}
        if _accepts_kwarg(get_layout_engine, "layout_model_path"):
            layout_kw["layout_model_path"] = layout_model_path
        if _accepts_kwarg(get_layout_engine, "eynollah_models_dir"):
            eff_eyn_dir = eynollah_models_dir
            if eff_eyn_dir is None and self.manifest.eynollah_models_dir:
                eff_eyn_dir = Path(self.manifest.eynollah_models_dir)
            layout_kw["eynollah_models_dir"] = eff_eyn_dir
        if _accepts_kwarg(get_layout_engine, "device"):
            layout_kw["device"] = device
        layout_engine = get_layout_engine(**layout_kw)
        optical_engine = (
            None
            if use_routing
            else load_optical_engine(
                model_path=primary_path,
                backend=ocr_backend,
                power_mode=power_mode,
                device=device,
            )
        )
        if optical_engine is not None:
            self._warm_start_book_adapter(
                optical_engine,
                exclude_page_ids=set(page_ids) if overwrite_verified else set(),
            )
        layout_accepts_img = _accepts_kwarg(layout_engine.segment_page, "page_image")
        optical_accepts_img = (
            False if optical_engine is None else _accepts_kwarg(optical_engine.recognize_lines, "page_image")
        )
        active_book_lm = load_active_book_lm(self) if use_book_lm else None
        optical_accepts_lm = (
            False if optical_engine is None else _accepts_kwarg(optical_engine.recognize_lines, "char_lm_override")
        )
        optical_accepts_doc_prior = (
            False if optical_engine is None else _accepts_kwarg(optical_engine.recognize_lines, "doc_prior")
        )
        optical_accepts_fast_draft = (
            False if optical_engine is None else _accepts_kwarg(optical_engine.recognize_lines, "fast_draft")
        )
        optical_accepts_review_strictness = (
            False if optical_engine is None else _accepts_kwarg(optical_engine.recognize_lines, "review_strictness")
        )
        optical_accepts_recognition_mode = (
            False if optical_engine is None else _accepts_kwarg(optical_engine.recognize_lines, "recognition_mode")
        )

        from typolith.engines.lex_checker import DocumentLexiconPrior

        shared_doc_prior = DocumentLexiconPrior()
        prior_pids: Sequence[str] = self._prior_candidate_page_ids()
        for existing_pid in prior_pids:
            try:
                existing_pg = self.get_page(existing_pid)
                shared_doc_prior.observe_page(existing_pg)
            except Exception:
                continue

        pages = [self.get_page(pid) for pid in page_ids]
        mtimes_before = {pg.id: self._xml_mtime(pg.id) for pg in pages}
        snapshots_before = {pg.id: _line_snapshot(pg) for pg in pages}
        for page in pages:
            has_verified = any(
                line.status == "verified"
                for region in page.regions
                for line in region.lines
            )
            if has_verified and not overwrite_verified:
                raise ValueError(
                    f"Page {page.id} contains verified lines; pass overwrite_verified=True to re-segment"
                )

        def _prep_layout(page: Page) -> tuple[Page, Image.Image, list[TextRegion]]:
            if on_stage is not None:
                on_stage("segment", page.id)
            img_path = self.effective_page_image_path(page.id)
            with Image.open(img_path) as im:
                rgb_img = im.convert("RGB")
                rgb_img.load()
            if layout_accepts_img:
                regions = layout_engine.segment_page(
                    image_path=img_path,
                    page_id=page.id,
                    raise_top_px=eff_raise,
                    auto_raise_top=eff_auto,
                    page_image=rgb_img,
                )
            else:
                regions = layout_engine.segment_page(
                    image_path=img_path,
                    page_id=page.id,
                    raise_top_px=eff_raise,
                    auto_raise_top=eff_auto,
                )
            return page, rgb_img, regions

        def _guard_concurrent_edits(page: Page) -> None:
            """Refuse to overwrite a page that was verified or edited while it was being processed."""
            if overwrite_verified:
                return
            with self._lock:
                if self._xml_mtime(page.id) <= mtimes_before[page.id]:
                    return
                disk_page = self.get_page(page.id)
                if any(ln.status == "verified" for r in disk_page.regions for ln in r.lines):
                    raise ValueError(
                        f"Page {page.id} was verified concurrently; pass overwrite_verified=True to replace it"
                    )
                if _line_snapshot(disk_page) != snapshots_before[page.id]:
                    raise ValueError(
                        f"Page {page.id} was edited concurrently; pass overwrite_verified=True to replace it"
                    )

        def _commit_page(page: Page, label: str) -> tuple[Page, str]:
            with self._lock:
                _guard_concurrent_edits(page)
                return self.save_page(page), label

        def _prepare_recognized_page(
            page: Page, rgb_img: Image.Image, regions: list[TextRegion]
        ) -> tuple[Page, str]:
            if on_stage is not None:
                on_stage("ocr", page.id)
            page.regions = regions
            lines = [line for region in page.regions for line in region.lines]
            if not lines:
                page.status = "segmented"
                self.last_aux_styled_line_ids_by_page[page.id] = set()
                base_opt = optical_engine.name if optical_engine is not None else "routed"
                return page, f"{layout_engine.name}+{base_opt}"

            page_restore = eff_restore
            enh_info = self.page_enhance_info(page.id)
            if enh_info["enhanced"] and page_restore == "neural" and enh_info.get("mode") == "deep":
                page_restore = "off"

            if use_routing:
                recognized, r_rep = route_and_recognize_lines(
                    image_path=self.effective_page_image_path(page.id),
                    lines=lines,
                    default_model_path=primary_path,
                    script_models=eff_script_models or {},
                    backend=ocr_backend,
                    low_conf_threshold=low_conf_threshold,
                    detect_rubric=detect_rubric,
                    rubric_preprocess=rubric_preprocess,
                    normalize_dark=normalize_dark,
                    restore_scan=page_restore,
                    power_mode=power_mode,
                    device=device,
                    min_script_conf=route_min_conf,
                    page_image=rgb_img,
                    book_char_lm=active_book_lm,
                    recognition_mode=recognition_mode,
                )
                assert agg_routing is not None
                agg_routing["enabled"] = agg_routing["enabled"] or bool(r_rep.get("enabled"))
                agg_routing["total_lines"] += int(r_rep.get("total_lines", 0))
                agg_routing["skipped_verified"] += int(r_rep.get("skipped_verified", 0))
                for k, v in (r_rep.get("routed_by_script") or {}).items():
                    agg_routing["routed_by_script"][k] = agg_routing["routed_by_script"].get(k, 0) + int(v)
                for k, v in (r_rep.get("models_used") or {}).items():
                    agg_routing["models_used"][k] = v
                self.last_aux_styled_line_ids_by_page[page.id] = set()
                if r_rep.get("enabled") and r_rep.get("models_used"):
                    opt_label = f"routed({','.join(sorted(set(r_rep['models_used'].values())))})"
                else:
                    opt_label = ocr_backend if ocr_backend != "auto" else "onnx-ctc"
            else:
                assert optical_engine is not None
                extra_kw: dict[str, Any] = {"restore_scan": page_restore} if page_restore != "off" else {}
                if optical_accepts_img:
                    extra_kw["page_image"] = rgb_img
                if active_book_lm is not None and optical_accepts_lm:
                    book_lm, book_weight = active_book_lm
                    base_lm = getattr(optical_engine, "char_lm", None)
                    extra_kw["char_lm_override"] = (
                        BlendedCharLM(base_lm, book_lm, book_weight) if base_lm is not None else book_lm
                    )
                if optical_accepts_doc_prior:
                    extra_kw["doc_prior"] = shared_doc_prior
                if fast_draft and optical_accepts_fast_draft:
                    extra_kw["fast_draft"] = True
                if review_strictness is not None and optical_accepts_review_strictness:
                    extra_kw["review_strictness"] = review_strictness
                if recognition_mode != "auto" and optical_accepts_recognition_mode:
                    extra_kw["recognition_mode"] = recognition_mode
                recognized = optical_engine.recognize_lines(
                    image_path=self.effective_page_image_path(page.id),
                    lines=lines,
                    low_conf_threshold=low_conf_threshold,
                    detect_rubric=detect_rubric,
                    rubric_preprocess=rubric_preprocess,
                    normalize_dark=normalize_dark,
                    **extra_kw,
                )
                self._persist_pass1_cache(
                    page.id, getattr(optical_engine, "last_pass1_line_records", None)
                )
                self.last_aux_styled_line_ids_by_page[page.id] = set(
                    getattr(optical_engine, "last_aux_styled_line_ids", set()) or set()
                )
                opt_label = optical_engine.name

            by_id = {line.id: line for line in recognized}
            for region in page.regions:
                region.lines = [by_id.get(line.id, line) for line in region.lines]
            all_verified = all(
                line.status == "verified"
                for region in page.regions
                for line in region.lines
            )
            page.status = "verified" if all_verified else "ocr"
            return page, f"{layout_engine.name}+{opt_label}"

        results: list[tuple[Page, str]] = []
        self.last_routing_report = None

        def _emit_done(saved_page: Page, saved_label: str) -> None:
            results.append((saved_page, saved_label))
            if on_page_done is not None:
                aux_ids = set(self.last_aux_styled_line_ids_by_page.get(saved_page.id, set()))
                on_page_done(saved_page, saved_label, aux_ids)

        if len(pages) == 1:
            if cancel_check is not None and cancel_check():
                return results
            try:
                page, rgb_img, regions = _prep_layout(pages[0])
                rec_page, label = _prepare_recognized_page(page, rgb_img, regions)
                saved_page, saved_label = _commit_page(rec_page, label)
                _emit_done(saved_page, saved_label)
            except Exception as exc:
                if continue_on_error:
                    if on_page_error is not None:
                        on_page_error(pages[0].id, exc)
                else:
                    raise
            if agg_routing is not None:
                self.last_routing_report = agg_routing
            return results

        use_gpu_chunk_batch = (
            not use_routing
            and optical_engine is not None
            and getattr(optical_engine, "_student_engine", None) is None
            and not getattr(optical_engine, "has_aux_style_head", False)
            and not (
                hasattr(optical_engine, "_has_active_book_adapter")
                and optical_engine._has_active_book_adapter()
            )
            and recognition_mode not in {"fast", "quality"}
            and bool(getattr(optical_engine, "_has_gpu_ep", False))
            and bool(getattr(optical_engine, "_dynamic_batch", False))
            and len(pages) >= 2
        )

        if use_gpu_chunk_batch:
            import numpy as np
            from typolith.engines.optical import (
                _compute_tensor_content_span,
                _get_optical_pool,
                _page_has_cinnabar_candidates,
                build_neighbor_aware_crops,
                dewarp_baseline_crop,
                prepare_onnx_line_tensor,
            )

            assert optical_engine is not None
            char_lm_override = None
            if active_book_lm is not None and _accepts_kwarg(
                optical_engine._decode_logits_to_line, "char_lm_override"
            ):
                book_lm, book_weight = active_book_lm
                base_lm = getattr(optical_engine, "char_lm", None)
                char_lm_override = (
                    BlendedCharLM(base_lm, book_lm, book_weight) if base_lm is not None else book_lm
                )
            decode_accepts_doc_prior = _accepts_kwarg(
                optical_engine._decode_logits_to_line, "doc_prior"
            )

            with ThreadPoolExecutor(max_workers=1) as prep_pool, ThreadPoolExecutor(
                max_workers=1
            ) as save_pool:
                next_fut: Any = prep_pool.submit(_prep_layout, pages[0])
                pending_saves: list[tuple[str, Any]] = []

                def _flush_pending_saves() -> None:
                    for spid, sfut in pending_saves:
                        try:
                            saved_page, saved_label = sfut.result()
                            _emit_done(saved_page, saved_label)
                        except Exception as exc:
                            if continue_on_error:
                                if on_page_error is not None:
                                    on_page_error(spid, exc)
                            else:
                                raise
                    pending_saves.clear()

                try:
                    for chunk_start in range(0, len(pages), 4):
                        if cancel_check is not None and cancel_check():
                            break
                        chunk_end = min(len(pages), chunk_start + 4)
                        loaded_chunk: list[tuple[Page, Image.Image, list[TextRegion]]] = []
                        for idx in range(chunk_start, chunk_end):
                            if cancel_check is not None and cancel_check():
                                break
                            cur_pid = pages[idx].id
                            try:
                                item = next_fut.result()
                                next_fut = (
                                    prep_pool.submit(_prep_layout, pages[idx + 1])
                                    if idx + 1 < len(pages)
                                    else None
                                )
                                loaded_chunk.append(item)
                            except Exception as exc:
                                next_fut = (
                                    prep_pool.submit(_prep_layout, pages[idx + 1])
                                    if idx + 1 < len(pages)
                                    else None
                                )
                                if continue_on_error:
                                    if on_page_error is not None:
                                        on_page_error(cur_pid, exc)
                                else:
                                    raise

                        if not loaded_chunk:
                            if cancel_check is not None and cancel_check():
                                break
                            continue

                        if on_stage is not None:
                            on_stage("ocr", loaded_chunk[0][0].id)

                        try:
                            chunk_slots: list[dict[str, Any]] = []
                            chunk_pending: list[tuple[int, int, TextLine, Any, tuple[float, float]]] = []
                            for page, rgb_img, regions in loaded_chunk:
                                page.regions = regions
                                lines = [line for region in page.regions for line in region.lines]
                                rgb_np = np.asarray(rgb_img, dtype=np.uint8)
                                eff_rubric_prep = rubric_preprocess
                                eff_detect_rubric = detect_rubric
                                if rubric_preprocess == "auto" and not _page_has_cinnabar_candidates(rgb_np):
                                    eff_rubric_prep = "off"
                                    eff_detect_rubric = False
                                page_restore = eff_restore
                                enh_info = self.page_enhance_info(page.id)
                                if enh_info["enhanced"] and page_restore == "neural" and enh_info.get("mode") == "deep":
                                    page_restore = "off"

                                out_lines: list[TextLine | None] = [None] * len(lines)
                                slot_idx = len(chunk_slots)
                                chunk_slots.append(
                                    {
                                        "page": page,
                                        "lines": lines,
                                        "out_lines": out_lines,
                                        "rgb_np": rgb_np,
                                        "detect_rubric": eff_detect_rubric,
                                    }
                                )
                                pending_indices: list[tuple[int, TextLine]] = []
                                for line_idx, line in enumerate(lines):
                                    if line.status == "verified":
                                        out_lines[line_idx] = line
                                    else:
                                        pending_indices.append((line_idx, line))

                                if pending_indices:
                                    uses_neighbor = (
                                        hasattr(optical_engine, "_uses_neighbor_aware_crop")
                                        and optical_engine._uses_neighbor_aware_crop()
                                    )
                                    neighbor_crops = (
                                        build_neighbor_aware_crops(
                                            rgb_img,
                                            lines,
                                            only_line_ids={ln.id for _, ln in pending_indices},
                                        )
                                        if uses_neighbor
                                        else {}
                                    )

                                    def _prep_gpu_line(
                                        item: tuple[int, TextLine],
                                        _rgb: Image.Image = rgb_img,
                                        _nc: dict[str, Image.Image] = neighbor_crops,
                                        _rubric: Literal["auto", "off", "cinnabar"] = eff_rubric_prep,
                                        _restore: Literal["off", "auto", "restore", "neural"] = page_restore,
                                    ) -> tuple[int, TextLine, Any, tuple[float, float]]:
                                        l_idx, ln = item
                                        crop = _nc.get(ln.id)
                                        if crop is None:
                                            crop, _ = dewarp_baseline_crop(_rgb, ln)
                                        else:
                                            crop.load()
                                        x_span = _compute_tensor_content_span(
                                            crop.size[0], crop.size[1], optical_engine.meta
                                        )
                                        ten = prepare_onnx_line_tensor(
                                            crop,
                                            optical_engine.meta,
                                            rubric_preprocess=_rubric,
                                            normalize_dark=normalize_dark,
                                            restore_scan=_restore,
                                        )
                                        return l_idx, ln, ten, x_span

                                    prep_workers = (
                                        min(4, max(1, (os.cpu_count() or 2) // 2))
                                        if (power_mode != "quiet" and len(pending_indices) >= 8)
                                        else 1
                                    )
                                    if prep_workers > 1:
                                        prepped_items = list(
                                            _get_optical_pool(prep_workers).map(
                                                _prep_gpu_line, pending_indices
                                            )
                                        )
                                    else:
                                        prepped_items = [_prep_gpu_line(it) for it in pending_indices]
                                    for l_idx, ln, ten, x_span in prepped_items:
                                        chunk_pending.append((slot_idx, l_idx, ln, ten, x_span))

                            if chunk_pending:
                                batch_size = optical_engine._resolve_batch_size()

                                def _decode_pending_batch(
                                    items_batch: list[tuple[int, int, TextLine, Any, tuple[float, float]]],
                                    logits_batch: list[Any],
                                ) -> None:
                                    for (slot_idx, line_idx, line, _, x_span), lg in zip(
                                        items_batch, logits_batch
                                    ):
                                        slot = chunk_slots[slot_idx]
                                        decode_kw: dict[str, Any] = {
                                            "rgb_np": slot["rgb_np"],
                                            "low_conf_threshold": low_conf_threshold,
                                            "detect_rubric": slot["detect_rubric"],
                                            "content_x_span": x_span,
                                        }
                                        if char_lm_override is not None:
                                            decode_kw["char_lm_override"] = char_lm_override
                                        if decode_accepts_doc_prior:
                                            decode_kw["doc_prior"] = shared_doc_prior
                                        slot["out_lines"][line_idx] = optical_engine._decode_logits_to_line(
                                            line, lg, **decode_kw
                                        )

                                async_overlap = (
                                    batch_size > 1
                                    and len(chunk_pending) > batch_size
                                    and os.environ.get("TYPOLITH_ASYNC_GPU_DECODE", "1").strip().lower()
                                    not in {"0", "false", "off", "no"}
                                )
                                if async_overlap:
                                    ordered_idx = sorted(
                                        range(len(chunk_pending)),
                                        key=lambda i: (-int(chunk_pending[i][3].shape[-1]), i),
                                    )
                                    sub_chunks = [
                                        [chunk_pending[i] for i in ordered_idx[pos : pos + batch_size]]
                                        for pos in range(0, len(ordered_idx), batch_size)
                                    ]
                                    with ThreadPoolExecutor(max_workers=1) as gpu_pool:
                                        next_fut = gpu_pool.submit(
                                            optical_engine._run_logits_batch,
                                            [it[3] for it in sub_chunks[0]],
                                            batch_size,
                                        )
                                        try:
                                            for sc_idx, sub_chunk in enumerate(sub_chunks):
                                                logits_batch = next_fut.result()
                                                next_fut = (
                                                    gpu_pool.submit(
                                                        optical_engine._run_logits_batch,
                                                        [it[3] for it in sub_chunks[sc_idx + 1]],
                                                        batch_size,
                                                    )
                                                    if sc_idx + 1 < len(sub_chunks)
                                                    else None
                                                )
                                                _decode_pending_batch(sub_chunk, logits_batch)
                                        finally:
                                            if next_fut is not None and not next_fut.done():
                                                next_fut.cancel()
                                                try:
                                                    next_fut.result()
                                                except Exception:
                                                    pass
                                else:
                                    logits_list = optical_engine._run_logits_batch(
                                        [it[3] for it in chunk_pending], batch_size
                                    )
                                    _decode_pending_batch(chunk_pending, logits_list)

                            _flush_pending_saves()

                            label = f"{layout_engine.name}+{optical_engine.name}"
                            for slot in chunk_slots:
                                pg: Page = slot["page"]
                                self.last_aux_styled_line_ids_by_page[pg.id] = set()
                                if not slot["lines"]:
                                    pg.status = "segmented"
                                else:
                                    recognized = [ln for ln in slot["out_lines"] if ln is not None]
                                    by_id = {ln.id: ln for ln in recognized}
                                    for region in pg.regions:
                                        region.lines = [by_id.get(ln.id, ln) for ln in region.lines]
                                    all_verified = all(
                                        ln.status == "verified"
                                        for region in pg.regions
                                        for ln in region.lines
                                    )
                                    pg.status = "verified" if all_verified else "ocr"
                                pending_saves.append((pg.id, save_pool.submit(_commit_page, pg, label)))
                        except Exception:
                            if not continue_on_error:
                                raise
                            _flush_pending_saves()
                            for pg, rgb_img, regions in loaded_chunk:
                                if cancel_check is not None and cancel_check():
                                    break
                                try:
                                    rec_page, label = _prepare_recognized_page(pg, rgb_img, regions)
                                    pending_saves.append(
                                        (rec_page.id, save_pool.submit(_commit_page, rec_page, label))
                                    )
                                except Exception as pg_exc:
                                    if on_page_error is not None:
                                        on_page_error(pg.id, pg_exc)

                    _flush_pending_saves()
                finally:
                    if next_fut is not None and not next_fut.done():
                        try:
                            next_fut.result()
                        except Exception:
                            pass
                    for _spid, sfut in pending_saves:
                        if not sfut.done():
                            try:
                                sfut.result()
                            except Exception:
                                pass
        else:
            with ThreadPoolExecutor(max_workers=1) as prep_pool, ThreadPoolExecutor(
                max_workers=1
            ) as save_pool:
                next_fut = prep_pool.submit(_prep_layout, pages[0])
                prev_save_fut: Any = None
                prev_save_pid: str | None = None
                try:
                    for idx in range(len(pages)):
                        if cancel_check is not None and cancel_check():
                            break
                        cur_pid = pages[idx].id
                        try:
                            page, rgb_img, regions = next_fut.result()
                            next_fut = (
                                prep_pool.submit(_prep_layout, pages[idx + 1])
                                if idx + 1 < len(pages)
                                else None
                            )
                        except Exception as exc:
                            next_fut = (
                                prep_pool.submit(_prep_layout, pages[idx + 1])
                                if idx + 1 < len(pages)
                                else None
                            )
                            if continue_on_error:
                                if on_page_error is not None:
                                    on_page_error(cur_pid, exc)
                                continue
                            raise
                        if cancel_check is not None and cancel_check():
                            break
                        try:
                            rec_page, label = _prepare_recognized_page(page, rgb_img, regions)
                        except Exception as exc:
                            if continue_on_error:
                                if on_page_error is not None:
                                    on_page_error(cur_pid, exc)
                                continue
                            raise
                        if prev_save_fut is not None:
                            try:
                                saved_page, saved_label = prev_save_fut.result()
                                _emit_done(saved_page, saved_label)
                            except Exception as exc:
                                if continue_on_error:
                                    if on_page_error is not None and prev_save_pid is not None:
                                        on_page_error(prev_save_pid, exc)
                                else:
                                    raise
                            prev_save_fut = None
                            prev_save_pid = None
                        prev_save_fut = save_pool.submit(_commit_page, rec_page, label)
                        prev_save_pid = rec_page.id
                    if prev_save_fut is not None:
                        try:
                            saved_page, saved_label = prev_save_fut.result()
                            _emit_done(saved_page, saved_label)
                        except Exception as exc:
                            if continue_on_error:
                                if on_page_error is not None and prev_save_pid is not None:
                                    on_page_error(prev_save_pid, exc)
                            else:
                                raise
                        prev_save_fut = None
                        prev_save_pid = None
                finally:
                    if next_fut is not None and not next_fut.done():
                        try:
                            next_fut.result()
                        except Exception:
                            pass
                    if prev_save_fut is not None and not prev_save_fut.done():
                        try:
                            prev_save_fut.result()
                        except Exception:
                            pass
        if agg_routing is not None:
            self.last_routing_report = agg_routing
        return results

    def verify_page(
        self,
        page_id: str,
        config: OpenAIVLMConfig,
        force_all: bool = False,
        client: Any = None,
    ) -> tuple[Page, dict[str, int]]:
        """Run selective second-architecture VLM verification on flagged or anomalous lines."""
        from typolith.engines.vlm import OpenAIVLMVerifier

        page = self.get_page(page_id)
        xml_mtime_before = self._xml_mtime(page_id)
        snapshot = _line_snapshot(page)
        lines = [line for region in page.regions for line in region.lines]
        if not lines:
            raise ValueError(f"Page {page_id} has no lines; run segment/ocr first")

        verifier = OpenAIVLMVerifier(config=config, client=client)
        verified_lines = verifier.verify_lines(
            image_path=self.pages_dir / page.image_filename,
            lines=lines,
            script_profile=self.manifest.script_profile,
            force_all=force_all,
        )
        by_id = {line.id: line for line in verified_lines}
        for region in page.regions:
            region.lines = [by_id.get(line.id, line) for line in region.lines]

        return self._commit_ocr_result(page, xml_mtime_before, snapshot), dict(verifier.last_report)

    def verify_hard_review_spans_vlm(
        self,
        config: OpenAIVLMConfig,
        *,
        page_ids: list[str] | None = None,
        max_fraction: float = 0.01,
        max_items: int = 64,
        min_risk: float = 0.25,
        batch_size: int = 16,
        apply_changes: bool = True,
        client: Any = None,
    ) -> dict[str, Any]:
        """Verify top-risk ``letter`` review spans across the project using batched VLM contact sheets."""
        from typolith.engines.vlm import ContactSheetItem, OpenAIVLMVerifier

        eff_fraction = max(0.001, min(0.25, float(max_fraction)))
        eff_max_items = max(1, min(256, int(max_items)))
        eff_min_risk = max(0.0, min(1.0, float(min_risk)))
        eff_batch_size = max(1, min(16, int(batch_size)))

        with self._lock:
            known_pages = set(self.manifest.pages)
            if page_ids is None:
                target_pages = list(self.manifest.pages)
            else:
                target_pages = []
                seen_p: set[str] = set()
                for pid in page_ids:
                    if pid not in known_pages:
                        raise KeyError(f"Page not found: {pid}")
                    if pid not in seen_p:
                        seen_p.add(pid)
                        target_pages.append(pid)

            total_words = 0
            # (neg_risk, pid, line_id, offset, length, reg_idx, line_idx, word, choices, context)
            raw_candidates: list[dict[str, Any]] = []
            for pid in target_pages:
                pg = self.get_page(pid)
                for reg in pg.regions:
                    for l_idx, ln in enumerate(reg.lines):
                        nfc_text = unicodedata.normalize("NFC", ln.text or "")
                        if nfc_text.strip():
                            total_words += len(re.findall(r"\S+", nfc_text))
                        if ln.status == "verified" or not ln.review_spans:
                            continue
                        for sp in ln.review_spans:
                            if sp.severity != "letter" or float(sp.risk) < eff_min_risk:
                                continue
                            if (
                                sp.offset < 0
                                or sp.length <= 0
                                or sp.offset + sp.length > len(nfc_text)
                            ):
                                continue
                            word = nfc_text[sp.offset : sp.offset + sp.length]
                            if not word.strip():
                                continue
                            choices: dict[str, str] = {"A": word}
                            alt_keys = ("B", "C")
                            alt_idx = 0
                            seen_choices = {word}
                            for cand in sp.candidates:
                                norm_c = unicodedata.normalize("NFC", str(cand or "")).strip()
                                if not norm_c or norm_c in seen_choices:
                                    continue
                                seen_choices.add(norm_c)
                                choices[alt_keys[alt_idx]] = norm_c
                                alt_idx += 1
                                if alt_idx >= len(alt_keys):
                                    break
                            raw_candidates.append(
                                {
                                    "risk": float(sp.risk),
                                    "page_id": pid,
                                    "line_id": ln.id,
                                    "offset": int(sp.offset),
                                    "length": int(sp.length),
                                    "line": ln.model_copy(deep=True),
                                    "span": sp.model_copy(deep=True),
                                    "word": word,
                                    "choices": choices,
                                    "context": _build_span_context(reg.lines, l_idx, sp),
                                }
                            )

            candidates_found = len(raw_candidates)
            if not raw_candidates:
                return {
                    "total_words": total_words,
                    "candidates_found": 0,
                    "routed": 0,
                    "sheets_sent": 0,
                    "confirmed": 0,
                    "replaced": 0,
                    "suggested": 0,
                    "unresolved": 0,
                    "pages_updated": 0,
                    "updated_page_ids": [],
                    "stats": self.index.get_stats(),
                }

            budget = (
                min(eff_max_items, max(1, int(round(total_words * eff_fraction))))
                if total_words > 0
                else min(eff_max_items, candidates_found)
            )
            raw_candidates.sort(
                key=lambda item: (-item["risk"], item["page_id"], item["line_id"], item["offset"])
            )
            selected = raw_candidates[:budget]

            by_page_sel: dict[str, list[dict[str, Any]]] = {}
            for cand in selected:
                by_page_sel.setdefault(cand["page_id"], []).append(cand)

            items: list[ContactSheetItem] = []
            selected_by_id: dict[str, dict[str, Any]] = {}
            for pid, page_cands in by_page_sel.items():
                img_path = self.effective_page_image_path(pid)
                if not img_path.is_file():
                    pg_meta = self.get_page(pid)
                    img_path = self.pages_dir / pg_meta.image_filename
                if not img_path.is_file():
                    raise FileNotFoundError(f"Missing page image: {img_path}")
                with Image.open(img_path) as im:
                    rgb_img = im.convert("RGB")
                for cand in page_cands:
                    item_id = f"{pid}::{cand['line_id']}::{cand['offset']}:{cand['length']}"
                    cand["item_id"] = item_id
                    selected_by_id[item_id] = cand
                    items.append(
                        ContactSheetItem(
                            item_id=item_id,
                            crop=_crop_review_span_window(rgb_img, cand["line"], cand["span"]),
                            choices=cand["choices"],
                            context=cand["context"],
                        )
                    )

        verifier = OpenAIVLMVerifier(config=config, client=client)
        resolved = verifier.verify_word_contact_sheets(
            items,
            script_profile=self.manifest.script_profile,
            batch_size=eff_batch_size,
        )
        sheets_sent = (len(items) + eff_batch_size - 1) // eff_batch_size

        confirmed = 0
        replaced = 0
        suggested = 0
        unresolved = 0
        updated_page_ids: list[str] = []

        resolved_by_page: dict[str, dict[str, list[tuple[dict[str, Any], dict[str, str]]]]] = {}
        for item in items:
            res = resolved.get(item.item_id)
            if not res:
                unresolved += 1
                continue
            cand = selected_by_id[item.item_id]
            resolved_by_page.setdefault(cand["page_id"], {}).setdefault(cand["line_id"], []).append(
                (cand, res)
            )

        with self._lock:
            for pid, lines_map in resolved_by_page.items():
                pg = self.get_page(pid)
                page_dirty = False
                for reg in pg.regions:
                    for ln in reg.lines:
                        line_items = lines_map.get(ln.id)
                        if not line_items or ln.status == "verified":
                            if line_items:
                                unresolved += len(line_items)
                            continue
                        cur_text = unicodedata.normalize("NFC", ln.text or "")
                        cur_styles = list(ln.styles)
                        cur_spans = list(ln.review_spans)
                        line_dirty = False

                        # Apply right-to-left so earlier string offsets remain valid across multiple spans per line.
                        for cand, res in sorted(line_items, key=lambda pair: pair[0]["offset"], reverse=True):
                            orig_off = int(cand["offset"])
                            orig_len = int(cand["length"])
                            orig_word = str(cand["word"])
                            vlm_text = unicodedata.normalize("NFC", str(res.get("text") or "")).strip()
                            choice = str(res.get("choice") or "").strip().upper()
                            if not vlm_text:
                                unresolved += 1
                                continue

                            match_idx = next(
                                (
                                    idx
                                    for idx, sp in enumerate(cur_spans)
                                    if sp.offset == orig_off
                                    and sp.length == orig_len
                                    and sp.offset + sp.length <= len(cur_text)
                                    and cur_text[sp.offset : sp.offset + sp.length] == orig_word
                                ),
                                None,
                            )
                            if match_idx is None:
                                unresolved += 1
                                continue

                            if vlm_text == orig_word or (choice == "A" and vlm_text == orig_word):
                                cur_spans = [r for j, r in enumerate(cur_spans) if j != match_idx]
                                confirmed += 1
                                line_dirty = True
                            elif apply_changes:
                                cur_text = cur_text[:orig_off] + vlm_text + cur_text[orig_off + orig_len :]
                                cur_styles, cur_spans = _shift_spans_after_replace(
                                    cur_styles,
                                    cur_spans,
                                    start=orig_off,
                                    end=orig_off + orig_len,
                                    replacement_len=len(vlm_text),
                                    drop_span_idx=match_idx,
                                )
                                replaced += 1
                                line_dirty = True
                            else:
                                target_sp = cur_spans[match_idx]
                                dedup_cands = [vlm_text]
                                for existing in target_sp.candidates:
                                    norm_ex = unicodedata.normalize("NFC", str(existing or "")).strip()
                                    if norm_ex and norm_ex not in dedup_cands and norm_ex != orig_word:
                                        dedup_cands.append(norm_ex)
                                    if len(dedup_cands) >= 4:
                                        break
                                cur_spans[match_idx] = target_sp.model_copy(
                                    update={"candidates": dedup_cands}
                                )
                                suggested += 1
                                line_dirty = True

                        if line_dirty:
                            ln.text = unicodedata.normalize("NFC", cur_text)
                            ln.styles = cur_styles
                            ln.review_spans = cur_spans
                            if not cur_spans and ln.status in ("low_conf", "disagree"):
                                ln.status = "ok"
                            page_dirty = True

                if page_dirty:
                    self.save_page(pg)
                    updated_page_ids.append(pid)

            stats = self.index.get_stats()

        return {
            "total_words": total_words,
            "candidates_found": candidates_found,
            "routed": len(items),
            "sheets_sent": sheets_sent,
            "confirmed": confirmed,
            "replaced": replaced,
            "suggested": suggested,
            "unresolved": unresolved,
            "pages_updated": len(updated_page_ids),
            "updated_page_ids": updated_page_ids,
            "stats": stats,
        }

    def effective_eynollah_models_dir(self) -> tuple[Path | None, Literal["project", "env", "default"]]:
        """Resolve effective Eynollah models folder from project manifest or environment."""
        raw_proj = (self.manifest.eynollah_models_dir or "").strip()
        if raw_proj:
            return Path(raw_proj).expanduser().resolve(), "project"
        raw_env = os.environ.get("TYPOLITH_EYNOLLAH_MODELS", "").strip()
        if raw_env:
            return Path(raw_env).expanduser().resolve(), "env"
        return None, "default"

    @_locked
    def update_manifest(
        self,
        name: str | None = None,
        script_profile: str | None = None,
        raise_top_px: int | None = None,
        auto_raise_top: bool | None = None,
        eynollah_models_dir: str | None = None,
    ) -> ProjectManifest:
        """Validate and persist updates to project manifest metadata."""
        manifest = self.manifest.model_copy(deep=True)
        if name is not None:
            cleaned = name.strip()
            if not cleaned:
                raise ValueError("Project name cannot be empty")
            manifest.name = cleaned
        if script_profile is not None:
            if script_profile not in _VALID_SCRIPT_PROFILES:
                raise ValueError(
                    f"Invalid script_profile '{script_profile}'; expected one of {sorted(_VALID_SCRIPT_PROFILES)}"
                )
            manifest.script_profile = script_profile
        if raise_top_px is not None:
            if not (0 <= raise_top_px <= 200):
                raise ValueError(f"raise_top_px must be between 0 and 200, got {raise_top_px}")
            manifest.raise_top_px = int(raise_top_px)
        if auto_raise_top is not None:
            manifest.auto_raise_top = bool(auto_raise_top)
        if eynollah_models_dir is not None:
            if "\x00" in eynollah_models_dir:
                raise ValueError("eynollah_models_dir cannot contain NUL bytes")
            cleaned_dir = eynollah_models_dir.strip()
            manifest.eynollah_models_dir = cleaned_dir or None
        self._write_manifest(manifest)
        return manifest

    def page_thumbnail_png(self, page_id: str, max_width: int = 180) -> bytes:
        """Return a cached PNG thumbnail for the page sidebar."""
        enh_path = self.enhanced_image_path(page_id)
        img_path = enh_path if enh_path is not None else self.page_image_path(page_id)
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing page image: {img_path}")
        thumbs_dir = self.root / ".thumbs"
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        variant = "enh" if enh_path is not None else "orig"
        thumb_path = thumbs_dir / f"{page_id}_{max_width}_{variant}.png"
        src_mtime = img_path.stat().st_mtime
        if thumb_path.is_file() and thumb_path.stat().st_mtime >= src_mtime:
            return thumb_path.read_bytes()

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w > max_width:
                target_h = max(1, int(round(h * (max_width / w))))
                rgb = rgb.resize((max_width, target_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", optimize=True)
            data = buf.getvalue()

        tmp_path = thumb_path.with_name(f".{thumb_path.name}.tmp")
        tmp_path.write_bytes(data)
        os.replace(tmp_path, thumb_path)
        return data

    def _clamp_points(self, pts: list[Point], width: int, height: int) -> list[Point]:
        return [
            (max(0, min(width, int(round(x)))), max(0, min(height, int(round(y)))))
            for x, y in pts
        ]

    def update_line_geometry(
        self,
        page_id: str,
        line_id: str,
        polygon: list[Point] | None = None,
        baseline: list[Point] | None = None,
        raise_top_delta: int | None = None,
    ) -> TextLine:
        """Update polygon/baseline coordinates or raise the upper edge of a line polygon."""
        page = self.get_page(page_id)
        for region in page.regions:
            for line in region.lines:
                if line.id == line_id:
                    if polygon is not None:
                        if len(polygon) < 3:
                            raise ValueError("Line polygon must contain at least 3 points")
                        line.polygon = self._clamp_points(polygon, page.width, page.height)
                    if baseline is not None:
                        if len(baseline) < 2:
                            raise ValueError("Line baseline must contain at least 2 points")
                        line.baseline = self._clamp_points(baseline, page.width, page.height)
                    if raise_top_delta is not None and raise_top_delta != 0 and line.polygon:
                        med_y = statistics.median(p[1] for p in line.polygon)
                        adjusted: list[Point] = []
                        for x, y in line.polygon:
                            if y <= med_y:
                                y = y - int(raise_top_delta)
                            adjusted.append((x, y))
                        line.polygon = self._clamp_points(adjusted, page.width, page.height)
                    self.save_page(page)
                    return line
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def _renumber_region_lines(self, region: TextRegion) -> None:
        def _y_center(ln: TextLine) -> float:
            pts = ln.baseline or ln.polygon
            if not pts:
                return float(ln.reading_order)
            return sum(p[1] for p in pts) / len(pts)

        region.lines.sort(key=_y_center)
        for idx, ln in enumerate(region.lines):
            ln.reading_order = idx

    def _renumber_page_lines(self, page: Page) -> None:
        """Assign contiguous 0..N-1 reading_order across all regions on a page."""
        seq = 0
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in reg.lines:
                ln.reading_order = seq
                seq += 1

    def _next_line_id(self, page: Page) -> str:
        existing_nums = []
        for reg in page.regions:
            for ln in reg.lines:
                tail = ln.id.rsplit("_l", 1)[-1]
                if tail.isdigit():
                    existing_nums.append(int(tail))
        next_num = (max(existing_nums) + 1) if existing_nums else 1
        return f"{page.id}_l{next_num:03d}"

    def add_line(
        self,
        page_id: str,
        polygon: list[Point],
        baseline: list[Point] | None = None,
        text: str = "",
        region_id: str | None = None,
    ) -> TextLine:
        """Add a new line to a region (creating r01 if needed) and renumber reading order."""
        if len(polygon) < 3:
            raise ValueError("Line polygon must contain at least 3 points")
        page = self.get_page(page_id)
        if not page.regions:
            page.regions.append(
                TextRegion(
                    id=f"{page.id}_r01",
                    reading_order=0,
                    region_type="paragraph",
                    polygon=[(0, 0), (page.width, 0), (page.width, page.height), (0, page.height)],
                    lines=[],
                )
            )
        target_reg: TextRegion | None = None
        if region_id is not None:
            for r in page.regions:
                if r.id == region_id:
                    target_reg = r
                    break
            if target_reg is None:
                raise KeyError(f"Region {region_id} not found on page {page_id}")
        else:
            target_reg = page.regions[0]

        clamped_poly = self._clamp_points(polygon, page.width, page.height)

        if baseline and len(baseline) >= 2:
            clamped_base = self._clamp_points(baseline, page.width, page.height)
        else:
            xs = [p[0] for p in clamped_poly]
            ys = [p[1] for p in clamped_poly]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            by = int(round(y0 + 0.72 * (y1 - y0)))
            clamped_base = [(x0, by), (x1, by)]

        new_line = TextLine(
            id=self._next_line_id(page),
            reading_order=len(target_reg.lines),
            baseline=clamped_base,
            polygon=clamped_poly,
            text=unicodedata.normalize("NFC", text),
            status="ok",
        )
        target_reg.lines.append(new_line)
        self._renumber_region_lines(target_reg)
        self._renumber_page_lines(page)
        if page.status == "new":
            page.status = "segmented"
        self.save_page(page)
        self._invalidate_pass1_cache_safe(page_id)
        return new_line

    def delete_line(self, page_id: str, line_id: str) -> Page:
        """Delete a line from the page, renumber reading order, and persist."""
        page = self.get_page(page_id)
        for region in page.regions:
            for idx, line in enumerate(region.lines):
                if line.id == line_id:
                    region.lines.pop(idx)
                    self._renumber_region_lines(region)
                    self._renumber_page_lines(page)
                    saved = self.save_page(page)
                    self._invalidate_pass1_cache_safe(page_id)
                    return saved
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def split_line(
        self,
        page_id: str,
        line_id: str,
        axis: Literal["horizontal", "vertical"] = "horizontal",
        split_pos: int | None = None,
    ) -> tuple[Page, TextLine, TextLine]:
        """Split a line bounding box into two non-overlapping lines along horizontal or vertical axis."""
        page = self.get_page(page_id)
        for region in page.regions:
            for idx, line in enumerate(region.lines):
                if line.id != line_id:
                    continue
                pts = line.polygon or line.baseline
                if not pts:
                    raise ValueError(f"Line {line_id} has no geometry to split")
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)

                if axis == "horizontal":
                    if (y1 - y0) < 8:
                        raise ValueError("Line is too short vertically to split")
                    mid = (y0 + y1) // 2 if split_pos is None else int(split_pos)
                    if not (y0 + 3 <= mid <= y1 - 3):
                        raise ValueError(f"split_pos {mid} outside valid vertical range [{y0 + 3}, {y1 - 3}]")
                    poly1 = self._clamp_points([(x0, y0), (x1, y0), (x1, mid), (x0, mid)], page.width, page.height)
                    poly2 = self._clamp_points([(x0, mid + 1), (x1, mid + 1), (x1, y1), (x0, y1)], page.width, page.height)
                    by1 = max(y0, min(mid, int(round(y0 + 0.78 * (mid - y0)))))
                    by2 = max(mid + 1, min(y1, int(round((mid + 1) + 0.78 * (y1 - (mid + 1))))))
                    base1 = self._clamp_points([(x0, by1), (x1, by1)], page.width, page.height)
                    base2 = self._clamp_points([(x0, by2), (x1, by2)], page.width, page.height)
                elif axis == "vertical":
                    if (x1 - x0) < 12:
                        raise ValueError("Line is too narrow horizontally to split")
                    mid = (x0 + x1) // 2 if split_pos is None else int(split_pos)
                    if not (x0 + 5 <= mid <= x1 - 5):
                        raise ValueError(f"split_pos {mid} outside valid horizontal range [{x0 + 5}, {x1 - 5}]")
                    poly1 = self._clamp_points([(x0, y0), (mid, y0), (mid, y1), (x0, y1)], page.width, page.height)
                    poly2 = self._clamp_points([(mid + 1, y0), (x1, y0), (x1, y1), (mid + 1, y1)], page.width, page.height)
                    if line.baseline:
                        by_avg = int(round(sum(p[1] for p in line.baseline) / len(line.baseline)))
                    else:
                        by_avg = int(round(y0 + 0.78 * (y1 - y0)))
                    by_avg = max(y0, min(y1, by_avg))
                    base1 = self._clamp_points([(x0, by_avg), (mid, by_avg)], page.width, page.height)
                    base2 = self._clamp_points([(mid + 1, by_avg), (x1, by_avg)], page.width, page.height)
                else:
                    raise ValueError(f"Invalid split axis: {axis}")

                line.polygon = poly1
                line.raw_polygon = None
                line.baseline = base1

                second_line = TextLine(
                    id=self._next_line_id(page),
                    reading_order=line.reading_order + 1,
                    baseline=base2,
                    polygon=poly2,
                    text="",
                    conf=None,
                    status="ok",
                    hypotheses=[],
                    styles=[],
                )
                region.lines.insert(idx + 1, second_line)
                self._renumber_page_lines(page)
                self.save_page(page)
                self._invalidate_pass1_cache_safe(page_id)
                return page, line, second_line
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def merge_lines(
        self,
        page_id: str,
        line_id: str,
        target_line_id: str | None = None,
    ) -> tuple[Page, TextLine]:
        """Merge a line with target_line_id (or the next line in reading order)."""
        page = self.get_page(page_id)
        flat: list[tuple[TextRegion, int, TextLine]] = []
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for idx, ln in enumerate(reg.lines):
                flat.append((reg, idx, ln))

        first_pos = next((i for i, (_, _, ln) in enumerate(flat) if ln.id == line_id), None)
        if first_pos is None:
            raise KeyError(f"Line {line_id} not found on page {page_id}")

        if target_line_id is None:
            if first_pos + 1 >= len(flat):
                raise ValueError("No next line on page to merge with")
            second_pos = first_pos + 1
        else:
            if target_line_id == line_id:
                raise ValueError("Cannot merge a line with itself")
            second_pos = next((i for i, (_, _, ln) in enumerate(flat) if ln.id == target_line_id), None)
            if second_pos is None:
                raise KeyError(f"Target line {target_line_id} not found on page {page_id}")

        reg1, _, first_line = flat[first_pos]
        reg2, idx2, second_line = flat[second_pos]

        pts1 = first_line.polygon or first_line.baseline
        pts2 = second_line.polygon or second_line.baseline
        all_pts = pts1 + pts2
        if all_pts:
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            first_line.polygon = self._clamp_points([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], page.width, page.height)
            first_line.raw_polygon = None
            b_pts = first_line.baseline + second_line.baseline
            if b_pts:
                by = int(round(sum(p[1] for p in b_pts) / len(b_pts)))
            else:
                by = int(round(y0 + 0.78 * (y1 - y0)))
            by = max(y0, min(y1, by))
            first_line.baseline = self._clamp_points([(x0, by), (x1, by)], page.width, page.height)

        t1 = unicodedata.normalize("NFC", first_line.text.strip())
        t2 = unicodedata.normalize("NFC", second_line.text.strip())
        if t1 and t2:
            merged_text = unicodedata.normalize("NFC", f"{t1} {t2}")
            shift = len(t1) + 1
        elif t1:
            merged_text = t1
            shift = 0
        else:
            merged_text = t2
            shift = 0

        merged_styles = list(first_line.styles)
        for sp in second_line.styles:
            merged_styles.append(
                ColorSpan(
                    offset=sp.offset + shift,
                    length=sp.length,
                    color=sp.color,
                    kind=sp.kind,
                )
            )

        first_line.text = merged_text
        first_line.styles = merged_styles
        first_line.hypotheses = []
        if first_line.status == "verified" and second_line.status == "verified":
            first_line.status = "verified"
        else:
            first_line.status = "ok"

        # Remove second line from its actual region list
        reg2.lines = [ln for ln in reg2.lines if ln.id != second_line.id]
        if reg2 is not reg1:
            _ = idx2
        self._renumber_page_lines(page)
        self.save_page(page)
        self._invalidate_pass1_cache_safe(page_id)
        return page, first_line

    def reorder_line(
        self,
        page_id: str,
        line_id: str,
        direction: Literal["up", "down"],
    ) -> Page:
        """Move a line up or down by one step in page reading order (across regions if at boundary)."""
        page = self.get_page(page_id)
        ordered_regions = sorted(page.regions, key=lambda r: r.reading_order)
        for r_idx, reg in enumerate(ordered_regions):
            for l_idx, _ in enumerate(reg.lines):
                if reg.lines[l_idx].id != line_id:
                    continue
                if direction == "up":
                    if l_idx > 0:
                        reg.lines[l_idx - 1], reg.lines[l_idx] = reg.lines[l_idx], reg.lines[l_idx - 1]
                    elif r_idx > 0:
                        ln = reg.lines.pop(l_idx)
                        ordered_regions[r_idx - 1].lines.append(ln)
                    else:
                        raise ValueError("Line is already first in reading order")
                elif direction == "down":
                    if l_idx + 1 < len(reg.lines):
                        reg.lines[l_idx], reg.lines[l_idx + 1] = reg.lines[l_idx + 1], reg.lines[l_idx]
                    elif r_idx + 1 < len(ordered_regions):
                        ln = reg.lines.pop(l_idx)
                        ordered_regions[r_idx + 1].lines.insert(0, ln)
                    else:
                        raise ValueError("Line is already last in reading order")
                else:
                    raise ValueError(f"Invalid reorder direction: {direction}")

                self._renumber_page_lines(page)
                return self.save_page(page)
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def _next_region_id(self, page: Page, extra_used: set[str] | None = None) -> str:
        used = {reg.id for reg in page.regions}
        if extra_used:
            used.update(extra_used)
        existing_nums: list[int] = []
        for reg_id in used:
            tail = reg_id.rsplit("_r", 1)[-1]
            if tail.isdigit():
                existing_nums.append(int(tail))
        next_num = (max(existing_nums) + 1) if existing_nums else 1
        candidate = f"{page.id}_r{next_num:02d}"
        while candidate in used:
            next_num += 1
            candidate = f"{page.id}_r{next_num:02d}"
        return candidate

    def _region_bbox_polygon(
        self,
        lines: list[TextLine],
        fallback: list[Point] | None = None,
    ) -> list[Point]:
        pts = [pt for ln in lines for pt in (ln.polygon or ln.baseline)]
        if not pts:
            return list(fallback) if fallback else []
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def update_line_region_type(
        self,
        page_id: str,
        line_id: str,
        region_type: str,
    ) -> tuple[Page, TextLine]:
        """Assign a region class to a line, isolating it into its own region if shared."""
        if region_type not in _EDITABLE_REGION_TYPE_SET:
            raise ValueError(
                f"Invalid region_type '{region_type}'; expected one of {sorted(_EDITABLE_REGION_TYPE_SET)}"
            )
        typed_rtype: RegionType = region_type  # type: ignore[assignment]
        page = self.get_page(page_id)
        ordered_regions = sorted(page.regions, key=lambda r: r.reading_order)

        for r_idx, src_reg in enumerate(ordered_regions):
            for l_idx, target_line in enumerate(src_reg.lines):
                if target_line.id != line_id:
                    continue
                if src_reg.region_type == typed_rtype:
                    return page, target_line

                if len(src_reg.lines) == 1:
                    src_reg.region_type = typed_rtype
                else:
                    before_lines = src_reg.lines[:l_idx]
                    after_lines = src_reg.lines[l_idx + 1 :]
                    new_reg_id = self._next_region_id(page)
                    new_reg = TextRegion(
                        id=new_reg_id,
                        reading_order=0,
                        region_type=typed_rtype,
                        polygon=self._region_bbox_polygon([target_line]),
                        lines=[target_line],
                    )
                    if not before_lines:
                        src_reg.lines = after_lines
                        src_reg.polygon = self._region_bbox_polygon(after_lines, src_reg.polygon)
                        ordered_regions.insert(r_idx, new_reg)
                    elif not after_lines:
                        src_reg.lines = before_lines
                        src_reg.polygon = self._region_bbox_polygon(before_lines, src_reg.polygon)
                        ordered_regions.insert(r_idx + 1, new_reg)
                    else:
                        src_reg.lines = before_lines
                        src_reg.polygon = self._region_bbox_polygon(before_lines, src_reg.polygon)
                        tail_reg = TextRegion(
                            id=self._next_region_id(page, extra_used={new_reg_id}),
                            reading_order=0,
                            region_type=src_reg.region_type,
                            polygon=self._region_bbox_polygon(after_lines, src_reg.polygon),
                            lines=after_lines,
                        )
                        ordered_regions[r_idx : r_idx + 1] = [src_reg, new_reg, tail_reg]

                    page.regions = ordered_regions
                    for idx, reg in enumerate(page.regions):
                        reg.reading_order = idx
                    self._renumber_page_lines(page)

                saved = self.save_page(page)
                return saved, target_line

        raise KeyError(f"Line {line_id} not found on page {page_id}")

    def update_region(
        self,
        page_id: str,
        region_id: str,
        *,
        polygon: list[Point] | None = None,
        region_type: str | None = None,
    ) -> tuple[Page, TextRegion]:
        """Update a region polygon or type on a page without altering line text."""
        page, _summary = self.apply_layout_patch(
            page_id,
            region_updates=[
                {
                    "region_id": region_id,
                    "polygon": polygon,
                    "region_type": region_type,
                }
            ],
        )
        for region in page.regions:
            if region.id == region_id:
                return page, region
        raise KeyError(f"Region {region_id} not found on page {page_id}")

    def reorder_regions(
        self,
        page_id: str,
        region_order: list[str],
    ) -> Page:
        """Reorder regions on a page while preserving all lines and proofread text."""
        page, _summary = self.apply_layout_patch(
            page_id,
            region_order=region_order,
        )
        return page

    def apply_layout_patch(
        self,
        page_id: str,
        *,
        region_updates: list[dict[str, Any]] | None = None,
        line_updates: list[dict[str, Any]] | None = None,
        region_order: list[str] | None = None,
        line_order: list[str] | None = None,
    ) -> tuple[Page, dict[str, Any]]:
        """Apply manual layout updates atomically while keeping proofread text intact."""
        from typolith.engines.layout_editor import apply_layout_patch as _apply_patch

        page = self.get_page(page_id)
        patched, summary = _apply_patch(
            page,
            region_updates=region_updates,
            line_updates=line_updates,
            region_order=region_order,
            line_order=line_order,
        )
        saved = self.save_page(patched)
        return saved, summary

    def verify_page_lines(self, page_id: str, include_flagged: bool = False) -> tuple[Page, int]:
        """Mark eligible non-empty lines on a page as verified."""
        page = self.get_page(page_id)
        updated = 0
        all_lines = [ln for r in page.regions for ln in r.lines]
        for ln in all_lines:
            if not ln.text.strip() or ln.status == "verified":
                continue
            if not include_flagged and ln.status in {"low_conf", "disagree"}:
                continue
            ln.status = "verified"
            updated += 1

        if all_lines and all(ln.status == "verified" for ln in all_lines):
            page.status = "verified"
        self.save_page(page)
        return page, updated

    def find_and_replace(
        self,
        find: str,
        replace: str,
        *,
        regex: bool = False,
        case_sensitive: bool = True,
        scope: Literal["page", "project"] = "project",
        page_id: str | None = None,
        include_verified: bool = False,
        dry_run: bool = True,
        max_previews: int = 30,
    ) -> dict[str, Any]:
        """Search and optionally replace text across one page or the entire project."""
        if not find:
            raise ValueError("Search pattern cannot be empty")
        if scope == "page":
            if not page_id:
                raise ValueError("page_id is required when scope='page'")
            if page_id not in self.manifest.pages:
                raise KeyError(f"Unknown page_id: {page_id}")
            target_pages = [page_id]
        else:
            target_pages = list(self.manifest.pages)

        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(find if regex else re.escape(find), flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern: {exc}") from exc

        norm_replace = unicodedata.normalize("NFC", replace)
        matched_lines = 0
        total_replacements = 0
        skipped_verified = 0
        pages_affected = 0
        previews: list[dict[str, str]] = []

        for pid in target_pages:
            page = self.get_page(pid)
            page_changed = False
            for reg in sorted(page.regions, key=lambda r: r.reading_order):
                for ln in sorted(reg.lines, key=lambda l: l.reading_order):
                    if not ln.text:
                        continue
                    if not regex:
                        new_text, count = pattern.subn(lambda _m: norm_replace, ln.text)
                    else:
                        try:
                            new_text, count = pattern.subn(norm_replace, ln.text)
                        except re.error as exc:
                            raise ValueError(f"Invalid replacement template: {exc}") from exc
                    if count == 0:
                        continue
                    if ln.status == "verified" and not include_verified:
                        skipped_verified += 1
                        continue
                    new_nfc = unicodedata.normalize("NFC", new_text)
                    matched_lines += 1
                    total_replacements += count
                    if not page_changed:
                        pages_affected += 1
                        page_changed = True
                    if len(previews) < max_previews:
                        previews.append(
                            {
                                "page_id": pid,
                                "line_id": ln.id,
                                "status": ln.status,
                                "before": ln.text,
                                "after": new_nfc,
                            }
                        )
                    if not dry_run:
                        ln.text = new_nfc
            if page_changed and not dry_run:
                self.save_page(page)

        return {
            "dry_run": dry_run,
            "matched_lines": matched_lines,
            "total_replacements": total_replacements,
            "pages_affected": pages_affected,
            "skipped_verified": skipped_verified,
            "previews": previews,
            "truncated_previews": max(0, matched_lines - len(previews)),
            "stats": self.index.get_stats(),
        }

    def _import_xml_image_bundle(
        self,
        source: Path,
        *,
        format_label: str,
        parse_fn: Callable[[Path], Page],
        mark_verified: bool = False,
    ) -> list[Page]:
        """Import a folder or ZIP containing page images and matching PAGE XML or ALTO XML files."""
        src = Path(source).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Bundle source not found: {src}")

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            if src.is_file() and src.suffix.lower() == ".zip":
                _extract_zip_safely(src, work_dir)
                scan_root = work_dir
            elif src.is_dir():
                scan_root = src
            else:
                raise ValueError(f"Expected directory or .zip bundle, got: {src}")

            images_by_name: dict[str, Path] = {}
            images_by_lower_name: dict[str, Path] = {}
            images_by_stem: dict[str, Path] = {}
            images_by_lower_stem: dict[str, Path] = {}
            xml_files: list[Path] = []
            for p in sorted(
                scan_root.rglob("*"),
                key=lambda p: _natural_sort_key(str(p.relative_to(scan_root))),
            ):
                if not p.is_file() or p.name.startswith(".") or "__MACOSX" in p.parts:
                    continue
                suf = p.suffix.lower()
                if suf in _IMAGE_EXTS:
                    images_by_name[p.name] = p
                    images_by_lower_name.setdefault(p.name.lower(), p)
                    images_by_stem.setdefault(p.stem, p)
                    images_by_lower_stem.setdefault(p.stem.lower(), p)
                elif suf == ".xml" and p.name.lower() not in {"mets.xml", "metadata.xml"}:
                    xml_files.append(p)

            if not xml_files:
                raise ValueError(f"No {format_label} files found in bundle")

            imported: list[Page] = []
            for xml_path in xml_files:
                try:
                    parsed = parse_fn(xml_path)
                except Exception:
                    continue
                raw_img = (parsed.image_filename or "").replace("\\", "/")
                unquoted_img = urllib.parse.unquote(raw_img)
                img_name = Path(raw_img).name
                img_unquoted_name = Path(unquoted_img).name
                img_stem = Path(raw_img).stem
                img_unquoted_stem = Path(unquoted_img).stem
                img_cand = (
                    images_by_name.get(img_name)
                    or images_by_name.get(img_unquoted_name)
                    or images_by_lower_name.get(img_name.lower())
                    or images_by_lower_name.get(img_unquoted_name.lower())
                    or images_by_stem.get(img_stem)
                    or images_by_stem.get(img_unquoted_stem)
                    or images_by_lower_stem.get(img_stem.lower())
                    or images_by_lower_stem.get(img_unquoted_stem.lower())
                    or images_by_stem.get(xml_path.stem)
                    or images_by_lower_stem.get(xml_path.stem.lower())
                    or (images_by_stem.get(xml_path.stem[:-5]) if xml_path.stem.lower().endswith(".alto") else None)
                    or (images_by_lower_stem.get(xml_path.stem[:-5].lower()) if xml_path.stem.lower().endswith(".alto") else None)
                )
                if img_cand is None:
                    continue

                page = self._register_image(img_cand)
                re_idx = 1
                for region in parsed.regions:
                    for line in region.lines:
                        line.id = f"{page.id}_l{re_idx:03d}"
                        re_idx += 1
                        if mark_verified and line.text.strip():
                            line.status = "verified"
                page.regions = parsed.regions
                has_text = any(ln.text.strip() for r in page.regions for ln in r.lines)
                has_lines = any(r.lines for r in page.regions)
                if mark_verified and has_text and all(
                    ln.status == "verified" for r in page.regions for ln in r.lines
                ):
                    page.status = "verified"
                elif has_text:
                    page.status = "ocr"
                elif has_lines:
                    page.status = "segmented"
                else:
                    page.status = "new"
                imported.append(self.save_page(page))

            if not imported:
                raise ValueError(f"No matching (image + {format_label}) page pairs found in bundle")
            return imported

    def import_pagexml_bundle(self, source: Path, mark_verified: bool = False) -> list[Page]:
        """Import a folder or ZIP containing page images and matching PAGE XML files (e.g. Transkribus export)."""
        def _parse_pagexml(p: Path) -> Page:
            if is_alto_xml(p):
                raise ValueError("ALTO XML file should be handled by import_alto_bundle")
            return read_page_xml(p)

        return self._import_xml_image_bundle(
            source,
            format_label="PAGE XML",
            parse_fn=_parse_pagexml,
            mark_verified=mark_verified,
        )

    def import_alto_bundle(self, source: Path, mark_verified: bool = False) -> list[Page]:
        """Import a folder or ZIP containing page images and matching ALTO XML files."""
        def _parse_alto(p: Path) -> Page:
            if not is_alto_xml(p):
                raise ValueError("Not an ALTO XML file")
            return read_alto_xml(p)

        return self._import_xml_image_bundle(
            source,
            format_label="ALTO XML",
            parse_fn=_parse_alto,
            mark_verified=mark_verified,
        )

    def import_iiif(
        self,
        source: str | Path,
        *,
        page_range: str | None = None,
        max_pages: int | None = None,
        max_width: int | None = None,
        split_spreads: bool = False,
        reading_direction: Literal["ltr", "rtl"] = "ltr",
        timeout_s: float = 30.0,
        transport: Any = None,
    ) -> dict[str, Any]:
        """Import canvases from a IIIF Presentation API v2 or v3 manifest."""
        import httpx

        t0 = time.perf_counter()
        info, base_dir = load_iiif_manifest(
            source,
            max_width=max_width,
            timeout_s=timeout_s,
            transport=transport,
        )
        total_canvases = len(info.canvases)
        if page_range and page_range.strip():
            idxs = parse_page_range(page_range.strip(), total_canvases)
            selected = [info.canvases[i] for i in idxs]
        else:
            selected = list(info.canvases)
        if max_pages is not None and max_pages > 0:
            selected = selected[: int(max_pages)]
        if not selected:
            raise ValueError("No IIIF canvases selected for import")

        imported: list[Page] = []
        skipped: list[dict[str, str]] = []
        last_http_err: Exception | None = None

        timeout = httpx.Timeout(connect=15.0, read=timeout_s, write=15.0, pool=15.0)
        client_kwargs: dict[str, Any] = {"follow_redirects": True, "timeout": timeout}
        if transport is not None:
            client_kwargs["transport"] = transport

        with httpx.Client(**client_kwargs) as client:
            for canvas in selected:
                try:
                    rgb = fetch_iiif_image_rgb(canvas.image_url, base_dir=base_dir, client=client)
                except (httpx.HTTPError, OSError) as exc:
                    last_http_err = exc
                    skipped.append({"canvas_id": canvas.canvas_id, "error": str(exc)})
                    continue
                pages_created = self._register_pil_maybe_split(
                    rgb,
                    split_spreads=split_spreads,
                    reading_direction=reading_direction,
                )
                imported.extend(pages_created)

        if not imported:
            if last_http_err is not None:
                raise last_http_err
            raise ValueError("No pages could be imported from IIIF manifest")

        imported_ids = [p.id for p in imported]
        append_processing_log(
            self.root,
            make_log_entry(
                operation="import",
                engine=f"iiif-{info.version}",
                elapsed_sec=time.perf_counter() - t0,
                page_ids=imported_ids,
                details={
                    "title": info.title,
                    "total_canvases": total_canvases,
                    "selected_canvases": len(selected),
                    "max_width": max_width,
                    "skipped_count": len(skipped),
                },
            ),
        )
        return {
            "title": info.title,
            "iiif_version": info.version,
            "total_canvases": total_canvases,
            "selected_canvases": len(selected),
            "imported": imported_ids,
            "skipped": skipped,
        }

    def import_uploaded_files(
        self,
        files: list[tuple[str, bytes]],
        dpi: int = 300,
        mark_verified: bool = False,
        split_spreads: bool = False,
        reading_direction: Literal["ltr", "rtl"] = "ltr",
    ) -> list[Page]:
        """Import uploaded files (images, PDFs, DjVu, or PAGE XML + images / ZIP)."""
        if not files:
            raise ValueError("No files uploaded")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            saved: list[Path] = []
            for raw_name, payload in files:
                clean_name = Path(raw_name.replace("\\", "/")).name
                if not clean_name:
                    continue
                dst = td_path / clean_name
                dst.write_bytes(payload)
                saved.append(dst)

            has_xml = any(
                p.suffix.lower() == ".xml" and p.name.lower() not in {"mets.xml", "metadata.xml"}
                for p in saved
            )
            zip_files = [p for p in saved if p.suffix.lower() == ".zip"]
            if has_xml:
                last_val_err: ValueError | None = None
                for xml_importer in (self.import_pagexml_bundle, self.import_alto_bundle):
                    try:
                        return xml_importer(td_path, mark_verified=mark_verified)
                    except ValueError as exc:
                        last_val_err = exc
                if last_val_err is not None:
                    raise last_val_err

            imported: list[Page] = []
            for zf_path in zip_files:
                imported.extend(
                    self.import_source(
                        zf_path,
                        dpi=dpi,
                        mark_verified=mark_verified,
                        split_spreads=split_spreads,
                        reading_direction=reading_direction,
                    )
                )

            for p in saved:
                if p.suffix.lower() == ".zip" or p.name.lower() in {"mets.xml", "metadata.xml"}:
                    continue
                imported.extend(
                    self.import_source(
                        p,
                        dpi=dpi,
                        mark_verified=mark_verified,
                        split_spreads=split_spreads,
                        reading_direction=reading_direction,
                    )
                )
            return imported

    def train_split_preview(
        self,
        val_ratio: float = 0.15,
        seed: int = 42,
        only_verified: bool = True,
    ) -> dict[str, Any]:
        """Compute a dry-run summary of the page-disjoint train/validation split."""
        if not (0.0 < val_ratio < 0.8):
            raise ValueError(f"val_ratio must be between 0.0 and 0.8, got {val_ratio}")

        pages_lines: dict[str, int] = {}
        eligible_texts: list[str] = []
        for pid in self.manifest.pages:
            page = self.get_page(pid)
            cnt = 0
            for region in page.regions:
                for line in region.lines:
                    txt = line.text.strip()
                    if not txt:
                        continue
                    if only_verified and line.status != "verified":
                        continue
                    cnt += 1
                    eligible_texts.append(txt)
            if cnt > 0:
                pages_lines[pid] = cnt

        coverage = compute_alphabet_coverage(eligible_texts, self.manifest.script_profile)

        if not pages_lines:
            return {
                "eligible_pages": 0,
                "eligible_lines": 0,
                "train_pages": [],
                "val_pages": [],
                "train_lines": 0,
                "val_lines": 0,
                "only_verified": only_verified,
                "val_ratio": val_ratio,
                "warning": "no_eligible_lines",
                "alphabet_coverage": coverage,
            }

        page_ids = list(pages_lines.keys())
        warning: str | None = None
        if len(page_ids) >= 2:
            rng = random.Random(seed)
            shuffled = list(page_ids)
            rng.shuffle(shuffled)
            n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
            val_pages = sorted(shuffled[:n_val])
            train_pages = sorted(shuffled[n_val:])
        else:
            train_pages = list(page_ids)
            val_pages = []
            warning = "single_page_no_val"

        return {
            "eligible_pages": len(page_ids),
            "eligible_lines": sum(pages_lines.values()),
            "train_pages": train_pages,
            "val_pages": val_pages,
            "train_lines": sum(pages_lines[p] for p in train_pages),
            "val_lines": sum(pages_lines[p] for p in val_pages),
            "only_verified": only_verified,
            "val_ratio": val_ratio,
            "warning": warning,
            "alphabet_coverage": coverage,
        }

    def run_qa(self, max_issues: int = 300) -> dict[str, Any]:
        """Run document-wide QA checks for homoglyphs, dangling marks, empty/stub lines, and unsegmented pages."""
        issues: list[dict[str, Any]] = []
        by_kind: dict[str, int] = {
            "latin_homoglyph": 0,
            "dangling_combining": 0,
            "empty_line": 0,
            "stub_line": 0,
            "unsegmented_page": 0,
        }
        total_issues = 0
        lines_scanned = 0

        def _add_issue(
            kind: str,
            severity: str,
            page_id: str,
            line_id: str | None,
            reading_order: int | None,
            detail: str,
            text: str,
        ) -> None:
            nonlocal total_issues
            by_kind[kind] += 1
            total_issues += 1
            if len(issues) < max_issues:
                issues.append(
                    {
                        "kind": kind,
                        "severity": severity,
                        "page_id": page_id,
                        "line_id": line_id,
                        "reading_order": reading_order,
                        "detail": detail,
                        "text": text,
                    }
                )

        for pid in self.manifest.pages:
            page = self.get_page(pid)
            ordered_regs = sorted(page.regions, key=lambda r: r.reading_order)
            page_lines = [
                ln
                for reg in ordered_regs
                for ln in sorted(reg.lines, key=lambda item: item.reading_order)
            ]
            if not page_lines:
                _add_issue(
                    "unsegmented_page",
                    "warning",
                    pid,
                    None,
                    None,
                    "No segmented lines",
                    "",
                )
                continue

            has_non_empty = any(ln.text.strip() for ln in page_lines)
            for ln in page_lines:
                lines_scanned += 1
                raw_text = unicodedata.normalize("NFC", ln.text)
                stripped = raw_text.strip()

                if not stripped:
                    if has_non_empty or page.status in {"ocr", "verified"}:
                        _add_issue(
                            "empty_line",
                            "info",
                            pid,
                            ln.id,
                            ln.reading_order,
                            "Empty transcription",
                            "",
                        )
                    continue

                if len(stripped) <= 2 and not _STUB_SAFE_RE.fullmatch(stripped):
                    _add_issue(
                        "stub_line",
                        "info",
                        pid,
                        ln.id,
                        ln.reading_order,
                        f"Very short line ({len(stripped)} ch.)",
                        stripped,
                    )

                dangling_codes: list[str] = []
                for idx, ch in enumerate(raw_text):
                    if unicodedata.category(ch) == "Mn":
                        if idx == 0:
                            dangling_codes.append(f"U+{ord(ch):04X}")
                        else:
                            prev = raw_text[idx - 1]
                            if prev.isspace() or unicodedata.category(prev).startswith(("P", "Z", "C")):
                                dangling_codes.append(f"U+{ord(ch):04X}")
                if dangling_codes:
                    uniq = ", ".join(dict.fromkeys(dangling_codes))
                    _add_issue(
                        "dangling_combining",
                        "error",
                        pid,
                        ln.id,
                        ln.reading_order,
                        f"Combining mark without base char: {uniq}",
                        stripped,
                    )

                bad_tokens: list[str] = []
                bad_chars: list[str] = []
                for tok in _WORD_TOKEN_RE.findall(stripped):
                    has_cyr = any(_is_cyrillic_char(c) for c in tok)
                    if not has_cyr:
                        continue
                    lat_hits = [c for c in tok if c in _LATIN_CONFUSABLES]
                    if lat_hits:
                        bad_tokens.append(tok)
                        bad_chars.extend(lat_hits)
                if bad_tokens:
                    chars_str = ", ".join(dict.fromkeys(bad_chars))
                    toks_str = ", ".join(bad_tokens[:3])
                    _add_issue(
                        "latin_homoglyph",
                        "error",
                        pid,
                        ln.id,
                        ln.reading_order,
                        f"Latin '{chars_str}' inside Cyrillic ({toks_str})",
                        stripped,
                    )

        return {
            "summary": {
                "pages_scanned": len(self.manifest.pages),
                "lines_scanned": lines_scanned,
                "total": total_issues,
                "by_kind": by_kind,
            },
            "issues": issues,
            "truncated": max(0, total_issues - len(issues)),
        }

    def import_hypotheses_tsv(
        self,
        tsv_text: str,
        *,
        source: Literal["optical", "vlm", "manual"] = "vlm",
        model_id: str | None = None,
        flag_disagree: bool = True,
    ) -> dict[str, Any]:
        """Import secondary model readings from TSV and optionally flag disagreements."""
        known_pages = set(self.manifest.pages)
        parsed_rows: list[tuple[str | None, str, str, float | None]] = []

        for raw_line in tsv_text.splitlines():
            if not raw_line.strip():
                continue
            parts = raw_line.split("\t")
            first = parts[0].strip()
            if first.lower() in {"page_id", "line_id", "id"} and len(parts) >= 2:
                continue

            pid: str | None = None
            lid: str
            text: str
            conf: float | None = None

            if len(parts) >= 3 and first in known_pages:
                pid = first
                lid = parts[1].strip()
                text = parts[2]
                if len(parts) >= 4:
                    try:
                        val = float(parts[3].strip())
                        if 0.0 <= val <= 1.0:
                            conf = val
                    except ValueError:
                        conf = None
            elif len(parts) >= 2:
                lid = first
                text = parts[1]
                if "_" in lid:
                    cand_pid = lid.split("_", 1)[0]
                    if cand_pid in known_pages:
                        pid = cand_pid
                if len(parts) >= 3:
                    try:
                        val = float(parts[2].strip())
                        if 0.0 <= val <= 1.0:
                            conf = val
                    except ValueError:
                        conf = None
            else:
                continue

            parsed_rows.append((pid, lid, unicodedata.normalize("NFC", text), conf))

        by_page: dict[str, dict[str, tuple[str, float | None]]] = {}
        unresolved: dict[str, tuple[str, float | None]] = {}
        for pid, lid, txt, conf in parsed_rows:
            if pid is not None:
                by_page.setdefault(pid, {})[lid] = (txt, conf)
            else:
                unresolved[lid] = (txt, conf)

        matched = 0
        unmatched = 0
        pages_updated = 0
        disagree = 0
        agreed = 0

        candidate_pages = list(self.manifest.pages) if unresolved else list(by_page.keys())
        for pid in candidate_pages:
            if pid not in known_pages:
                continue
            page_targets = by_page.get(pid, {})
            if not page_targets and not unresolved:
                continue
            page = self.get_page(pid)
            page_dirty = False
            for reg in page.regions:
                for ln in reg.lines:
                    hit = page_targets.pop(ln.id, None)
                    if hit is None and ln.id in unresolved:
                        hit = unresolved.pop(ln.id)
                    if hit is None:
                        continue

                    imp_txt, imp_conf = hit
                    matched += 1
                    page_dirty = True

                    if ln.baseline_ocr is None and ln.text.strip():
                        ln.baseline_ocr = unicodedata.normalize("NFC", ln.text)
                    if source == "vlm" and ln.text.strip() and not any(
                        h.source == "optical" for h in ln.hypotheses
                    ):
                        ln.hypotheses.append(
                            Hypothesis(source="optical", text=ln.text, conf=ln.conf)
                        )

                    ln.hypotheses = [h for h in ln.hypotheses if h.source != source]
                    ln.hypotheses.append(
                        Hypothesis(source=source, text=imp_txt, conf=imp_conf, model_id=model_id)
                    )

                    if flag_disagree and ln.status != "verified" and ln.text.strip():
                        left = _WS_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", ln.text)).strip()
                        right = _WS_COLLAPSE_RE.sub(" ", imp_txt).strip()
                        if left != right:
                            ln.status = "disagree"
                            disagree += 1
                        else:
                            agreed += 1

            unmatched += len(page_targets)
            if page_dirty:
                self.save_page(page)
                pages_updated += 1

        unmatched += len(unresolved)
        for pid, targets in by_page.items():
            if pid not in known_pages:
                unmatched += len(targets)

        return {
            "matched": matched,
            "unmatched": unmatched,
            "pages_updated": pages_updated,
            "disagree": disagree,
            "agreed": agreed,
            "stats": self.index.get_stats(),
        }

    def restore_page_regions(
        self,
        page_id: str,
        regions: list[TextRegion],
        status: PageStatus | None = None,
    ) -> Page:
        """Replace a page's regions and optional status (used for page-level undo/redo)."""
        page = self.get_page(page_id)
        page.regions = regions
        if status is not None:
            page.status = status
        self._renumber_page_lines(page)
        return self.save_page(page)
