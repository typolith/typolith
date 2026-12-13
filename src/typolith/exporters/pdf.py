"""Two-layer Searchable PDF exporter using subsetted fonts, render_mode=3, and /ActualText."""

from __future__ import annotations

import io
import os
import re
import statistics
import tempfile
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

from ._text import (
    filter_spans_for_profile,
    is_church_slavonic_profile,
    is_civil_historical_profile,
    normalize_text_and_spans,
)

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine, TextRegion
    from typolith.storage.project import TypolithProject

_BT_ET_RE = re.compile(r"BT\b.*?ET\b", re.DOTALL)
_CS_EXCLUSIVE_RE = re.compile(
    r"[\u0460\u0461\u0464-\u0471\u0476-\u0489\u1C80-\u1C8F\u2DE0-\u2DFF\uA640-\uA69F\uFE2E\uFE2F]"
)

_BUNDLED_PONOMAR_TTF = Path(__file__).resolve().parents[1] / "fonts" / "PonomarUnicode.ttf"
_BUNDLED_NOTO_SERIF_TTF = Path(__file__).resolve().parents[1] / "fonts" / "NotoSerif-Regular.ttf"
_BUNDLED_NOTO_SERIF_ITALIC_TTF = Path(__file__).resolve().parents[1] / "fonts" / "NotoSerif-Italic.ttf"

_FONT_CANDIDATES: list[Path] = [
    _BUNDLED_PONOMAR_TTF,
    _BUNDLED_NOTO_SERIF_TTF,
    Path.home() / "Library" / "Fonts" / "PonomarUnicode.ttf",
    Path.home() / "Library" / "Fonts" / "Ponomar-Regular.ttf",
    Path.home() / "Library" / "Fonts" / "MonomakhUnicode.ttf",
    Path.home() / "Library" / "Fonts" / "GentiumPlus-Regular.ttf",
    Path("/Library/Fonts/PonomarUnicode.ttf"),
    Path("/Library/Fonts/MonomakhUnicode.ttf"),
    Path("/Library/Fonts/GentiumPlus-Regular.ttf"),
    Path("/Library/Fonts/DejaVuSerif.ttf"),
    Path("/usr/share/fonts/truetype/ponomar/PonomarUnicode.ttf"),
    Path("/usr/share/fonts/truetype/gentium-plus/GentiumPlus-Regular.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
    Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
]


def _is_slavonic_font(path: Path) -> bool:
    return any(tok in path.name for tok in ("Ponomar", "Monomakh", "Triodion"))


def find_unicode_fonts(
    preferred: Path | None = None,
    script_profile: str = "cu-synodal",
) -> list[Path]:
    """Locate primary and complementary fallback TTF/OTF fonts for multi-script PDF export."""
    if preferred is not None:
        pref = Path(preferred)
        if not pref.is_file():
            raise FileNotFoundError(f"Preferred font not found: {pref}")
        out: list[Path] = [pref]
        for cand in _FONT_CANDIDATES:
            if cand.is_file() and cand.resolve() != pref.resolve():
                if _is_slavonic_font(pref) != _is_slavonic_font(cand):
                    out.append(cand)
                    break
        return out

    seen: set[Path] = set()
    existing: list[Path] = []
    for cand in _FONT_CANDIDATES:
        if cand.is_file():
            res = cand.resolve()
            if res not in seen:
                seen.add(res)
                existing.append(cand)
    if not existing:
        return []

    slavonic = [p for p in existing if _is_slavonic_font(p)]
    general = [p for p in existing if not _is_slavonic_font(p)]
    if "polytonic" in (script_profile or "").lower():
        general = [
            *[p for p in general if "Gentium" in p.name],
            *[p for p in general if "Gentium" not in p.name],
        ]

    ordered: list[Path] = []
    if is_church_slavonic_profile(script_profile):
        if slavonic:
            ordered.append(slavonic[0])
        if general:
            ordered.append(general[0])
    elif is_civil_historical_profile(script_profile):
        return general[:3] or [existing[0]]
    else:
        ordered.extend(general[:3])
        if slavonic:
            ordered.append(slavonic[0])
    return ordered or [existing[0]]


def find_unicode_font(
    preferred: Path | None = None,
    script_profile: str = "cu-synodal",
) -> Path | None:
    """Locate an open or system TrueType/OpenType font suited to historical scripts."""
    fonts = find_unicode_fonts(preferred=preferred, script_profile=script_profile)
    return fonts[0] if fonts else None


def _load_font_cmap(font_path: Path) -> set[int]:
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return set()
    try:
        with TTFont(str(font_path)) as ft:
            return set((ft.getBestCmap() or {}).keys())
    except Exception:
        return set()


def _font_covers_token(token: str, cmap: set[int]) -> bool:
    if not cmap:
        return True
    for form in ("NFC", "NFD"):
        norm = unicodedata.normalize(form, token)
        if all((ord(ch) in cmap or ch.isspace()) for ch in norm):
            return True
    return False


def _split_grapheme_clusters(text: str) -> list[str]:
    """Group base characters with trailing combining marks so diacritics/titlos stay attached."""
    if not text:
        return []
    clusters: list[str] = []
    for ch in text:
        if clusters and unicodedata.category(ch) in {"Mn", "Me"}:
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def _pick_font_idx(token: str, font_paths: list[Path], cmaps: list[set[int]]) -> int:
    if len(font_paths) <= 1:
        return 0
    for idx, cmap in enumerate(cmaps):
        if _font_covers_token(token, cmap):
            return idx
    best_idx = 0
    best_hits = -1
    norm = unicodedata.normalize("NFC", token)
    for idx, cmap in enumerate(cmaps):
        hits = sum(1 for ch in norm if not ch.isspace() and ord(ch) in cmap)
        if hits > best_hits:
            best_hits = hits
            best_idx = idx
    return best_idx


def _slot_fs_scale(
    font_paths: list[Path],
    slot_idx: int,
    prefer_primary_clusters: bool,
) -> float:
    """Keep uniform font size across bundled historical and Slavonic font slots."""
    return 1.0


def _split_token_by_font(
    token: str,
    font_paths: list[Path],
    cmaps: list[set[int]],
    *,
    prefer_primary_clusters: bool = False,
) -> list[tuple[str, int]]:
    """Split a non-whitespace token across complementary fonts only when a single font lacks glyphs."""
    if len(font_paths) <= 1 or not token or token.isspace():
        return [(token, 0)]
    if prefer_primary_clusters:
        if _font_covers_token(token, cmaps[0]):
            return [(token, 0)]
    else:
        idx = _pick_font_idx(token, font_paths, cmaps)
        if _font_covers_token(token, cmaps[idx]):
            return [(token, idx)]

    clusters = _split_grapheme_clusters(token)
    if len(clusters) <= 1:
        return [(token, _pick_font_idx(token, font_paths, cmaps))]

    parts: list[tuple[str, int]] = []
    for cl in clusters:
        c_idx = _pick_font_idx(cl, font_paths, cmaps)
        if parts and parts[-1][1] == c_idx:
            parts[-1] = (parts[-1][0] + cl, c_idx)
        else:
            parts.append((cl, c_idx))
    return parts


def _route_styled_token(
    token: str,
    font_paths: list[Path],
    cmaps: list[set[int]],
    *,
    prefer_primary_clusters: bool,
    is_cs: bool,
    slavonic_slot_idx: int | None,
) -> list[tuple[str, int]]:
    """Route a non-whitespace token respecting explicit Church Slavonic spans."""
    if (
        is_cs
        and slavonic_slot_idx is not None
        and 0 <= slavonic_slot_idx < len(font_paths)
        and token
        and not token.isspace()
    ):
        sl_cmap = cmaps[slavonic_slot_idx]
        if _font_covers_token(token, sl_cmap):
            return [(token, slavonic_slot_idx)]
        parts: list[tuple[str, int]] = []
        for cl in _split_grapheme_clusters(token):
            if _font_covers_token(cl, sl_cmap):
                sub_parts = [(cl, slavonic_slot_idx)]
            else:
                sub_parts = _split_token_by_font(
                    cl,
                    font_paths,
                    cmaps,
                    prefer_primary_clusters=prefer_primary_clusters,
                )
            for seg, idx in sub_parts:
                if parts and parts[-1][1] == idx:
                    parts[-1] = (parts[-1][0] + seg, idx)
                else:
                    parts.append((seg, idx))
        return parts or [(token, 0)]
    return _split_token_by_font(
        token,
        font_paths,
        cmaps,
        prefer_primary_clusters=prefer_primary_clusters,
    )


def subset_font_for_text(font_path: Path, text: str, out_path: Path) -> Path:
    """Subset a TTF/OTF font to the code points actually used in the exported text."""
    try:
        from fontTools import subset as ft_subset
        from fontTools.ttLib import TTFont
    except ImportError:
        return font_path

    try:
        font = TTFont(str(font_path))
        unicodes = {ord(" "), ord(".")}
        for ch in unicodedata.normalize("NFC", text):
            unicodes.add(ord(ch))
        for ch in unicodedata.normalize("NFD", text):
            unicodes.add(ord(ch))

        options = ft_subset.Options()
        options.layout_features = ["*"]
        options.name_IDs = ["*"]
        options.hinting = True
        options.glyph_names = False

        subsetter = ft_subset.Subsetter(options=options)
        subsetter.populate(unicodes=unicodes)
        subsetter.subset(font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        font.save(str(out_path))
        font.close()
        return out_path
    except Exception:
        return font_path


def _utf16be_hex(text: str) -> str:
    return "FEFF" + text.encode("utf-16-be").hex().upper()


def _line_bbox(line: TextLine, page_width: int, page_height: int) -> tuple[int, int, int, int]:
    pts = line.polygon or line.baseline
    if not pts:
        return (0, 0, page_width, max(16, page_height // 20))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs))
    y0 = max(0, min(ys))
    x1 = min(page_width, max(xs))
    y1 = min(page_height, max(ys))
    return (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))


def _metric_line_bbox(line: TextLine, page_width: int, page_height: int) -> tuple[int, int, int, int]:
    """Use un-padded raw_polygon when available so raise_top does not inflate font sizing."""
    pts = line.raw_polygon or line.polygon or line.baseline
    if not pts:
        return (0, 0, page_width, max(16, page_height // 20))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs))
    y0 = max(0, min(ys))
    x1 = min(page_width, max(xs))
    y1 = min(page_height, max(ys))
    return (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))


def _baseline_y(line: TextLine, y0: int, y1: int) -> float:
    if line.baseline:
        return float(sum(p[1] for p in line.baseline)) / float(len(line.baseline))
    return float(y0) + 0.8 * float(max(1, y1 - y0))


def _word_layout(
    line: TextLine,
    page_width: int,
    page_height: int,
    scale: float,
) -> list[tuple[str, float, float, float]]:
    """Return list of (word_text, pdf_x, pdf_baseline_y, pdf_fontsize)."""
    words = [w for w in line.text.strip().split() if w]
    if not words:
        return []
    x0, y0, x1, y1 = _line_bbox(line, page_width, page_height)
    base_y = _baseline_y(line, y0, y1)
    box_h = max(8.0, float(y1 - y0))
    fontsize = max(6.0, min(48.0, box_h * 0.55 * scale))
    pdf_y = max(fontsize, base_y * scale)

    total_chars = sum(len(w) for w in words) + max(0, len(words) - 1)
    box_w = max(8.0, float(x1 - x0))
    step = box_w / float(max(1, total_chars))
    cursor = float(x0)

    placed: list[tuple[str, float, float, float]] = []
    for w in words:
        placed.append((w, cursor * scale, pdf_y, fontsize))
        cursor += float(len(w) + 1) * step
    return placed


def _inject_actualtext(pdf_path: Path, page_words: list[list[str]], out_path: Path) -> None:
    """Wrap each word BT..ET block in /Span << /ActualText <FEFF...> >> BDC ... EMC."""
    import pikepdf

    with pikepdf.open(pdf_path) as pdf:
        for page_idx, words in enumerate(page_words):
            if page_idx >= len(pdf.pages) or not words:
                continue
            pg = pdf.pages[page_idx]
            pg.contents_coalesce()
            raw = pg.Contents.read_bytes().decode("latin1")
            matches = list(_BT_ET_RE.finditer(raw))
            if not matches:
                continue

            parts: list[str] = []
            last = 0
            for idx, m in enumerate(matches):
                parts.append(raw[last : m.start()])
                if idx < len(words):
                    hex_u16 = _utf16be_hex(words[idx])
                    parts.append(f"/Span << /ActualText <{hex_u16}> >> BDC\n{m.group(0)}\nEMC")
                else:
                    parts.append(m.group(0))
                last = m.end()
            parts.append(raw[last:])
            pg.Contents = pdf.make_stream("".join(parts).encode("latin1"))

        with tempfile.NamedTemporaryFile(
            dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp", delete=False
        ) as tf:
            tmp = Path(tf.name)
        try:
            pdf.save(tmp)
            os.replace(tmp, out_path)
        except BaseException:
            if tmp.exists():
                tmp.unlink()
            raise


def _insert_page_image_safe(pdf_page: Any, rect: Any, img_path: Path) -> None:
    """Embed a scan image safely, stripping 1-bit / mismatched ICC profiles before MuPDF insert."""
    try:
        from PIL import Image

        with Image.open(img_path) as im:
            icc = im.info.get("icc_profile")
            icc_cs = icc[16:20] if isinstance(icc, (bytes, bytearray)) and len(icc) >= 20 else None
            has_bad_icc = bool(
                icc
                and (
                    (im.mode in ("RGB", "RGBA") and icc_cs != b"RGB ")
                    or (im.mode in ("L", "LA") and icc_cs != b"GRAY")
                    or im.mode not in ("RGB", "RGBA", "L", "LA")
                )
            )
            if im.mode == "1" or has_bad_icc:
                safe_mode = "L" if im.mode in ("1", "L", "I", "F") else ("LA" if im.mode == "LA" else "RGB")
                converted = im.convert(safe_mode) if im.mode != safe_mode else im.copy()
                converted.info.pop("icc_profile", None)
                buf = io.BytesIO()
                converted.save(buf, format="PNG")
                pdf_page.insert_image(rect, stream=buf.getvalue())
                return
    except Exception:
        pass
    pdf_page.insert_image(rect, filename=str(img_path))


def export_searchable_pdf(
    project: TypolithProject,
    out_pdf: Path,
    page_ids: list[str] | None = None,
    dpi: int = 300,
    font_path: Path | None = None,
) -> dict[str, int | str | bool]:
    """Export project pages into a two-layer Searchable PDF with /ActualText spans."""
    try:
        import pikepdf  # noqa: F401
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF and pikepdf are required for Searchable PDF export. "
            "Install with `pip install 'typolith[pdf]'`."
        ) from exc

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")
    out = Path(out_pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = 72.0 / float(max(72, dpi))

    pages = [project.get_page(pid) for pid in targets]
    all_text = "\n".join(
        unicodedata.normalize("NFC", line.text)
        for pg in pages
        for reg in pg.regions
        for line in reg.lines
        if line.text.strip()
    )

    script_profile = project.manifest.script_profile
    prefer_primary_clusters = not is_church_slavonic_profile(script_profile)
    font_paths = find_unicode_fonts(
        preferred=font_path,
        script_profile=script_profile,
    )
    open_fonts = [fp for fp in font_paths if not _is_proprietary_system_font(fp)]
    if open_fonts:
        font_paths = open_fonts
    cmaps = [_load_font_cmap(fp) for fp in font_paths]
    routed_chunks: list[list[str]] = [[] for _ in font_paths]
    if font_paths:
        for pg in pages:
            for reg in pg.regions:
                for line in reg.lines:
                    for word in unicodedata.normalize("NFC", line.text).strip().split():
                        if word:
                            for sub_tok, idx in _split_token_by_font(
                                word,
                                font_paths,
                                cmaps,
                                prefer_primary_clusters=prefer_primary_clusters,
                            ):
                                routed_chunks[idx].append(sub_tok)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        slot_fonts: dict[int, tuple[str, Path, pymupdf.Font]] = {}
        for idx, fp in enumerate(font_paths):
            if idx > 0 and not routed_chunks[idx]:
                continue
            subset_txt = " ".join(routed_chunks[idx]) or (all_text or " ")
            sub_p = subset_font_for_text(
                fp,
                subset_txt,
                tmp_dir / f"subset_{idx}_{fp.name}",
            )
            slot_fonts[idx] = (
                f"F{len(slot_fonts)}",
                sub_p,
                pymupdf.Font(fontfile=str(sub_p)),
            )

        doc = pymupdf.open()
        page_words: list[list[str]] = []
        exported_words = 0
        exported_lines = 0

        for pg in pages:
            pdf_w = max(72.0, float(pg.width) * scale)
            pdf_h = max(72.0, float(pg.height) * scale)
            pdf_page = doc.new_page(width=pdf_w, height=pdf_h)
            img_path = project.page_image_path(pg.id)
            if img_path.is_file():
                _insert_page_image_safe(pdf_page, pymupdf.Rect(0, 0, pdf_w, pdf_h), img_path)

            words_for_page: list[str] = []
            for f_name, f_path, _f_obj in slot_fonts.values():
                pdf_page.insert_font(fontname=f_name, fontfile=str(f_path))

            for reg in sorted(pg.regions, key=lambda r: r.reading_order):
                for line in sorted(reg.lines, key=lambda ln: ln.reading_order):
                    stripped = unicodedata.normalize("NFC", line.text).strip()
                    if not stripped:
                        continue
                    x0, y0, x1, y1 = _line_bbox(line, pg.width, pg.height)
                    _, my0, _, my1 = _metric_line_bbox(line, pg.width, pg.height)
                    box_h = max(8.0, float(my1 - my0))
                    base_y = _baseline_y(line, y0, y1)
                    fontsize = max(6.0, min(48.0, box_h * 0.56 * scale))
                    pdf_y = max(fontsize, base_y * scale)
                    target_w = max(8.0, float(x1 - x0) * scale)

                    primary_fobj = slot_fonts[0][2] if slot_fonts else None
                    tok_list: list[tuple[str, int]] = []
                    natural_w = 0.0
                    for tok in _TOKEN_WS_RE.findall(stripped):
                        if tok.isspace() or not slot_fonts:
                            slot_idx = 0
                            fobj = primary_fobj
                            natural_w += _measure_text(tok, fobj, fontsize)
                            tok_list.append((tok, slot_idx))
                        else:
                            for sub_tok, chosen in _split_token_by_font(
                                tok,
                                font_paths,
                                cmaps,
                                prefer_primary_clusters=prefer_primary_clusters,
                            ):
                                slot_idx = chosen if chosen in slot_fonts else 0
                                fobj = slot_fonts[slot_idx][2]
                                s_fs = fontsize * _slot_fs_scale(font_paths, slot_idx, prefer_primary_clusters)
                                natural_w += _measure_text(sub_tok, fobj, s_fs)
                                tok_list.append((sub_tok, slot_idx))

                    if not any(not tok.isspace() for tok, _ in tok_list):
                        continue

                    sx = 1.0
                    active_fs = fontsize
                    if natural_w > target_w * 1.02 and natural_w > 0.0:
                        ratio = target_w / natural_w
                        if ratio < 0.65:
                            active_fs = max(5.0, fontsize * (ratio / 0.72))
                            new_w = 0.0
                            for tok, slot_idx in tok_list:
                                fobj = slot_fonts[slot_idx][2] if slot_fonts else None
                                s_fs = active_fs * _slot_fs_scale(font_paths, slot_idx, prefer_primary_clusters)
                                new_w += _measure_text(tok, fobj, s_fs)
                            sx = min(1.0, target_w / max(1.0, new_w))
                        else:
                            sx = ratio

                    cursor_x = float(x0) * scale
                    exported_lines += 1
                    for tok, slot_idx in tok_list:
                        fobj = slot_fonts[slot_idx][2] if slot_fonts else None
                        tok_fs = active_fs * _slot_fs_scale(font_paths, slot_idx, prefer_primary_clusters)
                        tok_w = _measure_text(tok, fobj, tok_fs) * sx
                        if tok.isspace():
                            cursor_x += tok_w
                            continue
                        if slot_fonts:
                            font_name = slot_fonts[slot_idx][0]
                            draw_arg = tok
                        else:
                            font_name = "helv"
                            draw_arg = "."
                        morph = (
                            (
                                pymupdf.Point(cursor_x, pdf_y),
                                pymupdf.Matrix(sx, 0.0, 0.0, 1.0, 0.0, 0.0),
                            )
                            if sx < 0.999
                            else None
                        )
                        pdf_page.insert_text(
                            pymupdf.Point(cursor_x, pdf_y),
                            draw_arg,
                            fontname=font_name,
                            fontsize=tok_fs,
                            render_mode=3,
                            morph=morph,
                        )
                        words_for_page.append(tok)
                        exported_words += 1
                        cursor_x += tok_w

            page_words.append(words_for_page)

        raw_pdf = tmp_dir / "raw.pdf"
        doc.save(raw_pdf)
        doc.close()
        _inject_actualtext(raw_pdf, page_words, out)

    return {
        "pages": len(pages),
        "lines": exported_lines,
        "words": exported_words,
        "subsetted_font": bool(slot_fonts),
        "fonts_embedded": len(slot_fonts),
        "out_path": str(out),
    }


_DEFAULT_RUBRIC_RGB: tuple[float, float, float] = (0.663, 0.149, 0.149)  # #A92626
_DEFAULT_INK_RGB: tuple[float, float, float] = (0.09, 0.09, 0.10)
_PAPER_COLORS: dict[str, tuple[tuple[float, float, float], tuple[int, int, int]]] = {
    "white": ((1.0, 1.0, 1.0), (255, 255, 255)),
    "warm": ((0.984, 0.969, 0.933), (251, 247, 238)),
}
_TOKEN_WS_RE = re.compile(r"\S+|\s+")


def _parse_hex_rgb_float(color: str) -> tuple[float, float, float]:
    cleaned = (color or "").strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (
                int(cleaned[0:2], 16) / 255.0,
                int(cleaned[2:4], 16) / 255.0,
                int(cleaned[4:6], 16) / 255.0,
            )
        except ValueError:
            pass
    return _DEFAULT_RUBRIC_RGB


def _split_line_runs(
    line: TextLine,
    default_color: tuple[float, float, float],
    *,
    script_profile: str = "",
) -> list[tuple[str, tuple[float, float, float], bool, bool, bool, bool, bool]]:
    """Split line.text by ColorSpan boundaries, preserving color, style, and cs flags before trimming."""
    filtered_styles = filter_spans_for_profile(line.styles, script_profile)
    text, norm_styles = normalize_text_and_spans(line.text, filtered_styles)
    n = len(text)
    if not text.strip():
        return []

    if not norm_styles:
        return [(text.strip(), default_color, False, False, False, False, False)]

    boundaries = {0, n}
    valid: list[ColorSpan] = []
    for sp in norm_styles:
        start = max(0, min(n, sp.offset))
        end = max(start, min(n, sp.offset + sp.length))
        if end > start:
            boundaries.add(start)
            boundaries.add(end)
            valid.append(sp)

    if not valid:
        return [(text.strip(), default_color, False, False, False, False, False)]

    pts = sorted(boundaries)
    runs: list[tuple[str, tuple[float, float, float], bool, bool, bool, bool, bool]] = []
    for a, b in zip(pts, pts[1:]):
        chunk = text[a:b]
        active = [sp for sp in valid if sp.offset <= a and (sp.offset + sp.length) >= b]
        rubric_sp = next((sp for sp in active if sp.kind == "rubric"), None)
        col = _parse_hex_rgb_float(rubric_sp.color) if rubric_sp is not None else default_color
        is_bold = any(sp.kind == "bold" for sp in active)
        is_italic = any(sp.kind == "italic" for sp in active)
        is_spaced = any(sp.kind == "spaced" for sp in active)
        is_superscript = any(sp.kind == "superscript" for sp in active)
        is_cs = any(sp.kind == "cs" for sp in active)
        if runs and runs[-1][1:] == (col, is_bold, is_italic, is_spaced, is_superscript, is_cs):
            runs[-1] = (runs[-1][0] + chunk, col, is_bold, is_italic, is_spaced, is_superscript, is_cs)
        else:
            runs.append((chunk, col, is_bold, is_italic, is_spaced, is_superscript, is_cs))

    # Strip leading/trailing whitespace safely without shifting ColorSpan offsets earlier
    while runs and not runs[0][0].strip():
        runs.pop(0)
    if runs:
        t0, c0, b0, i0, s0, sup0, cs0 = runs[0]
        runs[0] = (t0.lstrip(), c0, b0, i0, s0, sup0, cs0)
    while runs and not runs[-1][0].strip():
        runs.pop()
    if runs:
        tn, cn, bn, in_, sn, supn, csn = runs[-1]
        runs[-1] = (tn.rstrip(), cn, bn, in_, sn, supn, csn)
    return [(txt, col, bd, it, spc, sup, cs) for txt, col, bd, it, spc, sup, cs in runs if txt]


def _clamp_fontsize(val: float) -> float:
    return max(2.0, min(72.0, val))


def _region_base_fontsize(
    region: TextRegion,
    page_width: int,
    page_height: int,
    scale: float,
) -> tuple[float, float]:
    """Return (median_box_h_px, base_fontsize_pt) across non-empty lines in region."""
    heights: list[float] = []
    for line in sorted(region.lines, key=lambda ln: ln.reading_order):
        if not line.text.strip():
            continue
        _, y0, _, y1 = _metric_line_bbox(line, page_width, page_height)
        heights.append(max(8.0, float(y1 - y0)))
    if not heights:
        return (16.0, 10.0)
    median_h = float(statistics.median(heights))
    factor = 0.76 if region.region_type == "drop-capital" else 0.56
    return (median_h, _clamp_fontsize(median_h * factor * scale))


def _polygon_bbox(
    pts: list[tuple[int, int]],
    page_width: int,
    page_height: int,
) -> tuple[int, int, int, int] | None:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs))
    y0 = max(0, min(ys))
    x1 = min(page_width, max(xs))
    y1 = min(page_height, max(ys))
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return None
    return (x0, y0, x1, y1)


def _clean_ornament_png(
    img_path: Path,
    bbox: tuple[int, int, int, int],
    paper_rgb_u8: tuple[int, int, int],
) -> bytes | None:
    """Crop an ornament/separator region and blend aged paper background cleanly into paper_rgb_u8."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return None

    x0, y0, x1, y1 = bbox
    with Image.open(img_path) as im:
        cx0 = max(0, min(im.width, x0))
        cy0 = max(0, min(im.height, y0))
        cx1 = max(cx0, min(im.width, x1))
        cy1 = max(cy0, min(im.height, y1))
        if cx1 <= cx0 + 1 or cy1 <= cy0 + 1:
            return None
        crop = im.convert("RGB").crop((cx0, cy0, cx1, cy1))
    if crop.width <= 1 or crop.height <= 1:
        return None

    arr = np.asarray(crop, dtype=np.float32)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    sat = arr.max(axis=-1) - arr.min(axis=-1)

    bg_level = float(np.percentile(lum, 85))
    bg_thresh = max(120.0, bg_level - 18.0)
    if bg_thresh <= 122.0 and float(lum.min()) > 220.0:
        return None

    # Pixels lighter than bg_thresh with low saturation fade smoothly to paper color.
    hi = max(bg_thresh + 8.0, bg_level)
    alpha_bg = np.clip((lum - bg_thresh) / max(1.0, hi - bg_thresh), 0.0, 1.0)
    chroma_keep = np.where(sat >= 42.0, 0.0, 1.0)
    blend = alpha_bg * chroma_keep

    paper_arr = np.array(paper_rgb_u8, dtype=np.float32)[None, None, :]
    out_arr = arr * (1.0 - blend[..., None]) + paper_arr * blend[..., None]
    out_img = Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8), mode="RGB")

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue()


def _measure_text(text: str, font_obj: object | None, fontsize: float) -> float:
    import pymupdf

    if not text:
        return 0.0
    if font_obj is not None:
        return float(font_obj.text_length(text, fontsize=fontsize))  # type: ignore[attr-defined]
    return float(pymupdf.get_text_length(text, fontname="helv", fontsize=fontsize))


def _split_lozenge_segments(token: str) -> list[str]:
    if "\u25ca" not in token:
        return [token]
    return [seg for seg in re.split(r"(\u25ca)", token) if seg]


def _is_proprietary_system_font(path: Path) -> bool:
    return "/System/Library/Fonts/Supplemental/" in str(path)


def _draw_vector_lozenge(
    pdf_page: object,
    x: float,
    baseline_y: float,
    fs: float,
    sx: float,
    color: tuple[float, float, float],
) -> None:
    w = 0.44 * fs * sx
    h = 0.62 * fs
    cx = x + 0.30 * fs * sx
    cy = baseline_y - 0.33 * fs
    pts = [
        (cx, cy - 0.5 * h),
        (cx + 0.5 * w, cy),
        (cx, cy + 0.5 * h),
        (cx - 0.5 * w, cy),
    ]
    shape = pdf_page.new_shape()  # type: ignore[attr-defined]
    shape.draw_polyline(pts)
    shape.finish(color=color, width=max(0.45, fs * 0.065), closePath=True)
    shape.commit()


def _measure_token_with_spacing(
    tok: str,
    font_obj: object | None,
    fontsize: float,
    is_spaced: bool,
) -> float:
    if tok == "\u25ca":
        return 0.62 * fontsize
    if not is_spaced or tok.isspace():
        return _measure_text(tok, font_obj, fontsize)
    clusters = _split_grapheme_clusters(tok)
    if len(clusters) <= 1:
        return _measure_text(tok, font_obj, fontsize)
    extra = 0.10 * fontsize * float(len(clusters) - 1)
    return sum(_measure_text(cl, font_obj, fontsize) for cl in clusters) + extra


def export_reprint_pdf(
    project: TypolithProject,
    out_pdf: Path,
    page_ids: list[str] | None = None,
    dpi: int = 300,
    font_path: Path | None = None,
    paper: str = "white",
    include_ornaments: bool = True,
    exclude_catchwords: bool = False,
) -> dict[str, int | str | bool]:
    """Export project pages as a clean 1:1 digital reprint PDF preserving exact geometry."""
    try:
        import pikepdf  # noqa: F401
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF and pikepdf are required for Reprint PDF export. "
            "Install with `pip install 'typolith[pdf]'`."
        ) from exc

    paper_key = (paper or "white").strip().lower()
    if paper_key not in _PAPER_COLORS:
        raise ValueError(f"Unsupported paper tone: {paper!r}. Expected 'white' or 'warm'.")
    paper_rgb_f, paper_rgb_u8 = _PAPER_COLORS[paper_key]

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")
    out = Path(out_pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = 72.0 / float(max(72, dpi))

    pages = [project.get_page(pid) for pid in targets]
    all_text = "\n".join(
        unicodedata.normalize("NFC", line.text)
        for pg in pages
        for reg in pg.regions
        for line in reg.lines
        if line.text.strip()
    )

    script_profile = project.manifest.script_profile
    prefer_primary_clusters = not is_church_slavonic_profile(script_profile)
    font_paths = find_unicode_fonts(
        preferred=font_path,
        script_profile=script_profile,
    )
    open_fonts = [fp for fp in font_paths if not _is_proprietary_system_font(fp)]
    if open_fonts:
        font_paths = open_fonts
    cmaps = [_load_font_cmap(fp) for fp in font_paths]
    slavonic_slot_idx = next((i for i, fp in enumerate(font_paths) if _is_slavonic_font(fp)), None)
    use_vector_lozenge = "\u25ca" in all_text and not any(
        0x25CA in cm for fp, cm in zip(font_paths, cmaps) if not _is_proprietary_system_font(fp)
    )
    use_italic_bundle = bool(
        font_paths
        and font_paths[0].name == _BUNDLED_NOTO_SERIF_TTF.name
        and _BUNDLED_NOTO_SERIF_ITALIC_TTF.is_file()
    )
    italic_cmap = _load_font_cmap(_BUNDLED_NOTO_SERIF_ITALIC_TTF) if use_italic_bundle else set()
    routed_chunks: list[list[str]] = [[] for _ in font_paths]
    italic_chunks: list[str] = []
    if font_paths:
        for pg in pages:
            for reg in pg.regions:
                for line in reg.lines:
                    if not line.text.strip():
                        continue
                    for r_txt, _rc, _bd, is_it, _spc, _sup, is_cs in _split_line_runs(
                        line,
                        _DEFAULT_INK_RGB,
                        script_profile=script_profile,
                    ):
                        for tok in _TOKEN_WS_RE.findall(r_txt):
                            if not tok or tok.isspace():
                                continue
                            pieces = _split_lozenge_segments(tok) if use_vector_lozenge else [tok]
                            for piece in pieces:
                                if use_vector_lozenge and piece == "\u25ca":
                                    continue
                                for sub_tok, idx in _route_styled_token(
                                    piece,
                                    font_paths,
                                    cmaps,
                                    prefer_primary_clusters=prefer_primary_clusters,
                                    is_cs=is_cs,
                                    slavonic_slot_idx=slavonic_slot_idx,
                                ):
                                    if is_it and use_italic_bundle and idx == 0 and _font_covers_token(sub_tok, italic_cmap):
                                        italic_chunks.append(sub_tok)
                                    else:
                                        routed_chunks[idx].append(sub_tok)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        slot_fonts: dict[int, tuple[str, Path, pymupdf.Font]] = {}
        for idx, fp in enumerate(font_paths):
            if idx > 0 and not routed_chunks[idx]:
                continue
            subset_txt = " ".join(routed_chunks[idx]) or (all_text or " ")
            sub_p = subset_font_for_text(
                fp,
                subset_txt,
                tmp_dir / f"subset_{idx}_{fp.name}",
            )
            slot_fonts[idx] = (
                f"F{len(slot_fonts)}",
                sub_p,
                pymupdf.Font(fontfile=str(sub_p)),
            )
        slot_italic: tuple[str, Path, pymupdf.Font] | None = None
        if italic_chunks and use_italic_bundle:
            sub_it_p = subset_font_for_text(
                _BUNDLED_NOTO_SERIF_ITALIC_TTF,
                " ".join(italic_chunks),
                tmp_dir / f"subset_it_{_BUNDLED_NOTO_SERIF_ITALIC_TTF.name}",
            )
            slot_italic = ("FI", sub_it_p, pymupdf.Font(fontfile=str(sub_it_p)))

        doc = pymupdf.open()
        page_segments: list[list[str]] = []
        exported_lines = 0
        exported_runs = 0
        exported_ornaments = 0
        parallel_pages = 0

        from ._complex_layout import extract_parallel_layout, is_catchword_region

        for pg in pages:
            pdf_w = max(72.0, float(pg.width) * scale)
            pdf_h = max(72.0, float(pg.height) * scale)
            pdf_page = doc.new_page(width=pdf_w, height=pdf_h)

            if paper_key != "white":
                pdf_page.draw_rect(
                    pymupdf.Rect(0, 0, pdf_w, pdf_h),
                    color=None,
                    fill=paper_rgb_f,
                    width=0,
                )

            parallel_info = extract_parallel_layout(pg)
            if parallel_info is not None:
                bounds = parallel_info.get("column_bounds") or []
                rows = parallel_info.get("aligned_rows") or []
                if len(bounds) >= 2 and rows:
                    y_top = min(float(r["y_top"]) for r in rows) * scale
                    y_bot = max(float(r["y_bottom"]) for r in rows) * scale
                    if y_bot > y_top:
                        for c_idx in range(len(bounds) - 1):
                            gutter_x = 0.5 * (float(bounds[c_idx][1]) + float(bounds[c_idx + 1][0])) * scale
                            pdf_page.draw_line(
                                pymupdf.Point(gutter_x, y_top),
                                pymupdf.Point(gutter_x, y_bot),
                                color=(0.68, 0.65, 0.60),
                                width=0.5,
                            )
                        parallel_pages += 1

            for f_name, f_path, _f_obj in slot_fonts.values():
                pdf_page.insert_font(fontname=f_name, fontfile=str(f_path))
            if slot_italic is not None:
                pdf_page.insert_font(fontname=slot_italic[0], fontfile=str(slot_italic[1]))

            img_path = project.page_image_path(pg.id)
            if include_ornaments:
                for reg in pg.regions:
                    if reg.region_type not in {"ornament", "separator"}:
                        continue
                    if any(ln.text.strip() for ln in reg.lines):
                        continue
                    bbox = _polygon_bbox(reg.polygon, pg.width, pg.height)
                    if bbox is None:
                        continue
                    bx0, by0, bx1, by1 = bbox
                    if reg.region_type == "separator":
                        if (bx1 - bx0) >= (by1 - by0):
                            mid_y = 0.5 * (by0 + by1) * scale
                            p1 = pymupdf.Point(bx0 * scale, mid_y)
                            p2 = pymupdf.Point(bx1 * scale, mid_y)
                        else:
                            mid_x = 0.5 * (bx0 + bx1) * scale
                            p1 = pymupdf.Point(mid_x, by0 * scale)
                            p2 = pymupdf.Point(mid_x, by1 * scale)
                        pdf_page.draw_line(p1, p2, color=_DEFAULT_INK_RGB, width=0.7)
                        exported_ornaments += 1
                        continue
                    if not img_path.is_file():
                        continue
                    png_bytes = _clean_ornament_png(img_path, bbox, paper_rgb_u8)
                    if png_bytes is None:
                        continue
                    rect = pymupdf.Rect(bx0 * scale, by0 * scale, bx1 * scale, by1 * scale)
                    pdf_page.insert_image(rect, stream=png_bytes)
                    exported_ornaments += 1

            body_heights: list[float] = []
            for reg in pg.regions:
                if reg.region_type in {"heading", "drop-capital", "footnote", "marginalia"}:
                    continue
                for ln in reg.lines:
                    if not ln.text.strip():
                        continue
                    _, my0, _, my1 = _metric_line_bbox(ln, pg.width, pg.height)
                    body_heights.append(max(8.0, float(my1 - my0)))
            if len(body_heights) < 3:
                body_heights = [
                    max(8.0, float(_metric_line_bbox(ln, pg.width, pg.height)[3] - _metric_line_bbox(ln, pg.width, pg.height)[1]))
                    for reg in pg.regions
                    if reg.region_type not in {"heading", "drop-capital"}
                    for ln in reg.lines
                    if ln.text.strip()
                ]
            page_body_h = float(statistics.median(body_heights)) if body_heights else None
            page_body_fs = _clamp_fontsize(page_body_h * 0.56 * scale) if page_body_h is not None else None

            prepared_lines: list[dict[str, object]] = []
            for reg in sorted(pg.regions, key=lambda r: r.reading_order):
                if exclude_catchwords and is_catchword_region(reg):
                    continue
                sorted_lines = sorted(reg.lines, key=lambda ln: ln.reading_order)
                non_empty_indices = [idx for idx, ln in enumerate(sorted_lines) if ln.text.strip()]
                if not non_empty_indices:
                    continue
                last_non_empty_idx = non_empty_indices[-1]
                median_h, region_fs = _region_base_fontsize(reg, pg.width, pg.height, scale)
                factor = 0.76 if reg.region_type == "drop-capital" else 0.56
                is_flexible = reg.region_type in {"heading", "drop-capital"}
                if not is_flexible and page_body_fs is not None and page_body_h is not None:
                    if reg.region_type in {"footnote", "marginalia"}:
                        min_fs, max_fs = max(2.0, 0.72 * page_body_fs), min(72.0, 1.05 * page_body_fs)
                        min_h, max_h = 0.72 * page_body_h, 1.05 * page_body_h
                    else:
                        min_fs, max_fs = max(2.0, 0.82 * page_body_fs), min(72.0, 1.18 * page_body_fs)
                        min_h, max_h = 0.82 * page_body_h, 1.18 * page_body_h
                    region_fs = max(min_fs, min(max_fs, region_fs))
                    median_h = max(min_h, min(max_h, median_h))
                default_color = _DEFAULT_RUBRIC_RGB if reg.region_type == "drop-capital" else _DEFAULT_INK_RGB

                for idx, line in enumerate(sorted_lines):
                    if not line.text.strip():
                        continue
                    runs = _split_line_runs(line, default_color, script_profile=script_profile)
                    if not runs:
                        continue

                    x0, y0, x1, y1 = _line_bbox(line, pg.width, pg.height)
                    _, my0, _, my1 = _metric_line_bbox(line, pg.width, pg.height)
                    box_h = max(8.0, float(my1 - my0))
                    if is_flexible:
                        fs = _clamp_fontsize(box_h * factor * scale)
                    elif median_h * 0.75 <= box_h <= median_h * 1.35:
                        fs = region_fs
                    else:
                        clamped_h = max(median_h * 0.88, min(median_h * 1.14, box_h))
                        fs = _clamp_fontsize(clamped_h * factor * scale)
                        if page_body_fs is not None:
                            fs = max(min_fs, min(max_fs, fs))

                    base_y = _baseline_y(line, y0, y1)
                    target_w = max(8.0, float(x1 - x0) * scale)

                    tokenized_runs: list[
                        tuple[str, tuple[float, float, float], bool, bool, bool, bool, list[tuple[str, int, bool]]]
                    ] = []
                    primary_fobj = slot_fonts[0][2] if slot_fonts else None
                    natural_w = 0.0
                    for run_txt, run_color, is_bold, is_italic, is_spaced, is_superscript, is_cs in runs:
                        run_fs = max(1.8, fs * 0.72) if is_superscript else fs
                        tok_list: list[tuple[str, int, bool]] = []
                        for tok in _TOKEN_WS_RE.findall(run_txt):
                            if tok.isspace() or not slot_fonts:
                                pieces = _split_lozenge_segments(tok) if (use_vector_lozenge and not tok.isspace()) else [tok]
                                for piece in pieces:
                                    if use_vector_lozenge and piece == "\u25ca":
                                        natural_w += _measure_token_with_spacing(piece, None, run_fs, False)
                                        tok_list.append((piece, -1, False))
                                    else:
                                        natural_w += _measure_token_with_spacing(piece, primary_fobj, run_fs, is_spaced)
                                        tok_list.append((piece, 0, False))
                            else:
                                pieces = _split_lozenge_segments(tok) if use_vector_lozenge else [tok]
                                for piece in pieces:
                                    if use_vector_lozenge and piece == "\u25ca":
                                        natural_w += _measure_token_with_spacing(piece, None, run_fs, False)
                                        tok_list.append((piece, -1, False))
                                        continue
                                    for sub_tok, chosen in _route_styled_token(
                                        piece,
                                        font_paths,
                                        cmaps,
                                        prefer_primary_clusters=prefer_primary_clusters,
                                        is_cs=is_cs,
                                        slavonic_slot_idx=slavonic_slot_idx,
                                    ):
                                        slot_idx = chosen if chosen in slot_fonts else 0
                                        use_it = bool(
                                            is_italic
                                            and slot_italic is not None
                                            and slot_idx == 0
                                            and _font_covers_token(sub_tok, italic_cmap)
                                        )
                                        fobj = slot_italic[2] if use_it and slot_italic is not None else slot_fonts[slot_idx][2]
                                        s_fs = run_fs * _slot_fs_scale(font_paths, slot_idx, prefer_primary_clusters)
                                        natural_w += _measure_token_with_spacing(sub_tok, fobj, s_fs, is_spaced)
                                        tok_list.append((sub_tok, slot_idx, use_it))
                        tokenized_runs.append(
                            (run_txt, run_color, is_bold, is_italic, is_spaced, is_superscript, tok_list)
                        )

                    sx = 1.0
                    active_fs = fs
                    extra_gap = 0.0
                    if natural_w > target_w * 1.02 and natural_w > 0.0:
                        ratio = target_w / natural_w
                        if ratio >= 0.70:
                            sx = ratio
                        else:
                            min_readable_fs = max(2.0, fs * 0.72)
                            active_fs = max(min_readable_fs, fs * (ratio / 0.70))
                            new_w = 0.0
                            for _rt, _rc, _bd, _it, is_spc, is_sup, tok_list in tokenized_runs:
                                run_active_fs = max(1.8, active_fs * 0.72) if is_sup else active_fs
                                for tok, slot_idx, use_it in tok_list:
                                    if slot_idx == -1:
                                        new_w += _measure_token_with_spacing(tok, None, run_active_fs, False)
                                        continue
                                    fobj = (
                                        slot_italic[2]
                                        if use_it and slot_italic is not None
                                        else (slot_fonts[slot_idx][2] if slot_fonts else None)
                                    )
                                    s_fs = run_active_fs * _slot_fs_scale(
                                        font_paths, slot_idx, prefer_primary_clusters
                                    )
                                    new_w += _measure_token_with_spacing(tok, fobj, s_fs, is_spc)
                            raw_sx = target_w / max(1.0, new_w)
                            if raw_sx < 0.60:
                                active_fs = max(1.8, active_fs * (raw_sx / 0.65))
                                sx = 0.65
                            else:
                                sx = min(1.0, raw_sx)
                    elif (
                        reg.region_type in {"paragraph", "footnote", "marginalia"}
                        and idx < last_non_empty_idx
                        and (0.84 * target_w) <= natural_w < target_w
                    ):
                        gap_tokens = [
                            tok
                            for _rt, _rc, _bd, _it, _spc, _sup, tok_list in tokenized_runs
                            for tok, _si, _ui in tok_list
                            if tok.isspace()
                        ]
                        if len(gap_tokens) >= 2:
                            extra_gap = min(active_fs * 0.35, (target_w - natural_w) / float(len(gap_tokens)))

                    prepared_lines.append(
                        {
                            "x0": x0,
                            "x1": x1,
                            "base_y": base_y,
                            "fs": fs,
                            "active_fs": active_fs,
                            "sx": sx,
                            "extra_gap": extra_gap,
                            "target_w": target_w,
                            "natural_w_per_pt": natural_w / max(1e-6, fs),
                            "tokenized_runs": tokenized_runs,
                        }
                    )

            # Per-column vertical collision guard before drawing text
            y_order = sorted(range(len(prepared_lines)), key=lambda i: (float(prepared_lines[i]["base_y"]), float(prepared_lines[i]["x0"])))
            for pos, i in enumerate(y_order):
                rec_i = prepared_lines[i]
                xi0, xi1 = float(rec_i["x0"]), float(rec_i["x1"])
                wi = max(1.0, xi1 - xi0)
                by_i = float(rec_i["base_y"])
                for prev_pos in range(pos - 1, -1, -1):
                    j = y_order[prev_pos]
                    rec_j = prepared_lines[j]
                    by_j = float(rec_j["base_y"])
                    dy_px = by_i - by_j
                    if dy_px <= 0.5:
                        continue
                    xj0, xj1 = float(rec_j["x0"]), float(rec_j["x1"])
                    ov_x = min(xi1, xj1) - max(xi0, xj0)
                    if ov_x <= 0.25 * min(wi, max(1.0, xj1 - xj0)):
                        continue
                    dy_pt = dy_px * scale
                    fs_i = float(rec_i["active_fs"])
                    fs_j = float(rec_j["active_fs"])
                    if dy_pt < max(fs_i, fs_j) * 1.05:
                        cap_fs = max(1.8, dy_pt / 1.12)
                        if fs_i > cap_fs:
                            rec_i["active_fs"] = cap_fs
                        if fs_j > cap_fs * 1.15:
                            rec_j["active_fs"] = max(1.8, min(fs_j, cap_fs * 1.02))
                    break

            for rec in prepared_lines:
                fs_orig = float(rec["fs"])
                act_fs = float(rec["active_fs"])
                if act_fs < fs_orig - 1e-4:
                    eff_w = float(rec["natural_w_per_pt"]) * act_fs
                    tw = float(rec["target_w"])
                    rec["extra_gap"] = 0.0
                    if eff_w > tw * 1.01 and eff_w > 0.0:
                        raw_sx = tw / max(1.0, eff_w)
                        if raw_sx < 0.60:
                            rec["active_fs"] = max(1.8, act_fs * (raw_sx / 0.65))
                            rec["sx"] = 0.65
                        else:
                            rec["sx"] = min(1.0, raw_sx)
                    else:
                        rec["sx"] = 1.0

            segments_for_page: list[str] = []
            for rec in prepared_lines:
                active_fs = float(rec["active_fs"])
                sx = float(rec["sx"])
                extra_gap = float(rec["extra_gap"])
                pdf_y = max(active_fs, float(rec["base_y"]) * scale)
                cursor_x = float(rec["x0"]) * scale
                tokenized_runs = rec["tokenized_runs"]  # type: ignore[assignment]
                exported_lines += 1
                for _run_txt, run_color, is_bold, is_italic, is_spaced, is_superscript, tok_list in tokenized_runs:
                    draw_fs = max(1.8, active_fs * 0.72) if is_superscript else active_fs
                    draw_y = (pdf_y - 0.30 * active_fs) if is_superscript else pdf_y
                    for tok, slot_idx, use_it in tok_list:
                        if slot_idx == -1 and tok == "\u25ca":
                            anchor_font = slot_fonts[0][0] if slot_fonts else "helv"
                            pdf_page.insert_text(
                                pymupdf.Point(cursor_x, draw_y),
                                ".",
                                fontname=anchor_font,
                                fontsize=draw_fs,
                                render_mode=3,
                            )
                            _draw_vector_lozenge(pdf_page, cursor_x, draw_y, draw_fs, sx, run_color)
                            segments_for_page.append("\u25ca")
                            exported_runs += 1
                            cursor_x += _measure_token_with_spacing(tok, None, draw_fs, False) * sx
                            continue
                        fobj = (
                            slot_italic[2]
                            if use_it and slot_italic is not None
                            else (slot_fonts[slot_idx][2] if slot_fonts else None)
                        )
                        tok_fs = draw_fs * _slot_fs_scale(font_paths, slot_idx, prefer_primary_clusters)
                        tok_w = _measure_token_with_spacing(tok, fobj, tok_fs, is_spaced) * sx
                        if tok.isspace():
                            cursor_x += tok_w + extra_gap
                            continue
                        if use_it and slot_italic is not None:
                            font_name = slot_italic[0]
                            draw_arg = tok
                        elif slot_fonts:
                            font_name = slot_fonts[slot_idx][0]
                            draw_arg = tok
                        else:
                            font_name = "helv"
                            draw_arg = "."
                        shear = -0.20 if (is_italic and not use_it) else 0.0
                        need_morph = sx < 0.999 or shear != 0.0
                        insert_kwargs: dict[str, object] = {}
                        if is_bold:
                            # PyMuPDF border_width is a fraction of fontsize, not points
                            insert_kwargs["border_width"] = 0.032
                            insert_kwargs["fill"] = run_color
                        tok_clusters = _split_grapheme_clusters(tok) if (is_spaced and slot_fonts) else []
                        if is_spaced and len(tok_clusters) > 1 and slot_fonts:
                            char_x = cursor_x
                            for ch_idx, ch in enumerate(tok_clusters):
                                ch_morph = (
                                    (
                                        pymupdf.Point(char_x, draw_y),
                                        pymupdf.Matrix(sx, 0.0, shear, 1.0, 0.0, 0.0),
                                    )
                                    if need_morph
                                    else None
                                )
                                pdf_page.insert_text(
                                    pymupdf.Point(char_x, draw_y),
                                    ch,
                                    fontname=font_name,
                                    fontsize=tok_fs,
                                    color=run_color,
                                    render_mode=2 if is_bold else 0,
                                    morph=ch_morph,
                                    **insert_kwargs,
                                )
                                segments_for_page.append(ch)
                                exported_runs += 1
                                char_x += _measure_text(ch, fobj, tok_fs) * sx + (
                                    0.10 * tok_fs * sx if ch_idx + 1 < len(tok_clusters) else 0.0
                                )
                        else:
                            morph = (
                                (
                                    pymupdf.Point(cursor_x, draw_y),
                                    pymupdf.Matrix(sx, 0.0, shear, 1.0, 0.0, 0.0),
                                )
                                if need_morph
                                else None
                            )
                            pdf_page.insert_text(
                                pymupdf.Point(cursor_x, draw_y),
                                draw_arg,
                                fontname=font_name,
                                fontsize=tok_fs,
                                color=run_color,
                                render_mode=2 if is_bold else 0,
                                morph=morph,
                                **insert_kwargs,
                            )
                            segments_for_page.append(tok)
                            exported_runs += 1
                        cursor_x += tok_w

            page_segments.append(segments_for_page)

        raw_pdf = tmp_dir / "raw_reprint.pdf"
        doc.save(raw_pdf)
        doc.close()
        _inject_actualtext(raw_pdf, page_segments, out)

    return {
        "pages": len(pages),
        "lines": exported_lines,
        "runs": exported_runs,
        "ornaments": exported_ornaments,
        "parallel_pages": parallel_pages,
        "paper": paper_key,
        "subsetted_font": bool(slot_fonts),
        "fonts_embedded": len(slot_fonts) + (1 if slot_italic is not None else 0),
        "out_path": str(out),
    }
