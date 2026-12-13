"""Core Document IR Pydantic models."""

from __future__ import annotations

import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Point = tuple[int, int]
LineStatus = Literal["ok", "low_conf", "disagree", "verified"]
PageStatus = Literal["new", "segmented", "ocr", "verified"]
HypothesisSource = Literal["active", "optical", "optical_alt", "vlm", "manual"]
LexicalEditSource = Literal["lexicon", "doc_prior", "lm"]
ReviewSpanSeverity = Literal["letter", "minor"]
ReviewStrictness = Literal["strict", "standard", "fast"]
RegionType = Literal[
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
    "other",
]
SpanKind = Literal["rubric", "bold", "italic", "cs", "spaced", "greek", "latin", "superscript"]
EditOrigin = Literal["user", "live", "canon", "lexicon", "quick", "ocr"]


class ColorSpan(BaseModel):
    """Inline formatting or rubrication span within a single TextLine."""

    offset: int = Field(ge=0)
    length: int = Field(gt=0)
    color: str = "#B22222"
    kind: SpanKind = "rubric"


class Hypothesis(BaseModel):
    """Recognized or edited text candidate for a line."""

    source: HypothesisSource
    text: str
    conf: float | None = Field(default=None, ge=0.0, le=1.0)
    model_id: str | None = None

    @field_validator("text")
    @classmethod
    def _nfc_text(cls, value: str) -> str:
        return unicodedata.normalize("NFC", value)


class LexicalEdit(BaseModel):
    """Visually grounded lexical checker edit recorded cleanly for review or revert."""

    offset: int = Field(ge=0)
    length: int = Field(gt=0)
    original: str
    replacement: str
    source: LexicalEditSource = "lexicon"
    visual_delta: float = 0.0
    score_gain: float = 0.0


class ReviewSpan(BaseModel):
    """Word-level uncertain or disputed span flagged for proofreading."""

    offset: int = Field(ge=0)
    length: int = Field(gt=0)
    severity: ReviewSpanSeverity = "letter"
    risk: float = Field(default=0.0, ge=0.0)
    stratum: Literal["A", "B"] = "A"
    candidates: list[str] = Field(default_factory=list)

    @field_validator("candidates")
    @classmethod
    def _clean_candidates(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in value:
            norm = unicodedata.normalize("NFC", item or "").strip()
            if not norm or norm in seen:
                continue
            seen.add(norm)
            out.append(norm)
            if len(out) >= 4:
                break
        return out


class TextLine(BaseModel):
    """Single physical line with geometry, active text, hypotheses, and inline styles."""

    id: str
    reading_order: int = 0
    baseline: list[Point] = Field(default_factory=list)
    polygon: list[Point] = Field(default_factory=list)
    raw_polygon: list[Point] | None = None
    text: str = ""
    conf: float | None = Field(default=None, ge=0.0, le=1.0)
    status: LineStatus = "ok"
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    styles: list[ColorSpan] = Field(default_factory=list)
    lexical_edits: list[LexicalEdit] = Field(default_factory=list)
    review_spans: list[ReviewSpan] = Field(default_factory=list)
    char_positions: list[float] | None = None
    baseline_ocr: str | None = None
    last_edit_origin: EditOrigin | None = None

    @field_validator("text")
    @classmethod
    def _nfc_text(cls, value: str) -> str:
        return unicodedata.normalize("NFC", value)

    @field_validator("baseline_ocr")
    @classmethod
    def _nfc_baseline_ocr(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return unicodedata.normalize("NFC", value)


class TextRegion(BaseModel):
    """Logical layout region on a page."""

    id: str
    reading_order: int = 0
    region_type: RegionType = "paragraph"
    polygon: list[Point] = Field(default_factory=list)
    lines: list[TextLine] = Field(default_factory=list)


class Page(BaseModel):
    """Complete page IR mapped 1:1 with a PAGE XML 2019-07-15 file."""

    id: str
    index: int = 0
    image_filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    regions: list[TextRegion] = Field(default_factory=list)
    status: PageStatus = "new"


class ProjectManifest(BaseModel):
    """Serializable manifest stored in project.typolith.json."""

    version: str = "1"
    name: str
    script_profile: str = "cu-synodal"
    raise_top_px: int = Field(default=52, ge=0)
    auto_raise_top: bool = True
    eynollah_models_dir: str | None = None
    pages: list[str] = Field(default_factory=list)
