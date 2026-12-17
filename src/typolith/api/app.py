"""FastAPI application serving Typolith project API, page images, line crops, and static UI."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Literal

import httpx
from PIL import Image
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from typolith import __version__
from typolith.api.batch_jobs import BatchJobManager, resolve_batch_targets
from typolith.api.geometry_jobs import GeometryJobManager
from typolith.api.missed_text_service import (
    apply_missed_text_decision,
    get_project_completeness,
    render_missed_text_crop_png,
    scan_project_missed_text,
)
from typolith.api.updater import UpdateManager
from typolith.engines import export_onnx as export_onnx_engine
from typolith.engines.base import OpenAIVLMConfig
from typolith.engines.field_gate import scan_project_field_gate
from typolith.engines.layout import available_layout_backends
from typolith.engines.layout_onnx import discover_layout_models
from typolith.engines.optical import OnnxModelMeta, available_optical_backends
from typolith.engines.preprocess import DEFAULT_RESTORE_MODE, RestoreMode
from typolith.engines.quantize import detect_hardware_profile
from typolith.engines.registry import ModelInstaller, load_model_registry, refresh_model_registry
from typolith.engines.restore_onnx import resolve_default_restore_model_path
from typolith.engines.router import is_companion_optical_artifact
from typolith.engines.style_onnx import resolve_default_style_model_path
from typolith.eval import compare_models_ab, evaluate_against_reference, evaluate_verified_lines
from typolith.exporters import (
    build_page_preview,
    discover_export_plugins,
    export_project,
    get_export_plugin,
)
from typolith.ir.models import ColorSpan, LineStatus, PageStatus, Point, ReviewSpan, TextRegion
from typolith.proofread import (
    analyze_word_clusters,
    apply_book_lexicon,
    apply_word_cluster_batch,
    apply_word_cluster_fix,
    audit_dictionary_order,
    audit_dictionary_quality,
    build_book_vocabulary,
    build_dehyphenated_page,
    build_quick_review_queue,
    collate_witnesses,
    confirm_word_cluster,
    delete_book_char_lm,
    delete_book_optical_adapter,
    detect_page_styles,
    export_collation_html,
    export_collation_tei_app,
    extract_book_tables,
    extract_page_tables,
    extract_witness_from_project,
    extract_witness_from_text,
    get_book_adapter_status,
    get_book_lm_status,
    learn_book_lexicon,
    link_book_notes,
    link_page_notes,
    load_dictionary_overrides,
    parse_project_dictionary,
    resolve_quick_review_item,
    run_book_self_adaptation,
    set_book_adapter_enabled,
    set_book_lm_enabled,
    train_book_char_lm,
    train_book_optical_adapter,
    update_dictionary_overrides,
)
from typolith.proofread.canonical_check import (
    apply_canonical_ocr_fixes,
    check_book_against_canonical,
    export_canonical_apparatus,
)
from typolith.proofread.collab import merge_quire_into_project, split_project_into_quires
from typolith.proofread.clusters import apply_disputed_card_fix, build_disputed_proofread_cards
from typolith.proofread.domain_profile import lint_project_orthography, load_domain_profile
from typolith.proofread.factory import (
    audit_project_quality,
    build_book_quality_passport,
    render_quality_audit_html,
)
from typolith.proofread.edit_journal import list_journal_ops
from typolith.proofread.flywheel import export_hard_corrections_dataset
from typolith.proofread.live_book import (
    apply_live_book_recalc,
    attach_typography_profile,
    clear_typography_profile,
    export_typography_profile,
    find_book_anomalies,
    get_live_intelligence_status,
    load_attached_typography_profile,
    preview_live_book_recalc,
    rollback_live_book_recalc,
)
from typolith.proofread.live_book_safety import record_keep_as_is
from typolith.proofread.book_intel_wave2 import (
    BookIntelJobManager,
    bayesian_profile_transfer,
    build_pairwise_examples_from_state,
    evaluate_reranker_group_cv,
)
from typolith.proofread.book_state import (
    BookState,
    select_active_review_lines,
    single_pass_m7_rerank,
)
from typolith.storage.packs import (
    PackError,
    export_installed_model_as_pack,
    install_pack,
    list_installed_packs,
    uninstall_pack,
)
from typolith.storage.project import TypolithProject, parse_page_range

MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_ZIP_ENTRIES = 64
MAX_ZIP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$")
_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


class ProjectUpdateRequest(BaseModel):
    name: str | None = None
    script_profile: str | None = None
    raise_top_px: int | None = None
    auto_raise_top: bool | None = None
    eynollah_models_dir: str | None = None


class LineUpdateRequest(BaseModel):
    text: str | None = None
    status: LineStatus | None = None
    styles: list[ColorSpan] | None = None
    review_spans: list[ReviewSpan] | None = None


class RevertLexicalEditRequest(BaseModel):
    edit_index: int | None = None


class GeometryUpdateRequest(BaseModel):
    polygon: list[Point] | None = None
    baseline: list[Point] | None = None
    raise_top_delta: int | None = None


class AddLineRequest(BaseModel):
    polygon: list[Point]
    baseline: list[Point] | None = None
    text: str = ""
    region_id: str | None = None


class SplitLineRequest(BaseModel):
    axis: Literal["horizontal", "vertical"] = "horizontal"
    split_pos: int | None = None


class MergeLineRequest(BaseModel):
    target_line_id: str | None = None


class ReorderLineRequest(BaseModel):
    direction: Literal["up", "down"]


EditableRegionType = Literal[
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
]


class RegionTypeUpdateRequest(BaseModel):
    region_type: EditableRegionType


class RegionUpdateRequest(BaseModel):
    polygon: list[tuple[int, int]] | None = None
    region_type: EditableRegionType | None = None


class ReorderRegionsRequest(BaseModel):
    region_order: list[str] = Field(min_length=1)


class LayoutPatchRegionUpdate(BaseModel):
    region_id: str
    polygon: list[tuple[int, int]] | None = None
    region_type: EditableRegionType | None = None


class LayoutPatchLineUpdate(BaseModel):
    line_id: str
    polygon: list[tuple[int, int]] | None = None
    baseline: list[tuple[int, int]] | None = None
    region_id: str | None = None


class LayoutPatchRequest(BaseModel):
    region_updates: list[LayoutPatchRegionUpdate] | None = None
    line_updates: list[LayoutPatchLineUpdate] | None = None
    region_order: list[str] | None = None
    line_order: list[str] | None = None


class VerifyAllRequest(BaseModel):
    include_flagged: bool = False


class ReplaceRequest(BaseModel):
    find: str
    replace: str = ""
    regex: bool = False
    case_sensitive: bool = True
    scope: Literal["page", "project"] = "project"
    page_id: str | None = None
    include_verified: bool = False
    dry_run: bool = True


class ImportRequest(BaseModel):
    source_path: str
    dpi: int = 300
    split_spreads: bool = False
    reading_direction: Literal["ltr", "rtl"] = "ltr"


class ImportIIIFRequest(BaseModel):
    source: str
    page_range: str | None = None
    max_pages: int | None = Field(default=None, ge=1)
    max_width: int | None = Field(default=None, ge=1)
    split_spreads: bool = False
    reading_direction: Literal["ltr", "rtl"] = "ltr"


class SplitSpreadsRequest(BaseModel):
    page_ids: list[str] | None = None
    dry_run: bool = False
    force: bool = False
    split_x: int | None = Field(default=None, ge=1)
    min_aspect: float = Field(default=1.25, ge=1.0, le=5.0)
    reading_direction: Literal["ltr", "rtl"] = "ltr"
    overlap_px: int = Field(default=0, ge=0, le=200)
    overwrite_verified: bool = False


class DeletePagesRequest(BaseModel):
    page_ids: list[str] = Field(min_length=1)


class SegmentRequest(BaseModel):
    backend: str = "auto"
    raise_top_px: int | None = None
    auto_raise_top: bool | None = None
    overwrite_verified: bool = False
    preserve_proofread: bool = False
    layout_model_path: str | None = None
    device: str = "auto"


class RecognizeRequest(BaseModel):
    model_path: str
    backend: str = "auto"
    device: str = "auto"
    low_conf_threshold: float = 0.85
    detect_rubric: bool = True
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto"
    normalize_dark: bool = False
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    secondary_model_path: str | None = None
    secondary_backend: str = "auto"
    auto_verify_agree: bool = False
    auto_verify_min_conf: float = 0.90
    detect_styles: bool = False
    use_book_grammar: bool = True
    auto_route_scripts: bool = False
    script_models: dict[str, str] | None = None
    route_min_conf: float = 0.65
    two_pass: bool = False
    review_strictness: Literal["strict", "standard", "fast"] | None = None
    recognition_mode: Literal["auto", "fast", "quality"] = "auto"


class BatchJobResumeRequest(BaseModel):
    retry_failed: bool = True


class DisputedCardOccurrenceRef(BaseModel):
    page_id: str
    line_id: str


class DisputedCardApplyRequest(BaseModel):
    target_word: str
    replacement: str
    occurrences: list[DisputedCardOccurrenceRef] | None = None
    mark_verified: bool = True
    include_verified: bool = False


class RecognizeTwoPassRequest(BaseModel):
    page_ids: list[str] | None = None
    model_path: str | None = None
    backend: str = "auto"
    device: str = "auto"
    low_conf_threshold: float = 0.85
    detect_rubric: bool = True
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto"
    normalize_dark: bool = False
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    use_book_lm: bool = True
    review_strictness: Literal["strict", "standard", "fast"] | None = None
    recognition_mode: Literal["auto", "fast", "quality"] = "auto"


class ExportCorrectionsDatasetRequest(BaseModel):
    only_changed: bool = True
    include_images: bool = True
    anonymize_ids: bool = True
    dry_run: bool = False


class RecommendPackRequest(BaseModel):
    page_ids: list[str] | None = None
    max_pages: int = Field(default=5, ge=1, le=20)
    max_sample_lines: int = Field(default=24, ge=1, le=120)
    power_mode: Literal["quiet", "normal", "max"] = "normal"


class EnhancePageRequest(BaseModel):
    mode: Literal["auto", "light", "deep", "off"]
    power_mode: Literal["quiet", "normal", "max"] = "normal"


class RectifyGeometryRequest(BaseModel):
    mode: Literal["auto", "force"] = "auto"
    deskew: bool = True
    dewarp: bool = True
    perspective: bool = True
    cleanup_shadows: bool = False
    suppress_bleedthrough: bool = False
    manual_quad: list[list[float]] | None = None


class RectifyBookGeometryRequest(BaseModel):
    page_ids: list[str] | None = None
    mode: Literal["auto", "force"] = "auto"
    deskew: bool = True
    dewarp: bool = True
    perspective: bool = True
    cleanup_shadows: bool = False
    suppress_bleedthrough: bool = False


class PromoteTableRequest(BaseModel):
    line_ids: list[str] = Field(min_length=2)


class VerifyRequest(BaseModel):
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    api_key: str | None = None
    conf_threshold: float = 0.85
    force_all: bool = False


class VerifyHardSpansRequest(BaseModel):
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    api_key: str | None = None
    page_ids: list[str] | None = None
    max_fraction: float = 0.01
    max_items: int = 64
    min_risk: float = 0.25
    batch_size: int = 16
    apply_changes: bool = True


class MissedTextScanRequest(BaseModel):
    page_id: str | None = None
    force: bool = True
    is_dictionary: bool | None = None


class FieldGateScanRequest(BaseModel):
    page_id: str | None = None
    blur_threshold: float = 45.0
    near_dup_hamming: int = 4
    max_side: int = 1024


class DictionaryOverrideRequest(BaseModel):
    action: str | None = None
    page_id: str | None = None
    line_id: str | None = None
    settings: dict[str, Any] | None = None


class MissedTextActionRequest(BaseModel):
    card_id: str | None = None
    card: dict[str, Any] | None = None
    action: Literal["add_line", "expand", "graphics", "exclude", "unclear"]
    apply_to_group: bool = False
    run_ocr: bool = False
    model_path: str | None = None
    device: str = "auto"
    power_mode: Literal["quiet", "normal", "max"] = "normal"


class ExportRequest(BaseModel):
    format: str
    out_path: str | None = None
    page_ids: list[str] | None = None
    dpi: int = 300
    only_verified: bool = True
    paper: Literal["white", "warm"] = "white"
    include_ornaments: bool = True
    dehyphenate: bool = False


class PackExportRequest(BaseModel):
    model_id_or_path: str
    pack_id: str | None = None
    scope: Literal["shared", "project"] | None = None
    version: str = "1.0.0"
    title: str | None = None
    description: str = ""


class QuireSplitRequest(BaseModel):
    pages_per_quire: int = Field(default=20, ge=1, le=10000)
    editors: list[str] | None = None
    out_dir: str = "quires"


class QuireMergeRequest(BaseModel):
    quire_path: str
    editor: str = "reviewer"
    prefer_incoming_on_conflict: bool = False


class PageSnapshotRequest(BaseModel):
    regions: list[TextRegion]
    status: PageStatus | None = None


class ImportHypothesesRequest(BaseModel):
    tsv_text: str
    source: Literal["optical", "vlm", "manual"] = "vlm"
    model_id: str | None = None
    flag_disagree: bool = True


class InstallModelRequest(BaseModel):
    model_id: str
    scope: Literal["shared", "project"] = "shared"


class UpdateDownloadRequest(BaseModel):
    asset_name: str | None = None


class UpdateOpenRequest(BaseModel):
    job_id: str
    reveal: bool = False


class EvalVerifiedRequest(BaseModel):
    scope: Literal["page", "project"] = "project"
    page_id: str | None = None
    compare_model_path: str | None = None
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto"
    normalize_dark: bool = False
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE


class EvalReferenceRequest(BaseModel):
    page_id: str
    reference_text: str
    reference_format: Literal["auto", "continuous", "lines", "tsv", "pagexml"] = "auto"
    model_path: str | None = None
    dehyphenate: bool = True
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto"
    normalize_dark: bool = False
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE


class EvalCompareModelsRequest(BaseModel):
    page_id: str
    model_a_path: str
    model_b_path: str
    only_disagreements: bool = True
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto"
    normalize_dark: bool = False
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE


class WordClusterTarget(BaseModel):
    page_id: str
    line_id: str


class QuickReviewTarget(WordClusterTarget):
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)


class WordClusterApplyRequest(BaseModel):
    word: str
    replacement: str
    targets: list[WordClusterTarget] | None = None
    include_verified: bool = False
    mark_verified: bool = False


class WordClusterBatchFixItem(BaseModel):
    word: str
    replacement: str


class WordClusterBatchApplyRequest(BaseModel):
    fixes: list[WordClusterBatchFixItem]
    include_verified: bool = False
    mark_verified: bool = False


class WordClusterConfirmRequest(BaseModel):
    word: str
    targets: list[WordClusterTarget] | None = None
    mark_verified: bool = True
    dismiss_review_spans: bool = True


class QuickReviewResolveRequest(BaseModel):
    action: Literal["replace", "keep"]
    word: str
    replacement: str | None = None
    targets: list[QuickReviewTarget] | None = None
    apply_book_wide: bool = False
    mark_verified: bool = False


class LiveRecalcPreviewRequest(BaseModel):
    min_confidence: float = Field(default=0.72, ge=0.0, le=1.0)
    max_proposals: int = Field(default=400, ge=1, le=2000)
    include_tiers: list[Literal["user_word_rule", "lattice_rescore", "font_confusion_lexicon"]] | None = None


class LiveRecalcApplyRequest(BaseModel):
    proposal_ids: list[str] | None = None
    min_confidence: float = Field(default=0.72, ge=0.0, le=1.0)
    normalize_utn41: bool = True
    expected_fingerprints: dict[str, dict[str, Any]] | None = None


class LiveRollbackRequest(BaseModel):
    op_id: str | None = None
    force: bool = False


class LiveDismissRequest(BaseModel):
    page_id: str
    line_id: str
    original: str
    replacement: str
    reason: str = "user_keep"


class Wave2JobRequest(BaseModel):
    kind: str
    limit: int = Field(default=20, ge=1, le=100)
    min_distinct_pages: int = Field(default=2, ge=1, le=20)
    min_score_gain: float = Field(default=0.15, ge=0.0, le=10.0)
    examples: list[dict[str, Any]] | None = None
    n_folds: int = Field(default=5, ge=2, le=10)
    l2: float = Field(default=1.0, gt=0.0, le=100.0)
    donor_profile: dict[str, Any] | None = None
    shadow_sample_size: int = Field(default=40, ge=1, le=200)


class CanonicalCheckRequest(BaseModel):
    canonical_text: str = Field(min_length=1)
    page_ids: list[str] | None = None
    include_non_body: bool = False
    export_format: Literal["markdown", "tsv", "json"] | None = None


class CanonicalFixItem(BaseModel):
    page_id: str
    line_id: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    expected_original: str
    replacement: str


class CanonicalApplyRequest(BaseModel):
    item_ids: list[str] | None = None
    report_id: str | None = None
    fixes: list[CanonicalFixItem] | None = None
    expected_fingerprints: dict[str, dict[str, Any]] | None = None
    normalize_utn41: bool = True


class DetectStylesRequest(BaseModel):
    analyze_visual: bool = True
    apply: bool = False
    use_neural: bool | None = None
    use_book_grammar: bool = True


class BookLexiconRuleItem(BaseModel):
    src: str
    dst: str


class BookLexiconApplyRequest(BaseModel):
    rules: list[BookLexiconRuleItem] | None = None
    page_ids: list[str] | None = None
    min_verified_pages: int = 3
    min_count: int = 2
    min_precision: float = 0.85


class BookLmTrainRequest(BaseModel):
    min_verified_pages: int = Field(default=5, ge=1, le=500)
    order: int = Field(default=5, ge=2, le=8)
    min_count: int = Field(default=2, ge=1, le=20)
    book_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    force: bool = False


class ResolveReviewWordBookRequest(BaseModel):
    target_word: str = Field(..., min_length=1)
    replacement: str | None = None
    include_minor: bool = True
    case_sensitive: bool = True


class BookLmToggleRequest(BaseModel):
    enabled: bool


class BookAdapterTrainRequest(BaseModel):
    model_path: str | None = None
    backend: str = "auto"
    device: str = "auto"
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    min_verified_lines: int = Field(default=8, ge=1, le=500)
    max_lines: int = Field(default=320, ge=8, le=2000)


class BookAdapterToggleRequest(BaseModel):
    enabled: bool


class BookSelfAdaptRequest(BaseModel):
    model_path: str | None = None
    backend: str = "auto"
    device: str = "auto"
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    train_optical: bool = True
    train_lm: bool = True
    refine_flagged: bool = False
    page_ids: list[str] | None = None
    review_strictness: Literal["strict", "standard", "fast"] | None = None


class CollateWitnessRequest(BaseModel):
    siglum: str
    label: str = ""
    text: str


class CollateRequest(BaseModel):
    witnesses: list[CollateWitnessRequest] = Field(default_factory=list)
    mode: Literal["orthographic", "diplomatic"] = "orthographic"
    conf_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    include_current_project: bool = True
    base_siglum: str | None = None
    export_format: Literal["json", "tei", "html"] = "json"


class BatchProcessRequest(BaseModel):
    scope: Literal["all", "unverified", "selected", "range"] = "unverified"
    page_ids: list[str] | None = None
    page_range: str | None = None
    steps: Literal["segment_and_ocr", "segment_only", "ocr_only"] = "segment_and_ocr"
    layout_backend: str = "auto"
    layout_model_path: str | None = None
    raise_top_px: int | None = None
    auto_raise_top: bool | None = None
    overwrite_verified: bool = False
    model_path: str | None = None
    ocr_backend: str = "auto"
    device: str = "auto"
    low_conf_threshold: float = 0.85
    detect_rubric: bool = True
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto"
    normalize_dark: bool = False
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE
    power_mode: Literal["quiet", "normal", "max"] = "normal"
    detect_styles: bool = False
    use_neural_styles: bool | None = None
    auto_route_scripts: bool = False
    script_models: dict[str, str] | None = None
    route_min_conf: float = 0.65
    two_pass: bool = False
    review_strictness: Literal["strict", "standard", "fast"] | None = None
    recognition_mode: Literal["auto", "fast", "quality"] = "auto"


class BatchJobResumeRequest(BaseModel):
    retry_failed: bool = True


_MODEL_VERSION_RE = re.compile(r"_v(\d+)(?:\D|$)")


def _sort_models_for_profile(
    local_models: list[str],
    registry,
    script_profile: str,
) -> list[str]:
    """Order discovered local OCR models so the active project profile's flagship comes first."""
    profile = (script_profile or "").strip().lower()
    reg_by_name: dict[str, tuple[str, bool]] = {}
    for entry in getattr(registry, "models", []) or []:
        e_prof = str(getattr(entry, "script_profile", "") or "").strip().lower()
        e_rec = bool(getattr(entry, "recommended", False))
        candidates = [getattr(entry, "local_filename", None)] + [
            getattr(f, "filename", None) for f in (getattr(entry, "files", []) or [])
        ]
        for cand in candidates:
            if cand:
                reg_by_name[Path(str(cand)).name.lower()] = (e_prof, e_rec)

    def _matches_profile(fname: str, entry_prof: str) -> bool:
        if not profile:
            return False
        if entry_prof == profile:
            return True
        if "belarus" in profile and ("hsbm" in fname or "belarus" in fname):
            return True
        if "synodal" in profile and "synodal" in fname:
            return True
        if "prenikon" in profile and "prenikon" in fname:
            return True
        if "pre-1918" in profile and ("prereform" in fname or "pre1918" in fname or "hsbm" in fname):
            return True
        if "polytonic" in profile and "greek" in fname:
            return True
        return False

    def _key(item: tuple[int, str]) -> tuple[int, int, int, int]:
        idx, raw_path = item
        fname = Path(raw_path).name.lower()
        entry_prof, is_rec = reg_by_name.get(fname, ("", False))
        if _matches_profile(fname, entry_prof):
            tier = 0
        elif is_rec:
            tier = 1
        else:
            tier = 2
        m = _MODEL_VERSION_RE.search(fname)
        ver = int(m.group(1)) if m else 0
        return (tier, 0 if is_rec else 1, -ver, idx)

    return [p for _, p in sorted(enumerate(local_models), key=_key)]


def create_app(
    project_dir: Path | None = None,
    frontend_dist: Path | None = None,
    shared_models_dir: Path | None = None,
    model_installer: ModelInstaller | None = None,
    update_manager: UpdateManager | None = None,
    allow_external_paths: bool = False,
) -> FastAPI:
    """Create FastAPI instance bound to a local Typolith project directory.

    ``allow_external_paths`` (or env ``TYPOLITH_ALLOW_EXTERNAL_PATHS=1``) lets
    export/merge endpoints touch paths outside the project directory.
    """
    allow_external_paths = bool(allow_external_paths) or os.environ.get("TYPOLITH_ALLOW_EXTERNAL_PATHS") == "1"
    resolved_dir = (
        project_dir
        or Path(os.environ.get("TYPOLITH_PROJECT", ".")).resolve()
    )
    project_root_real = Path(resolved_dir).resolve()

    def _confine_path(raw: str, what: str) -> Path:
        cand = Path(raw)
        if not cand.is_absolute():
            cand = project_root_real / cand
        if not allow_external_paths and not cand.resolve().is_relative_to(project_root_real):
            raise HTTPException(
                status_code=400,
                detail=f"{what} must be inside the project directory",
            )
        return cand

    async def _read_capped(f: UploadFile, budget: list[int]) -> bytes:
        chunks: list[bytes] = []
        while True:
            chunk = await f.read(1024 * 1024)
            if not chunk:
                break
            budget[0] += len(chunk)
            if budget[0] > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Upload exceeds 512 MiB limit")
            chunks.append(chunk)
        return b"".join(chunks)
    env_shared_models = os.environ.get("TYPOLITH_SHARED_MODELS_DIR", "").strip()
    if shared_models_dir is not None:
        repo_models_dir = shared_models_dir
    elif env_shared_models:
        repo_models_dir = Path(env_shared_models).expanduser()
    elif getattr(sys, "frozen", False):
        from typolith.desktop import default_shared_models_dir

        repo_models_dir = default_shared_models_dir()
    else:
        resolved_self = Path(__file__).resolve()
        if len(resolved_self.parents) > 3:
            repo_models_dir = resolved_self.parents[3] / "models"
        else:
            from typolith.desktop import default_shared_models_dir

            repo_models_dir = default_shared_models_dir()
    proj_models_dir = resolved_dir / "models"
    batch_jobs = BatchJobManager()
    geometry_jobs = GeometryJobManager()
    wave2_jobs = BookIntelJobManager()

    def _is_auxiliary_onnx(path: Path) -> bool:
        if path.suffix.lower() != ".onnx":
            return False
        if is_companion_optical_artifact(path):
            return True
        if (
            path.with_name(f"{path.stem}.typolith-model.json").is_file()
            or path.with_suffix(path.suffix + ".typolith-model.json").is_file()
        ):
            return False
        meta_json = path.with_suffix(".meta.json")
        if meta_json.is_file():
            try:
                data = json.loads(meta_json.read_text(encoding="utf-8"))
                if isinstance(data, dict) and (
                    "line_channels" in data
                    or "region_classes" in data
                    or "style_classes" in data
                ):
                    return True
            except Exception:
                pass
        return False

    def _iter_installed_model_files() -> list[Path]:
        files: list[Path] = []
        seen_paths: set[str] = set()
        for mdir in (proj_models_dir, repo_models_dir):
            if not mdir.is_dir():
                continue
            for item in sorted(mdir.iterdir()):
                if item.is_file() and item.suffix.lower() in {".onnx", ".safetensors", ".mlmodel"}:
                    if _is_auxiliary_onnx(item):
                        continue
                    resolved_item = item.resolve()
                    s = str(resolved_item)
                    if s not in seen_paths:
                        seen_paths.add(s)
                        files.append(resolved_item)
        return files

    def _discover_local_models() -> list[str]:
        local_models: list[str] = []
        seen_names: set[str] = set()
        for item in _iter_installed_model_files():
            name_key = item.name.lower()
            if name_key in seen_names:
                continue
            seen_names.add(name_key)
            local_models.append(str(item))
        return local_models

    def _resolve_installed_model(raw_path: str) -> Path:
        allowed = set(_iter_installed_model_files())
        cand = Path(raw_path).resolve()
        if cand not in allowed:
            raise HTTPException(
                status_code=400,
                detail="Model path is not among installed local models",
            )
        return cand

    def _resolve_default_or_explicit_model(raw_model: str | None) -> Path | None:
        raw = (raw_model or "").strip()
        if raw:
            return _resolve_installed_model(raw)
        proj = _project()
        local_models = _discover_local_models()
        if not local_models:
            return None
        registry = load_model_registry(proj_models_dir, repo_models_dir, local_models)
        ordered = _sort_models_for_profile(
            local_models, registry, proj.manifest.script_profile
        )
        return Path(ordered[0]).resolve() if ordered else Path(local_models[0]).resolve()

    def _exc_message(exc: Exception) -> str:
        if isinstance(exc, KeyError) and exc.args:
            return str(exc.args[0])
        return str(exc)

    installer = model_installer or ModelInstaller()
    updater = update_manager or UpdateManager()

    app = FastAPI(title="Typolith API", version=__version__)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        fields: list[dict[str, str]] = []
        parts: list[str] = []
        for err in exc.errors():
            loc_items = [str(item) for item in err.get("loc", ()) if item != "body"]
            field_name = ".".join(loc_items)
            msg = str(err.get("msg", "Invalid value"))
            fields.append({"field": field_name, "message": msg})
            parts.append(f"{field_name}: {msg}" if field_name else msg)
        detail = "; ".join(parts) if parts else "Invalid request parameters"
        return JSONResponse(
            status_code=422,
            content={"detail": detail, "code": "validation_error", "fields": fields},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"Unexpected server error: {_exc_message(exc)}",
                "code": "internal_error",
            },
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8765",
            "http://localhost:8765",
        ],
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def reject_cross_site_mutations(request: Request, call_next) -> Response:
        if request.method in _MUTATING_METHODS:
            origin = request.headers.get("origin")
            site = (request.headers.get("sec-fetch-site") or "").lower()
            if (origin is not None and not _LOCAL_ORIGIN_RE.match(origin)) or site == "cross-site":
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-site request rejected", "code": "cross_site_forbidden"},
                )
        return await call_next(request)

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver", "*.localhost"],
    )

    @app.middleware("http")
    async def no_cache_html(request: Request, call_next) -> Response:
        response = await call_next(request)
        if request.url.path in {"/", "/index.html"}:
            response.headers["Cache-Control"] = "no-cache"
        return response

    def _project() -> TypolithProject:
        try:
            return TypolithProject.open_project(resolved_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "project_dir": str(resolved_dir)}

    @app.get("/api/app/updates")
    def check_app_updates(force: bool = False) -> dict[str, Any]:
        return updater.check_updates(force=force).model_dump()

    @app.post("/api/app/updates/download")
    def start_app_update_download(body: UpdateDownloadRequest | None = None) -> dict[str, Any]:
        try:
            job = updater.start_download(asset_name=body.asset_name if body else None)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return job.model_dump()

    @app.get("/api/app/updates/download/{job_id}")
    def get_app_update_download(job_id: str) -> dict[str, Any]:
        job = updater.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Update download job not found")
        return job.model_dump()

    @app.post("/api/app/updates/open")
    def open_app_update_download(body: UpdateOpenRequest) -> dict[str, str]:
        try:
            return updater.open_downloaded(body.job_id, reveal=body.reveal)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=_exc_message(exc)) from exc

    @app.get("/api/system/hardware")
    def get_system_hardware() -> dict:
        return detect_hardware_profile()

    @app.get("/api/engines")
    def get_engines() -> dict:
        local_models = _discover_local_models()
        registry = load_model_registry(proj_models_dir, repo_models_dir, local_models)
        try:
            proj = _project()
            proj_profile = proj.manifest.script_profile
            eyn_dir, eyn_src = proj.effective_eynollah_models_dir()
        except HTTPException:
            proj_profile = ""
            raw_env_eyn = os.environ.get("TYPOLITH_EYNOLLAH_MODELS", "").strip()
            if raw_env_eyn:
                eyn_dir = Path(raw_env_eyn).expanduser().resolve()
                eyn_src = "env"
            else:
                eyn_dir = None
                eyn_src = "default"
        ordered_models = _sort_models_for_profile(local_models, registry, proj_profile)

        return {
            "layout": available_layout_backends(),
            "layout_models": discover_layout_models(project_root=resolved_dir),
            "eynollah_models_dir": str(eyn_dir) if eyn_dir is not None else None,
            "eynollah_models_source": eyn_src,
            "eynollah_models_valid": (eyn_dir.is_dir() if eyn_dir is not None else None),
            "optical": available_optical_backends(),
            "hardware": detect_hardware_profile(),
            "registry": registry.model_dump(),
            "local_models": ordered_models,
            "restore_model_available": resolve_default_restore_model_path() is not None,
            "style_model_available": resolve_default_style_model_path() is not None,
            "export_plugins": [
                p.to_public_dict() for p in discover_export_plugins(project_root=resolved_dir)
            ],
        }

    @app.get("/api/project/processing-log")
    def get_processing_log_endpoint(
        page_id: str | None = None,
        operation: str | None = None,
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> dict:
        proj = _project()
        return proj.get_processing_log(page_id=page_id, operation=operation, limit=limit)

    @app.post("/api/pages/{page_id}/segment")
    def segment_page_endpoint(page_id: str, body: SegmentRequest | None = None) -> dict:
        proj = _project()
        req = body or SegmentRequest()
        try:
            page, engine_name = proj.segment_page(
                page_id=page_id,
                backend=req.backend,
                raise_top_px=req.raise_top_px,
                auto_raise_top=req.auto_raise_top,
                overwrite_verified=req.overwrite_verified,
                preserve_proofread=req.preserve_proofread,
                layout_model_path=Path(req.layout_model_path) if req.layout_model_path else None,
                device=req.device,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            msg = str(exc)
            code = 409 if "verified lines" in msg else 400
            raise HTTPException(status_code=code, detail=msg) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        payload: dict = {"page": page.model_dump(), "engine": engine_name, "stats": proj.index.get_stats()}
        if proj.last_runtime_info is not None:
            payload["runtime"] = proj.last_runtime_info
        return payload

    @app.post("/api/pages/{page_id}/recognize")
    def recognize_page_endpoint(page_id: str, body: RecognizeRequest) -> dict:
        proj = _project()
        try:
            page, engine_name = proj.recognize_page(
                page_id=page_id,
                model_path=Path(body.model_path),
                backend=body.backend,
                low_conf_threshold=body.low_conf_threshold,
                detect_rubric=body.detect_rubric,
                rubric_preprocess=body.rubric_preprocess,
                normalize_dark=body.normalize_dark,
                restore_scan=body.restore_scan,
                power_mode=body.power_mode,
                secondary_model_path=Path(body.secondary_model_path) if body.secondary_model_path else None,
                secondary_backend=body.secondary_backend,
                auto_verify_agree=body.auto_verify_agree,
                auto_verify_min_conf=body.auto_verify_min_conf,
                script_models=body.script_models,
                auto_route_scripts=body.auto_route_scripts,
                route_min_conf=body.route_min_conf,
                device=body.device,
                review_strictness=body.review_strictness,
                recognition_mode=body.recognition_mode,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        styles_applied = 0
        style_engine: str | None = None
        if body.detect_styles and any(r.lines for r in page.regions):
            st_rep = detect_page_styles(
                proj,
                page_id=page_id,
                analyze_visual=True,
                apply=True,
                use_book_grammar=body.use_book_grammar,
                skip_visual_line_ids=proj.last_aux_styled_line_ids or None,
            )
            styles_applied = int(st_rep.get("applied", 0))
            if st_rep.get("style_engine"):
                style_engine = str(st_rep["style_engine"])
            page = proj.get_page(page_id)

        payload: dict = {"page": page.model_dump(), "engine": engine_name, "stats": proj.index.get_stats()}
        if proj.last_runtime_info is not None:
            payload["runtime"] = proj.last_runtime_info
        if proj.last_arbitration_report is not None:
            payload["arbitration"] = proj.last_arbitration_report
        if proj.last_routing_report is not None:
            payload["routing"] = proj.last_routing_report
        if body.detect_styles:
            payload["styles_applied"] = styles_applied
            payload["style_engine"] = style_engine
        return payload

    @app.post("/api/pages/{page_id}/recommend-pack")
    def recommend_page_pack_endpoint(
        page_id: str,
        body: RecommendPackRequest | None = None,
    ) -> dict:
        proj = _project()
        try:
            max_lines = body.max_sample_lines if body is not None else 20
            pmode = body.power_mode if body is not None else "normal"
            return proj.recommend_pack_for_page(
                page_id,
                max_sample_lines=max_lines,
                power_mode=pmode,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/recommend-pack")
    def recommend_project_pack_endpoint(body: RecommendPackRequest | None = None) -> dict:
        proj = _project()
        try:
            req = body or RecommendPackRequest()
            return proj.recommend_pack_for_pages(
                page_ids=req.page_ids,
                max_pages=req.max_pages,
                max_sample_lines=req.max_sample_lines,
                power_mode=req.power_mode,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/pages/{page_id}/verify")
    def verify_page_endpoint(page_id: str, body: VerifyRequest) -> dict:
        proj = _project()
        cfg = OpenAIVLMConfig(
            base_url=body.base_url,
            model=body.model,
            api_key=body.api_key,
            conf_threshold=body.conf_threshold,
        )
        try:
            page, report = proj.verify_page(
                page_id=page_id,
                config=cfg,
                force_all=body.force_all,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {"page": page.model_dump(), "report": report, "stats": proj.index.get_stats()}

    @app.post("/api/project/vlm/verify-hard-spans")
    def verify_hard_spans_endpoint(body: VerifyHardSpansRequest) -> dict:
        proj = _project()
        cfg = OpenAIVLMConfig(
            base_url=body.base_url,
            model=body.model,
            api_key=body.api_key,
        )
        try:
            return proj.verify_hard_review_spans_vlm(
                cfg,
                page_ids=body.page_ids,
                max_fraction=body.max_fraction,
                max_items=body.max_items,
                min_risk=body.min_risk,
                batch_size=body.batch_size,
                apply_changes=body.apply_changes,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/export")
    def export_endpoint(body: ExportRequest) -> Response:
        proj = _project()
        fmt = body.format.strip().lower()
        ext_map = {
            "pdf": ("document.pdf", "application/pdf"),
            "reprint-pdf": ("document_reprint.pdf", "application/pdf"),
            "alto": ("alto_export.zip", "application/zip"),
            "tei": ("document.tei.xml", "application/xml; charset=utf-8"),
            "tei-lex0": ("dictionary.lex0.tei.xml", "application/xml; charset=utf-8"),
            "dict-json": ("dictionary.json", "application/json; charset=utf-8"),
            "dict-sqlite": ("dictionary.sqlite", "application/x-sqlite3"),
            "docx": (
                "document.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ),
            "markdown": ("document.md", "text/markdown; charset=utf-8"),
            "dual-layer": ("document_dual_layer.txt", "text/plain; charset=utf-8"),
            "pagexml": ("pagexml_bundle.zip", "application/zip"),
            "html-reader": ("offline_reader.zip", "application/zip"),
            "train-bundle": ("typolith-train-bundle.zip", "application/zip"),
            "epub3": ("document.epub", "application/epub+zip"),
            "epub": ("document.epub", "application/epub+zip"),
        }
        if fmt in ext_map:
            default_name, media_type = ext_map[fmt]
            if fmt == "epub":
                fmt = "epub3"
        else:
            plugin = get_export_plugin(fmt, project_root=proj.root)
            if plugin is None:
                raise HTTPException(status_code=400, detail=f"Unsupported export format: {body.format!r}")
            default_name, media_type = plugin.default_filename, plugin.media_type

        if body.out_path:
            out_file = _confine_path(body.out_path, "out_path")
            try:
                summary = export_project(
                    proj,
                    fmt=fmt,
                    out_path=out_file,
                    page_ids=body.page_ids,
                    dpi=body.dpi,
                    only_verified=body.only_verified,
                    paper=body.paper,
                    include_ornaments=body.include_ornaments,
                    dehyphenate=body.dehyphenate,
                )
            except (KeyError, FileNotFoundError) as exc:
                raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
            comp_info: dict[str, Any] | None = None
            try:
                comp_info = get_project_completeness(proj, include_scan=False)
            except Exception:
                comp_info = None
            return Response(
                content=json.dumps(
                    {
                        "format": fmt,
                        "out_path": str(out_file),
                        "summary": summary,
                        "completeness": comp_info,
                    },
                    ensure_ascii=False,
                ),
                media_type="application/json",
            )

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / default_name
            try:
                export_project(
                    proj,
                    fmt=fmt,
                    out_path=out_file,
                    page_ids=body.page_ids,
                    dpi=body.dpi,
                    only_verified=body.only_verified,
                    paper=body.paper,
                    include_ornaments=body.include_ornaments,
                    dehyphenate=body.dehyphenate,
                )
            except (KeyError, FileNotFoundError) as exc:
                raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
            payload = out_file.read_bytes()

        safe_disp_name = Path(
            re.sub(r'[\r\n"]+', "_", str(default_name)).replace("\\", "/")
        ).name or "export.bin"
        return Response(
            content=payload,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{safe_disp_name}"'},
        )

    @app.get("/api/project")
    def get_project() -> dict:
        proj = _project()
        return {
            "manifest": proj.manifest.model_dump(),
            "stats": proj.index.get_stats(),
            "root": str(proj.root),
        }

    @app.patch("/api/project")
    def update_project(body: ProjectUpdateRequest) -> dict:
        proj = _project()
        try:
            manifest = proj.update_manifest(
                name=body.name,
                script_profile=body.script_profile,
                raise_top_px=body.raise_top_px,
                auto_raise_top=body.auto_raise_top,
                eynollah_models_dir=body.eynollah_models_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "manifest": manifest.model_dump(),
            "stats": proj.index.get_stats(),
            "root": str(proj.root),
        }

    @app.post("/api/project/segment-all")
    def segment_all_endpoint(body: SegmentRequest | None = None) -> dict:
        proj = _project()
        req = body or SegmentRequest()
        processed = 0
        skipped = 0
        total_lines = 0
        used_engine = req.backend
        for pid in list(proj.manifest.pages):
            try:
                page, engine_name = proj.segment_page(
                    page_id=pid,
                    backend=req.backend,
                    raise_top_px=req.raise_top_px,
                    auto_raise_top=req.auto_raise_top,
                    overwrite_verified=req.overwrite_verified,
                    layout_model_path=Path(req.layout_model_path) if req.layout_model_path else None,
                    device=req.device,
                )
                used_engine = engine_name
                processed += 1
                total_lines += sum(len(r.lines) for r in page.regions)
            except ValueError:
                skipped += 1
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "processed": processed,
            "skipped": skipped,
            "total_lines": total_lines,
            "engine": used_engine,
            "stats": proj.index.get_stats(),
        }

    @app.post("/api/project/recognize-all")
    def recognize_all_endpoint(body: RecognizeRequest) -> dict:
        proj = _project()
        processed = 0
        skipped = 0
        total_lines = 0
        used_engine = body.backend
        agg_arb: dict | None = None
        if body.secondary_model_path:
            agg_arb = {
                "total": 0,
                "agreed": 0,
                "disagreed": 0,
                "auto_verified": 0,
                "skipped_verified": 0,
                "primary_model": None,
                "secondary_model": None,
            }
        agg_routing: dict | None = (
            {
                "enabled": False,
                "total_lines": 0,
                "skipped_verified": 0,
                "routed_by_script": {},
                "models_used": {},
            }
            if (body.script_models or body.auto_route_scripts)
            else None
        )
        styles_applied = 0
        style_engine: str | None = None
        for pid in list(proj.manifest.pages):
            try:
                page, engine_name = proj.recognize_page(
                    page_id=pid,
                    model_path=Path(body.model_path),
                    backend=body.backend,
                    low_conf_threshold=body.low_conf_threshold,
                    detect_rubric=body.detect_rubric,
                    rubric_preprocess=body.rubric_preprocess,
                    normalize_dark=body.normalize_dark,
                    restore_scan=body.restore_scan,
                    power_mode=body.power_mode,
                    secondary_model_path=Path(body.secondary_model_path) if body.secondary_model_path else None,
                    secondary_backend=body.secondary_backend,
                    auto_verify_agree=body.auto_verify_agree,
                    auto_verify_min_conf=body.auto_verify_min_conf,
                    script_models=body.script_models,
                    auto_route_scripts=body.auto_route_scripts,
                    route_min_conf=body.route_min_conf,
                    device=body.device,
                    review_strictness=body.review_strictness,
                    recognition_mode=body.recognition_mode,
                )
                used_engine = engine_name
                processed += 1
                total_lines += sum(len(r.lines) for r in page.regions)
                if agg_routing is not None and proj.last_routing_report is not None:
                    rrep = proj.last_routing_report
                    agg_routing["enabled"] = agg_routing["enabled"] or bool(rrep.get("enabled"))
                    agg_routing["total_lines"] += int(rrep.get("total_lines", 0))
                    agg_routing["skipped_verified"] += int(rrep.get("skipped_verified", 0))
                    for rk, rv in (rrep.get("routed_by_script") or {}).items():
                        agg_routing["routed_by_script"][rk] = agg_routing["routed_by_script"].get(rk, 0) + int(rv)
                    for rk, rv in (rrep.get("models_used") or {}).items():
                        agg_routing["models_used"][rk] = rv
                if body.detect_styles and any(r.lines for r in page.regions):
                    st_rep = detect_page_styles(
                        proj,
                        page_id=pid,
                        analyze_visual=True,
                        apply=True,
                        use_book_grammar=body.use_book_grammar,
                        skip_visual_line_ids=proj.last_aux_styled_line_ids or None,
                    )
                    styles_applied += int(st_rep.get("applied", 0))
                    if st_rep.get("style_engine"):
                        style_engine = str(st_rep["style_engine"])
                if agg_arb is not None and proj.last_arbitration_report is not None:
                    rep = proj.last_arbitration_report
                    for key in ("total", "agreed", "disagreed", "auto_verified", "skipped_verified"):
                        agg_arb[key] += int(rep.get(key, 0))
                    if agg_arb["primary_model"] is None and rep.get("primary_model"):
                        agg_arb["primary_model"] = rep["primary_model"]
                    if agg_arb["secondary_model"] is None and rep.get("secondary_model"):
                        agg_arb["secondary_model"] = rep["secondary_model"]
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
            except ValueError as exc:
                msg = _exc_message(exc)
                if "no segmented lines" in msg.lower():
                    skipped += 1
                else:
                    raise HTTPException(status_code=400, detail=msg) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        payload: dict = {
            "processed": processed,
            "skipped": skipped,
            "total_lines": total_lines,
            "engine": used_engine,
            "stats": proj.index.get_stats(),
        }
        if agg_arb is not None:
            payload["arbitration"] = agg_arb
        if agg_routing is not None:
            payload["routing"] = agg_routing
        if body.detect_styles:
            payload["styles_applied"] = styles_applied
            payload["style_engine"] = style_engine
        return payload

    @app.post("/api/project/batch-process")
    def batch_process_endpoint(body: BatchProcessRequest) -> dict:
        t0 = time.monotonic()
        proj = _project()
        try:
            run_ids, skipped_verified = resolve_batch_targets(proj, body.model_dump())
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

        skipped_empty: list[str] = []
        processed_pages: list[str] = []
        aux_by_page: dict[str, set[str]] = {}
        total_lines = 0
        used_engine = (
            body.layout_backend if body.steps == "segment_only" else body.ocr_backend
        )
        two_pass_report: dict | None = None

        use_two_pass = (
            bool(body.two_pass)
            and body.steps in ("segment_and_ocr", "ocr_only")
            and len(run_ids) >= 2
            and not body.auto_route_scripts
            and not body.script_models
        )

        if run_ids:
            if use_two_pass:
                if body.steps == "segment_and_ocr":
                    for pid in run_ids:
                        try:
                            page, _seg_eng = proj.segment_page(
                                page_id=pid,
                                backend=body.layout_backend,
                                raise_top_px=body.raise_top_px,
                                auto_raise_top=body.auto_raise_top,
                                overwrite_verified=body.overwrite_verified,
                                layout_model_path=Path(body.layout_model_path) if body.layout_model_path else None,
                                device=body.device,
                            )
                        except (KeyError, FileNotFoundError) as exc:
                            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
                        except (ValueError, RuntimeError) as exc:
                            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
                ocr_target_ids: list[str] = []
                for pid in run_ids:
                    pg = proj.get_page(pid)
                    if any(r.lines for r in pg.regions):
                        ocr_target_ids.append(pid)
                    else:
                        skipped_empty.append(pid)
                if ocr_target_ids:
                    try:
                        two_pass_report = proj.recognize_book_two_pass(
                            page_ids=ocr_target_ids,
                            model_path=Path(str(body.model_path)),
                            backend=body.ocr_backend,
                            device=body.device,
                            low_conf_threshold=body.low_conf_threshold,
                            detect_rubric=body.detect_rubric,
                            rubric_preprocess=body.rubric_preprocess,
                            normalize_dark=body.normalize_dark,
                            restore_scan=body.restore_scan,
                            power_mode=body.power_mode,
                            review_strictness=body.review_strictness,
                            recognition_mode=body.recognition_mode,
                        )
                    except (KeyError, FileNotFoundError) as exc:
                        raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
                    except (ValueError, RuntimeError) as exc:
                        raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
                    used_engine = "two-pass"
                    processed_pages = ocr_target_ids
                    for pid in ocr_target_ids:
                        pg = proj.get_page(pid)
                        total_lines += sum(len(r.lines) for r in pg.regions)
                        aux_by_page[pid] = set(
                            proj.last_aux_styled_line_ids_by_page.get(pid, set())
                        )
            elif body.steps == "segment_and_ocr":
                try:
                    results = proj.segment_and_recognize_pages(
                        run_ids,
                        layout_backend=body.layout_backend,
                        layout_model_path=Path(body.layout_model_path) if body.layout_model_path else None,
                        raise_top_px=body.raise_top_px,
                        auto_raise_top=body.auto_raise_top,
                        overwrite_verified=body.overwrite_verified,
                        model_path=Path(str(body.model_path)),
                        ocr_backend=body.ocr_backend,
                        device=body.device,
                        low_conf_threshold=body.low_conf_threshold,
                        detect_rubric=body.detect_rubric,
                        rubric_preprocess=body.rubric_preprocess,
                        normalize_dark=body.normalize_dark,
                        restore_scan=body.restore_scan,
                        power_mode=body.power_mode,
                        script_models=body.script_models,
                        auto_route_scripts=body.auto_route_scripts,
                        route_min_conf=body.route_min_conf,
                        review_strictness=body.review_strictness,
                        recognition_mode=body.recognition_mode,
                    )
                except (KeyError, FileNotFoundError) as exc:
                    raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
                except (ValueError, RuntimeError) as exc:
                    raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
                for page, eng_name in results:
                    used_engine = eng_name
                    processed_pages.append(page.id)
                    total_lines += sum(len(r.lines) for r in page.regions)
                    aux_by_page[page.id] = set(
                        proj.last_aux_styled_line_ids_by_page.get(page.id, set())
                    )
            elif body.steps == "segment_only":
                for pid in run_ids:
                    try:
                        page, eng_name = proj.segment_page(
                            page_id=pid,
                            backend=body.layout_backend,
                            raise_top_px=body.raise_top_px,
                            auto_raise_top=body.auto_raise_top,
                            overwrite_verified=body.overwrite_verified,
                            layout_model_path=Path(body.layout_model_path) if body.layout_model_path else None,
                            device=body.device,
                        )
                    except (KeyError, FileNotFoundError) as exc:
                        raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
                    except (ValueError, RuntimeError) as exc:
                        raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
                    used_engine = eng_name
                    processed_pages.append(page.id)
                    total_lines += sum(len(r.lines) for r in page.regions)
            elif body.steps == "ocr_only":
                use_batch_routing = bool(body.script_models or body.auto_route_scripts)
                agg_routing: dict | None = (
                    {
                        "enabled": False,
                        "total_lines": 0,
                        "skipped_verified": 0,
                        "routed_by_script": {},
                        "models_used": {},
                    }
                    if use_batch_routing
                    else None
                )
                for pid in run_ids:
                    try:
                        page, eng_name = proj.recognize_page(
                            page_id=pid,
                            model_path=Path(str(body.model_path)),
                            backend=body.ocr_backend,
                            low_conf_threshold=body.low_conf_threshold,
                            detect_rubric=body.detect_rubric,
                            rubric_preprocess=body.rubric_preprocess,
                            normalize_dark=body.normalize_dark,
                            restore_scan=body.restore_scan,
                            power_mode=body.power_mode,
                            script_models=body.script_models,
                            auto_route_scripts=body.auto_route_scripts,
                            route_min_conf=body.route_min_conf,
                            device=body.device,
                            review_strictness=body.review_strictness,
                            recognition_mode=body.recognition_mode,
                        )
                    except FileNotFoundError as exc:
                        raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
                    except ValueError as exc:
                        msg = _exc_message(exc)
                        if "no segmented lines" in msg.lower():
                            skipped_empty.append(pid)
                            continue
                        raise HTTPException(status_code=400, detail=msg) from exc
                    except RuntimeError as exc:
                        raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
                    if agg_routing is not None and proj.last_routing_report is not None:
                        rrep = proj.last_routing_report
                        agg_routing["enabled"] = agg_routing["enabled"] or bool(rrep.get("enabled"))
                        agg_routing["total_lines"] += int(rrep.get("total_lines", 0))
                        agg_routing["skipped_verified"] += int(rrep.get("skipped_verified", 0))
                        for rk, rv in (rrep.get("routed_by_script") or {}).items():
                            agg_routing["routed_by_script"][rk] = (
                                agg_routing["routed_by_script"].get(rk, 0) + int(rv)
                            )
                        for rk, rv in (rrep.get("models_used") or {}).items():
                            agg_routing["models_used"][rk] = rv
                    used_engine = eng_name
                    processed_pages.append(page.id)
                    aux_by_page[page.id] = set(proj.last_aux_styled_line_ids or set())
                    total_lines += sum(len(r.lines) for r in page.regions)
                if agg_routing is not None:
                    proj.last_routing_report = agg_routing

        styles_updated_lines = 0
        style_engine: str | None = None
        if body.detect_styles and processed_pages:
            for pid in processed_pages:
                pg = proj.get_page(pid)
                if not any(r.lines for r in pg.regions):
                    continue
                st_rep = detect_page_styles(
                    proj,
                    page_id=pid,
                    analyze_visual=True,
                    apply=True,
                    use_neural=body.use_neural_styles,
                    skip_visual_line_ids=aux_by_page.get(pid) or None,
                )
                styles_updated_lines += int(st_rep.get("applied", 0))
                if st_rep.get("style_engine"):
                    style_engine = str(st_rep["style_engine"])

        batch_payload: dict = {
            "scope": body.scope,
            "steps": body.steps,
            "processed": len(processed_pages),
            "processed_pages": processed_pages,
            "skipped_verified": skipped_verified,
            "skipped_empty": skipped_empty,
            "total_lines": total_lines,
            "styles_updated_lines": styles_updated_lines,
            "style_engine": style_engine,
            "engine": used_engine,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "stats": proj.index.get_stats(),
        }
        if proj.last_routing_report is not None:
            batch_payload["routing"] = proj.last_routing_report
        if two_pass_report is not None:
            batch_payload["two_pass"] = two_pass_report
        return batch_payload

    @app.post("/api/project/batch-jobs")
    def start_batch_job_endpoint(body: BatchProcessRequest) -> dict:
        proj = _project()
        try:
            job = batch_jobs.start_job(proj, body.model_dump())
            return {"job": job}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/batch-jobs/active")
    def get_active_batch_job_endpoint() -> dict:
        proj = _project()
        return {
            "job": batch_jobs.get_active_job(),
            "resumable": batch_jobs.get_resumable_job(proj),
        }

    @app.get("/api/project/batch-jobs/{job_id}")
    def get_batch_job_endpoint(job_id: str) -> dict:
        job = batch_jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")
        return {"job": job}

    @app.post("/api/project/batch-jobs/{job_id}/cancel")
    def cancel_batch_job_endpoint(job_id: str) -> dict:
        job = batch_jobs.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")
        return {"job": job}

    @app.post("/api/project/batch-jobs/resume")
    def resume_batch_job_endpoint(body: BatchJobResumeRequest | None = None) -> dict:
        proj = _project()
        try:
            job = batch_jobs.resume_job(
                proj, retry_failed=(body.retry_failed if body is not None else True)
            )
            return {"job": job}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.delete("/api/project/batch-jobs/resumable")
    def discard_resumable_batch_job_endpoint() -> dict:
        proj = _project()
        return {"cleared": batch_jobs.discard_resumable(proj)}

    @app.get("/api/project/disputed-cards")
    def project_disputed_cards_endpoint(
        max_cards: int = Query(default=50, ge=1, le=500),
        max_occurrences: int = Query(default=24, ge=1, le=200),
    ) -> dict:
        proj = _project()
        return build_disputed_proofread_cards(
            proj,
            max_cards=max_cards,
            max_occurrences_per_card=max_occurrences,
        )

    @app.post("/api/project/disputed-cards/apply")
    def apply_disputed_card_endpoint(body: DisputedCardApplyRequest) -> dict:
        proj = _project()
        occs = (
            [{"page_id": item.page_id, "line_id": item.line_id} for item in body.occurrences]
            if body.occurrences is not None
            else None
        )
        try:
            return apply_disputed_card_fix(
                proj,
                target_word=body.target_word,
                replacement=body.replacement,
                occurrences=occs,
                mark_verified=body.mark_verified,
                include_verified=body.include_verified,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/quick-review")
    def project_quick_review_endpoint(
        target_cer: float = Query(default=0.05, ge=0.01, le=2.0),
        include_minor: bool = Query(default=False),
        include_verified: bool = Query(default=False),
        group_identical: bool = Query(default=True),
        limit: int = Query(default=300, ge=1, le=1000),
    ) -> dict:
        proj = _project()
        return build_quick_review_queue(
            proj,
            target_cer_pct=target_cer,
            include_minor=include_minor,
            include_verified=include_verified,
            group_identical=group_identical,
            max_items=limit,
        )

    @app.post("/api/project/quick-review/resolve")
    def resolve_quick_review_item_endpoint(body: QuickReviewResolveRequest) -> dict:
        proj = _project()
        try:
            return resolve_quick_review_item(
                proj,
                action=body.action,
                word=body.word,
                replacement=body.replacement,
                targets=(
                    [
                        {
                            "page_id": t.page_id,
                            "line_id": t.line_id,
                            **(
                                {"start": t.start, "end": t.end}
                                if t.start is not None and t.end is not None
                                else {}
                            ),
                        }
                        for t in body.targets
                    ]
                    if body.targets is not None
                    else None
                ),
                apply_book_wide=body.apply_book_wide,
                mark_verified=body.mark_verified,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/live-intelligence/status")
    def live_intelligence_status_endpoint(
        min_confidence: float = Query(default=0.72, ge=0.0, le=1.0),
    ) -> dict:
        proj = _project()
        return get_live_intelligence_status(proj, min_confidence=min_confidence)

    @app.post("/api/project/live-intelligence/preview")
    def live_intelligence_preview_endpoint(body: LiveRecalcPreviewRequest | None = None) -> dict:
        proj = _project()
        req = body or LiveRecalcPreviewRequest()
        return preview_live_book_recalc(
            proj,
            min_confidence=req.min_confidence,
            max_proposals=req.max_proposals,
            include_tiers=req.include_tiers,
        )

    @app.post("/api/project/live-intelligence/apply")
    def live_intelligence_apply_endpoint(body: LiveRecalcApplyRequest | None = None) -> dict:
        proj = _project()
        req = body or LiveRecalcApplyRequest()
        try:
            return apply_live_book_recalc(
                proj,
                proposal_ids=req.proposal_ids,
                min_confidence=req.min_confidence,
                normalize_utn41_flag=req.normalize_utn41,
                expected_fingerprints=req.expected_fingerprints,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            msg = _exc_message(exc)
            code = 409 if msg.startswith("stale_pages:") else 400
            raise HTTPException(status_code=code, detail=msg) from exc

    @app.post("/api/project/live-intelligence/rollback")
    def live_intelligence_rollback_endpoint(body: LiveRollbackRequest | None = None) -> dict:
        proj = _project()
        req = body or LiveRollbackRequest()
        try:
            return rollback_live_book_recalc(proj, op_id=req.op_id, force=req.force)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/live-intelligence/history")
    def live_intelligence_history_endpoint(
        limit: int = Query(default=50, ge=1, le=200),
        include_rolled_back: bool = Query(default=True),
    ) -> dict:
        proj = _project()
        return {"ops": list_journal_ops(proj, limit=limit, include_rolled_back=include_rolled_back)}

    @app.post("/api/project/live-intelligence/dismiss")
    def live_intelligence_dismiss_endpoint(body: LiveDismissRequest) -> dict:
        proj = _project()
        return record_keep_as_is(
            proj,
            page_id=body.page_id,
            line_id=body.line_id,
            original=body.original,
            replacement=body.replacement,
            reason=body.reason,
        )

    @app.get("/api/project/live-intelligence/anomalies")
    def live_intelligence_anomalies_endpoint(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict:
        proj = _project()
        return find_book_anomalies(proj, limit=limit)

    @app.get("/api/project/live-intelligence/profile/export")
    def live_intelligence_profile_export_endpoint(
        name: str | None = Query(default=None),
    ) -> dict:
        proj = _project()
        return export_typography_profile(proj, name=name)

    @app.post("/api/project/live-intelligence/profile/attach")
    def live_intelligence_profile_attach_endpoint(body: dict[str, Any] = Body(...)) -> dict:
        proj = _project()
        try:
            return attach_typography_profile(proj, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.delete("/api/project/live-intelligence/profile")
    def live_intelligence_profile_clear_endpoint() -> dict:
        proj = _project()
        return clear_typography_profile(proj)

    @app.get("/api/project/live-intelligence/wave2/state")
    def live_intelligence_wave2_state_endpoint() -> dict:
        proj = _project()
        state = BookState.from_project(proj)
        return {
            "state": state.summary(),
            "recent_jobs": wave2_jobs.list_jobs(limit=10),
        }

    @app.get("/api/project/live-intelligence/wave2/active-lines")
    def live_intelligence_wave2_active_lines_endpoint(
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict:
        proj = _project()
        state = BookState.from_project(proj)
        items = select_active_review_lines(state, limit=limit)
        return {
            "lines": items,
            "count": len(items),
            "state_fingerprint": state.fingerprint(),
        }

    @app.post("/api/project/live-intelligence/wave2/jobs")
    def live_intelligence_wave2_jobs_create_endpoint(body: Wave2JobRequest) -> dict:
        if body.kind not in {"active_select", "single_pass_m7", "train_reranker", "shadow_profile"}:
            raise HTTPException(status_code=400, detail=f"Unsupported wave2 job kind: {body.kind}")
        proj = _project()

        def _worker(cancel_event, progress) -> dict[str, Any]:
            progress(0, 2, "Loading book state")
            if cancel_event.is_set():
                return {"cancelled": True}
            state = BookState.from_project(proj)
            if cancel_event.is_set():
                return {"cancelled": True}
            progress(1, 2, f"Running {body.kind}")
            if body.kind == "active_select":
                items = select_active_review_lines(state, limit=body.limit)
                res = {"lines": items, "count": len(items), "state_fingerprint": state.fingerprint()}
            elif body.kind == "single_pass_m7":
                res = single_pass_m7_rerank(
                    state,
                    min_distinct_pages=body.min_distinct_pages,
                    min_score_gain=body.min_score_gain,
                )
            elif body.kind == "train_reranker":
                examples = body.examples if body.examples else build_pairwise_examples_from_state(state)
                res = evaluate_reranker_group_cv(
                    examples,
                    state=state,
                    n_folds=body.n_folds,
                    l2=body.l2,
                )
                res["examples_used"] = len(examples)
                res["examples_source"] = "request" if body.examples else "book_state"
            else:
                donor = body.donor_profile if body.donor_profile else (load_attached_typography_profile(proj) or {})
                res = bayesian_profile_transfer(
                    donor,
                    state=state,
                    shadow_sample_size=body.shadow_sample_size,
                )
                res["profile_source"] = "request" if body.donor_profile else ("attached" if donor else "none")
            progress(2, 2, "Done")
            return res

        return wave2_jobs.submit(body.kind, _worker)

    @app.get("/api/project/live-intelligence/wave2/jobs/{job_id}")
    def live_intelligence_wave2_jobs_get_endpoint(job_id: str) -> dict:
        job = wave2_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Wave2 job not found: {job_id}")
        return job

    @app.post("/api/project/live-intelligence/wave2/jobs/{job_id}/cancel")
    def live_intelligence_wave2_jobs_cancel_endpoint(job_id: str) -> dict:
        job = wave2_jobs.cancel(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Wave2 job not found: {job_id}")
        return job

    @app.post("/api/project/canonical-check")
    def canonical_check_endpoint(body: CanonicalCheckRequest) -> dict:
        proj = _project()
        try:
            result = check_book_against_canonical(
                proj,
                canonical_text=body.canonical_text,
                page_ids=body.page_ids,
                include_non_body=body.include_non_body,
            )
            if body.export_format is not None:
                result["exported"] = export_canonical_apparatus(result, fmt=body.export_format)
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/canonical-check/apply")
    def canonical_check_apply_endpoint(body: CanonicalApplyRequest) -> dict:
        if not body.item_ids and not body.fixes:
            raise HTTPException(status_code=400, detail="Either item_ids or fixes must be provided")
        proj = _project()
        try:
            return apply_canonical_ocr_fixes(
                proj,
                item_ids=body.item_ids,
                report_id=body.report_id,
                fixes=[f.model_dump() for f in body.fixes] if body.fixes else None,
                expected_fingerprints=body.expected_fingerprints,
                normalize_utn41_flag=body.normalize_utn41,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            msg = _exc_message(exc)
            code = 409 if msg.startswith(("stale_pages:", "stale_report:")) else 400
            raise HTTPException(status_code=code, detail=msg) from exc

    @app.post("/api/project/review-spans/resolve-book")
    def resolve_review_word_book_endpoint(body: ResolveReviewWordBookRequest) -> dict:
        proj = _project()
        try:
            return proj.resolve_review_word_across_book(
                target_word=body.target_word,
                replacement=body.replacement,
                include_minor=body.include_minor,
                case_sensitive=body.case_sensitive,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/recognize-two-pass")
    def recognize_two_pass_endpoint(body: RecognizeTwoPassRequest | None = None) -> dict:
        proj = _project()
        req = body or RecognizeTwoPassRequest()
        try:
            resolved_model = _resolve_default_or_explicit_model(req.model_path)
            if resolved_model is None:
                raise HTTPException(
                    status_code=400,
                    detail="No local optical model installed",
                )
            return proj.recognize_book_two_pass(
                page_ids=req.page_ids,
                model_path=resolved_model,
                backend=req.backend,
                device=req.device,
                low_conf_threshold=req.low_conf_threshold,
                detect_rubric=req.detect_rubric,
                rubric_preprocess=req.rubric_preprocess,
                normalize_dark=req.normalize_dark,
                restore_scan=req.restore_scan,
                power_mode=req.power_mode,
                use_book_lm=req.use_book_lm,
                review_strictness=req.review_strictness,
                recognition_mode=req.recognition_mode,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/domain-profile")
    def project_domain_profile_endpoint(pack_dir: str | None = Query(default=None)) -> dict:
        proj = _project()
        return load_domain_profile(
            proj.manifest.script_profile,
            pack_dir=Path(pack_dir) if pack_dir else None,
        )

    @app.get("/api/project/orthography-lint")
    def project_orthography_lint_endpoint(
        max_issues: int = Query(default=300, ge=1, le=2000),
        pack_dir: str | None = Query(default=None),
    ) -> dict:
        proj = _project()
        return lint_project_orthography(
            proj,
            pack_dir=Path(pack_dir) if pack_dir else None,
            max_issues=max_issues,
        )

    @app.get("/api/project/dual-layer-text")
    def project_dual_layer_text_endpoint(pack_dir: str | None = Query(default=None)) -> dict:
        proj = _project()
        return proj.export_dual_layer_text(pack_dir=Path(pack_dir) if pack_dir else None)

    @app.get("/api/project/quality-passport")
    def project_quality_passport_endpoint(
        worst_lines_limit: int = Query(default=30, ge=1, le=500),
    ) -> dict:
        proj = _project()
        return build_book_quality_passport(proj, worst_lines_limit=worst_lines_limit)

    @app.post("/api/project/export-corrections-dataset")
    def export_corrections_dataset_endpoint(
        body: ExportCorrectionsDatasetRequest | None = None,
    ) -> Response:
        proj = _project()
        req = body or ExportCorrectionsDatasetRequest()
        if req.dry_run:
            summary = export_hard_corrections_dataset(
                proj,
                only_changed=req.only_changed,
                include_images=req.include_images,
                anonymize_ids=req.anonymize_ids,
                dry_run=True,
            )
            return JSONResponse(content=summary)
        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = Path(tmp_dir) / "typolith_corrections.zip"
            export_hard_corrections_dataset(
                proj,
                zip_path,
                only_changed=req.only_changed,
                include_images=req.include_images,
                anonymize_ids=req.anonymize_ids,
                dry_run=False,
            )
            data = zip_path.read_bytes()
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="typolith_corrections.zip"'},
        )

    @app.get("/api/project/qa")
    def project_qa_endpoint(max_issues: int = Query(default=300, ge=1, le=2000)) -> dict:
        proj = _project()
        return proj.run_qa(max_issues=max_issues)

    @app.get("/api/project/word-clusters")
    def project_word_clusters_endpoint(
        filter: str = Query(default="suspect"),
        q: str = Query(default=""),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        max_occurrences: int = Query(default=40, ge=1, le=200),
    ) -> dict:
        proj = _project()
        try:
            return analyze_word_clusters(
                proj,
                filter_mode=filter,
                query=q,
                limit=limit,
                offset=offset,
                max_occurrences=max_occurrences,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/word-clusters/apply")
    def apply_word_clusters_endpoint(body: WordClusterApplyRequest) -> dict:
        proj = _project()
        targets = (
            [(t.page_id, t.line_id) for t in body.targets]
            if body.targets is not None
            else None
        )
        try:
            return apply_word_cluster_fix(
                proj,
                word=body.word,
                replacement=body.replacement,
                targets=targets,
                include_verified=body.include_verified,
                mark_verified=body.mark_verified,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/word-clusters/apply-batch")
    def apply_word_clusters_batch_endpoint(body: WordClusterBatchApplyRequest) -> dict:
        proj = _project()
        fixes = [(item.word, item.replacement) for item in body.fixes]
        try:
            return apply_word_cluster_batch(
                proj,
                fixes=fixes,
                include_verified=body.include_verified,
                mark_verified=body.mark_verified,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/word-clusters/confirm")
    def confirm_word_clusters_endpoint(body: WordClusterConfirmRequest) -> dict:
        proj = _project()
        targets = (
            [(t.page_id, t.line_id) for t in body.targets]
            if body.targets is not None
            else None
        )
        try:
            return confirm_word_cluster(
                proj,
                word=body.word,
                targets=targets,
                mark_verified=body.mark_verified,
                dismiss_review_spans=body.dismiss_review_spans,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/dictionary-audit")
    def project_dictionary_audit_endpoint(
        alphabet: str = Query(default="auto"),
        limit: int = Query(default=300, ge=1, le=2000),
    ) -> dict:
        proj = _project()
        try:
            return audit_dictionary_order(
                proj, alphabet_profile=alphabet, limit_entries=limit
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/dictionary-overrides")
    def project_dictionary_overrides_get_endpoint() -> dict:
        proj = _project()
        return load_dictionary_overrides(proj)

    @app.post("/api/project/dictionary-overrides")
    def project_dictionary_overrides_post_endpoint(req: DictionaryOverrideRequest) -> dict:
        proj = _project()
        try:
            return update_dictionary_overrides(
                proj,
                action=req.action,
                page_id=req.page_id,
                line_id=req.line_id,
                settings=req.settings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/dictionary-qa")
    def project_dictionary_qa_endpoint(
        alphabet: str | None = Query(default=None),
        layout_mode: str | None = Query(default=None),
        numbering_mode: str | None = Query(default=None),
        allow_multi_alphabet: bool | None = Query(default=None),
        exclude_apparatus: bool | None = Query(default=None),
        limit: int = Query(default=300, ge=1, le=2000),
    ) -> dict:
        proj = _project()
        try:
            return audit_dictionary_quality(
                proj,
                alphabet_profile=alphabet,
                layout_mode=layout_mode,
                numbering_mode=numbering_mode,
                allow_multi_alphabet=allow_multi_alphabet,
                exclude_apparatus=exclude_apparatus,
                limit_entries=limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/dictionary-entries")
    def project_dictionary_entries_endpoint(
        alphabet: str | None = Query(default=None),
        dehyphenate: bool = Query(default=True),
        layout_mode: str | None = Query(default=None),
        exclude_apparatus: bool | None = Query(default=None),
        q: str = Query(default=""),
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> dict:
        proj = _project()
        try:
            from typolith.proofread.dictionary_overrides import resolve_effective_dictionary_options
            from typolith.storage.dictionary_cache import compute_dictionary_cache_key

            opts = resolve_effective_dictionary_options(
                proj,
                alphabet_profile=alphabet,
                layout_mode=layout_mode,
                exclude_apparatus=exclude_apparatus,
            )
            state_db = getattr(proj, "state_db", None)
            if state_db is not None and hasattr(state_db, "search_dictionary_cache"):
                cache_key = compute_dictionary_cache_key(
                    proj,
                    list(proj.manifest.pages),
                    opts,
                    dehyphenate=dehyphenate,
                )
                cached = state_db.search_dictionary_cache(cache_key, query=q, limit=limit)
                if cached is not None:
                    return cached

            parsed = parse_project_dictionary(
                proj,
                alphabet_profile=alphabet,
                dehyphenate=dehyphenate,
                layout_mode=layout_mode,
                exclude_apparatus=exclude_apparatus,
            )
            if state_db is not None and hasattr(state_db, "search_dictionary_cache"):
                cache_key = compute_dictionary_cache_key(
                    proj,
                    list(proj.manifest.pages),
                    opts,
                    dehyphenate=dehyphenate,
                )
                cached = state_db.search_dictionary_cache(cache_key, query=q, limit=limit)
                if cached is not None:
                    return cached
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

        def _fold(val: str) -> str:
            decomp = unicodedata.normalize("NFKD", unicodedata.normalize("NFC", val))
            return "".join(ch for ch in decomp if unicodedata.category(ch) != "Mn").lower()

        entries = parsed["entries"]
        q_norm = _fold(q.strip())
        if q_norm:
            filtered = [
                e
                for e in entries
                if q_norm in e["normalized_headword"]
                or any(q_norm in _fold(v) for v in e["variants"])
                or q_norm in _fold(e["raw_text"])
            ]
        else:
            filtered = entries

        total_matched = len(filtered)
        shown = filtered[:limit]
        return {
            **parsed,
            "query": q,
            "total_matched": total_matched,
            "truncated": max(0, total_matched - len(shown)),
            "entries": shown,
        }

    @app.post("/api/project/collate")
    def project_collate_endpoint(req: CollateRequest) -> Response:
        proj = _project()
        witnesses_data: list[dict] = []
        if req.include_current_project:
            witnesses_data.append(
                extract_witness_from_project(
                    proj,
                    siglum="A",
                    label=proj.manifest.name or "Base",
                    dehyphenate=True,
                )
            )
        try:
            for item in req.witnesses:
                sig = item.siglum.strip()
                if not sig:
                    raise ValueError("Witness siglum cannot be empty")
                witnesses_data.append(
                    extract_witness_from_text(
                        item.text,
                        siglum=sig,
                        label=item.label,
                    )
                )
            report = collate_witnesses(
                witnesses_data,
                base_siglum=req.base_siglum,
                mode=req.mode,
                conf_threshold=req.conf_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

        if req.export_format == "tei":
            xml_body = export_collation_tei_app(report)
            return Response(
                content=xml_body.encode("utf-8"),
                media_type="application/xml; charset=utf-8",
                headers={
                    "Content-Disposition": 'attachment; filename="collation.apparatus.tei.xml"'
                },
            )
        if req.export_format == "html":
            html_body = export_collation_html(report)
            return Response(
                content=html_body.encode("utf-8"),
                media_type="text/html; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="collation.html"'},
            )
        return JSONResponse(content=report)

    @app.get("/api/pages/{page_id}/dehyphenated")
    def page_dehyphenated_endpoint(
        page_id: str,
        cross_page: bool = Query(default=True),
    ) -> dict:
        proj = _project()
        try:
            page = proj.get_page(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        prev_page = None
        next_page = None
        if cross_page and page_id in proj.manifest.pages:
            idx = proj.manifest.pages.index(page_id)
            if idx > 0:
                prev_page = proj.get_page(proj.manifest.pages[idx - 1])
            if idx + 1 < len(proj.manifest.pages):
                next_page = proj.get_page(proj.manifest.pages[idx + 1])
        bw, bh = build_book_vocabulary(proj)
        return build_dehyphenated_page(
            page,
            prev_page=prev_page,
            next_page=next_page,
            book_words=bw,
            book_hyphenated=bh,
        )

    @app.get("/api/pages/{page_id}/note-links")
    def page_note_links_endpoint(page_id: str) -> dict:
        proj = _project()
        try:
            page = proj.get_page(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return link_page_notes(page)

    @app.get("/api/project/note-links")
    def project_note_links_endpoint() -> dict:
        proj = _project()
        return link_book_notes(proj)

    @app.get("/api/pages/{page_id}/tables")
    def page_tables_endpoint(page_id: str) -> dict:
        proj = _project()
        try:
            page = proj.get_page(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        rgb: Image.Image | None = None
        img_path = proj.effective_page_image_path(page_id)
        if img_path.is_file():
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.load()
        return extract_page_tables(page, image=rgb)

    @app.get("/api/pages/{page_id}/medieval-layout")
    def page_medieval_layout_endpoint(page_id: str) -> dict:
        proj = _project()
        try:
            return proj.analyze_medieval_layout(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/pages/{page_id}/tables/promote")
    def promote_table_endpoint(page_id: str, body: PromoteTableRequest) -> dict:
        proj = _project()
        try:
            return proj.promote_implicit_table(page_id, body.line_ids)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/tables")
    def project_tables_endpoint() -> dict:
        proj = _project()
        return extract_book_tables(proj)

    @app.get("/api/pages/{page_id}/preview")
    def page_preview_endpoint(
        page_id: str,
        format: Literal[
            "reprint-pdf",
            "pdf",
            "html-reader",
            "docx",
            "markdown",
            "tei-lex0",
            "tei",
            "alto",
            "pagexml",
        ] = Query(default="markdown"),
        dehyphenate: bool = Query(default=False),
    ) -> dict:
        proj = _project()
        try:
            return build_page_preview(
                proj, page_id=page_id, fmt=format, dehyphenate=dehyphenate
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/pages/{page_id}/detect-styles")
    def page_detect_styles_endpoint(
        page_id: str, body: DetectStylesRequest | None = None
    ) -> dict:
        proj = _project()
        req = body or DetectStylesRequest()
        try:
            return detect_page_styles(
                proj,
                page_id=page_id,
                analyze_visual=req.analyze_visual,
                apply=req.apply,
                use_neural=req.use_neural,
                use_book_grammar=req.use_book_grammar,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/book-lexicon")
    def project_book_lexicon_endpoint(
        min_verified_pages: int = Query(default=3, ge=1, le=500),
        min_count: int = Query(default=2, ge=1, le=100),
        min_precision: float = Query(default=0.85, gt=0.0, le=1.0),
        max_preview_matches: int = Query(default=120, ge=1, le=1000),
    ) -> dict:
        proj = _project()
        try:
            return learn_book_lexicon(
                proj,
                min_verified_pages=min_verified_pages,
                min_count=min_count,
                min_precision=min_precision,
                max_preview_matches=max_preview_matches,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/book-lexicon/apply")
    def apply_book_lexicon_endpoint(body: BookLexiconApplyRequest) -> dict:
        proj = _project()
        rules_list = (
            [(item.src, item.dst) for item in body.rules]
            if body.rules is not None
            else None
        )
        try:
            return apply_book_lexicon(
                proj,
                rules=rules_list,
                page_ids=body.page_ids,
                min_verified_pages=body.min_verified_pages,
                min_count=body.min_count,
                min_precision=body.min_precision,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/book-lm")
    def get_book_lm_endpoint(
        min_verified_pages: int = Query(default=5, ge=1, le=500),
    ) -> dict:
        proj = _project()
        return get_book_lm_status(proj, min_verified_pages=min_verified_pages)

    @app.post("/api/project/book-lm/train")
    def train_book_lm_endpoint(body: BookLmTrainRequest | None = None) -> dict:
        proj = _project()
        req = body or BookLmTrainRequest()
        try:
            return train_book_char_lm(
                proj,
                min_verified_pages=req.min_verified_pages,
                order=req.order,
                min_count=req.min_count,
                book_weight=req.book_weight,
                force=req.force,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/book-lm/toggle")
    def toggle_book_lm_endpoint(body: BookLmToggleRequest) -> dict:
        proj = _project()
        try:
            return set_book_lm_enabled(proj, enabled=body.enabled)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc

    @app.delete("/api/project/book-lm")
    def delete_book_lm_endpoint() -> dict:
        proj = _project()
        return delete_book_char_lm(proj)

    @app.get("/api/project/book-adapter")
    def get_book_adapter_endpoint(
        model_path: str | None = Query(default=None),
        min_verified_lines: int = Query(default=8, ge=1, le=500),
    ) -> dict:
        proj = _project()
        resolved_model = _resolve_default_or_explicit_model(model_path)
        return get_book_adapter_status(
            proj,
            model_path=resolved_model,
            min_verified_lines=min_verified_lines,
        )

    @app.post("/api/project/book-adapter/train")
    def train_book_adapter_endpoint(body: BookAdapterTrainRequest | None = None) -> dict:
        proj = _project()
        req = body or BookAdapterTrainRequest()
        resolved_model = _resolve_default_or_explicit_model(req.model_path)
        if resolved_model is None:
            raise HTTPException(status_code=400, detail="No local optical model installed")
        try:
            return train_book_optical_adapter(
                proj,
                model_path=resolved_model,
                backend=req.backend,
                device=req.device,
                power_mode=req.power_mode,
                min_verified_lines=req.min_verified_lines,
                max_lines=req.max_lines,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/book-adapter/toggle")
    def toggle_book_adapter_endpoint(body: BookAdapterToggleRequest) -> dict:
        proj = _project()
        try:
            return set_book_adapter_enabled(proj, enabled=body.enabled)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc

    @app.delete("/api/project/book-adapter")
    def delete_book_adapter_endpoint() -> dict:
        proj = _project()
        return delete_book_optical_adapter(proj)

    @app.post("/api/project/self-adapt")
    def self_adapt_book_endpoint(body: BookSelfAdaptRequest | None = None) -> dict:
        proj = _project()
        req = body or BookSelfAdaptRequest()
        resolved_model = _resolve_default_or_explicit_model(req.model_path)
        try:
            return run_book_self_adaptation(
                proj,
                model_path=resolved_model,
                backend=req.backend,
                device=req.device,
                power_mode=req.power_mode,
                train_optical=req.train_optical,
                train_lm=req.train_lm,
                refine_flagged=req.refine_flagged,
                page_ids=req.page_ids,
                review_strictness=req.review_strictness,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/eval/verified")
    def eval_verified_endpoint(body: EvalVerifiedRequest | None = None) -> dict:
        proj = _project()
        req = body or EvalVerifiedRequest()
        compare_path = (
            _resolve_installed_model(req.compare_model_path)
            if req.compare_model_path
            else None
        )
        try:
            return evaluate_verified_lines(
                proj,
                scope=req.scope,
                page_id=req.page_id,
                compare_model_path=compare_path,
                power_mode=req.power_mode,
                rubric_preprocess=req.rubric_preprocess,
                normalize_dark=req.normalize_dark,
                restore_scan=req.restore_scan,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/eval/reference")
    def eval_reference_endpoint(body: EvalReferenceRequest) -> dict:
        proj = _project()
        mpath = _resolve_installed_model(body.model_path) if body.model_path else None
        try:
            return evaluate_against_reference(
                proj,
                page_id=body.page_id,
                reference_text=body.reference_text,
                reference_format=body.reference_format,
                model_path=mpath,
                dehyphenate=body.dehyphenate,
                power_mode=body.power_mode,
                rubric_preprocess=body.rubric_preprocess,
                normalize_dark=body.normalize_dark,
                restore_scan=body.restore_scan,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/eval/compare-models")
    def eval_compare_models_endpoint(body: EvalCompareModelsRequest) -> dict:
        proj = _project()
        path_a = _resolve_installed_model(body.model_a_path)
        path_b = _resolve_installed_model(body.model_b_path)
        try:
            return compare_models_ab(
                proj,
                page_id=body.page_id,
                model_a_path=path_a,
                model_b_path=path_b,
                only_disagreements=body.only_disagreements,
                power_mode=body.power_mode,
                rubric_preprocess=body.rubric_preprocess,
                normalize_dark=body.normalize_dark,
                restore_scan=body.restore_scan,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/import-hypotheses")
    def import_hypotheses_endpoint(body: ImportHypothesesRequest) -> dict:
        proj = _project()
        return proj.import_hypotheses_tsv(
            body.tsv_text,
            source=body.source,
            model_id=body.model_id,
            flag_disagree=body.flag_disagree,
        )

    @app.get("/api/train-preview")
    def train_preview_endpoint(
        val_ratio: float = Query(default=0.15, gt=0.0, lt=0.8),
        only_verified: bool = Query(default=True),
    ) -> dict:
        proj = _project()
        return proj.train_split_preview(val_ratio=val_ratio, only_verified=only_verified)

    @app.put("/api/pages/{page_id}/snapshot")
    def restore_page_snapshot(page_id: str, body: PageSnapshotRequest) -> dict:
        proj = _project()
        try:
            page = proj.restore_page_regions(page_id=page_id, regions=body.regions, status=body.status)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {"page": page.model_dump(), "stats": proj.index.get_stats()}

    @app.get("/api/pages")
    def list_pages() -> list[dict]:
        proj = _project()
        items = proj.index.list_pages()
        for item in items:
            pid = str(item.get("id", ""))
            if pid:
                try:
                    item["enhanced_mode"] = proj.page_enhance_info(pid).get("mode")
                except (KeyError, FileNotFoundError):
                    item["enhanced_mode"] = None
        return items

    @app.get("/api/pages/{page_id}/scan-status")
    def get_page_scan_status(page_id: str) -> dict:
        proj = _project()
        try:
            return proj.analyze_page_quality(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc

    @app.post("/api/pages/{page_id}/enhance")
    def enhance_page_endpoint(page_id: str, body: EnhancePageRequest) -> dict:
        proj = _project()
        try:
            if body.mode == "off":
                proj.clear_page_enhancement(page_id)
                res = proj.analyze_page_quality(page_id)
                return res
            else:
                proj.enhance_page(page_id, mode=body.mode, power_mode=body.power_mode)
                res = proj.analyze_page_quality(page_id)
                if proj.last_runtime_info is not None:
                    res["runtime"] = proj.last_runtime_info
                return res
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/pages/{page_id}/geometry")
    def get_page_geometry_endpoint(page_id: str) -> dict:
        proj = _project()
        try:
            return proj.analyze_page_geometry(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc

    @app.post("/api/pages/{page_id}/geometry/apply")
    def apply_page_geometry_endpoint(page_id: str, body: RectifyGeometryRequest) -> dict:
        proj = _project()
        try:
            return proj.rectify_page_geometry(
                page_id,
                mode=body.mode,
                deskew=body.deskew,
                dewarp=body.dewarp,
                perspective=body.perspective,
                cleanup_shadows=body.cleanup_shadows,
                suppress_bleedthrough=body.suppress_bleedthrough,
                manual_quad=body.manual_quad,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/pages/{page_id}/geometry/revert")
    def revert_page_geometry_endpoint(page_id: str) -> dict:
        proj = _project()
        try:
            return proj.revert_page_geometry(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/geometry/apply-all")
    def apply_book_geometry_endpoint(body: RectifyBookGeometryRequest) -> dict:
        proj = _project()
        try:
            return proj.rectify_book_geometry(
                page_ids=body.page_ids,
                mode=body.mode,
                deskew=body.deskew,
                dewarp=body.dewarp,
                perspective=body.perspective,
                cleanup_shadows=body.cleanup_shadows,
                suppress_bleedthrough=body.suppress_bleedthrough,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/geometry/jobs")
    def start_book_geometry_job_endpoint(body: RectifyBookGeometryRequest) -> dict:
        proj = _project()
        try:
            job = geometry_jobs.start_job(
                proj,
                page_ids=body.page_ids,
                mode=body.mode,
                deskew=body.deskew,
                dewarp=body.dewarp,
                perspective=body.perspective,
                cleanup_shadows=body.cleanup_shadows,
                suppress_bleedthrough=body.suppress_bleedthrough,
            )
            return {"job": job}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/geometry/jobs/active")
    def get_active_book_geometry_job_endpoint() -> dict:
        return {"job": geometry_jobs.get_active_job()}

    @app.get("/api/project/geometry/jobs/{job_id}")
    def get_book_geometry_job_endpoint(job_id: str) -> dict:
        job = geometry_jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Geometry job '{job_id}' not found")
        return {"job": job}

    @app.post("/api/project/geometry/jobs/{job_id}/cancel")
    def cancel_book_geometry_job_endpoint(job_id: str) -> dict:
        job = geometry_jobs.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Geometry job '{job_id}' not found")
        return {"job": job}

    @app.get("/api/pages/{page_id}")
    def get_page(page_id: str) -> dict:
        proj = _project()
        try:
            page = proj.get_page(page_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return page.model_dump()

    @app.delete("/api/pages/{page_id}")
    def delete_page_endpoint(page_id: str) -> dict:
        proj = _project()
        try:
            return proj.delete_page(page_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/pages/delete")
    def delete_pages_endpoint(body: DeletePagesRequest) -> dict:
        proj = _project()
        try:
            return proj.delete_pages(body.page_ids)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.put("/api/pages/{page_id}/lines/{line_id}")
    def update_line(page_id: str, line_id: str, body: LineUpdateRequest) -> dict:
        proj = _project()
        try:
            line = proj.update_line(
                page_id=page_id,
                line_id=line_id,
                text=body.text,
                status=body.status,
                styles=body.styles,
                review_spans=body.review_spans,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return {"line": line.model_dump(), "stats": proj.index.get_stats()}

    @app.post("/api/pages/{page_id}/lines/{line_id}/revert-lexical-edit")
    def revert_line_lexical_edit_endpoint(
        page_id: str,
        line_id: str,
        body: RevertLexicalEditRequest | None = None,
    ) -> dict:
        proj = _project()
        edit_index = body.edit_index if body is not None else None
        try:
            line = proj.revert_line_lexical_edit(
                page_id=page_id,
                line_id=line_id,
                edit_index=edit_index,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {"line": line.model_dump(), "stats": proj.index.get_stats()}

    @app.put("/api/pages/{page_id}/lines/{line_id}/geometry")
    def update_line_geometry(page_id: str, line_id: str, body: GeometryUpdateRequest) -> dict:
        proj = _project()
        try:
            line = proj.update_line_geometry(
                page_id=page_id,
                line_id=line_id,
                polygon=body.polygon,
                baseline=body.baseline,
                raise_top_delta=body.raise_top_delta,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": proj.get_page(page_id).model_dump(),
            "line": line.model_dump(),
            "stats": proj.index.get_stats(),
        }

    @app.post("/api/pages/{page_id}/lines")
    def add_line_endpoint(page_id: str, body: AddLineRequest) -> dict:
        proj = _project()
        try:
            line = proj.add_line(
                page_id=page_id,
                polygon=body.polygon,
                baseline=body.baseline,
                text=body.text,
                region_id=body.region_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": proj.get_page(page_id).model_dump(),
            "line": line.model_dump(),
            "stats": proj.index.get_stats(),
        }

    @app.delete("/api/pages/{page_id}/lines/{line_id}")
    def delete_line_endpoint(page_id: str, line_id: str) -> dict:
        proj = _project()
        try:
            page = proj.delete_line(page_id=page_id, line_id=line_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return {"page": page.model_dump(), "stats": proj.index.get_stats()}

    @app.post("/api/pages/{page_id}/lines/{line_id}/split")
    def split_line_endpoint(
        page_id: str,
        line_id: str,
        body: SplitLineRequest | None = None,
    ) -> dict:
        proj = _project()
        req = body or SplitLineRequest()
        try:
            page, first_line, second_line = proj.split_line(
                page_id=page_id,
                line_id=line_id,
                axis=req.axis,
                split_pos=req.split_pos,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": page.model_dump(),
            "first_line": first_line.model_dump(),
            "second_line": second_line.model_dump(),
            "stats": proj.index.get_stats(),
        }

    @app.post("/api/pages/{page_id}/lines/{line_id}/merge")
    def merge_line_endpoint(
        page_id: str,
        line_id: str,
        body: MergeLineRequest | None = None,
    ) -> dict:
        proj = _project()
        req = body or MergeLineRequest()
        try:
            page, merged = proj.merge_lines(
                page_id=page_id,
                line_id=line_id,
                target_line_id=req.target_line_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": page.model_dump(),
            "line": merged.model_dump(),
            "stats": proj.index.get_stats(),
        }

    @app.post("/api/pages/{page_id}/lines/{line_id}/reorder")
    def reorder_line_endpoint(page_id: str, line_id: str, body: ReorderLineRequest) -> dict:
        proj = _project()
        try:
            page = proj.reorder_line(
                page_id=page_id,
                line_id=line_id,
                direction=body.direction,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {"page": page.model_dump(), "stats": proj.index.get_stats()}

    @app.put("/api/pages/{page_id}/lines/{line_id}/region-type")
    def update_line_region_type_endpoint(
        page_id: str,
        line_id: str,
        body: RegionTypeUpdateRequest,
    ) -> dict:
        proj = _project()
        try:
            page, line = proj.update_line_region_type(
                page_id=page_id,
                line_id=line_id,
                region_type=body.region_type,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": page.model_dump(),
            "line": line.model_dump(),
            "stats": proj.index.get_stats(),
        }

    @app.put("/api/pages/{page_id}/regions/{region_id}")
    def update_region_endpoint(
        page_id: str,
        region_id: str,
        body: RegionUpdateRequest,
    ) -> dict:
        proj = _project()
        try:
            page, region = proj.update_region(
                page_id=page_id,
                region_id=region_id,
                polygon=body.polygon,
                region_type=body.region_type,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": page.model_dump(),
            "region": region.model_dump(),
            "stats": proj.index.get_stats(),
        }

    @app.post("/api/pages/{page_id}/regions/reorder")
    def reorder_regions_endpoint(
        page_id: str,
        body: ReorderRegionsRequest,
    ) -> dict:
        proj = _project()
        try:
            page = proj.reorder_regions(
                page_id=page_id,
                region_order=body.region_order,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": page.model_dump(),
            "stats": proj.index.get_stats(),
        }

    @app.put("/api/pages/{page_id}/layout")
    def apply_layout_patch_endpoint(
        page_id: str,
        body: LayoutPatchRequest,
    ) -> dict:
        proj = _project()
        try:
            page, summary = proj.apply_layout_patch(
                page_id=page_id,
                region_updates=(
                    [u.model_dump() for u in body.region_updates]
                    if body.region_updates is not None
                    else None
                ),
                line_updates=(
                    [u.model_dump() for u in body.line_updates]
                    if body.line_updates is not None
                    else None
                ),
                region_order=body.region_order,
                line_order=body.line_order,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {
            "page": page.model_dump(),
            "summary": summary,
            "stats": proj.index.get_stats(),
        }

    @app.post("/api/pages/{page_id}/verify-all")
    def verify_all_endpoint(page_id: str, body: VerifyAllRequest | None = None) -> dict:
        proj = _project()
        req = body or VerifyAllRequest()
        try:
            page, updated = proj.verify_page_lines(
                page_id=page_id,
                include_flagged=req.include_flagged,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return {
            "page": page.model_dump(),
            "updated": updated,
            "stats": proj.index.get_stats(),
        }

    @app.post("/api/replace")
    def replace_endpoint(body: ReplaceRequest) -> dict:
        proj = _project()
        try:
            return proj.find_and_replace(
                find=body.find,
                replace=body.replace,
                regex=body.regex,
                case_sensitive=body.case_sensitive,
                scope=body.scope,
                page_id=body.page_id,
                include_verified=body.include_verified,
                dry_run=body.dry_run,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/pages/{page_id}/image")
    def get_page_image(
        page_id: str,
        view: Literal["auto", "original", "enhanced", "archival"] = Query(default="auto"),
    ) -> FileResponse:
        proj = _project()
        try:
            if view == "archival":
                chosen_path = proj.archival_page_image_path(page_id)
            else:
                orig_path = proj.page_image_path(page_id)
                enh_path = proj.enhanced_image_path(page_id)
                chosen_path = orig_path if (view == "original" or enh_path is None) else enh_path
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        if not chosen_path.is_file():
            raise HTTPException(status_code=404, detail=f"Image file missing: {chosen_path}")
        return FileResponse(chosen_path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/pages/{page_id}/thumb")
    def get_page_thumb(
        page_id: str,
        request: Request,
        max_width: int = Query(default=180, ge=60, le=400),
    ) -> Response:
        proj = _project()
        try:
            eff_path = proj.effective_page_image_path(page_id)
            st = eff_path.stat()
            enh_flag = 1 if proj.enhanced_image_path(page_id) is not None else 0
            etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}-{max_width}-{enh_flag}"'
            headers = {"Cache-Control": "no-cache", "ETag": etag}
            if_none_match = request.headers.get("if-none-match", "")
            if if_none_match:
                tags = [t.strip() for t in if_none_match.split(",")]
                if etag in tags or f"W/{etag}" in tags or "*" in tags:
                    return Response(status_code=304, headers=headers)
            png_bytes = proj.page_thumbnail_png(page_id=page_id, max_width=max_width)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers=headers,
        )

    @app.get("/api/pages/{page_id}/lines/{line_id}/crop")
    def get_line_crop(
        page_id: str,
        line_id: str,
        pad: int = Query(default=8, ge=0, le=64),
        view: Literal["auto", "original", "enhanced"] = Query(default="auto"),
    ) -> Response:
        proj = _project()
        try:
            png_bytes = proj.crop_line_png(page_id=page_id, line_id=line_id, pad=pad, view=view)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return Response(content=png_bytes, media_type="image/png")

    @app.get("/api/pages/{page_id}/lines/{line_id}/word-crop")
    def get_word_crop(
        page_id: str,
        line_id: str,
        start: int = Query(ge=0),
        end: int = Query(gt=0),
        pad_x: int = Query(default=14, ge=0, le=64),
        pad_y: int = Query(default=8, ge=0, le=64),
        view: Literal["auto", "original", "enhanced"] = Query(default="auto"),
    ) -> Response:
        proj = _project()
        if end <= start:
            raise HTTPException(status_code=400, detail="end must be greater than start")
        try:
            png_bytes = proj.crop_word_png(
                page_id=page_id,
                line_id=line_id,
                start=start,
                end=end,
                pad_x=pad_x,
                pad_y=pad_y,
                view=view,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        return Response(content=png_bytes, media_type="image/png")

    @app.get("/api/search")
    def search_lines(
        q: str = Query(default=""),
        status: str | None = Query(default=None),
        mode: Literal["diplomatic", "modern", "both"] = Query(default="both"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        proj = _project()
        items = proj.index.search_lines(
            query=q,
            status=status,
            limit=limit,
            offset=offset,
            mode=mode,
            script_profile=proj.manifest.script_profile,
        )
        return {"items": items, "count": len(items), "mode": mode}

    @app.get("/api/next-flagged")
    def next_flagged(
        after_page_id: str | None = Query(default=None),
        after_line_id: str | None = Query(default=None),
        sort: Literal["order", "worst"] = Query(default="order"),
    ) -> dict:
        proj = _project()
        nxt = proj.index.next_flagged_line(
            after_page_id=after_page_id,
            after_line_id=after_line_id,
            sort=sort,
        )
        return {"item": nxt}

    @app.post("/api/import")
    def import_source(body: ImportRequest) -> dict:
        proj = _project()
        src = Path(body.source_path)
        try:
            pages = proj.import_source(
                src,
                dpi=body.dpi,
                split_spreads=body.split_spreads,
                reading_direction=body.reading_direction,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {"imported": [p.id for p in pages], "stats": proj.index.get_stats()}

    @app.post("/api/import-iiif")
    async def import_iiif_manifest(body: ImportIIIFRequest) -> dict:
        proj = _project()
        try:
            res = await run_in_threadpool(
                proj.import_iiif,
                body.source,
                page_range=body.page_range,
                max_pages=body.max_pages,
                max_width=body.max_width,
                split_spreads=body.split_spreads,
                reading_direction=body.reading_direction,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=_exc_message(exc)) from exc
        return {**res, "stats": proj.index.get_stats()}

    @app.post("/api/upload")
    async def upload_files(
        files: list[UploadFile] = File(...),
        dpi: int = Form(default=300),
        mark_verified: bool = Form(default=False),
        split_spreads: bool = Form(default=False),
        reading_direction: Literal["ltr", "rtl"] = Form(default="ltr"),
    ) -> dict:
        proj = _project()
        payloads: list[tuple[str, bytes]] = []
        budget = [0]
        for f in files:
            data = await _read_capped(f, budget)
            payloads.append((f.filename or "upload.bin", data))
        try:
            pages = await run_in_threadpool(
                proj.import_uploaded_files,
                payloads,
                dpi=dpi,
                mark_verified=mark_verified,
                split_spreads=split_spreads,
                reading_direction=reading_direction,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {"imported": [p.id for p in pages], "stats": proj.index.get_stats()}

    @app.post("/api/project/split-spreads")
    def project_split_spreads_endpoint(body: SplitSpreadsRequest | None = None) -> dict:
        proj = _project()
        req = body or SplitSpreadsRequest()
        try:
            return proj.split_spreads(
                page_ids=req.page_ids,
                dry_run=req.dry_run,
                force=req.force,
                split_x=req.split_x,
                min_aspect=req.min_aspect,
                reading_direction=req.reading_direction,
                overlap_px=req.overlap_px,
                overwrite_verified=req.overwrite_verified,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/reindex")
    def reindex_project() -> dict:
        proj = _project()
        res = proj.reindex()
        return {"reindexed": res, "stats": proj.index.get_stats()}

    @app.post("/api/models/upload")
    async def upload_model_files(
        files: list[UploadFile] = File(...),
        scope: Literal["shared", "project"] = Form(default="shared"),
        overwrite: bool = Form(default=False),
    ) -> dict:
        budget = [0]
        raws: list[tuple[str, bytes]] = []
        for f in files:
            raws.append((f.filename or "", await _read_capped(f, budget)))

        allowed_model_suffixes = (".onnx", ".safetensors", ".mlmodel")
        sidecar_suffix = ".typolith-model.json"
        target_dir = repo_models_dir if scope == "shared" else proj_models_dir

        def _stage_and_write() -> list[str]:
            staged: dict[str, bytes] = {}
            staged_bytes = 0
            for filename, raw in raws:
                fname = Path(filename.replace("\\", "/")).name
                if not fname or fname.startswith("."):
                    continue
                low = fname.lower()
                if low.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                            infos = zf.infolist()
                            if len(infos) > MAX_ZIP_ENTRIES:
                                raise HTTPException(
                                    status_code=400,
                                    detail=f"ZIP archive has too many entries (max {MAX_ZIP_ENTRIES})",
                                )
                            if sum(i.file_size for i in infos) > MAX_ZIP_UNCOMPRESSED_BYTES:
                                raise HTTPException(
                                    status_code=413, detail="ZIP uncompressed size exceeds 512 MiB limit"
                                )
                            for info in infos:
                                if info.is_dir():
                                    continue
                                norm_name = info.filename.replace("\\", "/")
                                parts = [p for p in norm_name.split("/") if p]
                                if not parts or "__MACOSX" in parts:
                                    continue
                                base = parts[-1]
                                if not base or base.startswith(".") or base in {".", ".."}:
                                    continue
                                base_low = base.lower()
                                if base_low.endswith(allowed_model_suffixes) or base_low.endswith(sidecar_suffix):
                                    staged_bytes += info.file_size
                                    if staged_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
                                        raise HTTPException(
                                            status_code=413, detail="Staged model files exceed 512 MiB limit"
                                        )
                                    staged[base] = zf.read(info)
                    except zipfile.BadZipFile as exc:
                        raise HTTPException(status_code=400, detail="Invalid ZIP archive") from exc
                elif low.endswith(allowed_model_suffixes) or low.endswith(sidecar_suffix):
                    staged[fname] = raw
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Unsupported model file '{fname}'. "
                            "Select .onnx + .typolith-model.json, a .zip archive, .safetensors, or .mlmodel."
                        ),
                    )

            if not staged:
                raise HTTPException(
                    status_code=400,
                    detail="No supported model files found (.onnx + .typolith-model.json, .zip, .safetensors, .mlmodel)",
                )

            for name, data in staged.items():
                if name.lower().endswith(sidecar_suffix):
                    try:
                        OnnxModelMeta.model_validate_json(data.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Invalid model metadata '{name}': {exc}",
                        ) from exc

            for name in staged:
                if name.lower().endswith(".onnx"):
                    stem = Path(name).stem
                    cand1 = f"{stem}{sidecar_suffix}"
                    cand2 = f"{name}{sidecar_suffix}"
                    has_sidecar = (
                        cand1 in staged
                        or cand2 in staged
                        or (target_dir / cand1).is_file()
                        or (target_dir / cand2).is_file()
                    )
                    if not has_sidecar:
                        raise HTTPException(
                            status_code=400,
                            detail=f"ONNX model '{name}' requires sidecar '{cand1}'. Select both files together.",
                        )

            if not overwrite:
                existing = sorted(n for n in staged if (target_dir / n).exists())
                if existing:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Model files already exist: {', '.join(existing)}. Pass overwrite=true to replace.",
                    )

            target_dir.mkdir(parents=True, exist_ok=True)
            for name, data in staged.items():
                if name.lower().endswith(sidecar_suffix):
                    (target_dir / name).write_bytes(data)
            for name, data in staged.items():
                if not name.lower().endswith(sidecar_suffix):
                    (target_dir / name).write_bytes(data)
            return sorted(staged.keys())

        saved_files = await run_in_threadpool(_stage_and_write)
        uploaded = [
            str((target_dir / name).resolve())
            for name in saved_files
            if name.lower().endswith(allowed_model_suffixes)
        ]
        return {
            "uploaded": uploaded,
            "saved_files": saved_files,
            "scope": scope,
            "local_models": _discover_local_models(),
        }

    @app.post("/api/models/import-kraken")
    async def import_kraken_model_endpoint(
        file: UploadFile = File(...),
        scope: Literal["shared", "project"] = Form(default="shared"),
        overwrite: bool = Form(default=False),
        model_name: str = Form(default=""),
    ) -> dict:
        budget = [0]
        raw = await _read_capped(file, budget)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded Kraken checkpoint file is empty.")

        fname = Path((file.filename or "").replace("\\", "/")).name
        if not fname.lower().endswith((".mlmodel", ".safetensors")):
            raise HTTPException(
                status_code=400,
                detail="Unsupported Kraken checkpoint format. Select a .mlmodel or .safetensors file.",
            )

        suffix = Path(fname).suffix.lower()
        raw_stem = model_name.strip() or Path(fname).stem
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("._-") or "kraken_model"

        target_dir = repo_models_dir if scope == "shared" else proj_models_dir
        dest_onnx = target_dir / f"{safe_stem}.onnx"
        dest_meta = target_dir / f"{safe_stem}.typolith-model.json"
        if not overwrite and (dest_onnx.exists() or dest_meta.exists()):
            raise HTTPException(
                status_code=409,
                detail=f"Model '{safe_stem}' already exists. Pass overwrite=true to replace.",
            )

        def _convert_and_install() -> dict:
            with tempfile.TemporaryDirectory(prefix="typolith_kraken_import_") as tmp_str:
                tmp_dir = Path(tmp_str)
                tmp_weights = tmp_dir / f"{safe_stem}{suffix}"
                tmp_weights.write_bytes(raw)
                staged_onnx_target = tmp_dir / f"{safe_stem}.onnx"

                try:
                    out_onnx, out_meta = export_onnx_engine.export_kraken_to_onnx(
                        tmp_weights,
                        staged_onnx_target,
                    )
                except (RuntimeError, ImportError) as exc:
                    msg = _exc_message(exc)
                    low_msg = msg.lower()
                    if any(
                        tok in low_msg
                        for tok in (
                            "requires pytorch",
                            "requires torch",
                            "not installed",
                            "no module named",
                            "torch",
                            "kraken",
                            "onnx",
                        )
                    ):
                        raise HTTPException(
                            status_code=422,
                            detail=f"Kraken-to-ONNX conversion requires optional dependencies (torch, kraken, onnx): {msg}",
                        ) from exc
                    raise HTTPException(status_code=400, detail=msg) from exc
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

                out_onnx_path = Path(out_onnx)
                out_meta_path = Path(out_meta)
                if not out_onnx_path.is_file() or not out_meta_path.is_file():
                    raise HTTPException(
                        status_code=500,
                        detail="ONNX conversion completed without producing model and metadata files.",
                    )

                try:
                    meta_payload = json.loads(out_meta_path.read_text(encoding="utf-8"))
                    meta_payload["model_id"] = safe_stem
                    OnnxModelMeta.model_validate(meta_payload)
                except (UnicodeDecodeError, ValueError, TypeError) as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Generated ONNX metadata is invalid: {exc}",
                    ) from exc

                target_dir.mkdir(parents=True, exist_ok=True)
                stamp = f"{os.getpid()}.{time.time_ns()}"
                tmp_dest_meta = target_dir / f".{dest_meta.name}.{stamp}.tmp"
                tmp_dest_onnx = target_dir / f".{dest_onnx.name}.{stamp}.tmp"
                try:
                    tmp_dest_meta.write_text(
                        json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    shutil.copyfile(out_onnx_path, tmp_dest_onnx)
                    os.replace(tmp_dest_meta, dest_meta)
                    os.replace(tmp_dest_onnx, dest_onnx)
                except Exception:
                    for leftover in (tmp_dest_meta, tmp_dest_onnx):
                        try:
                            if leftover.exists():
                                leftover.unlink()
                        except OSError:
                            pass
                    raise

                return meta_payload

        meta_payload = await run_in_threadpool(_convert_and_install)
        local_models = _discover_local_models()
        registry = load_model_registry(proj_models_dir, repo_models_dir, local_models)
        return {
            "converted": str(dest_onnx.resolve()),
            "meta_path": str(dest_meta.resolve()),
            "model_id": safe_stem,
            "alphabet_size": len(meta_payload.get("alphabet", [])),
            "input_height": int(meta_payload.get("input_height", 0)),
            "channels": int(meta_payload.get("channels", 1)),
            "scope": scope,
            "local_models": local_models,
            "registry": registry.model_dump(),
        }

    @app.post("/api/models/catalog/refresh")
    async def refresh_model_catalog_endpoint() -> dict:
        def _refresh() -> dict:
            local_models = _discover_local_models()
            proj_profile = ""
            try:
                proj_profile = _project().manifest.script_profile
            except HTTPException:
                pass
            result = refresh_model_registry(
                proj_models_dir,
                repo_models_dir,
                local_models,
                transport=getattr(installer, "_transport", None),
            )
            ordered = _sort_models_for_profile(local_models, result.registry, proj_profile)
            return {
                "registry": result.registry.model_dump(),
                "local_models": ordered,
                "source": result.source,
                "checked_at": result.checked_at,
                "cached": result.cached,
                "error": result.error,
            }

        return await run_in_threadpool(_refresh)

    @app.post("/api/models/install")
    def install_model_endpoint(body: InstallModelRequest) -> dict:
        local_models = _discover_local_models()
        registry = load_model_registry(proj_models_dir, repo_models_dir, local_models)
        entry = next((m for m in registry.models if m.id == body.model_id), None)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model '{body.model_id}' not found in registry")
        target_dir = repo_models_dir if body.scope == "shared" else proj_models_dir
        try:
            job = installer.start_install(entry, target_dir=target_dir, scope=body.scope)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return {"job": job.model_dump()}

    @app.get("/api/models/install/{job_id}")
    def get_install_job_endpoint(job_id: str) -> dict:
        job = installer.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Install job '{job_id}' not found")
        payload: dict = {"job": job.model_dump()}
        if job.status == "installed":
            local_models = _discover_local_models()
            registry = load_model_registry(proj_models_dir, repo_models_dir, local_models)
            payload["local_models"] = local_models
            payload["registry"] = registry.model_dump()
        return payload

    # ---------------------------------------------------------------- packs

    def _scope_dirs(scope: str) -> tuple[Path, Path]:
        mdir = repo_models_dir if scope == "shared" else proj_models_dir
        return mdir, mdir / "packs"

    @app.get("/api/packs")
    def list_packs_endpoint() -> dict:
        out: list[dict] = []
        for scope in ("project", "shared"):
            _, pdir = _scope_dirs(scope)
            for rec in list_installed_packs(pdir):
                out.append({**rec, "scope": scope})
        return {"packs": out}

    @app.post("/api/packs/install")
    async def install_pack_endpoint(
        file: UploadFile = File(...),
        scope: Literal["shared", "project"] = Form(default="shared"),
        overwrite: bool = Form(default=False),
    ) -> dict:
        data = await _read_capped(file, [0])
        mdir, pdir = _scope_dirs(scope)

        def _do() -> dict:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td) / "upload.typolith-pack"
                tmp.write_bytes(data)
                return install_pack(tmp, mdir, pdir, overwrite=overwrite)

        try:
            rec = await run_in_threadpool(_do)
        except PackError as exc:
            msg = _exc_message(exc)
            code = 409 if "already" in msg.lower() or "exists" in msg.lower() else 400
            raise HTTPException(status_code=code, detail=msg) from exc
        return {"installed": rec, "scope": scope, "local_models": _discover_local_models()}

    @app.post("/api/packs/export")
    def export_pack_endpoint(body: PackExportRequest) -> Response:
        raw = body.model_id_or_path.strip()
        if not raw:
            raise HTTPException(status_code=400, detail="model_id_or_path is required")
        model_id = Path(raw).stem if ("/" in raw or "\\" in raw or raw.lower().endswith(".onnx")) else raw
        if "/" in raw or "\\" in raw:
            mdir = _resolve_installed_model(raw).parent
        else:
            scopes = [body.scope] if body.scope else ["project", "shared"]
            mdir = None
            for sc in scopes:
                cand_dir, _ = _scope_dirs(sc)
                if (cand_dir / f"{model_id}.onnx").is_file():
                    mdir = cand_dir
                    break
            if mdir is None:
                raise HTTPException(status_code=404, detail=f"Installed model '{model_id}' not found")
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "export.typolith-pack"
            try:
                manifest = export_installed_model_as_pack(
                    model_id,
                    mdir,
                    out_file,
                    name=body.title,
                    version=body.version,
                    description=body.description,
                )
            except PackError as exc:
                raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
            payload = out_file.read_bytes()
        fname_id = re.sub(r"[^A-Za-z0-9._-]+", "-", body.pack_id or manifest["id"]).strip("-") or manifest["id"]
        return Response(
            content=payload,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{fname_id}.typolith-pack"'},
        )

    @app.delete("/api/packs/{pack_id}")
    def uninstall_pack_endpoint(
        pack_id: str,
        scope: Literal["shared", "project"] = Query(default="shared"),
    ) -> dict:
        mdir, pdir = _scope_dirs(scope)
        try:
            res = uninstall_pack(pack_id, mdir, pdir)
        except PackError as exc:
            msg = _exc_message(exc)
            raise HTTPException(status_code=404 if "not installed" in msg.lower() else 400, detail=msg) from exc
        return {"uninstalled": res, "scope": scope, "local_models": _discover_local_models()}

    # ------------------------------------------------- missed text & completeness

    @app.get("/api/project/missed-text")
    def project_missed_text_endpoint(
        page_id: str | None = Query(default=None),
        force: bool = Query(default=False),
        is_dictionary: bool | None = Query(default=None),
    ) -> dict:
        proj = _project()
        try:
            return scan_project_missed_text(
                proj, page_id=page_id, force=force, is_dictionary=is_dictionary
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/missed-text/scan")
    def scan_missed_text_endpoint(body: MissedTextScanRequest | None = None) -> dict:
        proj = _project()
        req = body or MissedTextScanRequest()
        try:
            return scan_project_missed_text(
                proj, page_id=req.page_id, force=req.force, is_dictionary=req.is_dictionary
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/pages/{page_id}/missed-text/crop")
    def missed_text_crop_endpoint(
        page_id: str,
        x0: int = Query(...),
        y0: int = Query(...),
        x1: int = Query(...),
        y1: int = Query(...),
        pad: int = Query(default=18, ge=0, le=120),
    ) -> Response:
        proj = _project()
        try:
            png = render_missed_text_crop_png(proj, page_id, (x0, y0, x1, y1), pad=pad)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        return Response(
            content=png, media_type="image/png", headers={"Cache-Control": "no-store"}
        )

    @app.post("/api/project/missed-text/action")
    def missed_text_action_endpoint(body: MissedTextActionRequest) -> dict:
        proj = _project()
        model_path_resolved = (
            str(_resolve_installed_model(body.model_path))
            if body.model_path and body.run_ocr
            else body.model_path
        )
        try:
            return apply_missed_text_decision(
                proj,
                card_id=body.card_id,
                card=body.card,
                action=body.action,
                apply_to_group=body.apply_to_group,
                run_ocr=body.run_ocr,
                model_path=model_path_resolved,
                device=body.device,
                power_mode=body.power_mode,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.get("/api/project/completeness")
    def project_completeness_endpoint(scan: bool = Query(default=True)) -> dict:
        proj = _project()
        try:
            return get_project_completeness(proj, include_scan=scan)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc

    @app.get("/api/project/field-gate")
    def project_field_gate_endpoint(
        page_id: str | None = Query(default=None),
        blur_threshold: float = Query(default=45.0),
        near_dup_hamming: int = Query(default=4, ge=0),
        max_side: int = Query(default=1024, ge=64),
    ) -> dict:
        proj = _project()
        try:
            return scan_project_field_gate(
                proj,
                page_id=page_id,
                blur_threshold=blur_threshold,
                near_dup_hamming=near_dup_hamming,
                max_side=max_side,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    @app.post("/api/project/field-gate/scan")
    def scan_field_gate_endpoint(body: FieldGateScanRequest | None = None) -> dict:
        proj = _project()
        req = body or FieldGateScanRequest()
        try:
            return scan_project_field_gate(
                proj,
                page_id=req.page_id,
                blur_threshold=req.blur_threshold,
                near_dup_hamming=req.near_dup_hamming,
                max_side=req.max_side,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    # ------------------------------------------------- quality audit, quires

    @app.get("/api/project/quality-audit", response_model=None)
    def quality_audit_endpoint(format: Literal["json", "html"] = Query(default="json")):
        proj = _project()
        report = audit_project_quality(proj)
        if format == "html":
            return HTMLResponse(render_quality_audit_html(report))
        return report

    @app.post("/api/project/quires/split")
    def quires_split_endpoint(body: QuireSplitRequest) -> dict:
        proj = _project()
        out_root = _confine_path(body.out_dir, "out_dir")
        if not body.out_dir.strip():
            raise HTTPException(status_code=400, detail="out_dir is required")
        try:
            res = split_project_into_quires(proj, out_root, quire_size=body.pages_per_quire)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc
        if body.editors:
            for i, q in enumerate(res.get("quires", [])):
                q["editor"] = body.editors[i % len(body.editors)]
        return res

    @app.post("/api/project/quires/merge")
    def quires_merge_endpoint(body: QuireMergeRequest) -> dict:
        proj = _project()
        quire_dir = _confine_path(body.quire_path, "quire_path")
        try:
            return merge_quire_into_project(
                proj,
                quire_dir,
                editor=body.editor,
                strategy="theirs" if body.prefer_incoming_on_conflict else "three-way",
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_exc_message(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=_exc_message(exc)) from exc

    candidates: list[Path] = []
    if frontend_dist is not None:
        candidates.append(frontend_dist)
    candidates.append(Path(__file__).resolve().parents[1] / "static")
    candidates.append(Path(__file__).resolve().parents[3] / "frontend" / "dist")
    resolved_ui = next((p for p in candidates if p.is_dir() and (p / "index.html").is_file()), None)
    if resolved_ui is not None:
        app.mount("/", StaticFiles(directory=str(resolved_ui), html=True), name="static-ui")
    else:

        @app.get("/", response_class=HTMLResponse)
        def missing_ui() -> HTMLResponse:
            return HTMLResponse(
                content=(
                    "<!doctype html><html><head><meta charset='utf-8'><title>Typolith</title></head>"
                    "<body style='font-family:system-ui,sans-serif;max-width:600px;margin:64px auto;padding:0 20px;line-height:1.5'>"
                    "<h2>Typolith UI assets not built</h2>"
                    "<p>Static frontend files were not found in <code>src/typolith/static</code> or <code>frontend/dist</code>.</p>"
                    "<pre style='background:#f4f4f5;padding:12px;border-radius:6px'>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</pre>"
                    "</body></html>"
                ),
                status_code=200,
            )

    return app
