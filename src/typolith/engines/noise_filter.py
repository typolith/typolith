"""Pure NumPy/Pillow noise filter for line crops."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from PIL import Image

from typolith.ir.models import TextLine, TextRegion

__all__ = [
    "NoiseAssessment",
    "estimate_page_ink_contrast",
    "assess_line_noise",
    "filter_noise_regions",
]


@dataclass(frozen=True)
class NoiseAssessment:
    """Result of assessing a single line crop for noise."""

    is_noise: bool
    reason: str
    metrics: dict[str, float]


def _hsv(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized HSV conversion. Hue in degrees, saturation/value in 0..1."""
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    val = maxc / 255.0
    sat = np.zeros_like(maxc)
    np.divide(delta, maxc, out=sat, where=maxc > 0)

    hue = np.zeros_like(maxc)
    nonzero = delta > 0
    rmask = nonzero & (maxc == r)
    gmask = nonzero & (maxc == g) & ~rmask
    bmask = nonzero & ~rmask & ~gmask
    if np.any(rmask):
        hue[rmask] = 60.0 * (((g[rmask] - b[rmask]) / delta[rmask]) % 6.0)
    if np.any(gmask):
        hue[gmask] = 60.0 * ((b[gmask] - r[gmask]) / delta[gmask] + 2.0)
    if np.any(bmask):
        hue[bmask] = 60.0 * ((r[bmask] - g[bmask]) / delta[bmask] + 4.0)
    hue = np.mod(hue, 360.0)
    return hue, sat, val, delta


def estimate_page_ink_contrast(page_image: Image.Image) -> float:
    """Estimate the ink-on-paper contrast of the central page region."""
    gray = np.asarray(page_image.convert("L"), dtype=np.float32)
    if gray.size == 0:
        return 0.0
    height, width = gray.shape
    if height < 10 or width < 10:
        center = gray
    else:
        y0 = int(height * 0.15)
        y1 = int(height * 0.85)
        x0 = int(width * 0.15)
        x1 = int(width * 0.85)
        center = gray[y0:y1, x0:x1]
    if center.size == 0:
        return 0.0
    return float(np.percentile(center, 90) - np.percentile(center, 3))


def assess_line_noise(
    crop_rgb: Image.Image,
    page_ink_contrast: float | None = None,
    *,
    bbox: Sequence[float] | None = None,
    page_size: tuple[int, int] | None = None,
    text: str | None = None,
    conf: float | None = None,
    preserve_cinnabar: bool = True,
) -> NoiseAssessment:
    """Assess a line crop and classify common scanning noise patterns."""
    rgb = np.asarray(crop_rgb.convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]
    if rgb.size == 0:
        return NoiseAssessment(
            is_noise=True,
            reason="empty_crop",
            metrics={
                "crop_contrast": 0.0,
                "paper_bg": 0.0,
                "ink_count": 0.0,
                "stamp_count": 0.0,
                "stamp_ratio": 0.0,
                "cinnabar_ratio": 0.0,
                "ink_density": 0.0,
            },
        )

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    paper_bg = float(np.percentile(gray, 90))
    p95 = float(np.percentile(gray, 95))
    p03 = float(np.percentile(gray, 3))
    crop_contrast = p95 - p03

    ink_mask = gray < (paper_bg - 12.0)
    ink_count = int(ink_mask.sum())
    ink_density = ink_count / max(1.0, float(width * height))

    metrics: dict[str, float] = {
        "crop_contrast": float(crop_contrast),
        "paper_bg": float(paper_bg),
        "ink_count": float(ink_count),
        "stamp_count": 0.0,
        "stamp_ratio": 0.0,
        "cinnabar_ratio": 0.0,
        "ink_density": float(ink_density),
    }

    if width < 2 or height < 2 or crop_contrast < 14.0 or ink_count < 2:
        return NoiseAssessment(is_noise=True, reason="empty_crop", metrics=metrics)

    hue, sat, val, delta = _hsv(r, g, b)

    blue_green = (
        ((b - r) >= 18.0)
        | ((g - r) >= 18.0)
        | ((hue >= 85.0) & (hue <= 310.0) & (sat >= 0.22) & (val < 0.85))
    )
    red_dominant = (r - np.maximum(g, b)) >= 22.0
    red_hue = (
        ((hue <= 35.0) | (hue >= 330.0))
        & (sat >= 0.30)
        & (val < 0.95)
        & (delta >= 18.0)
        & (r >= g)
        & (r >= b)
    )
    cinnabar = red_dominant | red_hue

    if preserve_cinnabar:
        stamp_mask = blue_green & ~cinnabar
    else:
        stamp_mask = blue_green

    ink_region = gray < np.minimum(230.0, paper_bg - 20.0)
    candidate_total = int((ink_region | stamp_mask).sum())
    stamp_count = int(stamp_mask.sum())
    stamp_ratio = stamp_count / max(1, candidate_total)
    cinnabar_count = int(cinnabar.sum())
    cinnabar_ratio = cinnabar_count / max(1, candidate_total)

    metrics["stamp_count"] = float(stamp_count)
    metrics["stamp_ratio"] = float(stamp_ratio)
    metrics["cinnabar_ratio"] = float(cinnabar_ratio)

    stamp_min = max(12, min(int(0.015 * width * height), 64))
    if stamp_count >= stamp_min and stamp_ratio >= 0.35:
        return NoiseAssessment(is_noise=True, reason="colored_stamp", metrics=metrics)

    if page_ink_contrast is not None and page_ink_contrast >= 45.0:
        if conf is None or conf < 0.85:
            threshold = max(26.0, 0.32 * page_ink_contrast)
            if crop_contrast < threshold:
                return NoiseAssessment(is_noise=True, reason="low_contrast_bleed", metrics=metrics)

    if (
        bbox is not None
        and page_size is not None
        and conf is not None
        and conf < 0.65
        and len(bbox) >= 4
        and page_size[0] > 0
        and page_size[1] > 0
    ):
        x0, y0, x1, y1 = (float(v) for v in bbox[:4])
        pw = float(page_size[0])
        ph = float(page_size[1])
        center_x = 0.5 * (x0 + x1)
        on_edge = (
            x1 <= 0.10 * pw
            or center_x < 0.08 * pw
            or x0 >= 0.90 * pw
            or center_x > 0.92 * pw
            or y1 <= 0.07 * ph
            or y0 >= 0.93 * ph
        )
        if on_edge:
            bw = max(0.0, x1 - x0)
            bh = max(0.0, y1 - y0)
            short_narrow = (bw < 0.12 * pw and bh < 0.08 * ph) or width < 120
            extreme_density = ink_density > 0.55 or ink_density < 0.015
            stripped = text.strip() if text is not None else None
            junk_text = stripped is not None and (
                len(stripped) <= 4 or sum(ch.isalnum() for ch in stripped) <= 2
            )
            short_text = len((text or "").strip()) <= 6
            if (
                (short_narrow and (extreme_density or junk_text))
                or extreme_density
                or (bw < 0.06 * pw and short_text)
            ):
                return NoiseAssessment(is_noise=True, reason="margin_blot", metrics=metrics)

    return NoiseAssessment(is_noise=False, reason="ok", metrics=metrics)


def _line_bbox(line: TextLine) -> tuple[float, float, float, float] | None:
    for points in (line.polygon, line.baseline):
        if points:
            xs = [float(p[0]) for p in points]
            ys = [float(p[1]) for p in points]
            return min(xs), min(ys), max(xs), max(ys)
    return None


def _bbox_list(line: TextLine) -> list[float]:
    bbox = _line_bbox(line)
    if bbox is None:
        return []
    return [float(v) for v in bbox]


def filter_noise_regions(
    regions: Sequence[TextRegion],
    page_image: Image.Image,
    *,
    preserve_cinnabar: bool = True,
    min_lines_to_keep_region: int = 1,
) -> tuple[list[TextRegion], list[dict[str, Any]]]:
    """Drop noisy line crops without mutating any input model."""
    page_rgb = page_image.convert("RGB")
    page_w, page_h = page_rgb.size
    page_ink_contrast = estimate_page_ink_contrast(page_rgb)

    kept_regions: list[TextRegion] = []
    dropped_records: list[dict[str, Any]] = []

    for region in regions:
        if len(region.lines) == 0:
            kept_regions.append(region)
            continue

        kept_lines: list[TextLine] = []
        kept_assessments: list[NoiseAssessment | None] = []

        for line in region.lines:
            bbox = _line_bbox(line)
            if bbox is None:
                kept_lines.append(line)
                kept_assessments.append(None)
                continue

            x0 = max(0, min(page_w, int(math.floor(bbox[0]))))
            y0 = max(0, min(page_h, int(math.floor(bbox[1]))))
            x1 = max(0, min(page_w, int(math.ceil(bbox[2]))))
            y1 = max(0, min(page_h, int(math.ceil(bbox[3]))))
            clamped = [float(x0), float(y0), float(x1), float(y1)]

            if x1 > x0 and y1 > y0:
                crop = page_rgb.crop((x0, y0, x1, y1))
            else:
                crop = Image.new("RGB", (0, 0))

            assessment = assess_line_noise(
                crop,
                page_ink_contrast,
                bbox=clamped,
                page_size=(page_w, page_h),
                text=line.text,
                conf=line.conf,
                preserve_cinnabar=preserve_cinnabar,
            )

            if assessment.is_noise:
                dropped_records.append(
                    {
                        "region_id": region.id,
                        "region_type": region.region_type,
                        "line_id": line.id,
                        "bbox": clamped,
                        "reason": assessment.reason,
                        "metrics": assessment.metrics,
                        "text": line.text,
                        "conf": line.conf,
                    }
                )
            else:
                kept_lines.append(line)
                kept_assessments.append(assessment)

        if len(kept_lines) >= min_lines_to_keep_region:
            kept_regions.append(region.model_copy(update={"lines": kept_lines}))
        else:
            for line, assessment in zip(kept_lines, kept_assessments):
                dropped_records.append(
                    {
                        "region_id": region.id,
                        "region_type": region.region_type,
                        "line_id": line.id,
                        "bbox": _bbox_list(line),
                        "reason": "region_below_min_lines",
                        "metrics": assessment.metrics if assessment is not None else {},
                        "text": line.text,
                        "conf": line.conf,
                    }
                )

    return kept_regions, dropped_records
