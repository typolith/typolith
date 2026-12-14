"""Pre-OCR per-line script routing across specialized optical models."""

from __future__ import annotations

import inspect
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Mapping

from PIL import Image

from typolith.engines.decoder import BlendedCharLM
from typolith.engines.optical import PowerMode, _load_page_rgb, load_optical_engine
from typolith.engines.preprocess import DEFAULT_RESTORE_MODE, RestoreMode
from typolith.engines.style_onnx import OnnxStyleEngine
from typolith.ir.models import TextLine

SCRIPT_KEY_ALIASES: dict[str, str] = {
    "cu": "cu",
    "cs": "cu",
    "cu-synodal": "cu",
    "cu-prenikon": "cu",
    "church-slavonic": "cu",
    "slavonic": "cu",
    "ru": "ru",
    "ru-prereform": "ru",
    "ru-civil": "ru",
    "russian-prereform": "ru",
    "prereform": "ru",
    "civil": "ru",
    "el": "el",
    "greek": "el",
    "el-polytonic": "el",
    "polytonic-greek": "el",
    "la": "la",
    "latin": "la",
    "la-classical": "la",
    "en": "en",
    "english": "en",
    "en-liturgical": "en",
    "english-liturgical": "en",
    "hy": "hy",
    "grabar": "hy",
    "old-armenian": "hy",
    "ka": "ka",
    "old-georgian": "ka",
    "cop": "cop",
    "coptic": "cop",
    "he": "he",
    "hebrew": "he",
    "ar": "ar",
    "arabic": "ar",
    "syc": "syc",
    "syriac": "syc",
    "glag": "glag",
    "glagolitic": "glag",
}

COMPANION_MODEL_SUFFIXES: tuple[str, ...] = (
    ".student.onnx",
    ".student_bigru.onnx",
    ".skeptic.onnx",
    ".skeptic_conv.onnx",
    ".aed.onnx",
    ".int8.onnx",
)
AUX_ENGINE_PREFIXES: tuple[str, ...] = (
    "typolith_layout_",
    "typolith_restore_",
    "typolith_style_",
)

PACK_FAMILIES: dict[str, dict[str, str]] = {
    "cu_synodal": {
        "script": "cu",
        "title": "Church Slavonic Synodal (XVIII-XXI c.)",
        "title_ru": "Церковнославянская синодальная печать (XVIII-XXI вв.)",
    },
    "cu_prenikon": {
        "script": "cu",
        "title": "Early Printed Cyrillic Pre-Nikon (XV-XVII c.)",
        "title_ru": "Старопечатная кириллица (XV-XVII вв.)",
    },
    "hsbm_dict": {
        "script": "cu",
        "title": "Historical Dictionaries & Old Belarusian (HSBM)",
        "title_ru": "Исторические словари и старобелорусский (ГСБМ)",
    },
    "ru_prereform": {
        "script": "ru",
        "title": "Pre-Reform Russian Civil Print (XVIII c. - 1918)",
        "title_ru": "Дореформенная русская гражданская печать (XVIII в. - 1918)",
    },
    "el_polytonic": {
        "script": "el",
        "title": "Polytonic Greek",
        "title_ru": "Политонический греческий",
    },
    "la_classical": {
        "script": "la",
        "title": "Classical Latin & Antiqua",
        "title_ru": "Классическая латынь и антиква",
    },
    "en_liturgical": {
        "script": "en",
        "title": "English Orthodox Liturgical",
        "title_ru": "Английские богослужебные издания",
    },
}

DEFAULT_FAMILY_BY_SCRIPT: dict[str, str] = {
    "cu": "cu_synodal",
    "ru": "ru_prereform",
    "el": "el_polytonic",
    "la": "la_classical",
    "en": "en_liturgical",
}


def is_companion_optical_artifact(path: str | Path) -> bool:
    """Return True for auxiliary engines or 12-in-1 companion weights rather than standalone packs."""
    low = Path(path).name.lower()
    return low.startswith(AUX_ENGINE_PREFIXES) or low.endswith(COMPANION_MODEL_SUFFIXES)


def infer_pack_family(profile: str, filename: str) -> str | None:
    """Infer specific optical pack family ID from manifest/registry script_profile and filename."""
    prof = (profile or "").strip().lower()
    low = Path(filename).name.lower() if filename else ""
    if prof in {"belarusian-hist", "hsbm", "hsbm-v2"} or "hsbm" in low:
        return "hsbm_dict"
    if prof in {"cu-prenikon", "prenikon"} or "prenikon" in low:
        return "cu_prenikon"
    if prof in {"pre-1918", "ru-prereform", "ru-civil"} or prof.startswith("ru") or any(
        tok in low for tok in ("prereform", "ru_civil", "ru_prereform", "pre1918")
    ):
        return "ru_prereform"
    if prof in {"polytonic", "greek", "el-polytonic"} or prof.startswith("el") or any(
        tok in low for tok in ("greek", "el_polytonic", "polytonic")
    ):
        return "el_polytonic"
    if prof in {"latin", "la-classical"} or prof.startswith("la") or any(
        tok in low for tok in ("latin", "la_")
    ):
        return "la_classical"
    if prof in {"en-liturgical", "english-liturgical", "en", "english"} or any(
        tok in low for tok in ("en_liturgical", "en-liturgical")
    ):
        return "en_liturgical"
    if prof in {"cu-synodal", "cu", "cs"} or prof.startswith("cu") or any(
        tok in low for tok in ("cu_synodal", "synodal", "slavonic")
    ):
        return "cu_synodal"
    return None


def _registry_profile_by_filename(registry: Any | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if registry is None:
        return out
    for entry in getattr(registry, "models", []) or []:
        prof = str(getattr(entry, "script_profile", "") or "").strip()
        if not prof:
            continue
        cands = [getattr(entry, "local_filename", None)] + [
            getattr(f, "filename", None) for f in (getattr(entry, "files", []) or [])
        ]
        for cand in cands:
            if cand:
                out[Path(str(cand)).name.lower()] = prof
    return out


def normalize_script_key(key: str) -> str:
    """Normalize a script profile or alias into a canonical style script class ('cu', 'ru', 'el', 'la')."""
    cleaned = str(key or "").strip().lower()
    canonical = SCRIPT_KEY_ALIASES.get(cleaned)
    if canonical is None:
        raise ValueError(f"Unsupported script routing key: {key!r}")
    return canonical


def normalize_script_models(script_models: Mapping[str, str | Path] | None) -> dict[str, Path]:
    """Normalize script keys and verify that all configured optical model files exist."""
    if not script_models:
        return {}
    out: dict[str, Path] = {}
    for raw_key, raw_path in script_models.items():
        canon = normalize_script_key(raw_key)
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"Script model not found for {canon!r}: {p}")
        out[canon] = p.resolve()
    return out


def _infer_script_from_profile_or_name(profile: str, fname: str) -> str | None:
    prof = (profile or "").strip().lower()
    low = fname.lower()
    if prof:
        if prof == "belarusian-hist" or prof.startswith("cu"):
            return "cu"
        if prof in {"pre-1918", "ru-prereform", "ru-civil"} or prof.startswith("ru"):
            return "ru"
        if prof in {"polytonic", "greek"} or prof.startswith("el"):
            return "el"
        if prof in {"latin"} or prof.startswith("la"):
            return "la"
        if prof in {"en-liturgical", "english-liturgical", "english"} or prof == "en" or prof.startswith("en-"):
            return "en"
    if any(tok in low for tok in ("prereform", "ru_civil", "ru_prereform", "pre1918")):
        return "ru"
    if any(tok in low for tok in ("cu_synodal", "cu_prenikon", "hsbm")):
        return "cu"
    if any(tok in low for tok in ("greek", "el_polytonic")):
        return "el"
    if any(tok in low for tok in ("en_liturgical", "en-liturgical")):
        return "en"
    if any(tok in low for tok in ("latin", "la_")):
        return "la"
    return None


def auto_resolve_script_models(
    local_models: list[str],
    registry: Any | None = None,
    *,
    default_model_path: Path | None = None,
) -> dict[str, Path]:
    """Infer a canonical script-to-model mapping from installed local optical models."""
    reg_profile_by_name = _registry_profile_by_filename(registry)

    candidates_by_script: dict[str, list[Path]] = {}
    all_paths: list[Path] = [
        Path(p) for p in local_models if Path(p).is_file() and not is_companion_optical_artifact(p)
    ]
    if default_model_path is not None and Path(default_model_path).is_file():
        dp = Path(default_model_path).resolve()
        if not is_companion_optical_artifact(dp) and all(p.resolve() != dp for p in all_paths):
            all_paths.append(dp)

    for p in all_paths:
        prof = reg_profile_by_name.get(p.name.lower(), "")
        script_key = _infer_script_from_profile_or_name(prof, p.name)
        if script_key is not None:
            candidates_by_script.setdefault(script_key, []).append(p.resolve())

    def _rank(p: Path) -> tuple[int, str]:
        is_onnx = 0 if p.suffix.lower() == ".onnx" else 1
        return (is_onnx, p.name.lower())

    resolved: dict[str, Path] = {}
    for script_key, paths in candidates_by_script.items():
        paths.sort(key=_rank)
        resolved[script_key] = paths[0]
    return resolved


def build_main_and_auxiliary_script_map(
    primary_model_path: str | Path,
    auxiliary_models: Mapping[str, str | Path] | None = None,
    *,
    primary_script: str | None = None,
    registry: Any | None = None,
) -> dict[str, Path]:
    """Build a normalized script->model mapping for main + auxiliary bilingual routing."""
    primary_p = Path(primary_model_path)
    if not primary_p.is_file():
        raise FileNotFoundError(f"Primary optical model not found: {primary_p}")
    primary_res = primary_p.resolve()

    resolved_primary_script: str | None = None
    if primary_script is not None and str(primary_script).strip():
        resolved_primary_script = normalize_script_key(primary_script)
    else:
        reg_map = _registry_profile_by_filename(registry)
        prof = reg_map.get(primary_res.name.lower(), "")
        resolved_primary_script = _infer_script_from_profile_or_name(prof, primary_res.name)

    out: dict[str, Path] = {}
    if resolved_primary_script is not None:
        out[resolved_primary_script] = primary_res
    if auxiliary_models:
        out.update(normalize_script_models(auxiliary_models))
    return out


def _score_and_select_packs(
    conf_counts: Counter[str],
    local_models: list[str],
    *,
    registry: Any | None = None,
    preferred_family: str | None = None,
    min_secondary_share: float = 0.12,
) -> dict[str, Any]:
    total_conf = int(sum(conf_counts.values()))
    reg_map = _registry_profile_by_filename(registry)
    models_by_script: dict[str, list[Path]] = {}
    models_by_family: dict[str, list[Path]] = {}
    valid_paths = sorted(
        {
            Path(p).resolve()
            for p in local_models
            if Path(p).is_file() and not is_companion_optical_artifact(p)
        },
        key=lambda p: (0 if p.suffix.lower() == ".onnx" else 1, p.name.lower()),
    )
    for p in valid_paths:
        prof = reg_map.get(p.name.lower(), "")
        sc = _infer_script_from_profile_or_name(prof, p.name)
        if sc is not None:
            models_by_script.setdefault(sc, []).append(p)
        fam = infer_pack_family(prof, p.name)
        if fam is not None:
            models_by_family.setdefault(fam, []).append(p)

    primary_script = sorted(conf_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    chosen_path: Path | None = None
    primary_family: str | None = None
    if (
        preferred_family
        and preferred_family in PACK_FAMILIES
        and PACK_FAMILIES[preferred_family]["script"] == primary_script
        and models_by_family.get(preferred_family)
    ):
        chosen_path = models_by_family[preferred_family][0]
        primary_family = preferred_family
    elif models_by_script.get(primary_script):
        chosen_path = models_by_script[primary_script][0]
        prof = reg_map.get(chosen_path.name.lower(), "")
        primary_family = infer_pack_family(prof, chosen_path.name) or DEFAULT_FAMILY_BY_SCRIPT.get(primary_script)
    else:
        if preferred_family and preferred_family in PACK_FAMILIES and PACK_FAMILIES[preferred_family]["script"] == primary_script:
            primary_family = preferred_family
        else:
            primary_family = DEFAULT_FAMILY_BY_SCRIPT.get(primary_script)

    missing_primary_pack: dict[str, str] | None = None
    if chosen_path is None:
        fam_meta = PACK_FAMILIES.get(primary_family or "", {})
        missing_primary_pack = {
            "family": primary_family or primary_script,
            "script": primary_script,
            "title": fam_meta.get("title", primary_script),
            "title_ru": fam_meta.get("title_ru", primary_script),
        }

    auxiliary_packs: list[dict[str, Any]] = []
    for sc, cnt in sorted(conf_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if sc == primary_script:
            continue
        share = cnt / float(total_conf)
        if cnt < 2 or share < float(min_secondary_share):
            continue
        sec_cands = models_by_script.get(sc, [])
        inst_model = str(sec_cands[0]) if sec_cands else None
        if sec_cands:
            sec_prof = reg_map.get(sec_cands[0].name.lower(), "")
            sec_fam = infer_pack_family(sec_prof, sec_cands[0].name) or DEFAULT_FAMILY_BY_SCRIPT.get(sc)
        else:
            sec_fam = DEFAULT_FAMILY_BY_SCRIPT.get(sc)
        fam_meta = PACK_FAMILIES.get(sec_fam or "", {})
        auxiliary_packs.append(
            {
                "script": sc,
                "line_count": int(cnt),
                "share": round(share, 4),
                "installed_model": inst_model,
                "missing_pack": sec_fam if inst_model is None else None,
                "recommended_title": fam_meta.get("title", sc),
                "recommended_title_ru": fam_meta.get("title_ru", sc),
            }
        )

    return {
        "confident_lines": total_conf,
        "script_counts": dict(sorted(conf_counts.items())),
        "primary_script": primary_script,
        "primary_family": primary_family,
        "recommended_model": str(chosen_path) if chosen_path is not None else None,
        "missing_primary_pack": missing_primary_pack,
        "auxiliary_packs": auxiliary_packs,
        "suggested_mode": "main_plus_auxiliary" if auxiliary_packs else "single_pack",
    }


def _sample_even_lines(lines: list[TextLine], max_lines: int) -> list[TextLine]:
    candidates = [ln for ln in lines if ln.polygon or ln.baseline]
    if max_lines > 0 and len(candidates) > max_lines:
        n_cand = len(candidates)
        return [candidates[int(i * n_cand / max_lines)] for i in range(max_lines)]
    return list(candidates)


def recommend_pack_for_lines(
    image_path: Path,
    lines: list[TextLine],
    local_models: list[str],
    *,
    registry: Any | None = None,
    preferred_family: str | None = None,
    style_model_path: Path | None = None,
    power_mode: PowerMode = "normal",
    page_image: Image.Image | None = None,
    max_sample_lines: int = 20,
    min_script_conf: float = 0.65,
    min_secondary_share: float = 0.12,
) -> dict[str, Any]:
    """Inspect initial page lines to recommend a primary installed pack and auxiliary bilingual packs."""
    sampled = _sample_even_lines(lines, max_sample_lines)
    omitted_lines = max(0, len(lines) - len(sampled))

    style_engine = OnnxStyleEngine(
        model_path=style_model_path,
        power_mode=power_mode,
        allow_missing=True,
    )
    if not style_engine.available:
        return {
            "available": False,
            "reason": "style_model_unavailable",
            "sampled_lines": 0,
            "omitted_lines": len(lines),
        }
    if not sampled:
        return {
            "available": False,
            "reason": "no_lines",
            "sampled_lines": 0,
            "omitted_lines": omitted_lines,
        }

    rgb_img, _ = _load_page_rgb(image_path, page_image)
    preds = style_engine.classify_page_scripts(sampled, rgb_img)

    conf_counts: Counter[str] = Counter()
    for ln in sampled:
        pred = preds.get(ln.id, {"script": "other", "confidence": 0.0})
        sc = str(pred.get("script", "other")).strip().lower()
        conf = float(pred.get("confidence", 0.0))
        if sc in SCRIPT_KEY_ALIASES and conf >= float(min_script_conf):
            conf_counts[normalize_script_key(sc)] += 1

    if not conf_counts:
        return {
            "available": False,
            "reason": "low_confidence",
            "sampled_lines": len(sampled),
            "omitted_lines": omitted_lines,
            "confident_lines": 0,
        }

    selection = _score_and_select_packs(
        conf_counts,
        local_models,
        registry=registry,
        preferred_family=preferred_family,
        min_secondary_share=min_secondary_share,
    )
    return {
        "available": True,
        "sampled_lines": len(sampled),
        "omitted_lines": omitted_lines,
        **selection,
    }


def recommend_pack_for_pages(
    page_items: list[tuple[str, Path, list[TextLine]]],
    local_models: list[str],
    *,
    registry: Any | None = None,
    preferred_family: str | None = None,
    style_model_path: Path | None = None,
    power_mode: PowerMode = "normal",
    max_sample_lines: int = 24,
    min_script_conf: float = 0.65,
    min_secondary_share: float = 0.12,
) -> dict[str, Any]:
    """Sample lines across one or more pages to recommend a primary pack and auxiliary packs."""
    total_lines_all = sum(len(lns) for _, _, lns in page_items)
    valid_pages = [
        (pid, img_p, [ln for ln in lns if ln.polygon or ln.baseline])
        for pid, img_p, lns in page_items
    ]
    valid_pages = [(pid, img_p, lns) for pid, img_p, lns in valid_pages if lns]

    style_engine = OnnxStyleEngine(
        model_path=style_model_path,
        power_mode=power_mode,
        allow_missing=True,
    )
    if not style_engine.available:
        return {
            "available": False,
            "reason": "style_model_unavailable",
            "pages_inspected": [],
            "sampled_lines": 0,
            "omitted_lines": total_lines_all,
        }
    if not valid_pages:
        return {
            "available": False,
            "reason": "no_lines",
            "pages_inspected": [],
            "sampled_lines": 0,
            "omitted_lines": total_lines_all,
        }

    budget = max(1, int(max_sample_lines))
    n_pages = len(valid_pages)
    base_q = max(1, budget // n_pages)
    rem = max(0, budget - base_q * n_pages)

    conf_counts: Counter[str] = Counter()
    per_page_scripts: dict[str, dict[str, Any]] = {}
    pages_inspected: list[str] = []
    sampled_total = 0

    for idx, (pid, img_p, cand_lines) in enumerate(valid_pages):
        quota = base_q + (1 if idx < rem else 0)
        sampled = _sample_even_lines(cand_lines, quota)
        if not sampled:
            continue
        sampled_total += len(sampled)
        pages_inspected.append(pid)
        rgb_img, _ = _load_page_rgb(img_p, None)
        preds = style_engine.classify_page_scripts(sampled, rgb_img)
        pg_counts: Counter[str] = Counter()
        for ln in sampled:
            pred = preds.get(ln.id, {"script": "other", "confidence": 0.0})
            sc = str(pred.get("script", "other")).strip().lower()
            conf = float(pred.get("confidence", 0.0))
            if sc in SCRIPT_KEY_ALIASES and conf >= float(min_script_conf):
                canon = normalize_script_key(sc)
                conf_counts[canon] += 1
                pg_counts[canon] += 1
        per_page_scripts[pid] = {
            "sampled": len(sampled),
            "script_counts": dict(sorted(pg_counts.items())),
        }

    omitted_lines = max(0, total_lines_all - sampled_total)
    if not conf_counts:
        return {
            "available": False,
            "reason": "low_confidence",
            "pages_inspected": pages_inspected,
            "per_page_scripts": per_page_scripts,
            "sampled_lines": sampled_total,
            "omitted_lines": omitted_lines,
            "confident_lines": 0,
        }

    selection = _score_and_select_packs(
        conf_counts,
        local_models,
        registry=registry,
        preferred_family=preferred_family,
        min_secondary_share=min_secondary_share,
    )
    return {
        "available": True,
        "pages_inspected": pages_inspected,
        "per_page_scripts": per_page_scripts,
        "sampled_lines": sampled_total,
        "omitted_lines": omitted_lines,
        **selection,
    }


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == kwarg or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def _accepts_page_image(fn: Any) -> bool:
    return _accepts_kwarg(fn, "page_image")


def _run_single_engine(
    model_path: Path,
    *,
    image_path: Path,
    lines: list[TextLine],
    backend: str,
    low_conf_threshold: float,
    detect_rubric: bool,
    rubric_preprocess: Literal["auto", "off", "cinnabar"],
    normalize_dark: bool,
    restore_scan: RestoreMode,
    power_mode: PowerMode,
    device: str = "auto",
    page_image: Image.Image | None = None,
    book_char_lm: tuple[Any, float] | None = None,
    recognition_mode: str = "auto",
) -> tuple[list[TextLine], dict[str, Any] | None]:
    engine = load_optical_engine(
        model_path=model_path,
        backend=backend,
        power_mode=power_mode,
        device=device,
    )
    extra: dict[str, Any] = {"restore_scan": restore_scan} if restore_scan != "off" else {}
    if page_image is not None and _accepts_page_image(engine.recognize_lines):
        extra["page_image"] = page_image
    if recognition_mode != "auto" and _accepts_kwarg(engine.recognize_lines, "recognition_mode"):
        extra["recognition_mode"] = recognition_mode
    if book_char_lm is not None and _accepts_kwarg(engine.recognize_lines, "char_lm_override"):
        book_lm, book_weight = book_char_lm
        base_lm = getattr(engine, "char_lm", None)
        extra["char_lm_override"] = (
            BlendedCharLM(base_lm, book_lm, book_weight) if base_lm is not None else book_lm
        )
    recognized = engine.recognize_lines(
        image_path=image_path,
        lines=lines,
        low_conf_threshold=low_conf_threshold,
        detect_rubric=detect_rubric,
        rubric_preprocess=rubric_preprocess,
        normalize_dark=normalize_dark,
        **extra,
    )
    rt_fn = getattr(engine, "runtime_info", None)
    return recognized, (rt_fn() if callable(rt_fn) else None)


def route_and_recognize_lines(
    image_path: Path,
    lines: list[TextLine],
    *,
    default_model_path: Path,
    script_models: Mapping[str, str | Path] | None,
    backend: str = "auto",
    low_conf_threshold: float = 0.85,
    detect_rubric: bool = True,
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
    normalize_dark: bool = False,
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
    power_mode: PowerMode = "normal",
    device: str = "auto",
    min_script_conf: float = 0.65,
    style_model_path: Path | None = None,
    page_image: Image.Image | None = None,
    book_char_lm: tuple[Any, float] | None = None,
    recognition_mode: str = "auto",
) -> tuple[list[TextLine], dict[str, Any]]:
    """Route unverified lines to per-script optical models via OnnxStyleEngine pre-OCR."""
    norm_map = normalize_script_models(script_models)
    default_resolved = Path(default_model_path).resolve()
    style_engine = OnnxStyleEngine(
        model_path=style_model_path,
        power_mode=power_mode,
        allow_missing=True,
    )

    has_distinct_target = any(p != default_resolved for p in norm_map.values())
    if not norm_map or not style_engine.available or not has_distinct_target:
        reason = "style_model_unavailable" if not style_engine.available else "single_model_only"
        raw_res = _run_single_engine(
            default_resolved,
            image_path=image_path,
            lines=lines,
            backend=backend,
            low_conf_threshold=low_conf_threshold,
            detect_rubric=detect_rubric,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
            power_mode=power_mode,
            device=device,
            page_image=page_image,
            book_char_lm=book_char_lm,
            recognition_mode=recognition_mode,
        )
        if isinstance(raw_res, tuple) and len(raw_res) == 2:
            recognized, runtime_info = raw_res
        else:
            recognized, runtime_info = raw_res, None
        return recognized, {
            "enabled": False,
            "reason": reason,
            "total_lines": len(lines),
            "routed_by_script": {},
            "models_used": {},
            "line_scripts": {},
            "runtime": runtime_info,
        }

    rgb_img, _ = _load_page_rgb(image_path, page_image)
    preds = style_engine.classify_page_scripts(lines, rgb_img)

    out_by_id: dict[str, TextLine] = {}
    buckets: dict[Path, list[TextLine]] = {}
    routed_counts: Counter[str] = Counter()
    models_used: dict[str, str] = {}
    line_scripts: dict[str, dict[str, Any]] = {}
    skipped_verified = 0
    routed_conf_counts: Counter[str] = Counter()

    for ln in lines:
        if ln.status == "verified":
            out_by_id[ln.id] = ln
            skipped_verified += 1
            continue
        pred = preds.get(ln.id, {"script": "other", "confidence": 0.0})
        sc = str(pred.get("script", "other"))
        conf = float(pred.get("confidence", 0.0))
        probs = pred.get("probs") or {}
        if sc in norm_map and conf >= float(min_script_conf):
            conf_page_counts_for_dom = sc
        else:
            conf_page_counts_for_dom = None
        if conf_page_counts_for_dom is not None:
            routed_conf_counts[conf_page_counts_for_dom] += 1

    dominant_script: str | None = None
    total_conf_routed = sum(routed_conf_counts.values())
    if total_conf_routed >= 3:
        ranked_conf = routed_conf_counts.most_common(2)
        top_sc, top_cnt = ranked_conf[0]
        second_cnt = ranked_conf[1][1] if len(ranked_conf) > 1 else 0
        if top_cnt * 5 >= total_conf_routed * 3 and top_cnt >= second_cnt + 3 and top_sc in norm_map:
            dominant_script = top_sc

    for ln in lines:
        if ln.status == "verified":
            continue
        pred = preds.get(ln.id, {"script": "other", "confidence": 0.0})
        sc = str(pred.get("script", "other"))
        conf = float(pred.get("confidence", 0.0))
        probs = pred.get("probs") if isinstance(pred.get("probs"), dict) else {}
        sorted_probs = sorted((float(v) for v in probs.values()), reverse=True)
        second_prob = sorted_probs[1] if len(sorted_probs) >= 2 else 0.0
        margin = conf - second_prob
        if sc in norm_map and conf >= float(min_script_conf):
            target_path = norm_map[sc]
            route_bucket = sc
        elif (
            sc in norm_map
            and conf >= max(0.50, float(min_script_conf) - 0.15)
            and margin >= 0.04
        ):
            target_path = norm_map[sc]
            route_bucket = sc
        elif (
            sc in norm_map
            and dominant_script is not None
            and sc == dominant_script
            and (conf >= max(0.45, float(min_script_conf) - 0.15) or margin >= 0.04)
        ):
            target_path = norm_map[sc]
            route_bucket = sc
        elif (
            dominant_script is not None
            and dominant_script in norm_map
            and sc == "other"
            and conf < float(min_script_conf)
        ):
            target_path = norm_map[dominant_script]
            route_bucket = dominant_script
        else:
            target_path = default_resolved
            route_bucket = "default"
        routed_counts[route_bucket] += 1
        models_used[route_bucket] = target_path.name
        line_scripts[ln.id] = {
            "script": sc,
            "confidence": round(conf, 4),
            "routed_to": route_bucket,
            "model": target_path.name,
        }
        buckets.setdefault(target_path, []).append(ln)

    runtimes: list[dict[str, Any]] = []
    for target_path, bucket_lines in buckets.items():
        raw_res = _run_single_engine(
            target_path,
            image_path=image_path,
            lines=bucket_lines,
            backend=backend,
            low_conf_threshold=low_conf_threshold,
            detect_rubric=detect_rubric,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
            power_mode=power_mode,
            device=device,
            page_image=rgb_img,
            book_char_lm=book_char_lm,
            recognition_mode=recognition_mode,
        )
        if isinstance(raw_res, tuple) and len(raw_res) == 2:
            recognized_bucket, bucket_rt = raw_res
        else:
            recognized_bucket, bucket_rt = raw_res, None
        if bucket_rt is not None:
            runtimes.append(bucket_rt)
        for rec in recognized_bucket:
            out_by_id[rec.id] = rec

    result = [out_by_id.get(ln.id, ln) for ln in lines]
    report = {
        "enabled": True,
        "style_engine": style_engine.name,
        "total_lines": len(lines),
        "skipped_verified": skipped_verified,
        "routed_by_script": dict(sorted(routed_counts.items())),
        "models_used": dict(sorted(models_used.items())),
        "line_scripts": line_scripts,
        "runtimes": runtimes,
    }
    return result, report
