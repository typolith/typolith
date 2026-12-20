"""Command-line interface for Typolith batch and local studio workflows."""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import socket
import sys
import tempfile
import threading
import unicodedata
import webbrowser
from pathlib import Path

import uvicorn

from typolith.api.app import create_app
from typolith.api.missed_text_service import run_missed_text_cli
from typolith.engines.base import OpenAIVLMConfig
from typolith.engines.export_onnx import (
    export_kraken_to_onnx,
    extract_single_onnx_model,
    quantize_onnx_model,
)
from typolith.engines.preprocess import DEFAULT_RESTORE_MODE
from typolith.engines.quantize import (
    benchmark_optical_model,
    build_turbo_int8_model,
    detect_hardware_profile,
)
from typolith.engines.field_gate import scan_project_field_gate
from typolith.eval import (
    compare_models_ab,
    evaluate_against_reference,
    evaluate_verified_lines,
)
from typolith.exporters import export_merged_dictionary, export_project
from typolith.fonts.registry import verify_bundled_fonts
from typolith.proofread import (
    VALID_ALPHABET_PROFILES,
    VALID_CLUSTER_FILTERS,
    VALID_LAYOUT_MODES,
    VALID_NUMBERING_MODES,
    analyze_word_clusters,
    apply_book_lexicon,
    apply_word_cluster_batch,
    audit_dictionary_order,
    audit_dictionary_quality,
    build_volume_passport,
    collate_witnesses,
    delete_book_char_lm,
    delete_book_optical_adapter,
    detect_page_styles,
    export_collation_html,
    export_collation_json,
    export_collation_tei_app,
    extract_book_tables,
    extract_volume_lexicon,
    extract_witness_from_path,
    extract_witness_from_project,
    format_autopilot_markdown,
    format_table_markdown,
    format_volume_passport_markdown,
    format_xref_report_markdown,
    get_book_adapter_status,
    get_book_lm_status,
    learn_book_lexicon,
    link_book_notes,
    parse_project_dictionary,
    rescore_volume_candidates,
    resolve_dictionary_xrefs,
    run_book_self_adaptation,
    run_dictionary_autopilot,
    set_book_adapter_enabled,
    set_book_lm_enabled,
    train_book_char_lm,
)
from typolith.proofread.collab import merge_quire_into_project, split_project_into_quires
from typolith.proofread.factory import audit_project_quality, render_quality_audit_html, run_factory_batch
from typolith.storage import packs as _packs
from typolith.storage.pack_contract import plan_recalibration_and_tests
from typolith.storage.portable import export_portable_backup_zip, restore_portable_backup_zip
from typolith.storage.project import TypolithProject, parse_page_range
from typolith.train.metrics import compute_cer


def _cmd_init(args: argparse.Namespace) -> int:
    proj = TypolithProject.create_project(
        root=Path(args.project),
        name=args.name or Path(args.project).resolve().name,
        script_profile=args.profile,
        raise_top_px=args.raise_top,
        auto_raise_top=args.auto_raise_top,
    )
    print(f"Initialized Typolith project '{proj.manifest.name}' at {proj.root}")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    raw_src = str(args.source).strip()
    is_remote_iiif = raw_src.lower().startswith(("http://", "https://"))
    is_json_iiif = raw_src.lower().endswith(".json")
    if args.iiif or is_remote_iiif or (is_json_iiif and not args.pagexml and not args.alto):
        res = proj.import_iiif(
            raw_src,
            page_range=args.range,
            max_pages=args.max_pages,
            max_width=args.max_width,
            split_spreads=args.split_spreads,
            reading_direction="rtl" if args.rtl else "ltr",
        )
        print(
            f"Imported {len(res['imported'])} IIIF {res['iiif_version']} page(s) "
            f"({res['title']}) into {proj.root}: {res['imported']}"
        )
        return 0
    src_path = Path(raw_src)
    if args.alto:
        pages = proj.import_alto_bundle(src_path, mark_verified=args.mark_verified)
    elif args.pagexml:
        pages = proj.import_pagexml_bundle(src_path, mark_verified=args.mark_verified)
    else:
        pages = proj.import_source(
            src_path,
            dpi=args.dpi,
            mark_verified=args.mark_verified,
            split_spreads=args.split_spreads,
            reading_direction="rtl" if args.rtl else "ltr",
        )
    print(f"Imported {len(pages)} page(s) into {proj.root}: {[p.id for p in pages]}")
    return 0


def _resolve_pages_or_range(proj: TypolithProject, pages_arg: str | None) -> list[str] | None:
    if not pages_arg:
        return None
    raw = pages_arg.strip()
    if re.fullmatch(r"[\d,\s-]+", raw):
        all_pages = list(proj.manifest.pages)
        idxs = parse_page_range(raw, len(all_pages))
        return [all_pages[i] for i in idxs]
    return _resolve_target_pages(proj, pages_arg)


def _cmd_split_spreads(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    page_ids = _resolve_pages_or_range(proj, args.pages)
    res = proj.split_spreads(
        page_ids=page_ids,
        dry_run=args.dry_run,
        force=args.force,
        min_aspect=args.min_aspect,
        reading_direction="rtl" if args.rtl else "ltr",
        overlap_px=args.overlap_px,
        overwrite_verified=args.overwrite_verified,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if res["dry_run"]:
        cands = [c["page_id"] for c in res["candidates"] if c.get("is_spread")]
        print(f"Detected {res['detected_count']} spread(s): {cands}")
    else:
        print(
            f"Split {len(res['split_pages'])} spread(s) -> {len(res['created_pages'])} page(s): "
            f"{res['created_pages']} (skipped={len(res['skipped_pages'])})"
        )
    return 0


def _cmd_typos(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    report = analyze_word_clusters(
        proj,
        filter_mode=args.filter,
        query=args.q,
        limit=args.limit,
    )
    applied_report: dict | None = None
    if args.apply_min_conf is not None:
        all_candidates = analyze_word_clusters(
            proj,
            filter_mode=args.filter,
            query=args.q,
            limit=500,
        )
        fixes = [
            (str(c["word"]), str(c["suggested_fix"]))
            for c in all_candidates["clusters"]
            if c.get("suggested_fix")
            and str(c["suggested_fix"]) != str(c["word"])
            and float(c.get("suggestion_confidence") or 0.0) >= float(args.apply_min_conf)
        ]
        applied_report = apply_word_cluster_batch(
            proj,
            fixes=fixes,
            include_verified=args.include_verified,
            mark_verified=False,
        )
        report["applied"] = applied_report

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print(
        f"Clusters ({args.filter}): {report['returned']}/{report['total_matched']} matched "
        f"(typos={report.get('typo_words', 0)}, unique={report['unique_words']})"
    )
    for item in report["clusters"]:
        sug = item.get("suggested_fix")
        if sug:
            scnt = item.get("suggested_count")
            sconf = item.get("suggestion_confidence")
            skind = item.get("suggestion_kind") or ""
            conf_str = f"{float(sconf) * 100:.0f}%" if sconf is not None else "-"
            print(
                f"  {item['word']} (x{item['count']}) -> {sug} "
                f"(x{scnt if scnt is not None else '?'}) [{skind}, {conf_str}]"
            )
        else:
            print(f"  {item['word']} (x{item['count']}) [{'/'.join(item.get('reasons', []))}]")
    if applied_report is not None:
        print(
            f"Applied batch fixes={applied_report['fixes_applied']} "
            f"occurrences={applied_report['occurrences_replaced']} "
            f"lines={applied_report['lines_changed']} "
            f"skipped_verified={applied_report['skipped_verified']}"
        )
    return 0


def _cmd_notes(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    target_pages: list[str] | None = None
    if args.pages:
        raw_pages = args.pages.strip()
        all_pages = list(proj.manifest.pages)
        if any(pid in raw_pages for pid in all_pages):
            target_pages = _resolve_target_pages(proj, raw_pages)
        else:
            idxs = parse_page_range(raw_pages, len(all_pages))
            target_pages = [all_pages[i] for i in idxs]
    report = link_book_notes(proj, page_ids=target_pages)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    totals = report["totals"]
    print(
        f"Notes summary ({report['pages_scanned']} pages): "
        f"footnotes {totals['footnotes_matched']}/{totals['footnotes_total']} matched "
        f"(unmatched footnotes={totals['footnotes_unmatched']}, unmatched callouts={totals['unmatched_callouts']}); "
        f"marginalia {totals['marginalia_matched']}/{totals['marginalia_total']} anchored."
    )
    for p in report["pages"]:
        for fn in p["footnotes"]:
            status = f"-> {fn['anchor_line_id']}" if fn["matched"] else "[UNMATCHED]"
            print(f"  [{p['page_id']}] fn({fn['marker'] or '?'}) {status}: {fn['text'][:80]}")
        for mg in p["marginalia"]:
            status = f"-> {mg['anchor_line_id']} ({mg['side']})" if mg["matched"] else "[UNANCHORED]"
            print(f"  [{p['page_id']}] margin {status}: {mg['text'][:80]}")
    return 0


def _cmd_tables(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    target_pages = _resolve_pages_or_range(proj, args.pages)
    report = extract_book_tables(proj, page_ids=target_pages)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.format == "markdown":
        blocks = []
        for p in report["pages"]:
            for tbl in p["tables"]:
                md = format_table_markdown(tbl)
                if md:
                    blocks.append(f"### {p['page_id']} ({tbl['region_id']})\n\n{md}")
        print("\n\n".join(blocks) if blocks else "No tables found.")
        return 0
    print(
        f"Tables summary ({report['pages_scanned']} pages): "
        f"{report['total_tables']} table(s) across {report['pages_with_tables']} page(s), "
        f"{report['total_rows']} row(s)."
    )
    for p in report["pages"]:
        for tbl in p["tables"]:
            print(
                f"  [{p['page_id']}] {tbl['region_id']}: "
                f"{tbl['rows_count']}x{tbl['cols_count']}"
            )
    return 0


def _cmd_adapt_lm(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    if args.delete:
        res = delete_book_char_lm(proj)
    elif args.enable:
        res = set_book_lm_enabled(proj, True)
    elif args.disable:
        res = set_book_lm_enabled(proj, False)
    elif args.status:
        res = get_book_lm_status(proj, min_verified_pages=args.min_pages)
    else:
        res = train_book_char_lm(
            proj,
            min_verified_pages=args.min_pages,
            order=args.order,
            min_count=args.min_count,
            book_weight=args.weight,
            force=args.force,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    state = "enabled" if res["enabled"] else ("disabled" if res["exists"] else "not built")
    print(
        f"Book LM [{state}]: verified={res['verified_pages']}/{res['min_verified_pages']} pp "
        f"({res['verified_lines']} lines) | trained={res['trained_lines']} lines "
        f"weight={res['book_weight']:.2f} size={res['size_bytes']} B"
    )
    return 0


def _cmd_adapt_book(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    action = args.action
    if action == "status":
        res = get_book_adapter_status(
            proj,
            model_path=args.model,
            min_verified_lines=args.min_lines,
        )
    elif action == "enable":
        res = set_book_adapter_enabled(proj, True)
    elif action == "disable":
        res = set_book_adapter_enabled(proj, False)
    elif action == "delete":
        res = delete_book_optical_adapter(proj)
    else:
        res = run_book_self_adaptation(
            proj,
            model_path=args.model,
            device=args.device,
            power_mode=args.power_mode,
            train_optical=True,
            train_lm=not args.no_lm,
            refine_flagged=args.refine_flagged,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    opt = res["optical_adapter"] if "optical_adapter" in res else res
    state = "enabled" if opt.get("enabled") else ("disabled" if opt.get("exists") else "not built")
    cer_info = (
        f" | val_CER {opt['base_cer_pct']}%->{opt['adapted_cer_pct']}%"
        if opt.get("calibrated") and opt.get("base_cer_pct") is not None
        else ""
    )
    print(
        f"Book Adapter [{state}]: verified={opt.get('verified_lines', 0)} lines "
        f"(corrected={opt.get('corrected_lines', 0)}){cer_info}"
    )
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    payload = {
        "name": proj.manifest.name,
        "script_profile": proj.manifest.script_profile,
        **proj.index.get_stats(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_reindex(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    res = proj.reindex()
    print(f"Reindexed {res['pages']} page(s) and {res['lines']} line(s) from PAGE XML.")
    return 0


def _resolve_target_pages(proj: TypolithProject, pages_arg: str | None) -> list[str]:
    if not pages_arg:
        return list(proj.manifest.pages)
    return [p.strip() for p in pages_arg.split(",") if p.strip()]


def _cmd_segment(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    targets = _resolve_target_pages(proj, args.pages)
    total_lines = 0
    used_engine = args.backend
    for pid in targets:
        page, engine_name = proj.segment_page(
            page_id=pid,
            backend=args.backend,
            raise_top_px=args.raise_top,
            auto_raise_top=args.auto_raise_top,
            overwrite_verified=args.overwrite_verified,
            layout_model_path=Path(args.layout_model) if getattr(args, "layout_model", None) else None,
            device=getattr(args, "device", "auto"),
        )
        used_engine = engine_name
        total_lines += sum(len(r.lines) for r in page.regions)
    print(
        f"Segmented {len(targets)} page(s) with engine={used_engine}: "
        f"{total_lines} line(s) total."
    )
    return 0


def _parse_script_model_args(raw_items: list[str] | None) -> dict[str, Path] | None:
    if not raw_items:
        return None
    mapping: dict[str, Path] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Expected SCRIPT=PATH for --script-model, got: {item!r}")
        script_key, raw_path = item.split("=", 1)
        script_key = script_key.strip()
        raw_path = raw_path.strip()
        if not script_key or not raw_path:
            raise ValueError(f"Invalid --script-model specification: {item!r}")
        mapping[script_key] = Path(raw_path)
    return mapping


def _cmd_ocr(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    targets = _resolve_target_pages(proj, args.pages)
    model_path = Path(args.model)
    sec_path = Path(args.secondary_model) if args.secondary_model else None
    script_models = _parse_script_model_args(args.script_model)
    total_lines = 0
    used_engine = args.backend
    agg_arb = {"agreed": 0, "disagreed": 0, "auto_verified": 0, "skipped_verified": 0}
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    def _preload_rgb(pid: str) -> Image.Image:
        pg = proj.get_page(pid)
        with Image.open(proj.pages_dir / pg.image_filename) as im:
            rgb = im.convert("RGB")
            rgb.load()
            return rgb

    if len(targets) > 1:
        with ThreadPoolExecutor(max_workers=1) as img_pool:
            next_img_fut = img_pool.submit(_preload_rgb, targets[0])
            for idx, pid in enumerate(targets):
                cur_img = next_img_fut.result()
                if idx + 1 < len(targets):
                    next_img_fut = img_pool.submit(_preload_rgb, targets[idx + 1])
                page, engine_name = proj.recognize_page(
                    page_id=pid,
                    model_path=model_path,
                    backend=args.backend,
                    low_conf_threshold=args.low_conf,
                    detect_rubric=not args.no_rubric,
                    rubric_preprocess=args.rubric_preprocess,
                    normalize_dark=args.normalize_dark,
                    restore_scan=args.restore_scan,
                    power_mode=args.power_mode,
                    secondary_model_path=sec_path,
                    auto_verify_agree=args.auto_verify_agree,
                    auto_verify_min_conf=args.auto_verify_min_conf,
                    page_image=cur_img,
                    script_models=script_models,
                    auto_route_scripts=args.auto_route_scripts,
                    route_min_conf=args.route_min_conf,
                    device=getattr(args, "device", "auto"),
                    fast_draft=bool(getattr(args, "fast_draft", False)),
                    review_strictness=getattr(args, "review_strictness", None),
                    recognition_mode=str(getattr(args, "recognition_mode", "auto") or "auto"),
                )
                used_engine = engine_name
                total_lines += sum(len(r.lines) for r in page.regions)
                if sec_path is not None and proj.last_arbitration_report is not None:
                    for k in agg_arb:
                        agg_arb[k] += int(proj.last_arbitration_report.get(k, 0))
    else:
        for pid in targets:
            page, engine_name = proj.recognize_page(
                page_id=pid,
                model_path=model_path,
                backend=args.backend,
                low_conf_threshold=args.low_conf,
                detect_rubric=not args.no_rubric,
                rubric_preprocess=args.rubric_preprocess,
                normalize_dark=args.normalize_dark,
                restore_scan=args.restore_scan,
                power_mode=args.power_mode,
                secondary_model_path=sec_path,
                auto_verify_agree=args.auto_verify_agree,
                auto_verify_min_conf=args.auto_verify_min_conf,
                script_models=script_models,
                auto_route_scripts=args.auto_route_scripts,
                route_min_conf=args.route_min_conf,
                device=getattr(args, "device", "auto"),
                fast_draft=bool(getattr(args, "fast_draft", False)),
                review_strictness=getattr(args, "review_strictness", None),
                recognition_mode=str(getattr(args, "recognition_mode", "auto") or "auto"),
            )
            used_engine = engine_name
            total_lines += sum(len(r.lines) for r in page.regions)
            if sec_path is not None and proj.last_arbitration_report is not None:
                for k in agg_arb:
                    agg_arb[k] += int(proj.last_arbitration_report.get(k, 0))
    summary = (
        f"Recognized {len(targets)} page(s) with engine={used_engine}: "
        f"{total_lines} line(s) processed."
    )
    if sec_path is not None:
        summary += (
            f" Arbitration: agreed={agg_arb['agreed']} disagree={agg_arb['disagreed']} "
            f"auto_verified={agg_arb['auto_verified']} skipped_verified={agg_arb['skipped_verified']}"
        )
    print(summary)
    return 0


def _cmd_export_onnx(args: argparse.Namespace) -> int:
    out_onnx, meta_path = export_kraken_to_onnx(
        weights_path=Path(args.weights),
        out_onnx=Path(args.out),
        opset=args.opset,
    )
    print(f"Exported ONNX model to {out_onnx} and metadata to {meta_path}")
    return 0


def _cmd_extract_model(args: argparse.Namespace) -> int:
    out_onnx, out_meta = extract_single_onnx_model(
        Path(args.model),
        component=args.component,
        out_path=Path(args.out),
    )
    print(f"Extracted standalone '{args.component}' ONNX model to {out_onnx} and metadata to {out_meta}")
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    report = proj.get_processing_log(
        page_id=args.page,
        operation=args.operation,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    entries = report["entries"]
    summary = report["summary"]
    print(
        f"Processing Log ({summary['total_entries']} total entries, "
        f"devices={','.join(summary['devices_used']) or 'none'}):"
    )
    for item in entries:
        pg = item.get("page_id") or "-"
        mod = item.get("model_id") or item.get("model_file") or "-"
        dev = item.get("device") or "cpu"
        sec = item.get("elapsed_sec", 0.0)
        print(f"  {item.get('timestamp')}  {item.get('operation'):<8}  page={pg:<8}  model={mod}  device={dev}  {sec:.2f}s")
    return 0


def _cmd_quantize_onnx(args: argparse.Namespace) -> int:
    src = Path(args.model)
    out = Path(args.out) if args.out else src.with_name(f"{src.stem}_int8.onnx")
    calib_images: list[Path] | None = None
    if args.quant_type == "static":
        if not args.calib_dir:
            raise ValueError("--calib-dir is required when --quant-type=static")
        calib_root = Path(args.calib_dir)
        exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        calib_images = sorted(
            p for p in calib_root.rglob("*") if p.is_file() and p.suffix.lower() in exts
        )
    out_onnx, meta_path = quantize_onnx_model(
        model_path=src,
        out_onnx=out,
        mode=args.mode,
        weight_type=args.weight_type,
        pre_process=args.pre_process,
        quant_type=args.quant_type,
        calib_images=calib_images,
        calib_limit=args.calib_limit,
        quant_format=args.quant_format,
        calib_method=args.calib_method,
        quant_dtype=args.quant_dtype,
    )
    size_mb = out_onnx.stat().st_size / (1024 * 1024)
    print(f"Quantized ONNX model ({size_mb:.2f} MB) to {out_onnx} and metadata to {meta_path}")
    return 0


def _cmd_optimize_model(args: argparse.Namespace) -> int:
    src = Path(args.model)
    out = Path(args.out) if args.out else src.with_name(f"{src.stem}.int8.onnx")
    report = build_turbo_int8_model(
        src,
        out,
        include_conv=not args.no_conv,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    src_mb = report["src_bytes"] / (1024 * 1024)
    dst_mb = report["dst_bytes"] / (1024 * 1024)
    print(
        f"Optimized {src.name} -> {report['path']} "
        f"({src_mb:.2f} MB -> {dst_mb:.2f} MB, {report['compression_ratio']}x, "
        f"include_conv={report['include_conv']}, excluded={len(report['excluded_nodes'])})"
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    hw = detect_hardware_profile()
    bench = benchmark_optical_model(
        Path(args.model),
        power_mode=args.power_mode,
        num_lines=args.lines,
        device=getattr(args, "device", "auto"),
    )
    if args.json:
        print(json.dumps({**bench, "hardware": hw}, ensure_ascii=False, indent=2))
        return 0
    print(
        f"Benchmark {bench['model_id']} ({bench['precision']}, "
        f"accelerator={bench['accelerator']}, power_mode={bench['power_mode']}, "
        f"cpu={hw['cpu_count']}): "
        f"{bench['ms_per_line']} ms/line | {bench['ms_per_page']} ms/page | "
        f"{bench['pages_per_min']} pages/min | "
        f"eta_1000_pages_min={bench['eta_1000_pages_min']} | "
        f"eta_10000_pages_hours={bench['eta_10000_pages_hours']}"
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    targets = _resolve_target_pages(proj, args.pages)
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    cfg = OpenAIVLMConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        conf_threshold=args.conf_threshold,
    )
    agg = {"routed": 0, "agreed": 0, "disagree": 0, "skipped_verified": 0, "skipped_ok": 0}
    for pid in targets:
        _, rep = proj.verify_page(page_id=pid, config=cfg, force_all=args.force_all)
        for key in agg:
            agg[key] += int(rep.get(key, 0))
    print(
        f"Verified {len(targets)} page(s): routed={agg['routed']} "
        f"agreed={agg['agreed']} disagree={agg['disagree']} "
        f"skipped_ok={agg['skipped_ok']} skipped_verified={agg['skipped_verified']}"
    )
    return 0


def _load_sigla_map(path_str: str | None) -> dict[str, object] | None:
    if not path_str:
        return None
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in --sigla-json file: {path_str}")
    return raw


def _cmd_export(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    targets = _resolve_target_pages(proj, args.pages) if args.pages else None
    font_p = Path(args.font) if args.font else None
    sigla_map = _load_sigla_map(getattr(args, "sigla_json", None))
    summary = export_project(
        proj,
        fmt=args.format,
        out_path=Path(args.out),
        page_ids=targets,
        dpi=args.dpi,
        font_path=font_p,
        only_verified=not args.include_unverified,
        paper=args.paper,
        include_ornaments=not args.no_ornaments,
        dehyphenate=args.dehyphenate,
        include_polygons=bool(getattr(args, "include_polygons", False)),
        dict_id=getattr(args, "dict_id", None),
        volume=getattr(args, "volume", None),
        source_url_template=getattr(args, "source_url_template", None),
        source_iiif_url_template=getattr(args, "source_iiif_url_template", None),
        sigla_map=sigla_map,
    )
    print(json.dumps({"format": args.format, **summary}, ensure_ascii=False, indent=2))
    return 0


def _is_float_token(val: str) -> bool:
    try:
        float(val.strip())
        return True
    except ValueError:
        return False


def _load_eval_lines(path: Path) -> list[str] | dict[str, str]:
    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() != ""]
    if raw_lines and all("\t" in line for line in raw_lines):
        first_parts = [c.strip().lower() for c in raw_lines[0].split("\t")]
        is_page_line = False
        start_idx = 0
        if len(first_parts) >= 3 and first_parts[0] == "page_id" and first_parts[1] in {"line_id", "id"}:
            is_page_line = True
            start_idx = 1
        elif (
            len(first_parts) >= 2
            and first_parts[0] in {"id", "line_id", "key", "file", "filename", "image"}
            and first_parts[1]
            in {"text", "gt", "ref", "reference", "pred", "prediction", "hyp", "hypothesis", "transcription"}
        ):
            start_idx = 1

        mapping: dict[str, str] = {}
        for line in raw_lines[start_idx:]:
            parts = line.split("\t")
            if is_page_line and len(parts) >= 3:
                pid = parts[0].strip()
                raw_lid = parts[1].strip()
                lid = raw_lid if raw_lid.startswith(pid + "_") else f"{pid}:{raw_lid}"
                txt = parts[2]
            elif (
                not is_page_line
                and len(parts) >= 3
                and parts[1].strip().startswith(parts[0].strip() + "_")
                and (not _is_float_token(parts[2]) or (len(parts) >= 4 and _is_float_token(parts[3])))
            ):
                lid = parts[1].strip()
                txt = parts[2]
            else:
                lid = parts[0].strip()
                txt = parts[1] if len(parts) >= 2 else ""
            mapping[lid] = txt
        return mapping
    return path.read_text(encoding="utf-8").splitlines()


def _cmd_eval(args: argparse.Namespace) -> int:
    refs_data = _load_eval_lines(Path(args.refs))
    preds_data = _load_eval_lines(Path(args.preds))
    if isinstance(refs_data, dict) and isinstance(preds_data, dict):
        common_ids = [lid for lid in refs_data if lid in preds_data]
        if refs_data and preds_data and not common_ids:
            raise ValueError("No matching line IDs between reference and prediction TSV files")
        refs = [refs_data[lid] for lid in common_ids]
        preds = [preds_data[lid] for lid in common_ids]
    elif isinstance(refs_data, list) and isinstance(preds_data, list):
        refs, preds = refs_data, preds_data
    else:
        raise ValueError("Reference and prediction files must share the same format (both TSV or both plain lines)")
    result = compute_cer(refs, preds)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    proj_dir = Path(args.project)
    if (proj_dir / "project.typolith.json").is_file():
        proj = TypolithProject.open_project(proj_dir)
    else:
        proj = TypolithProject.create_project(proj_dir, name=proj_dir.resolve().name)

    if args.source:
        proj.import_source(Path(args.source), dpi=args.dpi)

    field_gate_report: dict[str, object] | None = None
    field_gate_high_count = 0
    if getattr(args, "field_gate", False) or getattr(args, "field_gate_strict", False):
        field_gate_report = scan_project_field_gate(proj)
        findings = field_gate_report.get("findings") or []
        field_gate_high_count = sum(
            1 for item in findings if isinstance(item, dict) and item.get("severity") == "high"
        )
        if getattr(args, "field_gate_strict", False) and field_gate_high_count > 0:
            early_summary = {
                "pages": len(proj.manifest.pages),
                "processed": 0,
                "skipped_verified": [],
                "skipped_empty": [],
                "styles_updated_lines": 0,
                "field_gate": field_gate_report,
                "field_gate_high_count": field_gate_high_count,
                "aborted_by_field_gate": True,
                "stats": proj.index.get_stats(),
                "exports": {},
            }
            if getattr(args, "summary_json", None):
                _write_json_atomic(Path(args.summary_json), early_summary)
            if not getattr(args, "quiet", False):
                print(json.dumps(early_summary, ensure_ascii=False, indent=2))
            return 2

    all_pages = list(proj.manifest.pages)
    if args.scope == "unverified":
        summaries = proj.index.list_pages()
        status_by_id = {str(s["id"]): str(s["status"]) for s in summaries}
        targets = [pid for pid in all_pages if status_by_id.get(pid) != "verified"]
    elif args.scope == "range":
        if not args.range:
            raise ValueError("--range is required when --scope=range")
        idxs = parse_page_range(args.range, len(all_pages))
        targets = [all_pages[i] for i in idxs]
    else:
        targets = list(all_pages)

    steps = args.steps
    if steps == "auto":
        steps = "segment_and_ocr" if args.model else "segment_only"
    if steps in ("segment_and_ocr", "ocr_only") and not args.model:
        raise ValueError(f"--model is required when --steps={steps}")
    script_models = _parse_script_model_args(args.script_model)

    skipped_verified: list[str] = []
    skipped_empty: list[str] = []
    if steps in ("segment_and_ocr", "segment_only") and not args.overwrite_verified:
        run_ids: list[str] = []
        for pid in targets:
            page = proj.get_page(pid)
            has_verified = any(
                ln.status == "verified" for reg in page.regions for ln in reg.lines
            )
            if has_verified:
                skipped_verified.append(pid)
            else:
                run_ids.append(pid)
    else:
        run_ids = list(targets)

    processed_pages: list[str] = []
    if run_ids:
        if steps == "segment_and_ocr":
            results = proj.segment_and_recognize_pages(
                run_ids,
                layout_backend=args.backend,
                layout_model_path=Path(args.layout_model) if getattr(args, "layout_model", None) else None,
                overwrite_verified=args.overwrite_verified,
                model_path=Path(args.model),
                ocr_backend="auto",
                restore_scan=args.restore_scan,
                power_mode=args.power_mode,
                device=getattr(args, "device", "auto"),
                script_models=script_models,
                auto_route_scripts=args.auto_route_scripts,
                route_min_conf=args.route_min_conf,
                fast_draft=bool(getattr(args, "fast_draft", False)),
                review_strictness=getattr(args, "review_strictness", None),
                recognition_mode=str(getattr(args, "recognition_mode", "auto") or "auto"),
            )
            processed_pages = [pg.id for pg, _ in results]
        elif steps == "segment_only":
            for pid in run_ids:
                pg, _ = proj.segment_page(
                    pid,
                    backend=args.backend,
                    overwrite_verified=args.overwrite_verified,
                    layout_model_path=Path(args.layout_model) if getattr(args, "layout_model", None) else None,
                    device=getattr(args, "device", "auto"),
                )
                processed_pages.append(pg.id)
        elif steps == "ocr_only":
            for pid in run_ids:
                try:
                    pg, _ = proj.recognize_page(
                        page_id=pid,
                        model_path=Path(args.model),
                        backend="auto",
                        restore_scan=args.restore_scan,
                        power_mode=args.power_mode,
                        device=getattr(args, "device", "auto"),
                        script_models=script_models,
                        auto_route_scripts=args.auto_route_scripts,
                        route_min_conf=args.route_min_conf,
                        fast_draft=bool(getattr(args, "fast_draft", False)),
                        review_strictness=getattr(args, "review_strictness", None),
                        recognition_mode=str(getattr(args, "recognition_mode", "auto") or "auto"),
                    )
                    processed_pages.append(pg.id)
                except ValueError:
                    skipped_empty.append(pid)

    styles_updated_lines = 0
    if args.detect_styles and processed_pages:
        for pid in processed_pages:
            pg = proj.get_page(pid)
            if not any(r.lines for r in pg.regions):
                continue
            rep = detect_page_styles(
                proj,
                page_id=pid,
                analyze_visual=True,
                apply=True,
                skip_visual_line_ids=proj.last_aux_styled_line_ids or None,
            )
            styles_updated_lines += int(rep.get("applied", 0))

    volume_lexicon_rescore: dict[str, object] | None = None
    if getattr(args, "apply_volume_lexicon", False):
        volume_lexicon_rescore = rescore_volume_candidates(proj, apply=True)

    exports: dict[str, object] = {}
    if args.export_pdf:
        exports["pdf"] = export_project(proj, "pdf", Path(args.export_pdf), dpi=args.dpi)
    if args.export_reprint_pdf:
        exports["reprint_pdf"] = export_project(proj, "reprint-pdf", Path(args.export_reprint_pdf), dpi=args.dpi)
    if args.export_alto:
        exports["alto"] = export_project(proj, "alto", Path(args.export_alto))
    if args.export_docx:
        exports["docx"] = export_project(
            proj, "docx", Path(args.export_docx), dehyphenate=args.dehyphenate
        )
    if args.export_md:
        exports["markdown"] = export_project(
            proj, "markdown", Path(args.export_md), dehyphenate=args.dehyphenate
        )
    if args.export_tei:
        exports["tei"] = export_project(
            proj, "tei", Path(args.export_tei), dehyphenate=args.dehyphenate
        )
    if args.export_tei_lex0:
        exports["tei_lex0"] = export_project(
            proj, "tei-lex0", Path(args.export_tei_lex0), dehyphenate=args.dehyphenate
        )
    if args.export_dict_json:
        exports["dict_json"] = export_project(
            proj, "dict-json", Path(args.export_dict_json), dehyphenate=args.dehyphenate
        )
    if args.export_dict_sqlite:
        exports["dict_sqlite"] = export_project(
            proj, "dict-sqlite", Path(args.export_dict_sqlite), dehyphenate=args.dehyphenate
        )
    if args.export_html_reader:
        exports["html_reader"] = export_project(
            proj, "html-reader", Path(args.export_html_reader), dehyphenate=args.dehyphenate
        )
    if getattr(args, "export_epub3", None):
        exports["epub3"] = export_project(
            proj, "epub3", Path(args.export_epub3), dehyphenate=args.dehyphenate
        )
    if getattr(args, "export_pagexml", None):
        exports["pagexml"] = export_project(proj, "pagexml", Path(args.export_pagexml))
    if getattr(args, "export_iiif", None):
        exports["iiif"] = export_project(proj, "iiif", Path(args.export_iiif))

    summary_payload: dict[str, object] = {
        "pages": len(targets),
        "processed": len(processed_pages),
        "skipped_verified": skipped_verified,
        "skipped_empty": skipped_empty,
        "styles_updated_lines": styles_updated_lines,
        "stats": proj.index.get_stats(),
        "exports": exports,
    }
    if field_gate_report is not None:
        summary_payload["field_gate"] = field_gate_report
        summary_payload["field_gate_high_count"] = field_gate_high_count
    if volume_lexicon_rescore is not None:
        summary_payload["volume_lexicon_rescore"] = {
            "total_proposals": volume_lexicon_rescore.get("total_proposals", 0),
            "applied_lines": volume_lexicon_rescore.get("applied_lines", 0),
            "applied_pages": volume_lexicon_rescore.get("applied_pages", 0),
        }

    want_passport = bool(
        getattr(args, "passport_json", None)
        or getattr(args, "passport_md", None)
        or getattr(args, "dict_autopilot", False)
        or getattr(args, "volume_lexicon", False)
        or getattr(args, "apply_volume_lexicon", False)
    )
    if want_passport:
        passport = build_volume_passport(
            proj,
            include_dict_autopilot=bool(getattr(args, "dict_autopilot", False)),
            dict_alphabet=str(getattr(args, "dict_alphabet", "auto") or "auto"),
            include_missed=bool(getattr(args, "include_missed", False)),
            include_volume_lexicon=bool(
                getattr(args, "volume_lexicon", False)
                or getattr(args, "apply_volume_lexicon", False)
            ),
        )
        if getattr(args, "passport_json", None):
            _write_json_atomic(Path(args.passport_json), passport)
            summary_payload["passport_json"] = str(args.passport_json)
        if getattr(args, "passport_md", None):
            _write_text_atomic(Path(args.passport_md), format_volume_passport_markdown(passport))
            summary_payload["passport_md"] = str(args.passport_md)
        summary_payload["passport_summary"] = passport.get("summary", {})

    if getattr(args, "summary_json", None):
        _write_json_atomic(Path(args.summary_json), summary_payload)
    if not getattr(args, "quiet", False):
        print(json.dumps(summary_payload, ensure_ascii=False, indent=2))
    return 0


def _write_text_atomic(out_path: Path, text: str) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out_path.parent,
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _write_json_atomic(out_path: Path, payload: object) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    _write_text_atomic(out_path, text)


def _cmd_field_gate(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    report = scan_project_field_gate(
        proj,
        page_id=getattr(args, "page_id", None),
        blur_threshold=float(args.blur_threshold),
        near_dup_hamming=int(args.near_dup_hamming),
    )
    high_count = sum(
        1
        for item in (report.get("findings") or [])
        if isinstance(item, dict) and item.get("severity") == "high"
    )
    report["high_severity_count"] = high_count
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if getattr(args, "strict", False) and high_count > 0:
        return 2
    return 0


def _cmd_backup(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    report = export_portable_backup_zip(proj, Path(args.out_zip))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    report = restore_portable_backup_zip(
        Path(args.archive_zip),
        Path(args.dest_dir),
        overwrite=bool(getattr(args, "overwrite", False)),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_fonts(args: argparse.Namespace) -> int:
    report = verify_bundled_fonts()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if getattr(args, "verify", False) and not report.get("ok"):
        return 1
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    report = proj.run_qa(max_issues=args.max_issues)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_dict_audit(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    use_qa = (
        args.qa
        or args.layout_mode != "auto"
        or args.numbering != "auto"
        or args.no_multi_alphabet
        or args.keep_apparatus
    )
    if use_qa:
        report = audit_dictionary_quality(
            proj,
            alphabet_profile=args.alphabet,
            layout_mode=args.layout_mode,
            numbering_mode=args.numbering,
            allow_multi_alphabet=not args.no_multi_alphabet,
            exclude_apparatus=not args.keep_apparatus,
            limit_entries=args.limit,
        )
    else:
        report = audit_dictionary_order(
            proj, alphabet_profile=args.alphabet, limit_entries=args.limit
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_dict_autopilot(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    report = run_dictionary_autopilot(
        proj,
        alphabet_profile=args.alphabet,
        layout_mode=args.layout_mode,
        numbering_mode=args.numbering,
        allow_multi_alphabet=not args.no_multi_alphabet,
        exclude_apparatus=not args.keep_apparatus,
        include_missed_text=args.include_missed,
        max_priority_pages=args.max_pages,
    )
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = format_autopilot_markdown(report) if (args.out_md or args.md) else None
    if args.out_md and md_text is not None:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")
    if args.md and md_text is not None:
        print(md_text, end="")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_dict_xrefs(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    graph = resolve_dictionary_xrefs(
        proj,
        alphabet_profile=args.alphabet,
        layout_mode=args.layout_mode,
        exclude_apparatus=not args.include_apparatus,
        max_broken=args.max_broken,
    )
    rendered = (
        format_xref_report_markdown(graph)
        if args.format == "md"
        else json.dumps(graph, ensure_ascii=False, indent=2)
    )
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8")
    else:
        print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 0


def _cmd_dict_merge(args: argparse.Namespace) -> int:
    if not args.out_json and not args.out_sqlite:
        raise ValueError("Specify at least one of --out-json or --out-sqlite")
    sigla_map = _load_sigla_map(args.sigla_json)
    summary = export_merged_dictionary(
        [Path(p) for p in args.inputs],
        out_json=Path(args.out_json) if args.out_json else None,
        out_sqlite=Path(args.out_sqlite) if args.out_sqlite else None,
        dict_id=args.dict_id,
        sigla_map=sigla_map,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_volume_lexicon(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    lexicon = extract_volume_lexicon(
        proj,
        min_pages=int(args.min_pages),
        min_count=int(args.min_count),
        min_conf=float(args.min_conf),
    )
    payload: dict[str, object] = {"lexicon": lexicon}
    if getattr(args, "rescore", False) or getattr(args, "apply", False):
        payload["rescore"] = rescore_volume_candidates(
            proj,
            lexicon=lexicon,
            min_pages=int(args.min_pages),
            min_count=int(args.min_count),
            min_conf=float(args.min_conf),
            max_proposals=int(args.max_proposals),
            apply=bool(getattr(args, "apply", False)),
        )
    if getattr(args, "out_json", None):
        _write_json_atomic(Path(args.out_json), payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_passport(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    passport = build_volume_passport(
        proj,
        worst_lines_limit=int(args.worst_lines),
        max_problem_pages=int(args.max_pages),
        include_dict_autopilot=bool(args.dict_autopilot),
        dict_alphabet=args.dict_alphabet,
        dict_layout_mode=args.layout_mode,
        dict_numbering=args.numbering,
        include_missed=bool(args.include_missed),
        include_volume_lexicon=bool(args.volume_lexicon),
    )
    if getattr(args, "out_json", None):
        _write_json_atomic(Path(args.out_json), passport)
    md_text = (
        format_volume_passport_markdown(passport)
        if (getattr(args, "out_md", None) or getattr(args, "md", False))
        else None
    )
    if getattr(args, "out_md", None) and md_text is not None:
        _write_text_atomic(Path(args.out_md), md_text)
    if getattr(args, "md", False) and md_text is not None:
        print(md_text, end="")
    else:
        print(json.dumps(passport, ensure_ascii=False, indent=2))
    return 0


def _cmd_dictionary(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    dehyphen = not args.no_dehyphenate
    parsed = parse_project_dictionary(
        proj,
        alphabet_profile=args.alphabet,
        dehyphenate=dehyphen,
        layout_mode=args.layout_mode,
        exclude_apparatus=not args.keep_apparatus,
    )
    extra_exports: dict[str, object] = {}
    if args.out_json:
        extra_exports["dict_json"] = export_project(
            proj, "dict-json", Path(args.out_json), dehyphenate=dehyphen
        )
    if args.out_sqlite:
        extra_exports["dict_sqlite"] = export_project(
            proj, "dict-sqlite", Path(args.out_sqlite), dehyphenate=dehyphen
        )

    def _fold(val: str) -> str:
        decomp = unicodedata.normalize("NFKD", unicodedata.normalize("NFC", val))
        return "".join(ch for ch in decomp if unicodedata.category(ch) != "Mn").lower()

    q_norm = _fold(args.query.strip())
    entries = parsed["entries"]
    if q_norm:
        entries = [
            e
            for e in entries
            if q_norm in e["normalized_headword"]
            or any(q_norm in _fold(v) for v in e["variants"])
            or q_norm in _fold(e["raw_text"])
        ]
    shown = entries[: args.limit]
    if args.json:
        payload = {
            **parsed,
            "query": args.query,
            "total_matched": len(entries),
            "truncated": max(0, len(entries) - len(shown)),
            "entries": shown,
            "exports": extra_exports,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"Dictionary entries: {parsed['total_entries']} "
            f"(matched={len(entries)}, grammar={parsed['with_grammar_labels']}, "
            f"multi_senses={parsed['with_multiple_senses']}, citations={parsed['with_citations']}, "
            f"cross_refs={parsed['with_cross_refs']})"
        )
        for e in shown:
            vars_s = f" [{', '.join(e['variants'])}]" if e["variants"] else ""
            grams_s = f" ({' '.join(e['grammar_labels'])})" if e["grammar_labels"] else ""
            print(f"  {e['id']} {e['headword']}{vars_s}{grams_s} @ {e['page_id']}:{e['line_id']}")
        if len(entries) > len(shown):
            print(f"  ... ({len(entries) - len(shown)} more entries omitted)")
    return 0


def _parse_witness_spec(spec: str, fallback_idx: int) -> tuple[str, Path]:
    if "=" in spec:
        sig, path_str = spec.split("=", 1)
        clean_sig = sig.strip()
        if not clean_sig:
            raise ValueError(f"Empty witness siglum in spec: {spec!r}")
        return clean_sig, Path(path_str.strip())
    default_sig = chr(ord("A") + fallback_idx) if fallback_idx < 26 else f"W{fallback_idx + 1}"
    return default_sig, Path(spec.strip())


def _cmd_collate(args: argparse.Namespace) -> int:
    witnesses_data: list[dict] = []
    if args.project:
        proj = TypolithProject.open_project(Path(args.project))
        witnesses_data.append(
            extract_witness_from_project(proj, siglum="A", label=proj.manifest.name or "Base")
        )
    elif args.base:
        witnesses_data.append(extract_witness_from_path(Path(args.base), siglum="A"))
    else:
        raise SystemExit("Either --project or --base must be provided for collation")

    for idx, spec in enumerate(args.witness, start=1):
        sig, w_path = _parse_witness_spec(spec, idx)
        witnesses_data.append(extract_witness_from_path(w_path, siglum=sig))

    report = collate_witnesses(
        witnesses_data,
        base_siglum="A",
        mode=args.mode,
        conf_threshold=args.conf_threshold,
    )
    if args.out_tei:
        Path(args.out_tei).write_text(export_collation_tei_app(report), encoding="utf-8")
    if args.out_html:
        Path(args.out_html).write_text(export_collation_html(report), encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(export_collation_json(report), encoding="utf-8")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"Collation ({report['mode']}): {report['witness_count']} witnesses, "
            f"{report['total_segments']} segments, agreement={report['agreement_pct']}%, "
            f"variants={report['variant_count']}, omissions={report['omission_count']}, "
            f"additions={report['addition_count']}, lacunae={report['lacuna_count']}, "
            f"repairs={report['fill_suggestions_count']}"
        )
    return 0


def _cmd_detect_styles(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    try:
        report = detect_page_styles(
            proj,
            page_id=args.page,
            analyze_visual=not args.no_visual,
            apply=args.apply,
            use_neural=args.neural,
        )
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_book_lexicon(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    if args.apply:
        target_pages = _resolve_target_pages(proj, args.pages) if args.pages else None
        result = apply_book_lexicon(
            proj,
            page_ids=target_pages,
            min_verified_pages=args.min_verified_pages,
            min_count=args.min_count,
            min_precision=args.min_precision,
        )
    else:
        result = learn_book_lexicon(
            proj,
            min_verified_pages=args.min_verified_pages,
            min_count=args.min_count,
            min_precision=args.min_precision,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_import_hypotheses(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    tsv_text = Path(args.tsv).read_text(encoding="utf-8")
    res = proj.import_hypotheses_tsv(
        tsv_text,
        source=args.source,
        model_id=args.model_id,
        flag_disagree=not args.no_flag_disagree,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _format_confusions(items: list[dict[str, object]], limit: int = 8) -> list[str]:
    if not items:
        return []
    lines = ["Top confusions:"]
    for item in items[:limit]:
        ref_ch = str(item.get("ref") or "") or "∅"
        hyp_ch = str(item.get("hyp") or "") or "∅"
        count = int(item.get("count") or 0)
        tag = " [diacritic]" if item.get("diacritic_only") else ""
        lines.append(f"  {ref_ch} -> {hyp_ch} ×{count}{tag}")
    if len(items) > limit:
        lines.append(f"  ... and {len(items) - limit} more")
    return lines


def _cmd_accuracy_verified(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    scope = args.scope if args.scope is not None else ("page" if args.page else "project")
    result = evaluate_verified_lines(
        proj,
        scope=scope,
        page_id=args.page,
        compare_model_path=Path(args.compare_model) if args.compare_model else None,
        power_mode=args.power_mode,
        rubric_preprocess=args.rubric_preprocess,
        normalize_dark=args.normalize_dark,
        restore_scan=args.restore_scan,
        max_lines=args.max_lines,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    scope_label = f"page {result['page_id']}" if result["scope"] == "page" else "project"
    print(
        f"Accuracy (verified, {scope_label}, profile={result['script_profile']}): "
        f"{result['verified_total']} verified line(s)"
    )
    base = result["baseline"]
    base_line = (
        f"Baseline:  CER full {base['cer_full_pct']:.2f}% | "
        f"letters {base['cer_letters_pct']:.2f}% | "
        f"exact {base['exact_pct']:.1f}% ({base['exact_count']}/{base['lines_evaluated']}) | "
        f"edits {base['edits_full']}/{base['ref_chars_full']}"
    )
    if base.get("skipped_no_optical", 0) > 0:
        base_line += f" (skipped {base['skipped_no_optical']} without optical hypothesis)"
    print(base_line)

    cand = result.get("candidate")
    if cand is not None:
        print(
            f"Candidate ({cand['model_id']}, {cand['elapsed_ms']:.0f} ms): "
            f"CER full {cand['cer_full_pct']:.2f}% | "
            f"letters {cand['cer_letters_pct']:.2f}% | "
            f"exact {cand['exact_pct']:.1f}% ({cand['exact_count']}/{cand['lines_evaluated']}) | "
            f"edits {cand['edits_full']}/{cand['ref_chars_full']}"
        )

    delta = result.get("delta")
    if delta is not None:
        print(
            f"Delta ({delta['common_lines']} lines): "
            f"full {delta['cer_full_delta_pp']:+.2f} pp | "
            f"letters {delta['cer_letters_delta_pp']:+.2f} pp | "
            f"improved {delta['improved_lines']} / "
            f"worsened {delta['worsened_lines']} / "
            f"unchanged {delta['unchanged_lines']}"
        )

    conf_items = cand["top_confusions"] if cand is not None else base["top_confusions"]
    for line in _format_confusions(conf_items):
        print(line)
    return 0


def _cmd_accuracy_reference(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    ref_text = Path(args.reference).read_text(encoding="utf-8")
    result = evaluate_against_reference(
        proj,
        page_id=args.page,
        reference_text=ref_text,
        reference_format=args.format,
        model_path=Path(args.model) if args.model else None,
        dehyphenate=not args.no_dehyphenate,
        power_mode=args.power_mode,
        rubric_preprocess=args.rubric_preprocess,
        normalize_dark=args.normalize_dark,
        restore_scan=args.restore_scan,
        max_lines=args.max_lines,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    src_info = result["source_label"]
    if result.get("elapsed_ms") is not None:
        src_info += f", {result['elapsed_ms']:.0f} ms"
    print(
        f"Accuracy (reference, page {result['page_id']}, {src_info}): "
        f"format={result['detected_format']} matched_by={result['matched_by']}"
    )
    if result.get("warning"):
        print(f"Warning: {result['warning']}")
    print(
        f"Result:    CER full {result['cer_full_pct']:.2f}% | "
        f"letters {result['cer_letters_pct']:.2f}% | "
        f"exact {result['exact_pct']:.1f}% ({result['exact_count']}/{result['lines_evaluated']}) | "
        f"edits {result['edits_full']}/{result['ref_chars_full']}"
    )
    for line in _format_confusions(result["top_confusions"]):
        print(line)
    return 0


def _cmd_accuracy_compare(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    result = compare_models_ab(
        proj,
        page_id=args.page,
        model_a_path=Path(args.model_a),
        model_b_path=Path(args.model_b),
        only_disagreements=not args.all_lines,
        power_mode=args.power_mode,
        rubric_preprocess=args.rubric_preprocess,
        normalize_dark=args.normalize_dark,
        restore_scan=args.restore_scan,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(f"Accuracy (A/B compare, page {result['page_id']}, profile={result['script_profile']}):")
    print(
        f"  Model A: {result['model_a_id']} "
        f"(mean conf {result['mean_conf_a']:.3f}, {result['elapsed_ms_a']:.0f} ms)"
    )
    print(
        f"  Model B: {result['model_b_id']} "
        f"(mean conf {result['mean_conf_b']:.3f}, {result['elapsed_ms_b']:.0f} ms)"
    )
    print(
        f"Agreement: {result['agreement_pct']:.1f}% "
        f"({result['identical_lines']}/{result['total_lines']}) | "
        f"Disagree: {result['disagree_lines']} "
        f"(diacritic-only: {result['diacritic_only_disagreements']})"
    )

    lines = result["lines"]
    shown = lines[: args.max_show]
    for item in shown:
        tag = " [diacritic]" if item.get("diacritic_only") else ""
        print(f"{item['line_id']}{tag}")
        print(f"  A: {item['text_a']}")
        print(f"  B: {item['text_b']}")
    remaining = len(lines) - len(shown)
    if remaining > 0:
        print(f"... and {remaining} more line(s) omitted (use --max-show or --json)")
    return 0


def _print_json(obj: object) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _pack_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    models_dir = Path(args.models_dir)
    packs_dir = Path(args.packs_dir) if getattr(args, "packs_dir", None) else models_dir / "packs"
    return models_dir, packs_dir


def _cmd_pack(args: argparse.Namespace) -> int:
    action = args.pack_action
    try:
        if action == "create":
            manifest = _packs.create_pack(
                Path(args.out),
                pack_id=args.id,
                name=args.name,
                version=args.version,
                description=args.description,
                author=args.author,
                license_str=args.license,
                script_profiles=args.script_profile or None,
                languages=args.language or None,
                ocr_model=Path(args.ocr_model) if args.ocr_model else None,
                ocr_model_int8=Path(args.ocr_model_int8) if getattr(args, "ocr_model_int8", None) else None,
                ocr_student=Path(args.ocr_student) if getattr(args, "ocr_student", None) else None,
                ocr_student_int8=(
                    Path(args.ocr_student_int8) if getattr(args, "ocr_student_int8", None) else None
                ),
                ocr_student_meta=(
                    Path(args.ocr_student_meta) if getattr(args, "ocr_student_meta", None) else None
                ),
                ocr_meta=Path(args.ocr_meta) if args.ocr_meta else None,
                charlm=Path(args.charlm) if args.charlm else None,
                charlm_bin=Path(args.charlm_bin) if getattr(args, "charlm_bin", None) else None,
                lexicon=Path(args.lexicon) if getattr(args, "lexicon", None) else None,
                grapheme_palette=Path(args.palette) if args.palette else None,
                style_rules=Path(args.style_rules) if args.style_rules else None,
                export_css=Path(args.export_css) if args.export_css else None,
            )
            _print_json({"created": str(args.out), "manifest": manifest})
        elif action == "inspect":
            _print_json(_packs.inspect_pack(Path(args.pack)))
        elif action == "verify":
            report = _packs.verify_pack(Path(args.pack))
            _print_json(report)
            return 0 if report["ok"] else 1
        elif action == "install":
            models_dir, packs_dir = _pack_dirs(args)
            rec = _packs.install_pack(Path(args.pack), models_dir, packs_dir, overwrite=args.overwrite)
            _print_json({"installed": rec})
        elif action == "list":
            _, packs_dir = _pack_dirs(args)
            _print_json({"packs": _packs.list_installed_packs(packs_dir)})
        elif action == "uninstall":
            models_dir, packs_dir = _pack_dirs(args)
            _print_json({"uninstalled": _packs.uninstall_pack(args.pack_id, models_dir, packs_dir)})
        elif action == "export":
            models_dir = Path(args.models_dir)
            manifest = _packs.export_installed_model_as_pack(
                args.model_id,
                models_dir,
                Path(args.out),
                name=args.name,
                version=args.version,
                author=args.author,
                license_str=args.license,
                description=args.description,
            )
            _print_json({"exported": str(args.out), "manifest": manifest})
        elif action == "contract":
            default_shared = [Path(__file__).resolve().parent / "assets" / "models"]
            shared_dirs = [Path(d) for d in args.shared_dir] if args.shared_dir else default_shared
            try:
                report = _packs.verify_pack_with_shared(Path(args.pack), shared_dirs=shared_dirs)
            except _packs.PackError as exc:
                err_payload = {"ok": False, "has_contract": False, "errors": [str(exc)]}
                if args.json:
                    _print_json(err_payload)
                else:
                    print(f"Contract error: {exc}", file=sys.stderr)
                return 2
            manifest = report.get("manifest") or {}
            contract_obj = manifest.get("contract")
            if not report.get("ok") or not report.get("has_contract") or contract_obj is None:
                if not report.get("has_contract") and report.get("ok"):
                    report["errors"] = list(report.get("errors") or []) + ["Pack manifest declares no contract"]
                    report["ok"] = False
                if args.json:
                    _print_json(report)
                else:
                    print("; ".join(report.get("errors") or ["Contract verification failed"]), file=sys.stderr)
                return 2
            payload: dict[str, object] = {
                "ok": True,
                "pack_id": manifest.get("id"),
                "version": manifest.get("version"),
                "has_contract": True,
                "contract": contract_obj,
                "shared_report": report.get("shared_report"),
            }
            if args.diff_against:
                other_path = Path(args.diff_against)
                if other_path.suffix == _packs.PACK_SUFFIX:
                    other_manifest = _packs.inspect_pack(other_path)
                    other_contract = other_manifest.get("contract")
                    if not isinstance(other_contract, dict):
                        raise _packs.PackError(f"Comparison pack declares no contract: {other_path}")
                else:
                    raw_other = json.loads(other_path.read_text(encoding="utf-8"))
                    other_contract = raw_other.get("contract") if isinstance(raw_other, dict) and "contract" in raw_other else raw_other
                    if not isinstance(other_contract, dict):
                        raise _packs.PackError(f"Comparison file is not a valid contract JSON: {other_path}")
                payload["plan"] = plan_recalibration_and_tests(other_contract, contract_obj)
            if args.json:
                _print_json(payload)
            else:
                print(
                    f"Contract OK: {payload['pack_id']} v{payload['version']} "
                    f"(shared checked={report['shared_report']['checked']})"
                )
            return 0
        else:  # pragma: no cover - argparse enforces choices
            raise ValueError(f"Unknown pack action: {action}")
    except _packs.PackError as exc:
        print(f"Pack error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    report = audit_project_quality(proj, low_conf_threshold=args.low_conf_threshold)
    if args.out_html:
        out_html = Path(args.out_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_quality_audit_html(report), encoding="utf-8")
    if args.json:
        _print_json(report)
    else:
        keys = ("total_pages", "verified_pages", "total_lines", "verified_lines", "low_conf_lines")
        for k in keys:
            if k in report:
                print(f"{k}: {report[k]}")
        if args.out_html:
            print(f"HTML report: {args.out_html}")
        if not any(k in report for k in keys):
            _print_json(report)
    return 0


def _cmd_factory(args: argparse.Namespace) -> int:
    process_fn = None
    if args.model or args.backend:
        layout_backend = args.backend or "auto"
        layout_model_path = Path(args.layout_model) if getattr(args, "layout_model", None) else None
        req_device = getattr(args, "device", "auto")

        def process_fn(proj: TypolithProject) -> None:  # noqa: F811
            todo = [
                pid
                for pid in proj.manifest.pages
                if not any(r.lines for r in proj.get_page(pid).regions)
            ]
            done: list[str] = []
            if todo:
                if args.model:
                    results = proj.segment_and_recognize_pages(
                        todo,
                        layout_backend=layout_backend,
                        layout_model_path=layout_model_path,
                        model_path=Path(args.model),
                        ocr_backend="auto",
                        device=req_device,
                    )
                    done = [pg.id for pg, _ in results]
                else:
                    for pid in todo:
                        pg, _ = proj.segment_page(
                            pid,
                            backend=layout_backend,
                            layout_model_path=layout_model_path,
                            device=req_device,
                        )
                        done.append(pg.id)
            if args.detect_styles:
                for pid in done:
                    if any(r.lines for r in proj.get_page(pid).regions):
                        detect_page_styles(
                            proj,
                            page_id=pid,
                            analyze_visual=True,
                            apply=True,
                            skip_visual_line_ids=proj.last_aux_styled_line_ids or None,
                        )

    report = run_factory_batch(
        [Path(p) for p in args.inputs],
        Path(args.out_dir),
        script_profile=args.script_profile,
        process_fn=process_fn,
        resume=args.resume,
        low_conf_threshold=args.low_conf_threshold,
    )
    if args.json:
        _print_json(report)
    else:
        vols = report.get("volumes", {})
        print(f"Factory batch finished: {len(vols)} volume(s) in {args.out_dir}")
        print(f"Report: {Path(args.out_dir) / 'factory_report.html'}")
    return 0


def _cmd_quire_split(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    res = split_project_into_quires(proj, Path(args.out), quire_size=args.pages_per_quire)
    if args.editors:
        names = [e.strip() for e in args.editors.split(",") if e.strip()]
        if names:
            for i, q in enumerate(res.get("quires", [])):
                q["editor"] = names[i % len(names)]
    if args.json:
        _print_json(res)
    else:
        print(f"Split into {res['quire_count']} quire(s) in {res['out_dir']}")
        for q in res["quires"]:
            who = f" -> {q['editor']}" if q.get("editor") else ""
            print(f"  {q['quire_id']}: {q['page_count']} page(s){who}")
    return 0


def _cmd_quire_merge(args: argparse.Namespace) -> int:
    proj = TypolithProject.open_project(Path(args.project))
    res = merge_quire_into_project(
        proj,
        Path(args.quire),
        editor=args.editor,
        strategy="theirs" if args.prefer_incoming else "three-way",
    )
    _print_json(res)
    return 0


def _cmd_missed_text(args: argparse.Namespace) -> int:
    rc, output = run_missed_text_cli(
        Path(args.project),
        page_id=args.page,
        is_dictionary=True if args.dictionary else None,
        refresh=bool(args.refresh),
        json_out=Path(args.json_out) if args.json_out else None,
        md_out=Path(args.md_out) if args.md_out else None,
        as_json=bool(args.json),
    )
    print(output)
    return rc


def _cmd_serve(args: argparse.Namespace) -> int:
    project_path = Path(args.project).resolve()
    if not (project_path / "project.typolith.json").is_file():
        proj = TypolithProject.create_project(project_path, name=project_path.name)
    else:
        proj = TypolithProject.open_project(project_path)
    app = create_app(project_dir=project_path)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    requested_port = int(args.port)
    try:
        sock.bind((args.host, requested_port))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE and requested_port == 8765:
            bound = False
            for candidate in (*range(8766, 8786), 0):
                try:
                    sock.bind((args.host, candidate))
                    bound = True
                    break
                except OSError as retry_exc:
                    if retry_exc.errno != errno.EADDRINUSE:
                        sock.close()
                        raise
            if not bound:
                sock.close()
                raise
            print(
                f"Port 8765 is in use; using free port {sock.getsockname()[1]} instead.",
                flush=True,
            )
        elif exc.errno == errno.EADDRINUSE:
            sock.close()
            print(
                f"Error: port {requested_port} on {args.host} is already in use. "
                "Choose another port with --port 0.",
                file=sys.stderr,
            )
            return 1
        else:
            sock.close()
            raise
    bound_port = int(sock.getsockname()[1])
    url = f"http://{args.host}:{bound_port}/"
    if sys.stdout is not None and not sys.stdout.isatty():
        print(f"TYPOLITH_PORT={bound_port}", flush=True)
    print(f"Typolith: {url}  (Ctrl+C to stop)", flush=True)
    print(f"Project:  {proj.manifest.name} ({project_path})", flush=True)
    if getattr(args, "open", False):
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    verbose = bool(getattr(args, "verbose", False))
    config = uvicorn.Config(
        app,
        host=args.host,
        port=bound_port,
        log_level="info" if verbose else "warning",
        access_log=verbose,
    )
    session_env = os.environ.get("TYPOLITH_SESSION_FILE", "").strip()
    session_file = Path(session_env).expanduser() if session_env else None
    if session_file is not None:
        try:
            session_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_session = session_file.with_suffix(".tmp")
            tmp_session.write_text(
                json.dumps({"pid": os.getpid(), "port": bound_port, "url": url}),
                encoding="utf-8",
            )
            tmp_session.replace(session_file)
        except OSError:
            session_file = None
    server = uvicorn.Server(config)
    try:
        server.run(sockets=[sock])
    finally:
        if session_file is not None and session_file.is_file():
            try:
                saved = json.loads(session_file.read_text(encoding="utf-8"))
                if int(saved.get("pid", -1)) == os.getpid():
                    session_file.unlink(missing_ok=True)
            except Exception:
                pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="typolith", description="Typolith local OCR/HTR studio CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a new Typolith project folder")
    p_init.add_argument("project", help="Target project directory")
    p_init.add_argument("--name", default=None, help="Human-readable project name")
    p_init.add_argument(
        "--profile",
        default="cu-synodal",
        help="Script profile (e.g. cu-synodal, pre-1918, belarusian-hist, polytonic, en-liturgical)",
    )
    p_init.add_argument("--raise-top", type=int, default=52, help="Default raise_top polygon shift in px")
    p_init.add_argument(
        "--auto-raise-top",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adapt raise_top ceiling to detected line pitch (default: enabled)",
    )
    p_init.set_defaults(func=_cmd_init)

    p_imp = sub.add_parser("import", help="Import image(s), PAGE/ALTO XML folder/ZIP, IIIF manifest, PDF, or DjVu into project")
    p_imp.add_argument("project", help="Existing Typolith project directory")
    p_imp.add_argument("source", help="Image, XML folder/ZIP, IIIF manifest URL/JSON, PDF, or DjVu path")
    p_imp.add_argument("--dpi", type=int, default=300, help="Rasterization DPI for PDF")
    p_imp.add_argument(
        "--pagexml",
        action="store_true",
        help="Require PAGE XML + image bundle import (fail if no PAGE XML pairs found)",
    )
    p_imp.add_argument(
        "--alto",
        action="store_true",
        help="Require ALTO XML + image bundle import (fail if no ALTO XML pairs found)",
    )
    p_imp.add_argument(
        "--iiif",
        action="store_true",
        help="Import canvases from a IIIF Presentation API v2/v3 manifest URL or JSON file",
    )
    p_imp.add_argument("--range", default=None, help="1-based canvas range for IIIF import (e.g. '1-5,10')")
    p_imp.add_argument("--max-pages", type=int, default=None, help="Maximum canvases to import from IIIF manifest")
    p_imp.add_argument("--max-width", type=int, default=None, help="Optional IIIF Image API width parameter (e.g. 1600)")
    p_imp.add_argument(
        "--mark-verified",
        action="store_true",
        help="Mark imported non-empty PAGE/ALTO XML lines as verified",
    )
    p_imp.add_argument(
        "--split-spreads",
        action="store_true",
        help="Automatically split detected 2-page spread images into separate pages",
    )
    p_imp.add_argument(
        "--rtl",
        action="store_true",
        help="Use right-to-left page ordering when splitting 2-page spreads",
    )
    p_imp.set_defaults(func=_cmd_import)

    p_sp = sub.add_parser(
        "split-spreads",
        help="Detect and split 2-page spread scans into individual pages (backing up originals)",
    )
    p_sp.add_argument("project", help="Existing Typolith project directory")
    p_sp.add_argument("--pages", default=None, help="Comma-separated page IDs or 1-based range (default: all)")
    p_sp.add_argument("--dry-run", action="store_true", help="Detect spreads without modifying project files")
    p_sp.add_argument("--force", action="store_true", help="Force splitting all selected pages even below detection threshold")
    p_sp.add_argument("--rtl", action="store_true", help="Right-to-left page order (right half first)")
    p_sp.add_argument("--min-aspect", type=float, default=1.25, help="Minimum width/height ratio to consider a spread (default: 1.25)")
    p_sp.add_argument("--overlap-px", type=int, default=0, help="Horizontal overlap margin in px (default: 0)")
    p_sp.add_argument("--overwrite-verified", action="store_true", help="Allow splitting pages containing Verified lines")
    p_sp.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")
    p_sp.set_defaults(func=_cmd_split_spreads)

    p_st = sub.add_parser("stats", help="Print project index statistics as JSON")
    p_st.add_argument("project", help="Existing Typolith project directory")
    p_st.set_defaults(func=_cmd_stats)

    p_rx = sub.add_parser("reindex", help="Rebuild SQLite FTS5 cache strictly from PAGE XML files")
    p_rx.add_argument("project", help="Existing Typolith project directory")
    p_rx.set_defaults(func=_cmd_reindex)

    p_seg = sub.add_parser("segment", help="Segment project pages into regions, baselines, and raised polygons")
    p_seg.add_argument("project", help="Existing Typolith project directory")
    p_seg.add_argument("--backend", default="auto", choices=["auto", "onnx-layout", "eynollah", "projection", "blla"], help="Layout engine")
    p_seg.add_argument("--layout-model", default=None, help="Optional custom ONNX layout model path")
    p_seg.add_argument("--device", default="auto", help="Compute device: auto, cuda, mps, or cpu")
    p_seg.add_argument(
        "--raise-top",
        "--raise-top-px",
        dest="raise_top",
        type=int,
        default=None,
        help="Override raise_top px above baseline",
    )
    p_seg.add_argument(
        "--auto-raise-top",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override automatic raise_top pitch adaptation (default: use project setting)",
    )
    p_seg.add_argument("--pages", default=None, help="Comma-separated page IDs (default: all)")
    p_seg.add_argument("--overwrite-verified", action="store_true", help="Allow re-segmenting verified lines")
    p_seg.set_defaults(func=_cmd_segment)

    p_ocr = sub.add_parser("ocr", help="Recognize segmented lines with an ONNX or Kraken optical model")
    p_ocr.add_argument("project", help="Existing Typolith project directory")
    p_ocr.add_argument("--model", required=True, help="Path to .onnx or .safetensors/.mlmodel weights")
    p_ocr.add_argument("--backend", default="auto", choices=["auto", "onnx", "kraken"], help="Optical backend")
    p_ocr.add_argument("--device", default="auto", help="Compute device: auto, cuda, mps, or cpu")
    p_ocr.add_argument("--low-conf", type=float, default=0.85, help="Flag lines below this confidence threshold")
    p_ocr.add_argument("--no-rubric", action="store_true", help="Disable automatic cinnabar rubrication detection")
    p_ocr.add_argument(
        "--rubric-preprocess",
        choices=["auto", "off", "cinnabar"],
        default="auto",
        help="Cinnabar ink normalization before optical OCR (default: auto)",
    )
    p_ocr.add_argument(
        "--normalize-dark",
        action="store_true",
        help="Lift underexposed shadow-dark line crops before optical OCR",
    )
    p_ocr.add_argument(
        "--restore-scan",
        choices=["off", "auto", "restore", "neural"],
        default=DEFAULT_RESTORE_MODE,
        help="Scan restoration mode before optical OCR (default: off)",
    )
    p_ocr.add_argument(
        "--power-mode",
        choices=["quiet", "normal", "max"],
        default="normal",
        help="CPU thread budget for ONNX optical OCR (default: normal)",
    )
    p_ocr.add_argument(
        "--secondary-model",
        default=None,
        help="Optional second optical model path for 2-model arbitration",
    )
    p_ocr.add_argument(
        "--auto-verify-agree",
        action="store_true",
        help="Automatically mark lines as verified when both models agree with high confidence",
    )
    p_ocr.add_argument(
        "--auto-verify-min-conf",
        type=float,
        default=0.90,
        help="Minimum confidence per model for auto-verification in 2-model arbitration (default: 0.90)",
    )
    p_ocr.add_argument(
        "--auto-route-scripts",
        action="store_true",
        help="Automatically route each line to a matching local script model via pre-OCR script detection",
    )
    p_ocr.add_argument(
        "--script-model",
        action="append",
        default=None,
        metavar="SCRIPT=PATH",
        help="Map a script key (cu, ru, el, la) to an optical model path; can be passed multiple times",
    )
    p_ocr.add_argument(
        "--route-min-conf",
        type=float,
        default=0.65,
        help="Minimum script classification confidence to route away from default --model (default: 0.65)",
    )
    p_ocr.add_argument("--pages", default=None, help="Comma-separated page IDs (default: all)")
    p_ocr.add_argument(
        "--fast-draft",
        action="store_true",
        help="Run fast draft mode on 12-in-1 packs (skip heavy teacher/arbiter escalation)",
    )
    p_ocr.add_argument(
        "--review-strictness",
        choices=["strict", "standard", "fast"],
        default=None,
        help="Proofreading sensitivity preset for conformal flagging: strict (0.05%%), standard (0.10%%), or fast (0.15%%)",
    )
    p_ocr.add_argument(
        "--recognition-mode",
        choices=["auto", "fast", "quality"],
        default="auto",
        help="Optical recognition mode: auto (default), fast (12-in-1 cascade), or quality (direct full-line teacher)",
    )
    p_ocr.set_defaults(func=_cmd_ocr)

    p_exp = sub.add_parser("export-onnx", help="Convert a Kraken checkpoint (.safetensors) to ONNX + metadata JSON")
    p_exp.add_argument("weights", help="Source Kraken checkpoint path")
    p_exp.add_argument("out", help="Output .onnx file path")
    p_exp.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    p_exp.set_defaults(func=_cmd_export_onnx)

    p_ext = sub.add_parser("extract-model", help="Extract a standalone single ONNX model (+ clean metadata) from a 12-in-1 pack")
    p_ext.add_argument("model", help="Source pack .onnx path")
    p_ext.add_argument("--component", choices=["teacher", "student", "skeptic"], default="teacher", help="Component to extract (default: teacher)")
    p_ext.add_argument("--out", required=True, help="Output .onnx file or destination directory")
    p_ext.set_defaults(func=_cmd_extract_model)

    p_hist = sub.add_parser("history", help="Inspect project and per-page processing log (models, devices, timings)")
    p_hist.add_argument("project", help="Existing Typolith project directory")
    p_hist.add_argument("--page", default=None, help="Filter by page ID")
    p_hist.add_argument("--operation", default=None, help="Filter by operation (segment, ocr, enhance)")
    p_hist.add_argument("--limit", type=int, default=200, help="Maximum entries to return (default: 200)")
    p_hist.add_argument("--json", action="store_true", help="Output full JSON payload")
    p_hist.set_defaults(func=_cmd_history)

    p_q = sub.add_parser("quantize-onnx", help="Quantize an optical ONNX model to dynamic or static INT8/UINT8 + metadata JSON")
    p_q.add_argument("model", help="Source .onnx optical model path")
    p_q.add_argument("--out", default=None, help="Output quantized .onnx file path (default: <stem>_int8.onnx)")
    p_q.add_argument("--mode", choices=["all", "linear"], default="all", help="Quantize all supported ops or linear layers only (default: all)")
    p_q.add_argument("--weight-type", choices=["quint8", "qint8"], default="quint8", help="Quantization weight type (default: quint8)")
    p_q.add_argument("--pre-process", action="store_true", help="Run ONNX shape inference preprocessing before quantization")
    p_q.add_argument("--quant-type", choices=["dynamic", "static"], default="dynamic", help="Dynamic or static calibrated quantization (default: dynamic)")
    p_q.add_argument("--calib-dir", default=None, help="Directory with representative line images for static INT8 calibration")
    p_q.add_argument("--calib-limit", type=int, default=64, help="Maximum calibration images for static quantization (default: 64)")
    p_q.add_argument("--quant-format", choices=["qdq", "qop"], default="qdq", help="Static quantization ONNX format (default: qdq)")
    p_q.add_argument("--calib-method", choices=["minmax", "percentile", "entropy"], default="minmax", help="Static calibration range method (default: minmax)")
    p_q.add_argument("--quant-dtype", choices=["u8s8", "s8s8"], default="u8s8", help="Static quantization activation/weight types: u8s8 or s8s8 (default: u8s8)")
    p_q.set_defaults(func=_cmd_quantize_onnx)

    p_opt = sub.add_parser(
        "optimize-model",
        help="Quantize an optical ONNX model to per-channel dynamic QUInt8 (preserving stem/head FP32)",
    )
    p_opt.add_argument("model", help="Source .onnx optical model path")
    p_opt.add_argument(
        "--out",
        default=None,
        help="Output INT8 .onnx path (default: <stem>.int8.onnx beside model)",
    )
    p_opt.add_argument(
        "--no-conv",
        action="store_true",
        help="Skip Conv layers and quantize MatMul/Gemm layers only",
    )
    p_opt.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")
    p_opt.set_defaults(func=_cmd_optimize_model)

    p_bench = sub.add_parser(
        "bench",
        help="Benchmark optical ONNX model throughput and print hardware profile metrics",
    )
    p_bench.add_argument("model", help="Optical .onnx model path")
    p_bench.add_argument(
        "--power-mode",
        choices=["quiet", "normal", "max"],
        default="normal",
        help="Execution thread budget for ONNX optical OCR (default: normal)",
    )
    p_bench.add_argument(
        "--lines",
        type=int,
        default=45,
        help="Number of synthetic lines to benchmark (default: 45)",
    )
    p_bench.add_argument("--device", default="auto", help="Compute device: auto, cuda, mps, or cpu")
    p_bench.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")
    p_bench.set_defaults(func=_cmd_bench)

    p_ver = sub.add_parser("verify", help="Verify flagged or anomalous lines with an OpenAI-compatible VLM")
    p_ver.add_argument("project", help="Existing Typolith project directory")
    p_ver.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible /v1 base URL")
    p_ver.add_argument("--model", required=True, help="VLM model name")
    p_ver.add_argument("--api-key-env", default=None, help="Environment variable holding optional Bearer token")
    p_ver.add_argument("--conf-threshold", type=float, default=0.85, help="Route lines below this confidence")
    p_ver.add_argument("--pages", default=None, help="Comma-separated page IDs (default: all)")
    p_ver.add_argument("--force-all", action="store_true", help="Verify all non-verified lines")
    p_ver.set_defaults(func=_cmd_verify)

    p_ex = sub.add_parser("export", help="Export project to Searchable PDF, Reprint PDF 1:1, ALTO, TEI, TEI Lex-0, DOCX, Markdown, Offline HTML Reader, PAGE XML, or train bundle")
    p_ex.add_argument("project", help="Existing Typolith project directory")
    p_ex.add_argument(
        "--format",
        required=True,
        help="Target export format (pdf, reprint-pdf, alto, tei, tei-lex0, dict-json, dict-sqlite, docx, markdown, dual-layer, pagexml, html-reader, train-bundle, epub3, or an installed export plugin ID)",
    )
    p_ex.add_argument("--out", required=True, help="Output file or directory path")
    p_ex.add_argument("--dpi", type=int, default=300, help="Target DPI for PDF coordinates")
    p_ex.add_argument("--font", default=None, help="Optional TTF/OTF font path for Searchable / Reprint PDF")
    p_ex.add_argument("--pages", default=None, help="Comma-separated page IDs (default: all)")
    p_ex.add_argument(
        "--paper",
        choices=["white", "warm"],
        default="white",
        help="Paper background tone for reprint-pdf (default: white)",
    )
    p_ex.add_argument(
        "--no-ornaments",
        action="store_true",
        help="Do not embed cleaned ornament/separator graphics in reprint-pdf",
    )
    p_ex.add_argument(
        "--include-unverified",
        action="store_true",
        help="Include unverified lines when exporting train-bundle",
    )
    p_ex.add_argument(
        "--dehyphenate",
        action="store_true",
        help="Join end-of-line broken words in Markdown, DOCX, TEI, TEI Lex-0, and HTML Reader exports",
    )
    p_ex.add_argument(
        "--include-polygons",
        action="store_true",
        help="Include full line polygons and baselines in dict-json / dict-sqlite v2 exports",
    )
    p_ex.add_argument("--dict-id", default=None, help="Stable dictionary identifier for canonical_id (dict-json / dict-sqlite)")
    p_ex.add_argument("--volume", default=None, help="Volume label for canonical_id and multi-volume merge")
    p_ex.add_argument("--source-url-template", default=None, help="Source page URL template ({page_id}, {image_filename}, {index})")
    p_ex.add_argument("--source-iiif-url-template", default=None, help="IIIF URL template ({page_id}, {image_filename}, {index})")
    p_ex.add_argument("--sigla-json", default=None, help="Path to sigla dictionary JSON file for citation resolution")
    p_ex.set_defaults(func=_cmd_export)

    p_ev = sub.add_parser("eval", help="Compute honest CER with and without combining diacritics")
    p_ev.add_argument("refs", help="Reference text or TSV file (id\\ttext[\\tconf] or page_id\\tline_id\\ttext[\\tconf])")
    p_ev.add_argument("preds", help="Prediction text or TSV file (id\\ttext[\\tconf] or page_id\\tline_id\\ttext[\\tconf])")
    p_ev.set_defaults(func=_cmd_eval)

    p_bat = sub.add_parser("batch", help="Run non-interactive import -> segment -> ocr -> export pipeline")
    p_bat.add_argument("project", help="Project directory (created if missing)")
    p_bat.add_argument("--source", default=None, help="Optional image folder, PDF, or DjVu to import")
    p_bat.add_argument("--dpi", type=int, default=300, help="DPI for PDF import and export")
    p_bat.add_argument(
        "--scope",
        choices=["all", "unverified", "range"],
        default="all",
        help="Target page scope (default: all)",
    )
    p_bat.add_argument("--range", default=None, help="1-based page range spec (e.g. '1-5,8') when --scope=range")
    p_bat.add_argument(
        "--steps",
        choices=["auto", "segment_and_ocr", "segment_only", "ocr_only"],
        default="auto",
        help="Processing steps (default: segment_and_ocr if --model given, else segment_only)",
    )
    p_bat.add_argument("--backend", default="auto", choices=["auto", "onnx-layout", "eynollah", "projection", "blla"], help="Layout backend")
    p_bat.add_argument("--layout-model", default=None, help="Optional custom ONNX layout model path")
    p_bat.add_argument("--device", default="auto", help="Compute device: auto, cuda, mps, or cpu")
    p_bat.add_argument("--model", default=None, help="Optional optical model path (.onnx / .safetensors)")
    p_bat.add_argument(
        "--restore-scan",
        choices=["off", "auto", "restore", "neural"],
        default=DEFAULT_RESTORE_MODE,
        help="Scan restoration mode before optical OCR (default: off)",
    )
    p_bat.add_argument(
        "--power-mode",
        choices=["quiet", "normal", "max"],
        default="normal",
        help="CPU thread budget for ONNX optical OCR (default: normal)",
    )
    p_bat.add_argument(
        "--fast-draft",
        action="store_true",
        help="Run fast draft mode on 12-in-1 packs (skip heavy teacher/arbiter escalation)",
    )
    p_bat.add_argument(
        "--review-strictness",
        choices=["strict", "standard", "fast"],
        default=None,
        help="Proofreading sensitivity preset for conformal flagging: strict (0.05%%), standard (0.10%%), or fast (0.15%%)",
    )
    p_bat.add_argument(
        "--recognition-mode",
        choices=["auto", "fast", "quality"],
        default="auto",
        help="Optical recognition mode: auto (default), fast (12-in-1 cascade), or quality (direct full-line teacher)",
    )
    p_bat.add_argument(
        "--auto-route-scripts",
        action="store_true",
        help="Automatically route each line to a matching local script model via pre-OCR script detection",
    )
    p_bat.add_argument(
        "--script-model",
        action="append",
        default=None,
        metavar="SCRIPT=PATH",
        help="Map a script key (cu, ru, el, la) to an optical model path; can be passed multiple times",
    )
    p_bat.add_argument(
        "--route-min-conf",
        type=float,
        default=0.65,
        help="Minimum script classification confidence to route away from default --model (default: 0.65)",
    )
    p_bat.add_argument(
        "--detect-styles",
        action="store_true",
        help="Detect inline typographic styles and script switches after processing",
    )
    p_bat.add_argument(
        "--overwrite-verified",
        action="store_true",
        help="Allow re-segmenting pages that contain verified lines",
    )
    p_bat.add_argument("--export-pdf", default=None, help="Optional Searchable PDF output path")
    p_bat.add_argument("--export-reprint-pdf", default=None, help="Optional 1:1 Digital Reprint PDF output path")
    p_bat.add_argument("--export-alto", default=None, help="Optional ALTO 4.4 folder or .zip output path")
    p_bat.add_argument("--export-docx", default=None, help="Optional DOCX output path")
    p_bat.add_argument("--export-md", default=None, help="Optional Markdown output path")
    p_bat.add_argument("--export-tei", default=None, help="Optional TEI P5 XML output path")
    p_bat.add_argument("--export-tei-lex0", default=None, help="Optional TEI Lex-0 dictionary XML output path")
    p_bat.add_argument("--export-dict-json", default=None, help="Optional structured dictionary JSON output path")
    p_bat.add_argument("--export-dict-sqlite", default=None, help="Optional structured dictionary SQLite FTS5 output path")
    p_bat.add_argument("--export-html-reader", default=None, help="Optional Offline HTML Reader .zip output path")
    p_bat.add_argument("--export-epub3", default=None, help="Optional EPUB 3.3 output path")
    p_bat.add_argument("--export-pagexml", default=None, help="Optional PAGE XML folder or .zip output path")
    p_bat.add_argument("--export-iiif", default=None, help="Optional IIIF annotations JSON output path")
    p_bat.add_argument(
        "--dehyphenate",
        action="store_true",
        help="Join end-of-line broken words in DOCX, Markdown, TEI, TEI Lex-0, and HTML Reader exports",
    )
    p_bat.add_argument(
        "--field-gate",
        action="store_true",
        help="Run non-destructive field-photo quality gate before processing and include report in summary",
    )
    p_bat.add_argument(
        "--field-gate-strict",
        action="store_true",
        help="Abort batch with exit code 2 (without modifying files) when field-gate finds high-severity issues",
    )
    p_bat.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary JSON output on stdout",
    )
    p_bat.add_argument(
        "--volume-lexicon",
        action="store_true",
        help="Harvest confirmed volume abbreviations and forms into the volume passport",
    )
    p_bat.add_argument(
        "--apply-volume-lexicon",
        action="store_true",
        help="Conservatively rescore unverified lines using confirmed volume abbreviations/forms before export",
    )
    p_bat.add_argument(
        "--dict-autopilot",
        action="store_true",
        help="Include dictionary autopilot audit in the volume passport",
    )
    p_bat.add_argument(
        "--dict-alphabet",
        choices=list(VALID_ALPHABET_PROFILES),
        default="auto",
        help="Historical alphabet profile for dictionary autopilot (default: auto)",
    )
    p_bat.add_argument(
        "--include-missed",
        action="store_true",
        help="Include missed-text diagnostics in batch volume passport",
    )
    p_bat.add_argument(
        "--passport-json",
        default=None,
        help="Optional path to atomically write unified volume quality passport JSON",
    )
    p_bat.add_argument(
        "--passport-md",
        default=None,
        help="Optional path to atomically write unified volume quality passport Markdown",
    )
    p_bat.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to atomically write batch JSON summary",
    )
    p_bat.set_defaults(func=_cmd_batch)

    p_fg = sub.add_parser("field-gate", help="Run non-destructive field-photo quality gate")
    p_fg.add_argument("project", help="Existing Typolith project directory")
    p_fg.add_argument("--page-id", default=None, help="Optional single page ID to inspect")
    p_fg.add_argument("--blur-threshold", type=float, default=45.0, help="Sharpness blur threshold (default: 45.0)")
    p_fg.add_argument("--near-dup-hamming", type=int, default=4, help="Max dHash Hamming distance for near-duplicates")
    p_fg.add_argument("--strict", action="store_true", help="Exit with code 2 when high-severity findings exist")
    p_fg.set_defaults(func=_cmd_field_gate)

    p_bk = sub.add_parser("backup", help="Export integrity-verified portable project zip archive")
    p_bk.add_argument("project", help="Existing Typolith project directory")
    p_bk.add_argument("out_zip", help="Output archive path (.zip)")
    p_bk.set_defaults(func=_cmd_backup)

    p_rs = sub.add_parser("restore", help="Verify and restore a portable project archive to a directory")
    p_rs.add_argument("archive_zip", help="Portable archive path (.zip)")
    p_rs.add_argument("dest_dir", help="Destination project directory")
    p_rs.add_argument("--overwrite", action="store_true", help="Replace non-empty destination directory")
    p_rs.set_defaults(func=_cmd_restore)

    p_fn = sub.add_parser("fonts", help="Inspect or verify bundled SIL OFL fonts")
    p_fn.add_argument("--verify", action="store_true", help="Exit with code 1 if required bundled fonts or checksums fail")
    p_fn.set_defaults(func=_cmd_fonts)

    p_qa = sub.add_parser("qa", help="Run document QA checks (homoglyphs, dangling marks, empty/stub lines)")
    p_qa.add_argument("project", help="Existing Typolith project directory")
    p_qa.add_argument("--max-issues", type=int, default=300, help="Maximum issues to include in output list")
    p_qa.set_defaults(func=_cmd_qa)

    p_da = sub.add_parser(
        "dict-audit",
        help="Audit dictionary headword alphabetical ordering across project pages",
    )
    p_da.add_argument("project", help="Existing Typolith project directory")
    p_da.add_argument(
        "--alphabet",
        choices=list(VALID_ALPHABET_PROFILES),
        default="auto",
        help="Historical alphabet collation rules (default: auto)",
    )
    p_da.add_argument(
        "--limit",
        type=int,
        default=300,
        help="Maximum detected headwords and anomalies to include in JSON output",
    )
    p_da.add_argument("--qa", action="store_true", help="Run full dictionary QA checks")
    p_da.add_argument(
        "--layout-mode",
        choices=list(VALID_LAYOUT_MODES),
        default="auto",
        help="Headword layout detection mode (default: auto)",
    )
    p_da.add_argument(
        "--numbering",
        choices=list(VALID_NUMBERING_MODES),
        default="auto",
        help="Continuous page or column numbering mode (default: auto)",
    )
    p_da.add_argument(
        "--no-multi-alphabet",
        action="store_true",
        help="Disable automatic splitting into main and supplement alphabet blocks",
    )
    p_da.add_argument(
        "--keep-apparatus",
        action="store_true",
        help="Include bottom critical apparatus / footnotes instead of excluding them",
    )
    p_da.set_defaults(func=_cmd_dict_audit)

    p_dx = sub.add_parser(
        "dict-xrefs",
        help="Resolve dictionary cross-references and detect broken links or OCR headword typos",
    )
    p_dx.add_argument("project", help="Existing Typolith project directory")
    p_dx.add_argument(
        "--alphabet",
        choices=list(VALID_ALPHABET_PROFILES),
        default="auto",
        help="Historical alphabet profile (default: auto)",
    )
    p_dx.add_argument(
        "--layout-mode",
        choices=list(VALID_LAYOUT_MODES),
        default="auto",
        help="Headword layout detection mode (default: auto)",
    )
    p_dx.add_argument(
        "--include-apparatus",
        action="store_true",
        help="Include bottom critical apparatus / footnotes instead of excluding them",
    )
    p_dx.add_argument(
        "--max-broken",
        type=int,
        default=200,
        help="Maximum broken references to include in report (default: 200)",
    )
    p_dx.add_argument(
        "--format",
        choices=["json", "md"],
        default="json",
        help="Output format (default: json)",
    )
    p_dx.add_argument("--output", default=None, help="Optional output file path")
    p_dx.set_defaults(func=_cmd_dict_xrefs)

    p_dm = sub.add_parser(
        "dict-merge",
        help="Merge multiple dictionary v2 JSON volumes with cross-volume reference resolution",
    )
    p_dm.add_argument("inputs", nargs="+", help="Input dictionary JSON volume files")
    p_dm.add_argument("--out-json", default=None, help="Merged dictionary JSON output path")
    p_dm.add_argument("--out-sqlite", default=None, help="Merged dictionary SQLite FTS5 output path")
    p_dm.add_argument("--dict-id", default=None, help="Stable dictionary identifier for canonical_id")
    p_dm.add_argument("--sigla-json", default=None, help="Optional sigla JSON file for citation resolution")
    p_dm.set_defaults(func=_cmd_dict_merge)

    p_dap = sub.add_parser(
        "dict-autopilot",
        help="Run unified dictionary QA, article structure checks, and priority page ranking",
    )
    p_dap.add_argument("project", help="Existing Typolith project directory")
    p_dap.add_argument(
        "--alphabet",
        choices=list(VALID_ALPHABET_PROFILES),
        default="auto",
        help="Historical alphabet profile (default: auto)",
    )
    p_dap.add_argument(
        "--layout-mode",
        choices=list(VALID_LAYOUT_MODES),
        default="auto",
        help="Headword layout detection mode (default: auto)",
    )
    p_dap.add_argument(
        "--numbering",
        choices=list(VALID_NUMBERING_MODES),
        default="auto",
        help="Continuous page or column numbering mode (default: auto)",
    )
    p_dap.add_argument(
        "--no-multi-alphabet",
        action="store_true",
        help="Disable automatic splitting into main and supplement alphabet blocks",
    )
    p_dap.add_argument(
        "--keep-apparatus",
        action="store_true",
        help="Include bottom critical apparatus / footnotes instead of excluding them",
    )
    p_dap.add_argument(
        "--include-missed",
        action="store_true",
        help="Include project-wide missed-text diagnostics in priority scoring",
    )
    p_dap.add_argument(
        "--max-pages",
        type=int,
        default=30,
        help="Maximum priority pages to include in the ranked report (default: 30)",
    )
    p_dap.add_argument("--out-json", default=None, help="Write JSON autopilot report to file")
    p_dap.add_argument("--out-md", default=None, help="Write Markdown autopilot report to file")
    p_dap.add_argument("--md", action="store_true", help="Print Markdown report to stdout instead of JSON")
    p_dap.set_defaults(func=_cmd_dict_autopilot)

    p_vl = sub.add_parser(
        "volume-lexicon",
        help="Extract confirmed volume abbreviations/forms and optionally rescore unverified lines",
    )
    p_vl.add_argument("project", help="Existing Typolith project directory")
    p_vl.add_argument("--min-pages", type=int, default=3, help="Minimum distinct pages (default: 3)")
    p_vl.add_argument("--min-count", type=int, default=3, help="Minimum total occurrences (default: 3)")
    p_vl.add_argument("--min-conf", type=float, default=0.90, help="Minimum confidence for unverified source lines (default: 0.90)")
    p_vl.add_argument("--rescore", action="store_true", help="Preview conservative volume lexicon rescoring proposals")
    p_vl.add_argument("--apply", action="store_true", help="Apply conservative volume lexicon proposals to unverified lines")
    p_vl.add_argument("--max-proposals", type=int, default=200, help="Max proposals to include (default: 200)")
    p_vl.add_argument("--out-json", default=None, help="Write JSON output to file")
    p_vl.set_defaults(func=_cmd_volume_lexicon)

    p_pp = sub.add_parser(
        "passport",
        help="Build unified volume quality passport (traffic-light zones, optional dictionary autopilot and volume lexicon)",
    )
    p_pp.add_argument("project", help="Existing Typolith project directory")
    p_pp.add_argument("--dict-autopilot", action="store_true", help="Include dictionary autopilot diagnostics")
    p_pp.add_argument("--dict-alphabet", choices=list(VALID_ALPHABET_PROFILES), default="auto", help="Historical alphabet profile (default: auto)")
    p_pp.add_argument("--layout-mode", choices=list(VALID_LAYOUT_MODES), default="auto", help="Headword layout mode (default: auto)")
    p_pp.add_argument("--numbering", choices=list(VALID_NUMBERING_MODES), default="auto", help="Continuous numbering mode (default: auto)")
    p_pp.add_argument("--include-missed", action="store_true", help="Include missed-text diagnostics")
    p_pp.add_argument("--volume-lexicon", action="store_true", help="Include adaptive volume lexicon summary")
    p_pp.add_argument("--max-pages", type=int, default=50, help="Max problem pages in report (default: 50)")
    p_pp.add_argument("--worst-lines", type=int, default=30, help="Max worst lines in report (default: 30)")
    p_pp.add_argument("--out-json", default=None, help="Write JSON passport to file")
    p_pp.add_argument("--out-md", default=None, help="Write Markdown passport to file")
    p_pp.add_argument("--md", action="store_true", help="Print Markdown passport to stdout instead of JSON")
    p_pp.set_defaults(func=_cmd_passport)

    p_dp = sub.add_parser(
        "dictionary",
        help="Parse dictionary entries (headwords, variants, grammar, senses, citations, cross-refs) and export JSON/SQLite",
    )
    p_dp.add_argument("project", help="Existing Typolith project directory")
    p_dp.add_argument(
        "--alphabet",
        choices=list(VALID_ALPHABET_PROFILES),
        default="auto",
        help="Historical alphabet profile (default: auto)",
    )
    p_dp.add_argument(
        "--layout-mode",
        choices=list(VALID_LAYOUT_MODES),
        default="auto",
        help="Headword layout detection mode (default: auto)",
    )
    p_dp.add_argument(
        "--keep-apparatus",
        action="store_true",
        help="Include bottom critical apparatus / footnotes when grouping entries",
    )
    p_dp.add_argument(
        "--no-dehyphenate",
        action="store_true",
        help="Do not join end-of-line hyphenations when building entry text",
    )
    p_dp.add_argument("--query", default="", help="Optional diacritic-insensitive filter query")
    p_dp.add_argument("--limit", type=int, default=50, help="Maximum entries to print (default: 50)")
    p_dp.add_argument("--json", action="store_true", help="Output structured JSON to stdout")
    p_dp.add_argument("--out-json", default=None, help="Write structured dictionary JSON to file")
    p_dp.add_argument("--out-sqlite", default=None, help="Write indexed dictionary SQLite FTS5 DB to file")
    p_dp.set_defaults(func=_cmd_dictionary)

    p_col = sub.add_parser(
        "collate",
        help="Collate multiple editions or witnesses and export TEI P5 apparatus / HTML / JSON",
    )
    p_col.add_argument("--project", default=None, help="Base Typolith project directory (siglum A)")
    p_col.add_argument("--base", default=None, help="Alternative base witness path (.txt, .xml, or project dir)")
    p_col.add_argument(
        "--witness",
        action="append",
        required=True,
        help="Other witness as SIGLUM=PATH (or PATH), repeatable",
    )
    p_col.add_argument(
        "--mode",
        choices=["orthographic", "diplomatic"],
        default="orthographic",
        help="Alignment normalization mode (default: orthographic)",
    )
    p_col.add_argument(
        "--conf-threshold",
        type=float,
        default=0.72,
        help="OCR confidence threshold below which cross-witness repair suggestions trigger",
    )
    p_col.add_argument("--out-tei", default=None, help="Write TEI P5 Critical Apparatus XML")
    p_col.add_argument("--out-html", default=None, help="Write standalone HTML collation table")
    p_col.add_argument("--out-json", default=None, help="Write JSON collation report")
    p_col.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    p_col.set_defaults(func=_cmd_collate)

    p_ds = sub.add_parser(
        "detect-styles",
        help="Detect script switches (CS/Greek/Latin) and typographic styles (bold/italic/spaced) on a page",
    )
    p_ds.add_argument("project", help="Existing Typolith project directory")
    p_ds.add_argument("--page", required=True, help="Target page ID")
    p_ds.add_argument(
        "--no-visual",
        action="store_true",
        help="Disable Pillow/NumPy visual stroke/slant analysis and inspect text only",
    )
    p_ds.add_argument(
        "--apply",
        action="store_true",
        help="Write detected non-overlapping spans into PAGE XML line styles",
    )
    p_ds.add_argument(
        "--neural",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable ONNX style detection (default: auto when model is available)",
    )
    p_ds.set_defaults(func=_cmd_detect_styles)

    p_bl = sub.add_parser(
        "book-lexicon",
        help="Learn high-precision word correction rules from verified pages and apply to unverified lines",
    )
    p_bl.add_argument("project", help="Existing Typolith project directory")
    p_bl.add_argument(
        "--min-verified-pages",
        type=int,
        default=3,
        help="Minimum verified pages required for book readiness indicator (default: 3)",
    )
    p_bl.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="Minimum occurrences of an optical -> verified replacement rule (default: 2)",
    )
    p_bl.add_argument(
        "--min-precision",
        type=float,
        default=0.85,
        help="Minimum rule precision over verified occurrences (default: 0.85)",
    )
    p_bl.add_argument("--pages", default=None, help="Comma-separated page IDs for --apply (default: all)")
    p_bl.add_argument(
        "--apply",
        action="store_true",
        help="Apply learned rules to unverified lines (preserving Verified lines)",
    )
    p_bl.set_defaults(func=_cmd_book_lexicon)

    p_ty = sub.add_parser(
        "typos",
        help="Detect and optionally fix book-wide OCR typos via frequency dictionary",
    )
    p_ty.add_argument("project", help="Existing Typolith project directory")
    p_ty.add_argument(
        "--filter",
        choices=list(VALID_CLUSTER_FILTERS),
        default="typos",
        help="Cluster filter mode (default: typos)",
    )
    p_ty.add_argument("--q", default="", help="Optional diacritic-insensitive word filter")
    p_ty.add_argument("--limit", type=int, default=50, help="Maximum clusters to show (default: 50)")
    p_ty.add_argument(
        "--apply-min-conf",
        type=float,
        default=None,
        help="Apply suggestions with confidence >= threshold in batch",
    )
    p_ty.add_argument(
        "--include-verified",
        action="store_true",
        help="Also update Verified lines when using --apply-min-conf",
    )
    p_ty.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")
    p_ty.set_defaults(func=_cmd_typos)

    p_nt = sub.add_parser(
        "notes",
        help="Link footnote regions and marginalia annotations to body lines",
    )
    p_nt.add_argument("project", help="Existing Typolith project directory")
    p_nt.add_argument("--pages", default=None, help="Comma-separated page IDs or 1-based range (default: all)")
    p_nt.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")
    p_nt.set_defaults(func=_cmd_notes)

    p_tb = sub.add_parser(
        "tables",
        help="Extract structured row/column grids from table regions",
    )
    p_tb.add_argument("project", help="Existing Typolith project directory")
    p_tb.add_argument("--pages", default=None, help="Comma-separated page IDs or 1-based range (default: all)")
    p_tb.add_argument(
        "--format",
        choices=["text", "markdown", "json"],
        default="text",
        help="Output format (default: text)",
    )
    p_tb.set_defaults(func=_cmd_tables)

    p_alm = sub.add_parser(
        "adapt-lm",
        help="Build, inspect, toggle, or delete the adaptive character language model for a book",
    )
    p_alm.add_argument("project", help="Existing Typolith project directory")
    p_alm.add_argument("--min-pages", type=int, default=5, help="Minimum verified pages required (default: 5)")
    p_alm.add_argument("--order", type=int, default=5, help="Character n-gram order (default: 5)")
    p_alm.add_argument("--min-count", type=int, default=2, help="Minimum n-gram frequency (default: 2)")
    p_alm.add_argument("--weight", type=float, default=0.45, help="Blending weight [0..1] (default: 0.45)")
    p_alm.add_argument("--force", action="store_true", help="Allow building from >= 10 lines when < min-pages verified")
    p_alm.add_argument("--status", action="store_true", help="Print current book LM status without training")
    p_alm.add_argument("--enable", action="store_true", help="Enable existing book LM")
    p_alm.add_argument("--disable", action="store_true", help="Disable existing book LM")
    p_alm.add_argument("--delete", action="store_true", help="Delete persisted book LM files")
    p_alm.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")
    p_alm.set_defaults(func=_cmd_adapt_lm)

    p_abk = sub.add_parser(
        "adapt-book",
        help="Adapt optical recognition and book models from verified lines in this project",
    )
    p_abk.add_argument("project", help="Existing Typolith project directory")
    p_abk.add_argument(
        "action",
        nargs="?",
        default="train",
        choices=["status", "train", "enable", "disable", "delete"],
        help="Action to perform (default: train)",
    )
    p_abk.add_argument("--model", default=None, help="Path to installed .onnx optical model")
    p_abk.add_argument("--device", default="auto", help="Compute device (auto, cpu, gpu)")
    p_abk.add_argument("--power-mode", default="normal", choices=["quiet", "normal", "max"], help="CPU power mode")
    p_abk.add_argument("--min-lines", type=int, default=8, help="Minimum verified lines (default: 8)")
    p_abk.add_argument("--max-lines", type=int, default=320, help="Maximum lines used for training (default: 320)")
    p_abk.add_argument("--no-lm", action="store_true", help="Skip updating book language model")
    p_abk.add_argument("--refine-flagged", action="store_true", help="Immediately re-check flagged lines after training")
    p_abk.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")
    p_abk.set_defaults(func=_cmd_adapt_book)

    p_ih = sub.add_parser("import-hypotheses", help="Import secondary model readings from TSV and flag disagreements")
    p_ih.add_argument("project", help="Existing Typolith project directory")
    p_ih.add_argument("tsv", help="Path to TSV file (line_id\\ttext[\\tconf] or page_id\\tline_id\\ttext[\\tconf])")
    p_ih.add_argument("--source", default="vlm", choices=["vlm", "optical", "manual"], help="Hypothesis source slot")
    p_ih.add_argument("--model-id", default=None, help="Optional model identifier label")
    p_ih.add_argument("--no-flag-disagree", action="store_true", help="Store hypotheses without setting disagree status")
    p_ih.set_defaults(func=_cmd_import_hypotheses)

    p_sv = sub.add_parser("serve", help="Run local Typolith HTTP API and UI server")
    p_sv.add_argument("project", help="Existing Typolith project directory")
    p_sv.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_sv.add_argument("--port", type=int, default=8765, help="Bind port (0 chooses an ephemeral free port)")
    p_sv.add_argument("--open", action="store_true", help="Open Typolith studio in the default web browser")
    p_sv.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show full HTTP request and server startup logs",
    )
    p_sv.set_defaults(func=_cmd_serve)

    def _add_accuracy_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--power-mode",
            choices=["quiet", "normal", "max"],
            default="normal",
            help="CPU thread budget for ONNX optical dry-runs (default: normal)",
        )
        p.add_argument(
            "--rubric-preprocess",
            choices=["auto", "off", "cinnabar"],
            default="auto",
            help="Cinnabar ink normalization before dry-run OCR (default: auto)",
        )
        p.add_argument(
            "--normalize-dark",
            action="store_true",
            help="Lift underexposed shadow-dark line crops before dry-run OCR",
        )
        p.add_argument(
            "--restore-scan",
            choices=["off", "auto", "restore", "neural"],
            default=DEFAULT_RESTORE_MODE,
            help="Scan restoration mode before dry-run OCR (default: off)",
        )
        p.add_argument("--json", action="store_true", help="Print full machine-readable JSON output")

    p_acc = sub.add_parser(
        "accuracy",
        help="Evaluate CER against verified lines, reference texts, or compare two models (A/B)",
    )
    acc_sub = p_acc.add_subparsers(dest="accuracy_command", required=True)

    p_acc_ver = acc_sub.add_parser(
        "verified",
        help="Auto-CER on verified lines vs stored optical hypotheses and optional candidate model",
    )
    p_acc_ver.add_argument("project", help="Existing Typolith project directory")
    p_acc_ver.add_argument(
        "--scope",
        choices=["project", "page"],
        default=None,
        help="Evaluation scope (defaults to page when --page is given, otherwise project)",
    )
    p_acc_ver.add_argument("--page", default=None, help="Target page ID when evaluating a single page")
    p_acc_ver.add_argument("--compare-model", default=None, help="Optional candidate model path for dry-run delta")
    p_acc_ver.add_argument("--max-lines", type=int, default=200, help="Maximum per-line entries in JSON output")
    _add_accuracy_common_flags(p_acc_ver)
    p_acc_ver.set_defaults(func=_cmd_accuracy_verified)

    p_acc_ref = acc_sub.add_parser(
        "reference",
        help="Evaluate a page or candidate model against an external reference file",
    )
    p_acc_ref.add_argument("project", help="Existing Typolith project directory")
    p_acc_ref.add_argument("--page", required=True, help="Target page ID")
    p_acc_ref.add_argument("--reference", required=True, help="Path to reference .txt, .tsv, or PAGE .xml file")
    p_acc_ref.add_argument(
        "--format",
        choices=["auto", "continuous", "lines", "tsv", "pagexml"],
        default="auto",
        help="Reference format (default: auto)",
    )
    p_acc_ref.add_argument("--model", default=None, help="Optional model path to dry-run instead of saved page text")
    p_acc_ref.add_argument(
        "--no-dehyphenate",
        action="store_true",
        help="Disable end-of-line hyphen joining in continuous mode",
    )
    p_acc_ref.add_argument("--max-lines", type=int, default=200, help="Maximum per-line entries in JSON output")
    _add_accuracy_common_flags(p_acc_ref)
    p_acc_ref.set_defaults(func=_cmd_accuracy_reference)

    p_acc_cmp = acc_sub.add_parser(
        "compare",
        help="Reference-free A/B dry-run comparison of two optical models on a page",
    )
    p_acc_cmp.add_argument("project", help="Existing Typolith project directory")
    p_acc_cmp.add_argument("--page", required=True, help="Target page ID")
    p_acc_cmp.add_argument("--model-a", required=True, help="Path to Model A (.onnx or Kraken checkpoint)")
    p_acc_cmp.add_argument("--model-b", required=True, help="Path to Model B (.onnx or Kraken checkpoint)")
    p_acc_cmp.add_argument(
        "--all-lines",
        action="store_true",
        help="Include matching lines as well as disagreements",
    )
    p_acc_cmp.add_argument("--max-show", type=int, default=20, help="Maximum lines to print in console output")
    _add_accuracy_common_flags(p_acc_cmp)
    p_acc_cmp.set_defaults(func=_cmd_accuracy_compare)

    p_pk = sub.add_parser("pack", help="Create, inspect, verify, install, list, uninstall, or export .typolith-pack bundles")
    pk_sub = p_pk.add_subparsers(dest="pack_action", required=True)

    def _models_flags(sp: argparse.ArgumentParser, packs: bool = True) -> None:
        sp.add_argument("--models-dir", default="models", help="Models directory (default: ./models)")
        if packs:
            sp.add_argument("--packs-dir", default=None, help="Pack records directory (default: <models-dir>/packs)")

    pk_create = pk_sub.add_parser("create", help="Build a pack from model/palette/style files")
    pk_create.add_argument("out", help="Output .typolith-pack path")
    pk_create.add_argument("--id", required=True, help="Pack id (lowercase letters, digits, . _ -)")
    pk_create.add_argument("--name", required=True, help="Human-readable pack name")
    pk_create.add_argument("--version", default="1.0.0")
    pk_create.add_argument("--description", default="")
    pk_create.add_argument("--author", default="")
    pk_create.add_argument("--license", default="CC-BY-4.0")
    pk_create.add_argument("--script-profile", action="append", default=None, help="Repeatable")
    pk_create.add_argument("--language", action="append", default=None, help="Repeatable")
    pk_create.add_argument("--ocr-model", default=None, help="ONNX optical model")
    pk_create.add_argument("--ocr-model-int8", default=None, help="Optional INT8 quantized ONNX optical model (*.int8.onnx)")
    pk_create.add_argument("--ocr-student", default=None, help="Optional distilled student ONNX model (*.student.onnx)")
    pk_create.add_argument("--ocr-student-int8", default=None, help="Optional INT8 student ONNX model (*.student.int8.onnx)")
    pk_create.add_argument("--ocr-student-meta", default=None, help="Optional student metadata JSON (*.student.typolith-model.json)")
    pk_create.add_argument("--ocr-meta", default=None, help="Model metadata JSON")
    pk_create.add_argument("--charlm", default=None, help="Character language model file")
    pk_create.add_argument("--charlm-bin", default=None, help="Optional binary character language model (*.charlm.bin)")
    pk_create.add_argument("--lexicon", default=None, help="Optional compact lexicon table (*.lexicon.tsv.gz)")
    pk_create.add_argument("--palette", default=None, help="Grapheme palette JSON")
    pk_create.add_argument("--style-rules", default=None, help="Style rules JSON")
    pk_create.add_argument("--export-css", default=None, help="Export CSS file")
    pk_create.set_defaults(func=_cmd_pack)

    pk_inspect = pk_sub.add_parser("inspect", help="Print the verified manifest")
    pk_inspect.add_argument("pack", help=".typolith-pack file")
    pk_inspect.set_defaults(func=_cmd_pack)

    pk_verify = pk_sub.add_parser("verify", help="Verify hashes; exit code 1 on failure")
    pk_verify.add_argument("pack", help=".typolith-pack file")
    pk_verify.set_defaults(func=_cmd_pack)

    pk_install = pk_sub.add_parser("install", help="Install a verified pack")
    pk_install.add_argument("pack", help=".typolith-pack file")
    pk_install.add_argument("--overwrite", action="store_true", help="Replace an already installed pack")
    _models_flags(pk_install)
    pk_install.set_defaults(func=_cmd_pack)

    pk_list = pk_sub.add_parser("list", help="List installed packs")
    _models_flags(pk_list)
    pk_list.set_defaults(func=_cmd_pack)

    pk_un = pk_sub.add_parser("uninstall", help="Remove an installed pack and its model files")
    pk_un.add_argument("pack_id", help="Installed pack id")
    _models_flags(pk_un)
    pk_un.set_defaults(func=_cmd_pack)

    pk_ex = pk_sub.add_parser("export", help="Package an installed model (<models-dir>/<model_id>.onnx) as a pack")
    pk_ex.add_argument("model_id", help="Model id (file stem)")
    pk_ex.add_argument("--out", required=True, help="Output .typolith-pack path")
    pk_ex.add_argument("--name", default=None)
    pk_ex.add_argument("--version", default="1.0.0")
    pk_ex.add_argument("--description", default="")
    pk_ex.add_argument("--author", default="")
    pk_ex.add_argument("--license", default="")
    _models_flags(pk_ex, packs=False)
    pk_ex.set_defaults(func=_cmd_pack)

    pk_ct = pk_sub.add_parser("contract", help="Verify pack contract, shared resources, and recalibration plan")
    pk_ct.add_argument("pack", help=".typolith-pack file")
    pk_ct.add_argument("--shared-dir", action="append", default=None, help="Shared model directory (repeatable)")
    pk_ct.add_argument("--diff-against", default=None, help="Older .typolith-pack or contract JSON for impact planning")
    pk_ct.add_argument("--json", action="store_true", help="Output result as JSON")
    pk_ct.set_defaults(func=_cmd_pack)

    p_au = sub.add_parser("audit", help="Book-wide quality audit (metrics, flagged ranges, review queue)")
    p_au.add_argument("project", help="Existing Typolith project directory")
    p_au.add_argument("--out-html", default=None, help="Write a standalone HTML report to this path")
    p_au.add_argument("--json", action="store_true", help="Print the full report as JSON")
    p_au.add_argument("--low-conf-threshold", type=float, default=0.78, help="Low-confidence threshold (default: 0.78)")
    p_au.set_defaults(func=_cmd_audit)

    p_fa = sub.add_parser(
        "factory",
        help="Process many volumes (project folders or image folders) with resumable checkpoints and a batch report",
    )
    p_fa.add_argument("inputs", nargs="+", help="One or more existing projects or image folders")
    p_fa.add_argument("--out-dir", required=True, help="Output root (projects/, factory_state.json, factory_report.*)")
    p_fa.add_argument("--model", default=None, help="Optical model path; enables segment+OCR of pages without lines")
    p_fa.add_argument("--backend", default=None, choices=["auto", "onnx-layout", "eynollah", "projection", "blla"], help="Layout backend; given alone, only segments")
    p_fa.add_argument("--layout-model", default=None, help="Optional custom ONNX layout model path")
    p_fa.add_argument("--device", default="auto", help="Compute device: auto, cuda, mps, or cpu")
    p_fa.add_argument(
        "--script-profile",
        default="cu-synodal",
        help="Script profile for newly created projects (e.g. cu-synodal, pre-1918, belarusian-hist, polytonic, en-liturgical)",
    )
    p_fa.add_argument("--low-conf-threshold", type=float, default=0.78)
    p_fa.add_argument("--detect-styles", action="store_true", help="Detect inline styles after processing")
    p_fa.add_argument("--resume", dest="resume", action="store_true", default=True, help="Skip finished volumes (default)")
    p_fa.add_argument("--no-resume", dest="resume", action="store_false", help="Reprocess all volumes")
    p_fa.add_argument("--json", action="store_true", help="Print the full batch report as JSON")
    p_fa.set_defaults(func=_cmd_factory)

    p_qs = sub.add_parser("quire-split", help="Split a project into quire packages for parallel editing")
    p_qs.add_argument("project", help="Existing Typolith project directory")
    p_qs.add_argument("--out", required=True, help="Output directory for quires")
    p_qs.add_argument("--pages-per-quire", type=int, default=20)
    p_qs.add_argument("--editors", default=None, help="Comma-separated editor names assigned round-robin")
    p_qs.add_argument("--json", action="store_true")
    p_qs.set_defaults(func=_cmd_quire_split)

    p_qm = sub.add_parser("quire-merge", help="Three-way merge an edited quire back into the project")
    p_qm.add_argument("project", help="Existing Typolith project directory")
    p_qm.add_argument("quire", help="Edited quire directory (contains quire.json)")
    p_qm.add_argument("--editor", default="reviewer")
    p_qm.add_argument("--prefer-incoming", action="store_true", help="Take the quire's text on conflict")
    p_qm.add_argument("--json", action="store_true", help="Accepted for symmetry; output is always JSON")
    p_qm.set_defaults(func=_cmd_quire_merge)

    p_mt = sub.add_parser("missed-text", help="Scan a project for missed text and compute volume completeness")
    p_mt.add_argument("project", help="Existing Typolith project directory")
    p_mt.add_argument("--page", default=None, help="Restrict scan to a single page id")
    p_mt.add_argument("--dictionary", action="store_true", help="Enable dictionary continuity checks")
    p_mt.add_argument("--refresh", action="store_true", help="Bypass cached report and rescan images")
    p_mt.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    p_mt.add_argument("--json-out", default=None, help="Write JSON report to path")
    p_mt.add_argument("--md-out", default=None, help="Write Markdown handover report to path")
    p_mt.set_defaults(func=_cmd_missed_text)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
