"""Background resumable batch processing manager with rolling ETA and fault isolation."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Mapping

from typolith.storage.project import parse_page_range

BATCH_JOB_META_KEY = "batch_job_latest"


def resolve_batch_targets(
    proj: Any, params: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """Resolve target page ids and skipped verified page ids for a batch request."""
    scope = str(params.get("scope", "unverified"))
    steps = str(params.get("steps", "segment_and_ocr"))
    overwrite_verified = bool(params.get("overwrite_verified", False))
    model_path = params.get("model_path")

    all_pages = list(proj.manifest.pages)
    known_pages = set(all_pages)

    if scope == "all":
        target_ids = list(all_pages)
    elif scope == "unverified":
        summaries = proj.index.list_pages()
        status_by_id = {str(s["id"]): str(s["status"]) for s in summaries}
        target_ids = [pid for pid in all_pages if status_by_id.get(pid) != "verified"]
    elif scope == "selected":
        req_ids = params.get("page_ids") or []
        seen: set[str] = set()
        target_ids = []
        for pid in req_ids:
            pid_s = str(pid)
            if pid_s not in known_pages:
                raise KeyError(f"Unknown page id: {pid_s}")
            if pid_s not in seen:
                seen.add(pid_s)
                target_ids.append(pid_s)
    elif scope == "range":
        page_range = params.get("page_range")
        if not page_range:
            raise ValueError("page_range is required when scope='range'")
        idxs = parse_page_range(str(page_range), len(all_pages))
        target_ids = [all_pages[i] for i in idxs]
    else:
        raise ValueError(f"Unsupported scope: {scope}")

    if steps in ("segment_and_ocr", "ocr_only"):
        if not model_path or not str(model_path).strip():
            raise ValueError("model_path is required when steps include OCR")

    skipped_verified: list[str] = []
    run_ids: list[str] = []
    if steps in ("segment_and_ocr", "segment_only") and not overwrite_verified:
        for pid in target_ids:
            page = proj.get_page(pid)
            has_verified = any(
                ln.status == "verified"
                for reg in page.regions
                for ln in reg.lines
            )
            if has_verified:
                skipped_verified.append(pid)
            else:
                run_ids.append(pid)
    else:
        run_ids = list(target_ids)

    return run_ids, skipped_verified


class BatchJobManager:
    """Thread-safe background batch job manager with StateDB resume journal."""

    def __init__(self, max_finished_jobs: int = 20) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._started_mono: dict[str, float] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._page_durations: dict[str, deque[float]] = {}
        self._active_job_id: str | None = None
        self._max_finished_jobs = max(1, int(max_finished_jobs))

    def _compute_rate_eta_locked(self, job_id: str, remaining: int) -> tuple[float | None, float | None]:
        durs = self._page_durations.get(job_id)
        if not durs:
            return None, None
        avg = sum(durs) / len(durs)
        if avg <= 0.0:
            return None, None
        pages_per_min = round(60.0 / avg, 2)
        eta_sec = round(max(0.0, avg * max(0, remaining)), 1)
        return eta_sec, pages_per_min

    def _snapshot_locked(self, job_id: str) -> dict[str, Any]:
        job = self._jobs[job_id]
        snap = dict(job)
        snap["failed_pages"] = [dict(x) for x in job.get("failed_pages", ())]
        snap["processed_pages"] = list(job.get("processed_pages", ()))
        snap["skipped_verified"] = list(job.get("skipped_verified", ()))
        snap["skipped_empty"] = list(job.get("skipped_empty", ()))
        if snap.get("status") == "running":
            started = self._started_mono.get(job_id)
            if started is not None:
                snap["elapsed_sec"] = round(time.monotonic() - started, 2)
        return snap

    def _trim_finished_locked(self) -> None:
        finished = [
            jid for jid, job in self._jobs.items() if job.get("status") != "running"
        ]
        excess = len(finished) - self._max_finished_jobs
        if excess <= 0:
            return
        finished.sort(key=lambda jid: float(self._jobs[jid].get("started_at", 0.0)))
        for jid in finished[:excess]:
            self._jobs.pop(jid, None)
            self._started_mono.pop(jid, None)
            self._cancel_events.pop(jid, None)
            self._page_durations.pop(jid, None)

    @staticmethod
    def _persist_journal_safe(proj: Any, journal: dict[str, Any]) -> None:
        try:
            proj.state_db.set_meta(BATCH_JOB_META_KEY, journal)
        except Exception:
            pass

    def _build_journal_locked(
        self,
        job_id: str,
        *,
        params: dict[str, Any],
        target_page_ids: list[str],
    ) -> dict[str, Any]:
        job = self._jobs[job_id]
        return {
            "job_id": job_id,
            "status": job["status"],
            "params": dict(params),
            "target_page_ids": list(target_page_ids),
            "completed_page_ids": list(job["processed_pages"]),
            "skipped_verified": list(job["skipped_verified"]),
            "skipped_empty": list(job["skipped_empty"]),
            "failed_pages": [dict(x) for x in job["failed_pages"]],
            "total_lines": int(job["total_lines"]),
            "styles_updated_lines": int(job["styles_updated_lines"]),
            "style_engine": job["style_engine"],
            "engine": job["engine"],
            "updated_at": float(job["updated_at"]),
        }

    def get_resumable_job(self, proj: Any) -> dict[str, Any] | None:
        """Return summary of an interrupted/partially failed batch job if pages remain."""
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.get("status") == "running":
                    return None
        meta = proj.state_db.get_meta(BATCH_JOB_META_KEY)
        if not isinstance(meta, dict):
            return None
        manifest_set = set(proj.manifest.pages)
        target_ids = [str(x) for x in (meta.get("target_page_ids") or []) if str(x) in manifest_set]
        completed = [str(x) for x in (meta.get("completed_page_ids") or []) if str(x) in manifest_set]
        skipped_empty = [str(x) for x in (meta.get("skipped_empty") or []) if str(x) in manifest_set]
        settled = set(completed) | set(skipped_empty)
        remaining = [pid for pid in target_ids if pid not in settled]
        if not remaining:
            return None
        params = dict(meta.get("params") or {})
        failed_pages = [
            {"page_id": str(x.get("page_id", "")), "error": str(x.get("error", ""))}
            for x in (meta.get("failed_pages") or [])
            if isinstance(x, dict)
        ]
        return {
            "job_id": str(meta.get("job_id") or ""),
            "status": str(meta.get("status") or "cancelled"),
            "scope": str(params.get("scope") or "unverified"),
            "steps": str(params.get("steps") or "segment_and_ocr"),
            "total": len(target_ids),
            "completed": len(completed),
            "skipped_empty": len(skipped_empty),
            "remaining": len(remaining),
            "failed_count": len(failed_pages),
            "failed_pages": failed_pages,
            "updated_at": float(meta.get("updated_at") or 0.0),
            "params": params,
        }

    def discard_resumable(self, proj: Any) -> bool:
        """Clear saved resumable batch metadata from StateDB."""
        return bool(proj.state_db.delete_meta(BATCH_JOB_META_KEY))

    def start_job(self, proj: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        """Validate targets and start a new background batch job."""
        clean_params = dict(params)
        run_ids, skipped_verified = resolve_batch_targets(proj, clean_params)
        return self._launch_job(
            proj,
            clean_params=clean_params,
            target_page_ids=run_ids,
            run_ids=run_ids,
            initial_completed=[],
            initial_skipped_verified=skipped_verified,
            initial_skipped_empty=[],
            initial_total_lines=0,
            initial_styles_updated=0,
            initial_style_engine=None,
            resumed_from_job_id=None,
        )

    def resume_job(self, proj: Any, *, retry_failed: bool = True) -> dict[str, Any]:
        """Resume the latest incomplete batch job saved in StateDB."""
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.get("status") == "running":
                    raise RuntimeError("A batch job is already running")
        meta = proj.state_db.get_meta(BATCH_JOB_META_KEY)
        if not isinstance(meta, dict):
            raise KeyError("No resumable batch job found")

        manifest_set = set(proj.manifest.pages)
        target_ids = [str(x) for x in (meta.get("target_page_ids") or []) if str(x) in manifest_set]
        completed = [str(x) for x in (meta.get("completed_page_ids") or []) if str(x) in manifest_set]
        skipped_empty = [str(x) for x in (meta.get("skipped_empty") or []) if str(x) in manifest_set]
        skipped_verified = [str(x) for x in (meta.get("skipped_verified") or [])]
        failed_ids = {
            str(x.get("page_id", ""))
            for x in (meta.get("failed_pages") or [])
            if isinstance(x, dict)
        }
        excluded = set(completed) | set(skipped_empty)
        if not retry_failed:
            excluded |= failed_ids
        run_ids = [pid for pid in target_ids if pid not in excluded]
        if not run_ids:
            raise KeyError("No resumable batch job found")

        return self._launch_job(
            proj,
            clean_params=dict(meta.get("params") or {}),
            target_page_ids=target_ids,
            run_ids=run_ids,
            initial_completed=completed,
            initial_skipped_verified=skipped_verified,
            initial_skipped_empty=skipped_empty,
            initial_total_lines=int(meta.get("total_lines") or 0),
            initial_styles_updated=int(meta.get("styles_updated_lines") or 0),
            initial_style_engine=meta.get("style_engine"),
            resumed_from_job_id=str(meta.get("job_id") or "") or None,
        )

    def _launch_job(
        self,
        proj: Any,
        *,
        clean_params: dict[str, Any],
        target_page_ids: list[str],
        run_ids: list[str],
        initial_completed: list[str],
        initial_skipped_verified: list[str],
        initial_skipped_empty: list[str],
        initial_total_lines: int,
        initial_styles_updated: int,
        initial_style_engine: str | None,
        resumed_from_job_id: str | None,
    ) -> dict[str, Any]:
        steps = str(clean_params.get("steps", "segment_and_ocr"))
        scope = str(clean_params.get("scope", "unverified"))
        layout_backend = str(clean_params.get("layout_backend", "auto"))
        ocr_backend = str(clean_params.get("ocr_backend", "auto"))
        init_engine = layout_backend if steps == "segment_only" else ocr_backend

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.get("status") == "running":
                    raise RuntimeError("A batch job is already running")

            job_id = uuid.uuid4().hex[:12]
            started_mono = time.monotonic()
            now_ts = time.time()
            cancel_event = threading.Event()
            done_init = len(initial_completed) + len(initial_skipped_empty)
            job: dict[str, Any] = {
                "job_id": job_id,
                "status": "running",
                "stage": "preparing",
                "scope": scope,
                "steps": steps,
                "total": len(target_page_ids),
                "done": done_init,
                "processed": len(initial_completed),
                "failed_count": 0,
                "failed_pages": [],
                "processed_pages": list(initial_completed),
                "skipped_verified": list(initial_skipped_verified),
                "skipped_empty": list(initial_skipped_empty),
                "current_page_id": run_ids[0] if run_ids else None,
                "total_lines": initial_total_lines,
                "styles_updated_lines": initial_styles_updated,
                "style_engine": initial_style_engine,
                "engine": init_engine,
                "cancel_requested": False,
                "resumed_from_job_id": resumed_from_job_id,
                "started_at": now_ts,
                "updated_at": now_ts,
                "elapsed_sec": 0.0,
                "eta_sec": None,
                "pages_per_min": None,
                "two_pass": None,
                "routing": None,
                "stats": None,
                "error": None,
            }
            self._jobs[job_id] = job
            self._started_mono[job_id] = started_mono
            self._cancel_events[job_id] = cancel_event
            self._page_durations[job_id] = deque(maxlen=20)
            self._active_job_id = job_id
            init_journal = self._build_journal_locked(
                job_id, params=clean_params, target_page_ids=target_page_ids
            )
            init_snap = self._snapshot_locked(job_id)

        self._persist_journal_safe(proj, init_journal)

        def _update_stage(stage: str, pid: str | None) -> None:
            with self._lock:
                cur = self._jobs.get(job_id)
                if cur is None:
                    return
                cur["stage"] = stage
                if pid is not None:
                    cur["current_page_id"] = pid
                cur["updated_at"] = time.time()
                cur["elapsed_sec"] = round(time.monotonic() - started_mono, 2)

        def _record_done_page(
            pid: str,
            *,
            page_lines: int = 0,
            eng_name: str | None = None,
            styled_lines: int = 0,
            style_eng: str | None = None,
            dur_sec: float | None = None,
        ) -> None:
            with self._lock:
                cur = self._jobs.get(job_id)
                if cur is None:
                    return
                if pid not in cur["processed_pages"]:
                    cur["processed_pages"].append(pid)
                cur["processed"] = len(cur["processed_pages"])
                cur["total_lines"] = int(cur["total_lines"]) + int(page_lines)
                cur["styles_updated_lines"] = int(cur["styles_updated_lines"]) + int(styled_lines)
                if style_eng:
                    cur["style_engine"] = style_eng
                if eng_name:
                    cur["engine"] = eng_name
                if dur_sec is not None and dur_sec > 0.0:
                    self._page_durations[job_id].append(dur_sec)
                cur["done"] = (
                    len(cur["processed_pages"])
                    + len(cur["skipped_empty"])
                    + len(cur["failed_pages"])
                )
                rem = max(0, int(cur["total"]) - int(cur["done"]))
                eta, ppm = self._compute_rate_eta_locked(job_id, rem)
                cur["eta_sec"] = eta
                cur["pages_per_min"] = ppm
                cur["updated_at"] = time.time()
                cur["elapsed_sec"] = round(time.monotonic() - started_mono, 2)
                journal = self._build_journal_locked(
                    job_id, params=clean_params, target_page_ids=target_page_ids
                )
            self._persist_journal_safe(proj, journal)

        def _record_empty_page(pid: str) -> None:
            with self._lock:
                cur = self._jobs.get(job_id)
                if cur is None:
                    return
                if pid not in cur["skipped_empty"]:
                    cur["skipped_empty"].append(pid)
                cur["done"] = (
                    len(cur["processed_pages"])
                    + len(cur["skipped_empty"])
                    + len(cur["failed_pages"])
                )
                rem = max(0, int(cur["total"]) - int(cur["done"]))
                eta, ppm = self._compute_rate_eta_locked(job_id, rem)
                cur["eta_sec"] = eta
                cur["pages_per_min"] = ppm
                cur["updated_at"] = time.time()
                cur["elapsed_sec"] = round(time.monotonic() - started_mono, 2)
                journal = self._build_journal_locked(
                    job_id, params=clean_params, target_page_ids=target_page_ids
                )
            self._persist_journal_safe(proj, journal)

        def _record_failed_page(pid: str, exc: Exception) -> None:
            with self._lock:
                cur = self._jobs.get(job_id)
                if cur is None:
                    return
                if not any(x["page_id"] == pid for x in cur["failed_pages"]):
                    cur["failed_pages"].append({"page_id": pid, "error": str(exc)})
                cur["failed_count"] = len(cur["failed_pages"])
                cur["done"] = (
                    len(cur["processed_pages"])
                    + len(cur["skipped_empty"])
                    + len(cur["failed_pages"])
                )
                rem = max(0, int(cur["total"]) - int(cur["done"]))
                eta, ppm = self._compute_rate_eta_locked(job_id, rem)
                cur["eta_sec"] = eta
                cur["pages_per_min"] = ppm
                cur["updated_at"] = time.time()
                cur["elapsed_sec"] = round(time.monotonic() - started_mono, 2)
                journal = self._build_journal_locked(
                    job_id, params=clean_params, target_page_ids=target_page_ids
                )
            self._persist_journal_safe(proj, journal)

        def _apply_page_styles(pg: Any, aux_ids: set[str] | None) -> tuple[int, str | None]:
            if not bool(clean_params.get("detect_styles", False)):
                return 0, None
            if not any(r.lines for r in pg.regions):
                return 0, None
            from typolith.proofread import detect_page_styles

            st_rep = detect_page_styles(
                proj,
                page_id=pg.id,
                analyze_visual=True,
                apply=True,
                use_neural=clean_params.get("use_neural_styles"),
                skip_visual_line_ids=aux_ids or None,
            )
            applied = int(st_rep.get("applied", 0))
            st_eng = str(st_rep["style_engine"]) if st_rep.get("style_engine") else None
            return applied, st_eng

        def _run() -> None:
            last_tick = time.monotonic()
            two_pass_rep: dict[str, Any] | None = None
            routing_rep: dict[str, Any] | None = None
            try:
                layout_model = clean_params.get("layout_model_path")
                layout_model_p = Path(str(layout_model)) if layout_model else None
                model_p = Path(str(clean_params["model_path"])) if clean_params.get("model_path") else None
                raise_top = clean_params.get("raise_top_px")
                auto_raise = clean_params.get("auto_raise_top")
                overwrite_v = bool(clean_params.get("overwrite_verified", False))
                device = str(clean_params.get("device", "auto"))
                low_conf = float(clean_params.get("low_conf_threshold", 0.85))
                detect_rubric = bool(clean_params.get("detect_rubric", True))
                rubric_prep = clean_params.get("rubric_preprocess", "auto")
                normalize_dark = bool(clean_params.get("normalize_dark", False))
                restore_scan = clean_params.get("restore_scan", "auto")
                power_mode = clean_params.get("power_mode", "normal")
                recognition_mode = clean_params.get("recognition_mode", "auto")
                review_strictness = clean_params.get("review_strictness")
                auto_route = bool(clean_params.get("auto_route_scripts", False))
                script_models = clean_params.get("script_models")
                route_min_conf = float(clean_params.get("route_min_conf", 0.65))
                use_two_pass = (
                    bool(clean_params.get("two_pass", False))
                    and steps in ("segment_and_ocr", "ocr_only")
                    and len(run_ids) >= 2
                    and not auto_route
                    and not script_models
                )

                if run_ids:
                    if use_two_pass:
                        assert model_p is not None
                        seg_ok_ids: list[str] = []
                        if steps == "segment_and_ocr":
                            for pid in run_ids:
                                if cancel_event.is_set():
                                    break
                                _update_stage("segment", pid)
                                try:
                                    proj.segment_page(
                                        page_id=pid,
                                        backend=layout_backend,
                                        raise_top_px=raise_top,
                                        auto_raise_top=auto_raise,
                                        overwrite_verified=overwrite_v,
                                        layout_model_path=layout_model_p,
                                        device=device,
                                    )
                                    seg_ok_ids.append(pid)
                                except Exception as exc:
                                    _record_failed_page(pid, exc)
                        else:
                            seg_ok_ids = list(run_ids)

                        ocr_target_ids: list[str] = []
                        for pid in seg_ok_ids:
                            pg = proj.get_page(pid)
                            if any(r.lines for r in pg.regions):
                                ocr_target_ids.append(pid)
                            else:
                                _record_empty_page(pid)

                        if ocr_target_ids and not cancel_event.is_set():
                            p1_done_pages: list[tuple[str, int, set[str]]] = []

                            def _on_tp_progress(info: dict[str, Any]) -> None:
                                nonlocal last_tick
                                stg = str(info.get("stage", "pass1"))
                                pid = str(info.get("page_id", ""))
                                _update_stage(stg, pid)
                                if stg == "pass1" and pid:
                                    now_m = time.monotonic()
                                    dur = now_m - last_tick
                                    last_tick = now_m
                                    aux = set(info.get("aux_ids") or set())
                                    lcnt = int(info.get("lines", 0))
                                    p1_done_pages.append((pid, lcnt, aux))
                                    _record_done_page(
                                        pid,
                                        page_lines=lcnt,
                                        eng_name="two-pass",
                                        dur_sec=dur,
                                    )

                            two_pass_rep = proj.recognize_book_two_pass(
                                page_ids=ocr_target_ids,
                                model_path=model_p,
                                backend=ocr_backend,
                                device=device,
                                low_conf_threshold=low_conf,
                                detect_rubric=detect_rubric,
                                rubric_preprocess=rubric_prep,
                                normalize_dark=normalize_dark,
                                restore_scan=restore_scan,
                                power_mode=power_mode,
                                review_strictness=review_strictness,
                                recognition_mode=recognition_mode,
                                progress_cb=_on_tp_progress,
                                cancel_check=cancel_event.is_set,
                                continue_on_error=True,
                                on_page_error=_record_failed_page,
                            )
                            if bool(clean_params.get("detect_styles", False)) and p1_done_pages:
                                for pid, _lcnt, _aux in p1_done_pages:
                                    if cancel_event.is_set():
                                        break
                                    _update_stage("styles", pid)
                                    pg = proj.get_page(pid)
                                    aux_map = getattr(proj, "last_aux_styled_line_ids_by_page", {})
                                    st_cnt, st_eng = _apply_page_styles(
                                        pg, aux_map.get(pid) or _aux or None
                                    )
                                    if st_cnt or st_eng:
                                        with self._lock:
                                            cur = self._jobs.get(job_id)
                                            if cur is not None:
                                                cur["styles_updated_lines"] += st_cnt
                                                if st_eng:
                                                    cur["style_engine"] = st_eng
                    elif steps == "segment_and_ocr":
                        assert model_p is not None

                        def _on_done(saved_pg: Any, eng_lbl: str, aux_ids: set[str]) -> None:
                            nonlocal last_tick
                            now_m = time.monotonic()
                            dur = now_m - last_tick
                            last_tick = now_m
                            st_cnt, st_eng = _apply_page_styles(saved_pg, aux_ids)
                            lcnt = sum(len(r.lines) for r in saved_pg.regions)
                            _record_done_page(
                                saved_pg.id,
                                page_lines=lcnt,
                                eng_name=eng_lbl,
                                styled_lines=st_cnt,
                                style_eng=st_eng,
                                dur_sec=dur,
                            )

                        proj.segment_and_recognize_pages(
                            run_ids,
                            layout_backend=layout_backend,
                            layout_model_path=layout_model_p,
                            raise_top_px=raise_top,
                            auto_raise_top=auto_raise,
                            overwrite_verified=overwrite_v,
                            model_path=model_p,
                            ocr_backend=ocr_backend,
                            device=device,
                            low_conf_threshold=low_conf,
                            detect_rubric=detect_rubric,
                            rubric_preprocess=rubric_prep,
                            normalize_dark=normalize_dark,
                            restore_scan=restore_scan,
                            power_mode=power_mode,
                            script_models=script_models,
                            auto_route_scripts=auto_route,
                            route_min_conf=route_min_conf,
                            review_strictness=review_strictness,
                            recognition_mode=recognition_mode,
                            on_page_done=_on_done,
                            on_stage=_update_stage,
                            cancel_check=cancel_event.is_set,
                            continue_on_error=True,
                            on_page_error=_record_failed_page,
                        )
                        routing_rep = getattr(proj, "last_routing_report", None)
                    elif steps == "segment_only":
                        for pid in run_ids:
                            if cancel_event.is_set():
                                break
                            _update_stage("segment", pid)
                            t_p = time.monotonic()
                            try:
                                pg, eng_lbl = proj.segment_page(
                                    page_id=pid,
                                    backend=layout_backend,
                                    raise_top_px=raise_top,
                                    auto_raise_top=auto_raise,
                                    overwrite_verified=overwrite_v,
                                    layout_model_path=layout_model_p,
                                    device=device,
                                )
                                lcnt = sum(len(r.lines) for r in pg.regions)
                                _record_done_page(
                                    pg.id,
                                    page_lines=lcnt,
                                    eng_name=eng_lbl,
                                    dur_sec=time.monotonic() - t_p,
                                )
                            except Exception as exc:
                                _record_failed_page(pid, exc)
                    elif steps == "ocr_only":
                        assert model_p is not None
                        for pid in run_ids:
                            if cancel_event.is_set():
                                break
                            _update_stage("ocr", pid)
                            t_p = time.monotonic()
                            try:
                                pg, eng_lbl = proj.recognize_page(
                                    page_id=pid,
                                    model_path=model_p,
                                    backend=ocr_backend,
                                    low_conf_threshold=low_conf,
                                    detect_rubric=detect_rubric,
                                    rubric_preprocess=rubric_prep,
                                    normalize_dark=normalize_dark,
                                    restore_scan=restore_scan,
                                    power_mode=power_mode,
                                    script_models=script_models,
                                    auto_route_scripts=auto_route,
                                    route_min_conf=route_min_conf,
                                    device=device,
                                    review_strictness=review_strictness,
                                    recognition_mode=recognition_mode,
                                )
                                aux_ids = set(getattr(proj, "last_aux_styled_line_ids", set()) or set())
                                st_cnt, st_eng = _apply_page_styles(pg, aux_ids)
                                lcnt = sum(len(r.lines) for r in pg.regions)
                                _record_done_page(
                                    pg.id,
                                    page_lines=lcnt,
                                    eng_name=eng_lbl,
                                    styled_lines=st_cnt,
                                    style_eng=st_eng,
                                    dur_sec=time.monotonic() - t_p,
                                )
                            except ValueError as exc:
                                if "no segmented lines" in str(exc).lower():
                                    _record_empty_page(pid)
                                else:
                                    _record_failed_page(pid, exc)
                            except Exception as exc:
                                _record_failed_page(pid, exc)

                final_status = "cancelled" if cancel_event.is_set() else "completed"
                try:
                    stats_snap = proj.index.get_stats()
                except Exception:
                    stats_snap = None
                with self._lock:
                    cur = self._jobs.get(job_id)
                    if cur is None:
                        return
                    cur["status"] = final_status
                    cur["stage"] = "done"
                    cur["current_page_id"] = None
                    cur["eta_sec"] = 0.0 if final_status == "completed" else None
                    cur["two_pass"] = two_pass_rep
                    cur["routing"] = routing_rep
                    cur["stats"] = stats_snap
                    cur["updated_at"] = time.time()
                    cur["elapsed_sec"] = round(time.monotonic() - started_mono, 2)
                    journal = self._build_journal_locked(
                        job_id, params=clean_params, target_page_ids=target_page_ids
                    )
                    if self._active_job_id == job_id:
                        self._active_job_id = None
                    self._trim_finished_locked()
                self._persist_journal_safe(proj, journal)
            except Exception as exc:  # pragma: no cover - defensive boundary
                with self._lock:
                    cur = self._jobs.get(job_id)
                    if cur is None:
                        return
                    cur["status"] = "failed"
                    cur["stage"] = "done"
                    cur["error"] = str(exc)
                    cur["current_page_id"] = None
                    cur["eta_sec"] = None
                    cur["updated_at"] = time.time()
                    cur["elapsed_sec"] = round(time.monotonic() - started_mono, 2)
                    journal = self._build_journal_locked(
                        job_id, params=clean_params, target_page_ids=target_page_ids
                    )
                    if self._active_job_id == job_id:
                        self._active_job_id = None
                    self._trim_finished_locked()
                self._persist_journal_safe(proj, journal)

        thread = threading.Thread(
            target=_run, daemon=True, name=f"batch-job-{job_id}"
        )
        thread.start()
        return init_snap

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a snapshot for a known batch job, or None."""
        with self._lock:
            if job_id not in self._jobs:
                return None
            return self._snapshot_locked(job_id)

    def get_active_job(self) -> dict[str, Any] | None:
        """Return the currently running batch job snapshot, if any."""
        with self._lock:
            jid = self._active_job_id
            if jid is None:
                return None
            job = self._jobs.get(jid)
            if job is None or job.get("status") != "running":
                return None
            return self._snapshot_locked(jid)

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        """Request cooperative cancellation of a running batch job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.get("status") == "running":
                ev = self._cancel_events.get(job_id)
                if ev is not None:
                    ev.set()
                job["cancel_requested"] = True
                job["updated_at"] = time.time()
            return self._snapshot_locked(job_id)
