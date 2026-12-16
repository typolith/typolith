import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Layers,
  Loader2,
  Play,
  Settings2,
  Square,
  Trash2,
} from "lucide-react";
import { useMemo, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import { formatDuration } from "../runtimeEstimate";
import type {
  BatchJobStage,
  BatchJobState,
  BatchProcessResult,
  BatchResumableSummary,
  BatchScope,
  BatchSteps,
  ComputeDevice,
  EnginesInfo,
  LangCode,
  LayoutBackend,
  PowerMode,
  RecognitionMode,
  RestoreScanMode,
  ReviewStrictness,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { ModalFrame } from "./Modals";

interface BatchModalProps {
  t: Messages;
  lang: LangCode;
  engines: EnginesInfo | null;
  totalPages: number;
  selectedPageIds: string[];
  defaultLayoutBackend: LayoutBackend;
  defaultLayoutModel: string;
  defaultDevice: ComputeDevice;
  defaultModel: string;
  defaultPowerMode: PowerMode;
  defaultRecognitionMode: RecognitionMode;
  defaultRestoreScan: RestoreScanMode;
  defaultReviewStrictness: ReviewStrictness;
  defaultAutoRouteScripts?: boolean;
  activeJob?: BatchJobState | null;
  resumableJob?: BatchResumableSummary | null;
  cancelling?: boolean;
  onJobStarted?: (job: BatchJobState) => void;
  onCancelJob?: (jobId: string) => Promise<void>;
  onResumeJob?: (retryFailed?: boolean) => Promise<void>;
  onDiscardResumable?: () => Promise<void>;
  onAfterRun: () => Promise<void>;
  onClose: () => void;
}

function batchStageLabel(stage: BatchJobStage, t: Messages): string {
  switch (stage) {
    case "preparing":
      return t.batchStagePreparing;
    case "segment":
      return t.batchStageSegment;
    case "ocr":
      return t.batchStageOcr;
    case "pass1":
      return t.batchStagePass1;
    case "pass2":
      return t.batchStagePass2;
    case "styles":
      return t.batchStageStyles;
    case "done":
      return t.batchStageDone;
  }
}

export function BatchModal({
  t,
  lang,
  engines,
  totalPages,
  selectedPageIds,
  defaultLayoutBackend,
  defaultLayoutModel,
  defaultDevice,
  defaultModel,
  defaultPowerMode,
  defaultRecognitionMode,
  defaultRestoreScan,
  defaultReviewStrictness,
  defaultAutoRouteScripts = false,
  activeJob = null,
  resumableJob = null,
  cancelling = false,
  onJobStarted,
  onCancelJob,
  onResumeJob,
  onDiscardResumable,
  onAfterRun,
  onClose,
}: BatchModalProps) {
  const [scope, setScope] = useState<BatchScope>(
    selectedPageIds.length > 0 ? "selected" : "unverified"
  );
  const [pageRange, setPageRange] = useState("");
  const [steps, setSteps] = useState<BatchSteps>(
    defaultModel ? "segment_and_ocr" : "segment_only"
  );
  const [layoutBackend, setLayoutBackend] = useState<LayoutBackend>(defaultLayoutBackend);
  const [layoutModelPath, setLayoutModelPath] = useState<string>(defaultLayoutModel);
  const [device, setDevice] = useState<ComputeDevice>(defaultDevice);
  const [modelPath, setModelPath] = useState<string>(defaultModel);
  const [powerMode, setPowerMode] = useState<PowerMode>(defaultPowerMode);
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>(defaultRecognitionMode);
  const [restoreScan, setRestoreScan] = useState<RestoreScanMode>(defaultRestoreScan);
  const [reviewStrictness, setReviewStrictness] =
    useState<ReviewStrictness>(defaultReviewStrictness);
  const [twoPass, setTwoPass] = useState(totalPages > 1);
  const [autoRouteScripts, setAutoRouteScripts] = useState(defaultAutoRouteScripts);
  const [overwriteVerified, setOverwriteVerified] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [starting, setStarting] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [legacyResult, setLegacyResult] = useState<BatchProcessResult | null>(null);

  const isRunning = starting || activeJob?.status === "running";

  const scopeOptions = useMemo<Array<SelectOption<BatchScope>>>(() => {
    const opts: Array<SelectOption<BatchScope>> = [
      { value: "unverified", label: t.batchScopeUnverified },
      { value: "all", label: `${t.batchScopeAll} (${totalPages})` },
    ];
    if (selectedPageIds.length > 0) {
      opts.push({
        value: "selected",
        label: `${t.batchScopeSelected} (${selectedPageIds.length})`,
      });
    }
    opts.push({ value: "range", label: t.batchScopeRange });
    return opts;
  }, [t, totalPages, selectedPageIds.length]);

  const stepOptions = useMemo<Array<SelectOption<BatchSteps>>>(
    () => [
      { value: "segment_and_ocr", label: t.batchStepsBoth },
      { value: "segment_only", label: t.batchStepsSegOnly },
      { value: "ocr_only", label: t.batchStepsOcrOnly },
    ],
    [t]
  );

  const layoutOptions = useMemo<Array<SelectOption<LayoutBackend>>>(
    () => [
      { value: "auto", label: t.engineAuto },
      {
        value: "onnx-layout",
        label: t.engineOnnxLayout,
        badge: engines?.layout["onnx-layout"] ? undefined : t.notInstalled,
        disabled: !engines?.layout["onnx-layout"],
      },
      {
        value: "eynollah",
        label: t.engineEynollah,
        badge: engines?.layout.eynollah ? undefined : t.notInstalled,
        disabled: !engines?.layout.eynollah,
      },
      { value: "projection", label: t.engineProjection },
      {
        value: "blla",
        label: t.engineBlla,
        badge: engines?.layout.blla ? undefined : t.notInstalled,
        disabled: !engines?.layout.blla,
      },
    ],
    [t, engines?.layout]
  );

  const layoutModelOptions = useMemo<Array<SelectOption<string>>>(() => {
    const models = engines?.layout_models ?? [];
    return [
      { value: "", label: t.layoutModelDefault },
      ...models.map((m) => ({
        value: m.path,
        label: m.name,
        description: m.source,
      })),
    ];
  }, [engines?.layout_models, t.layoutModelDefault]);

  const gpuDevice: ComputeDevice =
    engines?.hardware?.torch_mps_available && !engines?.hardware?.torch_cuda_available
      ? "mps"
      : "cuda";

  const deviceOptions = useMemo<Array<SelectOption<ComputeDevice>>>(
    () => [
      { value: "auto", label: t.deviceAuto },
      { value: gpuDevice, label: t.deviceGpu },
      { value: "cpu", label: t.deviceCpu },
    ],
    [t, gpuDevice]
  );

  const modelOptions = useMemo<Array<SelectOption<string>>>(() => {
    const entries = engines?.registry.models ?? [];
    return (engines?.local_models ?? []).map((m) => {
      const fname = m.split("/").pop() ?? m;
      const match = entries.find((e) => e.installed_path === m);
      if (match) {
        const title = lang === "ru" ? match.title_ru || match.title : match.title;
        return { value: m, label: title, description: fname };
      }
      return { value: m, label: fname };
    });
  }, [engines?.local_models, engines?.registry.models, lang]);

  const powerOptions = useMemo<Array<SelectOption<PowerMode>>>(
    () => [
      { value: "quiet", label: t.powerModeQuiet },
      { value: "normal", label: t.powerModeNormal },
      { value: "max", label: t.powerModeMax },
    ],
    [t]
  );

  const restoreOptions = useMemo<Array<SelectOption<RestoreScanMode>>>(
    () => [
      { value: "off", label: t.restoreScanOff },
      { value: "auto", label: t.restoreScanAuto },
      { value: "restore", label: t.restoreScanRestore },
      {
        value: "neural",
        label: t.restoreScanNeural,
        badge: engines && !engines.restore_model_available ? t.notInstalled : undefined,
      },
    ],
    [t, engines]
  );

  const strictnessOptions = useMemo<Array<SelectOption<ReviewStrictness>>>(
    () => [
      { value: "strict", label: t.reviewStrictnessStrict },
      { value: "standard", label: t.reviewStrictnessStandard },
      { value: "fast", label: t.reviewStrictnessFast },
    ],
    [t]
  );

  const needsOcr = steps === "segment_and_ocr" || steps === "ocr_only";
  const needsLayout = steps === "segment_and_ocr" || steps === "segment_only";

  async function handleRun() {
    setErrMsg(null);
    if (needsOcr && !modelPath) {
      setErrMsg(t.batchNeedModel);
      return;
    }
    if (scope === "range" && !pageRange.trim()) {
      setErrMsg(t.batchNeedRange);
      return;
    }
    setStarting(true);
    setLegacyResult(null);
    try {
      const payloadBody = {
        scope,
        page_ids: scope === "selected" ? selectedPageIds : undefined,
        page_range: scope === "range" ? pageRange.trim() : undefined,
        steps,
        layout_backend: layoutBackend,
        layout_model_path: needsLayout && layoutModelPath ? layoutModelPath : null,
        device,
        overwrite_verified: overwriteVerified,
        model_path: needsOcr ? modelPath : null,
        restore_scan: restoreScan,
        review_strictness: needsOcr ? reviewStrictness : undefined,
        power_mode: powerMode,
        recognition_mode: needsOcr ? recognitionMode : undefined,
        detect_styles: true,
        two_pass: needsOcr ? twoPass : false,
        auto_route_scripts: needsOcr ? autoRouteScripts : false,
      };
      const res = await fetch(apiUrl("/api/project/batch-jobs"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadBody),
      });
      if (res.status === 409) {
        await onAfterRun();
        return;
      }
      if (!res.ok) {
        throw await extractApiError(res, lang, "recognize");
      }
      const data = (await res.json()) as { job: BatchJobState };
      if (onJobStarted) {
        onJobStarted(data.job);
      } else {
        setLegacyResult({
          scope: data.job.scope,
          steps: data.job.steps,
          processed: data.job.processed,
          processed_pages: data.job.processed_pages,
          skipped_verified: data.job.skipped_verified,
          skipped_empty: data.job.skipped_empty,
          total_lines: data.job.total_lines,
          styles_updated_lines: data.job.styles_updated_lines,
          style_engine: data.job.style_engine,
          engine: data.job.engine,
          elapsed_sec: data.job.elapsed_sec,
          stats: data.job.stats ?? {
            pages: totalPages,
            lines: data.job.total_lines,
            flagged: 0,
            verified: 0,
            disagree: 0,
            low_conf: 0,
          },
          routing: data.job.routing,
          two_pass: data.job.two_pass,
        });
        await onAfterRun();
      }
    } catch (err) {
      setErrMsg(formatUserError(err, lang, "recognize"));
    } finally {
      setStarting(false);
    }
  }

  const finishedJob = activeJob && activeJob.status !== "running" ? activeJob : null;
  const displaySummary = finishedJob ?? legacyResult;
  const pct =
    activeJob && activeJob.total > 0
      ? Math.max(4, Math.min(100, Math.round((activeJob.done / activeJob.total) * 100)))
      : 0;

  return (
    <ModalFrame
      title={t.batchTitle}
      subtitle={t.batchSubtitle}
      closeLabel={t.modalClose}
      onClose={onClose}
      wide
    >
      {!isRunning && resumableJob && onResumeJob && (
        <div
          className="selected-files-note"
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 8,
            borderColor: "var(--accent, #2563eb)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
            <strong style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <AlertTriangle size={15} />
              <span>
                {t.batchResumeTitle} ({resumableJob.completed}/{resumableJob.total}
                {resumableJob.failed_count > 0 ? ` · ${t.batchFailedPagesLabel}: ${resumableJob.failed_count}` : ""})
              </span>
            </strong>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {onDiscardResumable && (
                <button
                  type="button"
                  className="mini-action-btn"
                  onClick={() => void onDiscardResumable()}
                >
                  <Trash2 size={12} />
                  <span>{t.batchDiscardBtn}</span>
                </button>
              )}
              <button
                type="button"
                className="btn-primary"
                onClick={() => void onResumeJob(true)}
              >
                <Play size={14} />
                <span>
                  {resumableJob.failed_count > 0 && resumableJob.remaining <= resumableJob.failed_count
                    ? t.batchRetryFailedBtn
                    : t.batchResumeBtn}
                </span>
              </button>
            </div>
          </div>
        </div>
      )}
      <div className="form-grid-2">
        <label className="field">
          <span>{t.batchScopeLabel}</span>
          <CustomSelect
            size="md"
            value={scope}
            options={scopeOptions}
            onChange={setScope}
            ariaLabel={t.batchScopeLabel}
          />
        </label>

        <label className="field">
          <span>{t.batchStepsLabel}</span>
          <CustomSelect
            size="md"
            value={steps}
            options={stepOptions}
            onChange={setSteps}
            ariaLabel={t.batchStepsLabel}
          />
        </label>
      </div>

      {scope === "range" && (
        <label className="field">
          <span>{t.batchScopeRange}</span>
          <input
            type="text"
            value={pageRange}
            placeholder={t.batchRangePlaceholder}
            onChange={(e) => setPageRange(e.target.value)}
          />
        </label>
      )}

      {needsOcr && (
        <>
          <label className="field">
            <span>{t.batchModelLabel}</span>
            {modelOptions.length > 0 ? (
              <CustomSelect
                size="md"
                value={modelPath}
                options={modelOptions}
                onChange={setModelPath}
                ariaLabel={t.batchModelLabel}
              />
            ) : (
              <div className="selected-files-note">{t.noLocalModels}</div>
            )}
          </label>

          <div className="field">
            <span>{t.recognitionModeLabel}</span>
            <div
              className="segmented-control power-mode-seg"
              role="radiogroup"
              aria-label={t.recognitionModeLabel}
            >
              {(
                [
                  { value: "fast", label: t.recognitionModeFast, tip: t.recognitionModeFastTip },
                  { value: "quality", label: t.recognitionModeQuality, tip: t.recognitionModeQualityTip },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  role="radio"
                  aria-checked={recognitionMode === opt.value}
                  className={`seg-btn ${recognitionMode === opt.value ? "active" : ""}`}
                  data-tooltip={opt.tip}
                  onClick={() => setRecognitionMode(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </>
      )}

      <button
        type="button"
        className="collapsible-adv-btn"
        aria-expanded={showAdvanced}
        onClick={() => setShowAdvanced((v) => !v)}
      >
        <span className="collapsible-adv-title">
          <Settings2 size={13} />
          <span>{t.advancedSettingsBtn}</span>
        </span>
        <ChevronDown
          size={13}
          style={{
            transform: showAdvanced ? "rotate(180deg)" : undefined,
            transition: "transform 140ms ease",
          }}
        />
      </button>

      <div
        className={showAdvanced ? "smooth-collapse is-open" : "smooth-collapse"}
        aria-hidden={!showAdvanced}
        inert={!showAdvanced ? true : undefined}
      >
        <div className="smooth-collapse-inner">
          <div className="collapsible-adv-body">
            {needsOcr && totalPages > 1 && (
              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={twoPass}
                  onChange={(e) => setTwoPass(e.target.checked)}
                />
                <span>{t.batchTwoPassLabel}</span>
              </label>
            )}

            {needsLayout ? (
              <div className="form-grid-2">
                <label className="field">
                  <span>{t.segmentEngineLabel}</span>
                  <CustomSelect
                    size="md"
                    value={layoutBackend}
                    options={layoutOptions}
                    onChange={setLayoutBackend}
                    ariaLabel={t.segmentEngineLabel}
                  />
                </label>

                <label className="field">
                  <span>{t.computeDeviceLabel}</span>
                  <CustomSelect
                    size="md"
                    value={device}
                    options={deviceOptions}
                    onChange={setDevice}
                    ariaLabel={t.computeDeviceLabel}
                  />
                </label>
              </div>
            ) : (
              <label className="field">
                <span>{t.computeDeviceLabel}</span>
                <CustomSelect
                  size="md"
                  value={device}
                  options={deviceOptions}
                  onChange={setDevice}
                  ariaLabel={t.computeDeviceLabel}
                />
              </label>
            )}

            {needsLayout &&
              (engines?.layout_models?.length ?? 0) > 0 &&
              (layoutBackend === "auto" || layoutBackend === "onnx-layout") && (
                <label className="field">
                  <span>{t.layoutModelLabel}</span>
                  <CustomSelect
                    size="md"
                    value={layoutModelPath}
                    options={layoutModelOptions}
                    onChange={setLayoutModelPath}
                    ariaLabel={t.layoutModelLabel}
                  />
                </label>
              )}

            {needsOcr && (
              <div className="form-grid-2">
                <label className="field">
                  <span>{t.powerModeShortLabel}</span>
                  <CustomSelect
                    size="md"
                    value={powerMode}
                    options={powerOptions}
                    onChange={setPowerMode}
                    ariaLabel={t.powerModeShortLabel}
                  />
                </label>

                <label className="field">
                  <span>{t.restoreScanLabel}</span>
                  <CustomSelect
                    size="md"
                    value={restoreScan}
                    options={restoreOptions}
                    onChange={setRestoreScan}
                    ariaLabel={t.restoreScanLabel}
                  />
                </label>

                <label className="field">
                  <span>{t.reviewStrictnessLabel}</span>
                  <CustomSelect
                    size="md"
                    value={reviewStrictness}
                    options={strictnessOptions}
                    onChange={setReviewStrictness}
                    ariaLabel={t.reviewStrictnessLabel}
                  />
                </label>
              </div>
            )}

            {needsLayout && (
              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={overwriteVerified}
                  onChange={(e) => setOverwriteVerified(e.target.checked)}
                />
                <span>{t.batchOverwriteVerified}</span>
              </label>
            )}

            {needsOcr && engines?.style_model_available && (engines?.local_models?.length ?? 0) >= 2 && (
              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={autoRouteScripts}
                  onChange={(e) => setAutoRouteScripts(e.target.checked)}
                />
                <span>{t.batchAutoRouteScripts}</span>
              </label>
            )}
          </div>
        </div>
      </div>

      {errMsg && <div className="selected-files-note" style={{ color: "var(--color-danger, #c62828)" }}>{errMsg}</div>}

      {activeJob && activeJob.status === "running" && (
        <div className="selected-files-note" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
              <Loader2 size={15} className="spin" />
              <span>
                {t.batchStatusRunning} · {batchStageLabel(activeJob.stage, t)}
              </span>
            </span>
            <span className="mono-num">
              {activeJob.done}/{activeJob.total} ({pct}%)
              {activeJob.current_page_id ? ` · ${activeJob.current_page_id}` : ""}
              {activeJob.pages_per_min !== null ? ` · ${activeJob.pages_per_min} ${t.batchSpeedLabel}` : ""}
              {activeJob.eta_sec !== null && activeJob.eta_sec > 0
                ? ` · ${t.batchEtaLabel}: ${formatDuration(activeJob.eta_sec, lang, true)}`
                : ""}
              {activeJob.failed_count > 0 ? ` · ${t.batchFailedPagesLabel}: ${activeJob.failed_count}` : ""}
            </span>
          </div>
          <div
            style={{
              height: 6,
              borderRadius: 999,
              background: "var(--bg-subtle, rgba(128,128,128,0.18))",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${pct}%`,
                height: "100%",
                background: "var(--accent, #2563eb)",
                transition: "width 220ms ease",
              }}
            />
          </div>
          <div style={{ fontSize: "0.85em", opacity: 0.85 }}>{t.batchBackgroundHint}</div>
        </div>
      )}

      {!isRunning && displaySummary && (
        <div className="selected-files-note mono-num" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <CheckCircle2 size={16} />
            <span>
              {finishedJob?.status === "cancelled" ? t.batchCancelledSummary : t.batchDoneSummary}{" "}
              {displaySummary.processed} ({displaySummary.total_lines} {t.batchLinesLabel})
            </span>
            {displaySummary.skipped_verified.length > 0 && (
              <span>· {t.batchSkippedVerified} {displaySummary.skipped_verified.length}</span>
            )}
            {displaySummary.skipped_empty.length > 0 && (
              <span>· {t.batchSkippedEmpty} {displaySummary.skipped_empty.length}</span>
            )}
            {displaySummary.styles_updated_lines > 0 && (
              <span>· {t.batchStylesUpdated} {displaySummary.styles_updated_lines}</span>
            )}
            {finishedJob && finishedJob.failed_count > 0 && (
              <span style={{ color: "var(--color-danger, #c62828)" }}>
                · {t.batchFailedPagesLabel}: {finishedJob.failed_count}
              </span>
            )}
            {displaySummary.routing?.enabled && Object.keys(displaySummary.routing.routed_by_script ?? {}).length > 0 && (
              <span>
                · {t.autoRouteShort}:{" "}
                {Object.entries(displaySummary.routing.routed_by_script)
                  .filter(([, cnt]) => cnt > 0)
                  .map(([sc, cnt]) => `${sc}: ${cnt}`)
                  .join(", ")}
              </span>
            )}
            {displaySummary.two_pass && (
              <span>
                · {t.batchTwoPassSummary} {displaySummary.two_pass.lines_resolved}/{displaySummary.two_pass.pass2_lines_refined} (
                {Math.max(0, displaySummary.two_pass.pass1_pages - displaySummary.two_pass.pass2_pages_touched)}{" "}
                {t.batchTwoPassSkippedPages})
              </span>
            )}
            <span>· {displaySummary.elapsed_sec} {t.batchElapsedSec}</span>
          </div>
          {finishedJob?.error && (
            <div style={{ color: "var(--color-danger, #c62828)" }}>{finishedJob.error}</div>
          )}
          {finishedJob && finishedJob.failed_pages.length > 0 && (
            <details>
              <summary style={{ cursor: "pointer", color: "var(--color-danger, #c62828)" }}>
                {t.batchFailedPagesLabel} ({finishedJob.failed_pages.length})
              </summary>
              <ul style={{ margin: "6px 0 0", paddingLeft: 18, maxHeight: 120, overflowY: "auto" }}>
                {finishedJob.failed_pages.map((fp) => (
                  <li key={fp.page_id}>
                    <strong>{fp.page_id}</strong>: {fp.error}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose} disabled={starting}>
          {activeJob?.status === "running" ? t.batchBackgroundBtn : t.modalClose}
        </button>
        {activeJob?.status === "running" ? (
          <button
            type="button"
            className="btn-primary"
            disabled={cancelling || activeJob.cancel_requested || !onCancelJob}
            onClick={() => void onCancelJob?.(activeJob.job_id)}
          >
            {cancelling || activeJob.cancel_requested ? (
              <Loader2 size={16} className="spin" />
            ) : (
              <Square size={14} />
            )}
            <span>{cancelling || activeJob.cancel_requested ? t.batchCancellingBtn : t.batchCancelBtn}</span>
          </button>
        ) : (
          <button
            type="button"
            className="btn-primary"
            disabled={starting || totalPages === 0 || (needsOcr && !modelPath)}
            onClick={() => void handleRun()}
          >
            {starting ? <Loader2 size={16} className="spin" /> : <Layers size={16} />}
            <span>{starting ? t.batchRunningBtn : t.batchRunBtn}</span>
          </button>
        )}
      </div>
    </ModalFrame>
  );
}
