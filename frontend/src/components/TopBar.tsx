import {
  AlignLeft,
  Check,
  CheckSquare,
  ChevronDown,
  Columns2,
  Compass,
  Cpu,
  Download,
  Eraser,
  FilePlus2,
  Files,
  FileText,
  Flame,
  FolderPlus,
  GraduationCap,
  HelpCircle,
  History,
  Layers,
  ListChecks,
  Loader2,
  Moon,
  Redo2,
  RotateCcw,
  ScanText,
  Settings2,
  Sparkles,
  SpellCheck2,
  Sun,
  Target,
  Type,
  Undo2,
  Wand2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Messages } from "../i18n";
import {
  estimateOcrSeconds,
  estimateSegmentSeconds,
  formatDuration,
} from "../runtimeEstimate";
import type {
  EnginesInfo,
  FontPreset,
  LangCode,
  LayoutBackend,
  PageScanStatus,
  PageSummary,
  PowerMode,
  ProjectInfo,
  RecognitionMode,
  ReviewStrictness,
  RuntimeInfo,
  ScanEnhanceMode,
  ScanScope,
  ThemeMode,
  WorkspaceMode,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { TypolithLogo } from "./TypolithLogo";

interface TopBarProps {
  appVersion: string;
  project: ProjectInfo | null;
  pages: PageSummary[];
  selectedPageIds: string[];
  engines: EnginesInfo | null;
  activePageId: string | null;
  pageHasLines: boolean;
  layoutBackend: LayoutBackend;
  selectedLayoutModel: string;
  lastRuntime: RuntimeInfo | null;
  selectedModel: string;
  dualModelEnabled: boolean;
  secondaryModel: string;
  autoVerifyAgree: boolean;
  autoRouteScripts: boolean;
  powerMode: PowerMode;
  recognitionMode: RecognitionMode;
  reviewStrictness: ReviewStrictness;
  activeScanStatus: PageScanStatus | null;
  busyAction: string | null;
  updateAvailable?: boolean;
  workspaceMode: WorkspaceMode;
  canUndo: boolean;
  canRedo: boolean;
  theme: ThemeMode;
  fontPreset: FontPreset;
  autoResolvedFont?: "academic" | "slavonic";
  editorFontSize: number;
  lang: LangCode;
  t: Messages;
  onChangeLayoutBackend: (b: LayoutBackend) => void;
  onChangeSelectedLayoutModel: (path: string) => void;
  onChangeSelectedModel: (m: string) => void;
  onChangeDualModelEnabled: (enabled: boolean) => void;
  onChangeSecondaryModel: (m: string) => void;
  onChangeAutoVerifyAgree: (enabled: boolean) => void;
  onChangeAutoRouteScripts: (enabled: boolean) => void;
  onChangeRecognitionMode: (mode: RecognitionMode) => void;
  onChangeReviewStrictness: (mode: ReviewStrictness) => void;
  onEnhancePages: (scope: ScanScope, mode: ScanEnhanceMode) => void;
  onRectifyCurrentPage: () => void;
  onOpenGeometry: () => void;
  onDetectStylesScope: (scope: ScanScope) => void;
  onSegmentCurrent: () => void;
  onSegmentSelected: () => void;
  onSegmentAll: () => void;
  onRecognizeCurrent: () => void;
  onRecognizeSelected: () => void;
  onRecognizeAll: () => void;
  onOpenImport: () => void;
  onOpenBatch: () => void;
  onOpenVlm: () => void;
  onOpenExport: () => void;
  onOpenTrain: () => void;
  onOpenSettings: () => void;
  onOpenUpdates: () => void;
  onOpenModelCatalog: () => void;
  onOpenProcessingLog: () => void;
  onOpenAccuracy: () => void;
  onOpenShortcuts: () => void;
  onOpenQuickReview: () => void;
  onOpenIntelligence: () => void;
  onOpenClusters: () => void;
  onChangeWorkspaceMode: (m: WorkspaceMode) => void;
  onUndo: () => void;
  onRedo: () => void;
  onSelectTheme: (mode: ThemeMode) => void;
  onChangeFontPreset: (preset: FontPreset) => void;
  onChangeFontSize: (delta: number) => void;
  onToggleLang: () => void;
}

export function TopBar({
  appVersion,
  project,
  pages,
  selectedPageIds,
  engines,
  activePageId,
  pageHasLines,
  layoutBackend,
  selectedLayoutModel,
  lastRuntime,
  selectedModel,
  dualModelEnabled,
  secondaryModel,
  autoVerifyAgree,
  autoRouteScripts,
  powerMode,
  recognitionMode,
  reviewStrictness,
  activeScanStatus,
  busyAction,
  updateAvailable,
  workspaceMode,
  canUndo,
  canRedo,
  theme,
  fontPreset,
  autoResolvedFont,
  editorFontSize,
  lang,
  t,
  onChangeLayoutBackend,
  onChangeSelectedLayoutModel,
  onChangeSelectedModel,
  onChangeDualModelEnabled,
  onChangeSecondaryModel,
  onChangeAutoVerifyAgree,
  onChangeAutoRouteScripts,
  onChangeRecognitionMode,
  onChangeReviewStrictness,
  onEnhancePages,
  onRectifyCurrentPage,
  onOpenGeometry,
  onDetectStylesScope,
  onSegmentCurrent,
  onSegmentSelected,
  onSegmentAll,
  onRecognizeCurrent,
  onRecognizeSelected,
  onRecognizeAll,
  onOpenImport,
  onOpenBatch,
  onOpenVlm,
  onOpenExport,
  onOpenTrain,
  onOpenSettings,
  onOpenUpdates,
  onOpenModelCatalog,
  onOpenProcessingLog,
  onOpenAccuracy,
  onOpenShortcuts,
  onOpenQuickReview,
  onOpenIntelligence,
  onOpenClusters,
  onChangeWorkspaceMode,
  onUndo,
  onRedo,
  onSelectTheme,
  onChangeFontPreset,
  onChangeFontSize,
  onToggleLang,
}: TopBarProps) {
  const [openMenu, setOpenMenu] = useState<"scan" | "segment" | "recognize" | "review" | "font" | "theme" | null>(null);
  const [scanScope, setScanScope] = useState<ScanScope>("current");
  const [showAdvancedSeg, setShowAdvancedSeg] = useState(false);
  const [showAdvancedOcr, setShowAdvancedOcr] = useState(false);
  const menuHostRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (scanScope === "selected" && selectedPageIds.length === 0) {
      setScanScope("current");
    }
  }, [scanScope, selectedPageIds.length]);

  useEffect(() => {
    const onDocClick = (evt: MouseEvent) => {
      const target = evt.target as HTMLElement | null;
      if (target?.closest('[data-typolith-portal="true"]')) return;
      if (menuHostRef.current && target && !menuHostRef.current.contains(target)) {
        setOpenMenu(null);
      }
    };
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "Escape") {
        if (document.querySelector(".csel-menu")) return;
        setOpenMenu(null);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onDocClick);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, []);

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

  const activeDeviceBadge = useMemo(() => {
    const raw = (lastRuntime?.device || engines?.hardware?.accelerator || "CPU").toUpperCase();
    if (raw.includes("CUDA")) return "CUDA";
    if (raw.includes("MPS")) return "MPS";
    if (raw.includes("COREML")) return "CoreML";
    if (raw.includes("GPU")) return "GPU";
    return "CPU";
  }, [lastRuntime?.device, engines?.hardware?.accelerator]);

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

  const stats = project?.stats;

  const selectedPageSet = useMemo(() => new Set(selectedPageIds), [selectedPageIds]);
  const activePageSummary = useMemo(
    () => (activePageId ? pages.filter((p) => p.id === activePageId) : []),
    [pages, activePageId]
  );
  const selectedPageSummaries = useMemo(
    () => pages.filter((p) => selectedPageSet.has(p.id)),
    [pages, selectedPageSet]
  );

  const segEstPage = estimateSegmentSeconds(activePageId ? 1 : 0, layoutBackend, engines);
  const segEstSelected = estimateSegmentSeconds(selectedPageSummaries.length, layoutBackend, engines);
  const segEstAll = estimateSegmentSeconds(pages.length, layoutBackend, engines);

  const secondaryModelOptions = useMemo<Array<SelectOption<string>>>(
    () => modelOptions.filter((opt) => opt.value !== selectedModel),
    [modelOptions, selectedModel]
  );

  const strictnessOptions = useMemo<Array<SelectOption<ReviewStrictness>>>(
    () => [
      { value: "strict", label: t.reviewStrictnessStrict, description: t.reviewStrictnessStrictTip },
      { value: "standard", label: t.reviewStrictnessStandard, description: t.reviewStrictnessStandardTip },
      { value: "fast", label: t.reviewStrictnessFast, description: t.reviewStrictnessFastTip },
    ],
    [t]
  );

  const dualActive =
    dualModelEnabled &&
    secondaryModelOptions.length > 0 &&
    Boolean(secondaryModel) &&
    secondaryModel !== selectedModel;

  const combineOcrEst = (targetPages: PageSummary[]) => {
    const base = estimateOcrSeconds(targetPages, selectedModel, engines, powerMode);
    if (!dualActive) return base;
    const sec = estimateOcrSeconds(targetPages, secondaryModel, engines, powerMode);
    return {
      ...base,
      seconds: base.seconds + sec.seconds,
      calibrated: base.calibrated && sec.calibrated,
    };
  };

  const ocrEstPage = combineOcrEst(activePageSummary);
  const ocrEstSelected = combineOcrEst(selectedPageSummaries);
  const ocrEstAll = combineOcrEst(pages);

  const selectedWithLinesCount = selectedPageSummaries.filter((p) => p.line_count > 0).length;
  const allWithLinesCount = pages.filter((p) => p.line_count > 0).length;
  const hasEnhancedInScope =
    scanScope === "current"
      ? Boolean(activeScanStatus?.enhanced)
      : scanScope === "selected"
        ? selectedPageSummaries.some((p) => Boolean(p.enhanced_mode))
        : pages.some((p) => Boolean(p.enhanced_mode));
  const canEnhanceScope =
    scanScope === "current"
      ? Boolean(activePageId)
      : scanScope === "selected"
        ? selectedPageSummaries.length > 0
        : pages.length > 0;
  const canDetectStylesScope =
    scanScope === "current"
      ? Boolean(activePageId && pageHasLines)
      : scanScope === "selected"
        ? selectedWithLinesCount > 0
        : allWithLinesCount > 0;
  const scanBusy = busyAction === "enhance" || busyAction === "styles";
  const scanHasActive = Boolean(activeScanStatus?.enhanced);

  return (
    <header className="studio-topbar" ref={menuHostRef}>
      <div className="topbar-brand">
        <div className="brand-mark">
          <TypolithLogo width={18} height={27} />
        </div>
        <div className="brand-titles">
          <span className="brand-name">Typolith</span>
          <button
            type="button"
            className={`brand-version brand-version-btn mono-num${updateAvailable ? " has-update" : ""}`}
            onClick={onOpenUpdates}
            data-tooltip={updateAvailable ? t.updateAvailableTooltip : t.checkUpdatesTooltip}
            aria-label={updateAvailable ? t.updateAvailableTooltip : t.checkUpdatesTooltip}
          >
            <span>v{appVersion}</span>
            {updateAvailable && <span className="brand-update-dot" aria-hidden="true" />}
          </button>
        </div>
      </div>

      <div className="topbar-main">
      <div className="topbar-pipeline">
        <button
          type="button"
          className={busyAction === "import" ? "tb-btn is-busy" : "tb-btn"}
          disabled={busyAction !== null}
          onClick={onOpenImport}
          aria-label={t.importBtn}
        >
          {busyAction === "import" ? <Loader2 size={17} className="spin" /> : <FilePlus2 size={17} />}
          <span>{t.importBtn}</span>
        </button>

        <div className="dropdown-anchor">
          <button
            type="button"
            className={`tb-btn ${scanHasActive ? "tb-btn-active" : ""} ${scanBusy ? "is-busy" : ""}`.trim()}
            disabled={busyAction !== null || (project?.stats.pages ?? 0) === 0}
            aria-expanded={openMenu === "scan"}
            onClick={() => setOpenMenu((m) => (m === "scan" ? null : "scan"))}
            data-tooltip={t.scanToolsTitle}
            aria-label={t.scanToolsTitle}
          >
            {scanBusy ? <Loader2 size={17} className="spin" /> : <Wand2 size={17} />}
            <span>{t.scanToolsBtn}</span>
            <ChevronDown size={14} />
          </button>
          {openMenu === "scan" && (
            <div className="popover-menu scan-tools-popover">
              <div className="popover-label">{t.scanScopeLabel}</div>
              <div className="segmented-control scan-menu-scope" role="radiogroup" aria-label={t.scanScopeLabel}>
                <button
                  type="button"
                  role="radio"
                  aria-checked={scanScope === "current"}
                  className={`seg-btn ${scanScope === "current" ? "active" : ""}`}
                  disabled={!activePageId}
                  onClick={() => setScanScope("current")}
                >
                  {t.scanScopeCurrent}
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={scanScope === "selected"}
                  className={`seg-btn ${scanScope === "selected" ? "active" : ""}`}
                  disabled={selectedPageSummaries.length === 0}
                  onClick={() => setScanScope("selected")}
                >
                  {t.scanScopeSelected} ({selectedPageSummaries.length})
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={scanScope === "all"}
                  className={`seg-btn ${scanScope === "all" ? "active" : ""}`}
                  disabled={pages.length === 0}
                  onClick={() => setScanScope("all")}
                >
                  {t.scanScopeAll} ({pages.length})
                </button>
              </div>

              <div className="popover-sep" />
              <div className="popover-label">{t.scanCleanupSection}</div>
              <button
                type="button"
                className="popover-item popover-item-with-eta"
                disabled={!canEnhanceScope || busyAction !== null}
                data-tooltip={t.scanEnhanceAutoTip}
                aria-label={t.scanEnhanceAuto}
                onClick={() => {
                  setOpenMenu(null);
                  onEnhancePages(scanScope, "auto");
                }}
              >
                <span className="popover-item-icon">
                  <Wand2 size={15} />
                  <span>{t.scanEnhanceAuto}</span>
                </span>
              </button>
              <button
                type="button"
                className="popover-item popover-item-with-eta"
                disabled={!canEnhanceScope || busyAction !== null}
                data-tooltip={t.scanEnhanceLightTip}
                aria-label={t.scanEnhanceLight}
                onClick={() => {
                  setOpenMenu(null);
                  onEnhancePages(scanScope, "light");
                }}
              >
                <span className="popover-item-icon">
                  <Sun size={15} />
                  <span>{t.scanEnhanceLight}</span>
                </span>
                {scanScope === "current" && activeScanStatus?.enhanced && activeScanStatus.mode === "light" && (
                  <span className="popover-item-badge">{t.scanActiveBadge}</span>
                )}
              </button>
              <button
                type="button"
                className="popover-item popover-item-with-eta"
                disabled={!canEnhanceScope || busyAction !== null}
                data-tooltip={t.scanEnhanceDeepTip}
                aria-label={t.scanEnhanceDeep}
                onClick={() => {
                  setOpenMenu(null);
                  onEnhancePages(scanScope, "deep");
                }}
              >
                <span className="popover-item-icon">
                  <Eraser size={15} />
                  <span>{t.scanEnhanceDeep}</span>
                </span>
                {scanScope === "current" && activeScanStatus?.enhanced && activeScanStatus.mode === "deep" && (
                  <span className="popover-item-badge">{t.scanActiveBadge}</span>
                )}
              </button>
              <button
                type="button"
                className="popover-item popover-item-icon"
                disabled={!canEnhanceScope || !hasEnhancedInScope || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onEnhancePages(scanScope, "off");
                }}
              >
                <RotateCcw size={15} />
                <span>{t.scanRevertOriginal}</span>
              </button>

              <div className="popover-sep" />
              <div className="popover-label">{t.scanGeometrySection}</div>
              <button
                type="button"
                className="popover-item popover-item-icon"
                disabled={!activePageId || busyAction !== null}
                data-tooltip={t.scanRectifyAutoTip}
                aria-label={t.scanRectifyAutoBtn}
                onClick={() => {
                  setOpenMenu(null);
                  onRectifyCurrentPage();
                }}
              >
                <Compass size={15} />
                <span>{t.scanRectifyAutoBtn}</span>
              </button>
              <button
                type="button"
                className="popover-item popover-item-icon"
                disabled={busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onOpenGeometry();
                }}
              >
                <Settings2 size={15} />
                <span>{t.scanGeometrySetupBtn}</span>
              </button>

              <div className="popover-sep" />
              <div className="popover-label">{t.scanStylesSection}</div>
              <button
                type="button"
                className="popover-item popover-item-icon"
                disabled={!canDetectStylesScope || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onDetectStylesScope(scanScope);
                }}
              >
                <Type size={15} />
                <span>{t.scanDetectStylesBtn}</span>
              </button>
            </div>
          )}
        </div>

        <div className="dropdown-anchor">
          <button
            type="button"
            className={`tb-btn tb-btn-accent ${busyAction === "segment" ? "is-busy" : ""}`}
            disabled={busyAction !== null}
            aria-expanded={openMenu === "segment"}
            onClick={() => setOpenMenu((m) => (m === "segment" ? null : "segment"))}
            aria-label={t.segmentBtn}
          >
            {busyAction === "segment" ? <Loader2 size={17} className="spin" /> : <ScanText size={17} />}
            <span>{t.segmentBtn}</span>
            <ChevronDown size={14} />
          </button>
          {openMenu === "segment" && (
            <div className="popover-menu">
              <button
                type="button"
                className="popover-item popover-item-with-eta"
                disabled={!activePageId || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onSegmentCurrent();
                }}
              >
                <span className="popover-item-icon">
                  <FileText size={15} />
                  <span>{t.segmentPage}</span>
                </span>
                {activePageId && (
                  <span
                    className="popover-eta mono-num"
                    data-tooltip={segEstPage.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
                  >
                    {formatDuration(segEstPage.seconds, lang, !segEstPage.calibrated)}
                  </span>
                )}
              </button>
              {selectedPageSummaries.length > 0 && (
                <button
                  type="button"
                  className="popover-item popover-item-with-eta popover-item-highlight"
                  disabled={busyAction !== null}
                  onClick={() => {
                    setOpenMenu(null);
                    onSegmentSelected();
                  }}
                >
                  <span className="popover-item-icon">
                    <CheckSquare size={15} />
                    <span>
                      {t.segmentSelected} ({selectedPageSummaries.length})
                    </span>
                  </span>
                  <span
                    className="popover-eta mono-num"
                    data-tooltip={segEstSelected.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
                  >
                    {formatDuration(segEstSelected.seconds, lang, !segEstSelected.calibrated)}
                  </span>
                </button>
              )}
              <button
                type="button"
                className="popover-item popover-item-with-eta"
                disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onSegmentAll();
                }}
              >
                <span className="popover-item-icon">
                  <Files size={15} />
                  <span>
                    {t.segmentAll} ({pages.length})
                  </span>
                </span>
                {pages.length > 0 && (
                  <span
                    className="popover-eta mono-num"
                    data-tooltip={segEstAll.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
                  >
                    {formatDuration(segEstAll.seconds, lang, !segEstAll.calibrated)}
                  </span>
                )}
              </button>
              <div className="popover-footnote">
                {segEstAll.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
              </div>
              <div className="popover-sep" />
              <button
                type="button"
                className="collapsible-adv-btn"
                aria-expanded={showAdvancedSeg}
                onClick={() => setShowAdvancedSeg((v) => !v)}
              >
                <span className="collapsible-adv-title">
                  <Settings2 size={13} />
                  <span>{t.advancedSettingsBtn}</span>
                </span>
                <ChevronDown
                  size={13}
                  style={{
                    transform: showAdvancedSeg ? "rotate(180deg)" : undefined,
                    transition: "transform 140ms ease",
                  }}
                />
              </button>
              <div
                className={showAdvancedSeg ? "smooth-collapse is-open" : "smooth-collapse"}
                aria-hidden={!showAdvancedSeg}
                inert={!showAdvancedSeg ? true : undefined}
              >
                <div className="smooth-collapse-inner">
                  <div className="collapsible-adv-body">
                    <div className="popover-label">{t.segmentEngineLabel}</div>
                    <CustomSelect
                      size="md"
                      value={layoutBackend}
                      options={layoutOptions}
                      onChange={onChangeLayoutBackend}
                      ariaLabel={t.segmentEngineLabel}
                    />
                    {(engines?.layout_models?.length ?? 0) > 0 &&
                      (layoutBackend === "auto" || layoutBackend === "onnx-layout") && (
                        <>
                          <div className="popover-label">{t.layoutModelLabel}</div>
                          <CustomSelect
                            size="md"
                            value={selectedLayoutModel}
                            options={layoutModelOptions}
                            onChange={onChangeSelectedLayoutModel}
                            ariaLabel={t.layoutModelLabel}
                          />
                        </>
                      )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="dropdown-anchor">
          <button
            type="button"
            className={busyAction === "ocr" || busyAction === "verify" ? "tb-btn is-busy" : "tb-btn"}
            disabled={busyAction !== null}
            aria-expanded={openMenu === "recognize"}
            onClick={() => setOpenMenu((m) => (m === "recognize" ? null : "recognize"))}
            aria-label={t.recognizeBtn}
          >
            {busyAction === "ocr" || busyAction === "verify" ? (
              <Loader2 size={17} className="spin" />
            ) : (
              <Cpu size={17} />
            )}
            <span>{t.recognizeBtn}</span>
            <ChevronDown size={14} />
          </button>
          {openMenu === "recognize" && (
            <div className="popover-menu">
              <div className="popover-label">{t.recognizeOpticalSection}</div>
              {engines && engines.local_models.length > 0 ? (
                <>
                  <CustomSelect
                    size="md"
                    value={selectedModel}
                    options={modelOptions}
                    onChange={onChangeSelectedModel}
                    ariaLabel={t.recognizeOpticalSection}
                  />
                  <div className="popover-power-row" style={{ marginTop: 6 }}>
                    <span className="popover-power-label">{t.recognitionModeLabel}</span>
                    <div
                      className="segmented-control power-mode-seg power-mode-seg-sm"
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
                          onClick={() => onChangeRecognitionMode(opt.value)}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="popover-sep" />
                  <button
                    type="button"
                    className="popover-item popover-item-with-eta"
                    disabled={!activePageId || !pageHasLines || busyAction !== null}
                    onClick={() => {
                      setOpenMenu(null);
                      onRecognizeCurrent();
                    }}
                  >
                    <span className="popover-item-icon">
                      <FileText size={15} />
                      <span>{t.recognizePage}</span>
                    </span>
                    {ocrEstPage.eligiblePages > 0 && (
                      <span
                        className="popover-eta mono-num"
                        data-tooltip={ocrEstPage.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
                      >
                        {formatDuration(ocrEstPage.seconds, lang, !ocrEstPage.calibrated)}
                      </span>
                    )}
                  </button>
                  {selectedPageSummaries.length > 0 && (
                    <button
                      type="button"
                      className="popover-item popover-item-with-eta popover-item-highlight"
                      disabled={ocrEstSelected.eligiblePages === 0 || busyAction !== null}
                      onClick={() => {
                        setOpenMenu(null);
                        onRecognizeSelected();
                      }}
                    >
                      <span className="popover-item-icon">
                        <CheckSquare size={15} />
                        <span>
                          {t.recognizeSelected} ({selectedPageSummaries.length})
                        </span>
                      </span>
                      {ocrEstSelected.eligiblePages > 0 && (
                        <span
                          className="popover-eta mono-num"
                          data-tooltip={ocrEstSelected.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
                        >
                          {formatDuration(ocrEstSelected.seconds, lang, !ocrEstSelected.calibrated)}
                        </span>
                      )}
                    </button>
                  )}
                  <button
                    type="button"
                    className="popover-item popover-item-with-eta"
                    disabled={(project?.stats.pages ?? 0) === 0 || ocrEstAll.eligiblePages === 0 || busyAction !== null}
                    onClick={() => {
                      setOpenMenu(null);
                      onRecognizeAll();
                    }}
                  >
                    <span className="popover-item-icon">
                      <Files size={15} />
                      <span>
                        {t.recognizeAll} ({pages.length})
                      </span>
                    </span>
                    {ocrEstAll.eligiblePages > 0 && (
                      <span
                        className="popover-eta mono-num"
                        data-tooltip={ocrEstAll.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
                      >
                        {formatDuration(ocrEstAll.seconds, lang, !ocrEstAll.calibrated)}
                      </span>
                    )}
                  </button>
                  <div className="popover-footnote">
                    {ocrEstAll.calibrated ? t.estimateHintCalibrated : t.estimateHintApprox}
                  </div>
                  <div className="popover-sep" />
                  <button
                    type="button"
                    className="collapsible-adv-btn"
                    aria-expanded={showAdvancedOcr}
                    onClick={() => setShowAdvancedOcr((v) => !v)}
                  >
                    <span className="collapsible-adv-title">
                      <Settings2 size={13} />
                      <span>{t.advancedSettingsBtn}</span>
                    </span>
                    <ChevronDown
                      size={13}
                      style={{
                        transform: showAdvancedOcr ? "rotate(180deg)" : undefined,
                        transition: "transform 140ms ease",
                      }}
                    />
                  </button>
                  <div
                    className={showAdvancedOcr ? "smooth-collapse is-open" : "smooth-collapse"}
                    aria-hidden={!showAdvancedOcr}
                    inert={!showAdvancedOcr ? true : undefined}
                  >
                    <div className="smooth-collapse-inner">
                      <div className="collapsible-adv-body">
                        <div className="popover-power-row">
                          <span className="popover-power-label">{t.reviewStrictnessLabel}</span>
                          <CustomSelect
                            size="sm"
                            value={reviewStrictness}
                            options={strictnessOptions}
                            onChange={onChangeReviewStrictness}
                            ariaLabel={t.reviewStrictnessLabel}
                          />
                        </div>
                        {engines?.style_model_available && (engines?.local_models?.length ?? 0) >= 2 && (
                          <div className="popover-arbitration-box" style={{ marginBottom: 4 }}>
                            <label className="popover-arb-check">
                              <input
                                type="checkbox"
                                checked={autoRouteScripts}
                                onChange={(e) => onChangeAutoRouteScripts(e.target.checked)}
                              />
                              <span>{t.autoRouteScriptsLabel}</span>
                            </label>
                            <div className="popover-footnote">{t.autoRouteScriptsHint}</div>
                          </div>
                        )}
                        {secondaryModelOptions.length > 0 && (
                          <div className="popover-arbitration-box">
                            <label className="popover-arb-check">
                              <input
                                type="checkbox"
                                checked={dualModelEnabled}
                                onChange={(e) => onChangeDualModelEnabled(e.target.checked)}
                              />
                              <span>{t.arbToggleLabel}</span>
                            </label>
                            <div
                              className={dualModelEnabled ? "smooth-collapse is-open" : "smooth-collapse"}
                              aria-hidden={!dualModelEnabled}
                              inert={!dualModelEnabled ? true : undefined}
                            >
                              <div className="smooth-collapse-inner">
                                <div className="popover-arb-sub">
                                  <div className="popover-power-label">{t.arbSecondaryLabel}</div>
                                  <CustomSelect
                                    size="md"
                                    value={secondaryModel}
                                    options={secondaryModelOptions}
                                    onChange={onChangeSecondaryModel}
                                    ariaLabel={t.arbSecondaryLabel}
                                  />
                                  <label className="popover-arb-check">
                                    <input
                                      type="checkbox"
                                      checked={autoVerifyAgree}
                                      onChange={(e) => onChangeAutoVerifyAgree(e.target.checked)}
                                    />
                                    <span>{t.arbAutoVerifyLabel}</span>
                                  </label>
                                  <div className="popover-footnote">{t.arbHint}</div>
                                </div>
                              </div>
                            </div>
                          </div>
                        )}
                        <div className="popover-sep" />
                        <button
                          type="button"
                          className="popover-item popover-item-icon"
                          disabled={!activePageId || !pageHasLines || busyAction !== null}
                          onClick={() => {
                            setOpenMenu(null);
                            onOpenVlm();
                          }}
                        >
                          <Sparkles size={15} />
                          <span>{t.recognizeVlmAction}</span>
                        </button>
                        <button
                          type="button"
                          className="popover-item popover-item-icon"
                          disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
                          onClick={() => {
                            setOpenMenu(null);
                            onOpenTrain();
                          }}
                        >
                          <GraduationCap size={15} />
                          <span>{t.trainBtn}</span>
                        </button>
                        <button
                          type="button"
                          className="popover-item popover-item-icon"
                          onClick={() => {
                            setOpenMenu(null);
                            onOpenSettings();
                          }}
                        >
                          <Settings2 size={15} />
                          <span>{t.recognizeOpenSettingsBtn}</span>
                        </button>
                      </div>
                    </div>
                  </div>
                  <div className="popover-sep" />
                  <button
                    type="button"
                    className="popover-item popover-item-icon"
                    onClick={() => {
                      setOpenMenu(null);
                      onOpenModelCatalog();
                    }}
                  >
                    <FolderPlus size={15} />
                    <span>{t.openModelCatalogBtn}</span>
                  </button>
                </>
              ) : (
                <div className="popover-empty">
                  <p>{t.noLocalModels}</p>
                  <button
                    type="button"
                    className="popover-item popover-item-icon"
                    onClick={() => {
                      setOpenMenu(null);
                      onOpenModelCatalog();
                    }}
                  >
                    <FolderPlus size={15} />
                    <span>{t.openModelCatalogBtn}</span>
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {project && stats && stats.lines > 0 && (
          <div className="dropdown-anchor">
            <button
              type="button"
              className="tb-btn tb-quick-review-btn"
              disabled={busyAction !== null}
              aria-expanded={openMenu === "review"}
              onClick={() => setOpenMenu((m) => (m === "review" ? null : "review"))}
              data-tooltip={t.quickReviewBtnTitle}
              aria-label={t.quickReviewTopBtn}
            >
              <ListChecks size={16} />
              <span>{t.quickReviewTopBtn}</span>
              {stats.flagged > 0 && (
                <span className="qr-top-badge mono-num">{stats.flagged}</span>
              )}
              <ChevronDown size={14} />
            </button>
            {openMenu === "review" && (
              <div className="popover-menu">
                <button
                  type="button"
                  className="popover-item popover-item-with-eta"
                  onClick={() => {
                    setOpenMenu(null);
                    onOpenQuickReview();
                  }}
                >
                  <span className="popover-item-icon">
                    <ListChecks size={15} />
                    <span>{t.reviewMenuQuick}</span>
                  </span>
                  {stats.flagged > 0 && (
                    <span className="qr-top-badge mono-num">{stats.flagged}</span>
                  )}
                </button>
                <button
                  type="button"
                  className="popover-item popover-item-icon"
                  onClick={() => {
                    setOpenMenu(null);
                    onOpenIntelligence();
                  }}
                >
                  <Sparkles size={15} />
                  <span>{t.reviewMenuIntel}</span>
                </button>
                <button
                  type="button"
                  className="popover-item popover-item-icon"
                  onClick={() => {
                    setOpenMenu(null);
                    onOpenClusters();
                  }}
                >
                  <SpellCheck2 size={15} />
                  <span>{t.reviewMenuClusters}</span>
                </button>
                <button
                  type="button"
                  className="popover-item popover-item-icon"
                  onClick={() => {
                    setOpenMenu(null);
                    onOpenAccuracy();
                  }}
                >
                  <Target size={15} />
                  <span>{t.reviewMenuAccuracy}</span>
                </button>
              </div>
            )}
          </div>
        )}

        <button
          type="button"
          className="tb-btn"
          disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
          onClick={onOpenBatch}
          data-tooltip={t.batchTitle}
          aria-label={t.batchTitle}
        >
          <Layers size={17} />
          <span>{t.batchBtn}</span>
        </button>

        <button
          type="button"
          className={busyAction === "export" ? "tb-btn is-busy" : "tb-btn"}
          disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
          onClick={onOpenExport}
          aria-label={t.exportBtn}
        >
          {busyAction === "export" ? <Loader2 size={17} className="spin" /> : <Download size={17} />}
          <span>{t.exportBtn}</span>
        </button>
      </div>

      <div className="topbar-right">
        <div className="segmented-control" role="group" aria-label={t.workspaceViewLabel}>
          <button
            type="button"
            className={workspaceMode === "studio" ? "seg-btn active" : "seg-btn"}
            onClick={() => onChangeWorkspaceMode("studio")}
            data-tooltip={t.modeStudioTip}
            aria-label={t.modeStudioTip}
          >
            <Columns2 size={16} />
            <span>{t.modeStudio}</span>
          </button>
          <button
            type="button"
            className={workspaceMode === "reading" ? "seg-btn active" : "seg-btn"}
            onClick={() => onChangeWorkspaceMode("reading")}
            data-tooltip={t.modeReadingTip}
            aria-label={t.modeReadingTip}
          >
            <AlignLeft size={16} />
            <span>{t.modeReading}</span>
          </button>
        </div>

        <div className="icon-btn-group">
          <button
            type="button"
            className="tb-icon-btn"
            disabled={!canUndo}
            onClick={onUndo}
            data-tooltip={t.undoTitle}
            aria-label={t.undoTitle}
          >
            <Undo2 size={18} />
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            disabled={!canRedo}
            onClick={onRedo}
            data-tooltip={t.redoTitle}
            aria-label={t.redoTitle}
          >
            <Redo2 size={18} />
          </button>
        </div>

        <div className="icon-btn-group">
          <div className="dropdown-anchor">
            <button
              type="button"
              className={
                openMenu === "font" || fontPreset !== "auto"
                  ? "tb-icon-btn tb-font-btn active"
                  : "tb-icon-btn tb-font-btn"
              }
              aria-expanded={openMenu === "font"}
              onClick={() => setOpenMenu((m) => (m === "font" ? null : "font"))}
              data-tooltip={t.fontMenuTitle}
              aria-label={t.fontMenuTitle}
            >
              <span className="tb-font-glyph">Aa</span>
            </button>
            {openMenu === "font" && (
              <div className="popover-menu popover-menu-right font-popover">
                <div className="popover-label">{t.fontMenuTitle}</div>
                <div className="font-popover-hint">{t.fontMenuHint}</div>
                {(
                  [
                    {
                      id: "auto",
                      label: t.fontShortAuto,
                      desc: autoResolvedFont
                        ? `${t.fontDescAuto}: ${
                            autoResolvedFont === "slavonic"
                              ? t.fontShortSlavonic
                              : t.fontShortAcademic
                          }`
                        : t.fontDescAuto,
                    },
                    { id: "academic", label: t.fontShortAcademic, desc: t.fontDescAcademic },
                    { id: "slavonic", label: t.fontShortSlavonic, desc: t.fontDescSlavonic },
                    { id: "sans", label: t.fontShortSans, desc: t.fontDescSans },
                    { id: "mono", label: t.fontShortMono, desc: t.fontDescMono },
                  ] as const
                ).map((item) => {
                  const active = fontPreset === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={active ? "popover-item font-option active" : "popover-item font-option"}
                      onClick={() => {
                        onChangeFontPreset(item.id);
                        setOpenMenu(null);
                      }}
                    >
                      <span className={`font-swatch font-swatch-${item.id}`} aria-hidden="true">
                        Аа
                      </span>
                      <span className="font-option-text">
                        <span className="font-option-label">{item.label}</span>
                        <span className="font-option-desc">{item.desc}</span>
                      </span>
                      {active && <Check size={14} className="theme-option-check" />}
                    </button>
                  );
                })}
                <div className="popover-divider" />
                <div className="font-size-row">
                  <span className="font-size-label">{t.fontSizeLabel}</span>
                  <div className="font-size-controls">
                    <button
                      type="button"
                      className="mini-action-btn"
                      onClick={() => onChangeFontSize(-2)}
                      disabled={editorFontSize <= 17}
                      data-tooltip={t.fontSmaller}
                      aria-label={t.fontSmaller}
                    >
                      A−
                    </button>
                    <span className="mono-num font-size-val">{editorFontSize}px</span>
                    <button
                      type="button"
                      className="mini-action-btn"
                      onClick={() => onChangeFontSize(2)}
                      disabled={editorFontSize >= 30}
                      data-tooltip={t.fontLarger}
                      aria-label={t.fontLarger}
                    >
                      A+
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
          <button
            type="button"
            className="tb-icon-btn tb-lang-btn"
            onClick={onToggleLang}
            data-tooltip="RU / EN"
            aria-label="RU / EN"
          >
            {lang.toUpperCase()}
          </button>
          <div className="dropdown-anchor">
            <button
              type="button"
              className={theme === "slovesitsa" ? "tb-icon-btn tb-theme-slovesitsa" : "tb-icon-btn"}
              aria-expanded={openMenu === "theme"}
              onClick={() => setOpenMenu((m) => (m === "theme" ? null : "theme"))}
              data-tooltip={t.themeMenuTitle}
              aria-label={t.themeMenuTitle}
            >
              {theme === "light" ? (
                <Sun size={17} />
              ) : theme === "dark" ? (
                <Moon size={17} />
              ) : (
                <Flame size={17} />
              )}
            </button>
            {openMenu === "theme" && (
              <div className="popover-menu popover-menu-right theme-popover">
                <div className="popover-label">{t.themeMenuTitle}</div>
                {(
                  [
                    { id: "light", label: t.themeLight },
                    { id: "dark", label: t.themeDark },
                    { id: "slovesitsa", label: t.themeSlovesitsa },
                  ] as const
                ).map((item) => {
                  const active = theme === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={active ? "popover-item theme-option active" : "popover-item theme-option"}
                      onClick={() => {
                        onSelectTheme(item.id);
                        setOpenMenu(null);
                      }}
                    >
                      <span className={`theme-swatch swatch-${item.id}`} aria-hidden="true" />
                      <span className="theme-option-label">{item.label}</span>
                      {active && <Check size={14} className="theme-option-check" />}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
          <button
            type="button"
            className="device-pill mono-num"
            onClick={onOpenProcessingLog}
            data-tooltip={`${t.processingLogBtn} · ${t.deviceActiveLabel}: ${activeDeviceBadge}`}
            aria-label={t.processingLogBtn}
          >
            <History size={14} />
            <span>{activeDeviceBadge}</span>
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            onClick={onOpenShortcuts}
            data-tooltip={t.shortcutsTitle}
            aria-label={t.shortcutsTitle}
          >
            <HelpCircle size={18} />
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            onClick={onOpenSettings}
            data-tooltip={t.settingsTitle}
            aria-label={t.settingsTitle}
          >
            <Settings2 size={18} />
          </button>
        </div>
      </div>
      </div>
    </header>
  );
}
