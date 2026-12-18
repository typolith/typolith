import { AlertCircle, CheckCircle2, UploadCloud, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ActivityBar, type ActivityState } from "./components/ActivityBar";
import { AccuracyModal } from "./components/AccuracyModal";
import { BatchModal } from "./components/BatchModal";
import { BookIntelligenceModal } from "./components/BookIntelligenceModal";
import { GlobalTooltip } from "./components/GlobalTooltip";
import { LineStripEditor, type UnsavedDraftSnapshot } from "./components/LineStripEditor";
import {
  ConfirmDeletePagesModal,
  ExportModal,
  ImportModal,
  ModelCatalogModal,
  QaModal,
  ReplaceModal,
  SettingsDrawer,
  ShortcutsModal,
  TrainModal,
  VlmModal,
} from "./components/Modals";
import { PageCanvas } from "./components/PageCanvas";
import { PageSidebar } from "./components/PageSidebar";
import { ProcessingLogModal } from "./components/ProcessingLogModal";
import { QuickReviewModal } from "./components/QuickReviewModal";
import { ReadingView } from "./components/ReadingView";
import { StructureModal, type StructureTab } from "./components/StructureModal";
import { TopBar } from "./components/TopBar";
import { UpdateModal } from "./components/UpdateModal";
import { VirtualizedLineList } from "./components/VirtualizedLineList";
import { WordClustersModal } from "./components/WordClustersModal";
import { createUndoRedoStack, popRedo, popUndo, pushCommand } from "./history";
import { extractApiError, formatUserError } from "./errors";
import { getMessages } from "./i18n";
import { apiUrl } from "./platform";
import { inferEffectiveFontPreset } from "./utils/scriptShaping";
import {
  estimateOcrSeconds,
  estimateSegmentSeconds,
  recordOcrSample,
  recordSegmentSample,
} from "./runtimeEstimate";
import type {
  BatchJobState,
  BatchResumableSummary,
  CanvasImageView,
  CanvasTool,
  ColorSpan,
  ComputeDevice,
  EnginesInfo,
  ExportFormat,
  FlaggedSortMode,
  FontPreset,
  LangCode,
  LayoutBackend,
  LineStatus,
  Page,
  PageGeometryApplyResponse,
  PageScanStatus,
  PageSummary,
  Point,
  PowerMode,
  ProjectInfo,
  RecognitionMode,
  RecognizeResponse,
  RegionType,
  ReplaceResponse,
  ReprintPaper,
  RestoreScanMode,
  ReviewSpan,
  ReviewStrictness,
  RubricPreprocessMode,
  RuntimeInfo,
  ScanEnhanceMode,
  ScanScope,
  ScriptProfile,
  SearchHit,
  SearchMode,
  SegmentResponse,
  TextLine,
  ThemeMode,
  UpdateCheckInfo,
  VerifyHardSpansResponse,
  VerifyResponse,
  WorkspaceMode,
} from "./types";

function isEditableFocus(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.closest(".cm-editor")) return true;
  return target.isContentEditable;
}

type ModalKind = "import" | "batch" | "export" | "vlm" | "train" | "replace" | "qa" | "clusters" | "quick-review" | "structure" | "intelligence" | "settings" | "shortcuts" | "models" | "accuracy" | "log" | "updates" | null;

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem("typolith_theme");
    if (saved === "dark" || saved === "light" || saved === "slovesitsa") return saved;
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches) {
      return "dark";
    }
    return "light";
  });
  const [lang, setLang] = useState<LangCode>(() => {
    const saved = localStorage.getItem("typolith_lang");
    if (saved === "ru" || saved === "en") return saved;
    if (typeof navigator !== "undefined" && navigator.language?.toLowerCase().startsWith("ru")) {
      return "ru";
    }
    return "en";
  });
  const [appVersion, setAppVersion] = useState<string>("0.4.12");
  const [updateInfo, setUpdateInfo] = useState<UpdateCheckInfo | null>(null);
  const [autoUpdateCheck, setAutoUpdateCheck] = useState<boolean>(
    () => localStorage.getItem("typolith_auto_update_check") !== "0"
  );
  const [fontPreset, setFontPreset] = useState<FontPreset>(() => {
    const saved = localStorage.getItem("typolith_font_preset");
    if (
      saved === "auto" ||
      saved === "academic" ||
      saved === "slavonic" ||
      saved === "sans" ||
      saved === "mono"
    ) {
      return saved;
    }
    return "auto";
  });
  const [editorFontSize, setEditorFontSize] = useState<number>(() => {
    const saved = Number.parseInt(localStorage.getItem("typolith_editor_font_size") ?? "", 10);
    return Number.isFinite(saved) && saved >= 17 && saved <= 30 ? saved : 22;
  });
  const [powerMode, setPowerMode] = useState<PowerMode>(() => {
    const saved = localStorage.getItem("typolith_power_mode");
    if (saved === "quiet" || saved === "normal" || saved === "max") return saved;
    return "normal";
  });
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>(() => {
    const saved = localStorage.getItem("typolith_recognition_mode");
    if (saved === "fast" || saved === "quality") return saved;
    return "fast";
  });
  const [restoreScan, setRestoreScan] = useState<RestoreScanMode>(() => {
    const saved = localStorage.getItem("typolith_restore_scan");
    if (saved === "off" || saved === "auto" || saved === "restore" || saved === "neural") return saved;
    return "off";
  });
  const [reviewStrictness, setReviewStrictness] = useState<ReviewStrictness>(() => {
    const saved = localStorage.getItem("typolith_review_strictness");
    if (saved === "strict" || saved === "standard" || saved === "fast") return saved;
    return "standard";
  });
  const [showMinorReviews, setShowMinorReviews] = useState<boolean>(
    () => localStorage.getItem("typolith_show_minor_reviews") !== "0"
  );
  const [rubricPreprocess, setRubricPreprocess] = useState<RubricPreprocessMode>(() => {
    const saved = localStorage.getItem("typolith_rubric_preprocess");
    if (saved === "auto" || saved === "off" || saved === "cinnabar") return saved;
    return "auto";
  });

  const t = useMemo(() => getMessages(lang), [lang]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("typolith_theme", theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang;
    localStorage.setItem("typolith_lang", lang);
  }, [lang]);

  useEffect(() => {
    document.documentElement.setAttribute("data-font", fontPreset);
    localStorage.setItem("typolith_font_preset", fontPreset);
  }, [fontPreset]);

  useEffect(() => {
    localStorage.setItem("typolith_editor_font_size", String(editorFontSize));
  }, [editorFontSize]);

  useEffect(() => {
    localStorage.setItem("typolith_power_mode", powerMode);
  }, [powerMode]);

  useEffect(() => {
    localStorage.setItem("typolith_recognition_mode", recognitionMode);
  }, [recognitionMode]);

  useEffect(() => {
    localStorage.setItem("typolith_restore_scan", restoreScan);
  }, [restoreScan]);

  useEffect(() => {
    localStorage.setItem("typolith_review_strictness", reviewStrictness);
  }, [reviewStrictness]);

  useEffect(() => {
    localStorage.setItem("typolith_show_minor_reviews", showMinorReviews ? "1" : "0");
  }, [showMinorReviews]);

  useEffect(() => {
    localStorage.setItem("typolith_rubric_preprocess", rubricPreprocess);
  }, [rubricPreprocess]);

  const handleChangeFontSize = useCallback((delta: number) => {
    setEditorFontSize((prev) => Math.max(17, Math.min(30, prev + delta)));
  }, []);

  const [project, setProject] = useState<ProjectInfo | null>(null);
  const [engines, setEngines] = useState<EnginesInfo | null>(null);

  useEffect(() => {
    if (project?.manifest.script_profile) {
      document.documentElement.setAttribute("data-script", project.manifest.script_profile);
    }
  }, [project?.manifest.script_profile]);
  const [pages, setPages] = useState<PageSummary[]>([]);
  const [activePageId, setActivePageId] = useState<string | null>(null);
  const [selectedPageIds, setSelectedPageIds] = useState<string[]>([]);
  const [activePage, setActivePage] = useState<Page | null>(null);
  const [selectedLineId, setSelectedLineId] = useState<string | null>(null);

  const [layoutBackend, setLayoutBackend] = useState<LayoutBackend>("auto");
  const [selectedLayoutModel, setSelectedLayoutModel] = useState<string>(
    () => localStorage.getItem("typolith_layout_model") ?? ""
  );
  const [computeDevice, setComputeDevice] = useState<ComputeDevice>(() => {
    const saved = localStorage.getItem("typolith_device");
    if (saved === "auto" || saved === "cuda" || saved === "mps" || saved === "cpu") return saved;
    return "auto";
  });
  const [lastRuntime, setLastRuntime] = useState<RuntimeInfo | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("");

  useEffect(() => {
    localStorage.setItem("typolith_layout_model", selectedLayoutModel);
  }, [selectedLayoutModel]);

  useEffect(() => {
    localStorage.setItem("typolith_device", computeDevice);
  }, [computeDevice]);

  const autoResolvedFont = useMemo(
    () => inferEffectiveFontPreset(activePage, selectedModel, project?.manifest.script_profile),
    [activePage, selectedModel, project?.manifest.script_profile]
  );

  useEffect(() => {
    document.documentElement.setAttribute("data-auto-font", autoResolvedFont);
  }, [autoResolvedFont]);
  const [dualModelEnabled, setDualModelEnabled] = useState<boolean>(
    () => localStorage.getItem("typolith_dual_model_enabled") === "1"
  );
  const [secondaryModel, setSecondaryModel] = useState<string>("");
  const [autoVerifyAgree, setAutoVerifyAgree] = useState<boolean>(
    () => localStorage.getItem("typolith_auto_verify_agree") === "1"
  );
  const [autoRouteScripts, setAutoRouteScripts] = useState<boolean>(
    () =>
      localStorage.getItem("typolith_auto_route_scripts") === "1" &&
      localStorage.getItem("typolith_dual_model_enabled") !== "1"
  );

  useEffect(() => {
    localStorage.setItem("typolith_dual_model_enabled", dualModelEnabled ? "1" : "0");
  }, [dualModelEnabled]);

  useEffect(() => {
    localStorage.setItem("typolith_auto_verify_agree", autoVerifyAgree ? "1" : "0");
  }, [autoVerifyAgree]);

  useEffect(() => {
    localStorage.setItem("typolith_auto_route_scripts", autoRouteScripts ? "1" : "0");
  }, [autoRouteScripts]);

  const handleChangeDualModelEnabled = useCallback((enabled: boolean) => {
    setDualModelEnabled(enabled);
    if (enabled) setAutoRouteScripts(false);
  }, []);

  const handleChangeAutoRouteScripts = useCallback((enabled: boolean) => {
    setAutoRouteScripts(enabled);
    if (enabled) setDualModelEnabled(false);
  }, []);

  useEffect(() => {
    const locals = engines?.local_models ?? [];
    const candidates = locals.filter((m) => m !== selectedModel);
    if (candidates.length === 0) {
      if (secondaryModel !== "") setSecondaryModel("");
      return;
    }
    if (!secondaryModel || !candidates.includes(secondaryModel)) {
      setSecondaryModel(candidates[0]);
    }
  }, [engines?.local_models, selectedModel, secondaryModel]);
  const [onlyFlagged, setOnlyFlagged] = useState(false);
  const [flaggedSort, setFlaggedSort] = useState<FlaggedSortMode>("order");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [activity, setActivity] = useState<ActivityState | null>(null);
  const [stopping, setStopping] = useState(false);
  const [activeBatchJob, setActiveBatchJob] = useState<BatchJobState | null>(null);
  const [resumableBatchJob, setResumableBatchJob] = useState<BatchResumableSummary | null>(null);
  const [batchJobCancelling, setBatchJobCancelling] = useState(false);
  const lastBatchRefreshDoneRef = useRef(0);
  const lastBatchRefreshAtRef = useRef(0);
  const cancelRunRef = useRef(false);
  const lastCheckedPageRef = useRef<string | null>(null);
  const [activeScanStatus, setActiveScanStatus] = useState<PageScanStatus | null>(null);
  const [canvasImageView, setCanvasImageView] = useState<CanvasImageView>("auto");
  const [imageVersion, setImageVersion] = useState<number>(0);
  const [structureInitialTab, setStructureInitialTab] = useState<StructureTab>("lexicon");

  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>("studio");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [lineListCollapsed, setLineListCollapsed] = useState<boolean>(
    () => localStorage.getItem("typolith_line_list_collapsed") === "1"
  );
  const [canvasTool, setCanvasTool] = useState<CanvasTool>("select");

  useEffect(() => {
    localStorage.setItem("typolith_line_list_collapsed", lineListCollapsed ? "1" : "0");
  }, [lineListCollapsed]);

  const [lineListWidth, setLineListWidth] = useState(288);
  const [isResizingLineList, setIsResizingLineList] = useState(false);
  const [isResizingStrip, setIsResizingStrip] = useState(false);
  const [stripHeight, setStripHeight] = useState<number>(() => {
    const saved = Number(localStorage.getItem("typolith_strip_height"));
    if (Number.isFinite(saved) && saved >= 128 && saved <= 520) return Math.round(saved);
    return 196;
  });

  const [query, setQuery] = useState("");
  const [searchMode, setSearchMode] = useState<SearchMode>("both");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [historyStack, setHistoryStack] = useState(() => createUndoRedoStack());
  const [hasUnsavedLineDraft, setHasUnsavedLineDraft] = useState(false);
  const lineRevertRef = useRef<(() => UnsavedDraftSnapshot | null) | null>(null);
  const lineRestoreDraftRef = useRef<((snap: UnsavedDraftSnapshot) => void) | null>(null);
  const [revertedUnsavedDraft, setRevertedUnsavedDraft] = useState<{
    pageId: string;
    lineId: string;
    snapshot: UnsavedDraftSnapshot;
  } | null>(null);

  useEffect(() => {
    setRevertedUnsavedDraft(null);
  }, [activePageId, selectedLineId]);

  const [notice, setNotice] = useState<string | null>(null);
  const [noticeAction, setNoticeAction] = useState<{ label: string; onClick: () => void } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [activeModal, setActiveModal] = useState<ModalKind>(null);
  const [bookLexicon, setBookLexicon] = useState<string[]>([]);
  const [pendingDeletePageIds, setPendingDeletePageIds] = useState<string[] | null>(null);
  const [vlmBaseUrl, setVlmBaseUrl] = useState("http://127.0.0.1:8000/v1");
  const [vlmModel, setVlmModel] = useState("Qwen/Qwen3-VL-8B-Instruct");
  const [vlmThreshold, setVlmThreshold] = useState("0.85");
  const [dragActive, setDragActive] = useState(false);

  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const noticeTimerRef = useRef<number | null>(null);
  const undoActionRef = useRef<() => void>(() => {});

  const showNotice = useCallback((msg: string, action?: { label: string; onClick: () => void }) => {
    setError(null);
    setNotice(msg);
    setNoticeAction(action ?? null);
    if (noticeTimerRef.current) window.clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = window.setTimeout(() => {
      setNotice(null);
      setNoticeAction(null);
    }, action ? 6500 : 4200);
  }, []);

  const loadOverview = useCallback(async () => {
    try {
      const [projRes, pagesRes, engRes, healthRes] = await Promise.all([
        fetch(apiUrl("/api/project")),
        fetch(apiUrl("/api/pages")),
        fetch(apiUrl("/api/engines")),
        fetch(apiUrl("/api/health")),
      ]);
      if (!projRes.ok) {
        throw await extractApiError(projRes, lang, "project");
      }
      if (!pagesRes.ok) {
        throw await extractApiError(pagesRes, lang, "project");
      }
      const projData = (await projRes.json()) as ProjectInfo;
      const pagesData = (await pagesRes.json()) as PageSummary[];
      setProject(projData);
      setPages(pagesData);
      const validIds = new Set(pagesData.map((p) => p.id));
      setSelectedPageIds((prev) => prev.filter((id) => validIds.has(id)));
      setActivePageId((prev) => prev ?? (pagesData[0]?.id ?? null));
      if (engRes.ok) {
        const engData = (await engRes.json()) as EnginesInfo;
        setEngines(engData);
        setSelectedModel((prev) => prev || engData.local_models[0] || "");
      }
      if (projData.stats.lines > 0) {
        fetch(apiUrl("/api/project/word-clusters?filter=all&limit=350&max_occurrences=1"))
          .then((r) => (r.ok ? r.json() : null))
          .then((payload: { clusters?: Array<{ word: string }> } | null) => {
            if (payload?.clusters) {
              setBookLexicon(payload.clusters.map((c) => c.word).filter(Boolean));
            }
          })
          .catch(() => {});
      }
      if (healthRes.ok) {
        const healthData = (await healthRes.json()) as { version?: string };
        if (healthData.version) {
          setAppVersion(healthData.version);
        }
      }
    } catch (err) {
      setError(formatUserError(err, lang, "project"));
    }
  }, [lang]);

  const loadActiveBatchJob = useCallback(async () => {
    try {
      const res = await fetch(apiUrl("/api/project/batch-jobs/active"));
      if (!res.ok) return;
      const payload = (await res.json()) as {
        job: BatchJobState | null;
        resumable: BatchResumableSummary | null;
      };
      if (payload.job) {
        setActiveBatchJob(payload.job);
      }
      setResumableBatchJob(payload.resumable ?? null);
    } catch {
      // Ignore background batch probe failure
    }
  }, []);

  useEffect(() => {
    void loadOverview();
    void loadActiveBatchJob();
  }, [loadOverview, loadActiveBatchJob]);

  useEffect(() => {
    if (!activeBatchJob || activeBatchJob.status !== "running") return;
    let cancelled = false;
    const jobId = activeBatchJob.job_id;
    const timer = window.setInterval(async () => {
      try {
        const res = await fetch(apiUrl(`/api/project/batch-jobs/${encodeURIComponent(jobId)}`));
        if (!res.ok || cancelled) return;
        const payload = (await res.json()) as { job: BatchJobState };
        const nextJob = payload.job;
        if (cancelled) return;
        setActiveBatchJob(nextJob);
        const now = Date.now();
        if (
          nextJob.status === "running" &&
          nextJob.done > lastBatchRefreshDoneRef.current &&
          now - lastBatchRefreshAtRef.current >= 2500
        ) {
          lastBatchRefreshDoneRef.current = nextJob.done;
          lastBatchRefreshAtRef.current = now;
          void loadOverview();
        } else if (nextJob.status !== "running") {
          setBatchJobCancelling(false);
          lastBatchRefreshDoneRef.current = nextJob.done;
          lastBatchRefreshAtRef.current = now;
          await loadOverview();
          if (activePageId && nextJob.processed_pages.includes(activePageId) && !hasUnsavedLineDraft) {
            const pageRes = await fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`));
            if (pageRes.ok && !cancelled) {
              const refreshed = (await pageRes.json()) as Page;
              setActivePage(refreshed);
            }
          }
          await loadActiveBatchJob();
        }
      } catch {
        // Ignore transient poll error
      }
    }, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeBatchJob?.job_id, activeBatchJob?.status, activePageId, hasUnsavedLineDraft, loadActiveBatchJob, loadOverview]);

  const handleCancelBatchJob = useCallback(
    async (jobId: string) => {
      setBatchJobCancelling(true);
      try {
        const res = await fetch(
          apiUrl(`/api/project/batch-jobs/${encodeURIComponent(jobId)}/cancel`),
          { method: "POST" }
        );
        if (res.ok) {
          const payload = (await res.json()) as { job: BatchJobState };
          setActiveBatchJob(payload.job);
        }
      } catch (err) {
        setError(formatUserError(err, lang, "recognize"));
      }
    },
    [lang]
  );

  const handleResumeBatchJob = useCallback(
    async (retryFailed = true) => {
      try {
        const res = await fetch(apiUrl("/api/project/batch-jobs/resume"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ retry_failed: retryFailed }),
        });
        if (res.status === 409) {
          await loadActiveBatchJob();
          return;
        }
        if (!res.ok) throw await extractApiError(res, lang, "recognize");
        const payload = (await res.json()) as { job: BatchJobState };
        lastBatchRefreshDoneRef.current = payload.job.done;
        lastBatchRefreshAtRef.current = Date.now();
        setBatchJobCancelling(false);
        setResumableBatchJob(null);
        setActiveBatchJob(payload.job);
      } catch (err) {
        setError(formatUserError(err, lang, "recognize"));
      }
    },
    [lang, loadActiveBatchJob]
  );

  const handleDiscardResumableBatch = useCallback(async () => {
    try {
      const res = await fetch(apiUrl("/api/project/batch-jobs/resumable"), { method: "DELETE" });
      if (res.ok) {
        setResumableBatchJob(null);
      }
    } catch {
      // Ignore discard failure
    }
  }, []);

  useEffect(() => {
    if (!autoUpdateCheck) return;
    const rawTs = localStorage.getItem("typolith_last_update_check_ts");
    const lastTs = rawTs ? Number.parseInt(rawTs, 10) : 0;
    if (Number.isFinite(lastTs) && Date.now() - lastTs < 24 * 60 * 60 * 1000) {
      return;
    }
    let cancelled = false;
    fetch(apiUrl("/api/app/updates"))
      .then((res) => (res.ok ? res.json() : null))
      .then((data: UpdateCheckInfo | null) => {
        if (cancelled || !data) return;
        setUpdateInfo(data);
        localStorage.setItem("typolith_last_update_check_ts", String(Date.now()));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [autoUpdateCheck]);

  useEffect(() => {
    let cancelled = false;
    setCanvasImageView("auto");
    if (!activePageId) {
      setActivePage(null);
      setActiveScanStatus(null);
      return;
    }
    fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`))
      .then((res) => res.json())
      .then((page: Page) => {
        if (cancelled) return;
        setActivePage(page);
        const allLines = page.regions.flatMap((r) => r.lines);
        setSelectedLineId((prev) =>
          allLines.some((l) => l.id === prev) ? prev : (allLines[0]?.id ?? null)
        );
      })
      .catch(() => {
        if (!cancelled) setActivePage(null);
      });
    fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/scan-status`))
      .then((res) => (res.ok ? res.json() : null))
      .then((st: PageScanStatus | null) => {
        if (!cancelled) setActiveScanStatus(st);
      })
      .catch(() => {
        if (!cancelled) setActiveScanStatus(null);
      });
    return () => {
      cancelled = true;
    };
  }, [activePageId]);

  useEffect(() => {
    if (!query.trim()) {
      setSearchHits([]);
      return;
    }
    const timer = window.setTimeout(() => {
      fetch(apiUrl(`/api/search?q=${encodeURIComponent(query)}&mode=${encodeURIComponent(searchMode)}&limit=60`))
        .then((res) => res.json())
        .then((data: { items: SearchHit[] }) => setSearchHits(data.items))
        .catch(() => setSearchHits([]));
    }, 160);
    return () => window.clearTimeout(timer);
  }, [query, searchMode]);

  const pageLines = useMemo<TextLine[]>(
    () => (activePage ? activePage.regions.flatMap((r) => r.lines) : []),
    [activePage]
  );

  const combinedBookLexicon = useMemo<string[]>(() => {
    const out: string[] = [];
    const seen = new Set<string>();
    for (const ln of pageLines) {
      if (!ln.text) continue;
      for (const tok of ln.text.split(/[\s.,;:!?«»„“()\[\]—–]+/)) {
        const clean = tok.trim();
        if (clean.length >= 2 && !seen.has(clean)) {
          seen.add(clean);
          out.push(clean);
        }
      }
    }
    for (const w of bookLexicon) {
      if (!seen.has(w)) {
        seen.add(w);
        out.push(w);
      }
    }
    return out;
  }, [pageLines, bookLexicon]);

  const selectedLine = useMemo(
    () => pageLines.find((l) => l.id === selectedLineId) ?? null,
    [pageLines, selectedLineId]
  );

  const activePageIndex = useMemo(
    () => pages.findIndex((p) => p.id === activePageId),
    [pages, activePageId]
  );

  const selectedLineIndex = useMemo(
    () => pageLines.findIndex((l) => l.id === selectedLineId),
    [pageLines, selectedLineId]
  );

  const pageVerifiedCount = useMemo(
    () => pageLines.filter((l) => l.status === "verified").length,
    [pageLines]
  );

  const pageFlaggedCount = useMemo(
    () => pageLines.filter((l) => l.status === "low_conf" || l.status === "disagree").length,
    [pageLines]
  );

  const verifiablePageCount = useMemo(
    () => pageLines.filter((l) => l.status === "ok" && l.text.trim().length > 0).length,
    [pageLines]
  );

  const handlePrevPage = useCallback(() => {
    if (activePageIndex > 0) {
      setActivePageId(pages[activePageIndex - 1].id);
    }
  }, [activePageIndex, pages]);

  const handleNextPage = useCallback(() => {
    if (activePageIndex >= 0 && activePageIndex < pages.length - 1) {
      setActivePageId(pages[activePageIndex + 1].id);
    }
  }, [activePageIndex, pages]);

  const handlePrevLine = useCallback(() => {
    if (selectedLineIndex > 0) {
      setSelectedLineId(pageLines[selectedLineIndex - 1].id);
    }
  }, [selectedLineIndex, pageLines]);

  const handleNextLine = useCallback(() => {
    if (selectedLineIndex >= 0 && selectedLineIndex < pageLines.length - 1) {
      setSelectedLineId(pageLines[selectedLineIndex + 1].id);
    }
  }, [selectedLineIndex, pageLines]);

  const handleNextFlagged = useCallback(async () => {
    const params = new URLSearchParams();
    if (activePageId) params.set("after_page_id", activePageId);
    if (selectedLineId) params.set("after_line_id", selectedLineId);
    params.set("sort", flaggedSort);
    const res = await fetch(apiUrl(`/api/next-flagged?${params.toString()}`));
    if (!res.ok) return;
    const data = (await res.json()) as { item: SearchHit | null };
    if (data.item) {
      setActivePageId(data.item.page_id);
      setSelectedLineId(data.item.line_id);
    }
  }, [activePageId, selectedLineId, flaggedSort]);

  const applyLineUpdate = useCallback(
    async (
      pageId: string,
      lineId: string,
      text: string,
      status: LineStatus,
      styles?: ColorSpan[],
      preserveSelection = false,
      reviewSpans?: ReviewSpan[]
    ) => {
      const payload: {
        text: string;
        status: LineStatus;
        styles?: ColorSpan[];
        review_spans?: ReviewSpan[];
      } = {
        text,
        status,
      };
      if (styles !== undefined) payload.styles = styles;
      if (reviewSpans !== undefined) payload.review_spans = reviewSpans;
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(pageId)}/lines/${encodeURIComponent(lineId)}`),
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      if (!res.ok) {
        throw await extractApiError(res, lang, "saveLine");
      }
      await loadOverview();
      const updatedPage = (await fetch(apiUrl(`/api/pages/${encodeURIComponent(pageId)}`)).then(
        (r) => r.json()
      )) as Page;
      if (preserveSelection) {
        setActivePage((curr) => (curr && curr.id === pageId ? updatedPage : curr));
      } else {
        setActivePage(updatedPage);
        setActivePageId(pageId);
        setSelectedLineId(lineId);
      }
    },
    [loadOverview]
  );

  const handleSaveLine = useCallback(
    async (
      lineId: string,
      text: string,
      status: LineStatus,
      styles?: ColorSpan[],
      preserveSelection = false,
      overridePageId?: string,
      reviewSpans?: ReviewSpan[]
    ) => {
      const targetPageId = overridePageId ?? activePage?.id;
      if (!targetPageId) return;
      const isSameActivePage = targetPageId === activePage?.id;
      const existing = isSameActivePage ? pageLines.find((l) => l.id === lineId) : undefined;
      if (isSameActivePage) setRevertedUnsavedDraft(null);
      await applyLineUpdate(
        targetPageId,
        lineId,
        text,
        status,
        styles,
        preserveSelection,
        reviewSpans
      );
      if (existing) {
        setHistoryStack((prev) =>
          pushCommand(prev, {
            kind: "line",
            pageId: targetPageId,
            lineId,
            prevText: existing.text,
            prevStatus: existing.status,
            prevStyles: structuredClone(existing.styles),
            nextText: text,
            nextStatus: status,
            nextStyles: structuredClone(styles ?? existing.styles),
          })
        );
      }
    },
    [activePage?.id, pageLines, applyLineUpdate]
  );

  const handleRevertLexicalEdit = useCallback(
    async (lineId: string, editIndex?: number) => {
      if (!activePageId) return;
      try {
        const res = await fetch(
          apiUrl(
            `/api/pages/${encodeURIComponent(activePageId)}/lines/${encodeURIComponent(
              lineId
            )}/revert-lexical-edit`
          ),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(editIndex === undefined ? {} : { edit_index: editIndex }),
          }
        );
        if (!res.ok) {
          throw await extractApiError(res, lang, "saveLine");
        }
        await loadOverview();
        const pageRes = await fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`));
        if (pageRes.ok) {
          const updatedPage = (await pageRes.json()) as Page;
          setActivePage(updatedPage);
        }
        setSelectedLineId(lineId);
      } catch (err) {
        setError(formatUserError(err, lang, "saveLine"));
      }
    },
    [activePageId, lang, loadOverview]
  );

  const handleResolveReviewWordAcrossBook = useCallback(
    async (targetWord: string, replacement: string | null) => {
      if (!targetWord.trim()) return;
      try {
        const res = await fetch(apiUrl("/api/project/review-spans/resolve-book"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_word: targetWord,
            replacement,
          }),
        });
        if (!res.ok) {
          throw await extractApiError(res, lang, "saveLine");
        }
        const data = (await res.json()) as {
          spans_resolved: number;
          pages_updated: number;
        };
        await loadOverview();
        if (activePageId) {
          const pageRes = await fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`));
          if (pageRes.ok) {
            const updatedPage = (await pageRes.json()) as Page;
            setActivePage(updatedPage);
          }
        }
        showNotice(
          `${t.reviewBookResolvedNotice}: ${data.spans_resolved} (${data.pages_updated} ${t.pagesCount})`
        );
      } catch (err) {
        setError(formatUserError(err, lang, "saveLine"));
      }
    },
    [activePageId, lang, loadOverview, showNotice, t.pagesCount, t.reviewBookResolvedNotice]
  );

  const handleConfirmAndAdvance = useCallback(
    async (lineId: string, text: string, styles?: ColorSpan[]) => {
      if (!activePageId) return;
      await handleSaveLine(lineId, text, "verified", styles);

      const params = new URLSearchParams();
      params.set("after_page_id", activePageId);
      params.set("after_line_id", lineId);
      params.set("sort", flaggedSort);
      const res = await fetch(apiUrl(`/api/next-flagged?${params.toString()}`));
      if (res.ok) {
        const data = (await res.json()) as { item: SearchHit | null };
        if (data.item) {
          setActivePageId(data.item.page_id);
          setSelectedLineId(data.item.line_id);
          return;
        }
      }

      const idx = pageLines.findIndex((l) => l.id === lineId);
      const orderedAfter = idx >= 0 ? [...pageLines.slice(idx + 1), ...pageLines.slice(0, idx)] : pageLines;
      const nextUnverified = orderedAfter.find((l) => l.id !== lineId && l.status !== "verified");
      if (nextUnverified) {
        setSelectedLineId(nextUnverified.id);
      } else {
        if (idx >= 0 && idx < pageLines.length - 1) {
          setSelectedLineId(pageLines[idx + 1].id);
        }
        showNotice(t.pageVerifiedNotice);
      }
    },
    [activePageId, flaggedSort, handleSaveLine, pageLines, showNotice, t.pageVerifiedNotice]
  );

  const handleUndo = useCallback(async () => {
    if (hasUnsavedLineDraft && lineRevertRef.current && activePageId && selectedLineId) {
      const snap = lineRevertRef.current();
      if (snap) {
        setRevertedUnsavedDraft({
          pageId: activePageId,
          lineId: selectedLineId,
          snapshot: snap,
        });
      }
      showNotice(`↩ ${selectedLineId}`.trim());
      return;
    }
    const { command, stack } = popUndo(historyStack);
    if (!command) return;
    setHistoryStack(stack);
    if (command.kind === "line") {
      await applyLineUpdate(
        command.pageId,
        command.lineId,
        command.prevText,
        command.prevStatus,
        command.prevStyles
      );
      showNotice(`↩ ${command.lineId}`);
    } else {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(command.pageId)}/snapshot`),
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            regions: command.prevRegions,
            status: command.prevPageStatus,
          }),
        }
      );
      if (res.ok) {
        const data = (await res.json()) as { page: Page };
        setActivePage(data.page);
        setActivePageId(command.pageId);
        if (command.focusLineId) setSelectedLineId(command.focusLineId);
        setImageVersion((v) => v + 1);
        await loadOverview();
        showNotice(`↩ ${command.label}`);
      }
    }
  }, [
    hasUnsavedLineDraft,
    activePageId,
    selectedLineId,
    historyStack,
    applyLineUpdate,
    loadOverview,
    showNotice,
  ]);

  const handleRedo = useCallback(async () => {
    if (
      revertedUnsavedDraft &&
      revertedUnsavedDraft.pageId === activePageId &&
      revertedUnsavedDraft.lineId === selectedLineId &&
      lineRestoreDraftRef.current
    ) {
      lineRestoreDraftRef.current(revertedUnsavedDraft.snapshot);
      setRevertedUnsavedDraft(null);
      showNotice(`↪ ${selectedLineId}`.trim());
      return;
    }
    const { command, stack } = popRedo(historyStack);
    if (!command) return;
    setHistoryStack(stack);
    if (command.kind === "line") {
      await applyLineUpdate(
        command.pageId,
        command.lineId,
        command.nextText,
        command.nextStatus,
        command.nextStyles
      );
      showNotice(`↪ ${command.lineId}`);
    } else {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(command.pageId)}/snapshot`),
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            regions: command.nextRegions,
            status: command.nextPageStatus,
          }),
        }
      );
      if (res.ok) {
        const data = (await res.json()) as { page: Page };
        setActivePage(data.page);
        setActivePageId(command.pageId);
        if (command.focusLineId) setSelectedLineId(command.focusLineId);
        setImageVersion((v) => v + 1);
        await loadOverview();
        showNotice(`↪ ${command.label}`);
      }
    }
  }, [
    revertedUnsavedDraft,
    activePageId,
    selectedLineId,
    historyStack,
    applyLineUpdate,
    loadOverview,
    showNotice,
  ]);

  useEffect(() => {
    undoActionRef.current = () => void handleUndo();
  }, [handleUndo]);

  const handleToggleSelectPage = useCallback(
    (pageId: string, shiftKey: boolean, visibleOrder: string[]) => {
      setSelectedPageIds((prev) => {
        const next = new Set(prev);
        if (shiftKey && lastCheckedPageRef.current && lastCheckedPageRef.current !== pageId) {
          const i1 = visibleOrder.indexOf(lastCheckedPageRef.current);
          const i2 = visibleOrder.indexOf(pageId);
          if (i1 >= 0 && i2 >= 0) {
            const [lo, hi] = i1 <= i2 ? [i1, i2] : [i2, i1];
            const shouldSelect = !prev.includes(pageId);
            for (let i = lo; i <= hi; i += 1) {
              if (shouldSelect) next.add(visibleOrder[i]);
              else next.delete(visibleOrder[i]);
            }
            lastCheckedPageRef.current = pageId;
            return Array.from(next);
          }
        }
        if (next.has(pageId)) next.delete(pageId);
        else next.add(pageId);
        lastCheckedPageRef.current = pageId;
        return Array.from(next);
      });
    },
    []
  );

  const handleCancelActivity = useCallback(() => {
    cancelRunRef.current = true;
    setStopping(true);
    setActivity((prev) =>
      prev ? { ...prev, detail: t.activityStopping } : prev
    );
  }, [t.activityStopping]);

  const runSegmentPages = useCallback(
    async (targetPageIds: string[]) => {
      if (targetPageIds.length === 0) return;
      const isSingle = targetPageIds.length === 1;
      const est = estimateSegmentSeconds(targetPageIds.length, layoutBackend, engines);
      const startedAt = Date.now();
      cancelRunRef.current = false;
      setStopping(false);
      setBusyAction("segment");
      setError(null);

      let processed = 0;
      let skipped = 0;
      let totalLines = 0;
      let usedEngine = String(layoutBackend);
      let stoppedEarly = false;

      try {
        for (let i = 0; i < targetPageIds.length; i += 1) {
          if (cancelRunRef.current) {
            stoppedEarly = true;
            break;
          }
          const pid = targetPageIds[i];
          setActivity({
            kind: "segment",
            label: isSingle
              ? `${t.activitySegmenting}: ${pid}`
              : `${t.activitySegmenting} (${t.activityPageOf} ${i + 1} ${t.activityOf} ${targetPageIds.length})`,
            detail: isSingle ? undefined : pid,
            current: i + 1,
            total: targetPageIds.length,
            startedAt,
            estimatedTotalMs: est.seconds * 1000,
            completedUnits: i,
            totalUnits: targetPageIds.length,
            cancellable: !isSingle,
          });

          const t0 = performance.now();
          const res = await fetch(
            apiUrl(`/api/pages/${encodeURIComponent(pid)}/segment`),
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                backend: layoutBackend,
                device: computeDevice,
                layout_model_path: selectedLayoutModel || null,
              }),
            }
          );
          if (!res.ok) {
            if (!isSingle && res.status === 409) {
              skipped += 1;
              continue;
            }
            throw await extractApiError(res, lang, "segment");
          }
          const elapsedMs = performance.now() - t0;
          recordSegmentSample(layoutBackend, elapsedMs);

          const data = (await res.json()) as SegmentResponse;
          if (data.runtime) setLastRuntime(data.runtime);
          usedEngine = data.engine;
          processed += 1;
          const pageLinesList = data.page.regions.flatMap((r) => r.lines);
          totalLines += pageLinesList.length;

          if (pid === activePageId) {
            setActivePage(data.page);
            setSelectedLineId(pageLinesList[0]?.id ?? null);
          }
        }

        await loadOverview();
        if (stoppedEarly) {
          showNotice(`${t.activityStoppedNotice} (${processed}/${targetPageIds.length})`);
        } else if (isSingle) {
          showNotice(`${usedEngine}: ${totalLines} ${t.linesCount}`);
        } else {
          const skipTxt = skipped > 0 ? ` · skipped: ${skipped}` : "";
          showNotice(`${usedEngine}: ${processed} ${t.pagesCount}, ${totalLines} ${t.linesCount}${skipTxt}`);
        }
      } catch (err) {
        await loadOverview();
        setError(formatUserError(err, lang, "segment"));
      } finally {
        setBusyAction(null);
        setActivity(null);
        setStopping(false);
        cancelRunRef.current = false;
      }
    },
    [layoutBackend, selectedLayoutModel, computeDevice, engines, activePageId, loadOverview, showNotice, t, lang]
  );

  const handleSegmentCurrent = useCallback(async () => {
    if (!activePageId) return;
    await runSegmentPages([activePageId]);
  }, [activePageId, runSegmentPages]);

  const handleSegmentSelected = useCallback(async () => {
    if (selectedPageIds.length === 0) return;
    const orderSet = new Set(selectedPageIds);
    const ordered = pages.map((p) => p.id).filter((id) => orderSet.has(id));
    await runSegmentPages(ordered.length > 0 ? ordered : selectedPageIds);
  }, [selectedPageIds, pages, runSegmentPages]);

  const handleSegmentAll = useCallback(async () => {
    const allIds = pages.map((p) => p.id);
    if (allIds.length === 0) return;
    await runSegmentPages(allIds);
  }, [pages, runSegmentPages]);

  const runRecognizePages = useCallback(
    async (targetPageIds: string[]) => {
      if (!selectedModel || targetPageIds.length === 0) return;
      const isSingle = targetPageIds.length === 1;
      const pageMap = new Map(pages.map((p) => [p.id, p]));
      const targetSummaries = targetPageIds
        .map((id) => pageMap.get(id))
        .filter((p): p is PageSummary => Boolean(p));

      const eligibleSummaries = isSingle
        ? targetSummaries
        : targetSummaries.filter((p) => p.line_count > 0);
      const skippedUnsegmented = isSingle ? 0 : targetSummaries.length - eligibleSummaries.length;

      if (!isSingle && eligibleSummaries.length === 0) {
        setError(t.noLinesSegmented);
        return;
      }

      const dualActive =
        dualModelEnabled && Boolean(secondaryModel) && secondaryModel !== selectedModel;
      const baseEst = estimateOcrSeconds(eligibleSummaries, selectedModel, engines, powerMode);
      const secEst = dualActive
        ? estimateOcrSeconds(eligibleSummaries, secondaryModel, engines, powerMode)
        : null;
      const estSeconds = baseEst.seconds + (secEst ? secEst.seconds : 0);
      const totalUnits = Math.max(1, baseEst.totalLines || eligibleSummaries.length);
      const startedAt = Date.now();
      cancelRunRef.current = false;
      setStopping(false);
      setBusyAction("ocr");
      setError(null);

      let processed = 0;
      let doneLines = 0;
      let stylesApplied = 0;
      let usedEngine = "onnx";
      let stoppedEarly = false;
      let arbSeen = false;
      const arbTotals = { agreed: 0, disagreed: 0, auto_verified: 0 };
      const routedTotals: Record<string, number> = {};
      let routingEnabled = false;

      try {
        for (let i = 0; i < eligibleSummaries.length; i += 1) {
          if (cancelRunRef.current) {
            stoppedEarly = true;
            break;
          }
          const summary = eligibleSummaries[i];
          const pid = summary.id;
          const expectedLines = summary.line_count;

          setActivity({
            kind: "ocr",
            label: isSingle
              ? `${t.activityRecognizing}: ${pid}`
              : `${t.activityRecognizing} (${t.activityPageOf} ${i + 1} ${t.activityOf} ${eligibleSummaries.length})`,
            detail: expectedLines > 0 ? `${pid} · ${expectedLines} ${t.linesCount}` : pid,
            current: i + 1,
            total: eligibleSummaries.length,
            startedAt,
            estimatedTotalMs: estSeconds * 1000,
            completedUnits: doneLines,
            totalUnits,
            cancellable: !isSingle,
          });

          const t0 = performance.now();
          const reqBody: Record<string, unknown> = {
            model_path: selectedModel,
            backend: "auto",
            device: computeDevice,
            power_mode: powerMode,
            recognition_mode: recognitionMode,
            restore_scan: restoreScan,
            review_strictness: reviewStrictness,
            rubric_preprocess: rubricPreprocess,
            detect_styles: true,
            use_book_grammar: true,
          };
          if (dualActive) {
            reqBody.secondary_model_path = secondaryModel;
            reqBody.auto_verify_agree = autoVerifyAgree;
          } else if (autoRouteScripts) {
            reqBody.auto_route_scripts = true;
          }
          const res = await fetch(
            apiUrl(`/api/pages/${encodeURIComponent(pid)}/recognize`),
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(reqBody),
            }
          );
          if (!res.ok) {
            throw await extractApiError(res, lang, "recognize");
          }
          const elapsedMs = performance.now() - t0;
          const data = (await res.json()) as RecognizeResponse;
          if (data.runtime) setLastRuntime(data.runtime);
          usedEngine = data.engine;
          const actualLines = data.page.regions.flatMap((r) => r.lines).length;
          if (!dualActive) {
            recordOcrSample(selectedModel, actualLines || expectedLines, elapsedMs, powerMode);
          }
          if (data.arbitration) {
            arbSeen = true;
            arbTotals.agreed += data.arbitration.agreed;
            arbTotals.disagreed += data.arbitration.disagreed;
            arbTotals.auto_verified += data.arbitration.auto_verified;
          }
          if (data.routing?.enabled) {
            routingEnabled = true;
            for (const [sc, cnt] of Object.entries(data.routing.routed_by_script ?? {})) {
              routedTotals[sc] = (routedTotals[sc] ?? 0) + cnt;
            }
          }

          processed += 1;
          doneLines += actualLines;
          stylesApplied += data.styles_applied ?? 0;

          if (pid === activePageId) {
            setActivePage(data.page);
          }
        }

        await loadOverview();
        const arbNote =
          dualActive && arbSeen
            ? ` · ${arbTotals.agreed} ${t.arbNoticeAgreed}, ${arbTotals.disagreed} ${t.arbNoticeDisagreed}${
                arbTotals.auto_verified > 0
                  ? `, ${arbTotals.auto_verified} ${t.arbNoticeAutoVerified}`
                  : ""
              }`
            : "";
        const routeEntries = Object.entries(routedTotals).filter(([, cnt]) => cnt > 0);
        const routeNote =
          routingEnabled && routeEntries.length > 0
            ? ` · ${t.autoRouteShort}: ${routeEntries.map(([sc, cnt]) => `${sc}: ${cnt}`).join(", ")}`
            : "";
        const styleNote =
          stylesApplied > 0 ? ` · ${stylesApplied} ${t.stylesAppliedShort}` : "";
        if (stoppedEarly) {
          showNotice(`${t.activityStoppedNotice} (${processed}/${eligibleSummaries.length})${arbNote}${routeNote}${styleNote}`);
        } else if (isSingle) {
          showNotice(`${usedEngine}: ${doneLines} ${t.linesCount}${arbNote}${routeNote}${styleNote}`);
        } else {
          const skipMsg =
            skippedUnsegmented > 0 ? ` (${t.skippedUnsegmentedNote} ${skippedUnsegmented})` : "";
          showNotice(`${usedEngine}: ${processed} ${t.pagesCount}, ${doneLines} ${t.linesCount}${arbNote}${routeNote}${styleNote}${skipMsg}`);
        }
      } catch (err) {
        await loadOverview();
        setError(formatUserError(err, lang, "recognize"));
      } finally {
        setBusyAction(null);
        setActivity(null);
        setStopping(false);
        cancelRunRef.current = false;
      }
    },
    [
      selectedModel,
      computeDevice,
      dualModelEnabled,
      secondaryModel,
      autoVerifyAgree,
      powerMode,
      recognitionMode,
      restoreScan,
      reviewStrictness,
      rubricPreprocess,
      pages,
      engines,
      activePageId,
      loadOverview,
      showNotice,
      t,
      lang,
    ]
  );

  const handleRecognizeCurrent = useCallback(async () => {
    if (!activePageId || !selectedModel) return;
    await runRecognizePages([activePageId]);
  }, [activePageId, selectedModel, runRecognizePages]);

  const handleRecognizeSelected = useCallback(async () => {
    if (!selectedModel || selectedPageIds.length === 0) return;
    const orderSet = new Set(selectedPageIds);
    const ordered = pages.map((p) => p.id).filter((id) => orderSet.has(id));
    await runRecognizePages(ordered.length > 0 ? ordered : selectedPageIds);
  }, [selectedModel, selectedPageIds, pages, runRecognizePages]);

  const handleRecognizeAll = useCallback(async () => {
    if (!selectedModel) return;
    const allIds = pages.map((p) => p.id);
    if (allIds.length === 0) return;
    await runRecognizePages(allIds);
  }, [selectedModel, pages, runRecognizePages]);

  const resolveScopePageIds = useCallback(
    (scope: ScanScope): string[] => {
      if (scope === "current") return activePageId ? [activePageId] : [];
      if (scope === "selected") {
        const orderSet = new Set(selectedPageIds);
        const ordered = pages.map((p) => p.id).filter((id) => orderSet.has(id));
        return ordered.length > 0 ? ordered : selectedPageIds;
      }
      return pages.map((p) => p.id);
    },
    [activePageId, selectedPageIds, pages]
  );

  const handleEnhancePages = useCallback(
    async (scope: ScanScope, mode: ScanEnhanceMode) => {
      const targetIds = resolveScopePageIds(scope);
      if (targetIds.length === 0) return;
      const isSingle = targetIds.length === 1;
      const startedAt = Date.now();
      cancelRunRef.current = false;
      setStopping(false);
      setBusyAction("enhance");
      setError(null);

      let processed = 0;
      let enhancedCount = 0;
      let stoppedEarly = false;

      try {
        for (let i = 0; i < targetIds.length; i += 1) {
          if (cancelRunRef.current) {
            stoppedEarly = true;
            break;
          }
          const pid = targetIds[i];
          setActivity({
            kind: "enhance",
            label:
              mode === "off"
                ? isSingle
                  ? `${t.activityReverting}: ${pid}`
                  : `${t.activityReverting} (${t.activityPageOf} ${i + 1} ${t.activityOf} ${targetIds.length})`
                : isSingle
                  ? `${t.activityEnhancing}: ${pid}`
                  : `${t.activityEnhancing} (${t.activityPageOf} ${i + 1} ${t.activityOf} ${targetIds.length})`,
            detail: isSingle ? undefined : pid,
            current: i + 1,
            total: targetIds.length,
            startedAt,
            estimatedTotalMs: null,
            completedUnits: i,
            totalUnits: targetIds.length,
            cancellable: !isSingle,
          });

          const res = await fetch(
            apiUrl(`/api/pages/${encodeURIComponent(pid)}/enhance`),
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ mode, power_mode: powerMode }),
            }
          );
          if (!res.ok) {
            throw await extractApiError(res, lang, "recognize");
          }
          const statusData = (await res.json()) as PageScanStatus;
          processed += 1;
          if (statusData.enhanced) enhancedCount += 1;
          if (pid === activePageId) {
            setActiveScanStatus(statusData);
            setCanvasImageView(mode === "off" || !statusData.enhanced ? "auto" : "enhanced");
          }
        }

        setImageVersion((v) => v + 1);
        await loadOverview();
        if (stoppedEarly) {
          showNotice(`${t.activityStoppedNotice} (${processed}/${targetIds.length})`);
        } else if (mode === "auto") {
          showNotice(
            isSingle
              ? enhancedCount > 0
                ? t.scanEnhancedNotice
                : t.scanAutoNoopNotice
              : `${t.scanAutoSummaryNotice}: ${enhancedCount}/${processed} ${t.pagesCount}`
          );
        } else {
          const baseMsg = mode === "off" ? t.scanRevertedNotice : t.scanEnhancedNotice;
          showNotice(isSingle ? baseMsg : `${baseMsg}: ${processed} ${t.pagesCount}`);
        }
      } catch (err) {
        await loadOverview();
        setError(formatUserError(err, lang, "recognize"));
      } finally {
        setBusyAction(null);
        setActivity(null);
        setStopping(false);
        cancelRunRef.current = false;
      }
    },
    [resolveScopePageIds, powerMode, activePageId, loadOverview, showNotice, t, lang]
  );

  const handleRectifyCurrentPage = useCallback(async () => {
    if (!activePageId) return;
    setBusyAction("enhance");
    setActivity({
      kind: "enhance",
      label: `${t.scanRectifyAutoBtn}: ${activePageId}`,
      current: 1,
      total: 1,
      startedAt: Date.now(),
      estimatedTotalMs: null,
      completedUnits: 0,
      totalUnits: 1,
    });
    setError(null);
    try {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/geometry/apply`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: "auto" }),
        }
      );
      if (!res.ok) {
        throw await extractApiError(res, lang, "structure");
      }
      const data = (await res.json()) as PageGeometryApplyResponse;
      if (data.page) {
        setActivePage(data.page);
      }
      setImageVersion((v) => v + 1);
      await loadOverview();
      const scanRes = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/scan-status`)
      );
      if (scanRes.ok) {
        setActiveScanStatus((await scanRes.json()) as PageScanStatus);
      }
      showNotice(data.applied ? t.scanRectifiedNotice : t.scanGeometryCleanNotice);
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setBusyAction(null);
      setActivity(null);
    }
  }, [activePageId, loadOverview, showNotice, t, lang]);

  const handleDetectStylesScope = useCallback(
    async (scope: ScanScope) => {
      const targetIds = resolveScopePageIds(scope);
      if (targetIds.length === 0) return;
      const pageMap = new Map(pages.map((p) => [p.id, p]));
      const eligibleIds = targetIds.filter((id) => {
        if (id === activePageId) return pageLines.length > 0;
        const summary = pageMap.get(id);
        return Boolean(summary && summary.line_count > 0);
      });
      if (eligibleIds.length === 0) {
        setError(t.noLinesSegmented);
        return;
      }

      const isSingle = eligibleIds.length === 1;
      const startedAt = Date.now();
      cancelRunRef.current = false;
      setStopping(false);
      setBusyAction("styles");
      setError(null);

      let processed = 0;
      let totalApplied = 0;
      let activeUpdated = false;
      let stoppedEarly = false;

      try {
        for (let i = 0; i < eligibleIds.length; i += 1) {
          if (cancelRunRef.current) {
            stoppedEarly = true;
            break;
          }
          const pid = eligibleIds[i];
          setActivity({
            kind: "styles",
            label: isSingle
              ? `${t.activityDetectingStyles}: ${pid}`
              : `${t.activityDetectingStyles} (${t.activityPageOf} ${i + 1} ${t.activityOf} ${eligibleIds.length})`,
            detail: isSingle ? undefined : pid,
            current: i + 1,
            total: eligibleIds.length,
            startedAt,
            estimatedTotalMs: null,
            completedUnits: i,
            totalUnits: eligibleIds.length,
            cancellable: !isSingle,
          });

          const res = await fetch(
            apiUrl(`/api/pages/${encodeURIComponent(pid)}/detect-styles`),
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                apply: true,
                analyze_visual: true,
                use_book_grammar: true,
              }),
            }
          );
          if (!res.ok) {
            throw await extractApiError(res, lang, "recognize");
          }
          const data = (await res.json()) as { applied?: number };
          totalApplied += data.applied ?? 0;
          processed += 1;
          if (pid === activePageId) activeUpdated = true;
        }

        if (activeUpdated && activePageId) {
          const refreshed = (await fetch(
            apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
          ).then((r) => r.json())) as Page;
          setActivePage(refreshed);
        }
        await loadOverview();
        if (stoppedEarly) {
          showNotice(`${t.activityStoppedNotice} (${processed}/${eligibleIds.length})`);
        } else {
          showNotice(`${t.stylesDetectedNotice}: ${totalApplied}`);
        }
      } catch (err) {
        await loadOverview();
        setError(formatUserError(err, lang, "recognize"));
      } finally {
        setBusyAction(null);
        setActivity(null);
        setStopping(false);
        cancelRunRef.current = false;
      }
    },
    [resolveScopePageIds, pages, activePageId, pageLines.length, loadOverview, showNotice, t, lang]
  );

  const handleFullProcessCurrent = useCallback(async () => {
    if (!activePageId || !selectedModel) return;
    const pid = activePageId;
    const segEst = estimateSegmentSeconds(1, layoutBackend, engines);
    const startedAt = Date.now();
    cancelRunRef.current = false;
    setStopping(false);
    setBusyAction("ocr");
    setError(null);

    try {
      setActivity({
        kind: "segment",
        label: `${t.activityProcessingPage}: ${pid}`,
        detail: t.segmentBtn,
        current: 1,
        total: 2,
        startedAt,
        estimatedTotalMs: segEst.seconds * 1000,
        completedUnits: 0,
        totalUnits: 2,
        cancellable: false,
      });

      const segT0 = performance.now();
      const segRes = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(pid)}/segment`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            backend: layoutBackend,
            device: computeDevice,
            layout_model_path: selectedLayoutModel || null,
          }),
        }
      );
      if (!segRes.ok) {
        throw await extractApiError(segRes, lang, "segment");
      }
      recordSegmentSample(layoutBackend, performance.now() - segT0);
      const segData = (await segRes.json()) as SegmentResponse;
      if (segData.runtime) setLastRuntime(segData.runtime);
      const segLines = segData.page.regions.flatMap((r) => r.lines);
      setActivePage(segData.page);
      setSelectedLineId(segLines[0]?.id ?? null);

      if (segLines.length === 0) {
        await loadOverview();
        showNotice(`${segData.engine}: 0 ${t.linesCount}`);
        return;
      }

      const dualActive =
        dualModelEnabled && Boolean(secondaryModel) && secondaryModel !== selectedModel;
      const pageForEst: PageSummary = {
        id: pid,
        page_index: segData.page.index,
        image_filename: segData.page.image_filename,
        width: segData.page.width,
        height: segData.page.height,
        status: segData.page.status,
        line_count: segLines.length,
        flagged_count: 0,
        verified_count: 0,
      };
      const ocrEst = estimateOcrSeconds([pageForEst], selectedModel, engines, powerMode);
      setActivity({
        kind: "ocr",
        label: `${t.activityProcessingPage}: ${pid}`,
        detail: `${t.recognizeBtn} · ${segLines.length} ${t.linesCount}`,
        current: 2,
        total: 2,
        startedAt,
        estimatedTotalMs: Math.max(1000, performance.now() - segT0 + ocrEst.seconds * 1000),
        completedUnits: 1,
        totalUnits: 2,
        cancellable: false,
      });

      const reqBody: Record<string, unknown> = {
        model_path: selectedModel,
        backend: "auto",
        device: computeDevice,
        power_mode: powerMode,
        recognition_mode: recognitionMode,
        restore_scan: restoreScan,
        review_strictness: reviewStrictness,
        rubric_preprocess: rubricPreprocess,
        detect_styles: true,
        use_book_grammar: true,
      };
      if (dualActive) {
        reqBody.secondary_model_path = secondaryModel;
        reqBody.auto_verify_agree = autoVerifyAgree;
      }

      const ocrT0 = performance.now();
      const ocrRes = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(pid)}/recognize`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(reqBody),
        }
      );
      if (!ocrRes.ok) {
        throw await extractApiError(ocrRes, lang, "recognize");
      }
      const ocrData = (await ocrRes.json()) as RecognizeResponse;
      if (ocrData.runtime) setLastRuntime(ocrData.runtime);
      if (!dualActive) {
        recordOcrSample(selectedModel, segLines.length, performance.now() - ocrT0, powerMode);
      }
      setActivePage(ocrData.page);
      await loadOverview();
      const styleNote =
        ocrData.styles_applied && ocrData.styles_applied > 0
          ? ` · ${ocrData.styles_applied} ${t.stylesAppliedShort}`
          : "";
      showNotice(`${ocrData.engine}: ${segLines.length} ${t.linesCount}${styleNote}`);
    } catch (err) {
      await loadOverview();
      setError(formatUserError(err, lang, "recognize"));
    } finally {
      setBusyAction(null);
      setActivity(null);
      setStopping(false);
      cancelRunRef.current = false;
    }
  }, [
    activePageId,
    selectedModel,
    layoutBackend,
    selectedLayoutModel,
    computeDevice,
    engines,
    dualModelEnabled,
    secondaryModel,
    autoVerifyAgree,
    powerMode,
    recognitionMode,
    restoreScan,
    reviewStrictness,
    rubricPreprocess,
    loadOverview,
    showNotice,
    t,
    lang,
  ]);

  const handleVerifyPage = useCallback(
    async (forceAll: boolean) => {
      if (!activePageId) return;
      setBusyAction("verify");
      setActivity({
        kind: "verify",
        label: `${t.activityVerifying}: ${activePageId}`,
        current: 1,
        total: 1,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: 0,
      });
      setError(null);
      try {
        const thresh = Number.parseFloat(vlmThreshold);
        const res = await fetch(
          apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/verify`),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              base_url: vlmBaseUrl,
              model: vlmModel,
              conf_threshold: Number.isFinite(thresh) ? thresh : 0.85,
              force_all: forceAll,
            }),
          }
        );
        if (!res.ok) {
          throw await extractApiError(res, lang, "vlm");
        }
        const data = (await res.json()) as VerifyResponse;
        setActivePage(data.page);
        await loadOverview();
        showNotice(
          `VLM: routed ${data.report.routed}, agreed ${data.report.agreed}, disagree ${data.report.disagree}`
        );
      } catch (err) {
        setError(formatUserError(err, lang, "vlm"));
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [activePageId, vlmBaseUrl, vlmModel, vlmThreshold, engines?.export_plugins, loadOverview, showNotice, t.activityVerifying, lang]
  );

  const handleVerifyHardSpans = useCallback(
    async (opts: { maxFraction: number; maxItems: number; applyChanges: boolean }) => {
      setBusyAction("verify");
      setActivity({
        kind: "verify",
        label: t.vlmRunHardSpans,
        current: 1,
        total: 1,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: 0,
      });
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/vlm/verify-hard-spans"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            base_url: vlmBaseUrl,
            model: vlmModel,
            max_fraction: opts.maxFraction,
            max_items: opts.maxItems,
            apply_changes: opts.applyChanges,
          }),
        });
        if (!res.ok) {
          throw await extractApiError(res, lang, "vlm");
        }
        const data = (await res.json()) as VerifyHardSpansResponse;
        await loadOverview();
        if (activePageId && data.updated_page_ids.includes(activePageId)) {
          const refreshed = (await fetch(
            apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
          ).then((r) => r.json())) as Page;
          setActivePage(refreshed);
        }
        showNotice(
          `${t.vlmHardSpansDone}: ${data.routed} (${data.sheets_sent}) — ok ${data.confirmed}, fix ${data.replaced}, hint ${data.suggested}`
        );
      } catch (err) {
        setError(formatUserError(err, lang, "vlm"));
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [activePageId, vlmBaseUrl, vlmModel, loadOverview, showNotice, t.vlmHardSpansDone, t.vlmRunHardSpans, lang]
  );

  const handleExportDownload = useCallback(
    async (
      fmt: ExportFormat,
      dpi = 300,
      onlyVerified = true,
      pageIds: string[] | null = null,
      reprintOptions?: { paper?: ReprintPaper; includeOrnaments?: boolean; dehyphenate?: boolean }
    ) => {
      setBusyAction("export");
      setActivity({
        kind: "export",
        label: t.activityExporting,
        current: 1,
        total: 1,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: 0,
      });
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/export"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            format: fmt,
            dpi,
            only_verified: onlyVerified,
            page_ids: pageIds && pageIds.length > 0 ? pageIds : undefined,
            paper: reprintOptions?.paper ?? "white",
            include_ornaments: reprintOptions?.includeOrnaments ?? true,
            dehyphenate: reprintOptions?.dehyphenate ?? false,
          }),
        });
        if (!res.ok) {
          throw await extractApiError(res, lang, "export");
        }
        const blob = await res.blob();
        const disp = res.headers.get("Content-Disposition") ?? "";
        const match = /filename="?([^";\r\n]+)"?/.exec(disp);
        const matchedPlugin = engines?.export_plugins?.find((p) => p.id === fmt);
        const fallbackFilename =
          matchedPlugin?.default_filename ??
          (fmt === "epub3" ? "document.epub" : `typolith_export_${fmt}`);
        const filename = match?.[1] ?? fallbackFilename;
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = filename;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(url);
        showNotice(`Export (${fmt}): ${filename}`);
      } catch (err) {
        setError(formatUserError(err, lang, "export"));
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [engines?.export_plugins, showNotice, t.activityExporting, lang]
  );

  const handleUploadFiles = useCallback(
    async (files: FileList, dpi = 300, markVerified = false, splitSpreads = false) => {
      setBusyAction("import");
      setActivity({
        kind: "import",
        label: t.activityImporting,
        current: 1,
        total: 1,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: 0,
      });
      setError(null);
      try {
        const fd = new FormData();
        for (let i = 0; i < files.length; i++) {
          fd.append("files", files[i]);
        }
        fd.append("dpi", String(dpi));
        fd.append("mark_verified", String(markVerified));
        fd.append("split_spreads", String(splitSpreads));
        const res = await fetch(apiUrl("/api/upload"), { method: "POST", body: fd });
        if (!res.ok) {
          throw await extractApiError(res, lang, "upload");
        }
        const data = (await res.json()) as { imported: string[] };
        await loadOverview();
        if (data.imported.length > 0) {
          setActivePageId(data.imported[0]);
        }
        showNotice(`Imported: ${data.imported.length} pp.`);
      } catch (err) {
        setError(formatUserError(err, lang, "upload"));
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [loadOverview, showNotice, t.activityImporting, lang]
  );

  const handleUploadModel = useCallback(
    async (files: FileList, scope: "shared" | "project"): Promise<boolean> => {
      setBusyAction("model-upload");
      setActivity({
        kind: "model-upload",
        label: t.activityUploadingModel,
        current: 1,
        total: 1,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: 0,
      });
      setError(null);
      try {
        const fd = new FormData();
        for (let i = 0; i < files.length; i += 1) {
          fd.append("files", files[i]);
        }
        fd.append("scope", scope);
        const res = await fetch(apiUrl("/api/models/upload"), { method: "POST", body: fd });
        if (!res.ok) {
          throw await extractApiError(res, lang, "uploadModel");
        }
        const data = (await res.json()) as {
          uploaded: string[];
          saved_files: string[];
          local_models: string[];
        };
        await loadOverview();
        if (data.uploaded.length > 0) {
          setSelectedModel(data.uploaded[0]);
          const label = data.uploaded[0].split("/").pop() ?? data.uploaded[0];
          showNotice(`${t.modelUploadedNotice} ${label}`);
        } else {
          showNotice(`${t.modelUploadedNotice} ${data.saved_files.join(", ")}`);
        }
        return true;
      } catch (err) {
        setError(formatUserError(err, lang, "uploadModel"));
        return false;
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [loadOverview, showNotice, t.modelUploadedNotice, t.activityUploadingModel, lang]
  );

  const handleImportKraken = useCallback(
    async (
      file: File,
      scope: "shared" | "project",
      overwrite: boolean,
      modelName: string
    ): Promise<{ ok: boolean; error?: string }> => {
      setBusyAction("model-upload");
      setActivity({
        kind: "model-upload",
        label: t.activityConvertingKraken,
        current: 1,
        total: 1,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: 0,
      });
      setError(null);
      try {
        const fd = new FormData();
        fd.append("file", file);
        fd.append("scope", scope);
        fd.append("overwrite", overwrite ? "true" : "false");
        fd.append("model_name", modelName.trim());
        const res = await fetch(apiUrl("/api/models/import-kraken"), {
          method: "POST",
          body: fd,
        });
        if (!res.ok) {
          throw await extractApiError(res, lang, "importKraken");
        }
        const data = (await res.json()) as {
          converted: string;
          model_id: string;
          local_models?: string[];
          registry?: EnginesInfo["registry"];
        };
        if (data.local_models && data.registry) {
          const nextLocal = data.local_models;
          const nextReg = data.registry;
          setEngines((prev) =>
            prev ? { ...prev, local_models: nextLocal, registry: nextReg } : prev
          );
        } else {
          await loadOverview();
        }
        setSelectedModel(data.converted);
        showNotice(`${t.krakenConvertedNotice} ${data.model_id}`);
        return { ok: true };
      } catch (err) {
        const msg = formatUserError(err, lang, "importKraken");
        setError(msg);
        return { ok: false, error: msg };
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [loadOverview, showNotice, t.krakenConvertedNotice, t.activityConvertingKraken, lang]
  );

  const handleImportPath = useCallback(
    async (sourcePath: string, dpi = 300, splitSpreads = false) => {
      setBusyAction("import");
      setActivity({
        kind: "import",
        label: t.activityImporting,
        current: 1,
        total: 1,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: 0,
      });
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/import"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source_path: sourcePath, dpi, split_spreads: splitSpreads }),
        });
        if (!res.ok) {
          throw await extractApiError(res, lang, "import");
        }
        const data = (await res.json()) as { imported: string[] };
        await loadOverview();
        if (data.imported.length > 0) {
          setActivePageId(data.imported[0]);
        }
        showNotice(`Imported: ${data.imported.length} pp.`);
      } catch (err) {
        setError(formatUserError(err, lang, "import"));
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [loadOverview, showNotice, t.activityImporting, lang]
  );

  const pushPageUndo = useCallback(
    (label: string, before: Page | null, after: Page, focusLineId?: string | null) => {
      if (!before) return;
      setHistoryStack((prev) =>
        pushCommand(prev, {
          kind: "page",
          pageId: after.id,
          label,
          prevRegions: structuredClone(before.regions),
          prevPageStatus: before.status,
          nextRegions: structuredClone(after.regions),
          nextPageStatus: after.status,
          focusLineId,
        })
      );
    },
    []
  );

  const handleUpdateGeometry = useCallback(
    async (
      lineId: string,
      payload: { polygon?: Point[]; baseline?: Point[]; raise_top_delta?: number }
    ) => {
      if (!activePageId) return;
      const beforePage = activePage;
      try {
        const res = await fetch(
          apiUrl(
            `/api/pages/${encodeURIComponent(activePageId)}/lines/${encodeURIComponent(
              lineId
            )}/geometry`
          ),
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          }
        );
        if (!res.ok) {
          throw await extractApiError(res, lang, "geometry");
        }
        const data = (await res.json()) as { page: Page };
        setActivePage(data.page);
        setImageVersion((v) => v + 1);
        pushPageUndo(lineId, beforePage, data.page, lineId);
      } catch (err) {
        setError(formatUserError(err, lang, "geometry"));
      }
    },
    [activePageId, activePage, pushPageUndo, lang]
  );

  const handleAddLine = useCallback(
    async (polygon: Point[]) => {
      if (!activePageId) return;
      const beforePage = activePage;
      try {
        const res = await fetch(
          apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/lines`),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ polygon }),
          }
        );
        if (!res.ok) {
          throw await extractApiError(res, lang, "addLine");
        }
        const data = (await res.json()) as { page: Page; line: TextLine };
        setActivePage(data.page);
        setSelectedLineId(data.line.id);
        pushPageUndo(`+ ${data.line.id}`, beforePage, data.page, data.line.id);
        await loadOverview();
      } catch (err) {
        setError(formatUserError(err, lang, "addLine"));
      }
    },
    [activePageId, activePage, pushPageUndo, loadOverview, lang]
  );

  const handleDeleteLine = useCallback(
    async (lineId: string) => {
      if (!activePageId) return;
      const beforePage = activePage;
      try {
        const res = await fetch(
          apiUrl(
            `/api/pages/${encodeURIComponent(activePageId)}/lines/${encodeURIComponent(lineId)}`
          ),
          { method: "DELETE" }
        );
        if (!res.ok) throw await extractApiError(res, lang, "deleteLine");
        const data = (await res.json()) as { page: Page };
        setActivePage(data.page);
        const allLines = data.page.regions.flatMap((r) => r.lines);
        setSelectedLineId(allLines[0]?.id ?? null);
        setImageVersion((v) => v + 1);
        pushPageUndo(`− ${lineId}`, beforePage, data.page, lineId);
        await loadOverview();
        showNotice(t.lineDeletedNotice, {
          label: t.undoActionBtn,
          onClick: () => undoActionRef.current(),
        });
      } catch (err) {
        setError(formatUserError(err, lang, "deleteLine"));
      }
    },
    [activePageId, activePage, pushPageUndo, loadOverview, showNotice, t.lineDeletedNotice, t.undoActionBtn, lang]
  );

  const handleSplitLine = useCallback(
    async (lineId: string, axis: "horizontal" | "vertical") => {
      if (!activePageId) return;
      const beforePage = activePage;
      try {
        const res = await fetch(
          apiUrl(
            `/api/pages/${encodeURIComponent(activePageId)}/lines/${encodeURIComponent(lineId)}/split`
          ),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ axis }),
          }
        );
        if (!res.ok) {
          throw await extractApiError(res, lang, "splitLine");
        }
        const data = (await res.json()) as { page: Page; second_line: TextLine };
        setActivePage(data.page);
        setSelectedLineId(data.second_line.id);
        setImageVersion((v) => v + 1);
        pushPageUndo(`split ${lineId}`, beforePage, data.page, lineId);
        await loadOverview();
        showNotice(t.lineSplitNotice, {
          label: t.undoActionBtn,
          onClick: () => undoActionRef.current(),
        });
      } catch (err) {
        setError(formatUserError(err, lang, "splitLine"));
      }
    },
    [activePageId, activePage, pushPageUndo, loadOverview, showNotice, t.lineSplitNotice, t.undoActionBtn, lang]
  );

  const handleMergeLine = useCallback(
    async (lineId: string) => {
      if (!activePageId) return;
      const beforePage = activePage;
      try {
        const res = await fetch(
          apiUrl(
            `/api/pages/${encodeURIComponent(activePageId)}/lines/${encodeURIComponent(lineId)}/merge`
          ),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({}),
          }
        );
        if (!res.ok) {
          throw await extractApiError(res, lang, "mergeLine");
        }
        const data = (await res.json()) as { page: Page; line: TextLine };
        setActivePage(data.page);
        setSelectedLineId(data.line.id);
        setImageVersion((v) => v + 1);
        pushPageUndo(`merge ${lineId}`, beforePage, data.page, data.line.id);
        await loadOverview();
        showNotice(t.linesMergedNotice, {
          label: t.undoActionBtn,
          onClick: () => undoActionRef.current(),
        });
      } catch (err) {
        setError(formatUserError(err, lang, "mergeLine"));
      }
    },
    [activePageId, activePage, pushPageUndo, loadOverview, showNotice, t.linesMergedNotice, t.undoActionBtn, lang]
  );

  const handleUpdateRegionType = useCallback(
    async (lineId: string, regionType: RegionType) => {
      if (!activePageId) return;
      const beforePage = activePage;
      try {
        const res = await fetch(
          apiUrl(
            `/api/pages/${encodeURIComponent(activePageId)}/lines/${encodeURIComponent(
              lineId
            )}/region-type`
          ),
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ region_type: regionType }),
          }
        );
        if (!res.ok) {
          throw await extractApiError(res, lang, "regionType");
        }
        const data = (await res.json()) as { page: Page };
        setActivePage(data.page);
        setSelectedLineId(lineId);
        pushPageUndo(`region ${lineId}`, beforePage, data.page, lineId);
        await loadOverview();
      } catch (err) {
        setError(formatUserError(err, lang, "regionType"));
      }
    },
    [activePageId, activePage, pushPageUndo, loadOverview, lang]
  );

  const handleVerifyPageLines = useCallback(async () => {
    if (!activePageId) return;
    const beforePage = activePage;
    setBusyAction("verify");
    try {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/verify-all`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ include_flagged: false }),
        }
      );
      if (!res.ok) {
        throw await extractApiError(res, lang, "verifyPage");
      }
      const data = (await res.json()) as { page: Page; updated: number };
      setActivePage(data.page);
      pushPageUndo(`verify ${activePageId}`, beforePage, data.page, selectedLineId);
      await loadOverview();
      showNotice(`${t.verifiedOf}: +${data.updated}`);
    } catch (err) {
      setError(formatUserError(err, lang, "verifyPage"));
    } finally {
      setBusyAction(null);
    }
  }, [activePageId, activePage, selectedLineId, pushPageUndo, loadOverview, showNotice, t.verifiedOf, lang]);

  const pendingDeletePages = useMemo(() => {
    if (!pendingDeletePageIds?.length) return [];
    const idSet = new Set(pendingDeletePageIds);
    return pages.filter((p) => idSet.has(p.id));
  }, [pendingDeletePageIds, pages]);

  const handleDeletePages = useCallback(
    async (pageIds: string[]) => {
      if (pageIds.length === 0 || busyAction !== null) return;
      const deleteSet = new Set(pageIds);
      let nextActivePageId = activePageId;
      if (activePageId && deleteSet.has(activePageId)) {
        const curIdx = pages.findIndex((p) => p.id === activePageId);
        const remaining = pages.filter((p) => !deleteSet.has(p.id));
        nextActivePageId =
          remaining.length > 0
            ? remaining[Math.min(Math.max(0, curIdx), remaining.length - 1)].id
            : null;
      }

      setBusyAction("delete-pages");
      setActivity({
        kind: "reindex",
        label: t.activityDeletingPages,
        current: 1,
        total: pageIds.length,
        startedAt: Date.now(),
        estimatedTotalMs: null,
        completedUnits: 0,
        totalUnits: pageIds.length,
      });
      try {
        const res =
          pageIds.length === 1
            ? await fetch(apiUrl(`/api/pages/${encodeURIComponent(pageIds[0])}`), {
                method: "DELETE",
              })
            : await fetch(apiUrl("/api/pages/delete"), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ page_ids: pageIds }),
              });
        if (!res.ok) throw await extractApiError(res, lang, "deletePages");
        const data = (await res.json()) as { deleted: string[] };
        const deletedSet = new Set(data.deleted);
        setSelectedPageIds((prev) => prev.filter((id) => !deletedSet.has(id)));
        if (activePageId && deleteSet.has(activePageId)) {
          setHistoryStack(createUndoRedoStack());
          setActivePageId(nextActivePageId);
          if (!nextActivePageId) {
            setActivePage(null);
            setSelectedLineId(null);
          }
        }
        await loadOverview();
        setPendingDeletePageIds(null);
        showNotice(`${t.deletedPagesNotice} ${data.deleted.length}`);
      } catch (err) {
        setError(formatUserError(err, lang, "deletePages"));
      } finally {
        setBusyAction(null);
        setActivity(null);
      }
    },
    [busyAction, activePageId, pages, t.activityDeletingPages, t.deletedPagesNotice, lang, loadOverview, showNotice]
  );

  const handleSaveProject = useCallback(
    async (payload: {
      name: string;
      script_profile: ScriptProfile;
      raise_top_px: number;
      auto_raise_top: boolean;
      eynollah_models_dir?: string | null;
    }) => {
      setBusyAction("settings");
      try {
        const res = await fetch(apiUrl("/api/project"), {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw await extractApiError(res, lang, "settings");
        await loadOverview();
        showNotice(t.saveSettings);
      } catch (err) {
        setError(formatUserError(err, lang, "settings"));
      } finally {
        setBusyAction(null);
      }
    },
    [loadOverview, showNotice, t.saveSettings, lang]
  );

  const handleReindex = useCallback(async () => {
    setBusyAction("reindex");
    setActivity({
      kind: "reindex",
      label: t.activityReindexing,
      current: 1,
      total: 1,
      startedAt: Date.now(),
      estimatedTotalMs: null,
      completedUnits: 0,
      totalUnits: 0,
    });
    try {
      const res = await fetch(apiUrl("/api/reindex"), { method: "POST" });
      if (!res.ok) throw await extractApiError(res, lang, "reindex");
      await loadOverview();
      showNotice("SQLite reindexed");
    } catch (err) {
      setError(formatUserError(err, lang, "reindex"));
    } finally {
      setBusyAction(null);
      setActivity(null);
    }
  }, [loadOverview, showNotice, t.activityReindexing, lang]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "Escape" && !evt.ctrlKey && !evt.metaKey && !evt.altKey) {
        if (dragActive) {
          evt.preventDefault();
          setDragActive(false);
          return;
        }
        if (
          !activeModal &&
          !pendingDeletePageIds?.length &&
          canvasTool !== "select" &&
          !document.querySelector(".csel-menu") &&
          !isEditableFocus(document.activeElement)
        ) {
          evt.preventDefault();
          setCanvasTool("select");
          return;
        }
      }
      if ((evt.metaKey || evt.ctrlKey) && (evt.key.toLowerCase() === "k" || evt.code === "KeyK")) {
        evt.preventDefault();
        setSidebarCollapsed(false);
        window.setTimeout(() => searchInputRef.current?.focus(), 20);
        return;
      }
      if ((evt.metaKey || evt.ctrlKey) && (evt.key.toLowerCase() === "h" || evt.code === "KeyH")) {
        evt.preventDefault();
        setActiveModal("replace");
        return;
      }
      if ((evt.metaKey || evt.ctrlKey) && evt.shiftKey && (evt.key.toLowerCase() === "q" || evt.code === "KeyQ")) {
        evt.preventDefault();
        setActiveModal("qa");
        return;
      }
      if ((evt.metaKey || evt.ctrlKey) && evt.shiftKey && (evt.key.toLowerCase() === "w" || evt.code === "KeyW")) {
        evt.preventDefault();
        setActiveModal("clusters");
        return;
      }
      if (
        ((evt.metaKey || evt.ctrlKey) && evt.shiftKey && (evt.key.toLowerCase() === "s" || evt.code === "KeyS")) ||
        evt.key === "F9"
      ) {
        evt.preventDefault();
        setActiveModal("quick-review");
        return;
      }
      if (evt.key === "F8") {
        evt.preventDefault();
        void handleNextFlagged();
        return;
      }
      if ((evt.metaKey || evt.ctrlKey) && evt.altKey && (evt.key.toLowerCase() === "z" || evt.code === "KeyZ")) {
        evt.preventDefault();
        if (evt.shiftKey) void handleRedo();
        else void handleUndo();
        return;
      }
      if (!activeModal && !pendingDeletePageIds?.length && evt.altKey && !evt.ctrlKey && !evt.metaKey) {
        if (evt.key === "ArrowLeft" || evt.key === "ArrowUp") {
          evt.preventDefault();
          handlePrevLine();
          return;
        }
        if (evt.key === "ArrowRight" || evt.key === "ArrowDown") {
          evt.preventDefault();
          handleNextLine();
          return;
        }
      }
      if (!isEditableFocus(document.activeElement) && !activeModal && !pendingDeletePageIds?.length) {
        if ((evt.metaKey || evt.ctrlKey) && !evt.altKey && (evt.key.toLowerCase() === "z" || evt.code === "KeyZ")) {
          evt.preventDefault();
          if (evt.shiftKey) void handleRedo();
          else void handleUndo();
          return;
        }
        if (evt.ctrlKey && !evt.metaKey && !evt.altKey && (evt.key.toLowerCase() === "y" || evt.code === "KeyY")) {
          evt.preventDefault();
          void handleRedo();
          return;
        }
        const k = evt.key.toLowerCase();
        const noMod = !evt.ctrlKey && !evt.metaKey && !evt.altKey && !evt.shiftKey;
        if (noMod && (k === "v" || evt.code === "KeyV")) setCanvasTool("select");
        else if (noMod && (k === "e" || evt.code === "KeyE")) setCanvasTool("edit");
        else if (noMod && (k === "n" || evt.code === "KeyN")) setCanvasTool("draw");
        else if (noMod && (k === "f" || evt.code === "KeyF")) {
          evt.preventDefault();
          void handleNextFlagged();
        } else if (evt.key === "1" && noMod) setWorkspaceMode("studio");
        else if (evt.key === "2" && noMod) setWorkspaceMode("reading");
        else if (evt.key === "Delete" && selectedLineId) {
          evt.preventDefault();
          void handleDeleteLine(selectedLineId);
        } else if (evt.key === "?") setActiveModal("shortcuts");
        else if (evt.key === "[") {
          evt.preventDefault();
          handlePrevPage();
        } else if (evt.key === "]") {
          evt.preventDefault();
          handleNextPage();
        } else if (evt.key === "PageUp" || (evt.shiftKey && !evt.ctrlKey && !evt.metaKey && !evt.altKey && evt.key === "ArrowLeft")) {
          evt.preventDefault();
          handlePrevPage();
        } else if (evt.key === "PageDown" || (evt.shiftKey && !evt.ctrlKey && !evt.metaKey && !evt.altKey && evt.key === "ArrowRight")) {
          evt.preventDefault();
          handleNextPage();
        } else if (evt.key === "Home" && noMod && pageLines.length > 0) {
          evt.preventDefault();
          setSelectedLineId(pageLines[0].id);
        } else if (evt.key === "End" && noMod && pageLines.length > 0) {
          evt.preventDefault();
          setSelectedLineId(pageLines[pageLines.length - 1].id);
        } else if (evt.key === "ArrowUp" || (evt.key === "ArrowLeft" && noMod && selectedLineId)) {
          evt.preventDefault();
          handlePrevLine();
        } else if (evt.key === "ArrowDown" || (evt.key === "ArrowRight" && noMod && selectedLineId)) {
          evt.preventDefault();
          handleNextLine();
        } else if (evt.key === "Tab" && noMod) {
          evt.preventDefault();
          void handleNextFlagged();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    handleNextFlagged,
    handleUndo,
    handleRedo,
    handlePrevPage,
    handleNextPage,
    handlePrevLine,
    handleNextLine,
    handleDeleteLine,
    selectedLineId,
    pageLines,
    activeModal,
    pendingDeletePageIds,
    canvasTool,
    dragActive,
  ]);

  // Global drag-and-drop import
  useEffect(() => {
    let depth = 0;
    const onDragEnter = (e: DragEvent) => {
      if (e.dataTransfer?.types.includes("Files")) {
        e.preventDefault();
        depth++;
        setDragActive(true);
      }
    };
    const onDragOver = (e: DragEvent) => {
      if (e.dataTransfer?.types.includes("Files")) {
        e.preventDefault();
      }
    };
    const onDragLeave = () => {
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragActive(false);
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      depth = 0;
      setDragActive(false);
      if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
        void handleUploadFiles(e.dataTransfer.files, 300, false);
      }
    };
    const onWindowBlur = () => {
      depth = 0;
      setDragActive(false);
    };
    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
      window.removeEventListener("blur", onWindowBlur);
    };
  }, [handleUploadFiles]);

  // Split resizers
  function startHorizontalResize(evt: React.MouseEvent) {
    evt.preventDefault();
    const startX = evt.clientX;
    const startW = lineListWidth;
    setIsResizingLineList(true);
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    const onMove = (e: MouseEvent) => {
      const next = Math.max(220, Math.min(560, startW - (e.clientX - startX)));
      setLineListWidth(next);
    };
    const onUp = () => {
      setIsResizingLineList(false);
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function startVerticalResize(evt: React.MouseEvent) {
    evt.preventDefault();
    const startY = evt.clientY;
    const targetStrip = evt.currentTarget.nextElementSibling as HTMLElement | null;
    const measuredH = targetStrip?.getBoundingClientRect().height;
    const startH =
      measuredH && Number.isFinite(measuredH) && measuredH > 0 ? Math.round(measuredH) : stripHeight;
    const maxH = Math.min(540, Math.max(260, Math.floor(window.innerHeight * 0.62)));
    let latestH = startH;
    setIsResizingStrip(true);
    document.body.style.cursor = "row-resize";
    document.body.style.userSelect = "none";
    const onMove = (e: MouseEvent) => {
      const next = Math.max(128, Math.min(maxH, startH - (e.clientY - startY)));
      latestH = next;
      setStripHeight(next);
    };
    const onUp = () => {
      setIsResizingStrip(false);
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      localStorage.setItem("typolith_strip_height", String(Math.round(latestH)));
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  const showLineList = workspaceMode === "studio";

  return (
    <div
      className="studio-shell"
      style={{ "--editor-font-size": `${editorFontSize}px` } as React.CSSProperties}
    >
      <TopBar
        appVersion={appVersion}
        project={project}
        pages={pages}
        selectedPageIds={selectedPageIds}
        engines={engines}
        activePageId={activePageId}
        pageHasLines={pageLines.length > 0}
        layoutBackend={layoutBackend}
        selectedLayoutModel={selectedLayoutModel}
        lastRuntime={lastRuntime}
        selectedModel={selectedModel}
        dualModelEnabled={dualModelEnabled}
        secondaryModel={secondaryModel}
        autoVerifyAgree={autoVerifyAgree}
        autoRouteScripts={autoRouteScripts}
        powerMode={powerMode}
        recognitionMode={recognitionMode}
        reviewStrictness={reviewStrictness}
        activeScanStatus={activeScanStatus}
        busyAction={busyAction}
        updateAvailable={Boolean(updateInfo?.update_available)}
        workspaceMode={workspaceMode}
        canUndo={historyStack.past.length > 0 || hasUnsavedLineDraft}
        canRedo={
          historyStack.future.length > 0 ||
          Boolean(
            revertedUnsavedDraft &&
              revertedUnsavedDraft.pageId === activePageId &&
              revertedUnsavedDraft.lineId === selectedLineId
          )
        }
        theme={theme}
        fontPreset={fontPreset}
        autoResolvedFont={autoResolvedFont}
        editorFontSize={editorFontSize}
        lang={lang}
        t={t}
        onChangeLayoutBackend={setLayoutBackend}
        onChangeSelectedLayoutModel={setSelectedLayoutModel}
        onChangeSelectedModel={setSelectedModel}
        onChangeDualModelEnabled={handleChangeDualModelEnabled}
        onChangeSecondaryModel={setSecondaryModel}
        onChangeAutoVerifyAgree={setAutoVerifyAgree}
        onChangeAutoRouteScripts={handleChangeAutoRouteScripts}
        onChangeRecognitionMode={setRecognitionMode}
        onChangeReviewStrictness={setReviewStrictness}
        onEnhancePages={(scope, mode) => void handleEnhancePages(scope, mode)}
        onRectifyCurrentPage={() => void handleRectifyCurrentPage()}
        onOpenGeometry={() => {
          setStructureInitialTab("geometry");
          setActiveModal("structure");
        }}
        onDetectStylesScope={(scope) => void handleDetectStylesScope(scope)}
        onSegmentCurrent={() => void handleSegmentCurrent()}
        onSegmentSelected={() => void handleSegmentSelected()}
        onSegmentAll={() => void handleSegmentAll()}
        onRecognizeCurrent={() => void handleRecognizeCurrent()}
        onRecognizeSelected={() => void handleRecognizeSelected()}
        onRecognizeAll={() => void handleRecognizeAll()}
        onOpenImport={() => setActiveModal("import")}
        onOpenBatch={() => setActiveModal("batch")}
        onOpenVlm={() => setActiveModal("vlm")}
        onOpenExport={() => setActiveModal("export")}
        onOpenTrain={() => setActiveModal("train")}
        onOpenSettings={() => setActiveModal("settings")}
        onOpenUpdates={() => setActiveModal("updates")}
        onOpenModelCatalog={() => setActiveModal("models")}
        onOpenProcessingLog={() => setActiveModal("log")}
        onOpenAccuracy={() => setActiveModal("accuracy")}
        onOpenShortcuts={() => setActiveModal("shortcuts")}
        onOpenQuickReview={() => setActiveModal("quick-review")}
        onOpenIntelligence={() => setActiveModal("intelligence")}
        onOpenClusters={() => setActiveModal("clusters")}
        onChangeWorkspaceMode={setWorkspaceMode}
        onUndo={() => void handleUndo()}
        onRedo={() => void handleRedo()}
        onSelectTheme={setTheme}
        onChangeFontPreset={setFontPreset}
        onChangeFontSize={handleChangeFontSize}
        onToggleLang={() => setLang((prev) => (prev === "ru" ? "en" : "ru"))}
      />

      <ActivityBar
        activity={
          activity ??
          (activeBatchJob && activeBatchJob.status === "running"
            ? {
                kind: activeBatchJob.steps === "segment_only" ? "segment" : "ocr",
                label: `${
                  activeBatchJob.stage === "segment"
                    ? t.batchStageSegment
                    : activeBatchJob.stage === "ocr"
                      ? t.batchStageOcr
                      : activeBatchJob.stage === "pass1"
                        ? t.batchStagePass1
                        : activeBatchJob.stage === "pass2"
                          ? t.batchStagePass2
                          : activeBatchJob.stage === "styles"
                            ? t.batchStageStyles
                            : t.batchStagePreparing
                } (${activeBatchJob.done}/${activeBatchJob.total})`,
                detail: [
                  activeBatchJob.current_page_id,
                  activeBatchJob.pages_per_min !== null
                    ? `${activeBatchJob.pages_per_min} ${t.batchSpeedLabel}`
                    : null,
                  activeBatchJob.failed_count > 0
                    ? `${t.batchFailedPagesLabel}: ${activeBatchJob.failed_count}`
                    : null,
                ]
                  .filter(Boolean)
                  .join(" · "),
                current: activeBatchJob.done,
                total: Math.max(1, activeBatchJob.total),
                startedAt: activeBatchJob.started_at * 1000,
                estimatedTotalMs:
                  activeBatchJob.eta_sec !== null
                    ? activeBatchJob.elapsed_sec * 1000 + activeBatchJob.eta_sec * 1000
                    : null,
                completedUnits: activeBatchJob.done,
                totalUnits: Math.max(1, activeBatchJob.total),
                cancellable: true,
              }
            : null)
        }
        lang={lang}
        t={t}
        stopping={activity ? stopping : batchJobCancelling}
        onCancel={
          activity
            ? handleCancelActivity
            : activeBatchJob && activeBatchJob.status === "running"
              ? () => void handleCancelBatchJob(activeBatchJob.job_id)
              : undefined
        }
      />

      <div className="studio-body">
        <PageSidebar
            pages={pages}
            stats={project?.stats ?? null}
            activePageId={activePageId}
            selectedPageIds={selectedPageIds}
            query={query}
            searchMode={searchMode}
            searchHits={searchHits}
            collapsed={sidebarCollapsed}
            busy={busyAction !== null}
            imageVersion={imageVersion}
            t={t}
            onChangeQuery={setQuery}
            onChangeSearchMode={setSearchMode}
            onSelectPage={(pid) => setActivePageId(pid)}
            onToggleSelectPage={handleToggleSelectPage}
            onSelectAllPages={(ids) => setSelectedPageIds(ids)}
            onClearSelectedPages={() => setSelectedPageIds([])}
            onRequestDeletePages={(ids) => setPendingDeletePageIds(ids)}
            onSelectHit={(hit) => {
              setActivePageId(hit.page_id);
              setSelectedLineId(hit.line_id);
            }}
            onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
            onOpenImport={() => setActiveModal("import")}
            onOpenReplace={() => setActiveModal("replace")}
            onOpenQa={() => setActiveModal("qa")}
            onOpenClusters={() => setActiveModal("clusters")}
            onOpenQuickReview={() => setActiveModal("quick-review")}
            onOpenStructure={() => {
              setStructureInitialTab("lexicon");
              setActiveModal("structure");
            }}
            onOpenIntelligence={() => setActiveModal("intelligence")}
            onJumpFlagged={() => void handleNextFlagged()}
            searchInputRef={searchInputRef}
          />

        <main className="workspace">
          <div className="top-split">
            {workspaceMode === "reading" ? (
              <ReadingView
                page={activePage}
                pageIndex={activePageIndex}
                totalPages={pages.length}
                prevPageId={pages[activePageIndex - 1]?.id ?? null}
                nextPageId={pages[activePageIndex + 1]?.id ?? null}
                fontPreset={fontPreset}
                autoResolvedFont={autoResolvedFont}
                editorFontSize={editorFontSize}
                selectedLineId={selectedLineId}
                busy={busyAction !== null}
                lang={lang}
                projectName={project?.manifest.name}
                scriptProfile={project?.manifest.script_profile}
                t={t}
                onChangeFontPreset={setFontPreset}
                onChangeFontSize={handleChangeFontSize}
                onPrevPage={handlePrevPage}
                onNextPage={handleNextPage}
                onSelectLine={setSelectedLineId}
                onOpenLineInStudio={(lid) => {
                  setSelectedLineId(lid);
                  setWorkspaceMode("studio");
                }}
                onExportPage={(fmt, opts) => {
                  if (activePageId) {
                    void handleExportDownload(fmt, 300, false, [activePageId], opts);
                  }
                }}
                onCopySuccess={showNotice}
              />
            ) : (
              <PageCanvas
                page={activePage}
                pageIndex={activePageIndex}
                totalPages={pages.length}
                verifiedCount={pageVerifiedCount}
                flaggedCount={pageFlaggedCount}
                selectedLineId={selectedLineId}
                tool={canvasTool}
                modalOpen={activeModal !== null || Boolean(pendingDeletePageIds?.length)}
                scanStatus={activeScanStatus}
                imageView={canvasImageView}
                imageVersion={imageVersion}
                busy={busyAction !== null}
                enhancing={busyAction === "enhance"}
                canFullProcess={Boolean(selectedModel)}
                t={t}
                onChangeTool={setCanvasTool}
                onSelectLine={setSelectedLineId}
                onPrevPage={handlePrevPage}
                onNextPage={handleNextPage}
                onUpdateGeometry={handleUpdateGeometry}
                onUpdateRegionType={handleUpdateRegionType}
                onAddLine={handleAddLine}
                onDeleteLine={handleDeleteLine}
                onSplitLine={handleSplitLine}
                onMergeLine={handleMergeLine}
                onSegmentCurrent={() => void handleSegmentCurrent()}
                onFullProcessCurrent={() => void handleFullProcessCurrent()}
                onChangeImageView={setCanvasImageView}
                onQuickEnhanceCurrent={(mode) => void handleEnhancePages("current", mode)}
                onOpenImport={() => setActiveModal("import")}
              />
            )}

            {showLineList && (
              <>
                <div
                  className={lineListCollapsed ? "resizer-v collapsed" : "resizer-v"}
                  onMouseDown={lineListCollapsed ? undefined : startHorizontalResize}
                />
                <div
                  style={{ "--line-list-width": `${lineListWidth}px` } as React.CSSProperties}
                  className={`line-list-shell${lineListCollapsed ? " collapsed" : ""}${
                    isResizingLineList ? " is-resizing" : ""
                  }`}
                >
                  <VirtualizedLineList
                    lines={pageLines}
                    selectedLineId={selectedLineId}
                    onlyFlagged={onlyFlagged}
                    flaggedSort={flaggedSort}
                    showMinorReviews={showMinorReviews}
                    verifiableCount={verifiablePageCount}
                    busy={busyAction !== null}
                    collapsed={lineListCollapsed}
                    t={t}
                    onToggleOnlyFlagged={setOnlyFlagged}
                    onToggleFlaggedSort={() =>
                      setFlaggedSort((prev) => (prev === "order" ? "worst" : "order"))
                    }
                    onToggleShowMinorReviews={() => setShowMinorReviews((v) => !v)}
                    onToggleCollapse={() => setLineListCollapsed((c) => !c)}
                    onSelectLine={setSelectedLineId}
                    onVerifyPage={handleVerifyPageLines}
                    onSegmentCurrent={() => void handleSegmentCurrent()}
                  />
                </div>
              </>
            )}
          </div>

          <div
            className={isResizingStrip ? "resizer-h is-dragging" : "resizer-h"}
            onMouseDown={startVerticalResize}
          />

          <LineStripEditor
            pageId={activePage?.id ?? null}
            line={selectedLine}
            lineIndex={selectedLineIndex}
            totalLines={pageLines.length}
            scriptProfile={project?.manifest.script_profile}
            lang={lang}
            heightPx={stripHeight}
            imageVersion={imageVersion}
            modalOpen={activeModal !== null || Boolean(pendingDeletePageIds?.length)}
            showMinorReviews={showMinorReviews}
            bookLexicon={combinedBookLexicon}
            t={t}
            onToggleShowMinorReviews={() => setShowMinorReviews((v) => !v)}
            onSave={handleSaveLine}
            onRevertLexicalEdit={handleRevertLexicalEdit}
            onResolveReviewWordAcrossBook={handleResolveReviewWordAcrossBook}
            onConfirmAndAdvance={handleConfirmAndAdvance}
            onPrevLine={handlePrevLine}
            onNextLine={handleNextLine}
            onNextFlagged={() => void handleNextFlagged()}
            onDirtyChange={setHasUnsavedLineDraft}
            revertRef={lineRevertRef}
            restoreDraftRef={lineRestoreDraftRef}
          />
        </main>
      </div>

      {/* Global Drag & Drop overlay */}
      {dragActive && (
        <div className="drop-overlay" onClick={() => setDragActive(false)}>
          <div className="drop-overlay-card">
            <UploadCloud size={40} />
            <h2>{t.dropOverlayTitle}</h2>
            <p>{t.dropOverlaySub}</p>
          </div>
        </div>
      )}

      {/* Non-intrusive toast notifications */}
      {(error || notice) && (
        <div className="toast-stack">
          {error && (
            <div className="toast toast-error" role="alert">
              <AlertCircle size={16} className="toast-icon" />
              <span>{error}</span>
              <button type="button" onClick={() => setError(null)} aria-label="Close">
                <X size={14} />
              </button>
            </div>
          )}
          {notice && !error && (
            <div className="toast toast-info" role="status">
              <CheckCircle2 size={16} className="toast-icon toast-icon-ok" />
              <span>{notice}</span>
              {noticeAction && (
                <button
                  type="button"
                  className="toast-action-btn"
                  onClick={() => {
                    const fn = noticeAction.onClick;
                    setNotice(null);
                    setNoticeAction(null);
                    fn();
                  }}
                >
                  {noticeAction.label}
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  setNotice(null);
                  setNoticeAction(null);
                }}
                aria-label="Close"
              >
                <X size={14} />
              </button>
            </div>
          )}
        </div>
      )}

      {/* Modals & Settings Drawer */}
      {activeModal === "import" && (
        <ImportModal
          t={t}
          busy={busyAction !== null}
          onClose={() => setActiveModal(null)}
          onUploadFiles={handleUploadFiles}
          onImportPath={handleImportPath}
        />
      )}

      {activeModal === "batch" && (
        <BatchModal
          t={t}
          lang={lang}
          engines={engines}
          totalPages={pages.length}
          selectedPageIds={selectedPageIds}
          defaultLayoutBackend={layoutBackend}
          defaultLayoutModel={selectedLayoutModel}
          defaultDevice={computeDevice}
          defaultModel={selectedModel}
          defaultPowerMode={powerMode}
          defaultRecognitionMode={recognitionMode}
          defaultRestoreScan={restoreScan}
          defaultReviewStrictness={reviewStrictness}
          defaultAutoRouteScripts={autoRouteScripts}
          activeJob={activeBatchJob}
          resumableJob={resumableBatchJob}
          cancelling={batchJobCancelling}
          onJobStarted={(job) => {
            lastBatchRefreshDoneRef.current = job.done;
            lastBatchRefreshAtRef.current = Date.now();
            setBatchJobCancelling(false);
            setResumableBatchJob(null);
            setActiveBatchJob(job);
          }}
          onCancelJob={handleCancelBatchJob}
          onResumeJob={handleResumeBatchJob}
          onDiscardResumable={handleDiscardResumableBatch}
          onAfterRun={async () => {
            await loadOverview();
            await loadActiveBatchJob();
            if (activePageId) {
              const refreshed = (await fetch(
                apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
              ).then((r) => r.json())) as Page;
              setActivePage(refreshed);
            }
          }}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "export" && (
        <ExportModal
          t={t}
          busy={busyAction !== null}
          initialFormat="pdf"
          activePageId={activePageId}
          selectedPageIds={selectedPageIds}
          totalPages={pages.length}
          exportPlugins={engines?.export_plugins ?? []}
          onClose={() => setActiveModal(null)}
          onExport={handleExportDownload}
        />
      )}

      {activeModal === "vlm" && (
        <VlmModal
          t={t}
          busy={busyAction !== null}
          baseUrl={vlmBaseUrl}
          model={vlmModel}
          threshold={vlmThreshold}
          onChangeBaseUrl={setVlmBaseUrl}
          onChangeModel={setVlmModel}
          onChangeThreshold={setVlmThreshold}
          onRunVerify={handleVerifyPage}
          onRunHardSpans={handleVerifyHardSpans}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "train" && (
        <TrainModal
          t={t}
          busy={busyAction !== null}
          onDownloadBundle={(onlyVer) => handleExportDownload("train-bundle", 300, onlyVer)}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "replace" && (
        <ReplaceModal
          t={t}
          lang={lang}
          activePageId={activePageId}
          onAfterApply={async (updated, res) => {
            await loadOverview();
            if (updated && activePageId) {
              const refreshed = (await fetch(
                apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
              ).then((r) => r.json())) as Page;
              setActivePage(refreshed);
            }
            showNotice(`${t.replaceStatsTotal}: ${res.total_replacements} (${res.matched_lines})`);
          }}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "qa" && (
        <QaModal
          t={t}
          onJumpIssue={(pid, lid) => {
            setActivePageId(pid);
            if (lid) setSelectedLineId(lid);
          }}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "clusters" && (
        <WordClustersModal
          t={t}
          lang={lang}
          onJumpLine={(pid, lid) => {
            setActivePageId(pid);
            setSelectedLineId(lid);
          }}
          onAfterApply={async (res) => {
            await loadOverview();
            if (res.pages_changed > 0 && activePageId) {
              const refreshed = (await fetch(
                apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
              ).then((r) => r.json())) as Page;
              setActivePage(refreshed);
            }
            const prefix = "fixes_applied" in res ? t.clustersBatchAppliedMsg : t.clustersAppliedMsg;
            showNotice(`${prefix}: ${res.occurrences_replaced} (${res.lines_changed})`);
          }}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "quick-review" && (
        <QuickReviewModal
          t={t}
          lang={lang}
          scriptProfile={project?.manifest.script_profile}
          bookLexicon={combinedBookLexicon}
          onJumpLine={(pid, lid) => {
            setActivePageId(pid);
            setSelectedLineId(lid);
            setWorkspaceMode("studio");
          }}
          onAfterResolve={async () => {
            await loadOverview();
            if (activePageId) {
              const refreshed = (await fetch(
                apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
              ).then((r) => r.json())) as Page;
              setActivePage(refreshed);
            }
          }}
          onOpenBookIntelligence={() => setActiveModal("intelligence")}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "intelligence" && (
        <BookIntelligenceModal
          t={t}
          lang={lang}
          activePageId={activePageId}
          onJumpLine={(pid, lid) => {
            setActivePageId(pid);
            setSelectedLineId(lid);
            setWorkspaceMode("studio");
          }}
          onAfterMutate={async (msg) => {
            await loadOverview();
            if (activePageId) {
              const refreshed = (await fetch(
                apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
              ).then((r) => r.json())) as Page;
              setActivePage(refreshed);
            }
            showNotice(msg);
          }}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "structure" && (
        <StructureModal
          t={t}
          lang={lang}
          activePageId={activePageId}
          initialTab={structureInitialTab}
          imageVersion={imageVersion}
          selectedModel={selectedModel}
          computeDevice={computeDevice}
          powerMode={powerMode}
          onJumpLine={(pid, lid) => {
            setActivePageId(pid);
            setSelectedLineId(lid);
          }}
          onRefreshPage={async () => {
            await loadOverview();
            if (activePageId) {
              const refreshed = (await fetch(
                apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)
              ).then((r) => r.json())) as Page;
              setActivePage(refreshed);
            }
          }}
          onGeometryChanged={async (updatedPage) => {
            setImageVersion((v) => v + 1);
            await loadOverview();
            if (updatedPage) {
              setActivePage(updatedPage);
            } else if (activePageId) {
              const resp = await fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`));
              if (resp.ok) {
                setActivePage((await resp.json()) as Page);
              }
            }
            if (activePageId) {
              const scanRes = await fetch(
                apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/scan-status`)
              );
              if (scanRes.ok) {
                setActiveScanStatus((await scanRes.json()) as PageScanStatus);
              }
            }
          }}
          onSpreadsSplit={async (res) => {
            await loadOverview();
            if (res.created_pages.length > 0 && activePageId && res.split_pages.includes(activePageId)) {
              setActivePageId(res.created_pages[0]);
            } else if (activePageId) {
              const resp = await fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`));
              if (resp.ok) {
                setActivePage((await resp.json()) as Page);
              }
            }
            showNotice(`${t.structSpreadsSplitDone}: ${res.split_pages.length} → ${res.created_pages.length}`);
          }}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "settings" && (
        <SettingsDrawer
          t={t}
          lang={lang}
          project={project}
          engines={engines}
          fontPreset={fontPreset}
          powerMode={powerMode}
          computeDevice={computeDevice}
          restoreScan={restoreScan}
          rubricPreprocess={rubricPreprocess}
          busy={busyAction !== null}
          onChangeFontPreset={setFontPreset}
          onChangePowerMode={setPowerMode}
          onChangeComputeDevice={setComputeDevice}
          onChangeRestoreScan={setRestoreScan}
          onChangeRubricPreprocess={setRubricPreprocess}
          onSaveProject={handleSaveProject}
          onNotify={showNotice}
          onReindex={handleReindex}
          onOpenModelCatalog={() => setActiveModal("models")}
          onOpenProcessingLog={() => setActiveModal("log")}
          onOpenUpdates={() => setActiveModal("updates")}
          updateAvailable={Boolean(updateInfo?.update_available)}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "models" && (
        <ModelCatalogModal
          t={t}
          lang={lang}
          engines={engines}
          selectedModel={selectedModel}
          busy={busyAction !== null}
          onSelectModel={(path, title) => {
            setSelectedModel(path);
            showNotice(`${t.catalogSelectedNotice} ${title ?? path.split("/").pop() ?? path}`);
            setActiveModal(null);
          }}
          onModelInstalled={(installedPath, title, localModels, registry) => {
            setEngines((prev) =>
              prev ? { ...prev, local_models: localModels, registry } : prev
            );
            setSelectedModel(installedPath);
            showNotice(`${t.catalogInstalledNotice} ${title}`);
          }}
          onCatalogRefreshed={(localModels, registry) => {
            setEngines((prev) =>
              prev ? { ...prev, local_models: localModels, registry } : prev
            );
          }}
          onUploadModel={handleUploadModel}
          onImportKraken={handleImportKraken}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "accuracy" && (
        <AccuracyModal
          t={t}
          lang={lang}
          engines={engines}
          activePageId={activePageId}
          selectedModel={selectedModel}
          powerMode={powerMode}
          onJumpLine={(pid, lid) => {
            setActivePageId(pid);
            setSelectedLineId(lid);
            setActiveModal(null);
          }}
          onOpenModelCatalog={() => setActiveModal("models")}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "shortcuts" && (
        <ShortcutsModal t={t} onClose={() => setActiveModal(null)} />
      )}

      {activeModal === "log" && (
        <ProcessingLogModal
          t={t}
          lang={lang}
          activePageId={activePageId}
          onClose={() => setActiveModal(null)}
        />
      )}

      {activeModal === "updates" && (
        <UpdateModal
          t={t}
          appVersion={appVersion}
          initialInfo={updateInfo}
          autoCheckEnabled={autoUpdateCheck}
          onToggleAutoCheck={(enabled) => {
            setAutoUpdateCheck(enabled);
            localStorage.setItem("typolith_auto_update_check", enabled ? "1" : "0");
          }}
          onUpdateInfo={(next) => {
            setUpdateInfo(next);
            localStorage.setItem("typolith_last_update_check_ts", String(Date.now()));
          }}
          onClose={() => setActiveModal(null)}
        />
      )}

      {pendingDeletePages.length > 0 && (
        <ConfirmDeletePagesModal
          pages={pendingDeletePages}
          busy={busyAction !== null}
          t={t}
          onConfirm={() => void handleDeletePages(pendingDeletePages.map((p) => p.id))}
          onClose={() => {
            if (busyAction === null) setPendingDeletePageIds(null);
          }}
        />
      )}

      <GlobalTooltip />
    </div>
  );
}
