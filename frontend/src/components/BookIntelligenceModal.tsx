import {
  AlertTriangle,
  BookOpenCheck,
  Check,
  CheckCircle2,
  ChevronDown,
  Contrast,
  Download,
  ExternalLink,
  FileUp,
  Loader2,
  MoonStar,
  RefreshCw,
  RotateCcw,
  Settings2,
  Sparkles,
  SpellCheck2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  BookAdapterStatusResponse,
  BookAnomaliesResponse,
  BookAnomalyItem,
  CanonicalApplyResponse,
  CanonicalCheckResponse,
  CanonicalDiffCategory,
  JournalOpSummary,
  LangCode,
  LiveJournalHistoryResponse,
  LiveRecalcApplyResponse,
  LiveRecalcPreviewResponse,
  LiveRecalcRollbackResponse,
  LiveRecalcTier,
} from "../types";
import { BookIntelWave2Panel } from "./BookIntelWave2Panel";
import { ModalFrame } from "./Modals";

type IntelTab = "recalc" | "anomalies" | "canonical";
type TierFilter = "all" | LiveRecalcTier;

interface BookIntelligenceModalProps {
  t: Messages;
  lang: LangCode;
  activePageId: string | null;
  onJumpLine: (pageId: string, lineId: string) => void;
  onAfterMutate: (message: string) => Promise<void>;
  onClose: () => void;
}

function formatElapsed(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

export function BookIntelligenceModal({
  t,
  lang,
  activePageId,
  onJumpLine,
  onAfterMutate,
  onClose,
}: BookIntelligenceModalProps) {
  const [tab, setTab] = useState<IntelTab>("recalc");
  const [showAdvancedIntel, setShowAdvancedIntel] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cropContrast, setCropContrast] = useState(false);
  const [cropInvert, setCropInvert] = useState(false);

  // Tab 1: Live Recalc
  const [recalcLoading, setRecalcLoading] = useState(true);
  const [recalcApplying, setRecalcApplying] = useState(false);
  const [recalcData, setRecalcData] = useState<LiveRecalcPreviewResponse | null>(null);
  const [tierFilter, setTierFilter] = useState<TierFilter>("all");
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set());
  const [undoAvailable, setUndoAvailable] = useState(false);
  const [journalOps, setJournalOps] = useState<JournalOpSummary[]>([]);
  const [selectedRollbackOpId, setSelectedRollbackOpId] = useState<string>("");
  const [profileBusy, setProfileBusy] = useState(false);
  const [adapterStatus, setAdapterStatus] = useState<BookAdapterStatusResponse | null>(null);
  const [adaptRunning, setAdaptRunning] = useState(false);
  const profileInputRef = useRef<HTMLInputElement | null>(null);

  // Tab 2: Book Anomalies
  const [anomaliesLoading, setAnomaliesLoading] = useState(false);
  const [anomaliesData, setAnomaliesData] = useState<BookAnomaliesResponse | null>(null);
  const [anomaliesFetched, setAnomaliesFetched] = useState(false);
  const [replacingWord, setReplacingWord] = useState<string | null>(null);
  const [confirmAnomalyWord, setConfirmAnomalyWord] = useState<string | null>(null);

  // Tab 3: Canonical Check
  const [canonText, setCanonText] = useState("");
  const [canonScope, setCanonScope] = useState<"all" | "page">("all");
  const [canonLoading, setCanonLoading] = useState(false);
  const [canonApplying, setCanonApplying] = useState(false);
  const [canonData, setCanonData] = useState<CanonicalCheckResponse | null>(null);
  const [canonCat, setCanonCat] = useState<CanonicalDiffCategory>("ocr_typo");
  const [canonSelectedIds, setCanonSelectedIds] = useState<Set<string>>(() => new Set());
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const filterCss = [
    cropContrast ? "contrast(1.45) brightness(1.05)" : "",
    cropInvert ? "invert(1) hue-rotate(180deg)" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const loadAdapterStatus = useCallback(async () => {
    try {
      const res = await fetch(apiUrl("/api/project/book-adapter"));
      if (res.ok) {
        const data = (await res.json()) as BookAdapterStatusResponse;
        setAdapterStatus(data);
      }
    } catch {
      // Optional indicator: leave silent if endpoint or model is unavailable
    }
  }, []);

  const loadPreview = useCallback(async () => {
    setRecalcLoading(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/live-intelligence/preview"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ min_confidence: 0.72, max_proposals: 400 }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as LiveRecalcPreviewResponse;
      setRecalcData(data);
      setUndoAvailable(data.summary.undo_available);
      setSelectedIds(new Set());
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setRecalcLoading(false);
    }
  }, [lang]);

  const loadJournalHistory = useCallback(async () => {
    try {
      const res = await fetch(
        apiUrl("/api/project/live-intelligence/history?limit=25&include_rolled_back=false")
      );
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as LiveJournalHistoryResponse;
      setJournalOps(data.ops);
      setSelectedRollbackOpId((prev) =>
        prev && data.ops.some((op) => op.op_id === prev) ? prev : data.ops[0]?.op_id ?? ""
      );
    } catch {
      // Optional indicator: leave silent if history is unavailable
    }
  }, [lang]);

  useEffect(() => {
    void loadPreview();
    void loadAdapterStatus();
    void loadJournalHistory();
  }, [loadPreview, loadAdapterStatus, loadJournalHistory]);

  useEffect(() => {
    setConfirmAnomalyWord(null);
  }, [tab]);

  const handleSaveProfile = useCallback(async () => {
    if (profileBusy) return;
    setProfileBusy(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/live-intelligence/profile/export"));
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as { name?: string };
      const slug = (data.name || "book").replace(/[^A-Za-z0-9._-]+/g, "_");
      const blob = new Blob([JSON.stringify(data, null, 2)], {
        type: "application/json;charset=utf-8",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${slug}-font-profile.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setProfileBusy(false);
    }
  }, [profileBusy, lang]);

  const handleAttachProfileFile = useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      const f = e.target.files?.[0];
      e.target.value = "";
      if (!f || profileBusy) return;
      setProfileBusy(true);
      setError(null);
      try {
        const parsed = JSON.parse(await f.text()) as Record<string, unknown>;
        const res = await fetch(apiUrl("/api/project/live-intelligence/profile/attach"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(parsed),
        });
        if (!res.ok) throw await extractApiError(res, lang, "clusters");
        const attachedRes = (await res.json()) as {
          attached_profile?: { name?: string; word_rules_count?: number; char_confusions_count?: number } | null;
        };
        await loadPreview();
        const pname = attachedRes.attached_profile?.name ?? f.name;
        const msg =
          lang === "ru"
            ? `Профиль «${pname}» подключён`
            : `Profile “${pname}” attached`;
        await onAfterMutate(msg);
      } catch (err) {
        setError(formatUserError(err, lang, "clusters"));
      } finally {
        setProfileBusy(false);
      }
    },
    [profileBusy, lang, loadPreview, onAfterMutate]
  );

  const handleClearProfile = useCallback(async () => {
    if (profileBusy) return;
    setProfileBusy(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/live-intelligence/profile"), {
        method: "DELETE",
      });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      await loadPreview();
      const msg = lang === "ru" ? "Профиль типографии отключён" : "Typography profile detached";
      await onAfterMutate(msg);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setProfileBusy(false);
    }
  }, [profileBusy, lang, loadPreview, onAfterMutate]);

  const handleRunStage2Adapt = useCallback(async () => {
    if (adaptRunning) return;
    setAdaptRunning(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/self-adapt"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ train_optical: true, train_lm: true, refine_flagged: true }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      await loadAdapterStatus();
      await loadPreview();
      const msg =
        lang === "ru"
          ? "Адаптация шрифта и доуточнение книги завершены"
          : "Font adaptation and book refinement complete";
      await onAfterMutate(msg);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setAdaptRunning(false);
    }
  }, [adaptRunning, lang, loadAdapterStatus, loadPreview, onAfterMutate]);

  const loadAnomalies = useCallback(async () => {
    setAnomaliesLoading(true);
    setConfirmAnomalyWord(null);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/live-intelligence/anomalies?limit=100"));
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as BookAnomaliesResponse;
      setAnomaliesData(data);
      setAnomaliesFetched(true);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setAnomaliesLoading(false);
    }
  }, [lang]);

  useEffect(() => {
    if (tab === "anomalies" && !anomaliesFetched && !anomaliesLoading) {
      void loadAnomalies();
    }
  }, [tab, anomaliesFetched, anomaliesLoading, loadAnomalies]);

  const visibleProposals = useMemo(() => {
    if (!recalcData) return [];
    if (tierFilter === "all") return recalcData.proposals;
    return recalcData.proposals.filter((p) => p.tier === tierFilter);
  }, [recalcData, tierFilter]);

  const selectedVisibleCount = useMemo(
    () => visibleProposals.filter((p) => selectedIds.has(p.proposal_id)).length,
    [visibleProposals, selectedIds]
  );

  const toggleProposalId = useCallback((pid: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(pid)) next.delete(pid);
      else next.add(pid);
      return next;
    });
  }, []);

  const handleToggleAllVisible = useCallback(() => {
    const allSelected =
      visibleProposals.length > 0 && visibleProposals.every((p) => selectedIds.has(p.proposal_id));
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (allSelected) {
        for (const p of visibleProposals) next.delete(p.proposal_id);
      } else {
        for (const p of visibleProposals) next.add(p.proposal_id);
      }
      return next;
    });
  }, [visibleProposals, selectedIds]);

  const handleApplyRecalc = useCallback(async () => {
    const chosen = visibleProposals
      .filter((p) => selectedIds.has(p.proposal_id))
      .map((p) => p.proposal_id);
    if (chosen.length === 0 || recalcApplying) return;
    setRecalcApplying(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/live-intelligence/apply"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          proposal_ids: chosen,
          min_confidence: 0.72,
          normalize_utn41: true,
          expected_fingerprints: recalcData?.page_fingerprints,
        }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as LiveRecalcApplyResponse;
      setUndoAvailable(data.undo_available);
      await loadPreview();
      await loadJournalHistory();
      const msg =
        lang === "ru"
          ? `Применено правок: ${data.applied_proposals} (строк: ${data.lines_changed})`
          : `Applied fixes: ${data.applied_proposals} (${data.lines_changed} lines)`;
      await onAfterMutate(msg);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setRecalcApplying(false);
    }
  }, [
    visibleProposals,
    selectedIds,
    recalcApplying,
    recalcData,
    lang,
    loadPreview,
    loadJournalHistory,
    onAfterMutate,
  ]);

  const handleRollback = useCallback(
    async (explicitOpId?: string) => {
      if (recalcApplying) return;
      const targetOpId = explicitOpId ?? (selectedRollbackOpId || undefined);
      setRecalcApplying(true);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/live-intelligence/rollback"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(targetOpId ? { op_id: targetOpId } : {}),
        });
        if (!res.ok) throw await extractApiError(res, lang, "clusters");
        const data = (await res.json()) as LiveRecalcRollbackResponse;
        setUndoAvailable(data.undo_available);
        await loadPreview();
        await loadJournalHistory();
        const msg =
          lang === "ru"
            ? `Откат выполнен: восстановлено строк ${data.lines_restored}`
            : `Rolled back ${data.lines_restored} lines`;
        await onAfterMutate(msg);
      } catch (err) {
        setError(formatUserError(err, lang, "clusters"));
      } finally {
        setRecalcApplying(false);
      }
    },
    [recalcApplying, selectedRollbackOpId, lang, loadPreview, loadJournalHistory, onAfterMutate]
  );

  const handleReplaceAnomaly = useCallback(
    async (item: BookAnomalyItem) => {
      if (!item.suggested_fix || replacingWord) return;
      setReplacingWord(item.word);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/clusters/apply"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_word: item.word,
            replacement: item.suggested_fix,
            include_verified: false,
            mark_verified: false,
          }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "clusters");
        const data = (await res.json()) as { occurrences_replaced: number; lines_changed: number };
        await loadAnomalies();
        await loadJournalHistory();
        const msg =
          lang === "ru"
            ? `${item.word} → ${item.suggested_fix}: замен ${data.occurrences_replaced}`
            : `${item.word} → ${item.suggested_fix}: replaced ${data.occurrences_replaced}`;
        await onAfterMutate(msg);
      } catch (err) {
        setError(formatUserError(err, lang, "clusters"));
      } finally {
        setReplacingWord(null);
        setConfirmAnomalyWord(null);
      }
    },
    [replacingWord, lang, loadAnomalies, loadJournalHistory, onAfterMutate]
  );

  const handleUploadCanonFile = useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      const f = e.target.files?.[0];
      e.target.value = "";
      if (!f) return;
      try {
        const text = await f.text();
        setCanonText(text);
      } catch (err) {
        setError(formatUserError(err, lang, "clusters"));
      }
    },
    [lang]
  );

  const handleRunCanonical = useCallback(async () => {
    if (!canonText.trim() || canonLoading) return;
    setCanonLoading(true);
    setError(null);
    try {
      const payload = {
        canonical_text: canonText,
        page_ids: canonScope === "page" && activePageId ? [activePageId] : null,
        include_non_body: false,
      };
      const res = await fetch(apiUrl("/api/project/canonical-check"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as CanonicalCheckResponse;
      setCanonData(data);
      setCanonSelectedIds(new Set());
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setCanonLoading(false);
    }
  }, [canonText, canonLoading, canonScope, activePageId, lang]);

  const handleApplyCanonical = useCallback(async () => {
    if (!canonData || canonApplying) return;
    const fixes = canonData.items
      .filter((it) => it.category === "ocr_typo" && it.can_apply && canonSelectedIds.has(it.item_id))
      .map((it) => ({
        page_id: it.page_id,
        line_id: it.line_id,
        start: it.start,
        end: it.end,
        expected_original: it.book_word,
        replacement: it.canonical_word,
      }));
    if (fixes.length === 0) return;

    const chosenIds = canonData.items
      .filter((it) => it.category === "ocr_typo" && it.can_apply && canonSelectedIds.has(it.item_id))
      .map((it) => it.item_id);

    setCanonApplying(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/canonical-check/apply"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(
          canonData.report_id
            ? {
                item_ids: chosenIds,
                report_id: canonData.report_id,
                expected_fingerprints: canonData.page_fingerprints,
                normalize_utn41: true,
              }
            : {
                fixes,
                expected_fingerprints: canonData.page_fingerprints,
                normalize_utn41: true,
              }
        ),
      });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as CanonicalApplyResponse;
      setUndoAvailable(data.undo_available);
      await handleRunCanonical();
      await loadJournalHistory();
      const msg =
        lang === "ru"
          ? `Исправлено по канону: ${data.applied_fixes} (строк: ${data.lines_changed})`
          : `Applied canonical fixes: ${data.applied_fixes} (${data.lines_changed} lines)`;
      await onAfterMutate(msg);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setCanonApplying(false);
    }
  }, [
    canonData,
    canonApplying,
    canonSelectedIds,
    lang,
    handleRunCanonical,
    loadJournalHistory,
    onAfterMutate,
  ]);

  const handleExportCanonical = useCallback(
    async (fmt: "markdown" | "tsv") => {
      if (!canonText.trim()) return;
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/canonical-check"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            canonical_text: canonText,
            page_ids: canonScope === "page" && activePageId ? [activePageId] : null,
            include_non_body: false,
            export_format: fmt,
          }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "clusters");
        const data = (await res.json()) as CanonicalCheckResponse;
        const content = data.exported ?? "";
        const blob = new Blob([content], {
          type: fmt === "tsv" ? "text/tab-separated-values;charset=utf-8" : "text/markdown;charset=utf-8",
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = fmt === "tsv" ? "canonical-apparatus.tsv" : "canonical-apparatus.md";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      } catch (err) {
        setError(formatUserError(err, lang, "clusters"));
      }
    },
    [canonText, canonScope, activePageId, lang]
  );

  const canonCatItems = useMemo(() => {
    if (!canonData) return [];
    return canonData.items.filter((it) => it.category === canonCat);
  }, [canonData, canonCat]);

  const applicableCanonItems = useMemo(
    () => canonCatItems.filter((it) => it.category === "ocr_typo" && it.can_apply),
    [canonCatItems]
  );

  const selectedCanonCount = useMemo(
    () => applicableCanonItems.filter((it) => canonSelectedIds.has(it.item_id)).length,
    [applicableCanonItems, canonSelectedIds]
  );

  const allCanonSelected = useMemo(
    () =>
      applicableCanonItems.length > 0 &&
      applicableCanonItems.every((it) => canonSelectedIds.has(it.item_id)),
    [applicableCanonItems, canonSelectedIds]
  );

  const handleToggleAllCanon = useCallback(() => {
    setCanonSelectedIds((prev) => {
      const next = new Set(prev);
      if (allCanonSelected) {
        for (const it of applicableCanonItems) next.delete(it.item_id);
      } else {
        for (const it of applicableCanonItems) next.add(it.item_id);
      }
      return next;
    });
  }, [allCanonSelected, applicableCanonItems]);

  const selectedOp = useMemo(
    () => journalOps.find((op) => op.op_id === selectedRollbackOpId) ?? null,
    [journalOps, selectedRollbackOpId]
  );

  const formatJournalOpLabel = useCallback(
    (op: JournalOpSummary): string => {
      const originLabel =
        op.origin === "live"
          ? t.intelOriginLive
          : op.origin === "canon"
            ? t.intelOriginCanon
            : op.origin === "lexicon"
              ? t.intelOriginLexicon
              : op.origin === "quick"
                ? t.intelOriginQuick
                : op.origin === "user"
                  ? t.intelOriginUser
                  : op.origin;
      const hhmm = op.created_at && op.created_at.length >= 16 ? op.created_at.slice(11, 16) : "";
      const unit = lang === "ru" ? "стр." : "ln";
      return `${originLabel} · ${op.lines_count} ${unit}${hhmm ? ` · ${hhmm}` : ""}`;
    },
    [t, lang]
  );

  return (
    <ModalFrame title={t.intelTitle} subtitle={t.intelSub} onClose={onClose} wide>
      <div className="bi-modal">
        <div className="bi-tabs-bar">
          <div className="bi-tabs">
            <button
              type="button"
              className={tab === "recalc" ? "bi-tab active" : "bi-tab"}
              onClick={() => setTab("recalc")}
            >
              <Sparkles size={14} />
              <span>{t.intelTabRecalc}</span>
              {recalcData && (
                <span className="bi-tab-count mono-num">{recalcData.summary.proposals_count}</span>
              )}
            </button>
            <button
              type="button"
              className={tab === "anomalies" ? "bi-tab active" : "bi-tab"}
              onClick={() => setTab("anomalies")}
            >
              <SpellCheck2 size={14} />
              <span>{t.intelTabAnomalies}</span>
              {anomaliesData && (
                <span className="bi-tab-count mono-num">{anomaliesData.total_matched}</span>
              )}
            </button>
            <button
              type="button"
              className={tab === "canonical" ? "bi-tab active" : "bi-tab"}
              onClick={() => setTab("canonical")}
            >
              <BookOpenCheck size={14} />
              <span>{t.intelTabCanonical}</span>
            </button>
          </div>

          <div className="bi-crop-toggles">
            <button
              type="button"
              className={cropContrast ? "btn-ghost btn-xs is-active" : "btn-ghost btn-xs"}
              onClick={() => setCropContrast((v) => !v)}
              data-tooltip={t.cropContrast}
            >
              <Contrast size={13} />
            </button>
            <button
              type="button"
              className={cropInvert ? "btn-ghost btn-xs is-active" : "btn-ghost btn-xs"}
              onClick={() => setCropInvert((v) => !v)}
              data-tooltip={t.cropInvert}
            >
              <MoonStar size={13} />
            </button>
          </div>
        </div>

        {error && <div className="clusters-error-banner">{error}</div>}

        {tab === "recalc" && (
          <div className="bi-panel">
            <BookIntelWave2Panel
              section="primary"
              lang={lang}
              onJumpLine={onJumpLine}
              onClose={onClose}
              onError={setError}
            />

            {recalcData && (
              <>
                <div className="bi-summary-strip mono-num">
                  <div className="bi-stat">
                    <span className="bi-stat-label">{t.intelEditedLines}</span>
                    <strong className="bi-stat-val">
                      {recalcData.summary.edited_lines} / {recalcData.summary.verified_lines}
                    </strong>
                  </div>
                  <div className="bi-stat">
                    <span className="bi-stat-label">{t.intelWordRules}</span>
                    <strong className="bi-stat-val">{recalcData.summary.word_rules_count}</strong>
                  </div>
                  <div className="bi-stat">
                    <span className="bi-stat-label">{t.intelCacheLines}</span>
                    <strong className="bi-stat-val">{recalcData.summary.pass1_cache_lines}</strong>
                  </div>
                  <div className="bi-stat">
                    <span className="bi-stat-label">{t.intelRecalcTime}</span>
                    <strong className="bi-stat-val">{formatElapsed(recalcData.elapsed_ms)}</strong>
                  </div>
                </div>

                {recalcData.char_confusions.length > 0 && (
                  <div className="bi-confusions-row">
                    <span className="hyp-tag">{t.intelFontConfusions}:</span>
                    {recalcData.char_confusions.slice(0, 8).map((c) => (
                      <span
                        key={`${c.src}->${c.dst}`}
                        className="bi-confusion-pill archival-text"
                      >
                        {c.src} → {c.dst}{" "}
                        <em className="mono-num">({c.count}×)</em>
                      </span>
                    ))}
                  </div>
                )}

                <div className="bi-actions-bar">
                  <div className="bi-tier-pills">
                    {(
                      [
                        { id: "all", label: t.intelTierAll, count: recalcData.summary.proposals_count },
                        {
                          id: "user_word_rule",
                          label: t.intelTierUserRule,
                          count: recalcData.summary.by_tier.user_word_rule ?? 0,
                        },
                        {
                          id: "lattice_rescore",
                          label: t.intelTierLattice,
                          count: recalcData.summary.by_tier.lattice_rescore ?? 0,
                        },
                        {
                          id: "font_confusion_lexicon",
                          label: t.intelTierFontConfusion,
                          count: recalcData.summary.by_tier.font_confusion_lexicon ?? 0,
                        },
                      ] as const
                    ).map((pill) => (
                      <button
                        key={pill.id}
                        type="button"
                        className={tierFilter === pill.id ? "filter-pill active" : "filter-pill"}
                        onClick={() => setTierFilter(pill.id)}
                      >
                        {pill.label} ({pill.count})
                      </button>
                    ))}
                  </div>

                  <div className="bi-action-btns">
                    {visibleProposals.length > 0 && (
                      <button
                        type="button"
                        className="btn-ghost btn-xs"
                        onClick={handleToggleAllVisible}
                      >
                        {visibleProposals.every((p) => selectedIds.has(p.proposal_id))
                          ? t.intelClearSelection
                          : t.intelSelectAll}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn-secondary btn-sm"
                      disabled={recalcLoading || recalcApplying}
                      onClick={() => void loadPreview()}
                    >
                      {recalcLoading ? (
                        <Loader2 size={13} className="spin" />
                      ) : (
                        <RefreshCw size={13} />
                      )}
                      <span>{t.intelRecalcBtn}</span>
                    </button>
                    {undoAvailable && (
                      <button
                        type="button"
                        className="btn-secondary btn-sm"
                        disabled={recalcApplying}
                        onClick={() => void handleRollback()}
                        title={t.intelRollbackBtn}
                      >
                        <RotateCcw size={13} />
                        <span>{t.intelRollbackBtnShort}</span>
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn-primary btn-sm"
                      disabled={selectedVisibleCount === 0 || recalcApplying}
                      onClick={() => void handleApplyRecalc()}
                    >
                      {recalcApplying ? (
                        <Loader2 size={13} className="spin" />
                      ) : (
                        <Check size={13} />
                      )}
                      <span>
                        {t.intelApplySelectedBtn} ({selectedVisibleCount})
                      </span>
                    </button>
                  </div>
                </div>
              </>
            )}

            {recalcLoading && !recalcData ? (
              <div className="qr-done-state">
                <Loader2 size={24} className="spin" />
              </div>
            ) : visibleProposals.length === 0 ? (
              <div className="qr-done-state">
                <CheckCircle2 size={32} className="text-verified" />
                <h3>{t.intelRecalcEmptyTitle}</h3>
                <p className="muted bi-empty-sub">{t.intelRecalcEmptySub}</p>
              </div>
            ) : (
              <div className="bi-list">
                {visibleProposals.map((p) => {
                  const checked = selectedIds.has(p.proposal_id);
                  return (
                    <div
                      key={p.proposal_id}
                      className={checked ? "bi-card selected" : "bi-card"}
                    >
                      <label className="bi-card-check">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleProposalId(p.proposal_id)}
                        />
                      </label>
                      <div className="bi-crop-box">
                        <img
                          src={apiUrl(p.word_crop_url)}
                          alt={p.original}
                          className="bi-crop-img"
                          loading="lazy"
                          decoding="async"
                          style={filterCss ? { filter: filterCss } : undefined}
                          onError={(e) => {
                            e.currentTarget.style.display = "none";
                          }}
                        />
                      </div>
                      <div className="bi-card-body">
                        <div className="bi-card-top">
                          <div className="bi-diff archival-text">
                            <span className="bi-word-old">{p.original}</span>
                            <span className="bi-arrow">→</span>
                            <span className="bi-word-new">{p.replacement}</span>
                          </div>
                          <div className="bi-card-meta mono-num">
                            <span className="bi-conf-badge">
                              {Math.round(p.confidence * 100)}%
                            </span>
                            <span className="muted">
                              p.{p.page_index + 1} · {p.line_id}
                            </span>
                          </div>
                        </div>
                        <div className="bi-line-preview archival-text">{p.line_before}</div>
                        <div className="bi-card-foot">
                          <span className="bi-reason-tag">{p.reason_detail}</span>
                          <button
                            type="button"
                            className="btn-ghost btn-xs"
                            onClick={() => {
                              onJumpLine(p.page_id, p.line_id);
                              onClose();
                            }}
                          >
                            <ExternalLink size={12} />
                            <span>{t.intelOpenLine}</span>
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <button
              type="button"
              className="collapsible-adv-btn"
              aria-expanded={showAdvancedIntel}
              onClick={() => setShowAdvancedIntel((v) => !v)}
            >
              <span className="collapsible-adv-title">
                <Settings2 size={14} />
                <span>{t.intelAdvancedSectionTitle}</span>
              </span>
              <ChevronDown
                size={14}
                style={{
                  transform: showAdvancedIntel ? "rotate(180deg)" : undefined,
                  transition: "transform 140ms ease",
                }}
              />
            </button>
            <div
              className={showAdvancedIntel ? "smooth-collapse is-open" : "smooth-collapse"}
              aria-hidden={!showAdvancedIntel}
              inert={!showAdvancedIntel ? true : undefined}
            >
              <div className="smooth-collapse-inner">
                <div className="collapsible-adv-body">
                  {recalcData && (
                    <div className="intel-profile-bar">
                      <div className="intel-bar-info">
                        <span className="hyp-tag">{t.intelProfileLabel}:</span>
                        {recalcData.summary.attached_profile ? (
                          <span className="bi-confusion-pill">
                            {t.intelProfileAttachedHint}:{" "}
                            <strong>{recalcData.summary.attached_profile.name}</strong>
                            <em className="mono-num">
                              ({recalcData.summary.attached_profile.word_rules_count}/
                              {recalcData.summary.attached_profile.char_confusions_count})
                            </em>
                          </span>
                        ) : (
                          <span className="muted intel-bar-sub">—</span>
                        )}
                      </div>
                      <div className="bi-inline-actions">
                        <input
                          ref={profileInputRef}
                          type="file"
                          accept=".json"
                          className="sr-only"
                          onChange={(e) => void handleAttachProfileFile(e)}
                        />
                        <button
                          type="button"
                          className="btn-secondary btn-xs"
                          disabled={profileBusy}
                          onClick={() => void handleSaveProfile()}
                        >
                          <Download size={12} />
                          <span>{t.intelProfileSaveBtn}</span>
                        </button>
                        <button
                          type="button"
                          className="btn-secondary btn-xs"
                          disabled={profileBusy}
                          onClick={() => profileInputRef.current?.click()}
                        >
                          <FileUp size={12} />
                          <span>{t.intelProfileLoadBtn}</span>
                        </button>
                        {recalcData.summary.attached_profile && (
                          <button
                            type="button"
                            className="btn-ghost btn-xs"
                            disabled={profileBusy}
                            onClick={() => void handleClearProfile()}
                          >
                            <span>{t.intelProfileDetachBtn}</span>
                          </button>
                        )}
                      </div>
                    </div>
                  )}

                  {adapterStatus && (
                    <div className="intel-stage2-bar">
                      <div className="intel-bar-info">
                        <span className="hyp-tag">{t.intelStage2Title}</span>
                        <span className="mono-num intel-stage2-meter">
                          {adapterStatus.verified_lines} / {adapterStatus.min_verified_lines}
                        </span>
                        {adapterStatus.exists && adapterStatus.enabled ? (
                          <span className="bi-conf-badge">
                            {t.intelStage2ActiveBadge}
                            {adapterStatus.cer_delta_pct !== null
                              ? ` (${adapterStatus.cer_delta_pct >= 0 ? "-" : "+"}${Math.abs(adapterStatus.cer_delta_pct).toFixed(2)}%)`
                              : ""}
                          </span>
                        ) : (
                          <span className="muted intel-bar-sub">
                            {adapterStatus.ready_to_train
                              ? t.intelStage2ReadyHint
                              : t.intelStage2NeedMoreHint}
                          </span>
                        )}
                      </div>
                      <button
                        type="button"
                        className="btn-secondary btn-xs"
                        disabled={!adapterStatus.ready_to_train || adaptRunning}
                        onClick={() => void handleRunStage2Adapt()}
                      >
                        {adaptRunning ? (
                          <Loader2 size={12} className="spin" />
                        ) : (
                          <Sparkles size={12} />
                        )}
                        <span>
                          {adaptRunning ? t.intelStage2Running : t.intelStage2TrainBtn}
                        </span>
                      </button>
                    </div>
                  )}

                  <BookIntelWave2Panel
                    section="advanced"
                    lang={lang}
                    onJumpLine={onJumpLine}
                    onClose={onClose}
                    onError={setError}
                  />

                  {journalOps.length > 0 && (
                    <div className="bi-rollback-group">
                      <select
                        className="bi-rollback-select"
                        aria-label={t.intelRollbackSelectLabel}
                        disabled={recalcApplying}
                        value={selectedRollbackOpId}
                        onChange={(e) => setSelectedRollbackOpId(e.target.value)}
                      >
                        {journalOps.map((op) => (
                          <option key={op.op_id} value={op.op_id}>
                            {formatJournalOpLabel(op)}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        className="btn-secondary btn-sm"
                        disabled={recalcApplying}
                        onClick={() => void handleRollback()}
                        title={selectedOp ? formatJournalOpLabel(selectedOp) : t.intelRollbackBtn}
                      >
                        <RotateCcw size={13} />
                        <span>{t.intelRollbackBtnShort}</span>
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === "anomalies" && (
          <div className="bi-panel">
            <div className="bi-actions-bar">
              <div className="muted mono-num">
                {anomaliesData
                  ? `${anomaliesData.total_matched} · ${formatElapsed(anomaliesData.elapsed_ms)}`
                  : ""}
              </div>
              <button
                type="button"
                className="btn-secondary btn-sm"
                disabled={anomaliesLoading}
                onClick={() => void loadAnomalies()}
              >
                {anomaliesLoading ? (
                  <Loader2 size={13} className="spin" />
                ) : (
                  <RefreshCw size={13} />
                )}
                <span>{t.intelAnomaliesRefresh}</span>
              </button>
            </div>

            {anomaliesLoading && !anomaliesData ? (
              <div className="qr-done-state">
                <Loader2 size={24} className="spin" />
              </div>
            ) : !anomaliesData || anomaliesData.anomalies.length === 0 ? (
              <div className="qr-done-state">
                <CheckCircle2 size={32} className="text-verified" />
                <p className="muted">{t.intelAnomaliesEmpty}</p>
              </div>
            ) : (
              <div className="bi-list">
                {anomaliesData.anomalies.map((item) => {
                  const occ = item.occurrences[0] ?? null;
                  return (
                    <div key={item.word} className="bi-card">
                      {occ && (
                        <div className="bi-crop-box">
                          <img
                            src={apiUrl(occ.word_crop_url)}
                            alt={item.word}
                            className="bi-crop-img"
                            loading="lazy"
                            decoding="async"
                            style={filterCss ? { filter: filterCss } : undefined}
                            onError={(e) => {
                              e.currentTarget.style.display = "none";
                            }}
                          />
                        </div>
                      )}
                      <div className="bi-card-body">
                        <div className="bi-card-top">
                          <div className="bi-diff archival-text">
                            <span className="bi-word-old">{item.word}</span>
                            {item.suggested_fix && (
                              <>
                                <span className="bi-arrow">→</span>
                                <span className="bi-word-new">{item.suggested_fix}</span>
                              </>
                            )}
                          </div>
                          <div className="bi-card-meta mono-num">
                            <span>
                              {item.count}× {t.intelAnomaliesRareLabel}
                            </span>
                            {item.suggested_count !== null && (
                              <span className="muted">
                                ({t.intelAnomaliesBookFreq}: {item.suggested_count}×)
                              </span>
                            )}
                          </div>
                        </div>
                        {occ && (
                          <div className="bi-line-preview archival-text">{occ.line_text}</div>
                        )}
                        <div className="bi-card-foot">
                          <div className="bi-tags-inline">
                            {item.matched_font_confusion && (
                              <span className="bi-confusion-pill archival-text">
                                {item.matched_font_confusion}
                              </span>
                            )}
                            {item.reasons.slice(0, 2).map((r) => (
                              <span key={r} className="bi-reason-tag">
                                {r}
                              </span>
                            ))}
                          </div>
                          <div className="bi-inline-actions">
                            {occ && (
                              <button
                                type="button"
                                className="btn-ghost btn-xs"
                                onClick={() => {
                                  onJumpLine(occ.page_id, occ.line_id);
                                  onClose();
                                }}
                              >
                                <ExternalLink size={12} />
                                <span>{t.intelOpenLine}</span>
                              </button>
                            )}
                            {item.suggested_fix &&
                              (confirmAnomalyWord === item.word ? (
                                <>
                                  <button
                                    type="button"
                                    className="btn-primary btn-xs"
                                    disabled={replacingWord === item.word}
                                    onClick={() => void handleReplaceAnomaly(item)}
                                  >
                                    {replacingWord === item.word ? (
                                      <Loader2 size={12} className="spin" />
                                    ) : (
                                      <Check size={12} />
                                    )}
                                    <span>
                                      {t.intelAnomaliesConfirmBtn} ({item.count}×)
                                    </span>
                                  </button>
                                  <button
                                    type="button"
                                    className="btn-ghost btn-xs"
                                    disabled={replacingWord === item.word}
                                    onClick={() => setConfirmAnomalyWord(null)}
                                  >
                                    <span>{t.intelAnomaliesCancelBtn}</span>
                                  </button>
                                </>
                              ) : (
                                <button
                                  type="button"
                                  className="btn-primary btn-xs"
                                  disabled={replacingWord === item.word}
                                  onClick={() => setConfirmAnomalyWord(item.word)}
                                >
                                  <Check size={12} />
                                  <span>{t.intelAnomaliesReplaceBtn}</span>
                                </button>
                              ))}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {tab === "canonical" && (
          <div className="bi-panel">
            <div className="bi-canon-input-box">
              <div className="bi-canon-head">
                <span className="hyp-tag">{t.intelCanonTextareaLabel}</span>
                <div className="bi-inline-actions">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".txt,.md,.text"
                    className="sr-only"
                    onChange={(e) => void handleUploadCanonFile(e)}
                  />
                  <button
                    type="button"
                    className="btn-secondary btn-xs"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <FileUp size={13} />
                    <span>{t.intelCanonUploadBtn}</span>
                  </button>
                  <button
                    type="button"
                    className={canonScope === "all" ? "filter-pill active" : "filter-pill"}
                    onClick={() => setCanonScope("all")}
                  >
                    {t.intelCanonScopeAll}
                  </button>
                  <button
                    type="button"
                    className={canonScope === "page" ? "filter-pill active" : "filter-pill"}
                    disabled={!activePageId}
                    onClick={() => setCanonScope("page")}
                  >
                    {t.intelCanonScopePage}
                  </button>
                  <button
                    type="button"
                    className="btn-primary btn-sm"
                    disabled={!canonText.trim() || canonLoading}
                    onClick={() => void handleRunCanonical()}
                  >
                    {canonLoading ? (
                      <Loader2 size={13} className="spin" />
                    ) : (
                      <BookOpenCheck size={13} />
                    )}
                    <span>{t.intelCanonRunBtn}</span>
                  </button>
                </div>
              </div>
              <textarea
                className="bi-canon-textarea archival-text"
                rows={4}
                value={canonText}
                onChange={(e) => setCanonText(e.target.value)}
                placeholder={t.intelCanonPlaceholder}
              />
            </div>

            {canonData && (
              <>
                <div className="bi-actions-bar">
                  <div className="bi-tier-pills">
                    <span className="bi-coverage-pill mono-num">
                      {t.intelCanonCoverage}: <strong>{canonData.alignment_coverage_pct}%</strong>
                    </span>
                    <button
                      type="button"
                      className={canonCat === "ocr_typo" ? "filter-pill active" : "filter-pill"}
                      onClick={() => setCanonCat("ocr_typo")}
                    >
                      {t.intelCanonCatOcr} ({canonData.counts.ocr_typo ?? 0})
                    </button>
                    <button
                      type="button"
                      className={canonCat === "ortho_variant" ? "filter-pill active" : "filter-pill"}
                      onClick={() => setCanonCat("ortho_variant")}
                    >
                      {t.intelCanonCatOrtho} ({canonData.counts.ortho_variant ?? 0})
                    </button>
                    <button
                      type="button"
                      className={
                        canonCat === "textual_variant" ? "filter-pill active" : "filter-pill"
                      }
                      onClick={() => setCanonCat("textual_variant")}
                    >
                      {t.intelCanonCatTextual} ({canonData.counts.textual_variant ?? 0})
                    </button>
                  </div>

                  <div className="bi-action-btns">
                    {canonCat === "ocr_typo" && applicableCanonItems.length > 0 && (
                      <>
                        <button
                          type="button"
                          className="btn-ghost btn-xs"
                          onClick={handleToggleAllCanon}
                        >
                          {allCanonSelected ? t.intelClearSelection : t.intelSelectAll}
                        </button>
                        {undoAvailable && (
                          <button
                            type="button"
                            className="btn-secondary btn-xs"
                            disabled={canonApplying}
                            onClick={() => void handleRollback()}
                            title={selectedOp ? formatJournalOpLabel(selectedOp) : t.intelCanonUndoBtn}
                          >
                            <RotateCcw size={12} />
                            <span>{t.intelCanonUndoBtn}</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn-primary btn-xs"
                          disabled={selectedCanonCount === 0 || canonApplying}
                          onClick={() => void handleApplyCanonical()}
                        >
                          {canonApplying ? (
                            <Loader2 size={12} className="spin" />
                          ) : (
                            <Check size={12} />
                          )}
                          <span>
                            {t.intelCanonApplyBtn} ({selectedCanonCount})
                          </span>
                        </button>
                      </>
                    )}
                    {canonCat === "textual_variant" && (
                      <>
                        <button
                          type="button"
                          className="btn-secondary btn-xs"
                          onClick={() => void handleExportCanonical("markdown")}
                        >
                          <Download size={12} />
                          <span>{t.intelCanonExportMd}</span>
                        </button>
                        <button
                          type="button"
                          className="btn-secondary btn-xs"
                          onClick={() => void handleExportCanonical("tsv")}
                        >
                          <Download size={12} />
                          <span>{t.intelCanonExportTsv}</span>
                        </button>
                      </>
                    )}
                  </div>
                </div>

                {canonCatItems.length === 0 ? (
                  <div className="qr-done-state">
                    <CheckCircle2 size={30} className="text-verified" />
                    <p className="muted">{t.intelCanonEmptyCat}</p>
                  </div>
                ) : (
                  <div className="bi-list">
                    {canonCatItems.map((it) => {
                      const isApplicable = it.category === "ocr_typo" && it.can_apply;
                      const isChecked = canonSelectedIds.has(it.item_id);
                      return (
                        <div
                          key={it.item_id}
                          className={isApplicable && isChecked ? "bi-card selected" : "bi-card"}
                        >
                          {isApplicable && (
                            <label className="bi-card-check">
                              <input
                                type="checkbox"
                                checked={isChecked}
                                onChange={() =>
                                  setCanonSelectedIds((prev) => {
                                    const next = new Set(prev);
                                    if (next.has(it.item_id)) next.delete(it.item_id);
                                    else next.add(it.item_id);
                                    return next;
                                  })
                                }
                              />
                            </label>
                          )}
                          {it.category === "ocr_typo" && (
                            <div className="bi-crop-box">
                              <img
                                src={apiUrl(it.word_crop_url)}
                                alt={it.book_word}
                                className="bi-crop-img"
                                loading="lazy"
                                decoding="async"
                                style={filterCss ? { filter: filterCss } : undefined}
                                onError={(e) => {
                                  e.currentTarget.style.display = "none";
                                }}
                              />
                            </div>
                          )}
                          <div className="bi-card-body">
                            <div className="bi-card-top">
                              <div className="bi-diff archival-text">
                                <span
                                  className={
                                    it.category === "ocr_typo" ? "bi-word-old" : "bi-word-neutral"
                                  }
                                >
                                  {it.book_word || "∅"}
                                </span>
                                <span className="bi-arrow">
                                  {it.category === "ortho_variant" ? "≈" : "→"}
                                </span>
                                <span
                                  className={
                                    it.category === "ocr_typo" ? "bi-word-new" : "bi-word-neutral"
                                  }
                                >
                                  {it.canonical_word || "∅"}
                                </span>
                              </div>
                              <div className="bi-card-meta mono-num">
                                <span>
                                  p.{it.page_index + 1} · {it.line_id}
                                </span>
                              </div>
                            </div>
                            <div className="bi-line-preview archival-text">{it.line_text}</div>
                            <div className="bi-card-foot">
                              <div className="bi-tags-inline">
                                {it.in_ocr_candidates && (
                                  <span className="bi-confusion-pill">
                                    <AlertTriangle size={11} />
                                    {t.intelCanonInOcr}
                                  </span>
                                )}
                                <span className="bi-reason-tag">{it.reason}</span>
                              </div>
                              <button
                                type="button"
                                className="btn-ghost btn-xs"
                                onClick={() => {
                                  onJumpLine(it.page_id, it.line_id);
                                  onClose();
                                }}
                              >
                                <ExternalLink size={12} />
                                <span>{t.intelOpenLine}</span>
                              </button>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </ModalFrame>
  );
}
