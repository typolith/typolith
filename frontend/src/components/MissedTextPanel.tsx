import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  ExternalLink,
  HelpCircle,
  Image as ImageIcon,
  Maximize2,
  Plus,
  RefreshCw,
  ScanSearch,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  ComputeDevice,
  LangCode,
  MissedTextAction,
  MissedTextActionResponse,
  MissedTextCard,
  MissedTextKind,
  MissedTextReport,
  MissedTextStatus,
  PowerMode,
} from "../types";

interface MissedTextPanelProps {
  t: Messages;
  lang: LangCode;
  activePageId: string | null;
  imageVersion?: number;
  selectedModel?: string;
  computeDevice?: ComputeDevice;
  powerMode?: PowerMode;
  onJumpLine: (pageId: string, lineId: string) => void;
  onRefreshPage: () => Promise<void>;
  onClose: () => void;
}

const STATUS_FILTERS = ["all", "open", "unclear", "resolved", "graphics", "excluded"] as const;

function kindLabel(t: Messages, kind: MissedTextKind): string {
  switch (kind as string) {
    case "missed_line":
    case "line":
      return t.structMissedKindLine;
    case "marginalia":
    case "margin":
      return t.structMissedKindMargin;
    case "cinnabar":
      return t.structMissedKindCinnabar;
    case "empty_block":
    case "empty":
      return t.structMissedKindEmpty;
    case "baseline_gap":
    case "gap":
      return t.structMissedKindGap;
    case "clipped_edge":
    case "clipped":
      return t.structMissedKindClipped;
    case "dict_cross_page":
    case "dict_cross":
      return t.structMissedKindDictCross;
    case "dict_chain_break":
    case "dict_chain":
      return t.structMissedKindDictChain;
    default:
      return String(kind);
  }
}

function statusLabel(t: Messages, status: string): string {
  switch (status) {
    case "open":
      return t.structMissedFilterOpen;
    case "unclear":
      return t.structMissedFilterUnclear;
    case "resolved":
    case "add_line":
    case "expand":
      return t.structMissedFilterResolved;
    case "graphics":
      return t.structMissedFilterGraphics;
    case "excluded":
      return t.structMissedFilterExcluded;
    default:
      return String(status);
  }
}

function matchesStatusFilter(cardStatus: string, filter: "all" | MissedTextStatus): boolean {
  if (filter === "all") return true;
  if (filter === "resolved") {
    return cardStatus === "resolved" || cardStatus === "add_line" || cardStatus === "expand";
  }
  return cardStatus === filter;
}

function filterLabel(t: Messages, key: (typeof STATUS_FILTERS)[number]): string {
  return key === "all" ? t.structMissedFilterAll : statusLabel(t, key);
}

function nextStatusFor(action: MissedTextAction): MissedTextStatus {
  if (action === "add_line" || action === "expand") return "resolved";
  if (action === "graphics") return "graphics";
  if (action === "exclude") return "excluded";
  return "unclear";
}

export default function MissedTextPanel({
  t,
  lang,
  activePageId,
  imageVersion,
  selectedModel,
  computeDevice,
  powerMode,
  onJumpLine,
  onRefreshPage,
  onClose,
}: MissedTextPanelProps) {
  const [report, setReport] = useState<MissedTextReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [busyCardId, setBusyCardId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [scope, setScope] = useState<"book" | "page">("book");
  const [statusFilter, setStatusFilter] = useState<"all" | MissedTextStatus>("open");
  const [kindFilter, setKindFilter] = useState<"all" | MissedTextKind>("all");
  const [runOcr, setRunOcr] = useState<boolean>(Boolean(selectedModel));
  const [localOcrByCard, setLocalOcrByCard] = useState<Record<string, string>>({});

  const loadReport = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams();
      if (scope === "page" && activePageId) params.set("page_id", activePageId);
      const qs = params.toString();
      const res = await fetch(apiUrl(`/api/project/missed-text${qs ? `?${qs}` : ""}`));
      if (!res.ok) throw await extractApiError(res, lang);
      const data = (await res.json()) as MissedTextReport;
      setReport(data);
    } catch (err) {
      setError(formatUserError(err, lang));
    } finally {
      setLoading(false);
    }
  }, [scope, activePageId, lang]);

  useEffect(() => {
    void loadReport();
  }, [loadReport]);

  const handleScan = useCallback(async () => {
    setScanning(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/missed-text/scan"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ page_id: scope === "page" ? activePageId : null, force: true }),
      });
      if (!res.ok) throw await extractApiError(res, lang);
      const data = (await res.json()) as MissedTextReport;
      setReport(data);
    } catch (err) {
      setError(formatUserError(err, lang));
    } finally {
      setScanning(false);
    }
  }, [scope, activePageId, lang]);

  const runAction = useCallback(
    async (card: MissedTextCard, action: MissedTextAction, applyToGroup = false) => {
      setBusyCardId(card.card_id);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/missed-text/action"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            card_id: card.card_id,
            card,
            action,
            apply_to_group: applyToGroup,
            run_ocr: runOcr && Boolean(selectedModel),
            model_path: runOcr && selectedModel ? selectedModel : null,
            device: computeDevice,
            power_mode: powerMode,
          }),
        });
        if (!res.ok) throw await extractApiError(res, lang);
        const data = (await res.json()) as MissedTextActionResponse;
        const nextStatus = nextStatusFor(action);
        const affected = new Set(data.affected_card_ids ?? []);
        setReport((prev) =>
          prev
            ? {
                ...prev,
                cards:
                  data.cards ??
                  prev.cards.map((item) =>
                    affected.has(item.card_id) ? { ...item, status: nextStatus } : item,
                  ),
                completeness: data.completeness ?? prev.completeness,
              }
            : prev,
        );
        const ocrText = data.ocr_result?.text;
        if (ocrText) {
          setLocalOcrByCard((prev) => ({ ...prev, [card.card_id]: ocrText }));
        }
        if (action === "add_line" || action === "expand") {
          await onRefreshPage();
        }
      } catch (err) {
        setError(formatUserError(err, lang));
      } finally {
        setBusyCardId(null);
      }
    },
    [runOcr, selectedModel, computeDevice, powerMode, onRefreshPage, lang],
  );

  const cards = report?.cards ?? [];
  const completeness = report?.completeness;
  const kinds = useMemo(() => Array.from(new Set(cards.map((card) => card.kind))), [cards]);
  const visibleCards = useMemo(
    () =>
      cards.filter(
        (card) =>
          matchesStatusFilter(card.status, statusFilter) &&
          (kindFilter === "all" || card.kind === kindFilter),
      ),
    [cards, statusFilter, kindFilter],
  );
  const needsReview =
    (completeness?.open_missed_count ?? 0) + (completeness?.unclear_count ?? 0) > 0;

  return (
    <div className="struct-card missed-panel">
      <div className="struct-card-header">
        <div>
          <div className="struct-card-title">{t.structMissedTitle}</div>
          <div className="struct-card-desc">{t.structMissedDesc}</div>
        </div>
      </div>

      <div className="struct-toolbar missed-toolbar">
        <div className="struct-subpills">
          <button
            className={`struct-subpill ${scope === "book" ? "active" : ""}`}
            onClick={() => setScope("book")}
          >
            {t.structMissedScopeBook}
          </button>
          <button
            className={`struct-subpill ${scope === "page" ? "active" : ""}`}
            disabled={!activePageId}
            onClick={() => setScope("page")}
          >
            {t.structMissedScopePage}
          </button>
        </div>
        <button className="tb-btn primary" disabled={scanning} onClick={() => void handleScan()}>
          {scanning ? <RefreshCw size={14} className="spin" /> : <ScanSearch size={14} />}
          {report ? t.structMissedRescanBtn : t.structMissedScanBtn}
        </button>
        <label
          className={`missed-ocr-toggle ${selectedModel ? "" : "disabled"}`}
          title={selectedModel ? undefined : t.structMissedAutoOcr}
        >
          <input
            type="checkbox"
            checked={runOcr}
            disabled={!selectedModel}
            onChange={(e) => setRunOcr(e.target.checked)}
          />
          <Sparkles size={14} />
          {t.structMissedAutoOcr}
        </label>
        <button className="mini-link-btn" onClick={onClose}>
          {t.structMissedScanPageBtn}
        </button>
      </div>

      {error && <div className="missed-error">{error}</div>}

      {completeness && (
        <div className="missed-completeness-card">
          <div className="missed-completeness-head">
            <span className="missed-completeness-label">{t.structMissedCompleteness}</span>
            <span className="missed-completeness-pct">
              {Math.round(completeness.completeness_pct)}%
            </span>
            <span className={`missed-badge ${needsReview ? "warn" : "ok"}`}>
              {needsReview ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}
              {needsReview ? t.structMissedNeedsReview : t.structMissedReady}
            </span>
          </div>
          <div className="missed-progress">
            <div
              className="missed-progress-fill"
              style={{ width: `${Math.min(100, Math.max(0, completeness.completeness_pct))}%` }}
            />
          </div>
          <div className="struct-kpis">
            <div className="struct-kpi">
              <span className="struct-kpi-value">{completeness.open_missed_count}</span>
              <span className="struct-kpi-label">{t.structMissedFilterOpen}</span>
            </div>
            <div className="struct-kpi">
              <span className="struct-kpi-value">{completeness.unclear_count}</span>
              <span className="struct-kpi-label">{t.structMissedFilterUnclear}</span>
            </div>
            <div className="struct-kpi">
              <span className="struct-kpi-value">{completeness.resolved_count}</span>
              <span className="struct-kpi-label">{t.structMissedFilterResolved}</span>
            </div>
            <div className="struct-kpi">
              <span className="struct-kpi-value">{completeness.graphics_count}</span>
              <span className="struct-kpi-label">{t.structMissedFilterGraphics}</span>
            </div>
            <div className="struct-kpi">
              <span className="struct-kpi-value">{completeness.excluded_count}</span>
              <span className="struct-kpi-label">{t.structMissedFilterExcluded}</span>
            </div>
            <div className="struct-kpi">
              <span className="struct-kpi-value">{completeness.pages_total}</span>
              <span className="struct-kpi-label">{t.structMissedGroupPagesUnit}</span>
            </div>
          </div>
        </div>
      )}

      <div className="struct-subpills">
        {STATUS_FILTERS.map((key) => (
          <button
            key={key}
            className={`struct-subpill ${statusFilter === key ? "active" : ""}`}
            onClick={() => setStatusFilter(key)}
          >
            {filterLabel(t, key)}
            {key === "open" ? ` (${completeness?.open_missed_count ?? 0})` : ""}
          </button>
        ))}
        {kinds.length > 1 && (
          <select
            className="struct-subpill-select"
            value={kindFilter as string}
            onChange={(e) => setKindFilter(e.target.value as "all" | MissedTextKind)}
          >
            <option value="all">{t.structMissedFilterAll}</option>
            {kinds.map((kind) => (
              <option key={kind} value={kind}>
                {kindLabel(t, kind)}
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="missed-cards-list">
        {loading && <div className="missed-empty">{t.structMissedEmpty}</div>}
        {!loading && visibleCards.length === 0 && (
          <div className="missed-empty">{t.structMissedEmpty}</div>
        )}
        {visibleCards.map((card) => {
          const [x0, y0, x1, y1] = card.bbox;
          const hasCrop = x1 > x0 && y1 > y0;
          const busy = busyCardId === card.card_id;
          const grouped = Boolean(card.repeat_group_id) && (card.repeat_pages_count || 0) >= 2;
          const ocrPreview = localOcrByCard[card.card_id];
          return (
            <div key={card.card_id} className={`missed-card ${busy ? "busy" : ""}`}>
              <div className="missed-crop-wrap">
                {hasCrop ? (
                  <img
                    src={apiUrl(
                      `/api/pages/${encodeURIComponent(card.page_id)}/missed-text/crop?x0=${Math.round(x0)}&y0=${Math.round(y0)}&x1=${Math.round(x1)}&y1=${Math.round(y1)}&v=${imageVersion}`,
                    )}
                    loading="lazy"
                    alt={card.kind}
                    className="missed-crop-img"
                  />
                ) : (
                  <div className="missed-crop-empty">
                    <ImageIcon size={16} />
                  </div>
                )}
              </div>
              <div className="missed-card-body">
                <div className="missed-card-tags">
                  <span className="missed-tag page">
                    {card.page_id}
                    <ExternalLink size={10} />
                  </span>
                  <span className="missed-tag">{kindLabel(t, card.kind)}</span>
                  <span className={`missed-tag status-${card.status}`}>
                    {statusLabel(t, card.status)}
                  </span>
                  {card.is_cinnabar && (
                    <span className="missed-tag cinnabar">{t.structMissedCinnabar}</span>
                  )}
                  {grouped && (
                    <span className="missed-tag group">
                      {t.structMissedGroupBadge} {card.repeat_pages_count}{" "}
                      {t.structMissedGroupPagesUnit}
                    </span>
                  )}
                </div>
                {card.reason && <div className="missed-card-reason">{card.reason}</div>}
                {ocrPreview && <div className="missed-card-ocr">{ocrPreview}</div>}
                <div className="missed-card-actions">
                  <button
                    className="tb-btn"
                    disabled={busy}
                    onClick={() => void runAction(card, "add_line")}
                  >
                    <Plus size={14} />
                    {t.structMissedActionAdd}
                  </button>
                  <button
                    className="tb-btn"
                    disabled={busy || !card.target_line_id}
                    onClick={() => void runAction(card, "expand")}
                  >
                    <Maximize2 size={14} />
                    {t.structMissedActionExpand}
                  </button>
                  <button
                    className="tb-btn"
                    disabled={busy}
                    onClick={() => void runAction(card, "graphics")}
                  >
                    <ImageIcon size={14} />
                    {t.structMissedActionGraphics}
                  </button>
                  {grouped && (
                    <button
                      className="tb-btn"
                      disabled={busy}
                      onClick={() => void runAction(card, "graphics", true)}
                    >
                      <ImageIcon size={14} />
                      {t.structMissedGroupGraphics} ({card.repeat_pages_count})
                    </button>
                  )}
                  <button
                    className="tb-btn"
                    disabled={busy}
                    onClick={() => void runAction(card, "exclude")}
                  >
                    <Trash2 size={14} />
                    {t.structMissedActionExclude}
                  </button>
                  <button
                    className="tb-btn"
                    disabled={busy}
                    onClick={() => void runAction(card, "unclear")}
                  >
                    <HelpCircle size={14} />
                    {t.structMissedActionUnclear}
                  </button>
                  <button
                    className="mini-link-btn"
                    onClick={() => {
                      onJumpLine(card.page_id, card.target_line_id || "");
                      onClose();
                    }}
                  >
                    <Eye size={14} />
                    {t.structMissedJumpPage}
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
