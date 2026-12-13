import {
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Contrast,
  ExternalLink,
  Keyboard,
  ListChecks,
  Loader2,
  MoonStar,
  Pencil,
  SkipForward,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl, lineCropUrl, wordCropUrl } from "../platform";
import type {
  LangCode,
  LiveIntelligenceStatus,
  QuickReviewItem,
  QuickReviewQueueResponse,
  QuickReviewResolveResponse,
} from "../types";
import {
  getSlavonicCompletions,
  hasUtn41OrderIssue,
  normalizeClusterAtCursor,
  normalizeUtn41,
} from "../utils/slavonicInput";
import { GraphemePalette } from "./GraphemePalette";
import { ModalFrame } from "./Modals";

interface QuickReviewModalProps {
  t: Messages;
  lang: LangCode;
  scriptProfile?: string;
  bookLexicon: string[];
  onJumpLine: (pageId: string, lineId: string) => void;
  onAfterResolve: () => Promise<void>;
  onOpenBookIntelligence?: () => void;
  onClose: () => void;
}

export function QuickReviewModal({
  t,
  lang,
  scriptProfile,
  bookLexicon,
  onJumpLine,
  onAfterResolve,
  onOpenBookIntelligence,
  onClose,
}: QuickReviewModalProps) {
  const [targetCer, setTargetCer] = useState<number>(0.05);
  const [groupIdentical, setGroupIdentical] = useState<boolean>(true);
  const [includeMinor, setIncludeMinor] = useState<boolean>(false);

  const [queue, setQueue] = useState<QuickReviewQueueResponse | null>(null);
  const [items, setItems] = useState<QuickReviewItem[]>([]);
  const [cursor, setCursor] = useState(0);
  const [occPreviewIdx, setOccPreviewIdx] = useState(0);
  const [resolvedSession, setResolvedSession] = useState(0);
  const [loading, setLoading] = useState(true);
  const [resolving, setResolving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [editMode, setEditMode] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [customText, setCustomText] = useState("");
  const [compIdx, setCompIdx] = useState(0);
  const [bookWide, setBookWide] = useState(false);
  const [cropContrast, setCropContrast] = useState(false);
  const [cropInvert, setCropInvert] = useState(false);
  const [liveStatus, setLiveStatus] = useState<LiveIntelligenceStatus | null>(null);
  const editInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const reqSeqRef = useRef(0);
  const activeItemIdRef = useRef<string | null>(null);

  const activeItem = items[cursor] ?? null;
  activeItemIdRef.current = activeItem?.item_id ?? null;

  const loadQueue = useCallback(async () => {
    reqSeqRef.current += 1;
    const seq = reqSeqRef.current;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        target_cer: String(targetCer),
        include_minor: includeMinor ? "true" : "false",
        group_identical: groupIdentical ? "true" : "false",
        limit: "300",
      });
      const res = await fetch(apiUrl(`/api/project/quick-review?${params.toString()}`), {
        signal: controller.signal,
      });
      if (!res.ok) {
        throw await extractApiError(res, lang, "clusters");
      }
      const data = (await res.json()) as QuickReviewQueueResponse;
      if (seq !== reqSeqRef.current) return;

      const prevId = activeItemIdRef.current;
      const keepIdx = prevId ? data.items.findIndex((it) => it.item_id === prevId) : -1;
      setQueue(data);
      setItems(data.items);
      if (keepIdx >= 0) {
        setCursor(keepIdx);
      } else {
        setCursor(0);
        setOccPreviewIdx(0);
        setEditMode(false);
        setPaletteOpen(false);
      }
    } catch (err) {
      if ((err as { name?: string })?.name === "AbortError") return;
      if (seq !== reqSeqRef.current) return;
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      if (seq === reqSeqRef.current) {
        setLoading(false);
      }
    }
  }, [targetCer, includeMinor, groupIdentical, lang]);

  const loadLiveStatus = useCallback(async () => {
    try {
      const res = await fetch(apiUrl("/api/project/live-intelligence/status?min_confidence=0.72"));
      if (!res.ok) return;
      const data = (await res.json()) as LiveIntelligenceStatus;
      setLiveStatus(data);
    } catch {
      // Non-blocking background check
    }
  }, []);

  useEffect(() => {
    void loadQueue();
    return () => abortRef.current?.abort();
  }, [loadQueue]);

  useEffect(() => {
    void loadLiveStatus();
  }, [loadLiveStatus]);

  const primaryOcc =
    activeItem?.occurrences[Math.min(occPreviewIdx, Math.max(0, (activeItem?.occurrences.length ?? 1) - 1))] ??
    activeItem?.occurrences[0] ??
    null;

  useEffect(() => {
    setOccPreviewIdx(0);
    setEditMode(false);
    setPaletteOpen(false);
    setBookWide(false);
    if (activeItem) {
      setCustomText(activeItem.candidates[0] ?? activeItem.word);
    } else {
      setCustomText("");
    }
  }, [activeItem?.item_id]);

  const insertGlyphAtCaret = useCallback(
    (snippet: string) => {
      const inp = editInputRef.current;
      const start = inp?.selectionStart ?? customText.length;
      const end = inp?.selectionEnd ?? start;
      const rawNext = customText.slice(0, start) + snippet + customText.slice(end);
      const rawAnchor = start + snippet.length;
      const res = normalizeClusterAtCursor(rawNext, rawAnchor);
      setCustomText(res.text);
      window.requestAnimationFrame(() => {
        const el = editInputRef.current;
        if (!el) return;
        el.focus();
        el.setSelectionRange(res.cursorPos, res.cursorPos);
      });
    },
    [customText]
  );

  useEffect(() => {
    if (editMode) {
      window.setTimeout(() => editInputRef.current?.focus(), 10);
    }
  }, [editMode]);

  const completions = useMemo(() => {
    if (!editMode || !customText.trim()) return [];
    return getSlavonicCompletions(customText.trim(), scriptProfile, bookLexicon, 5);
  }, [editMode, customText, scriptProfile, bookLexicon]);

  useEffect(() => {
    setCompIdx(0);
  }, [customText]);

  const resolveCurrent = useCallback(
    async (action: "replace" | "keep", replacement?: string) => {
      if (!activeItem || resolving) return;
      if (action === "replace" && (!replacement || !replacement.trim())) return;

      setResolving(true);
      setError(null);
      try {
        const targets = activeItem.occurrences.map((o) => ({
          page_id: o.page_id,
          line_id: o.line_id,
        }));
        const res = await fetch(apiUrl("/api/project/quick-review/resolve"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action,
            word: activeItem.word,
            replacement: action === "replace" ? normalizeUtn41(replacement!) : null,
            targets,
            apply_book_wide: bookWide,
            mark_verified: false,
          }),
        });
        if (!res.ok) {
          throw await extractApiError(res, lang, "clusters");
        }
        (await res.json()) as QuickReviewResolveResponse;
        setResolvedSession((c) => c + 1);
        setEditMode(false);

        const remaining = items.filter((_, idx) => idx !== cursor);
        setItems(remaining);
        setCursor((prev) => (remaining.length === 0 ? 0 : Math.min(prev, remaining.length - 1)));
        setOccPreviewIdx(0);
        void onAfterResolve();
        if (action === "replace" || resolvedSession % 2 === 1) {
          void loadLiveStatus();
        }
      } catch (err) {
        setError(formatUserError(err, lang, "clusters"));
      } finally {
        setResolving(false);
      }
    },
    [activeItem, resolving, bookWide, lang, items, cursor, onAfterResolve, resolvedSession, loadLiveStatus]
  );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      if (editMode) {
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          if (paletteOpen) {
            setPaletteOpen(false);
            editInputRef.current?.focus();
          } else {
            setEditMode(false);
          }
          return;
        }
        if (e.key === "Tab" && completions.length > 0) {
          e.preventDefault();
          e.stopPropagation();
          const chosen = completions[Math.min(compIdx, completions.length - 1)];
          if (chosen) setCustomText(chosen.text);
          return;
        }
        if (e.key === "ArrowDown" && completions.length > 1) {
          e.preventDefault();
          setCompIdx((i) => (i + 1) % completions.length);
          return;
        }
        if (e.key === "ArrowUp" && completions.length > 1) {
          e.preventDefault();
          setCompIdx((i) => (i - 1 + completions.length) % completions.length);
          return;
        }
        if (e.key === "Enter") {
          e.preventDefault();
          e.stopPropagation();
          void resolveCurrent("replace", customText);
        }
        return;
      }

      if (!activeItem) return;

      const el = document.activeElement;
      const inInput =
        el instanceof HTMLElement &&
        (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT");
      if (inInput) return;

      if (e.key === "1" || e.key === "2" || e.key === "3") {
        const idx = Number.parseInt(e.key, 10) - 1;
        const cand = activeItem.candidates[idx];
        if (cand) {
          e.preventDefault();
          e.stopPropagation();
          void resolveCurrent("replace", cand);
        }
        return;
      }
      if (e.key === "0" || e.key === " ") {
        e.preventDefault();
        e.stopPropagation();
        void resolveCurrent("keep");
        return;
      }
      const lk = e.key.toLowerCase();
      if (lk === "e" || e.code === "KeyE") {
        e.preventDefault();
        e.stopPropagation();
        setEditMode(true);
        return;
      }
      if (lk === "b" || e.code === "KeyB") {
        if (activeItem.book_count > activeItem.occurrences_count) {
          e.preventDefault();
          e.stopPropagation();
          setBookWide((v) => !v);
        }
        return;
      }
      if (lk === "s" || e.code === "KeyS" || e.key === "ArrowRight") {
        e.preventDefault();
        e.stopPropagation();
        if (items.length > 1) {
          setCursor((c) => (c + 1) % items.length);
        }
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        e.stopPropagation();
        if (items.length > 1) {
          setCursor((c) => (c - 1 + items.length) % items.length);
        }
        return;
      }
      if ((lk === "g" || e.code === "KeyG") && primaryOcc) {
        e.preventDefault();
        e.stopPropagation();
        onJumpLine(primaryOcc.page_id, primaryOcc.line_id);
        onClose();
      }
    };

    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [
    editMode,
    paletteOpen,
    completions,
    compIdx,
    customText,
    activeItem,
    primaryOcc,
    items.length,
    resolveCurrent,
    onJumpLine,
    onClose,
  ]);

  const filterCss = [
    cropContrast ? "contrast(1.45) brightness(1.05)" : "",
    cropInvert ? "invert(1) hue-rotate(180deg)" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const totalBudget = Math.max(1, queue?.budget_items ?? items.length ?? 1);
  const progressPct = Math.min(
    100,
    Math.round((resolvedSession / Math.max(1, resolvedSession + items.length)) * 100)
  );

  return (
    <ModalFrame
      title={t.quickReviewTitle}
      subtitle={t.quickReviewSub}
      onClose={onClose}
      wide
    >
      <div className="quick-review-modal">
        <div className="qr-toolbar">
          <div className="qr-cer-pills">
            <span className="hyp-tag">{t.quickReviewTargetCer}:</span>
            {(
              [
                { value: 0.05, label: t.quickReviewPillDeep },
                { value: 0.1, label: t.quickReviewPillBalanced },
                { value: 0.25, label: t.quickReviewPillHighRisk },
              ] as const
            ).map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={targetCer === opt.value ? "filter-pill active" : "filter-pill"}
                onClick={() => setTargetCer(opt.value)}
              >
                {opt.label}
              </button>
            ))}
            {loading && queue !== null && <Loader2 size={13} className="spin qr-refresh-spin" />}
          </div>

          <div className="qr-toggles">
            <label className="check-row">
              <input
                type="checkbox"
                checked={groupIdentical}
                onChange={(e) => setGroupIdentical(e.target.checked)}
              />
              <span>{t.quickReviewGroupIdentical}</span>
            </label>
            <label className="check-row">
              <input
                type="checkbox"
                checked={includeMinor}
                onChange={(e) => setIncludeMinor(e.target.checked)}
              />
              <span>{t.quickReviewIncludeMinor}</span>
            </label>
          </div>
        </div>

        {queue && (
          <div className="qr-budget-card mono-num">
            <div className="qr-budget-row">
              <span>
                {t.quickReviewBudgetSummary}: <strong>{queue.budget_items}</strong>{" "}
                ({queue.budget_share_pct}% {t.quickReviewOccurrencesLabel.toLowerCase()})
              </span>
              <span>
                {t.quickReviewEstCer}: <strong>{queue.risky_share_pct}%</strong>
              </span>
              <span>
                {t.quickReviewResolvedSession}: <strong>{resolvedSession}</strong>
              </span>
            </div>
            <div className="qr-progress-track">
              <div
                className="qr-progress-fill"
                style={{ width: `${Math.max(resolvedSession > 0 ? 4 : 0, progressPct)}%` }}
              />
            </div>
          </div>
        )}

        {liveStatus && liveStatus.proposals_count > 0 && (
          <div className="qr-live-banner">
            <div className="qr-live-banner-text">
              <Sparkles size={14} />
              <span>
                {t.intelQrBannerPrefix}{" "}
                <strong className="mono-num">{liveStatus.proposals_count}</strong>{" "}
                {t.intelQrBannerSuffix}
              </span>
            </div>
            <div className="qr-live-banner-actions">
              {onOpenBookIntelligence && (
                <button
                  type="button"
                  className="btn-primary btn-xs"
                  onClick={onOpenBookIntelligence}
                >
                  <Check size={12} />
                  <span>{t.intelQrBannerReview}</span>
                </button>
              )}
            </div>
          </div>
        )}

        {error && <div className="clusters-error-banner">{error}</div>}

        {loading && queue === null ? (
          <div className="qr-done-state">
            <Loader2 size={24} className="spin" />
          </div>
        ) : !activeItem || !primaryOcc ? (
          <div className="qr-done-state">
            <CheckCircle2 size={34} className="text-verified" />
            <h3>{resolvedSession > 0 ? t.quickReviewDoneTitle : t.quickReviewEmptyTitle}</h3>
            <p className="muted">
              {resolvedSession > 0
                ? `${t.quickReviewDoneSub} (${resolvedSession})`
                : t.quickReviewEmptySub}
            </p>
            <button type="button" className="btn-primary" onClick={onClose}>
              <Check size={15} />
              <span>{lang === "ru" ? "Готово" : "Done"}</span>
            </button>
          </div>
        ) : (
          <div className="qr-card">
            <div className="qr-card-head">
              <div className="qr-word-info">
                <span className="qr-word-display archival-text">{activeItem.word}</span>
                <span className="cluster-count-badge mono-num">
                  ×{activeItem.occurrences_count}
                </span>
                {activeItem.book_count > activeItem.occurrences_count && (
                  <span className="muted mono-num">
                    ({t.quickReviewBookCountLabel}: {activeItem.book_count})
                  </span>
                )}
                <span
                  className={
                    activeItem.in_target_budget
                      ? "qr-budget-pill in-budget"
                      : "qr-budget-pill extra"
                  }
                >
                  {activeItem.in_target_budget
                    ? t.quickReviewInBudgetBadge
                    : t.quickReviewExtraBadge}
                </span>
                <span className="muted mono-num">
                  {t.quickReviewRiskLabel}: {Math.round(activeItem.max_risk * 100)}%
                </span>
              </div>

              <div className="qr-card-nav mono-num">
                <span>
                  {cursor + 1} / {items.length} ({totalBudget})
                </span>
                <button
                  type="button"
                  className={cropContrast ? "mini-action-btn active" : "mini-action-btn"}
                  onClick={() => setCropContrast((v) => !v)}
                  data-tooltip={t.cropContrast}
                >
                  <Contrast size={14} />
                </button>
                <button
                  type="button"
                  className={cropInvert ? "mini-action-btn active" : "mini-action-btn"}
                  onClick={() => setCropInvert((v) => !v)}
                  data-tooltip={t.cropInvert}
                >
                  <MoonStar size={14} />
                </button>
              </div>
            </div>

            <div className="qr-stage">
              <div className="qr-word-crop-frame">
                <img
                  src={
                    primaryOcc.word_crop_url
                      ? apiUrl(primaryOcc.word_crop_url)
                      : wordCropUrl(
                          primaryOcc.page_id,
                          primaryOcc.line_id,
                          primaryOcc.start,
                          primaryOcc.end,
                          16,
                          10
                        )
                  }
                  alt={activeItem.word}
                  style={{ filter: filterCss || undefined }}
                />
              </div>

              <div className="qr-line-context">
                <div className="qr-context-meta mono-num">
                  <span>
                    {primaryOcc.page_id} · {primaryOcc.line_id}
                    {primaryOcc.conf !== null ? ` · ${(primaryOcc.conf * 100).toFixed(0)}%` : ""}
                  </span>
                  <button
                    type="button"
                    className="mini-link-btn"
                    onClick={() => {
                      onJumpLine(primaryOcc.page_id, primaryOcc.line_id);
                      onClose();
                    }}
                  >
                    <ExternalLink size={12} />
                    <span>{t.quickReviewOpenLineBtn}</span>
                    <kbd className="review-kbd">G</kbd>
                  </button>
                </div>
                <img
                  className="qr-line-crop"
                  src={lineCropUrl(primaryOcc.page_id, primaryOcc.line_id, 6)}
                  alt={primaryOcc.line_id}
                  style={{ filter: filterCss || undefined }}
                />
                <div className="qr-line-text archival-text">
                  {primaryOcc.text.slice(0, primaryOcc.start)}
                  <mark className="cluster-mark">
                    {primaryOcc.text.slice(primaryOcc.start, primaryOcc.end)}
                  </mark>
                  {primaryOcc.text.slice(primaryOcc.end)}
                </div>
              </div>
            </div>

            {activeItem.occurrences.length > 1 && (
              <div className="qr-mini-gallery">
                {activeItem.occurrences.slice(0, 8).map((occ, idx) => (
                  <button
                    key={`${occ.page_id}-${occ.line_id}-${occ.start}`}
                    type="button"
                    className={
                      idx === occPreviewIdx
                        ? "cluster-gallery-tile selected"
                        : "cluster-gallery-tile"
                    }
                    onClick={() => setOccPreviewIdx(idx)}
                    data-tooltip={`${occ.page_id} · ${occ.line_id}`}
                  >
                    <img
                      src={wordCropUrl(occ.page_id, occ.line_id, occ.start, occ.end, 12, 8)}
                      alt={occ.word}
                      style={{ filter: filterCss || undefined }}
                    />
                    <span className="mono-num">{occ.page_id}</span>
                  </button>
                ))}
              </div>
            )}

            <div className="qr-actions-row">
              {activeItem.candidates.length > 0 ? (
                activeItem.candidates.slice(0, 3).map((cand, idx) => (
                  <button
                    key={cand}
                    type="button"
                    disabled={resolving}
                    className="qr-cand-btn archival-text"
                    onClick={() => void resolveCurrent("replace", cand)}
                  >
                    <kbd className="review-kbd">{idx + 1}</kbd>
                    <span>{cand}</span>
                  </button>
                ))
              ) : (
                <span className="muted qr-no-cands">{t.quickReviewNoCandidates}</span>
              )}

              <button
                type="button"
                disabled={resolving}
                className="btn-confirm qr-keep-btn"
                onClick={() => void resolveCurrent("keep")}
              >
                <kbd className="review-kbd">0</kbd>
                <Check size={15} />
                <span>{t.quickReviewKeepBtn}</span>
              </button>

              <button
                type="button"
                disabled={resolving}
                className={editMode ? "tb-btn active" : "tb-btn"}
                onClick={() => setEditMode((v) => !v)}
              >
                <kbd className="review-kbd">E</kbd>
                <Pencil size={14} />
                <span>{t.quickReviewEditBtn}</span>
              </button>
            </div>

            <div
              className={editMode ? "smooth-collapse is-open" : "smooth-collapse"}
              aria-hidden={!editMode}
              inert={!editMode ? true : undefined}
            >
              <div className="smooth-collapse-inner">
                <div className="qr-edit-box">
                  <div className="qr-edit-row">
                    <input
                      ref={editInputRef}
                      type="text"
                      className="archival-text qr-edit-input"
                      value={customText}
                      onChange={(e) => setCustomText(e.target.value)}
                      placeholder={t.quickReviewCustomPlaceholder}
                    />
                    {hasUtn41OrderIssue(customText) && (
                      <button
                        type="button"
                        className="utn41-fix-pill"
                        onClick={() => setCustomText(normalizeUtn41(customText))}
                        data-tooltip={t.loupeFixUtn41Title}
                      >
                        {t.clustersNormalizeUtn41}
                      </button>
                    )}
                    <button
                      type="button"
                      className={paletteOpen ? "mini-action-btn active" : "mini-action-btn"}
                      aria-expanded={paletteOpen}
                      data-tooltip={t.paletteToggleTitle}
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => setPaletteOpen((v) => !v)}
                    >
                      <Keyboard size={14} />
                      <span>{t.paletteToggle}</span>
                    </button>
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={resolving || !customText.trim()}
                      onClick={() => void resolveCurrent("replace", customText)}
                    >
                      <Check size={14} />
                      <span>{t.quickReviewApplyEditBtn}</span>
                    </button>
                    <button
                      type="button"
                      className="tb-btn"
                      onClick={() => {
                        setEditMode(false);
                        setPaletteOpen(false);
                      }}
                    >
                      {t.quickReviewCancelEditBtn}
                    </button>
                  </div>
                  <div
                    className={paletteOpen ? "smooth-collapse is-open" : "smooth-collapse"}
                    aria-hidden={!paletteOpen}
                    inert={!paletteOpen ? true : undefined}
                  >
                    <div className="smooth-collapse-inner">
                      <GraphemePalette
                        compact
                        scriptProfile={scriptProfile}
                        lang={lang}
                        onInsert={insertGlyphAtCaret}
                      />
                    </div>
                  </div>
                  {completions.length > 0 && (
                    <div className="predictive-bar">
                      {completions.map((item, idx) => (
                        <button
                          key={`${item.text}-${item.source}`}
                          type="button"
                          className={idx === compIdx ? "predictive-item active" : "predictive-item"}
                          onMouseDown={(e) => {
                            e.preventDefault();
                            setCustomText(item.text);
                          }}
                        >
                          <span className="archival-text">{item.text}</span>
                        </button>
                      ))}
                      <span className="predictive-hint">{t.predictiveHint}</span>
                    </div>
                  )}
                </div>
              </div>
            </div>

            <div className="qr-footer-bar">
              {activeItem.book_count > activeItem.occurrences_count ? (
                <label className="check-row">
                  <input
                    type="checkbox"
                    checked={bookWide}
                    onChange={(e) => setBookWide(e.target.checked)}
                  />
                  <span>
                    {t.quickReviewBookWideToggle} ({activeItem.book_count})
                  </span>
                  <kbd className="review-kbd">B</kbd>
                </label>
              ) : (
                <span />
              )}

              <div className="qr-nav-btns">
                <button
                  type="button"
                  className="tb-btn"
                  disabled={items.length <= 1 || resolving}
                  onClick={() => setCursor((c) => (c - 1 + items.length) % items.length)}
                >
                  <ArrowLeft size={14} />
                  <span>{t.quickReviewBackBtn}</span>
                </button>
                <button
                  type="button"
                  className="tb-btn"
                  disabled={items.length <= 1 || resolving}
                  onClick={() => setCursor((c) => (c + 1) % items.length)}
                >
                  <SkipForward size={14} />
                  <span>{t.quickReviewSkipBtn}</span>
                  <ArrowRight size={13} />
                </button>
              </div>
            </div>

            <div className="clusters-keyboard-hint">
              <ListChecks size={13} />
              <span>{t.quickReviewKeyboardHint}</span>
            </div>
          </div>
        )}
      </div>
    </ModalFrame>
  );
}
