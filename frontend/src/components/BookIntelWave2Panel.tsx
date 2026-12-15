import { AlertTriangle, CheckCircle2, ExternalLink, Loader2, RefreshCw, Sparkles, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import { apiUrl } from "../platform";
import type { LangCode } from "../types";

export interface BookIntelWave2PanelProps {
  lang: LangCode;
  onJumpLine: (pageId: string, lineId: string) => void;
  onClose: () => void;
  onError: (msg: string | null) => void;
  section?: "primary" | "advanced";
}

interface Wave2StateSummary {
  state_version: number;
  pages_count: number;
  lines_count: number;
  locked_lines: number;
  unique_words: number;
  multi_page_words: number;
  confirmed_pair_types: number;
  fingerprint: string;
}
interface Wave2Job {
  job_id: string;
  kind: "active_select" | "single_pass_m7" | "train_reranker" | "shadow_profile" | string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: { done?: number; total?: number; message?: string };
  result: Record<string, unknown> | null;
  error: string | null;
  cancel_requested: boolean;
}
interface Wave2ActiveLine {
  page_id: string;
  line_id: string;
  text: string;
  expected_fixes: number;
  uncertainty: number;
  distinct_page_impact: number;
  contested_tokens: string[];
  reason: string;
}
interface M7Proposal {
  page_id: string;
  line_id: string;
  current_text: string;
  proposed_text: string;
  score_gain?: number;
  distinct_page_tokens?: string[] | number;
}
interface ShadowRule {
  src: string;
  dst: string;
  k_pos?: number;
  k_neg?: number;
  posterior_mean?: number;
  posterior_lower?: number;
}

const num = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : 0);
const countOf = (v: unknown): number => (Array.isArray(v) ? v.length : num(v));
const pct = (v: unknown): string => `${(num(v) * 100).toFixed(1)}%`;
const isActiveJob = (j: Wave2Job | null): boolean => j !== null && (j.status === "queued" || j.status === "running");

const formatReasonLabel = (reason: string, lang: LangCode): string => {
  const r = reason.toLowerCase();
  const ru = lang === "ru";
  if (r.includes("high_uncertainty")) return ru ? "Высокая неопределённость" : "High uncertainty";
  if (r.includes("diverse_page")) return ru ? "Спорная строка на новой стр." : "Uncertain line on new page";
  if (r.includes("uncertain")) return ru ? "Сомнительная строка" : "Uncertain line";
  if (r.includes("low_confidence")) return ru ? "Низкая уверенность" : "Low confidence";
  if (r.includes("close_beam") || r.includes("close_candidates") || r.includes("close_margin")) return ru ? "Близкие варианты" : "Close alternatives";
  if (r.includes("rival_lm")) return ru ? "Словарь предлагает другой вариант" : "Dictionary alternative";
  if (r.includes("book_impact") || r.includes("multi_page")) return ru ? "Слово повторяется в книге" : "Repeats across book";
  if (r.includes("contested_token") || r.includes("contested")) return ru ? "Спорное слово" : "Contested word";
  return reason.replace(/_/g, " ");
};

export function BookIntelWave2Panel({ lang, onJumpLine, onClose, onError, section = "primary" }: BookIntelWave2PanelProps) {
  const [state, setState] = useState<Wave2StateSummary | null>(null);
  const [activeLines, setActiveLines] = useState<Wave2ActiveLine[]>([]);
  const [job, setJob] = useState<Wave2Job | null>(null);
  const [loading, setLoading] = useState(false);
  const [starting, setStarting] = useState(false);
  const [showAllActive, setShowAllActive] = useState(false);
  const timerRef = useRef<number | null>(null);

  const L = lang === "ru"
    ? {
        title: "Обзор по книге",
        pages: "Страницы", lines: "Строки", confirmed: "Проверено",
        multiPage: "Повторяющихся слов", pairs: "Пар замен", refresh: "Обновить",
        activeTitle: "Спорные строки для разогрева (топ-20)",
        activeEmpty: "Пока нет спорных строк для разогрева.",
        jump: "Перейти", jobsTitle: "Фоновые задачи",
        singlePass: "Однопроходный пересчёт M7",
        trainReranker: "Обучить ранжировщик (CV)",
        shadowProfile: "Теневая проверка профиля",
        cancel: "Отменить", queued: "В очереди…", running: "Выполняется…",
        proposals: "Предложения", evaluated: "Оценено строк", skippedLocked: "Пропущено заблокированных",
        accepted: "Принято", rejected: "Отклонено",
        examples: "Примеров", groups: "Групп", folds: "Фолдов",
        shadowOnly: "Только тень", shadowChecked: "Проверено теневых строк",
        confirmedShadow: "Подтверждено теневых", conflictRate: "Доля конфликтов",
        rulesAccepted: "Правил принято", rulesRejected: "Правил отклонено",
        startTitle: "С чего начать проверку",
        startEmpty: "Пока нет спорных строк для первичной проверки.",
        openLine: "Открыть строку", showLess: "Свернуть",
        safeTitle: "Безопасные исправления по книге",
        safeAction: "Найти безопасные исправления по книге",
        noSafeFixes: "Очевидных безопасных исправлений не найдено",
        checkedLines: "Проверено строк", confirmedOn: "Подтверждено на",
        advancedNote: "Эти инструменты нужны в основном для сложных старопечатных изданий или многотомных серий одной типографии.",
        trainBtn: "Дообучить отбор вариантов под эту книгу",
        shadowBtn: "Проверить профиль типографии на книге",
        adaptHelps: "Адаптация помогает этой книге",
        adaptNotNeeded: "Книга уже распознана чисто — дополнительная адаптация не требуется",
        examplesChecked: "Проверено примеров", cerLabel: "Ошибки по символам",
        profileFits: "Профиль подходит", profileRejected: "Профиль не подошёл", checkOnly: "Только проверка",
        matched: "Совпадений", mismatches: "Расхождений",
      }
    : {
        title: "Book overview",
        pages: "Pages", lines: "Lines", confirmed: "Confirmed",
        multiPage: "Multi-page words", pairs: "Confirmed pairs", refresh: "Refresh",
        activeTitle: "High-impact lines for warmup (top 20)",
        activeEmpty: "No high-impact lines for warmup yet.",
        jump: "Open line", jobsTitle: "Background tasks",
        singlePass: "Single-pass M7 rerank",
        trainReranker: "Train reranker (CV)",
        shadowProfile: "Shadow profile check",
        cancel: "Cancel", queued: "Queued…", running: "Running…",
        proposals: "Proposals", evaluated: "Evaluated lines", skippedLocked: "Skipped locked",
        accepted: "Accepted", rejected: "Rejected",
        examples: "Examples", groups: "Groups", folds: "Folds",
        shadowOnly: "Shadow only", shadowChecked: "Shadow lines checked",
        confirmedShadow: "Confirmed shadow lines", conflictRate: "Conflict rate",
        rulesAccepted: "Rules accepted", rulesRejected: "Rules rejected",
        startTitle: "Start here: top uncertain lines",
        startEmpty: "No uncertain lines needing priority check yet.",
        openLine: "Open line", showLess: "Show less",
        safeTitle: "Safe book-wide fixes",
        safeAction: "Find safe book-wide fixes",
        noSafeFixes: "No obvious safe fixes found",
        checkedLines: "Lines checked", confirmedOn: "Confirmed on",
        advancedNote: "These tools are mainly useful for difficult early-print editions or multi-volume series from the same press.",
        trainBtn: "Train ranking for this book",
        shadowBtn: "Test typography profile on book",
        adaptHelps: "Adaptation helps this book",
        adaptNotNeeded: "Book recognition is already clean — extra adaptation is not needed",
        examplesChecked: "Examples checked", cerLabel: "Character error",
        profileFits: "Profile fits", profileRejected: "Profile rejected", checkOnly: "Check only",
        matched: "Confirmed", mismatches: "Mismatches",
      };

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const loadOverview = useCallback(async (): Promise<Wave2Job[] | null> => {
    onError(null);
    try {
      const [sRes, lRes] = await Promise.all([
        fetch(apiUrl("/api/project/live-intelligence/wave2/state")),
        fetch(apiUrl("/api/project/live-intelligence/wave2/active-lines?limit=20")),
      ]);
      if (!sRes.ok) throw await extractApiError(sRes, lang, "clusters");
      if (!lRes.ok) throw await extractApiError(lRes, lang, "clusters");
      const sData = (await sRes.json()) as { state: Wave2StateSummary; recent_jobs: Wave2Job[] };
      const lData = (await lRes.json()) as { lines: Wave2ActiveLine[]; count: number; state_fingerprint: string };
      setState(sData.state);
      setActiveLines(lData.lines ?? []);
      return sData.recent_jobs ?? [];
    } catch (err) {
      onError(formatUserError(err, lang, "clusters"));
      return null;
    }
  }, [lang, onError]);

  const pollJob = useCallback((jobId: string) => {
    clearTimer();
    setStarting(true);
    timerRef.current = window.setInterval(async () => {
      try {
        const res = await fetch(apiUrl(`/api/project/live-intelligence/wave2/jobs/${jobId}`));
        if (!res.ok) throw await extractApiError(res, lang, "clusters");
        const data = (await res.json()) as Wave2Job;
        setJob(data);
        if (!isActiveJob(data)) {
          clearTimer();
          setStarting(false);
          if (data.status === "completed") void loadOverview();
        }
      } catch (err) {
        clearTimer();
        setStarting(false);
        onError(formatUserError(err, lang, "clusters"));
      }
    }, 400);
  }, [clearTimer, lang, loadOverview, onError]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    void (async () => {
      const jobs = await loadOverview();
      if (cancelled) return;
      setLoading(false);
      if (jobs && jobs.length > 0) {
        const latest = jobs[0];
        setJob(latest);
        if (isActiveJob(latest)) pollJob(latest.job_id);
      }
    })();
    return () => {
      cancelled = true;
      clearTimer();
    };
  }, [clearTimer, loadOverview, pollJob]);

  const startJob = useCallback(async (kind: string) => {
    if (starting || isActiveJob(job)) return;
    onError(null);
    setStarting(true);
    try {
      const res = await fetch(apiUrl("/api/project/live-intelligence/wave2/jobs"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as Wave2Job;
      setJob(data);
      if (isActiveJob(data)) pollJob(data.job_id);
      else setStarting(false);
    } catch (err) {
      setStarting(false);
      onError(formatUserError(err, lang, "clusters"));
    }
  }, [job, lang, onError, pollJob, starting]);

  const cancelJob = useCallback(async () => {
    if (!job) return;
    try {
      const res = await fetch(apiUrl(`/api/project/live-intelligence/wave2/jobs/${job.job_id}/cancel`), { method: "POST" });
      if (!res.ok) throw await extractApiError(res, lang, "clusters");
      const data = (await res.json()) as Wave2Job;
      setJob(data);
    } catch (err) {
      onError(formatUserError(err, lang, "clusters"));
    }
  }, [job, lang, onError]);

  const renderSinglePassResult = (r: Record<string, unknown>) => {
    const proposals = Array.isArray(r.proposals) ? (r.proposals as M7Proposal[]) : [];
    if (proposals.length === 0) {
      return (
        <div className="bi-card">
          <div className="bi-card-body">
            <div className="bi-tags-inline">
              <span className="bi-conf-badge"><CheckCircle2 size={13} /> {L.noSafeFixes}</span>
            </div>
            <div className="bi-card-meta">
              <span className="mono-num">{L.checkedLines}: {num(r.evaluated_lines)}</span>
            </div>
          </div>
        </div>
      );
    }
    return (
      <div className="bi-list">
        {proposals.map((p, i) => (
          <div key={`${p.page_id}:${p.line_id}:${i}`} className="bi-card">
            <div className="bi-card-body">
              <div className="bi-diff">
                <span className="bi-word-old">{p.current_text}</span>
                <span className="bi-arrow">→</span>
                <span className="bi-word-new">{p.proposed_text}</span>
              </div>
              <div className="bi-card-meta">
                <span className="mono-num">{L.confirmedOn}: {countOf(p.distinct_page_tokens)} {lang === "ru" ? "стр." : "pages"}</span>
              </div>
              <div className="bi-card-foot">
                <button type="button" className="btn-secondary btn-xs" onClick={() => { onJumpLine(p.page_id, p.line_id); onClose(); }}>
                  <ExternalLink size={12} /> {L.openLine}
                </button>
              </div>
            </div>
          </div>
        ))}
      </div>
    );
  };

  const renderRerankerResult = (r: Record<string, unknown>) => {
    const accepted = r.accepted === true;
    if (accepted) {
      return (
        <div className="bi-card">
          <div className="bi-card-body">
            <div className="bi-tags-inline">
              <span className="bi-conf-badge"><CheckCircle2 size={13} /> {L.adaptHelps}</span>
            </div>
            <div className="bi-card-meta">
              <span className="mono-num">{L.cerLabel}: {pct(r.baseline_cer)} → {pct(r.reranked_cer)}</span>
            </div>
          </div>
        </div>
      );
    }
    return (
      <div className="bi-card">
        <div className="bi-card-body">
          <div className="bi-tags-inline">
            <span className="bi-reason-tag"><AlertTriangle size={13} /> {L.adaptNotNeeded}</span>
          </div>
          <div className="bi-card-meta">
            <span className="mono-num">{L.examplesChecked}: {num(r.examples_used)}</span>
          </div>
        </div>
      </div>
    );
  };

  const renderShadowResult = (r: Record<string, unknown>) => {
    const statusRaw = typeof r.status === "string" ? r.status : "";
    const statusLabel = statusRaw === "accepted" ? L.profileFits : statusRaw === "rejected" ? L.profileRejected : L.checkOnly;
    const rules = Array.isArray(r.rules)
      ? (r.rules as ShadowRule[])
      : Array.isArray(r.accepted_rules)
        ? (r.accepted_rules as ShadowRule[])
        : [];
    return (
      <div className="bi-card">
        <div className="bi-card-body">
          <div className="bi-tags-inline">
            <span className={statusRaw === "rejected" ? "bi-reason-tag" : "bi-conf-badge"}>
              {statusRaw === "rejected" ? <AlertTriangle size={13} /> : <CheckCircle2 size={13} />} {statusLabel}
            </span>
          </div>
          <div className="bi-card-meta">
            <span className="mono-num">{L.checkedLines}: {num(r.shadow_lines_checked)}</span>
            <span className="mono-num">{L.matched}: {num(r.confirmed_shadow_lines)}</span>
            <span className="mono-num">{L.mismatches}: {pct(r.conflict_rate)}</span>
          </div>
          <div className="bi-confusions-row">
            <span className="bi-confusion-pill">{L.rulesAccepted}: {countOf(r.accepted_rules)}</span>
            <span className="bi-confusion-pill">{L.rulesRejected}: {countOf(r.rejected_rules)}</span>
          </div>
          {rules.length > 0 && (
            <div className="bi-list">
              {rules.slice(0, 8).map((rule, i) => (
                <div key={i} className="bi-card">
                  <div className="bi-card-body">
                    <div className="bi-diff">
                      <span className="bi-word-old">{rule.src}</span>
                      <span className="bi-arrow">→</span>
                      <span className="bi-word-new">{rule.dst}</span>
                    </div>
                    <div className="bi-card-meta">
                      <span className="mono-num">+{num(rule.k_pos)} / -{num(rule.k_neg)}</span>
                      <span className="bi-conf-badge mono-num">{pct(rule.posterior_mean)}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    );
  };

  const jobActive = isActiveJob(job);
  const singleJob = job && job.kind === "single_pass_m7" ? job : null;
  const advancedJob = job && (job.kind === "train_reranker" || job.kind === "shadow_profile") ? job : null;
  const visibleActive = showAllActive ? activeLines : activeLines.slice(0, 5);

  if (section === "advanced") {
    return (
      <div className="bi-panel">
        <div className="popover-footnote">{L.advancedNote}</div>
        <div className="bi-actions-bar">
          <div className="bi-action-btns">
            <button type="button" className="btn-primary btn-xs" disabled={starting || jobActive} onClick={() => void startJob("train_reranker")}>{L.trainBtn}</button>
            <button type="button" className="btn-primary btn-xs" disabled={starting || jobActive} onClick={() => void startJob("shadow_profile")}>{L.shadowBtn}</button>
          </div>
        </div>

        {advancedJob && isActiveJob(advancedJob) && (
          <div className="bi-card">
            <div className="bi-card-body">
              <div className="bi-card-meta">
                <Loader2 size={14} className="spin" />
                <span>{advancedJob.progress.message || (advancedJob.status === "queued" ? L.queued : L.running)}</span>
                {typeof advancedJob.progress.total === "number" && (
                  <span className="mono-num">{advancedJob.progress.done ?? 0}/{advancedJob.progress.total}</span>
                )}
                <button type="button" className="btn-secondary btn-xs" disabled={advancedJob.cancel_requested} onClick={() => void cancelJob()}>
                  <Square size={12} /> {L.cancel}
                </button>
              </div>
            </div>
          </div>
        )}

        {advancedJob && advancedJob.status === "failed" && advancedJob.error && (
          <div className="clusters-error-banner"><AlertTriangle size={14} /> {advancedJob.error}</div>
        )}
        {advancedJob && advancedJob.status === "completed" && advancedJob.result && (
          advancedJob.kind === "train_reranker"
            ? renderRerankerResult(advancedJob.result)
            : renderShadowResult(advancedJob.result)
        )}
      </div>
    );
  }

  return (
    <div className="bi-panel">
      <div className="bi-actions-bar">
        <div><Sparkles size={15} /> {L.title}</div>
        <div className="bi-action-btns">
          <button type="button" className="btn-ghost btn-xs" disabled={loading} onClick={() => { setLoading(true); void loadOverview().finally(() => setLoading(false)); }}>
            <RefreshCw size={13} /> {L.refresh}
          </button>
        </div>
      </div>

      <div className="bi-summary-strip">
        <div className="bi-stat"><div className="bi-stat-label">{L.pages}</div><div className="bi-stat-val mono-num">{state?.pages_count ?? "—"}</div></div>
        <div className="bi-stat"><div className="bi-stat-label">{L.lines}</div><div className="bi-stat-val mono-num">{state?.lines_count ?? "—"}</div></div>
        <div className="bi-stat"><div className="bi-stat-label">{L.confirmed}</div><div className="bi-stat-val mono-num">{state?.locked_lines ?? "—"}</div></div>
        <div className="bi-stat"><div className="bi-stat-label">{L.multiPage}</div><div className="bi-stat-val mono-num">{state?.multi_page_words ?? "—"}</div></div>
      </div>

      <div className="bi-actions-bar">
        <div><AlertTriangle size={14} /> {L.startTitle}</div>
      </div>
      {activeLines.length === 0 ? (
        <div className="bi-empty-sub">{L.startEmpty}</div>
      ) : (
        <>
          <div className="bi-list">
            {visibleActive.map((ln) => (
              <div key={`${ln.page_id}:${ln.line_id}`} className="bi-card">
                <div className="bi-card-body">
                  <div className="bi-card-top">
                    <div className="bi-line-preview archival-text">{ln.text}</div>
                  </div>
                  <div className="bi-tags-inline">
                    <span className="bi-reason-tag">{formatReasonLabel(ln.reason, lang)}</span>
                    {ln.contested_tokens.slice(0, 3).map((tok, i) => (
                      <span key={i} className="bi-confusion-pill">{tok}</span>
                    ))}
                  </div>
                  <div className="bi-card-meta">
                    <span className="bi-conf-badge mono-num">
                      {lang === "ru" ? "Сомнение" : "Uncertainty"}: {Math.round(Math.min(1, Math.max(0, num(ln.uncertainty))) * 100)}%
                    </span>
                    {num(ln.distinct_page_impact) > 0 && (
                      <span className="mono-num">{lang === "ru" ? "Встречается на нескольких стр." : "Spans multiple pages"}</span>
                    )}
                  </div>
                  <div className="bi-card-foot">
                    <button type="button" className="btn-secondary btn-xs" onClick={() => { onJumpLine(ln.page_id, ln.line_id); onClose(); }}>
                      <ExternalLink size={12} /> {L.openLine}
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
          {activeLines.length > 5 && (
            <div className="bi-card-foot">
              <button type="button" className="btn-ghost btn-xs" onClick={() => setShowAllActive((v) => !v)}>
                {showAllActive ? L.showLess : lang === "ru" ? `Показать все ${activeLines.length}` : `Show all ${activeLines.length}`}
              </button>
            </div>
          )}
        </>
      )}

      <div className="bi-actions-bar">
        <div><CheckCircle2 size={14} /> {L.safeTitle}</div>
        <div className="bi-action-btns">
          <button type="button" className="btn-primary btn-xs" disabled={starting || jobActive} onClick={() => void startJob("single_pass_m7")}>{L.safeAction}</button>
        </div>
      </div>

      {singleJob && isActiveJob(singleJob) && (
        <div className="bi-card">
          <div className="bi-card-body">
            <div className="bi-card-meta">
              <Loader2 size={14} className="spin" />
              <span>{singleJob.progress.message || (singleJob.status === "queued" ? L.queued : L.running)}</span>
              {typeof singleJob.progress.total === "number" && (
                <span className="mono-num">{singleJob.progress.done ?? 0}/{singleJob.progress.total}</span>
              )}
              <button type="button" className="btn-secondary btn-xs" disabled={singleJob.cancel_requested} onClick={() => void cancelJob()}>
                <Square size={12} /> {L.cancel}
              </button>
            </div>
          </div>
        </div>
      )}

      {singleJob && singleJob.status === "failed" && singleJob.error && (
        <div className="clusters-error-banner"><AlertTriangle size={14} /> {singleJob.error}</div>
      )}
      {singleJob && singleJob.status === "completed" && singleJob.result && renderSinglePassResult(singleJob.result)}
    </div>
  );
}
