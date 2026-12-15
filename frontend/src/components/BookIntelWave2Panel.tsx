import { AlertTriangle, CheckCircle2, ExternalLink, Layers, Loader2, Play, RefreshCw, Sparkles, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import { apiUrl } from "../platform";
import type { LangCode } from "../types";

export interface BookIntelWave2PanelProps {
  lang: LangCode;
  onJumpLine: (pageId: string, lineId: string) => void;
  onClose: () => void;
  onError: (msg: string | null) => void;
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

export function BookIntelWave2Panel({ lang, onJumpLine, onClose, onError }: BookIntelWave2PanelProps) {
  const [state, setState] = useState<Wave2StateSummary | null>(null);
  const [activeLines, setActiveLines] = useState<Wave2ActiveLine[]>([]);
  const [job, setJob] = useState<Wave2Job | null>(null);
  const [loading, setLoading] = useState(false);
  const [starting, setStarting] = useState(false);
  const timerRef = useRef<number | null>(null);

  const L = lang === "ru"
    ? {
        title: "Адаптация книги · волна 2",
        pages: "Страницы", lines: "Строки", confirmed: "Подтверждено",
        multiPage: "Повторов по томам/страницам", pairs: "Пар замен", refresh: "Обновить",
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
      }
    : {
        title: "Book adaptation · wave 2",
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

  const renderResult = () => {
    if (!job || !job.result) return null;
    const r = job.result;
    if (job.kind === "single_pass_m7") {
      const proposals = Array.isArray(r.proposals) ? (r.proposals as M7Proposal[]) : [];
      return (
        <div className="bi-card">
          <div className="bi-card-body">
            <div className="bi-card-meta">
              <span className="mono-num">{L.evaluated}: {num(r.evaluated_lines)}</span>
              <span className="mono-num">{L.skippedLocked}: {num(r.skipped_locked)}</span>
            </div>
            <div className="bi-empty-sub">{L.proposals}</div>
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
                      <span className="mono-num">score +{num(p.score_gain).toFixed(3)}</span>
                      <span className="mono-num">pages {countOf(p.distinct_page_tokens)}</span>
                    </div>
                    <div className="bi-card-foot">
                      <button type="button" className="btn-secondary btn-xs" onClick={() => { onJumpLine(p.page_id, p.line_id); onClose(); }}>
                        <ExternalLink size={12} /> {L.jump}
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      );
    }
    if (job.kind === "train_reranker") {
      const accepted = r.accepted === true;
      return (
        <div className="bi-card">
          <div className="bi-card-body">
            <div className="bi-tags-inline">
              <span className={accepted ? "bi-conf-badge" : "bi-reason-tag"}>
                {accepted ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />} {accepted ? L.accepted : L.rejected}
              </span>
            </div>
            <div className="bi-card-meta">
              <span className="mono-num">{L.examples}: {num(r.examples_used)}</span>
              <span className="mono-num">{L.groups}: {num(r.n_groups)}</span>
              <span className="mono-num">{L.folds}: {num(r.n_folds)}</span>
            </div>
            <div className="bi-confusions-row">
              <span className="bi-confusion-pill">top1 {pct(r.baseline_top1)} → {pct(r.reranked_top1)}</span>
              <span className="bi-confusion-pill">CER {pct(r.baseline_cer)} → {pct(r.reranked_cer)}</span>
            </div>
          </div>
        </div>
      );
    }
    if (job.kind === "shadow_profile") {
      const statusRaw = typeof r.status === "string" ? r.status : "";
      const statusLabel = statusRaw === "accepted" ? L.accepted : statusRaw === "rejected" ? L.rejected : L.shadowOnly;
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
              <span className="mono-num">{L.shadowChecked}: {num(r.shadow_lines_checked)}</span>
              <span className="mono-num">{L.confirmedShadow}: {num(r.confirmed_shadow_lines)}</span>
              <span className="mono-num">{L.conflictRate}: {pct(r.conflict_rate)}</span>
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
    }
    return null;
  };

  const jobActive = isActiveJob(job);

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
        <div className="bi-stat"><div className="bi-stat-label"><Layers size={12} /> {L.multiPage}</div><div className="bi-stat-val mono-num">{state?.multi_page_words ?? "—"}</div></div>
        <div className="bi-stat"><div className="bi-stat-label">{L.pairs}</div><div className="bi-stat-val mono-num">{state?.confirmed_pair_types ?? "—"}</div></div>
      </div>

      <div className="bi-actions-bar">
        <div><AlertTriangle size={14} /> {L.activeTitle}</div>
      </div>
      {activeLines.length === 0 ? (
        <div className="bi-empty-sub">{L.activeEmpty}</div>
      ) : (
        <div className="bi-list">
          {activeLines.map((ln) => (
            <div key={`${ln.page_id}:${ln.line_id}`} className="bi-card">
              <div className="bi-card-body">
                <div className="bi-card-top">
                  <div className="bi-line-preview archival-text">{ln.text}</div>
                </div>
                <div className="bi-tags-inline">
                  <span className="bi-reason-tag">{ln.reason}</span>
                  {ln.contested_tokens.slice(0, 3).map((tok, i) => (
                    <span key={i} className="bi-confusion-pill">{tok}</span>
                  ))}
                </div>
                <div className="bi-card-meta">
                  <span className="bi-conf-badge mono-num">Δ {num(ln.uncertainty).toFixed(2)}</span>
                  <span className="mono-num">score {num(ln.expected_fixes).toFixed(2)}</span>
                </div>
                <div className="bi-card-foot">
                  <button type="button" className="btn-secondary btn-xs" onClick={() => { onJumpLine(ln.page_id, ln.line_id); onClose(); }}>
                    <ExternalLink size={12} /> {L.jump}
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="bi-actions-bar">
        <div><Play size={14} /> {L.jobsTitle}</div>
        <div className="bi-action-btns">
          <button type="button" className="btn-primary btn-xs" disabled={starting || jobActive} onClick={() => void startJob("single_pass_m7")}>{L.singlePass}</button>
          <button type="button" className="btn-primary btn-xs" disabled={starting || jobActive} onClick={() => void startJob("train_reranker")}>{L.trainReranker}</button>
          <button type="button" className="btn-primary btn-xs" disabled={starting || jobActive} onClick={() => void startJob("shadow_profile")}>{L.shadowProfile}</button>
        </div>
      </div>

      {jobActive && job && (
        <div className="bi-card">
          <div className="bi-card-body">
            <div className="bi-card-meta">
              <Loader2 size={14} className="spin" />
              <span>{job.progress.message || (job.status === "queued" ? L.queued : L.running)}</span>
              {typeof job.progress.total === "number" && (
                <span className="mono-num">{job.progress.done ?? 0}/{job.progress.total}</span>
              )}
              <button type="button" className="btn-secondary btn-xs" disabled={job.cancel_requested} onClick={() => void cancelJob()}>
                <Square size={12} /> {L.cancel}
              </button>
            </div>
          </div>
        </div>
      )}

      {job && job.status === "failed" && job.error && (
        <div className="clusters-error-banner"><AlertTriangle size={14} /> {job.error}</div>
      )}
      {job && job.status === "completed" && job.result && renderResult()}
    </div>
  );
}
