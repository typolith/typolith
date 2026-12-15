import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  FolderUp,
  Loader2,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type { UpdateCheckInfo, UpdateDownloadJob } from "../types";
import { ModalFrame } from "./Modals";

interface UpdateModalProps {
  t: Messages;
  appVersion: string;
  initialInfo: UpdateCheckInfo | null;
  autoCheckEnabled: boolean;
  onToggleAutoCheck: (enabled: boolean) => void;
  onUpdateInfo: (info: UpdateCheckInfo) => void;
  onClose: () => void;
}

function formatBytes(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(0)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function UpdateModal({
  t,
  appVersion,
  initialInfo,
  autoCheckEnabled,
  onToggleAutoCheck,
  onUpdateInfo,
  onClose,
}: UpdateModalProps) {
  const [info, setInfo] = useState<UpdateCheckInfo | null>(initialInfo);
  const [checking, setChecking] = useState<boolean>(false);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [job, setJob] = useState<UpdateDownloadJob | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const [openingAction, setOpeningAction] = useState<"open" | "reveal" | null>(null);

  const runCheck = useCallback(
    async (force: boolean) => {
      setChecking(true);
      setCheckError(null);
      try {
        const res = await fetch(apiUrl(`/api/app/updates?force=${force ? "true" : "false"}`));
        if (!res.ok) {
          throw await extractApiError(res, "en", "project");
        }
        const data = (await res.json()) as UpdateCheckInfo;
        setInfo(data);
        onUpdateInfo(data);
      } catch (err) {
        setCheckError(formatUserError(err, "en", "project"));
      } finally {
        setChecking(false);
      }
    },
    [onUpdateInfo]
  );

  useEffect(() => {
    if (!initialInfo) {
      void runCheck(false);
    }
  }, [initialInfo, runCheck]);

  useEffect(() => {
    if (!job || job.status === "done" || job.status === "error") {
      return;
    }
    let cancelled = false;
    const timer = window.setInterval(() => {
      fetch(apiUrl(`/api/app/updates/download/${encodeURIComponent(job.job_id)}`))
        .then(async (res) => {
          if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
          }
          return (await res.json()) as UpdateDownloadJob;
        })
        .then((next) => {
          if (!cancelled) {
            setJob(next);
            if (next.status === "error" && next.error) {
              setDownloadError(next.error);
            }
          }
        })
        .catch(() => {});
    }, 400);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [job]);

  async function handleStartDownload() {
    if (!info?.recommended_asset) return;
    setDownloadError(null);
    try {
      const res = await fetch(apiUrl("/api/app/updates/download"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ asset_name: info.recommended_asset.name }),
      });
      if (!res.ok) {
        throw await extractApiError(res, "en", "project");
      }
      const next = (await res.json()) as UpdateDownloadJob;
      setJob(next);
    } catch (err) {
      setDownloadError(formatUserError(err, "en", "project"));
    }
  }

  async function handleOpenDownloaded(reveal: boolean) {
    if (!job || job.status !== "done") return;
    setOpeningAction(reveal ? "reveal" : "open");
    setDownloadError(null);
    try {
      const res = await fetch(apiUrl("/api/app/updates/open"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: job.job_id, reveal }),
      });
      if (!res.ok) {
        throw await extractApiError(res, "en", "project");
      }
    } catch (err) {
      setDownloadError(formatUserError(err, "en", "project"));
    } finally {
      setOpeningAction(null);
    }
  }

  const releaseUrl = info?.release_url || "https://github.com/typolith/typolith/releases";
  const asset = info?.recommended_asset ?? null;
  const activeJob =
    job && (job.status === "queued" || job.status === "downloading" || job.status === "verifying");

  const statusText = (() => {
    if (checking) return t.updateCheckingLabel;
    if (checkError) return `${t.updateStatusError}: ${checkError}`;
    if (!info) return t.updateCheckingLabel;
    switch (info.status) {
      case "update_available":
        return `${t.updateStatusAvailable}: v${(info.latest_version || "").replace(/^v/i, "")}`;
      case "up_to_date":
        return t.updateStatusUpToDate;
      case "no_releases":
        return t.updateStatusNoReleases;
      case "offline":
        return t.updateStatusOffline;
      case "rate_limited":
        return t.updateStatusRateLimited;
      default:
        return info.error ? `${t.updateStatusError}: ${info.error}` : t.updateStatusError;
    }
  })();

  const installHint =
    info?.platform_os === "darwin"
      ? t.updateHintMacos
      : info?.platform_os === "win32"
        ? t.updateHintWindows
        : t.updateHintSource;

  return (
    <ModalFrame title={t.updateModalTitle} subtitle={t.updateModalSubtitle} onClose={onClose}>
      <div className="update-modal-body">
        <div className="update-modal-card">
          <div className="update-modal-versions">
            <div className="update-version-cell">
              <span className="update-version-label">{t.updateCurrentVersionLabel}</span>
              <strong className="mono-num">v{info?.current_version || appVersion}</strong>
            </div>
            {info?.latest_version && (
              <div className="update-version-cell">
                <span className="update-version-label">{t.updateLatestVersionLabel}</span>
                <strong className="mono-num">
                  v{info.latest_version.replace(/^v/i, "")}
                </strong>
              </div>
            )}
            <button
              type="button"
              className="tb-btn"
              disabled={checking || Boolean(activeJob)}
              onClick={() => void runCheck(true)}
            >
              {checking ? <Loader2 size={15} className="spin" /> : <RefreshCw size={15} />}
              <span>{t.updateCheckAgainBtn}</span>
            </button>
          </div>

          <div
            className={`update-status-banner is-${
              checking ? "checking" : checkError ? "error" : info?.status ?? "checking"
            }`}
          >
            {checking ? (
              <Loader2 size={16} className="spin" />
            ) : info?.status === "update_available" || info?.status === "up_to_date" ? (
              <CheckCircle2 size={16} />
            ) : (
              <AlertTriangle size={16} />
            )}
            <span>{statusText}</span>
          </div>
        </div>

        {info?.release_notes?.trim() && (
          <div className="update-notes-box">
            <div className="update-notes-head">{t.updateReleaseNotesHeading}</div>
            <pre className="update-notes-text">{info.release_notes.trim()}</pre>
          </div>
        )}

        {info?.update_available && asset && (
          <div className="update-modal-card">
            <div className="update-asset-row">
              <div>
                <div className="update-version-label">{t.updateRecommendedAssetLabel}</div>
                <div className="update-asset-name mono-num">
                  {asset.name}
                  {asset.size_bytes ? ` · ${formatBytes(asset.size_bytes)}` : ""}
                </div>
              </div>
              {(!job || job.status === "error") && (
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => void handleStartDownload()}
                >
                  <Download size={15} />
                  <span>{t.updateDownloadBtn}</span>
                </button>
              )}
            </div>

            {job && (job.status === "queued" || job.status === "downloading" || job.status === "verifying") && (
              <div className="update-progress-wrap">
                <div className="update-progress-label">
                  <Loader2 size={14} className="spin" />
                  <span>
                    {job.status === "verifying" ? t.updateVerifyingLabel : t.updateDownloadingLabel}
                  </span>
                  <span className="mono-num">
                    {Math.round(job.progress_pct)}%
                    {job.bytes_total > 0
                      ? ` (${formatBytes(job.bytes_downloaded)} / ${formatBytes(job.bytes_total)})`
                      : ""}
                  </span>
                </div>
                <div className="update-progress-track">
                  <div
                    className="update-progress-fill"
                    style={{ width: `${Math.max(4, Math.min(100, job.progress_pct))}%` }}
                  />
                </div>
              </div>
            )}

            {job?.status === "done" && (
              <div className="update-done-box">
                <div className="update-done-pills">
                  <span className={job.sha256_verified ? "pill-ok" : "pill-muted"}>
                    <ShieldCheck size={14} />
                    <span>{job.sha256_verified ? t.updateSha256Verified : t.updateSha256Unverified}</span>
                  </span>
                </div>
                {job.saved_path && (
                  <div className="update-saved-path">
                    <span className="update-version-label">{t.updateSavedToLabel}</span>
                    <code className="mono-num">{job.saved_path}</code>
                  </div>
                )}
                <div className="update-done-actions">
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={openingAction !== null}
                    onClick={() => void handleOpenDownloaded(false)}
                  >
                    {openingAction === "open" ? (
                      <Loader2 size={15} className="spin" />
                    ) : (
                      <Download size={15} />
                    )}
                    <span>{t.updateOpenInstallerBtn}</span>
                  </button>
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={openingAction !== null}
                    onClick={() => void handleOpenDownloaded(true)}
                  >
                    {openingAction === "reveal" ? (
                      <Loader2 size={15} className="spin" />
                    ) : (
                      <FolderUp size={15} />
                    )}
                    <span>{t.updateShowInFolderBtn}</span>
                  </button>
                </div>
                <p className="field-help">{installHint}</p>
              </div>
            )}
          </div>
        )}

        {info?.update_available && !asset && (
          <p className="field-help">{installHint}</p>
        )}

        {downloadError && (
          <div className="update-status-banner is-error">
            <AlertTriangle size={16} />
            <span>{downloadError}</span>
          </div>
        )}

        <div className="update-modal-footer">
          <label className="update-autocheck-label">
            <input
              type="checkbox"
              checked={autoCheckEnabled}
              onChange={(e) => onToggleAutoCheck(e.target.checked)}
            />
            <span>{t.updateAutoCheckLabel}</span>
          </label>
          <a
            href={releaseUrl}
            target="_blank"
            rel="noreferrer"
            className="tb-btn update-github-link"
          >
            <ExternalLink size={15} />
            <span>{t.updateOpenGitHubBtn}</span>
          </a>
        </div>
      </div>
    </ModalFrame>
  );
}
