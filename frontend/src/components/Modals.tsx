import {
  AlertTriangle,
  BookOpen,
  BookType,
  Check,
  CheckCircle2,
  ChevronDown,
  Code2,
  Cpu,
  Download,
  ExternalLink,
  FileCode2,
  FileSpreadsheet,
  FileText,
  FolderUp,
  GraduationCap,
  History,
  Layers,
  Loader2,
  RefreshCw,
  ReplaceAll,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Store,
  Trash2,
  UploadCloud,
  Wrench,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  ComputeDevice,
  CorrectionsDatasetDryRun,
  EnginesInfo,
  ExportFormat,
  ExportPluginInfo,
  FontPreset,
  LangCode,
  ModelInstallJob,
  OrthographyLintResponse,
  PageSummary,
  PowerMode,
  ProjectInfo,
  QaIssueKind,
  QaReport,
  QualityPassportResponse,
  RegistryModelEntry,
  ReplaceResponse,
  ReprintPaper,
  RestoreScanMode,
  RubricPreprocessMode,
  ScriptProfile,
  TrainPreview,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";

function formatLineStatus(status: string, t: Messages): string {
  switch (status) {
    case "ok":
      return t.statusOk;
    case "low_conf":
      return t.statusLowConf;
    case "disagree":
      return t.statusDisagree;
    case "verified":
      return t.statusVerified;
    default:
      return status;
  }
}

interface ModalFrameProps {
  title: string;
  subtitle?: string;
  closeLabel?: string;
  onClose: () => void;
  children: React.ReactNode;
  wide?: boolean;
}

export function ModalFrame({ title, subtitle, onClose, children, wide }: ModalFrameProps) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (document.querySelector(".csel-menu")) return;
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div
        className={wide ? "modal-card modal-wide" : "modal-card"}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div>
            <h2>{title}</h2>
            {subtitle && <p className="modal-sub">{subtitle}</p>}
          </div>
        </div>
        <div className="modal-body">{children}</div>
      </div>
    </div>
  );
}

/* ---------------- Import Modal ---------------- */

interface ImportModalProps {
  t: Messages;
  busy: boolean;
  onClose: () => void;
  onUploadFiles: (
    files: FileList,
    dpi: number,
    markVerified: boolean,
    splitSpreads?: boolean
  ) => Promise<void>;
  onImportPath: (path: string, dpi: number, splitSpreads?: boolean) => Promise<void>;
}

export function ImportModal({
  t,
  busy,
  onClose,
  onUploadFiles,
  onImportPath,
}: ImportModalProps) {
  const [selectedFiles, setSelectedFiles] = useState<FileList | null>(null);
  const [dpi, setDpi] = useState(300);
  const [markVerified, setMarkVerified] = useState(false);
  const [splitSpreads, setSplitSpreads] = useState(false);
  const [localPath, setLocalPath] = useState("");

  return (
    <ModalFrame title={t.importTitle} onClose={onClose}>
      <div className="import-drop-panel">
        <UploadCloud size={32} className="muted" />
        <p>{t.importDropText}</p>
        <label className="btn-primary file-picker-label">
          <span>{t.importChooseFiles}</span>
          <input
            type="file"
            multiple
            accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp,.pdf,.djvu,.zip,.xml"
            onChange={(e) => setSelectedFiles(e.target.files)}
            hidden
          />
        </label>
        {selectedFiles && selectedFiles.length > 0 && (
          <div className="selected-files-note mono-num">
            {t.importSelectedCount} {selectedFiles.length}
          </div>
        )}
      </div>

      <div className="form-grid-2">
        <label className="field">
          <span>{t.importDpiLabel}</span>
          <input
            type="number"
            min={72}
            max={1200}
            value={dpi}
            onChange={(e) => setDpi(Number(e.target.value) || 300)}
          />
        </label>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={markVerified}
            onChange={(e) => setMarkVerified(e.target.checked)}
          />
          <span>{t.importMarkVerified}</span>
        </label>
      </div>

      <label className="checkbox-field">
        <input
          type="checkbox"
          checked={splitSpreads}
          onChange={(e) => setSplitSpreads(e.target.checked)}
        />
        <span>{t.importSplitSpreads}</span>
      </label>

      <div className="modal-actions-row">
        <button
          type="button"
          className="btn-primary"
          disabled={busy || !selectedFiles || selectedFiles.length === 0}
          onClick={async () => {
            if (selectedFiles) {
              await onUploadFiles(selectedFiles, dpi, markVerified, splitSpreads);
              onClose();
            }
          }}
        >
          <UploadCloud size={16} />
          <span>{t.importRunUpload}</span>
        </button>
      </div>

      <div className="modal-divider" />

      <label className="field">
        <span>{t.importPathLabel}</span>
        <div className="inline-input-row">
          <input
            type="text"
            value={localPath}
            onChange={(e) => setLocalPath(e.target.value)}
            placeholder="/path/to/scans_or_book.pdf"
          />
          <button
            type="button"
            className="tb-btn"
            disabled={busy || !localPath.trim()}
            onClick={async () => {
              await onImportPath(localPath.trim(), dpi, splitSpreads);
              onClose();
            }}
          >
            <FolderUp size={16} />
            <span>{t.importRunPath}</span>
          </button>
        </div>
      </label>
    </ModalFrame>
  );
}

/* ---------------- Export Modal ---------------- */

interface ExportModalProps {
  t: Messages;
  busy: boolean;
  initialFormat: ExportFormat;
  activePageId: string | null;
  selectedPageIds: string[];
  totalPages: number;
  exportPlugins?: ExportPluginInfo[];
  onClose: () => void;
  onExport: (
    fmt: ExportFormat,
    dpi: number,
    onlyVerified: boolean,
    pageIds?: string[] | null,
    reprintOptions?: { paper?: ReprintPaper; includeOrnaments?: boolean; dehyphenate?: boolean }
  ) => Promise<void>;
}

const EXPORT_CARDS: Array<{
  id: ExportFormat;
  title: string;
  ext: string;
  descRu: string;
  descEn: string;
  Icon: React.ComponentType<{ size?: number }>;
}> = [
  {
    id: "pdf",
    title: "Searchable PDF",
    ext: ".pdf",
    descRu: "Скан + невидимый векторный слой ActualText с поиском титл и греческого.",
    descEn: "Scan with hidden ActualText layer for Unicode & diacritics search.",
    Icon: FileText,
  },
  {
    id: "reprint-pdf",
    title: "Reprint PDF 1:1",
    ext: ".pdf",
    descRu: "Чистый перенабор 1 в 1 в точных координатах книги — живой текст, киноварь и орнаменты без фона скана.",
    descEn: "Clean 1:1 typeset PDF at exact page coordinates with live text, rubrication, and ornaments.",
    Icon: BookType,
  },
  {
    id: "alto",
    title: "ALTO 4.4 XML",
    ext: ".zip",
    descRu: "Библиотечный стандарт координат слов/строк для OCR-D и Kitodo.",
    descEn: "Archival library layout XML with word coordinates for OCR-D.",
    Icon: FileCode2,
  },
  {
    id: "tei",
    title: "TEI P5 XML",
    ext: ".tei.xml",
    descRu: "Академическое издание с facsimile/zone и разметкой киновари.",
    descEn: "Scholarly TEI P5 edition with facsimile zones and rubrication.",
    Icon: Code2,
  },
  {
    id: "tei-lex0",
    title: "TEI Lex-0",
    ext: ".lex0.tei.xml",
    descRu: "Структурированный XML словаря (<entry>/<form>/<gramGrp>/<sense>) и зоны.",
    descEn: "Structured dictionary TEI Lex-0 XML (<entry>/<form>/<gramGrp>/<sense>) with zones.",
    Icon: BookOpen,
  },
  {
    id: "dict-json",
    title: "Dictionary JSON",
    ext: ".json",
    descRu: "Разобранные статьи словаря: леммы, пометы, значения, цитаты и отсылки.",
    descEn: "Parsed dictionary entries JSON: lemmas, labels, senses, citations, and cross-refs.",
    Icon: FileCode2,
  },
  {
    id: "dict-sqlite",
    title: "Dictionary SQLite",
    ext: ".sqlite",
    descRu: "База SQLite с полнотекстовым индексом FTS5 по статьям и цитатам.",
    descEn: "Indexed SQLite database with FTS5 full-text search across entries and citations.",
    Icon: FileSpreadsheet,
  },
  {
    id: "docx",
    title: "Word (DOCX)",
    ext: ".docx",
    descRu: "Редактируемый документ с киноварью #A92626 и историческим шрифтом.",
    descEn: "Word document preserving rubrication spans and historical typography.",
    Icon: BookOpen,
  },
  {
    id: "epub3",
    title: "EPUB 3.3",
    ext: ".epub",
    descRu: "Электронная книга с разбивкой по главам, встроенными шрифтами, киноварью и сносками.",
    descEn: "Reflowable e-book with chapters, embedded historical fonts, rubrication, and footnotes.",
    Icon: BookOpen,
  },
  {
    id: "markdown",
    title: "Markdown",
    ext: ".md",
    descRu: "Чистый структурированный текст с пагинацией и стилями.",
    descEn: "Clean structured Markdown with regions and inline emphasis.",
    Icon: FileSpreadsheet,
  },
  {
    id: "dual-layer",
    title: "Двухслойный текст",
    ext: ".txt",
    descRu: "Парный текст по страницам: оригинал со знаками + современный слой.",
    descEn: "Paired page-by-page text: original script alongside modern normalized text.",
    Icon: FileText,
  },
  {
    id: "html-reader",
    title: "Offline HTML Reader",
    ext: ".zip",
    descRu: "Автономный HTML-просмотрщик (скан + текст с синхронизацией и поиском, работает без сети).",
    descEn: "Self-contained offline HTML+scan reader archive with bidirectional sync and search.",
    Icon: ExternalLink,
  },
  {
    id: "pagexml",
    title: "PAGE XML 2019",
    ext: ".zip",
    descRu: "Полный канонический набор PAGE XML страниц и манифеста.",
    descEn: "Canonical PAGE XML 2019-07-15 archive compatible with Transkribus.",
    Icon: FileCode2,
  },
  {
    id: "train-bundle",
    title: "Kraken Train Bundle",
    ext: ".zip",
    descRu: "Кропы, *.gt.txt, page-disjoint списки, скрипт ketos и Colab.",
    descEn: "Line crops, ground truth, page-disjoint split & ketos scripts.",
    Icon: GraduationCap,
  },
];

const EXPORT_READING_IDS = new Set<ExportFormat>([
  "pdf",
  "reprint-pdf",
  "docx",
  "epub3",
  "html-reader",
  "markdown",
  "dual-layer",
]);

export function ExportModal({
  t,
  busy,
  initialFormat,
  activePageId,
  selectedPageIds,
  totalPages,
  exportPlugins = [],
  onClose,
  onExport,
}: ExportModalProps) {
  const [selected, setSelected] = useState<ExportFormat>(initialFormat);
  const [scope, setScope] = useState<"all" | "selected" | "current">(
    selectedPageIds.length > 0 ? "selected" : "all"
  );
  const [dpi, setDpi] = useState(300);
  const [onlyVerified, setOnlyVerified] = useState(true);
  const [paper, setPaper] = useState<ReprintPaper>("white");
  const [includeOrnaments, setIncludeOrnaments] = useState(true);
  const [dehyphenate, setDehyphenate] = useState(false);
  const isRu = t.exportBtn === "Экспорт";
  const isExternalPlugin = useMemo(
    () => exportPlugins.some((p) => p.id === selected),
    [exportPlugins, selected]
  );

  const paperOptions = useMemo<Array<SelectOption<ReprintPaper>>>(
    () => [
      { value: "white", label: t.reprintPaperWhite },
      { value: "warm", label: t.reprintPaperWarm },
    ],
    [t.reprintPaperWhite, t.reprintPaperWarm]
  );

  const scopeOptions = useMemo<Array<SelectOption<"all" | "selected" | "current">>>(() => {
    const opts: Array<SelectOption<"all" | "selected" | "current">> = [
      { value: "all", label: `${t.exportScopeAll} (${totalPages})` },
    ];
    if (selectedPageIds.length > 0) {
      opts.push({
        value: "selected",
        label: `${t.exportScopeSelected} (${selectedPageIds.length})`,
      });
    }
    if (activePageId) {
      opts.push({
        value: "current",
        label: `${t.exportScopeCurrent} (${activePageId})`,
      });
    }
    return opts;
  }, [t, totalPages, selectedPageIds.length, activePageId]);

  const resolvedPageIds: string[] | null =
    scope === "selected" && selectedPageIds.length > 0
      ? selectedPageIds
      : scope === "current" && activePageId
        ? [activePageId]
        : null;

  const renderExportCard = ({
    id,
    title,
    ext,
    descRu,
    descEn,
    Icon,
  }: (typeof EXPORT_CARDS)[number]) => {
    const cardTitle =
      id === "epub3"
        ? t.exportEpub3Label
        : id === "dual-layer"
          ? t.exportDualLayerLabel
          : title;
    const cardExt = id === "epub3" ? t.exportEpub3Badge : ext;
    const cardDesc =
      id === "epub3"
        ? t.exportEpub3Desc
        : id === "dual-layer"
          ? t.exportDualLayerDesc
          : isRu
            ? descRu
            : descEn;
    return (
      <button
        key={id}
        type="button"
        className={selected === id ? "export-card active" : "export-card"}
        onClick={() => setSelected(id)}
      >
        <div className="export-card-top">
          <Icon size={17} />
          <strong>{cardTitle}</strong>
          <span className="export-ext mono-num">{cardExt}</span>
        </div>
        <p>{cardDesc}</p>
      </button>
    );
  };

  return (
    <ModalFrame title={t.exportTitle} subtitle={t.exportSub} onClose={onClose} wide>
      <div className="export-group-heading">{t.exportGroupReading}</div>
      <div className="export-grid">
        {EXPORT_CARDS.filter((c) => EXPORT_READING_IDS.has(c.id)).map(renderExportCard)}
      </div>

      <div className="export-group-heading">{t.exportGroupScholarly}</div>
      <div className="export-grid">
        {EXPORT_CARDS.filter((c) => !EXPORT_READING_IDS.has(c.id)).map(renderExportCard)}
      </div>

      {exportPlugins.length > 0 && (
        <>
          <p className="modal-sub">{t.exportPluginsHeading}</p>
          <div className="export-grid">
            {exportPlugins.map((plugin) => (
              <button
                key={plugin.id}
                type="button"
                className={selected === plugin.id ? "export-card active" : "export-card"}
                onClick={() => {
                  setSelected(plugin.id);
                  setDehyphenate(true);
                }}
              >
                <div className="export-card-top">
                  <Code2 size={17} />
                  <strong>{isRu ? plugin.label_ru || plugin.label : plugin.label}</strong>
                  <span className="export-ext mono-num">{plugin.ext}</span>
                </div>
                <p>
                  {isRu
                    ? plugin.description_ru || plugin.description
                    : plugin.description || t.exportPluginBadge}
                </p>
              </button>
            ))}
          </div>
        </>
      )}

      {selected === "pdf" ||
      selected === "reprint-pdf" ||
      selected === "train-bundle" ? (
        <div className="form-grid-2 export-options-row">
          <label className="field">
            <span>{t.exportScopeLabel}</span>
            <CustomSelect
              size="md"
              value={scope}
              options={scopeOptions}
              onChange={setScope}
              ariaLabel={t.exportScopeLabel}
            />
          </label>
          {(selected === "pdf" || selected === "reprint-pdf") && (
            <label className="field">
              <span>{t.exportDpi}</span>
              <input
                type="number"
                min={72}
                max={1200}
                value={dpi}
                onChange={(e) => setDpi(Number(e.target.value) || 300)}
              />
            </label>
          )}
          {selected === "train-bundle" && (
            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={onlyVerified}
                onChange={(e) => setOnlyVerified(e.target.checked)}
              />
              <span>{t.exportOnlyVerified}</span>
            </label>
          )}
        </div>
      ) : (
        <label className="field">
          <span>{t.exportScopeLabel}</span>
          <CustomSelect
            size="md"
            value={scope}
            options={scopeOptions}
            onChange={setScope}
            ariaLabel={t.exportScopeLabel}
          />
        </label>
      )}

      {selected === "reprint-pdf" && (
        <div className="form-grid-2">
          <label className="field">
            <span>{t.exportPaperLabel}</span>
            <CustomSelect
              size="md"
              value={paper}
              options={paperOptions}
              onChange={setPaper}
              ariaLabel={t.exportPaperLabel}
            />
          </label>
          <label className="checkbox-field">
            <input
              type="checkbox"
              checked={includeOrnaments}
              onChange={(e) => setIncludeOrnaments(e.target.checked)}
            />
            <span>{t.exportIncludeOrnaments}</span>
          </label>
        </div>
      )}

      {(selected === "markdown" ||
        selected === "docx" ||
        selected === "epub3" ||
        selected === "tei" ||
        selected === "tei-lex0" ||
        selected === "dict-json" ||
        selected === "dict-sqlite" ||
        selected === "html-reader" ||
        isExternalPlugin) && (
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={dehyphenate}
            onChange={(e) => setDehyphenate(e.target.checked)}
          />
          <span>{t.exportDehyphenate}</span>
        </label>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={busy}
          onClick={async () => {
            await onExport(
              selected,
              dpi,
              selected === "train-bundle" ? onlyVerified : false,
              resolvedPageIds,
              selected === "reprint-pdf"
                ? { paper, includeOrnaments }
                : selected === "markdown" ||
                    selected === "docx" ||
                    selected === "epub3" ||
                    selected === "tei" ||
                    selected === "tei-lex0" ||
                    selected === "dict-json" ||
                    selected === "dict-sqlite" ||
                    selected === "html-reader"
                  ? { dehyphenate }
                  : undefined
            );
            onClose();
          }}
        >
          <Download size={15} />
          <span>{t.exportRun}</span>
        </button>
      </div>
    </ModalFrame>
  );
}

/* ---------------- VLM Modal ---------------- */

interface VlmModalProps {
  t: Messages;
  busy: boolean;
  baseUrl: string;
  model: string;
  threshold: string;
  onChangeBaseUrl: (v: string) => void;
  onChangeModel: (v: string) => void;
  onChangeThreshold: (v: string) => void;
  onRunVerify: (forceAll: boolean) => Promise<void>;
  onRunHardSpans?: (opts: {
    maxFraction: number;
    maxItems: number;
    applyChanges: boolean;
  }) => Promise<void>;
  onClose: () => void;
}

export function VlmModal({
  t,
  busy,
  baseUrl,
  model,
  threshold,
  onChangeBaseUrl,
  onChangeModel,
  onChangeThreshold,
  onRunVerify,
  onRunHardSpans,
  onClose,
}: VlmModalProps) {
  const [mode, setMode] = useState<"page" | "hard_spans">("page");
  const [forceAll, setForceAll] = useState(false);
  const [maxFractionPct, setMaxFractionPct] = useState("1");
  const [maxItemsStr, setMaxItemsStr] = useState("64");
  const [applyChanges, setApplyChanges] = useState(true);

  const parsedPct = Number.parseFloat(maxFractionPct);
  const clampedFraction = Number.isFinite(parsedPct)
    ? Math.max(0.001, Math.min(0.25, parsedPct / 100))
    : 0.01;
  const parsedMaxItems = Number.parseInt(maxItemsStr, 10);
  const clampedMaxItems = Number.isFinite(parsedMaxItems)
    ? Math.max(1, Math.min(256, parsedMaxItems))
    : 64;

  return (
    <ModalFrame title={t.vlmTitle} subtitle={t.vlmSub} onClose={onClose}>
      {onRunHardSpans && (
        <div className="segmented-control" role="tablist" aria-label={t.vlmTitle}>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "page"}
            className={`seg-btn ${mode === "page" ? "active" : ""}`}
            onClick={() => setMode("page")}
          >
            {t.vlmModePage}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "hard_spans"}
            className={`seg-btn ${mode === "hard_spans" ? "active" : ""}`}
            onClick={() => setMode("hard_spans")}
          >
            {t.vlmModeHardSpans}
          </button>
        </div>
      )}

      <label className="field">
        <span>{t.vlmUrl}</span>
        <input
          type="text"
          value={baseUrl}
          onChange={(e) => onChangeBaseUrl(e.target.value)}
          placeholder="http://127.0.0.1:8000/v1"
        />
      </label>

      {mode === "page" ? (
        <>
          <div className="form-grid-2">
            <label className="field">
              <span>{t.vlmModel}</span>
              <input
                type="text"
                value={model}
                onChange={(e) => onChangeModel(e.target.value)}
                placeholder="Qwen/Qwen3-VL-8B-Instruct"
              />
            </label>
            <label className="field">
              <span>{t.vlmThreshold}</span>
              <input
                type="text"
                value={threshold}
                onChange={(e) => onChangeThreshold(e.target.value)}
              />
            </label>
          </div>

          <label className="checkbox-field">
            <input
              type="checkbox"
              checked={forceAll}
              onChange={(e) => setForceAll(e.target.checked)}
            />
            <span>{t.vlmForceAll}</span>
          </label>
        </>
      ) : (
        <>
          <p className="modal-sub">{t.vlmHardSpansHint}</p>
          <label className="field">
            <span>{t.vlmModel}</span>
            <input
              type="text"
              value={model}
              onChange={(e) => onChangeModel(e.target.value)}
              placeholder="Qwen/Qwen3-VL-8B-Instruct"
            />
          </label>
          <div className="form-grid-2">
            <label className="field">
              <span>{t.vlmMaxFraction}</span>
              <input
                type="number"
                min={0.1}
                max={25}
                step={0.5}
                value={maxFractionPct}
                onChange={(e) => setMaxFractionPct(e.target.value)}
              />
            </label>
            <label className="field">
              <span>{t.vlmMaxItems}</span>
              <input
                type="number"
                min={1}
                max={256}
                step={1}
                value={maxItemsStr}
                onChange={(e) => setMaxItemsStr(e.target.value)}
              />
            </label>
          </div>

          <label className="checkbox-field">
            <input
              type="checkbox"
              checked={applyChanges}
              onChange={(e) => setApplyChanges(e.target.checked)}
            />
            <span>{t.vlmApplyChanges}</span>
          </label>
        </>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        {mode === "page" ? (
          <button
            type="button"
            className="btn-primary"
            disabled={busy}
            onClick={async () => {
              await onRunVerify(forceAll);
              onClose();
            }}
          >
            <Sparkles size={15} />
            <span>{t.vlmRun}</span>
          </button>
        ) : (
          <button
            type="button"
            className="btn-primary"
            disabled={busy || !onRunHardSpans}
            onClick={async () => {
              if (!onRunHardSpans) return;
              await onRunHardSpans({
                maxFraction: clampedFraction,
                maxItems: clampedMaxItems,
                applyChanges,
              });
              onClose();
            }}
          >
            <Sparkles size={15} />
            <span>{t.vlmRunHardSpans}</span>
          </button>
        )}
      </div>
    </ModalFrame>
  );
}

/* ---------------- Train Bundle Modal ---------------- */

interface TrainModalProps {
  t: Messages;
  busy: boolean;
  onDownloadBundle: (onlyVerified: boolean) => Promise<void>;
  onClose: () => void;
}

export function TrainModal({ t, busy, onDownloadBundle, onClose }: TrainModalProps) {
  const [onlyVerified, setOnlyVerified] = useState(true);
  const [preview, setPreview] = useState<TrainPreview | null>(null);
  const [flywheelDryRun, setFlywheelDryRun] = useState<CorrectionsDatasetDryRun | null>(null);
  const [flywheelDownloading, setFlywheelDownloading] = useState(false);

  useEffect(() => {
    fetch(apiUrl(`/api/train-preview?only_verified=${onlyVerified}&val_ratio=0.15`))
      .then((r) => r.json())
      .then((data: TrainPreview) => setPreview(data))
      .catch(() => setPreview(null));
  }, [onlyVerified]);

  useEffect(() => {
    fetch(apiUrl("/api/project/export-corrections-dataset"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        only_changed: true,
        include_images: true,
        anonymize_ids: true,
        dry_run: true,
      }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((data: CorrectionsDatasetDryRun | null) => setFlywheelDryRun(data))
      .catch(() => setFlywheelDryRun(null));
  }, []);

  async function handleDownloadFlywheelZip() {
    setFlywheelDownloading(true);
    try {
      const res = await fetch(apiUrl("/api/project/export-corrections-dataset"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          only_changed: true,
          include_images: true,
          anonymize_ids: true,
          dry_run: false,
        }),
      });
      if (!res.ok) return;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "typolith_corrections.zip";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } finally {
      setFlywheelDownloading(false);
    }
  }

  return (
    <ModalFrame title={t.trainTitle} subtitle={t.trainSub} onClose={onClose}>
      <label className="checkbox-field">
        <input
          type="checkbox"
          checked={onlyVerified}
          onChange={(e) => setOnlyVerified(e.target.checked)}
        />
        <span>{t.exportOnlyVerified}</span>
      </label>

      {preview && (
        <div className="train-metrics-grid">
          <div className="metric-box">
            <span className="metric-label">{t.trainEligiblePages}</span>
            <strong className="mono-num">{preview.eligible_pages}</strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">{t.trainTrainSplit}</span>
            <strong className="mono-num">
              {preview.train_lines} ({preview.train_pages.length} pp.)
            </strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">{t.trainValSplit}</span>
            <strong className="mono-num">
              {preview.val_lines} ({preview.val_pages.length} pp.)
            </strong>
          </div>
        </div>
      )}

      {preview?.alphabet_coverage && preview.eligible_lines > 0 && (
        <div className="alphabet-coverage-box">
          <div className="coverage-head-row">
            <strong>{t.trainAlphabetTitle}</strong>
            <span className="mono-num muted">
              {t.trainUniqueChars}: {preview.alphabet_coverage.unique_chars} · {t.trainReadyChars}:{" "}
              {preview.alphabet_coverage.ready_chars}/{preview.alphabet_coverage.unique_chars}
            </span>
          </div>

          {preview.alphabet_coverage.rare_chars.length > 0 && (
            <div className="coverage-subblock">
              <span className="coverage-label">{t.trainRareChars}</span>
              <div className="char-chip-row">
                {preview.alphabet_coverage.rare_chars.slice(0, 24).map((item) => (
                  <span
                    key={item.codepoint}
                    className="char-chip char-chip-rare archival-text"
                    title={item.codepoint}
                  >
                    {item.char} <small className="mono-num">×{item.count}</small>
                  </span>
                ))}
              </div>
            </div>
          )}

          {preview.alphabet_coverage.missing_profile_chars.length > 0 && (
            <div className="coverage-subblock">
              <span className="coverage-label">{t.trainMissingProfile}</span>
              <div className="char-chip-row">
                {preview.alphabet_coverage.missing_profile_chars.map((item) => (
                  <span
                    key={item.codepoint}
                    className="char-chip char-chip-missing archival-text"
                    title={item.codepoint}
                  >
                    {item.char} <small className="mono-num">×0</small>
                  </span>
                ))}
              </div>
            </div>
          )}

          {preview.alphabet_coverage.rare_chars.length === 0 &&
            preview.alphabet_coverage.missing_profile_chars.length === 0 && (
              <div className="coverage-ok-note">
                <CheckCircle2 size={14} />
                <span>{t.trainCoverageOk}</span>
              </div>
            )}
        </div>
      )}

      {preview?.warning === "single_page_no_val" && (
        <div className="warn-box">{t.trainSinglePageWarn}</div>
      )}
      {preview?.warning === "no_eligible_lines" && (
        <div className="warn-box">{t.trainNoLinesWarn}</div>
      )}

      <div className="flywheel-box">
        <div className="flywheel-head">
          <div>
            <strong>{t.trainFlywheelTitle}</strong>
            <p className="muted flywheel-desc">{t.trainFlywheelDesc}</p>
          </div>
          <button
            type="button"
            className="tb-btn"
            disabled={
              flywheelDownloading ||
              !flywheelDryRun ||
              flywheelDryRun.manifest.exported_samples === 0
            }
            onClick={() => void handleDownloadFlywheelZip()}
          >
            {flywheelDownloading ? (
              <Loader2 size={14} className="spin" />
            ) : (
              <Download size={14} />
            )}
            <span>{t.trainFlywheelBtn}</span>
          </button>
        </div>
        {flywheelDryRun && (
          <div className="mono-num flywheel-meta">
            {flywheelDryRun.manifest.exported_samples > 0
              ? `${flywheelDryRun.manifest.exported_samples} ${t.trainFlywheelReady}`
              : t.trainFlywheelNone}
          </div>
        )}
      </div>

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={busy || !preview || preview.eligible_lines === 0}
          onClick={async () => {
            await onDownloadBundle(onlyVerified);
            onClose();
          }}
        >
          <GraduationCap size={15} />
          <span>{t.trainDownload}</span>
        </button>
      </div>
    </ModalFrame>
  );
}

/* ---------------- Settings Drawer ---------------- */

interface SettingsDrawerProps {
  t: Messages;
  lang: LangCode;
  project: ProjectInfo | null;
  engines: EnginesInfo | null;
  fontPreset: FontPreset;
  powerMode: PowerMode;
  computeDevice: ComputeDevice;
  restoreScan: RestoreScanMode;
  rubricPreprocess: RubricPreprocessMode;
  busy: boolean;
  onChangeFontPreset: (preset: FontPreset) => void;
  onChangePowerMode: (mode: PowerMode) => void;
  onChangeComputeDevice: (device: ComputeDevice) => void;
  onChangeRestoreScan: (mode: RestoreScanMode) => void;
  onChangeRubricPreprocess: (mode: RubricPreprocessMode) => void;
  onSaveProject: (payload: {
    name: string;
    script_profile: ScriptProfile;
    raise_top_px: number;
    auto_raise_top: boolean;
    eynollah_models_dir?: string | null;
  }) => Promise<void>;
  onNotify?: (msg: string) => void;
  onReindex: () => Promise<void>;
  onOpenModelCatalog: () => void;
  onOpenProcessingLog: () => void;
  onOpenUpdates: () => void;
  updateAvailable?: boolean;
  onClose: () => void;
}

interface BookPresetSpec {
  id: "synodal" | "dictionary" | "hsbm" | "field";
  raise_top_px: number;
  restore: RestoreScanMode;
  cinnabar?: RubricPreprocessMode;
  script_profile?: ScriptProfile;
}

const BOOK_PRESETS: BookPresetSpec[] = [
  {
    id: "synodal",
    raise_top_px: 52,
    restore: "auto",
    cinnabar: "auto",
    script_profile: "cu-synodal",
  },
  {
    id: "dictionary",
    raise_top_px: 36,
    restore: "off",
  },
  {
    id: "hsbm",
    raise_top_px: 36,
    restore: "off",
    script_profile: "belarusian-hist",
  },
  {
    id: "field",
    raise_top_px: 48,
    restore: "restore",
    cinnabar: "auto",
  },
];

function formatOnnxProviders(providers: string[]): string[] {
  return providers
    .map((p) => p.replace(/ExecutionProvider$/, ""))
    .filter((p) => p && p !== "Azure");
}

export function SettingsDrawer({
  t,
  lang,
  project,
  engines,
  fontPreset,
  powerMode,
  computeDevice,
  restoreScan,
  rubricPreprocess,
  busy,
  onChangeFontPreset,
  onChangePowerMode,
  onChangeComputeDevice,
  onChangeRestoreScan,
  onChangeRubricPreprocess,
  onSaveProject,
  onNotify,
  onReindex,
  onOpenModelCatalog,
  onOpenProcessingLog,
  onOpenUpdates,
  updateAvailable,
  onClose,
}: SettingsDrawerProps) {
  const [name, setName] = useState(project?.manifest.name ?? "");
  const [profile, setProfile] = useState<ScriptProfile>(
    (project?.manifest.script_profile as ScriptProfile) || "cu-synodal"
  );
  const [raiseTop, setRaiseTop] = useState(project?.manifest.raise_top_px ?? 52);
  const [autoRaiseTop, setAutoRaiseTop] = useState(project?.manifest.auto_raise_top ?? true);
  const [eynollahModelsDir, setEynollahModelsDir] = useState(
    project?.manifest.eynollah_models_dir ?? ""
  );
  const [showAdvancedLayout, setShowAdvancedLayout] = useState(false);
  const [showEngineDiag, setShowEngineDiag] = useState(false);

  useEffect(() => {
    if (project) {
      setName(project.manifest.name);
      setProfile((project.manifest.script_profile as ScriptProfile) || "cu-synodal");
      setRaiseTop(project.manifest.raise_top_px);
      setAutoRaiseTop(project.manifest.auto_raise_top ?? true);
      setEynollahModelsDir(project.manifest.eynollah_models_dir ?? "");
    }
  }, [project]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest('[data-typolith-portal="true"]')) return;
      if (e.key === "Escape") {
        if (document.querySelector(".csel-menu")) return;
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const profileOptions = useMemo<Array<SelectOption<ScriptProfile>>>(
    () => [
      { value: "cu-synodal", label: t.profileCuTitle, description: t.profileCuDesc },
      { value: "cu-prenikon", label: t.profileCuPrenikonTitle, description: t.profileCuPrenikonDesc },
      { value: "pre-1918", label: t.profilePre1918Title, description: t.profilePre1918Desc },
      { value: "belarusian-hist", label: t.profileBelTitle, description: t.profileBelDesc },
      { value: "polytonic", label: t.profilePolyTitle, description: t.profilePolyDesc },
      { value: "en-liturgical", label: t.profileEnLitTitle, description: t.profileEnLitDesc },
    ],
    [t]
  );

  const fontOptions = useMemo<Array<SelectOption<FontPreset>>>(
    () => [
      { value: "auto", label: t.fontPresetAuto },
      { value: "academic", label: t.fontPresetAcademic },
      { value: "slavonic", label: t.fontPresetSlavonic },
      { value: "sans", label: t.fontPresetSans },
      { value: "mono", label: t.fontPresetMono },
    ],
    [t]
  );

  const restoreOptions = useMemo<Array<SelectOption<RestoreScanMode>>>(
    () => [
      { value: "off", label: t.restoreScanOff, description: t.restoreScanOffTip },
      { value: "auto", label: t.restoreScanAuto, description: t.restoreScanAutoTip },
      { value: "restore", label: t.restoreScanRestore, description: t.restoreScanRestoreTip },
      {
        value: "neural",
        label: t.restoreScanNeural,
        description: t.restoreScanNeuralTip,
        badge: engines && !engines.restore_model_available ? t.notInstalled : undefined,
      },
    ],
    [t, engines]
  );

  const onnxProviders = engines?.optical.onnxruntime
    ? formatOnnxProviders(engines.optical.onnx_providers)
    : [];
  const gpuDevice: ComputeDevice =
    engines?.hardware?.torch_mps_available && !engines?.hardware?.torch_cuda_available
      ? "mps"
      : "cuda";

  const presetLabels: Record<BookPresetSpec["id"], { title: string; meta: string }> = {
    synodal: { title: t.presetSynodalTitle, meta: t.presetSynodalMeta },
    dictionary: { title: t.presetDictTitle, meta: t.presetDictMeta },
    hsbm: { title: t.presetBelTitle, meta: t.presetBelMeta },
    field: { title: t.presetFieldTitle, meta: t.presetFieldMeta },
  };

  function isPresetActive(preset: BookPresetSpec): boolean {
    if (raiseTop !== preset.raise_top_px || restoreScan !== preset.restore) return false;
    if (preset.cinnabar && rubricPreprocess !== preset.cinnabar) return false;
    if (preset.script_profile && profile !== preset.script_profile) return false;
    return true;
  }

  async function applyPreset(preset: BookPresetSpec) {
    const nextProfile = preset.script_profile ?? profile;
    const nextRaiseTop = preset.raise_top_px;
    setProfile(nextProfile);
    setRaiseTop(nextRaiseTop);
    onChangeRestoreScan(preset.restore);
    if (preset.cinnabar) {
      onChangeRubricPreprocess(preset.cinnabar);
    }
    const effectiveName = name.trim() || project?.manifest.name || "";
    if (effectiveName) {
      await onSaveProject({
        name: effectiveName,
        script_profile: nextProfile,
        raise_top_px: nextRaiseTop,
        auto_raise_top: autoRaiseTop,
        eynollah_models_dir: eynollahModelsDir.trim(),
      });
    }
    onNotify?.(`${t.presetAppliedNotice} ${presetLabels[preset.id].title}`);
  }

  return (
    <div className="drawer-backdrop" onMouseDown={onClose}>
      <aside className="settings-drawer" onMouseDown={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <h2>{t.settingsTitleFull}</h2>
            <p className="modal-sub">{t.settingsSubtitle}</p>
          </div>
        </div>

        <div className="drawer-body">
          {/* Quick Book Presets */}
          <section className="settings-card">
            <div className="settings-card-head">
              <Sparkles size={16} />
              <h3>{t.presetsSectionLabel}</h3>
            </div>
            <small className="field-help">{t.presetsSectionHint}</small>
            <div className="presets-grid">
              {BOOK_PRESETS.map((preset) => {
                const active = isPresetActive(preset);
                const label = presetLabels[preset.id];
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={active ? "preset-btn active" : "preset-btn"}
                    disabled={busy}
                    onClick={() => void applyPreset(preset)}
                  >
                    <span className="preset-btn-title">{label.title}</span>
                    <span className="preset-btn-meta mono-num">{label.meta}</span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Section 1: Project & Display */}
          <section className="settings-card">
            <div className="settings-card-head">
              <BookType size={16} />
              <h3>{t.settingsSectionProject}</h3>
            </div>

            <label className="field">
              <span>{t.projectName}</span>
              <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
            </label>

            <div className="field">
              <span>{t.scriptProfile}</span>
              <CustomSelect
                value={profile}
                options={profileOptions}
                onChange={setProfile}
                ariaLabel={t.scriptProfile}
              />
            </div>

            <div className="field">
              <span>{t.transcriptionFont}</span>
              <CustomSelect
                value={fontPreset}
                options={fontOptions}
                onChange={onChangeFontPreset}
                ariaLabel={t.transcriptionFont}
              />
            </div>
          </section>

          {/* Section 2: Scan & Layout */}
          <section className="settings-card">
            <div className="settings-card-head">
              <SlidersHorizontal size={16} />
              <h3>{t.settingsSectionLayout}</h3>
            </div>

            <div className="field">
              <span>{t.restoreScanLabel}</span>
              <CustomSelect
                value={restoreScan}
                options={restoreOptions}
                onChange={onChangeRestoreScan}
                ariaLabel={t.restoreScanLabel}
              />
              <small className="field-help">
                {restoreScan === "neural"
                  ? t.restoreScanNeuralTip
                  : restoreScan === "restore"
                    ? t.restoreScanRestoreTip
                    : restoreScan === "auto"
                      ? t.restoreScanAutoTip
                      : t.restoreScanOffTip}
              </small>
            </div>

            <button
              type="button"
              className="collapsible-adv-btn"
              aria-expanded={showAdvancedLayout}
              onClick={() => setShowAdvancedLayout((v) => !v)}
            >
              <span className="collapsible-adv-title">
                <SlidersHorizontal size={13} />
                <span>{t.advancedLayoutBtn}</span>
              </span>
              <ChevronDown
                size={13}
                style={{
                  transform: showAdvancedLayout ? "rotate(180deg)" : undefined,
                  transition: "transform 140ms ease",
                }}
              />
            </button>

            <div
              className={showAdvancedLayout ? "smooth-collapse is-open" : "smooth-collapse"}
              aria-hidden={!showAdvancedLayout}
              inert={!showAdvancedLayout ? true : undefined}
            >
              <div className="smooth-collapse-inner">
                <div className="collapsible-adv-body">
                  <div className="field">
                    <div className="field-label-row">
                      <span>{t.raiseTopSetting}</span>
                      <span className="value-pill mono-num">{raiseTop} px</span>
                    </div>
                    <input
                      type="range"
                      className="styled-range"
                      min={0}
                      max={120}
                      value={raiseTop}
                      onChange={(e) => setRaiseTop(Number(e.target.value))}
                    />
                    <small className="field-help">{t.raiseTopHelp}</small>
                  </div>

                  <label className="checkbox-field" title={t.autoRaiseTopHelp}>
                    <input
                      type="checkbox"
                      checked={autoRaiseTop}
                      onChange={(e) => setAutoRaiseTop(e.target.checked)}
                    />
                    <span>{t.autoRaiseTopLabel}</span>
                  </label>

                  <div className="field">
                    <span>{t.rubricPreprocessLabel}</span>
                    <div className="segmented-control power-mode-seg" role="radiogroup" aria-label={t.rubricPreprocessLabel}>
                      {(
                        [
                          { value: "auto", label: t.rubricPreprocessAuto },
                          { value: "cinnabar", label: t.rubricPreprocessCinnabar },
                          { value: "off", label: t.rubricPreprocessOff },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.value}
                          type="button"
                          role="radio"
                          aria-checked={rubricPreprocess === opt.value}
                          className={`seg-btn ${rubricPreprocess === opt.value ? "active" : ""}`}
                          onClick={() => onChangeRubricPreprocess(opt.value)}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                    <small className="field-help">{t.rubricPreprocessHint}</small>
                  </div>

                  <div className="field">
                    <div className="field-label-row">
                      <span>{t.eynollahModelsDirLabel}</span>
                      {engines?.eynollah_models_source === "env" && (
                        <span className="pill-muted">{t.eynollahModelsDirFromEnv}</span>
                      )}
                      {engines?.eynollah_models_dir && engines.eynollah_models_valid === true && (
                        <span className="pill-ok" title={engines.eynollah_models_dir}>
                          {t.eynollahModelsDirFound}
                        </span>
                      )}
                      {engines?.eynollah_models_dir && engines.eynollah_models_valid === false && (
                        <span className="pill-muted" title={engines.eynollah_models_dir}>
                          {t.eynollahModelsDirMissing}
                        </span>
                      )}
                    </div>
                    <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                      <input
                        type="text"
                        value={eynollahModelsDir}
                        placeholder={t.eynollahModelsDirPlaceholder}
                        onChange={(e) => setEynollahModelsDir(e.target.value)}
                        style={{ flex: 1 }}
                      />
                      {eynollahModelsDir.trim() && (
                        <button
                          type="button"
                          className="tb-btn"
                          disabled={busy}
                          onClick={() => setEynollahModelsDir("")}
                        >
                          {t.eynollahModelsDirClear}
                        </button>
                      )}
                    </div>
                    <small className="field-help">{t.eynollahModelsDirHelp}</small>
                  </div>
                </div>
              </div>
            </div>

            <div className="settings-card-footer">
              <button
                type="button"
                className="btn-primary"
                disabled={busy || !name.trim()}
                onClick={() =>
                  void onSaveProject({
                    name: name.trim(),
                    script_profile: profile,
                    raise_top_px: raiseTop,
                    auto_raise_top: autoRaiseTop,
                    eynollah_models_dir: eynollahModelsDir.trim(),
                  })
                }
              >
                {t.saveSettings}
              </button>
            </div>
          </section>

          {/* Section 3: Recognition Models */}
          <section className="settings-card">
            <div className="settings-card-head">
              <Layers size={16} />
              <h3>{t.settingsSectionModels}</h3>
            </div>

            <button
              type="button"
              className="btn-primary catalog-open-btn"
              onClick={onOpenModelCatalog}
            >
              <Store size={15} />
              <span>{t.openModelCatalogBtn}</span>
            </button>
            <small className="field-help">{t.modelsDrawerHint}</small>

            {engines && engines.local_models.length > 0 ? (
              <div className="models-list">
                {engines.local_models.map((m) => {
                  const filename = m.split("/").pop() ?? m;
                  const ext = filename.includes(".") ? filename.split(".").pop()?.toUpperCase() : "MODEL";
                  const match = engines.registry.models.find((e) => e.installed_path === m);
                  const displayTitle = match
                    ? lang === "ru"
                      ? match.title_ru || match.title
                      : match.title
                    : filename;
                  return (
                    <div key={m} className="model-item" title={filename}>
                      <Cpu size={15} className="model-item-icon" />
                      <span className="model-item-name">{displayTitle}</span>
                      <span className="model-format-pill mono-num">{ext}</span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="field-help">{t.noLocalModels}</p>
            )}
          </section>

          {/* Section 4: Performance & Diagnostics */}
          <section className="settings-card">
            <div className="settings-card-head">
              <Wrench size={16} />
              <h3>{t.settingsSectionEngines}</h3>
            </div>

            <div className="field power-mode-field">
              <span>{t.computeDeviceLabel}</span>
              <div className="segmented-control power-mode-seg" role="radiogroup" aria-label={t.computeDeviceLabel}>
                <button
                  type="button"
                  role="radio"
                  aria-checked={computeDevice === "auto"}
                  className={`seg-btn ${computeDevice === "auto" ? "active" : ""}`}
                  onClick={() => onChangeComputeDevice("auto")}
                >
                  {t.deviceAuto}
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={computeDevice === "cuda" || computeDevice === "mps"}
                  className={`seg-btn ${computeDevice === "cuda" || computeDevice === "mps" ? "active" : ""}`}
                  onClick={() => onChangeComputeDevice(gpuDevice)}
                >
                  {t.deviceGpu}
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={computeDevice === "cpu"}
                  className={`seg-btn ${computeDevice === "cpu" ? "active" : ""}`}
                  onClick={() => onChangeComputeDevice("cpu")}
                >
                  {t.deviceCpu}
                </button>
              </div>
              {engines?.hardware && (
                <small className="field-help mono-num">
                  {engines.hardware.accelerator} · ONNX: {engines.hardware.selected_providers.join(", ") || "CPU"}
                  {engines.hardware.torch_device ? ` · PyTorch: ${engines.hardware.torch_device}` : ""}
                </small>
              )}
            </div>

            <div className="field power-mode-field">
              <span>{t.powerModeLabel}</span>
              <div className="segmented-control power-mode-seg" role="radiogroup" aria-label={t.powerModeLabel}>
                {(
                  [
                    { value: "quiet", label: t.powerModeQuiet, tip: t.powerModeQuietTip },
                    { value: "normal", label: t.powerModeNormal, tip: t.powerModeNormalTip },
                    { value: "max", label: t.powerModeMax, tip: t.powerModeMaxTip },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    role="radio"
                    aria-checked={powerMode === opt.value}
                    className={`seg-btn ${powerMode === opt.value ? "active" : ""}`}
                    title={opt.tip}
                    onClick={() => onChangePowerMode(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <small className="field-help">
                {powerMode === "quiet"
                  ? t.powerModeQuietTip
                  : powerMode === "max"
                    ? t.powerModeMaxTip
                    : t.powerModeNormalTip}
              </small>
            </div>

            <button
              type="button"
              className="collapsible-adv-btn"
              aria-expanded={showEngineDiag}
              onClick={() => setShowEngineDiag((v) => !v)}
            >
              <span className="collapsible-adv-title">
                <Wrench size={13} />
                <span>{t.engineDiagnosticsBtn}</span>
              </span>
              <ChevronDown
                size={13}
                style={{
                  transform: showEngineDiag ? "rotate(180deg)" : undefined,
                  transition: "transform 140ms ease",
                }}
              />
            </button>

            <div
              className={showEngineDiag ? "smooth-collapse is-open" : "smooth-collapse"}
              aria-hidden={!showEngineDiag}
              inert={!showEngineDiag ? true : undefined}
            >
              <div className="smooth-collapse-inner">
                <div className="collapsible-adv-body">
                  {engines && (
                    <div className="engines-list">
                      <div className="engine-row">
                        <span className="engine-name">{t.engineDiagLayout}: Typolith-Layout (ONNX)</span>
                        <span className={engines.layout["onnx-layout"] ? "pill-ok" : "pill-muted"}>
                          {engines.layout["onnx-layout"] ? t.engineDiagReady : t.notInstalled}
                        </span>
                      </div>
                      <div className="engine-row" title={engines.eynollah_models_dir ?? undefined}>
                        <span className="engine-name">{t.engineDiagLayout}: Eynollah (SBB)</span>
                        <span className={engines.layout.eynollah ? "pill-ok" : "pill-muted"}>
                          {engines.layout.eynollah ? t.engineDiagReady : t.notInstalled}
                        </span>
                      </div>
                      <div className="engine-row">
                        <span className="engine-name">{t.engineDiagLayout}: Projection</span>
                        <span className="pill-ok">{t.engineDiagReady}</span>
                      </div>
                      <div className="engine-row">
                        <span className="engine-name">{t.engineDiagLayout}: Kraken blla</span>
                        <span className={engines.layout.blla ? "pill-ok" : "pill-muted"}>
                          {engines.layout.blla ? t.engineDiagReady : t.notInstalled}
                        </span>
                      </div>
                      <div className="engine-row">
                        <span className="engine-name">{t.engineDiagOptical}: ONNX Runtime</span>
                        {onnxProviders.length > 0 ? (
                          <div className="provider-chips">
                            {onnxProviders.map((prov) => (
                              <span key={prov} className="provider-chip mono-num">
                                {prov}
                              </span>
                            ))}
                          </div>
                        ) : (
                          <span className="pill-muted">{t.notInstalled}</span>
                        )}
                      </div>
                      <div className="engine-row">
                        <span className="engine-name">{t.engineDiagOptical}: Kraken</span>
                        <span className={engines.optical.kraken ? "pill-ok" : "pill-muted"}>
                          {engines.optical.kraken ? t.engineDiagReady : t.notInstalled}
                        </span>
                      </div>
                      <div className="engine-row">
                        <span className="engine-name">{t.engineDiagRestore}: Typolith-Restore (ONNX)</span>
                        <span className={engines.restore_model_available ? "pill-ok" : "pill-muted"}>
                          {engines.restore_model_available ? t.engineDiagReady : t.notInstalled}
                        </span>
                      </div>
                      <div className="engine-row">
                        <span className="engine-name">{t.engineDiagStyle}: Typolith-Style (ONNX)</span>
                        <span className={engines.style_model_available ? "pill-ok" : "pill-muted"}>
                          {engines.style_model_available ? t.engineDiagReady : t.notInstalled}
                        </span>
                      </div>
                    </div>
                  )}

                  <div className="modal-divider" />

                  <div className="maintenance-block" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    <button
                      type="button"
                      className="tb-btn"
                      onClick={() => {
                        onClose();
                        onOpenUpdates();
                      }}
                    >
                      <Download size={15} />
                      <span>{t.checkUpdatesBtn}</span>
                      {updateAvailable && <span className="pill-ok">{t.updateAvailableBadge}</span>}
                    </button>
                    <button
                      type="button"
                      className="tb-btn"
                      onClick={() => {
                        onClose();
                        onOpenProcessingLog();
                      }}
                    >
                      <History size={15} />
                      <span>{t.processingLogBtn}</span>
                    </button>
                    <button type="button" className="tb-btn" disabled={busy} onClick={() => void onReindex()}>
                      <RefreshCw size={15} />
                      <span>{t.reindexBtn}</span>
                    </button>
                    <small className="field-help">{t.reindexHelp}</small>
                  </div>
                </div>
              </div>
            </div>
          </section>
        </div>
      </aside>
    </div>
  );
}

/* ---------------- Shortcuts Modal ---------------- */

export function ShortcutsModal({ t, onClose }: { t: Messages; onClose: () => void }) {
  return (
    <ModalFrame title={t.shortcutsHeading} onClose={onClose}>
      <div className="shortcuts-table">
        {t.shortcuts.map(([keys, desc]) => (
          <div key={keys} className="shortcut-row">
            <kbd>{keys}</kbd>
            <span>{desc}</span>
          </div>
        ))}
      </div>
    </ModalFrame>
  );
}

/* ---------------- Find & Replace Modal ---------------- */

interface ReplaceModalProps {
  t: Messages;
  lang: LangCode;
  activePageId: string | null;
  onAfterApply: (affectedPageUpdated: boolean, res: ReplaceResponse) => Promise<void>;
  onClose: () => void;
}

export function ReplaceModal({
  t,
  lang,
  activePageId,
  onAfterApply,
  onClose,
}: ReplaceModalProps) {
  const [find, setFind] = useState("");
  const [replace, setReplace] = useState("");
  const [scope, setScope] = useState<"page" | "project">(activePageId ? "project" : "project");
  const [caseSensitive, setCaseSensitive] = useState(true);
  const [regex, setRegex] = useState(false);
  const [includeVerified, setIncludeVerified] = useState(false);
  const [running, setRunning] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [preview, setPreview] = useState<ReplaceResponse | null>(null);

  async function runReplace(dryRun: boolean) {
    if (!find) return;
    setRunning(true);
    setErrMsg(null);
    try {
      const res = await fetch(apiUrl("/api/replace"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          find,
          replace,
          regex,
          case_sensitive: caseSensitive,
          scope,
          page_id: scope === "page" ? activePageId : null,
          include_verified: includeVerified,
          dry_run: dryRun,
        }),
      });
      if (!res.ok) {
        throw await extractApiError(res, lang, "replace");
      }
      const data = (await res.json()) as ReplaceResponse;
      setPreview(data);
      if (!dryRun) {
        await onAfterApply(data.matched_lines > 0, data);
        onClose();
      }
    } catch (err) {
      setErrMsg(formatUserError(err, lang, "replace"));
    } finally {
      setRunning(false);
    }
  }

  return (
    <ModalFrame title={t.replaceTitle} onClose={onClose} wide>
      <div className="form-grid-2">
        <label className="field">
          <span>{t.replaceFind}</span>
          <input
            type="text"
            autoFocus
            value={find}
            onChange={(e) => setFind(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void runReplace(true);
              }
            }}
          />
        </label>
        <label className="field">
          <span>{t.replaceWith}</span>
          <input
            type="text"
            value={replace}
            onChange={(e) => setReplace(e.target.value)}
          />
        </label>
      </div>

      <div className="replace-options-row">
        <div className="segmented-control">
          <button
            type="button"
            disabled={!activePageId}
            className={scope === "page" ? "seg-btn active" : "seg-btn"}
            onClick={() => setScope("page")}
          >
            {t.replaceScopePage}
          </button>
          <button
            type="button"
            className={scope === "project" ? "seg-btn active" : "seg-btn"}
            onClick={() => setScope("project")}
          >
            {t.replaceScopeProject}
          </button>
        </div>

        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={caseSensitive}
            onChange={(e) => setCaseSensitive(e.target.checked)}
          />
          <span>{t.replaceCaseSensitive}</span>
        </label>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={regex}
            onChange={(e) => setRegex(e.target.checked)}
          />
          <span>{t.replaceRegex}</span>
        </label>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={includeVerified}
            onChange={(e) => setIncludeVerified(e.target.checked)}
          />
          <span>{t.replaceIncludeVerified}</span>
        </label>
      </div>

      {errMsg && <div className="warn-box">{errMsg}</div>}

      {preview && (
        <>
          <div className="replace-stats-grid">
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsMatched}</span>
              <strong className="mono-num">{preview.matched_lines}</strong>
            </div>
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsTotal}</span>
              <strong className="mono-num">{preview.total_replacements}</strong>
            </div>
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsPages}</span>
              <strong className="mono-num">{preview.pages_affected}</strong>
            </div>
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsSkipped}</span>
              <strong className="mono-num">{preview.skipped_verified}</strong>
            </div>
          </div>

          {preview.previews.length === 0 ? (
            <p className="muted">{t.replaceNoMatches}</p>
          ) : (
            <div className="replace-preview-list">
              {preview.previews.map((item) => (
                <div key={`${item.page_id}-${item.line_id}`} className="replace-preview-row">
                  <div className="replace-preview-meta mono-num">
                    <span>{item.page_id}</span>
                    <span>{item.line_id}</span>
                  </div>
                  <div className="replace-before archival-text">{item.before}</div>
                  <div className="replace-after archival-text">{item.after}</div>
                </div>
              ))}
              {preview.truncated_previews > 0 && (
                <div className="muted mono-num">
                  {t.replaceTruncatedNote} {preview.truncated_previews}
                </div>
              )}
            </div>
          )}
        </>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="tb-btn"
          disabled={running || !find}
          onClick={() => void runReplace(true)}
        >
          <span>{t.replacePreviewBtn}</span>
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={running || !find}
          onClick={() => void runReplace(false)}
        >
          <ReplaceAll size={15} />
          <span>{t.replaceApplyBtn}</span>
        </button>
      </div>
    </ModalFrame>
  );
}

/* ---------------- QA Diagnostics Modal ---------------- */

interface QaModalProps {
  t: Messages;
  onJumpIssue: (pageId: string, lineId: string | null) => void;
  onClose: () => void;
}

export function QaModal({ t, onJumpIssue, onClose }: QaModalProps) {
  const [tab, setTab] = useState<"passport" | "orthography" | "technical">("passport");
  const [passport, setPassport] = useState<QualityPassportResponse | null>(null);
  const [ortho, setOrtho] = useState<OrthographyLintResponse | null>(null);
  const [orthoRuleFilter, setOrthoRuleFilter] = useState<string>("all");
  const [report, setReport] = useState<QaReport | null>(null);
  const [kindFilter, setKindFilter] = useState<QaIssueKind | "all">("all");
  const [loading, setLoading] = useState(false);

  async function runScan() {
    setLoading(true);
    try {
      const [qaRes, passRes, orthoRes] = await Promise.all([
        fetch(apiUrl("/api/project/qa?max_issues=300")),
        fetch(apiUrl("/api/project/quality-passport?worst_lines_limit=40")),
        fetch(apiUrl("/api/project/orthography-lint?max_issues=300")),
      ]);
      if (qaRes.ok) setReport((await qaRes.json()) as QaReport);
      if (passRes.ok) setPassport((await passRes.json()) as QualityPassportResponse);
      if (orthoRes.ok) setOrtho((await orthoRes.json()) as OrthographyLintResponse);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void runScan();
  }, []);

  const kindLabel = (kind: QaIssueKind): string => {
    switch (kind) {
      case "latin_homoglyph":
        return t.qaKindHomoglyph;
      case "dangling_combining":
        return t.qaKindCombining;
      case "empty_line":
        return t.qaKindEmpty;
      case "stub_line":
        return t.qaKindStub;
      case "unsegmented_page":
        return t.qaKindUnsegmented;
    }
  };

  const orthoRuleLabel = (rule: string): string => {
    switch (rule) {
      case "mixed_script_lookalike":
        return t.orthoRuleMixedScript;
      case "broken_diacritic":
        return t.orthoRuleBrokenDiacritic;
      case "prereform_i_before_vowel":
        return t.orthoRulePrereformI;
      case "prereform_missing_hard_sign":
        return t.orthoRulePrereformHardSign;
      case "cu_modern_letter_leak":
        return t.orthoRuleCuModern;
      case "cu_double_titlo":
        return t.orthoRuleCuDoubleTitlo;
      default:
        return rule;
    }
  };

  const visibleIssues =
    report?.issues.filter((item) => kindFilter === "all" || item.kind === kindFilter) ?? [];

  const visibleOrthoIssues =
    ortho?.issues.filter((item) => orthoRuleFilter === "all" || item.rule === orthoRuleFilter) ?? [];

  const kindsOrder: QaIssueKind[] = [
    "latin_homoglyph",
    "dangling_combining",
    "unsegmented_page",
    "empty_line",
    "stub_line",
  ];

  return (
    <ModalFrame title={t.qaModalTitle} subtitle={t.qaModalSub} onClose={onClose} wide>
      <div className="segmented-control accuracy-tabs" role="tablist" aria-label={t.qaModalTitle}>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "passport"}
          className={tab === "passport" ? "seg-btn active" : "seg-btn"}
          onClick={() => setTab("passport")}
        >
          {t.qaTabPassport}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "orthography"}
          className={tab === "orthography" ? "seg-btn active" : "seg-btn"}
          onClick={() => setTab("orthography")}
        >
          {t.qaTabOrthography}
          {ortho ? ` (${ortho.total_issues})` : ""}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "technical"}
          className={tab === "technical" ? "seg-btn active" : "seg-btn"}
          onClick={() => setTab("technical")}
        >
          {t.qaTabTechnical}
          {report ? ` (${report.summary.total})` : ""}
        </button>
      </div>

      {tab === "passport" && passport && (
        <>
          <div className="passport-traffic-grid">
            <div className="metric-box passport-kpi-green">
              <span className="metric-label">{t.passportGreenLabel}</span>
              <strong className="mono-num">{passport.green_pages}</strong>
            </div>
            <div className="metric-box passport-kpi-yellow">
              <span className="metric-label">{t.passportYellowLabel}</span>
              <strong className="mono-num">{passport.yellow_pages}</strong>
            </div>
            <div className="metric-box passport-kpi-red">
              <span className="metric-label">{t.passportRedLabel}</span>
              <strong className="mono-num">{passport.red_pages}</strong>
            </div>
            <div className="metric-box">
              <span className="metric-label">{t.passportAccuracyLabel}</span>
              <strong className="mono-num">{passport.estimated_accuracy_pct.toFixed(1)}%</strong>
            </div>
          </div>

          {passport.unprocessed_pages > 0 && (
            <div className="muted mono-num" style={{ fontSize: 13, marginBottom: 8 }}>
              {t.passportUnprocessedNote}: {passport.unprocessed_pages}
            </div>
          )}

          {passport.pages.length > 0 && (
            <div className="passport-section">
              <div className="accuracy-section-title">{t.passportPagesMapTitle}</div>
              <div className="passport-pages-strip">
                {passport.pages.map((pg) => (
                  <button
                    key={pg.page_id}
                    type="button"
                    className={`passport-page-chip zone-${pg.zone} mono-num`}
                    title={`${pg.page_id} · ${pg.estimated_accuracy_pct.toFixed(1)}% · ${t.flaggedCount}: ${pg.flagged_count}`}
                    onClick={() => {
                      onJumpIssue(pg.page_id, null);
                      onClose();
                    }}
                  >
                    {pg.page_id}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="accuracy-section-title">{t.passportWorstLinesTitle}</div>
          {passport.worst_lines.length === 0 ? (
            <div className="coverage-ok-note">
              <ShieldCheck size={16} />
              <span>{t.passportEmptyLines}</span>
            </div>
          ) : (
            <div className="qa-list">
              {passport.worst_lines.map((wl) => (
                <button
                  key={`${wl.page_id}-${wl.line_id}`}
                  type="button"
                  className="qa-row"
                  onClick={() => {
                    onJumpIssue(wl.page_id, wl.line_id);
                    onClose();
                  }}
                >
                  <div className="qa-row-top">
                    <span className={`qa-severity-dot qa-severity-${wl.status === "disagree" ? "error" : "warning"}`} />
                    <span className="mono-num qa-loc">
                      {wl.page_id} · {wl.line_id}
                    </span>
                    <span className={`status-pill status-${wl.status}`}>{formatLineStatus(wl.status, t)}</span>
                    {wl.conf !== null && (
                      <span className="mono-num muted">{(wl.conf * 100).toFixed(0)}%</span>
                    )}
                  </div>
                  {wl.text && <div className="qa-snippet archival-text">{wl.text}</div>}
                </button>
              ))}
            </div>
          )}
        </>
      )}

      {tab === "orthography" && ortho && (
        <>
          <div className="qa-summary-bar">
            <span className="mono-num muted">
              {t.orthoProfileLabel}: <strong>{ortho.profile_name}</strong>
            </span>
            <strong className="mono-num">
              {ortho.total_issues} {t.flaggedCount}
            </strong>
          </div>

          {ortho.total_issues === 0 ? (
            <div className="coverage-ok-note">
              <ShieldCheck size={16} />
              <span>{t.orthoNoIssues}</span>
            </div>
          ) : (
            <>
              <div className="qa-filter-row">
                <button
                  type="button"
                  className={orthoRuleFilter === "all" ? "filter-pill active" : "filter-pill"}
                  onClick={() => setOrthoRuleFilter("all")}
                >
                  {t.orthoAllRules} ({ortho.total_issues})
                </button>
                {Object.entries(ortho.by_rule).map(([ruleKey, cnt]) => (
                  <button
                    key={ruleKey}
                    type="button"
                    className={orthoRuleFilter === ruleKey ? "filter-pill active" : "filter-pill"}
                    onClick={() => setOrthoRuleFilter(ruleKey)}
                  >
                    {orthoRuleLabel(ruleKey)} ({cnt})
                  </button>
                ))}
              </div>

              <div className="qa-list">
                {visibleOrthoIssues.map((iss, idx) => (
                  <button
                    key={`${iss.page_id}-${iss.line_id}-${iss.offset}-${idx}`}
                    type="button"
                    className="qa-row"
                    onClick={() => {
                      onJumpIssue(iss.page_id, iss.line_id);
                      onClose();
                    }}
                  >
                    <div className="qa-row-top">
                      <span className={`qa-severity-dot qa-severity-${iss.severity}`} />
                      <span className="mono-num qa-loc">
                        {iss.page_id} · {iss.line_id}
                      </span>
                      <span className="qa-kind-tag">{orthoRuleLabel(iss.rule)}</span>
                      <span className="qa-detail">
                        {iss.word}
                        {iss.suggestion ? ` → ${iss.suggestion}` : ""}
                      </span>
                    </div>
                    <div className="qa-snippet archival-text">{iss.line_text}</div>
                  </button>
                ))}
              </div>
            </>
          )}
        </>
      )}

      {tab === "technical" && report && (
        <>
          <div className="qa-summary-bar">
            <span className="mono-num muted">
              {t.qaScannedMeta}: {report.summary.pages_scanned} {t.pagesCount} ·{" "}
              {report.summary.lines_scanned} {t.linesCount}
            </span>
            <strong className="mono-num">
              {report.summary.total} {t.flaggedCount}
            </strong>
          </div>

          {report.summary.total === 0 ? (
            <div className="coverage-ok-note">
              <ShieldCheck size={16} />
              <span>{t.qaNoIssues}</span>
            </div>
          ) : (
            <>
              <div className="qa-filter-row">
                <button
                  type="button"
                  className={kindFilter === "all" ? "filter-pill active" : "filter-pill"}
                  onClick={() => setKindFilter("all")}
                >
                  {t.qaAllKinds} ({report.summary.total})
                </button>
                {kindsOrder.map((k) => {
                  const cnt = report.summary.by_kind[k] ?? 0;
                  if (cnt === 0) return null;
                  return (
                    <button
                      key={k}
                      type="button"
                      className={kindFilter === k ? "filter-pill active" : "filter-pill"}
                      onClick={() => setKindFilter(k)}
                    >
                      {kindLabel(k)} ({cnt})
                    </button>
                  );
                })}
              </div>

              <div className="qa-list">
                {visibleIssues.map((issue, idx) => (
                  <button
                    key={`${issue.page_id}-${issue.line_id ?? "page"}-${issue.kind}-${idx}`}
                    type="button"
                    className="qa-row"
                    onClick={() => {
                      onJumpIssue(issue.page_id, issue.line_id);
                      onClose();
                    }}
                  >
                    <div className="qa-row-top">
                      <span className={`qa-severity-dot qa-severity-${issue.severity}`} />
                      <span className="mono-num qa-loc">
                        {issue.page_id}
                        {issue.line_id ? ` · ${issue.line_id}` : ""}
                      </span>
                      <span className="qa-kind-tag">{kindLabel(issue.kind)}</span>
                      <span className="qa-detail">{issue.detail}</span>
                    </div>
                    {issue.text && <div className="qa-snippet archival-text">{issue.text}</div>}
                  </button>
                ))}
                {report.truncated > 0 && (
                  <div className="muted mono-num">
                    {t.replaceTruncatedNote} {report.truncated}
                  </div>
                )}
              </div>
            </>
          )}
        </>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={() => void runScan()} disabled={loading}>
          <RefreshCw size={14} />
          <span>{t.qaRescanBtn}</span>
        </button>
        <button type="button" className="btn-primary" onClick={onClose}>
          <span>{t.modalClose}</span>
        </button>
      </div>
    </ModalFrame>
  );
}

/* ---------------- Model Showcase Catalog Modal ---------------- */

interface ModelCatalogModalProps {
  t: Messages;
  lang: LangCode;
  engines: EnginesInfo | null;
  selectedModel: string;
  busy: boolean;
  onSelectModel: (modelPath: string, title?: string) => void;
  onModelInstalled: (
    installedPath: string,
    title: string,
    localModels: string[],
    registry: EnginesInfo["registry"]
  ) => void;
  onCatalogRefreshed?: (
    localModels: string[],
    registry: EnginesInfo["registry"]
  ) => void;
  onUploadModel: (files: FileList, scope: "shared" | "project") => Promise<boolean>;
  onImportKraken: (
    file: File,
    scope: "shared" | "project",
    overwrite: boolean,
    modelName: string
  ) => Promise<{ ok: boolean; error?: string }>;
  onClose: () => void;
}

function formatProfileLabel(profile: string, t: Messages): string {
  switch (profile) {
    case "cu-synodal":
      return t.catalogProfileCu;
    case "cu-prenikon":
      return t.catalogProfileCuPrenikon;
    case "belarusian-hist":
      return t.catalogProfileBel;
    case "pre-1918":
      return t.catalogProfilePre1918;
    case "polytonic":
      return t.catalogProfilePoly;
    case "en-liturgical":
      return t.catalogProfileEnLit;
    default:
      return profile;
  }
}

function formatBytesMb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0.0";
  return (bytes / (1024 * 1024)).toFixed(1);
}

export function ModelCatalogModal({
  t,
  lang,
  engines,
  selectedModel,
  busy,
  onSelectModel,
  onModelInstalled,
  onCatalogRefreshed,
  onUploadModel,
  onImportKraken,
  onClose,
}: ModelCatalogModalProps) {
  const [profileFilter, setProfileFilter] = useState<string>("all");
  const [installScope, setInstallScope] = useState<"shared" | "project">("shared");
  const [jobsByModel, setJobsByModel] = useState<Record<string, ModelInstallJob>>({});
  const [refreshingCatalog, setRefreshingCatalog] = useState(false);
  const [refreshStatus, setRefreshStatus] = useState<{ text: string; isError: boolean } | null>(null);
  const [customFiles, setCustomFiles] = useState<FileList | null>(null);
  const [customInputKey, setCustomInputKey] = useState(0);
  const [krakenFile, setKrakenFile] = useState<File | null>(null);
  const [krakenInputKey, setKrakenInputKey] = useState(0);
  const [krakenModelName, setKrakenModelName] = useState("");
  const [krakenOverwrite, setKrakenOverwrite] = useState(false);
  const [krakenBusy, setKrakenBusy] = useState(false);
  const [krakenError, setKrakenError] = useState<string | null>(null);
  const [krakenOpen, setKrakenOpen] = useState(false);
  const [customOpen, setCustomOpen] = useState(() => (engines?.registry.models?.length ?? 0) === 0);
  const [onnxHintOpen, setOnnxHintOpen] = useState(false);
  const krakenExportReady = engines?.optical.kraken_onnx_export !== false;
  const pollTimersRef = useRef<Record<string, number>>({});

  useEffect(() => {
    const timers = pollTimersRef.current;
    return () => {
      for (const timerId of Object.values(timers)) {
        window.clearInterval(timerId);
      }
    };
  }, []);

  const scopeOptions = useMemo<Array<SelectOption<"shared" | "project">>>(
    () => [
      { value: "shared", label: t.modelScopeShared },
      { value: "project", label: t.modelScopeProject },
    ],
    [t.modelScopeShared, t.modelScopeProject]
  );

  const rawEntries = useMemo(() => engines?.registry.models ?? [], [engines?.registry.models]);

  const updatableEntries = useMemo(
    () => rawEntries.filter((m) => Boolean(m.installed && m.update_available && m.downloadable)),
    [rawEntries]
  );

  const availableProfiles = useMemo(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    for (const entry of rawEntries) {
      if (!seen.has(entry.script_profile)) {
        seen.add(entry.script_profile);
        list.push(entry.script_profile);
      }
    }
    return list;
  }, [rawEntries]);

  const visibleEntries = useMemo(() => {
    const filtered =
      profileFilter === "all"
        ? rawEntries
        : rawEntries.filter((e) => e.script_profile === profileFilter);
    return [...filtered].sort((a, b) => {
      const aInst = a.installed ? 1 : 0;
      const bInst = b.installed ? 1 : 0;
      if (aInst !== bInst) return bInst - aInst;
      const aRec = a.recommended ? 1 : 0;
      const bRec = b.recommended ? 1 : 0;
      if (aRec !== bRec) return bRec - aRec;
      return 0;
    });
  }, [rawEntries, profileFilter]);

  function stopPolling(modelId: string) {
    const existing = pollTimersRef.current[modelId];
    if (existing !== undefined) {
      window.clearInterval(existing);
      delete pollTimersRef.current[modelId];
    }
  }

  async function refreshCatalog() {
    if (refreshingCatalog) return;
    setRefreshingCatalog(true);
    setRefreshStatus(null);
    try {
      const res = await fetch(apiUrl("/api/models/catalog/refresh"), {
        method: "POST",
      });
      if (!res.ok) {
        throw await extractApiError(res, lang, "installModel");
      }
      const data = (await res.json()) as {
        registry?: EnginesInfo["registry"];
        local_models?: string[];
        source?: string;
        error?: string | null;
      };
      if (data.registry && data.local_models && onCatalogRefreshed) {
        onCatalogRefreshed(data.local_models, data.registry);
      }
      const updatesCount = (data.registry?.models ?? []).filter(
        (m) => Boolean(m.installed && m.update_available)
      ).length;
      if (data.error) {
        setRefreshStatus({
          text: `${t.catalogRefreshFailed} ${data.error}`,
          isError: true,
        });
      } else if (data.source === "offline") {
        setRefreshStatus({
          text: t.catalogRefreshOffline,
          isError: false,
        });
      } else if (updatesCount > 0) {
        setRefreshStatus({
          text: `${t.catalogRefreshUpdatesFound} ${updatesCount}`,
          isError: false,
        });
      } else {
        setRefreshStatus({
          text: t.catalogRefreshUpToDate,
          isError: false,
        });
      }
    } catch (err) {
      setRefreshStatus({
        text: `${t.catalogRefreshFailed} ${formatUserError(err, lang, "installModel")}`,
        isError: true,
      });
    } finally {
      setRefreshingCatalog(false);
    }
  }

  async function startDownload(entry: RegistryModelEntry) {
    stopPolling(entry.id);
    const title = lang === "ru" ? entry.title_ru || entry.title : entry.title;
    const targetScope =
      entry.installed && entry.installed_scope ? entry.installed_scope : installScope;
    try {
      const res = await fetch(apiUrl("/api/models/install"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: entry.id, scope: targetScope }),
      });
      if (!res.ok) {
        throw await extractApiError(res, lang, "installModel");
      }
      const body = (await res.json()) as { job?: ModelInstallJob };
      if (!body.job) {
        throw new Error(formatUserError("", lang, "installModel"));
      }
      const initialJob = body.job;
      setJobsByModel((prev) => ({ ...prev, [entry.id]: initialJob }));

      const timer = window.setInterval(() => {
        void (async () => {
          try {
            const pollRes = await fetch(
              apiUrl(`/api/models/install/${encodeURIComponent(initialJob.job_id)}`)
            );
            if (!pollRes.ok) {
              throw await extractApiError(pollRes, lang, "installModel");
            }
            const pollData = (await pollRes.json()) as {
              job: ModelInstallJob;
              local_models?: string[];
              registry?: EnginesInfo["registry"];
            };
            setJobsByModel((prev) => ({ ...prev, [entry.id]: pollData.job }));

            if (pollData.job.status === "installed") {
              stopPolling(entry.id);
              if (pollData.job.installed_path && pollData.local_models && pollData.registry) {
                onModelInstalled(
                  pollData.job.installed_path,
                  title,
                  pollData.local_models,
                  pollData.registry
                );
              }
            } else if (pollData.job.status === "error") {
              stopPolling(entry.id);
            }
          } catch (err) {
            stopPolling(entry.id);
            setJobsByModel((prev) => ({
              ...prev,
              [entry.id]: {
                ...(prev[entry.id] ?? initialJob),
                status: "error",
                error: formatUserError(err, lang, "installModel"),
              },
            }));
          }
        })();
      }, 350);

      pollTimersRef.current[entry.id] = timer;
    } catch (err) {
      setJobsByModel((prev) => ({
        ...prev,
        [entry.id]: {
          job_id: "",
          model_id: entry.id,
          scope: targetScope,
          status: "error",
          progress: 0,
          bytes_downloaded: 0,
          bytes_total: 0,
          current_file: null,
          files_completed: 0,
          files_total: 0,
          active_mirror: null,
          installed_path: null,
          saved_files: [],
          error: formatUserError(err, lang, "installModel"),
        },
      }));
    }
  }

  return (
    <ModalFrame
      title={t.modelCatalogTitle}
      subtitle={t.modelCatalogSubtitle}
      onClose={onClose}
      wide
    >
      <div className="catalog-toolbar">
        <div className="catalog-filters" role="group" aria-label={t.scriptProfile}>
          <button
            type="button"
            className={profileFilter === "all" ? "catalog-filter-btn active" : "catalog-filter-btn"}
            onClick={() => setProfileFilter("all")}
          >
            {t.catalogFilterAll}
          </button>
          {availableProfiles.map((prof) => (
            <button
              key={prof}
              type="button"
              className={profileFilter === prof ? "catalog-filter-btn active" : "catalog-filter-btn"}
              onClick={() => setProfileFilter(prof)}
            >
              {formatProfileLabel(prof, t)}
            </button>
          ))}
        </div>

        <div className="catalog-toolbar-right">
          {updatableEntries.length > 0 && (
            <button
              type="button"
              className="btn-primary catalog-update-all-btn"
              onClick={() => {
                for (const m of updatableEntries) {
                  const job = jobsByModel[m.id];
                  const active =
                    job &&
                    (job.status === "queued" ||
                      job.status === "downloading" ||
                      job.status === "verifying");
                  if (!active) {
                    void startDownload(m);
                  }
                }
              }}
            >
              <Download size={14} />
              <span>{`${t.catalogUpdateAllBtn} (${updatableEntries.length})`}</span>
            </button>
          )}
          <button
            type="button"
            className="tb-btn catalog-refresh-btn"
            disabled={refreshingCatalog}
            onClick={() => void refreshCatalog()}
          >
            {refreshingCatalog ? (
              <Loader2 size={14} className="spin" />
            ) : (
              <RefreshCw size={14} />
            )}
            <span>{refreshingCatalog ? t.catalogCheckingUpdates : t.catalogCheckUpdatesBtn}</span>
          </button>
          <div className="catalog-scope">
            <CustomSelect
              size="sm"
              value={installScope}
              options={scopeOptions}
              onChange={setInstallScope}
              ariaLabel={t.modelScopeLabel}
            />
          </div>
        </div>
      </div>

      {refreshStatus && (
        <div
          className={`catalog-refresh-status${refreshStatus.isError ? " is-error" : ""}`}
          role="status"
        >
          {refreshStatus.text}
        </div>
      )}

      {visibleEntries.length === 0 ? (
        <p className="field-help">{t.catalogEmpty}</p>
      ) : (
        <div className="catalog-list">
          {visibleEntries.map((entry) => {
            const title = lang === "ru" ? entry.title_ru || entry.title : entry.title;
            const tagline = lang === "ru" ? entry.tagline_ru || entry.tagline : entry.tagline;
            const desc =
              lang === "ru" ? entry.description_ru || entry.description : entry.description;
            const notes = lang === "ru" ? entry.notes_ru || entry.notes : entry.notes;
            const cerLabel =
              lang === "ru"
                ? entry.metrics?.cer_label_ru || entry.metrics?.cer_label
                : entry.metrics?.cer_label;
            const speedLabel =
              lang === "ru"
                ? entry.metrics?.speed_label_ru || entry.metrics?.speed_label
                : entry.metrics?.speed_label;

            const isInstalled = Boolean(entry.installed && entry.installed_path);
            const isSelected = Boolean(isInstalled && entry.installed_path === selectedModel);
            const hasUpdate = Boolean(isInstalled && entry.update_available && entry.downloadable);
            const isComingSoon = !isInstalled && entry.status === "coming_soon";
            const job = jobsByModel[entry.id];
            const isDownloading =
              job && (job.status === "queued" || job.status === "downloading" || job.status === "verifying");
            const pct = job ? Math.round(job.progress * 100) : 0;

            return (
              <article
                key={entry.id}
                className={[
                  "catalog-card",
                  isInstalled ? "is-installed" : "",
                  isSelected ? "is-selected" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
              >
                <div className="catalog-card-head">
                  <div className="catalog-card-title-row">
                    <h4>{title}</h4>
                    <div className="catalog-badges">
                      {entry.recommended && (
                        <span className="catalog-badge catalog-badge-rec">
                          <Sparkles size={11} />
                          <span>{t.catalogBadgeRecommended}</span>
                        </span>
                      )}
                      {isSelected && (
                        <span className="catalog-badge catalog-badge-active">
                          <Check size={11} />
                          <span>{t.catalogBadgeActive}</span>
                        </span>
                      )}
                      {isInstalled && !isSelected && (
                        <span className="catalog-badge catalog-badge-ok">
                          <CheckCircle2 size={11} />
                          <span>{t.catalogBadgeInstalled}</span>
                        </span>
                      )}
                      {hasUpdate && (
                        <span className="catalog-badge catalog-badge-update">
                          <RefreshCw size={11} />
                          <span>{t.catalogBadgeUpdate}</span>
                        </span>
                      )}
                      {isComingSoon && (
                        <span className="catalog-badge catalog-badge-soon">
                          {t.catalogBadgeComingSoon}
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="catalog-meta-row">
                    <span className="catalog-meta-pill">
                      {formatProfileLabel(entry.script_profile, t)}
                    </span>
                    <span className="catalog-meta-pill mono-num">
                      {entry.format.toUpperCase()}
                    </span>
                    {entry.version && (
                      <span className="catalog-meta-pill mono-num">
                        {hasUpdate && entry.installed_version && entry.installed_version !== entry.version
                          ? `v${entry.installed_version} → v${entry.version}`
                          : `v${entry.version}`}
                      </span>
                    )}
                    {entry.size_mb != null && (
                      <span className="catalog-meta-pill mono-num">
                        {entry.size_mb.toFixed(1)} {t.catalogSizeMb}
                      </span>
                    )}
                    <span className="catalog-meta-pill mono-num">
                      ≥{entry.raise_top_px}px
                    </span>
                    {entry.license && (
                      <span className="catalog-meta-pill mono-num">{entry.license}</span>
                    )}
                    {cerLabel && <span className="catalog-meta-pill">{cerLabel}</span>}
                    {speedLabel && <span className="catalog-meta-pill">{speedLabel}</span>}
                  </div>
                </div>

                {tagline && <p className="catalog-tagline">{tagline}</p>}
                {desc && <p className="catalog-desc">{desc}</p>}
                {notes && <small className="field-help">{notes}</small>}

                {isDownloading && job && (
                  <div className="catalog-progress-box">
                    <div className="catalog-progress-track">
                      <div
                        className="catalog-progress-fill"
                        style={{ width: `${Math.max(4, pct)}%` }}
                      />
                    </div>
                    <div className="catalog-progress-meta mono-num">
                      <span>
                        {job.status === "verifying"
                          ? t.catalogVerifying
                          : `${t.catalogDownloading}${job.current_file ? `: ${job.current_file}` : "..."}`}
                      </span>
                      <span>
                        {pct}%
                        {job.bytes_total > 0
                          ? ` · ${formatBytesMb(job.bytes_downloaded)} / ${formatBytesMb(job.bytes_total)} ${t.catalogSizeMb}`
                          : ""}
                      </span>
                    </div>
                    {job.active_mirror && (
                      <small className="field-help mono-num">
                        {t.catalogMirrorLabel} {job.active_mirror}
                      </small>
                    )}
                  </div>
                )}

                {job?.status === "error" && job.error && (
                  <div className="catalog-error-box warn-box">{job.error}</div>
                )}

                <div className="catalog-card-footer">
                  <div className="catalog-footer-left">
                    {entry.source_url && (
                      <a
                        className="tb-btn"
                        href={entry.source_url}
                        target="_blank"
                        rel="noreferrer"
                      >
                        <ExternalLink size={14} />
                      </a>
                    )}
                  </div>

                  <div className="catalog-footer-right">
                    {isInstalled && entry.installed_path ? (
                      <>
                        {hasUpdate && (
                          <button
                            type="button"
                            className="btn-primary"
                            disabled={Boolean(isDownloading)}
                            onClick={() => void startDownload(entry)}
                          >
                            {isDownloading ? (
                              <Loader2 size={14} className="spin" />
                            ) : (
                              <Download size={14} />
                            )}
                            <span>{t.catalogUpdateBtn}</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className={isSelected ? "tb-btn" : hasUpdate ? "tb-btn" : "btn-primary"}
                          disabled={isSelected}
                          onClick={() => onSelectModel(entry.installed_path!, title)}
                        >
                          <Check size={14} />
                          <span>{isSelected ? t.catalogActiveBtn : t.catalogUseBtn}</span>
                        </button>
                      </>
                    ) : isComingSoon ? (
                      <button
                        type="button"
                        className="tb-btn"
                        disabled
                        title={t.catalogComingSoonHint}
                      >
                        <Download size={14} />
                        <span>{t.catalogComingSoonBtn}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={Boolean(isDownloading) || !entry.downloadable}
                        onClick={() => void startDownload(entry)}
                      >
                        {isDownloading ? (
                          <Loader2 size={14} className="spin" />
                        ) : (
                          <Download size={14} />
                        )}
                        <span>
                          {job?.status === "error" ? t.catalogRetryBtn : t.catalogDownloadBtn}
                        </span>
                      </button>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      <div className="catalog-custom-details catalog-kraken-details">
        <button
          type="button"
          className="catalog-custom-summary"
          aria-expanded={krakenOpen}
          onClick={() => setKrakenOpen((v) => !v)}
        >
          <Sparkles size={15} />
          <span>{t.krakenImportHeading}</span>
          <ChevronDown
            size={14}
            className={krakenOpen ? "sidebar-tools-chevron open" : "sidebar-tools-chevron"}
          />
        </button>
        <div
          className={krakenOpen ? "smooth-collapse is-open" : "smooth-collapse"}
          aria-hidden={!krakenOpen}
          inert={!krakenOpen ? true : undefined}
        >
          <div className="smooth-collapse-inner">
            <div className="model-upload-box">
              <p className="model-upload-hint">{t.krakenImportSub}</p>
              {!krakenExportReady && (
                <div className="kraken-deps-note warn-box">{t.krakenDepsMissing}</div>
              )}
              <div className="kraken-import-row">
                <label className="tb-btn file-picker-label">
                  <FolderUp size={15} />
                  <span>{t.krakenChooseFile}</span>
                  <input
                    key={krakenInputKey}
                    type="file"
                    accept=".mlmodel,.safetensors"
                    onChange={(e) => {
                      const chosen = e.target.files?.[0] ?? null;
                      setKrakenFile(chosen);
                      setKrakenError(null);
                    }}
                    hidden
                  />
                </label>
                {krakenFile && (
                  <span className="file-chip mono-num">{krakenFile.name}</span>
                )}
              </div>
              <label className="field kraken-name-field">
                <span>{t.krakenNameLabel}</span>
                <input
                  type="text"
                  className="text-input kraken-name-input"
                  value={krakenModelName}
                  placeholder={t.krakenNamePlaceholder}
                  disabled={busy || krakenBusy || !krakenExportReady}
                  onChange={(e) => {
                    setKrakenModelName(e.target.value);
                    setKrakenError(null);
                  }}
                />
              </label>
              <label className="kraken-overwrite-check">
                <input
                  type="checkbox"
                  checked={krakenOverwrite}
                  disabled={busy || krakenBusy || !krakenExportReady}
                  onChange={(e) => {
                    setKrakenOverwrite(e.target.checked);
                    setKrakenError(null);
                  }}
                />
                <span>{t.krakenOverwriteLabel}</span>
              </label>
              {krakenError && (
                <div className="catalog-error-box warn-box">{krakenError}</div>
              )}
              <button
                type="button"
                className="btn-primary"
                disabled={busy || krakenBusy || !krakenFile || !krakenExportReady}
                title={!krakenExportReady ? t.krakenDepsMissing : undefined}
                onClick={async () => {
                  if (!krakenFile) return;
                  setKrakenBusy(true);
                  setKrakenError(null);
                  try {
                    const res = await onImportKraken(
                      krakenFile,
                      installScope,
                      krakenOverwrite,
                      krakenModelName
                    );
                    if (res.ok) {
                      setKrakenFile(null);
                      setKrakenModelName("");
                      setKrakenOverwrite(false);
                      setKrakenError(null);
                      setKrakenInputKey((k) => k + 1);
                    } else {
                      setKrakenError(res.error ?? t.krakenImportHeading);
                    }
                  } finally {
                    setKrakenBusy(false);
                  }
                }}
              >
                {krakenBusy ? (
                  <Loader2 size={15} className="spin" />
                ) : (
                  <RefreshCw size={15} />
                )}
                <span>{krakenBusy ? t.krakenConverting : t.krakenConvertRun}</span>
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="catalog-custom-details">
        <button
          type="button"
          className="catalog-custom-summary"
          aria-expanded={customOpen}
          onClick={() => setCustomOpen((v) => !v)}
        >
          <UploadCloud size={15} />
          <span>{t.catalogCustomHeading}</span>
          <ChevronDown
            size={14}
            className={customOpen ? "sidebar-tools-chevron open" : "sidebar-tools-chevron"}
          />
        </button>
        <div
          className={customOpen ? "smooth-collapse is-open" : "smooth-collapse"}
          aria-hidden={!customOpen}
          inert={!customOpen ? true : undefined}
        >
          <div className="smooth-collapse-inner">
            <div className="model-upload-box">
              <p className="model-upload-hint">{t.catalogCustomSub}</p>
              <label className="tb-btn file-picker-label">
                <FolderUp size={15} />
                <span>{t.modelChooseFiles}</span>
                <input
                  key={customInputKey}
                  type="file"
                  multiple
                  accept=".onnx,.json,.safetensors,.mlmodel,.zip"
                  onChange={(e) => setCustomFiles(e.target.files)}
                  hidden
                />
              </label>
              {customFiles && customFiles.length > 0 && (
                <div className="model-upload-files">
                  {Array.from(customFiles).map((f) => (
                    <span key={f.name} className="file-chip mono-num">
                      {f.name}
                    </span>
                  ))}
                </div>
              )}
              <button
                type="button"
                className="btn-primary"
                disabled={busy || !customFiles || customFiles.length === 0}
                onClick={async () => {
                  if (!customFiles) return;
                  const ok = await onUploadModel(customFiles, installScope);
                  if (ok) {
                    setCustomFiles(null);
                    setCustomInputKey((k) => k + 1);
                  }
                }}
              >
                <UploadCloud size={15} />
                <span>{t.modelUploadRun}</span>
              </button>
              <div className="code-hint-details">
                <button
                  type="button"
                  className="catalog-hint-toggle"
                  aria-expanded={onnxHintOpen}
                  onClick={() => setOnnxHintOpen((v) => !v)}
                >
                  <span>{t.onnxHintSummary}</span>
                  <ChevronDown
                    size={13}
                    className={onnxHintOpen ? "sidebar-tools-chevron open" : "sidebar-tools-chevron"}
                  />
                </button>
                <div
                  className={onnxHintOpen ? "smooth-collapse is-open" : "smooth-collapse"}
                  aria-hidden={!onnxHintOpen}
                  inert={!onnxHintOpen ? true : undefined}
                >
                  <div className="smooth-collapse-inner">
                    <code className="code-hint">{t.onnxHint}</code>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </ModalFrame>
  );
}

interface ConfirmDeletePagesModalProps {
  pages: PageSummary[];
  busy: boolean;
  t: Messages;
  onConfirm: () => void;
  onClose: () => void;
}

export function ConfirmDeletePagesModal({
  pages,
  busy,
  t,
  onConfirm,
  onClose,
}: ConfirmDeletePagesModalProps) {
  const totalLines = pages.reduce((acc, p) => acc + p.line_count, 0);
  const totalVerified = pages.reduce((acc, p) => acc + p.verified_count, 0);
  const shownPages = pages.slice(0, 6);
  const remainingCount = Math.max(0, pages.length - shownPages.length);
  const title =
    pages.length === 1
      ? t.deletePageModalTitle
      : `${t.deletePagesModalTitle} (${pages.length})`;

  return (
    <ModalFrame
      title={title}
      onClose={() => {
        if (!busy) onClose();
      }}
    >
      <div className="delete-pages-list">
        {shownPages.map((p) => (
          <span key={p.id} className="delete-page-chip mono-num">
            <strong>{p.id}</strong>
            <span className="muted">
              {p.line_count} {t.linesCount}
            </span>
          </span>
        ))}
        {remainingCount > 0 && (
          <span className="delete-page-chip">
            … {t.deletePagesAndMore} {remainingCount}
          </span>
        )}
      </div>

      {totalVerified > 0 && (
        <div className="delete-pages-warn" role="alert">
          <AlertTriangle size={16} />
          <span>
            {t.deletePagesVerifiedWarn}: {totalVerified}
          </span>
        </div>
      )}

      <p className="modal-sub">
        {t.deletePagesWarning}
        {totalLines > 0 ? ` (${totalLines} ${t.linesCount})` : ""}
      </p>

      <div className="modal-actions">
        <button type="button" className="tb-btn" disabled={busy} onClick={onClose}>
          {t.deletePagesCancelBtn}
        </button>
        <button type="button" className="btn-danger" disabled={busy} onClick={onConfirm}>
          <Trash2 size={15} />
          <span>{t.deletePagesConfirmBtn}</span>
        </button>
      </div>
    </ModalFrame>
  );
}
