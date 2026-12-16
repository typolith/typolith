import {
  AlertTriangle,
  BookA,
  BookMarked,
  BookOpen,
  CheckCircle2,
  Columns2,
  Compass,
  Copy,
  Download,
  GitCompareArrows,
  Info,
  LayoutGrid,
  Plus,
  RefreshCw,
  RotateCcw,
  ScanSearch,
  Search,
  Sparkles,
  StickyNote,
  Table2,
  Trash2,
  Upload,
  WrapText,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  AmbiguousStyleSuggestion,
  BookAdapterStatus,
  BookGeometryApplyResponse,
  BookLexiconApplyResponse,
  BookLexiconResponse,
  BookLmStatus,
  BookNoteLinksResponse,
  BookSelfAdaptResponse,
  CollationMode,
  CollationResponse,
  CollationWitnessInput,
  ComputeDevice,
  DehyphenatedPageResponse,
  DetectStylesResponse,
  DictionaryAlphabetProfile,
  DictionaryEntriesResponse,
  DictionaryLayoutMode,
  DictionaryNumberingMode,
  DictionaryOverridesResponse,
  DictionaryQaResponse,
  GeometryJobState,
  LangCode,
  MedievalLayoutReport,
  Page,
  PageGeometryApplyResponse,
  PageGeometryReport,
  PageNoteLinksResponse,
  PowerMode,
  PromoteTableResponse,
  ReconstructedTable,
  SplitSpreadsResponse,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { GeometryQuadEditor } from "./GeometryQuadEditor";
import MissedTextPanel from "./MissedTextPanel";
import { ModalFrame } from "./Modals";

export type StructureTab =
  | "alphabet"
  | "entries"
  | "dehyphen"
  | "styles"
  | "lexicon"
  | "spreads"
  | "geometry"
  | "missed"
  | "medieval"
  | "notes"
  | "collate";

interface StructureModalProps {
  t: Messages;
  lang: LangCode;
  activePageId: string | null;
  initialTab?: StructureTab;
  imageVersion?: number;
  selectedModel?: string;
  computeDevice?: ComputeDevice;
  powerMode?: PowerMode;
  onJumpLine: (pageId: string, lineId: string) => void;
  onRefreshPage: () => Promise<void>;
  onGeometryChanged?: (updatedPage?: Page) => Promise<void>;
  onSpreadsSplit?: (res: SplitSpreadsResponse) => Promise<void>;
  onClose: () => void;
}

export function StructureModal({
  t,
  lang,
  activePageId,
  initialTab = "lexicon",
  imageVersion = 0,
  selectedModel,
  computeDevice = "auto",
  powerMode = "normal",
  onJumpLine,
  onRefreshPage,
  onGeometryChanged,
  onSpreadsSplit,
  onClose,
}: StructureModalProps) {
  const [tab, setTab] = useState<StructureTab>(initialTab);
  const [alphabet, setAlphabet] = useState<DictionaryAlphabetProfile>("auto");
  const [layoutMode, setLayoutMode] = useState<DictionaryLayoutMode>("auto");
  const [numberingMode, setNumberingMode] = useState<DictionaryNumberingMode>("auto");
  const [excludeApparatus, setExcludeApparatus] = useState(true);
  const [qaSubTab, setQaSubTab] = useState<"anomalies" | "flags" | "pages" | "all">("anomalies");
  const [qaData, setQaData] = useState<DictionaryQaResponse | null>(null);
  const [overridesData, setOverridesData] = useState<DictionaryOverridesResponse | null>(null);
  const [dictSettingsReady, setDictSettingsReady] = useState(false);
  const [overrideBusy, setOverrideBusy] = useState(false);
  const [showEntryCrops, setShowEntryCrops] = useState(true);
  const [expandedSplitEntryId, setExpandedSplitEntryId] = useState<string | null>(null);
  const [entriesQuery, setEntriesQuery] = useState("");
  const [entriesData, setEntriesData] = useState<DictionaryEntriesResponse | null>(null);
  const [dictExportBusy, setDictExportBusy] = useState(false);
  const [dehyphData, setDehypData] = useState<DehyphenatedPageResponse | null>(null);
  const [analyzeVisual, setAnalyzeVisual] = useState(true);
  const [useBookGrammar, setUseBookGrammar] = useState(true);
  const [onlyAmbiguous, setOnlyAmbiguous] = useState(false);
  const [styleData, setStyleData] = useState<DetectStylesResponse | null>(null);
  const [lexiconData, setLexiconData] = useState<BookLexiconResponse | null>(null);
  const [selectedRules, setSelectedRules] = useState<Record<string, boolean>>({});
  const [lexiconApplyResult, setLexiconApplyResult] = useState<BookLexiconApplyResponse | null>(
    null
  );
  const [bookLmData, setBookLmData] = useState<BookLmStatus | null>(null);
  const [bookLmBusy, setBookLmBusy] = useState(false);
  const [bookAdapterData, setBookAdapterData] = useState<BookAdapterStatus | null>(null);
  const [bookAdaptBusy, setBookAdaptBusy] = useState(false);
  const [refineFlagged, setRefineFlagged] = useState(false);
  const [selfAdaptResult, setSelfAdaptResult] = useState<BookSelfAdaptResponse | null>(null);
  const [spreadData, setSpreadData] = useState<SplitSpreadsResponse | null>(null);
  const [selectedSpreads, setSelectedSpreads] = useState<Record<string, boolean>>({});
  const [spreadApplyResult, setSpreadApplyResult] = useState<SplitSpreadsResponse | null>(null);
  const [noteLinksData, setNoteLinksData] = useState<PageNoteLinksResponse | null>(null);
  const [bookNotesData, setBookNotesData] = useState<BookNoteLinksResponse | null>(null);
  const [collateMode, setCollateMode] = useState<CollationMode>("orthographic");
  const [collateWitnesses, setCollateWitnesses] = useState<CollationWitnessInput[]>([
    { siglum: "B", label: "Witness B", text: "" },
  ]);
  const [collateData, setCollateData] = useState<CollationResponse | null>(null);
  const [collateShowAll, setCollateShowAll] = useState(false);
  const [collateExportBusy, setCollateExportBusy] = useState(false);
  const [geometryData, setGeometryData] = useState<PageGeometryReport | null>(null);
  const [geoDeskew, setGeoDeskew] = useState(true);
  const [geoDewarp, setGeoDewarp] = useState(true);
  const [geoPerspective, setGeoPerspective] = useState(true);
  const [geoShadows, setGeoShadows] = useState(false);
  const [geoBleed, setGeoBleed] = useState(false);
  const [geometryBookResult, setGeometryBookResult] = useState<BookGeometryApplyResponse | null>(
    null
  );
  const [geoBookConfirm, setGeoBookConfirm] = useState(false);
  const [geoAutoNoChange, setGeoAutoNoChange] = useState(false);
  const [geoQuadOpen, setGeoQuadOpen] = useState(false);
  const [geoJob, setGeoJob] = useState<GeometryJobState | null>(null);
  const [geoJobCancelling, setGeoJobCancelling] = useState(false);
  const [medievalData, setMedievalData] = useState<MedievalLayoutReport | null>(null);
  const [medievalSubTab, setMedievalSubTab] = useState<"dropvyaz" | "parallel" | "tables">(
    "dropvyaz"
  );
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [debouncedEntriesQuery, setDebouncedEntriesQuery] = useState("");
  const entriesAbortRef = useRef<AbortController | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const collateModeOptions = useMemo<Array<SelectOption<CollationMode>>>(
    () => [
      { value: "orthographic", label: t.structCollateModeOrtho },
      { value: "diplomatic", label: t.structCollateModeDiplo },
    ],
    [t]
  );

  const alphabetOptions = useMemo<Array<SelectOption<DictionaryAlphabetProfile>>>(
    () => [
      { value: "auto", label: t.structAlphaAuto },
      { value: "pre-1918", label: t.structAlphaPre1918 },
      { value: "cu-synodal", label: t.structAlphaCu },
      { value: "sreznevsky", label: t.structAlphaSreznevsky },
      { value: "belarusian-hist", label: t.structAlphaBel },
      { value: "modern-ru", label: t.structAlphaModern },
      { value: "greek-polytonic", label: t.structAlphaGreek },
    ],
    [t]
  );

  const layoutModeOptions = useMemo<Array<SelectOption<DictionaryLayoutMode>>>(
    () => [
      { value: "auto", label: t.structDictLayoutAuto },
      { value: "hanging_fit", label: t.structDictLayoutHangingFit },
      { value: "hanging", label: t.structDictLayoutHanging },
      { value: "indent", label: t.structDictLayoutIndent },
      { value: "numbered", label: t.structDictLayoutNumbered },
    ],
    [t]
  );

  const numberingModeOptions = useMemo<Array<SelectOption<DictionaryNumberingMode>>>(
    () => [
      { value: "auto", label: t.structDictNumberingAuto },
      { value: "page", label: t.structDictNumberingPage },
      { value: "column", label: t.structDictNumberingColumn },
    ],
    [t]
  );

  const loadDictionaryOverrides = useCallback(async () => {
    try {
      const res = await fetch(apiUrl("/api/project/dictionary-overrides"));
      if (!res.ok) return null;
      const payload = (await res.json()) as DictionaryOverridesResponse;
      setOverridesData(payload);
      setAlphabet(payload.settings.alphabet_profile);
      setLayoutMode(payload.settings.layout_mode);
      setNumberingMode(payload.settings.numbering_mode);
      setExcludeApparatus(Boolean(payload.settings.exclude_apparatus));
      setDictSettingsReady(true);
      return payload;
    } catch {
      setDictSettingsReady(true);
      return null;
    }
  }, []);

  const loadQa = useCallback(
    async (
      profile: DictionaryAlphabetProfile,
      layout: DictionaryLayoutMode,
      numbering: DictionaryNumberingMode,
      excludeApp: boolean
    ) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(
          apiUrl(
            `/api/project/dictionary-qa?alphabet=${encodeURIComponent(profile)}&layout_mode=${encodeURIComponent(layout)}&numbering_mode=${encodeURIComponent(numbering)}&exclude_apparatus=${excludeApp ? "true" : "false"}&limit=300`
          )
        );
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        setQaData((await res.json()) as DictionaryQaResponse);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [lang]
  );

  const loadEntries = useCallback(
    async (
      profile: DictionaryAlphabetProfile,
      layout: DictionaryLayoutMode,
      excludeApp: boolean,
      query: string
    ) => {
      if (entriesAbortRef.current) {
        entriesAbortRef.current.abort();
      }
      const controller = new AbortController();
      entriesAbortRef.current = controller;
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(
          apiUrl(
            `/api/project/dictionary-entries?alphabet=${encodeURIComponent(profile)}&layout_mode=${encodeURIComponent(layout)}&exclude_apparatus=${excludeApp ? "true" : "false"}&dehyphenate=true&q=${encodeURIComponent(query)}&limit=150`
          ),
          { signal: controller.signal }
        );
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        const payload = (await res.json()) as DictionaryEntriesResponse;
        if (!controller.signal.aborted) {
          setEntriesData(payload);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (err instanceof Error && err.name === "AbortError") {
          return;
        }
        setError(formatUserError(err, lang, "structure"));
      } finally {
        if (entriesAbortRef.current === controller) {
          entriesAbortRef.current = null;
          setLoading(false);
        }
      }
    },
    [lang]
  );

  const updateDictionarySettings = useCallback(
    async (
      patch: Partial<{
        alphabet_profile: DictionaryAlphabetProfile;
        layout_mode: DictionaryLayoutMode;
        numbering_mode: DictionaryNumberingMode;
        exclude_apparatus: boolean;
      }>
    ) => {
      if (patch.alphabet_profile !== undefined) setAlphabet(patch.alphabet_profile);
      if (patch.layout_mode !== undefined) setLayoutMode(patch.layout_mode);
      if (patch.numbering_mode !== undefined) setNumberingMode(patch.numbering_mode);
      if (patch.exclude_apparatus !== undefined) setExcludeApparatus(patch.exclude_apparatus);
      try {
        const res = await fetch(apiUrl("/api/project/dictionary-overrides"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ settings: patch }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        setOverridesData((await res.json()) as DictionaryOverridesResponse);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      }
    },
    [lang]
  );

  const applyDictionaryOverride = useCallback(
    async (
      action: "force" | "suppress" | "clear" | "reset_overrides",
      pageId?: string,
      lineId?: string
    ) => {
      setOverrideBusy(true);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/dictionary-overrides"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action,
            page_id: pageId ?? null,
            line_id: lineId ?? null,
          }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        const nextOverrides = (await res.json()) as DictionaryOverridesResponse;
        setOverridesData(nextOverrides);
        setExpandedSplitEntryId(null);
        if (tab === "entries") {
          await loadEntries(alphabet, layoutMode, excludeApparatus, debouncedEntriesQuery);
        } else {
          await loadQa(alphabet, layoutMode, numberingMode, excludeApparatus);
        }
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setOverrideBusy(false);
      }
    },
    [alphabet, layoutMode, numberingMode, excludeApparatus, debouncedEntriesQuery, tab, lang, loadQa, loadEntries]
  );

  const downloadDictionaryExport = useCallback(
    async (fmt: "dict-json" | "dict-sqlite" | "tei-lex0") => {
      setDictExportBusy(true);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/export"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ format: fmt, dehyphenate: true }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "export");
        const blob = await res.blob();
        const disp = res.headers.get("Content-Disposition") ?? "";
        const match = /filename="([^"]+)"/.exec(disp);
        const defaultName =
          fmt === "dict-json"
            ? "dictionary.json"
            : fmt === "dict-sqlite"
              ? "dictionary.sqlite"
              : "dictionary.lex0.tei.xml";
        const filename = match?.[1] ?? defaultName;
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = filename;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(url);
      } catch (err) {
        setError(formatUserError(err, lang, "export"));
      } finally {
        setDictExportBusy(false);
      }
    },
    [lang]
  );

  const loadDehyphen = useCallback(async (pageId: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(pageId)}/dehyphenated?cross_page=true`)
      );
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      setDehypData((await res.json()) as DehyphenatedPageResponse);
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setLoading(false);
    }
  }, [lang]);

  const runDetectStyles = useCallback(
    async (pageId: string, applyChanges: boolean) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(
          apiUrl(`/api/pages/${encodeURIComponent(pageId)}/detect-styles`),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              analyze_visual: analyzeVisual,
              apply: applyChanges,
              use_book_grammar: useBookGrammar,
            }),
          }
        );
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        const payload = (await res.json()) as DetectStylesResponse;
        setStyleData(payload);
        if (!payload.ambiguous_suggestions || payload.ambiguous_suggestions.length === 0) {
          setOnlyAmbiguous(false);
        }
        if (applyChanges && payload.applied > 0) {
          await onRefreshPage();
        }
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [analyzeVisual, useBookGrammar, onRefreshPage, lang]
  );

  const loadLexicon = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const adapterQuery = selectedModel
        ? `?model_path=${encodeURIComponent(selectedModel)}`
        : "";
      const [res, lmRes, adRes] = await Promise.all([
        fetch(apiUrl("/api/project/book-lexicon")),
        fetch(apiUrl("/api/project/book-lm")),
        fetch(apiUrl(`/api/project/book-adapter${adapterQuery}`)),
      ]);
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      const payload = (await res.json()) as BookLexiconResponse;
      setLexiconData(payload);
      const nextSelected: Record<string, boolean> = {};
      for (const r of payload.rules) {
        nextSelected[`${r.src}->${r.dst}`] = true;
      }
      setSelectedRules(nextSelected);
      if (lmRes.ok) {
        setBookLmData((await lmRes.json()) as BookLmStatus);
      }
      if (adRes.ok) {
        setBookAdapterData((await adRes.json()) as BookAdapterStatus);
      }
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setLoading(false);
    }
  }, [lang, selectedModel]);

  const runSelfAdapt = useCallback(async () => {
    setBookAdaptBusy(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/self-adapt"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_path: selectedModel || null,
          device: computeDevice,
          power_mode: powerMode,
          train_optical: true,
          train_lm: true,
          refine_flagged: refineFlagged,
        }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      const payload = (await res.json()) as BookSelfAdaptResponse;
      setSelfAdaptResult(payload);
      setBookAdapterData(payload.optical_adapter);
      setBookLmData(payload.book_lm);
      if (payload.refinement && payload.refinement.lines_refined > 0) {
        await onRefreshPage();
      }
      await loadLexicon();
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setBookAdaptBusy(false);
    }
  }, [selectedModel, computeDevice, powerMode, refineFlagged, lang, onRefreshPage, loadLexicon]);

  const runToggleBookAdapter = useCallback(
    async (enabled: boolean) => {
      setBookAdaptBusy(true);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/book-adapter/toggle"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        setBookAdapterData((await res.json()) as BookAdapterStatus);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setBookAdaptBusy(false);
      }
    },
    [lang]
  );

  const runDeleteBookAdapter = useCallback(async () => {
    setBookAdaptBusy(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/book-adapter"), {
        method: "DELETE",
      });
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      setBookAdapterData((await res.json()) as BookAdapterStatus);
      setSelfAdaptResult(null);
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setBookAdaptBusy(false);
    }
  }, [lang]);

  const runTrainBookLm = useCallback(
    async (force: boolean) => {
      setBookLmBusy(true);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/book-lm/train"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ force }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        setBookLmData((await res.json()) as BookLmStatus);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setBookLmBusy(false);
      }
    },
    [lang]
  );

  const runToggleBookLm = useCallback(
    async (enabled: boolean) => {
      setBookLmBusy(true);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/book-lm/toggle"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        setBookLmData((await res.json()) as BookLmStatus);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setBookLmBusy(false);
      }
    },
    [lang]
  );

  const runDeleteBookLm = useCallback(async () => {
    setBookLmBusy(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/book-lm"), {
        method: "DELETE",
      });
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      setBookLmData((await res.json()) as BookLmStatus);
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setBookLmBusy(false);
    }
  }, [lang]);

  const runApplyLexicon = useCallback(async () => {
    if (!lexiconData) return;
    const chosen = lexiconData.rules
      .filter((r) => selectedRules[`${r.src}->${r.dst}`])
      .map((r) => ({ src: r.src, dst: r.dst }));
    if (chosen.length === 0) return;

    setLoading(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/book-lexicon/apply"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rules: chosen }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      const applied = (await res.json()) as BookLexiconApplyResponse;
      setLexiconApplyResult(applied);
      if (applied.lines_changed > 0) {
        await onRefreshPage();
      }
      await loadLexicon();
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setLoading(false);
    }
  }, [lexiconData, selectedRules, onRefreshPage, loadLexicon, lang]);

  const loadSpreads = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/split-spreads"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dry_run: true }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      const payload = (await res.json()) as SplitSpreadsResponse;
      setSpreadData(payload);
      const nextSelected: Record<string, boolean> = {};
      for (const c of payload.candidates) {
        if (c.is_spread && !c.has_verified) {
          nextSelected[c.page_id] = true;
        }
      }
      setSelectedSpreads(nextSelected);
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setLoading(false);
    }
  }, [lang]);

  const runSplitSpreads = useCallback(async () => {
    if (!spreadData) return;
    const chosen = spreadData.candidates
      .filter((c) => c.is_spread && selectedSpreads[c.page_id])
      .map((c) => c.page_id);
    if (chosen.length === 0) return;

    setLoading(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/split-spreads"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ page_ids: chosen, dry_run: false }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      const applied = (await res.json()) as SplitSpreadsResponse;
      setSpreadApplyResult(applied);
      if (applied.split_pages.length > 0) {
        if (onSpreadsSplit) {
          await onSpreadsSplit(applied);
        } else {
          await onRefreshPage();
        }
      }
      await loadSpreads();
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setLoading(false);
    }
  }, [spreadData, selectedSpreads, onSpreadsSplit, onRefreshPage, loadSpreads, lang]);

  const loadNoteLinks = useCallback(
    async (pageId: string) => {
      setLoading(true);
      setError(null);
      try {
        const [pageRes, bookRes] = await Promise.all([
          fetch(apiUrl(`/api/pages/${encodeURIComponent(pageId)}/note-links`)),
          fetch(apiUrl("/api/project/note-links")),
        ]);
        if (!pageRes.ok) throw await extractApiError(pageRes, lang, "structure");
        setNoteLinksData((await pageRes.json()) as PageNoteLinksResponse);
        if (bookRes.ok) {
          setBookNotesData((await bookRes.json()) as BookNoteLinksResponse);
        }
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [lang]
  );

  const loadGeometry = useCallback(
    async (pageId: string) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(apiUrl(`/api/pages/${encodeURIComponent(pageId)}/geometry`));
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        setGeometryData((await res.json()) as PageGeometryReport);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [lang]
  );

  const applyPageGeometry = useCallback(
    async (pageId: string, mode: "auto" | "force" = "auto") => {
      setLoading(true);
      setError(null);
      setGeoAutoNoChange(false);
      try {
        const res = await fetch(apiUrl(`/api/pages/${encodeURIComponent(pageId)}/geometry/apply`), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mode,
            deskew: geoDeskew,
            dewarp: geoDewarp,
            perspective: geoPerspective,
            cleanup_shadows: geoShadows,
            suppress_bleedthrough: geoBleed,
          }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        const applied = (await res.json()) as PageGeometryApplyResponse;
        setGeometryData(applied);
        if (mode === "auto" && applied.applied === false) {
          setGeoAutoNoChange(true);
        }
        if (onGeometryChanged) {
          await onGeometryChanged(applied.page);
        } else {
          await onRefreshPage();
        }
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [geoDeskew, geoDewarp, geoPerspective, geoShadows, geoBleed, lang, onGeometryChanged, onRefreshPage]
  );

  const revertPageGeometry = useCallback(
    async (pageId: string) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(apiUrl(`/api/pages/${encodeURIComponent(pageId)}/geometry/revert`), {
          method: "POST",
        });
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        const reverted = (await res.json()) as PageGeometryApplyResponse;
        setGeometryData(reverted);
        if (onGeometryChanged) {
          await onGeometryChanged(reverted.page);
        } else {
          await onRefreshPage();
        }
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [lang, onGeometryChanged, onRefreshPage]
  );

  const loadActiveGeometryJob = useCallback(async () => {
    try {
      const res = await fetch(apiUrl("/api/project/geometry/jobs/active"));
      if (!res.ok) return;
      const payload = (await res.json()) as { job: GeometryJobState | null };
      if (payload.job) {
        setGeoJob(payload.job);
      }
    } catch {
      // Ignore background active-job probe failure
    }
  }, []);

  const applyBookGeometry = useCallback(async () => {
    setGeoBookConfirm(false);
    setError(null);
    setGeometryBookResult(null);
    setGeoJobCancelling(false);
    try {
      const res = await fetch(apiUrl("/api/project/geometry/jobs"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "auto",
          deskew: geoDeskew,
          dewarp: geoDewarp,
          perspective: geoPerspective,
          cleanup_shadows: geoShadows,
          suppress_bleedthrough: geoBleed,
        }),
      });
      if (res.status === 409) {
        await loadActiveGeometryJob();
        return;
      }
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      const payload = (await res.json()) as { job: GeometryJobState };
      setGeoJob(payload.job);
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    }
  }, [
    geoDeskew,
    geoDewarp,
    geoPerspective,
    geoShadows,
    geoBleed,
    lang,
    loadActiveGeometryJob,
  ]);

  const cancelBookGeometryJob = useCallback(async () => {
    if (!geoJob || geoJob.status !== "running") return;
    setGeoJobCancelling(true);
    try {
      const res = await fetch(
        apiUrl(`/api/project/geometry/jobs/${encodeURIComponent(geoJob.job_id)}/cancel`),
        { method: "POST" }
      );
      if (res.ok) {
        const payload = (await res.json()) as { job: GeometryJobState };
        setGeoJob(payload.job);
      }
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    }
  }, [geoJob, lang]);

  const applyManualQuad = useCallback(
    async (corners: [number, number][]) => {
      if (!activePageId) return;
      setLoading(true);
      setError(null);
      setGeoAutoNoChange(false);
      try {
        const res = await fetch(
          apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/geometry/apply`),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              mode: "force",
              deskew: geoDeskew,
              dewarp: geoDewarp,
              perspective: true,
              cleanup_shadows: geoShadows,
              suppress_bleedthrough: geoBleed,
              manual_quad: corners,
            }),
          }
        );
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        const applied = (await res.json()) as PageGeometryApplyResponse;
        setGeometryData(applied);
        setGeoQuadOpen(false);
        if (onGeometryChanged) {
          await onGeometryChanged(applied.page);
        } else {
          await onRefreshPage();
        }
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [
      activePageId,
      geoDeskew,
      geoDewarp,
      geoShadows,
      geoBleed,
      lang,
      onGeometryChanged,
      onRefreshPage,
    ]
  );

  const initialQuadCorners = useMemo<[number, number][]>(() => {
    if (!geometryData) {
      return [
        [0, 0],
        [100, 0],
        [100, 100],
        [0, 100],
      ];
    }
    if (geometryData.manual_quad && geometryData.manual_quad.length === 4) {
      return geometryData.manual_quad;
    }
    if (
      !geometryData.rectified &&
      geometryData.folio_quad?.detected &&
      geometryData.folio_quad.corners &&
      geometryData.folio_quad.corners.length === 4
    ) {
      return geometryData.folio_quad.corners.map((p) => [p[0], p[1]] as [number, number]);
    }
    const aw = geometryData.archival_width ?? geometryData.width;
    const ah = geometryData.archival_height ?? geometryData.height;
    const mx = Math.round(aw * 0.05);
    const my = Math.round(ah * 0.05);
    return [
      [mx, my],
      [Math.max(mx + 40, aw - mx), my],
      [Math.max(mx + 40, aw - mx), Math.max(my + 40, ah - my)],
      [mx, Math.max(my + 40, ah - my)],
    ];
  }, [geometryData]);

  const loadMedievalLayout = useCallback(
    async (pageId: string) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(
          apiUrl(`/api/pages/${encodeURIComponent(pageId)}/medieval-layout`)
        );
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        setMedievalData((await res.json()) as MedievalLayoutReport);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [lang]
  );

  const promoteImplicitTable = useCallback(
    async (pageId: string, lineIds: string[]) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(
          apiUrl(`/api/pages/${encodeURIComponent(pageId)}/tables/promote`),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ line_ids: lineIds }),
          }
        );
        if (!res.ok) throw await extractApiError(res, lang, "structure");
        (await res.json()) as PromoteTableResponse;
        await onRefreshPage();
        await loadMedievalLayout(pageId);
      } catch (err) {
        setError(formatUserError(err, lang, "structure"));
      } finally {
        setLoading(false);
      }
    },
    [lang, loadMedievalLayout, onRefreshPage]
  );

  const copyTextWithFeedback = useCallback((key: string, text: string) => {
    if (!text) return;
    void navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => {
      setCopiedKey((prev) => (prev === key ? null : prev));
    }, 1600);
  }, []);

  const buildTableMarkdownClient = useCallback((tbl: ReconstructedTable): string => {
    const numCols = Math.max(1, tbl.cols_count || 1);
    const toCols = (rowIdx: number): string[] => {
      const row = tbl.rows[rowIdx];
      const cols: string[] = [];
      for (const cell of row?.cells ?? []) {
        cols.push((cell.text || "").replace(/\|/g, "\\|").replace(/\n+/g, " ").trim());
        const span = Math.max(1, cell.colspan || 1);
        for (let i = 1; i < span; i += 1) cols.push("");
      }
      while (cols.length < numCols) cols.push("");
      return cols.slice(0, numCols);
    };
    if (tbl.rows.length === 0) return "";
    const out = [
      `| ${toCols(0).join(" | ")} |`,
      `| ${Array.from({ length: numCols }, () => "---").join(" | ")} |`,
    ];
    for (let r = 1; r < tbl.rows.length; r += 1) {
      out.push(`| ${toCols(r).join(" | ")} |`);
    }
    return out.join("\n");
  }, []);

  const buildTableCsvClient = useCallback((tbl: ReconstructedTable): string => {
    const numCols = Math.max(1, tbl.cols_count || 1);
    const esc = (v: string) => {
      const clean = v.replace(/\n+/g, " ").trim();
      return /[",\n]/.test(clean) ? `"${clean.replace(/"/g, '""')}"` : clean;
    };
    return tbl.rows
      .map((row) => {
        const cols: string[] = [];
        for (const cell of row.cells) {
          cols.push(esc(cell.text || ""));
          const span = Math.max(1, cell.colspan || 1);
          for (let i = 1; i < span; i += 1) cols.push("");
        }
        while (cols.length < numCols) cols.push("");
        return cols.slice(0, numCols).join(",");
      })
      .join("\n");
  }, []);

  const buildParallelMarkdownClient = useCallback((report: MedievalLayoutReport["parallel_columns"]) => {
    if (!report.aligned_rows.length || report.columns_count < 2) return "";
    const ncols = report.columns_count;
    const headers = Array.from(
      { length: ncols },
      (_, idx) => `Col ${idx + 1} (${report.column_scripts[idx] ?? ""})`
    );
    const lines = [
      `| ${headers.join(" | ")} |`,
      `| ${Array.from({ length: ncols }, () => "---").join(" | ")} |`,
    ];
    for (const r of report.aligned_rows) {
      const cells = r.columns.map((c) =>
        (c.text || "").replace(/\|/g, "\\|").replace(/\n+/g, " ").trim()
      );
      while (cells.length < ncols) cells.push("");
      lines.push(`| ${cells.slice(0, ncols).join(" | ")} |`);
    }
    return lines.join("\n");
  }, []);

  const runCollation = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/collate"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          witnesses: collateWitnesses,
          mode: collateMode,
          include_current_project: true,
          export_format: "json",
        }),
      });
      if (!res.ok) throw await extractApiError(res, lang, "structure");
      setCollateData((await res.json()) as CollationResponse);
    } catch (err) {
      setError(formatUserError(err, lang, "structure"));
    } finally {
      setLoading(false);
    }
  }, [collateWitnesses, collateMode, lang]);

  const downloadCollationExport = useCallback(
    async (fmt: "tei" | "html") => {
      setCollateExportBusy(true);
      setError(null);
      try {
        const res = await fetch(apiUrl("/api/project/collate"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            witnesses: collateWitnesses,
            mode: collateMode,
            include_current_project: true,
            export_format: fmt,
          }),
        });
        if (!res.ok) throw await extractApiError(res, lang, "export");
        const blob = await res.blob();
        const disp = res.headers.get("Content-Disposition") ?? "";
        const match = /filename="([^"]+)"/.exec(disp);
        const filename =
          match?.[1] ?? (fmt === "tei" ? "collation.apparatus.tei.xml" : "collation.html");
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = filename;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(url);
      } catch (err) {
        setError(formatUserError(err, lang, "export"));
      } finally {
        setCollateExportBusy(false);
      }
    },
    [collateWitnesses, collateMode, lang]
  );

  const handleLoadWitnessFile = useCallback(
    async (idx: number, file: File) => {
      const raw = await file.text();
      let extracted = raw;
      if (file.name.toLowerCase().endsWith(".xml")) {
        try {
          const doc = new DOMParser().parseFromString(raw, "application/xml");
          const unis = Array.from(doc.getElementsByTagName("Unicode"))
            .map((el) => el.textContent?.trim() ?? "")
            .filter(Boolean);
          if (unis.length > 0) {
            extracted = unis.join("\n");
          }
        } catch {
          // Keep raw content if XML parse fails
        }
      }
      const stem = file.name.replace(/\.[^.]+$/, "");
      setCollateWitnesses((prev) =>
        prev.map((w, i) => (i === idx ? { ...w, label: w.label || stem, text: extracted } : w))
      );
    },
    []
  );

  useEffect(() => {
    setOnlyAmbiguous(false);
  }, [activePageId]);

  useEffect(() => {
    if (entriesQuery === "") {
      setDebouncedEntriesQuery("");
      return;
    }
    const timer = window.setTimeout(() => {
      setDebouncedEntriesQuery(entriesQuery);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [entriesQuery]);

  useEffect(() => {
    return () => {
      if (entriesAbortRef.current) {
        entriesAbortRef.current.abort();
      }
    };
  }, []);

  useEffect(() => {
    if (tab === "alphabet" || tab === "entries") {
      if (!dictSettingsReady) {
        void loadDictionaryOverrides();
        return;
      }
      if (tab === "alphabet") {
        void loadQa(alphabet, layoutMode, numberingMode, excludeApparatus);
      } else {
        void loadEntries(alphabet, layoutMode, excludeApparatus, debouncedEntriesQuery);
      }
    } else if (tab === "dehyphen" && activePageId) {
      void loadDehyphen(activePageId);
    } else if (tab === "lexicon") {
      void loadLexicon();
    } else if (tab === "spreads") {
      void loadSpreads();
    } else if (tab === "geometry") {
      if (activePageId) {
        void loadGeometry(activePageId);
      }
      void loadActiveGeometryJob();
    } else if (tab === "medieval" && activePageId) {
      void loadMedievalLayout(activePageId);
    } else if (tab === "notes" && activePageId) {
      void loadNoteLinks(activePageId);
    }
  }, [
    tab,
    dictSettingsReady,
    alphabet,
    layoutMode,
    numberingMode,
    excludeApparatus,
    debouncedEntriesQuery,
    activePageId,
    loadDictionaryOverrides,
    loadQa,
    loadEntries,
    loadDehyphen,
    loadLexicon,
    loadSpreads,
    loadGeometry,
    loadActiveGeometryJob,
    loadMedievalLayout,
    loadNoteLinks,
  ]);

  useEffect(() => {
    if (!geoJob || geoJob.status !== "running") return;
    let cancelled = false;
    const jobId = geoJob.job_id;
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const res = await fetch(
            apiUrl(`/api/project/geometry/jobs/${encodeURIComponent(jobId)}`)
          );
          if (!res.ok) return;
          const payload = (await res.json()) as { job: GeometryJobState };
          if (cancelled) return;
          const nextJob = payload.job;
          setGeoJob(nextJob);
          if (nextJob.status !== "running") {
            setGeoJobCancelling(false);
            if (nextJob.result) {
              setGeometryBookResult(nextJob.result);
            }
            if (nextJob.status === "failed" && nextJob.error) {
              setError(nextJob.error);
            }
            if (activePageId) {
              await loadGeometry(activePageId);
            }
            if (onGeometryChanged) {
              await onGeometryChanged();
            } else {
              await onRefreshPage();
            }
          }
        } catch {
          // Ignore transient poll errors until the next interval tick
        }
      })();
    }, 350);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [
    geoJob?.job_id,
    geoJob?.status,
    activePageId,
    loadGeometry,
    onGeometryChanged,
    onRefreshPage,
  ]);

  return (
    <ModalFrame title={t.structureTitle} subtitle={t.structureSub} onClose={onClose} wide>
      <div className="struct-layout">
        <nav className="struct-nav" role="tablist" aria-orientation="vertical">
          <div className="struct-nav-group">
            <div className="struct-nav-group-label">{t.structGroupText}</div>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "lexicon"}
              className={tab === "lexicon" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("lexicon")}
            >
              <BookMarked size={15} />
              <span>{t.structTabLexicon}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "styles"}
              className={tab === "styles" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("styles")}
            >
              <Sparkles size={15} />
              <span>{t.structTabStyles}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "dehyphen"}
              className={tab === "dehyphen" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("dehyphen")}
            >
              <WrapText size={15} />
              <span>{t.structTabDehyphen}</span>
            </button>
          </div>

          <div className="struct-nav-group">
            <div className="struct-nav-group-label">{t.structGroupPages}</div>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "geometry"}
              className={tab === "geometry" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("geometry")}
            >
              <Compass size={15} />
              <span>{t.structTabGeometry}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "missed"}
              className={tab === "missed" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("missed")}
            >
              <ScanSearch size={15} />
              <span>{t.structTabMissed}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "medieval"}
              className={tab === "medieval" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("medieval")}
            >
              <LayoutGrid size={15} />
              <span>{t.structTabMedieval}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "spreads"}
              className={tab === "spreads" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("spreads")}
            >
              <Columns2 size={15} />
              <span>{t.structTabSpreads}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "notes"}
              className={tab === "notes" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("notes")}
            >
              <StickyNote size={15} />
              <span>{t.structTabNotes}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "entries"}
              className={tab === "entries" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("entries")}
            >
              <BookOpen size={15} />
              <span>{t.structTabEntries}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "alphabet"}
              className={tab === "alphabet" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("alphabet")}
            >
              <BookA size={15} />
              <span>{t.structTabAlphabet}</span>
            </button>
          </div>

          <div className="struct-nav-group">
            <div className="struct-nav-group-label">{t.structGroupCollation}</div>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "collate"}
              className={tab === "collate" ? "struct-nav-btn active" : "struct-nav-btn"}
              onClick={() => setTab("collate")}
            >
              <GitCompareArrows size={15} />
              <span>{t.structTabCollate}</span>
            </button>
          </div>
        </nav>

        <div className="struct-content">
          {error && <div className="clusters-error-banner">{error}</div>}

      {tab === "alphabet" && (
        <div className="struct-panel">
          <div className="struct-toolbar">
            <label className="struct-select-wrap">
              <span>{t.structAlphaLabel}</span>
              <CustomSelect
                size="sm"
                value={alphabet}
                options={alphabetOptions}
                onChange={(val) => void updateDictionarySettings({ alphabet_profile: val })}
                ariaLabel={t.structAlphaLabel}
              />
            </label>
            <label className="struct-select-wrap">
              <span>{t.structDictLayoutLabel}</span>
              <CustomSelect
                size="sm"
                value={layoutMode}
                options={layoutModeOptions}
                onChange={(val) => void updateDictionarySettings({ layout_mode: val })}
                ariaLabel={t.structDictLayoutLabel}
              />
            </label>
            <label className="struct-select-wrap">
              <span>{t.structDictNumberingLabel}</span>
              <CustomSelect
                size="sm"
                value={numberingMode}
                options={numberingModeOptions}
                onChange={(val) => void updateDictionarySettings({ numbering_mode: val })}
                ariaLabel={t.structDictNumberingLabel}
              />
            </label>
            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={excludeApparatus}
                onChange={(e) =>
                  void updateDictionarySettings({ exclude_apparatus: e.target.checked })
                }
              />
              <span>{t.structDictExcludeApparatus}</span>
            </label>
            {((overridesData?.force_headwords.length ?? 0) +
              (overridesData?.suppress_headwords.length ?? 0) >
              0 ||
              (qaData &&
                qaData.override_counts.forced + qaData.override_counts.suppressed > 0)) && (
              <button
                type="button"
                className="mini-link-btn"
                disabled={overrideBusy}
                onClick={() => void applyDictionaryOverride("reset_overrides")}
              >
                <RotateCcw size={13} />
                <span>{t.structEntriesResetOverridesBtn}</span>
              </button>
            )}
          </div>

          {qaData && (
            <>
              <div className="struct-kpis">
                <span className="struct-kpi">
                  <strong>{qaData.total_headwords}</strong> {t.structHeadwordsLabel}
                </span>
                <span className={qaData.overall_lnds_pct >= 98 ? "struct-kpi ok" : "struct-kpi warn"}>
                  <strong>{qaData.overall_lnds_pct.toFixed(1)}%</strong> {t.structDictLndsLabel}
                </span>
                {qaData.block_count > 1 && (
                  <span className="struct-kpi">
                    <strong>{qaData.block_count}</strong> {t.structDictBlocksLabel}
                  </span>
                )}
                <span className={qaData.anomaly_count > 0 ? "struct-kpi warn" : "struct-kpi ok"}>
                  <strong>{qaData.anomaly_count}</strong> {t.structAnomaliesLabel}
                </span>
                {qaData.line_flag_count > 0 && (
                  <span className="struct-kpi warn">
                    <strong>{qaData.line_flag_count}</strong> {t.structDictFlagsLabel}
                  </span>
                )}
                {qaData.numbering.issue_count > 0 && (
                  <span className="struct-kpi warn">
                    <strong>{qaData.numbering.issue_count}</strong> {t.structDictNumIssuesLabel}
                  </span>
                )}
                {qaData.page_line_counts.issue_count > 0 && (
                  <span className="struct-kpi warn">
                    <strong>{qaData.page_line_counts.issue_count}</strong>{" "}
                    {t.structDictPageIssuesLabel}
                  </span>
                )}
                {qaData.apparatus_lines_excluded > 0 && (
                  <span className="struct-kpi">
                    <strong>{qaData.apparatus_lines_excluded}</strong> {t.structDictApparatusKpi}
                  </span>
                )}
              </div>

              {qaData.blocks.length > 1 && (
                <div className="struct-dict-blocks">
                  {qaData.blocks.map((blk) => (
                    <span
                      key={`blk-${blk.index}`}
                      className={blk.anomaly_count > 0 ? "struct-kpi warn" : "struct-kpi"}
                    >
                      #{blk.index + 1} ({blk.kind}): {blk.entry_count} · {blk.lnds_pct.toFixed(1)}%
                      {blk.heading ? ` · ${blk.heading}` : ""}
                    </span>
                  ))}
                </div>
              )}

              <div className="struct-dict-subtabs">
                <button
                  type="button"
                  className={qaSubTab === "anomalies" ? "tb-btn active" : "tb-btn"}
                  onClick={() => setQaSubTab("anomalies")}
                >
                  {t.structDictSubAnomalies} ({qaData.anomaly_count})
                </button>
                <button
                  type="button"
                  className={qaSubTab === "flags" ? "tb-btn active" : "tb-btn"}
                  onClick={() => setQaSubTab("flags")}
                >
                  {t.structDictSubFlags} ({qaData.line_flag_count})
                </button>
                <button
                  type="button"
                  className={qaSubTab === "pages" ? "tb-btn active" : "tb-btn"}
                  onClick={() => setQaSubTab("pages")}
                >
                  {t.structDictSubPages} (
                  {qaData.numbering.issue_count + qaData.page_line_counts.issue_count})
                </button>
                <button
                  type="button"
                  className={qaSubTab === "all" ? "tb-btn active" : "tb-btn"}
                  onClick={() => setQaSubTab("all")}
                >
                  {t.structDictSubAll} ({qaData.total_headwords})
                </button>
              </div>

              <div className="struct-list">
                {qaSubTab === "anomalies" &&
                  (qaData.anomaly_count === 0 ? (
                    <div className="struct-ok-box">
                      <CheckCircle2 size={18} />
                      <span>
                        {qaData.total_headwords > 0 ? t.structOrderOk : t.structNoHeadwords}
                      </span>
                    </div>
                  ) : (
                    qaData.anomalies.map((an, i) => (
                      <div key={`${an.page_id}-${an.line_id}-${i}`} className="struct-row warn">
                        <div className="struct-row-main">
                          <div className="struct-row-title">
                            <AlertTriangle size={14} />
                            <strong className="archival-text">{an.headword}</strong>
                            <span className="cluster-reason-tag">
                              {an.kind === "column_order_swap"
                                ? t.structAnomalySwap
                                : an.kind === "duplicate_headword"
                                  ? t.structAnomalyDup
                                  : t.structAnomalyOrder}
                            </span>
                          </div>
                          <div className="muted archival-text">
                            {an.prev_headword ?? "∅"} → <strong>{an.headword}</strong> →{" "}
                            {an.next_headword ?? "∅"} ({an.page_id})
                          </div>
                        </div>
                        <div className="struct-dict-actions-col">
                          <button
                            type="button"
                            className="mini-link-btn"
                            disabled={overrideBusy}
                            onClick={() =>
                              void applyDictionaryOverride("suppress", an.page_id, an.line_id)
                            }
                          >
                            {t.structEntriesMergeBtn}
                          </button>
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(an.page_id, an.line_id);
                              onClose();
                            }}
                          >
                            {t.accuracyJumpBtn}
                          </button>
                        </div>
                      </div>
                    ))
                  ))}

                {qaSubTab === "flags" &&
                  (qaData.line_flags.length === 0 ? (
                    <div className="struct-ok-box">
                      <CheckCircle2 size={18} />
                      <span>{t.structDictNoFlags}</span>
                    </div>
                  ) : (
                    qaData.line_flags.map((flg, idx) => (
                      <div
                        key={`${flg.page_id}-${flg.line_id}-${idx}`}
                        className="struct-row warn"
                      >
                        <div className="struct-row-main">
                          <div className="struct-row-title">
                            <AlertTriangle size={14} />
                            <span className="cluster-reason-tag">
                              {flg.kind === "indent_head"
                                ? t.structDictFlagIndentHead
                                : flg.kind === "far_left"
                                  ? t.structDictFlagFarLeft
                                  : t.structDictFlagFlushLow}
                            </span>
                            <span className="muted mono-num">
                              {flg.page_id} · offset {flg.margin_offset.toFixed(2)}
                            </span>
                          </div>
                          <img
                            className="struct-dict-crop"
                            loading="lazy"
                            src={apiUrl(
                              `/api/pages/${encodeURIComponent(flg.page_id)}/lines/${encodeURIComponent(flg.line_id)}/crop?pad=4`
                            )}
                            alt=""
                          />
                          <div className="archival-text">{flg.text}</div>
                        </div>
                        <div className="struct-dict-actions-col">
                          {flg.kind === "far_left" ? (
                            <button
                              type="button"
                              className="mini-link-btn"
                              disabled={overrideBusy}
                              onClick={() =>
                                void applyDictionaryOverride("suppress", flg.page_id, flg.line_id)
                              }
                            >
                              {t.structEntriesMergeBtn}
                            </button>
                          ) : (
                            <button
                              type="button"
                              className="mini-link-btn"
                              disabled={overrideBusy}
                              onClick={() =>
                                void applyDictionaryOverride("force", flg.page_id, flg.line_id)
                              }
                            >
                              {t.structDictMakeHeadBtn}
                            </button>
                          )}
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(flg.page_id, flg.line_id);
                              onClose();
                            }}
                          >
                            {t.accuracyJumpBtn}
                          </button>
                        </div>
                      </div>
                    ))
                  ))}

                {qaSubTab === "pages" && (
                  <>
                    <div className="struct-row">
                      <div className="struct-row-main">
                        <span className="muted mono-num">
                          {t.structDictNumModePrefix} {qaData.numbering.detected_mode}
                          {qaData.numbering.observed_range
                            ? ` · ${t.structDictNumRangePrefix} ${qaData.numbering.observed_range[0]}–${qaData.numbering.observed_range[1]}`
                            : ""}
                          {` · median ${qaData.page_line_counts.median_lines} lines/page`}
                        </span>
                      </div>
                    </div>
                    {qaData.numbering.issue_count === 0 &&
                    qaData.page_line_counts.issue_count === 0 ? (
                      <div className="struct-ok-box">
                        <CheckCircle2 size={18} />
                        <span>{t.structDictNoPageIssues}</span>
                      </div>
                    ) : (
                      <>
                        {qaData.numbering.gaps.map((gap, gi) => (
                          <div key={`gap-${gi}`} className="struct-row warn">
                            <div className="struct-row-main">
                              <strong>
                                {t.structDictNumGapLabel}: {gap.from}–{gap.to} ({gap.count})
                              </strong>
                              <span className="muted mono-num">
                                {gap.after_page_id} → {gap.before_page_id}
                              </span>
                            </div>
                            <button
                              type="button"
                              className="mini-link-btn"
                              onClick={() => {
                                onJumpLine(gap.before_page_id, "");
                                onClose();
                              }}
                            >
                              {t.structDictOpenPageBtn}
                            </button>
                          </div>
                        ))}
                        {qaData.numbering.duplicate_numbers.map((dup, di) => (
                          <div key={`dup-${di}`} className="struct-row warn">
                            <div className="struct-row-main">
                              <strong>
                                {t.structDictNumDupLabel}: #{dup.number}
                              </strong>
                              <span className="muted mono-num">
                                {dup.prev_page_id} / {dup.page_id}
                              </span>
                            </div>
                            <button
                              type="button"
                              className="mini-link-btn"
                              onClick={() => {
                                onJumpLine(dup.page_id, "");
                                onClose();
                              }}
                            >
                              {t.structDictOpenPageBtn}
                            </button>
                          </div>
                        ))}
                        {qaData.numbering.reversals.map((rev, ri) => (
                          <div key={`rev-${ri}`} className="struct-row warn">
                            <div className="struct-row-main">
                              <strong>
                                {t.structDictNumRevLabel}: {rev.prev} → {rev.cur}
                              </strong>
                              <span className="muted mono-num">
                                {rev.prev_page_id} → {rev.page_id}
                              </span>
                            </div>
                            <button
                              type="button"
                              className="mini-link-btn"
                              onClick={() => {
                                onJumpLine(rev.page_id, "");
                                onClose();
                              }}
                            >
                              {t.structDictOpenPageBtn}
                            </button>
                          </div>
                        ))}
                        {qaData.page_line_counts.issues.map((pi, idx) => (
                          <div key={`pl-${pi.page_id}-${idx}`} className="struct-row warn">
                            <div className="struct-row-main">
                              <strong>
                                {pi.kind === "empty_page"
                                  ? t.structDictPageEmptyLabel
                                  : `${t.structDictPageLowLabel}: ${pi.line_count} (median ${pi.median})`}
                              </strong>
                              <span className="muted mono-num">{pi.page_id}</span>
                            </div>
                            <button
                              type="button"
                              className="mini-link-btn"
                              onClick={() => {
                                onJumpLine(pi.page_id, "");
                                onClose();
                              }}
                            >
                              {t.structDictOpenPageBtn}
                            </button>
                          </div>
                        ))}
                      </>
                    )}
                  </>
                )}

                {qaSubTab === "all" &&
                  qaData.entries.map((entry) => (
                    <div
                      key={`${entry.page_id}-${entry.line_id}`}
                      className={entry.out_of_order ? "struct-row warn" : "struct-row"}
                    >
                      <div className="struct-row-main">
                        <div className="struct-row-title">
                          <strong className="archival-text">{entry.headword}</strong>
                          {entry.manual_override === "forced" && (
                            <span className="cluster-reason-tag">
                              {t.structEntriesManualBadge}
                            </span>
                          )}
                          <span className="muted mono-num">
                            {entry.page_id} · {entry.method}
                          </span>
                        </div>
                      </div>
                      <div className="struct-dict-actions-col">
                        {entry.manual_override === "forced" ? (
                          <button
                            type="button"
                            className="mini-link-btn"
                            disabled={overrideBusy}
                            onClick={() =>
                              void applyDictionaryOverride("clear", entry.page_id, entry.line_id)
                            }
                          >
                            {t.structEntriesUndoOverrideBtn}
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="mini-link-btn"
                            disabled={overrideBusy}
                            onClick={() =>
                              void applyDictionaryOverride("suppress", entry.page_id, entry.line_id)
                            }
                          >
                            {t.structEntriesMergeBtn}
                          </button>
                        )}
                        <button
                          type="button"
                          className="mini-link-btn"
                          onClick={() => {
                            onJumpLine(entry.page_id, entry.line_id);
                            onClose();
                          }}
                        >
                          {t.accuracyJumpBtn}
                        </button>
                      </div>
                    </div>
                  ))}
              </div>
            </>
          )}
        </div>
      )}

      {tab === "entries" && (
        <div className="struct-panel">
          <div className="struct-toolbar">
            <label className="struct-select-wrap">
              <span>{t.structAlphaLabel}</span>
              <CustomSelect
                size="sm"
                value={alphabet}
                options={alphabetOptions}
                onChange={(val) => void updateDictionarySettings({ alphabet_profile: val })}
                ariaLabel={t.structAlphaLabel}
              />
            </label>
            <label className="struct-select-wrap">
              <span>{t.structDictLayoutLabel}</span>
              <CustomSelect
                size="sm"
                value={layoutMode}
                options={layoutModeOptions}
                onChange={(val) => void updateDictionarySettings({ layout_mode: val })}
                ariaLabel={t.structDictLayoutLabel}
              />
            </label>
            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={excludeApparatus}
                onChange={(e) =>
                  void updateDictionarySettings({ exclude_apparatus: e.target.checked })
                }
              />
              <span>{t.structDictExcludeApparatus}</span>
            </label>
            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={showEntryCrops}
                onChange={(e) => setShowEntryCrops(e.target.checked)}
              />
              <span>{t.structEntriesShowCrops}</span>
            </label>
            <div className="struct-entries-search">
              <Search size={14} />
              <input
                type="search"
                value={entriesQuery}
                placeholder={t.structEntriesSearch}
                onChange={(e) => setEntriesQuery(e.target.value)}
              />
            </div>
            <div className="struct-actions">
              {(overridesData?.force_headwords.length ?? 0) +
                (overridesData?.suppress_headwords.length ?? 0) >
                0 && (
                <button
                  type="button"
                  className="mini-link-btn"
                  disabled={overrideBusy}
                  onClick={() => void applyDictionaryOverride("reset_overrides")}
                >
                  <RotateCcw size={13} />
                  <span>{t.structEntriesResetOverridesBtn}</span>
                </button>
              )}
              <button
                type="button"
                className="tb-btn"
                disabled={dictExportBusy}
                onClick={() => void downloadDictionaryExport("dict-json")}
              >
                <Download size={14} />
                <span>{t.structEntriesExportJson}</span>
              </button>
              <button
                type="button"
                className="tb-btn"
                disabled={dictExportBusy}
                onClick={() => void downloadDictionaryExport("dict-sqlite")}
              >
                <Download size={14} />
                <span>{t.structEntriesExportSqlite}</span>
              </button>
              <button
                type="button"
                className="tb-btn"
                disabled={dictExportBusy}
                onClick={() => void downloadDictionaryExport("tei-lex0")}
              >
                <Download size={14} />
                <span>{t.structEntriesExportTeiLex0}</span>
              </button>
            </div>
          </div>

          {entriesData && (
            <>
              <div className="struct-kpis">
                <span className="struct-kpi">
                  <strong>{entriesData.total_entries}</strong> {t.structHeadwordsLabel}
                </span>
                <span className="struct-kpi">
                  <strong>{entriesData.with_grammar_labels}</strong> {t.structEntriesGrammarKpi}
                </span>
                <span className="struct-kpi ok">
                  <strong>{entriesData.with_multiple_senses}</strong> {t.structEntriesMultiSenseKpi}
                </span>
                <span className="struct-kpi ok">
                  <strong>{entriesData.with_citations}</strong> {t.structEntriesCitationsKpi}
                </span>
                <span className="struct-kpi">
                  <strong>{entriesData.with_cross_refs}</strong> {t.structEntriesCrossRefKpi}
                </span>
                {(entriesData.multi_page_entries ?? 0) > 0 && (
                  <span className="struct-kpi ok">
                    <strong>{entriesData.multi_page_entries}</strong>{" "}
                    {t.structEntriesMultiPageKpi}
                  </span>
                )}
                {(entriesData.catchwords_stripped ?? 0) > 0 && (
                  <span className="struct-kpi">
                    <strong>{entriesData.catchwords_stripped}</strong>{" "}
                    {t.structEntriesCatchwordsKpi}
                  </span>
                )}
                {(entriesData.apparatus_lines_excluded ?? 0) > 0 && (
                  <span className="struct-kpi">
                    <strong>{entriesData.apparatus_lines_excluded}</strong>{" "}
                    {t.structDictApparatusKpi}
                  </span>
                )}
              </div>

              {entriesData.entries.length === 0 ? (
                <div className="struct-ok-box">{t.structEntriesEmpty}</div>
              ) : (
                <div className="struct-list">
                  {entriesData.entries.map((entry) => {
                    const contLines = entry.lines ? entry.lines.slice(1) : [];
                    const splitOpen = expandedSplitEntryId === entry.id;
                    return (
                      <div key={entry.id} className="struct-row struct-dict-card">
                        <div className="struct-row-main">
                          <div className="struct-row-title struct-dict-head">
                            <strong className="archival-text">{entry.headword}</strong>
                            {entry.variants.length > 0 && (
                              <span className="muted archival-text">
                                ({entry.variants.join(", ")})
                              </span>
                            )}
                            {entry.grammar_labels.map((lbl, li) => (
                              <span key={`${entry.id}-g-${li}`} className="cluster-reason-tag">
                                {lbl}
                              </span>
                            ))}
                            {entry.is_cross_ref_only && (
                              <span className="cluster-reason-tag">
                                {t.structEntriesCrossRefTag}
                              </span>
                            )}
                            {entry.manual_override === "forced" && (
                              <span className="cluster-reason-tag">
                                {t.structEntriesManualBadge}
                              </span>
                            )}
                            <span className="muted mono-num">
                              {entry.page_ids && entry.page_ids.length > 1
                                ? `${entry.page_ids[0]} → ${entry.page_ids[entry.page_ids.length - 1]}`
                                : entry.page_id === entry.end_page_id
                                  ? entry.page_id
                                  : `${entry.page_id}–${entry.end_page_id}`}
                            </span>
                          </div>
                          {showEntryCrops && (
                            <img
                              className="struct-dict-crop"
                              loading="lazy"
                              src={apiUrl(
                                `/api/pages/${encodeURIComponent(entry.page_id)}/lines/${encodeURIComponent(entry.line_id)}/crop?pad=4`
                              )}
                              alt=""
                            />
                          )}
                          <div className="struct-dict-senses">
                            {entry.senses.map((sense, si) => (
                              <div key={`${entry.id}-s-${si}`} className="struct-dict-sense">
                                {entry.senses.length > 1 && (
                                  <strong className="mono-num">{sense.index}.</strong>
                                )}{" "}
                                <span className="archival-text">{sense.definition}</span>
                                {sense.citations.length > 0 && (
                                  <span className="struct-dict-cits muted archival-text">
                                    {" "}
                                    [
                                    {sense.citations
                                      .map((c) =>
                                        c.source
                                          ? c.quote
                                            ? `«${c.quote}» (${c.source})`
                                            : c.source
                                          : `«${c.quote}»`
                                      )
                                      .join("; ")}
                                    ]
                                  </span>
                                )}
                              </div>
                            ))}
                            {entry.cross_refs.length > 0 && (
                              <div className="struct-dict-xrs muted archival-text">
                                →{" "}
                                {entry.cross_refs
                                  .map((xr) => `${xr.marker} ${xr.target}`)
                                  .join(" · ")}
                              </div>
                            )}
                          </div>
                          {splitOpen && contLines.length > 0 && (
                            <div className="struct-dict-split-box">
                              <span className="muted">{t.structEntriesSplitHint}</span>
                              {contLines.map((ln) => (
                                <div
                                  key={`${ln.page_id}-${ln.line_id}`}
                                  className="struct-dict-split-row"
                                >
                                  <span className="archival-text">{ln.text}</span>
                                  <button
                                    type="button"
                                    className="mini-link-btn"
                                    disabled={overrideBusy}
                                    onClick={() =>
                                      void applyDictionaryOverride(
                                        "force",
                                        ln.page_id,
                                        ln.line_id
                                      )
                                    }
                                  >
                                    {t.structEntriesSplitHereBtn}
                                  </button>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                        <div className="struct-dict-actions-col">
                          {entry.seq > 1 && (
                            <button
                              type="button"
                              className="mini-link-btn"
                              disabled={overrideBusy}
                              onClick={() =>
                                void applyDictionaryOverride(
                                  "suppress",
                                  entry.page_id,
                                  entry.line_id
                                )
                              }
                            >
                              {t.structEntriesMergeBtn}
                            </button>
                          )}
                          {contLines.length > 0 && (
                            <button
                              type="button"
                              className="mini-link-btn"
                              onClick={() =>
                                setExpandedSplitEntryId(splitOpen ? null : entry.id)
                              }
                            >
                              {t.structEntriesSplitToggle}
                            </button>
                          )}
                          {entry.manual_override === "forced" && (
                            <button
                              type="button"
                              className="mini-link-btn"
                              disabled={overrideBusy}
                              onClick={() =>
                                void applyDictionaryOverride("clear", entry.page_id, entry.line_id)
                              }
                            >
                              {t.structEntriesUndoOverrideBtn}
                            </button>
                          )}
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(entry.page_id, entry.line_id);
                              onClose();
                            }}
                          >
                            {t.accuracyJumpBtn}
                          </button>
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

      {tab === "dehyphen" && (
        <div className="struct-panel">
          {!activePageId ? (
            <p className="muted">{t.accuracyNeedPageHint}</p>
          ) : dehyphData ? (
            <>
              <div className="struct-kpis">
                <span className="struct-kpi">
                  <strong>{dehyphData.total_joins}</strong> {t.structJoinsCount}
                </span>
                {(dehyphData.cross_page_joins?.length ?? 0) > 0 && (
                  <span className="struct-kpi ok">
                    <strong>{dehyphData.cross_page_joins?.length}</strong> {t.structCrossPageJoins}
                  </span>
                )}
                <span className="muted">{t.structOriginalPreservedNote}</span>
              </div>
              {dehyphData.cross_page_joins && dehyphData.cross_page_joins.length > 0 && (
                <div className="struct-crosspage-banner">
                  {dehyphData.cross_page_joins.map((j, idx) => (
                    <span key={`cp-${idx}`} className="cluster-suggestion-chip archival-text">
                      {j.from_page_id ?? "?"} → {j.to_page_id ?? "?"}: {j.left_part}- + {j.right_part} →{" "}
                      <strong>{j.merged_word}</strong>
                    </span>
                  ))}
                </div>
              )}
              {dehyphData.joins.length > 0 && (
                <div className="struct-joins-list">
                  {dehyphData.joins.map((j, idx) => (
                    <div key={`${j.left_line_id}-${idx}`} className="struct-row">
                      <div className="struct-row-main archival-text">
                        {j.left_part}- + {j.right_part} → <strong>{j.merged_word}</strong>
                        {j.kept_hyphen && (
                          <span className="cluster-reason-tag">{t.structKeptHyphen}</span>
                        )}
                        {j.decision_source === "book_lexicon" && (
                          <span className="cluster-reason-tag">{t.structDecisionBookLexicon}</span>
                        )}
                      </div>
                      <button
                        type="button"
                        className="mini-link-btn"
                        onClick={() => {
                          onJumpLine(dehyphData.page_id, j.left_line_id);
                          onClose();
                        }}
                      >
                        {t.accuracyJumpBtn}
                      </button>
                    </div>
                  ))}
                </div>
              )}
              <div className="struct-preview-box archival-text">
                {dehyphData.regions.length === 0 ? (
                  <p className="muted">{t.readingEmpty}</p>
                ) : (
                  dehyphData.regions.map((r) => <p key={r.region_id}>{r.text}</p>)
                )}
              </div>
            </>
          ) : null}
        </div>
      )}

      {tab === "styles" && (
        <div className="struct-panel">
          {!activePageId ? (
            <p className="muted">{t.accuracyNeedPageHint}</p>
          ) : (
            <>
              <div className="struct-toolbar">
                <div className="struct-actions">
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={analyzeVisual}
                      onChange={(e) => setAnalyzeVisual(e.target.checked)}
                    />
                    <span>{t.structVisualCheckbox}</span>
                  </label>
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={useBookGrammar}
                      onChange={(e) => setUseBookGrammar(e.target.checked)}
                    />
                    <span>{t.structBookGrammarCheckbox}</span>
                  </label>
                </div>
                <div className="struct-actions">
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={loading}
                    onClick={() => void runDetectStyles(activePageId, false)}
                  >
                    {t.structAnalyzePageBtn}
                  </button>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={loading || !styleData || styleData.total_suggestions === 0}
                    onClick={() => void runDetectStyles(activePageId, true)}
                  >
                    {t.structApplyStylesBtn}
                  </button>
                </div>
              </div>

              {styleData && (() => {
                const ambiguousList: AmbiguousStyleSuggestion[] = styleData.ambiguous_suggestions ?? [];
                const displayedSuggestions: AmbiguousStyleSuggestion[] = onlyAmbiguous
                  ? ambiguousList
                  : styleData.suggestions;
                const promo = styleData.book_grammar_promoted ?? 0;
                const supp = styleData.book_grammar_suppressed ?? 0;
                return (
                <>
                  <div className="struct-kpis">
                    <span className="struct-kpi">
                      <strong>{styleData.total_suggestions}</strong> {t.structFoundSpans}
                    </span>
                    {styleData.style_engine && (
                      <span className="cluster-reason-tag">
                        {styleData.style_engine === "onnx"
                          ? t.structStyleEngineOnnx
                          : t.structStyleEngineHeuristic}
                      </span>
                    )}
                    {styleData.book_grammar_applied && (
                      <span className="struct-kpi ok">
                        {t.structBookGrammarBadge}
                        {(promo > 0 || supp > 0) && ` (+${promo} / -${supp})`}
                      </span>
                    )}
                    {Object.entries(styleData.by_kind).map(([kind, cnt]) => (
                      <span key={kind} className="cluster-reason-tag">
                        {kind}: {cnt}
                      </span>
                    ))}
                    {ambiguousList.length > 0 && (
                      <button
                        type="button"
                        className={onlyAmbiguous ? "filter-pill active" : "filter-pill"}
                        onClick={() => setOnlyAmbiguous((prev) => !prev)}
                      >
                        {t.structAmbiguousFilter}: {ambiguousList.length}
                      </button>
                    )}
                    {styleData.applied > 0 && (
                      <span className="struct-kpi ok">
                        {t.structAppliedSpans}: {styleData.applied}
                      </span>
                    )}
                  </div>
                  <div className="struct-list">
                    {displayedSuggestions.length === 0 ? (
                      <div className="struct-ok-box">
                        {onlyAmbiguous ? t.structNoAmbiguousSuggestions : t.structNoStyleSuggestions}
                      </div>
                    ) : (
                      displayedSuggestions.map((s, idx) => (
                        <div key={`${s.line_id}-${s.kind}-${idx}`} className="struct-row">
                          <div className="struct-row-main">
                            <span className="cluster-reason-tag">{s.kind}</span>{" "}
                            <span className="archival-text">{s.snippet}</span>{" "}
                            <span className="muted mono-num">({s.method})</span>
                            {s.reason ? (
                              <>
                                {" "}
                                <span className="cluster-reason-tag">
                                  {t.structAmbiguousBadge}: {s.reason}
                                </span>
                              </>
                            ) : null}
                          </div>
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(styleData.page_id, s.line_id);
                              onClose();
                            }}
                          >
                            {t.accuracyJumpBtn}
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                </>
                );
              })()}
            </>
          )}
        </div>
      )}

      {tab === "lexicon" && (
        <div className="struct-panel">
          {bookAdapterData && (
            <section className="struct-card">
              <div className="struct-row-main">
                <div className="struct-row-title">
                  <strong>{t.structBookAdaptTitle}</strong>
                  <span
                    className="scholarly-tip-anchor"
                    tabIndex={0}
                    role="note"
                    aria-label={t.structBookAdaptBestForTip}
                  >
                    <Info size={15} className="scholarly-tip-icon" />
                    <span className="scholarly-tip-bubble" role="tooltip">
                      {t.structBookAdaptBestForTip}
                    </span>
                  </span>
                  <span className="muted mono-num">
                    {t.structBookAdaptVerifiedSummary}{" "}
                    {bookAdapterData.verified_lines} ({bookAdapterData.corrected_lines}{" "}
                    {t.structBookAdaptCorrectedUnit})
                  </span>
                </div>
                <div className="muted">{t.structBookAdaptDesc}</div>

                {bookAdapterData.exists &&
                  bookAdapterData.calibrated &&
                  bookAdapterData.base_cer_pct !== null &&
                  bookAdapterData.adapted_cer_pct !== null && (
                    <div className="struct-kpis">
                      <span
                        className={
                          bookAdapterData.safety_passed ? "struct-kpi ok" : "struct-kpi warn"
                        }
                      >
                        {t.structBookAdaptCerLabel}{" "}
                        <strong>
                          {bookAdapterData.base_cer_pct.toFixed(2)}% →{" "}
                          {bookAdapterData.adapted_cer_pct.toFixed(2)}%
                        </strong>
                      </span>
                    </div>
                  )}

                {bookAdapterData.exists && bookAdapterData.safety_gated_noop && (
                  <div className="muted">{t.structBookAdaptSafetyNoop}</div>
                )}

                {bookAdapterData.exists && bookAdapterData.compatible === false && (
                  <div className="muted">{t.structBookAdaptIncompatible}</div>
                )}

                {bookAdapterData.exists && bookAdapterData.stale_new_verified_lines > 0 && (
                  <div className="muted mono-num">
                    {t.structBookAdaptStaleNotice} +{bookAdapterData.stale_new_verified_lines}
                  </div>
                )}

                {!bookAdapterData.exists && !bookAdapterData.ready_to_train && (
                  <div className="muted">
                    {t.structBookAdaptNeedMore} {bookAdapterData.min_verified_lines}{" "}
                    {t.structBookLmLinesUnit}.
                  </div>
                )}

                {selfAdaptResult && (
                  <div className="struct-ok-box">
                    <CheckCircle2 size={16} />
                    <span>
                      {t.structBookAdaptDoneMsg}
                      {selfAdaptResult.refinement
                        ? ` ${t.structBookAdaptRefinedMsg} ${selfAdaptResult.refinement.lines_refined} (OK: ${selfAdaptResult.refinement.lines_resolved})`
                        : ""}
                    </span>
                  </div>
                )}

                {selfAdaptResult?.optical_skipped_reason && (
                  <div className="muted">{selfAdaptResult.optical_skipped_reason}</div>
                )}

                <div className="struct-toolbar">
                  <div className="struct-actions">
                    <button
                      type="button"
                      className="btn-primary"
                      title={t.structBookAdaptBestForTip}
                      disabled={
                        bookAdaptBusy ||
                        loading ||
                        (!bookAdapterData.ready_to_train && bookAdapterData.verified_lines < 10)
                      }
                      onClick={() => void runSelfAdapt()}
                    >
                      {bookAdaptBusy
                        ? t.structBookAdaptRunning
                        : bookAdapterData.exists
                          ? t.structBookAdaptRebuildBtn
                          : t.structBookAdaptBtn}
                    </button>
                    <label className="struct-row-title">
                      <input
                        type="checkbox"
                        checked={refineFlagged}
                        disabled={bookAdaptBusy || loading}
                        onChange={(e) => setRefineFlagged(e.target.checked)}
                      />
                      <span>{t.structBookAdaptRefineLabel}</span>
                    </label>
                    {bookAdapterData.exists && (
                      <>
                        <label className="struct-row-title">
                          <input
                            type="checkbox"
                            checked={bookAdapterData.enabled}
                            disabled={bookAdaptBusy || loading}
                            onChange={(e) => void runToggleBookAdapter(e.target.checked)}
                          />
                          <span>{t.structBookAdaptEnabledLabel}</span>
                        </label>
                        <button
                          type="button"
                          className="tb-btn"
                          disabled={bookAdaptBusy || loading}
                          onClick={() => void runDeleteBookAdapter()}
                        >
                          {t.structBookAdaptDeleteBtn}
                        </button>
                      </>
                    )}
                  </div>
                </div>
              </div>
            </section>
          )}

          {bookLmData && (
            <section className="struct-card">
              <div className="struct-row-main">
                <div className="struct-row-title">
                  <strong>{t.structBookLmTitle}</strong>
                  <span className="muted mono-num">
                    {bookLmData.exists
                      ? `${t.structBookLmTrainedSummary} ${bookLmData.trained_pages} ${t.structBookLmPagesUnit} · ${bookLmData.trained_lines} ${t.structBookLmLinesUnit}`
                      : `${bookLmData.verified_pages}/${bookLmData.min_verified_pages} ${t.structBookLmPagesUnit}`}
                  </span>
                </div>
                <div className="muted">{t.structBookLmDesc}</div>
                {!bookLmData.exists && !bookLmData.ready_to_train && (
                  <div className="muted">
                    {t.structBookLmNeedMore} {bookLmData.min_verified_pages}{" "}
                    {t.structBookLmNeedMoreTail}
                  </div>
                )}
                <div className="struct-toolbar">
                  <div className="struct-actions">
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={
                        bookLmBusy ||
                        loading ||
                        (!bookLmData.ready_to_train && bookLmData.verified_lines < 10)
                      }
                      onClick={() => void runTrainBookLm(!bookLmData.ready_to_train)}
                    >
                      {bookLmData.exists
                        ? t.structBookLmRebuildBtn
                        : bookLmData.ready_to_train
                          ? t.structBookLmBuildBtn
                          : t.structBookLmForceBtn}
                    </button>
                    {bookLmData.exists && (
                      <>
                        <label className="struct-row-title">
                          <input
                            type="checkbox"
                            checked={bookLmData.enabled}
                            disabled={bookLmBusy || loading}
                            onChange={(e) => void runToggleBookLm(e.target.checked)}
                          />
                          <span>{t.structBookLmEnabledLabel}</span>
                        </label>
                        <button
                          type="button"
                          className="tb-btn"
                          disabled={bookLmBusy || loading}
                          onClick={() => void runDeleteBookLm()}
                        >
                          {t.structBookLmDeleteBtn}
                        </button>
                      </>
                    )}
                  </div>
                </div>
              </div>
            </section>
          )}

          {lexiconData && (
            <>
              <div className="struct-kpis">
                <span className={lexiconData.ready ? "struct-kpi ok" : "struct-kpi warn"}>
                  <strong>
                    {lexiconData.verified_pages}/{lexiconData.min_verified_pages}
                  </strong>{" "}
                  {t.structLexiconVerifiedPages}
                </span>
                <span className="struct-kpi">
                  <strong>{lexiconData.rules_count}</strong> {t.structLexiconRulesCount}
                </span>
                <span className="struct-kpi">
                  <strong>{lexiconData.total_matches}</strong> {t.structLexiconMatchesCount}
                </span>
              </div>

              {!lexiconData.ready && (
                <p className="muted">
                  {t.structLexiconNeedMorePages} {lexiconData.min_verified_pages}{" "}
                  {t.structLexiconNeedMorePagesTail}
                </p>
              )}

              {lexiconApplyResult && (
                <div className="struct-ok-box">
                  <CheckCircle2 size={16} />
                  <span>
                    {t.structLexiconAppliedPrefix} <strong>{lexiconApplyResult.lines_changed}</strong>{" "}
                    ({t.structLexiconAppliedOccurrences} {lexiconApplyResult.occurrences_replaced},{" "}
                    {t.structLexiconSkippedVerified} {lexiconApplyResult.skipped_verified})
                  </span>
                </div>
              )}

              {lexiconData.rules.length === 0 ? (
                <div className="struct-ok-box">{t.structLexiconNoRules}</div>
              ) : (
                <>
                  <div className="struct-toolbar">
                    <div className="struct-actions">
                      <button
                        type="button"
                        className="tb-btn"
                        disabled={loading}
                        onClick={() => {
                          const all: Record<string, boolean> = {};
                          for (const r of lexiconData.rules) {
                            all[`${r.src}->${r.dst}`] = true;
                          }
                          setSelectedRules(all);
                        }}
                      >
                        {t.structLexiconSelectAll}
                      </button>
                      <button
                        type="button"
                        className="tb-btn"
                        disabled={loading}
                        onClick={() => setSelectedRules({})}
                      >
                        {t.structLexiconSelectNone}
                      </button>
                    </div>
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={
                        loading ||
                        !lexiconData.rules.some((r) => selectedRules[`${r.src}->${r.dst}`])
                      }
                      onClick={() => void runApplyLexicon()}
                    >
                      {t.structLexiconApplyBtn}
                    </button>
                  </div>

                  <div className="struct-list">
                    {lexiconData.rules.map((r) => {
                      const key = `${r.src}->${r.dst}`;
                      return (
                        <label key={key} className="struct-row">
                          <div className="struct-row-main">
                            <div className="struct-row-title">
                              <input
                                type="checkbox"
                                checked={Boolean(selectedRules[key])}
                                onChange={(e) =>
                                  setSelectedRules((prev) => ({
                                    ...prev,
                                    [key]: e.target.checked,
                                  }))
                                }
                              />
                              <span className="archival-text">{r.src}</span>
                              <span>→</span>
                              <strong className="archival-text">{r.dst}</strong>
                            </div>
                            <span className="muted mono-num">
                              ×{r.count} · {Math.round(r.precision * 100)}% · {r.unverified_hits}{" "}
                              {t.structLexiconHitsLabel}
                            </span>
                          </div>
                        </label>
                      );
                    })}
                  </div>

                  {lexiconData.matches.length > 0 && (
                    <>
                      <div className="muted">{t.structLexiconPreviewHeading}</div>
                      <div className="struct-list">
                        {lexiconData.matches.map((m) => (
                          <div key={`${m.page_id}-${m.line_id}`} className="struct-row">
                            <div className="struct-row-main">
                              <div className="muted mono-num">{m.page_id}</div>
                              <div className="archival-text">{m.before}</div>
                              <div className="archival-text">
                                → <strong>{m.after}</strong>
                              </div>
                            </div>
                            <button
                              type="button"
                              className="mini-link-btn"
                              onClick={() => {
                                onJumpLine(m.page_id, m.line_id);
                                onClose();
                              }}
                            >
                              {t.accuracyJumpBtn}
                            </button>
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                </>
              )}
            </>
          )}
        </div>
      )}

      {tab === "spreads" && (
        <div className="struct-panel">
          {spreadData && (
            <>
              <div className="struct-toolbar">
                <div className="struct-kpis">
                  <span className={spreadData.detected_count > 0 ? "struct-kpi warn" : "struct-kpi ok"}>
                    <strong>{spreadData.detected_count}</strong> {t.structSpreadsDetected}
                  </span>
                  <span className="muted">{t.structSpreadsBackupNote}</span>
                </div>
                <div className="struct-actions">
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={loading}
                    onClick={() => void loadSpreads()}
                  >
                    <RefreshCw size={13} />
                    <span>{t.structSpreadsRescan}</span>
                  </button>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={
                      loading ||
                      !spreadData.candidates.some((c) => c.is_spread && selectedSpreads[c.page_id])
                    }
                    onClick={() => void runSplitSpreads()}
                  >
                    <Columns2 size={14} />
                    <span>{t.structSpreadsSplitSelected}</span>
                  </button>
                </div>
              </div>

              {spreadApplyResult && (
                <div className="struct-ok-box">
                  <CheckCircle2 size={16} />
                  <span>
                    {t.structSpreadsSplitDone}: <strong>{spreadApplyResult.split_pages.length}</strong>{" "}
                    · {t.structSpreadsPagesCreated}:{" "}
                    <strong>{spreadApplyResult.created_pages.length}</strong>
                  </span>
                </div>
              )}

              {spreadData.candidates.filter((c) => c.is_spread).length === 0 ? (
                <div className="struct-ok-box">
                  <CheckCircle2 size={18} />
                  <span>{t.structSpreadsNone}</span>
                </div>
              ) : (
                <div className="struct-list">
                  {spreadData.candidates
                    .filter((c) => c.is_spread)
                    .map((c) => {
                      const gutterLabel =
                        c.gutter_kind === "spine_shadow"
                          ? t.structSpreadsGutterShadow
                          : t.structSpreadsGutterBright;
                      return (
                        <label key={c.page_id} className="struct-row">
                          <div className="struct-row-main">
                            <div className="struct-row-title">
                              <input
                                type="checkbox"
                                checked={Boolean(selectedSpreads[c.page_id])}
                                disabled={c.has_verified}
                                onChange={(e) =>
                                  setSelectedSpreads((prev) => ({
                                    ...prev,
                                    [c.page_id]: e.target.checked,
                                  }))
                                }
                              />
                              <strong className="mono-num">{c.page_id}</strong>
                              <span className="cluster-reason-tag">{gutterLabel}</span>
                              <span className="muted mono-num">
                                {c.width}×{c.height} px ({Math.round(c.confidence * 100)}%)
                              </span>
                            </div>
                            <div className="struct-spread-meta muted mono-num">
                              L: {c.left_width}px | R: {c.right_width}px (x={c.split_x})
                              {c.has_verified ? ` · ${t.structSpreadsVerifiedSkip}` : ""}
                            </div>
                          </div>
                        </label>
                      );
                    })}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {tab === "geometry" && (
        <div className="struct-panel">
          {!activePageId ? (
            <p className="muted">{t.accuracyNeedPageHint}</p>
          ) : geometryData ? (
            <>
              <div className="struct-kpis">
                <span
                  className={
                    geometryData.severity === "clean" ? "struct-kpi ok" : "struct-kpi warn"
                  }
                >
                  {geometryData.severity === "clean"
                    ? t.structGeoStatusClean
                    : t.structGeoStatusNeedsFix}
                </span>
                {geometryData.rectified && (
                  <span className="struct-kpi ok">{t.structGeoRectifiedBadge}</span>
                )}
                <span className="struct-kpi">
                  <strong className="mono-num">
                    {geometryData.skew_deg > 0 ? "+" : ""}
                    {geometryData.skew_deg.toFixed(2)}°
                  </strong>{" "}
                  {t.structGeoSkewKpi}
                </span>
                <span className={geometryData.needs_dewarp ? "struct-kpi warn" : "struct-kpi"}>
                  <strong className="mono-num">{geometryData.max_curl_px.toFixed(1)} px</strong>{" "}
                  {t.structGeoCurlKpi}
                </span>
                <span
                  className={geometryData.needs_perspective ? "struct-kpi warn" : "struct-kpi"}
                >
                  <strong className="mono-num">
                    {(geometryData.keystone_ratio * 100).toFixed(1)}%
                  </strong>{" "}
                  {t.structGeoPerspectiveKpi}
                </span>
                {geometryData.spine_shadow_drop > 0 && (
                  <span className="struct-kpi">
                    <strong className="mono-num">
                      {geometryData.spine_shadow_drop.toFixed(0)}
                    </strong>{" "}
                    {t.structGeoShadowKpi}
                  </span>
                )}
                {geometryData.bleed_fraction > 0 && (
                  <span className="struct-kpi">
                    <strong className="mono-num">
                      {(geometryData.bleed_fraction * 100).toFixed(1)}%
                    </strong>{" "}
                    {t.structGeoBleedKpi}
                  </span>
                )}
              </div>

              <div className="struct-card">
                <div className="struct-geo-options">
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={geoDeskew}
                      onChange={(e) => setGeoDeskew(e.target.checked)}
                    />
                    <span>{t.structGeoOptDeskew}</span>
                  </label>
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={geoDewarp}
                      onChange={(e) => setGeoDewarp(e.target.checked)}
                    />
                    <span>{t.structGeoOptDewarp}</span>
                  </label>
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={geoPerspective}
                      onChange={(e) => setGeoPerspective(e.target.checked)}
                    />
                    <span>{t.structGeoOptPerspective}</span>
                  </label>
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={geoShadows}
                      onChange={(e) => setGeoShadows(e.target.checked)}
                    />
                    <span>{t.structGeoOptShadows}</span>
                  </label>
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={geoBleed}
                      onChange={(e) => setGeoBleed(e.target.checked)}
                    />
                    <span>{t.structGeoOptBleed}</span>
                  </label>
                </div>

                <div className="struct-actions" style={{ flexWrap: "wrap", marginTop: 6 }}>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={
                      loading ||
                      (!geoDeskew && !geoDewarp && !geoPerspective && !geoShadows && !geoBleed)
                    }
                    onClick={() => void applyPageGeometry(activePageId, "auto")}
                  >
                    <Compass size={14} />
                    <span>{t.structGeoApplyPageBtn}</span>
                  </button>
                  <button
                    type="button"
                    className="tb-btn"
                    title={t.structGeoForcePageTitle}
                    disabled={
                      loading ||
                      (!geoDeskew && !geoDewarp && !geoPerspective && !geoShadows && !geoBleed)
                    }
                    onClick={() => void applyPageGeometry(activePageId, "force")}
                  >
                    <span>{t.structGeoForcePageBtn}</span>
                  </button>
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={loading || geoJob?.status === "running"}
                    onClick={() => setGeoQuadOpen((prev) => !prev)}
                  >
                    <span>{t.structGeoQuadToggleBtn}</span>
                  </button>
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={
                      loading ||
                      geoBookConfirm ||
                      geoJob?.status === "running" ||
                      (!geoDeskew && !geoDewarp && !geoPerspective && !geoShadows && !geoBleed)
                    }
                    onClick={() => setGeoBookConfirm(true)}
                  >
                    <RefreshCw size={14} />
                    <span>{t.structGeoApplyBookBtn}</span>
                  </button>
                  {geometryData.rectified && (
                    <button
                      type="button"
                      className="tb-btn"
                      disabled={loading || geoJob?.status === "running"}
                      onClick={() => void revertPageGeometry(activePageId)}
                    >
                      <RotateCcw size={14} />
                      <span>{t.structGeoRevertBtn}</span>
                    </button>
                  )}
                </div>
              </div>

              {geoQuadOpen && (
                <GeometryQuadEditor
                  pageId={activePageId}
                  imageWidth={geometryData.archival_width ?? geometryData.width}
                  imageHeight={geometryData.archival_height ?? geometryData.height}
                  imageVersion={imageVersion}
                  initialCorners={initialQuadCorners}
                  busy={loading}
                  labels={{
                    hint: t.structGeoQuadHint,
                    applyBtn: t.structGeoQuadApplyBtn,
                    resetBtn: t.structGeoQuadResetBtn,
                    closeBtn: t.structGeoQuadCloseBtn,
                    tl: t.structGeoQuadTL,
                    tr: t.structGeoQuadTR,
                    br: t.structGeoQuadBR,
                    bl: t.structGeoQuadBL,
                  }}
                  onApply={applyManualQuad}
                  onClose={() => setGeoQuadOpen(false)}
                />
              )}

              {geoAutoNoChange && (
                <div className="struct-ok-box">
                  <CheckCircle2 size={16} />
                  <span>{t.structGeoAutoNoChange}</span>
                </div>
              )}

              {geoBookConfirm && (
                <div className="struct-confirm-bar" role="alertdialog">
                  <span>{t.structGeoBookConfirmWarn}</span>
                  <div className="struct-actions">
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={loading}
                      onClick={() => void applyBookGeometry()}
                    >
                      {t.structGeoBookConfirmBtn}
                    </button>
                    <button
                      type="button"
                      className="tb-btn"
                      onClick={() => setGeoBookConfirm(false)}
                    >
                      {t.structGeoBookCancelBtn}
                    </button>
                  </div>
                </div>
              )}

              {geoJob && geoJob.status === "running" && (
                <div className="struct-card struct-geo-progress">
                  <div className="struct-geo-progress-head">
                    <span>
                      {t.structGeoJobRunning}{" "}
                      <strong className="mono-num">
                        {geoJob.done} / {geoJob.total}
                      </strong>
                      {geoJob.current_page_id ? ` · ${geoJob.current_page_id}` : ""} (
                      {geoJob.elapsed_sec.toFixed(1)}s)
                    </span>
                    <button
                      type="button"
                      className="tb-btn"
                      disabled={geoJobCancelling || geoJob.cancel_requested}
                      onClick={() => void cancelBookGeometryJob()}
                    >
                      {geoJobCancelling || geoJob.cancel_requested
                        ? t.structGeoJobCancelling
                        : t.structGeoJobCancelBtn}
                    </button>
                  </div>
                  <div className="struct-geo-progress-track">
                    <div
                      className="struct-geo-progress-fill"
                      style={{
                        width: `${
                          geoJob.total > 0
                            ? Math.min(100, Math.round((geoJob.done / geoJob.total) * 100))
                            : 0
                        }%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {geometryBookResult && (
                <div className="struct-ok-box">
                  <CheckCircle2 size={16} />
                  <span>
                    {geometryBookResult.cancelled ? `${t.structGeoJobCancelled} · ` : ""}
                    {t.structGeoBookSummaryPrefix}{" "}
                    <strong>{geometryBookResult.rectified_count}</strong> /{" "}
                    {geometryBookResult.processed} · {t.structGeoBookSkipped}{" "}
                    <strong>{geometryBookResult.skipped_count}</strong> (
                    {geometryBookResult.elapsed_sec.toFixed(1)}s)
                    {(geometryBookResult.errors?.length ?? 0) > 0 && (
                      <>
                        {" "}
                        · {t.structGeoBookErrors}{" "}
                        <strong>{geometryBookResult.errors?.length}</strong>
                      </>
                    )}
                  </span>
                </div>
              )}
            </>
          ) : null}
        </div>
      )}

      {tab === "medieval" && (
        <div className="struct-panel">
          {!activePageId ? (
            <p className="muted">{t.accuracyNeedPageHint}</p>
          ) : medievalData ? (
            <>
              <div className="struct-toolbar">
                <div className="struct-subpills" role="tablist">
                  <button
                    type="button"
                    className={medievalSubTab === "dropvyaz" ? "filter-pill active" : "filter-pill"}
                    onClick={() => setMedievalSubTab("dropvyaz")}
                  >
                    {t.structMedSubDropVyaz} (
                    {medievalData.drop_capitals.length + medievalData.vyaz_headings.length})
                  </button>
                  <button
                    type="button"
                    className={medievalSubTab === "parallel" ? "filter-pill active" : "filter-pill"}
                    onClick={() => setMedievalSubTab("parallel")}
                  >
                    {t.structMedSubParallel} ({medievalData.summary.columns_count})
                  </button>
                  <button
                    type="button"
                    className={medievalSubTab === "tables" ? "filter-pill active" : "filter-pill"}
                    onClick={() => setMedievalSubTab("tables")}
                  >
                    {t.structMedSubTables} (
                    {medievalData.tables.length + medievalData.implicit_tables.length})
                  </button>
                </div>
                <button
                  type="button"
                  className="tb-btn"
                  disabled={loading}
                  onClick={() => void loadMedievalLayout(activePageId)}
                >
                  <RefreshCw size={14} />
                </button>
              </div>

              {medievalSubTab === "dropvyaz" && (
                <div className="struct-list">
                  <div className="muted">{t.structMedDropCapitalsTitle}</div>
                  {medievalData.drop_capitals.length === 0 ? (
                    <div className="struct-ok-box">{t.structMedNoDropCapitals}</div>
                  ) : (
                    medievalData.drop_capitals.map((dc) => (
                      <div key={dc.id} className="struct-row">
                        <div className="struct-row-main">
                          <div className="struct-row-title" style={{ flexWrap: "wrap" }}>
                            <strong className="archival-text">
                              {dc.recognized_letter || dc.source}
                            </strong>
                            {dc.is_rubric && (
                              <span className="cluster-reason-tag">{t.structMedRubricBadge}</span>
                            )}
                            <span className="muted mono-num">
                              {dc.span_lines} {t.structMedIndentLinesLabel}
                            </span>
                          </div>
                          {dc.host_excerpt && (
                            <div className="muted archival-text">{dc.host_excerpt}</div>
                          )}
                        </div>
                        {dc.host_line_id && (
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(medievalData.page_id, dc.host_line_id!);
                              onClose();
                            }}
                          >
                            {t.structMedJumpBtn}
                          </button>
                        )}
                      </div>
                    ))
                  )}

                  <div className="muted" style={{ marginTop: 6 }}>
                    {t.structMedVyazTitle}
                  </div>
                  {medievalData.vyaz_headings.length === 0 ? (
                    <div className="struct-ok-box">{t.structMedNoVyaz}</div>
                  ) : (
                    medievalData.vyaz_headings.map((vy, vi) => (
                      <div key={`${vy.region_id}-${vy.line_id ?? vi}`} className="struct-row">
                        <div className="struct-row-main">
                          <div className="struct-row-title" style={{ flexWrap: "wrap" }}>
                            <span className="cluster-reason-tag">
                              {t.structMedHeightRatioLabel} {vy.height_ratio}×
                            </span>
                            {vy.is_rubric && (
                              <span className="cluster-reason-tag">{t.structMedRubricBadge}</span>
                            )}
                            <span className="archival-text">{vy.text || vy.region_id}</span>
                          </div>
                        </div>
                        {vy.line_id && (
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(medievalData.page_id, vy.line_id!);
                              onClose();
                            }}
                          >
                            {t.structMedJumpBtn}
                          </button>
                        )}
                      </div>
                    ))
                  )}
                </div>
              )}

              {medievalSubTab === "parallel" && (
                <div className="struct-panel">
                  <div className="struct-toolbar">
                    <div className="struct-kpis">
                      <span
                        className={
                          medievalData.parallel_columns.mode === "parallel"
                            ? "struct-kpi ok"
                            : "struct-kpi"
                        }
                      >
                        {medievalData.parallel_columns.mode === "parallel"
                          ? t.structMedModeParallel
                          : medievalData.parallel_columns.mode === "flowing"
                            ? t.structMedModeFlowing
                            : t.structMedModeSingle}
                      </span>
                      {medievalData.parallel_columns.columns_count >= 2 && (
                        <span className="struct-kpi">
                          <strong className="mono-num">
                            {Math.round(medievalData.parallel_columns.sync_ratio * 100)}%
                          </strong>{" "}
                          {t.structMedSyncRatioLabel}
                        </span>
                      )}
                    </div>
                    {medievalData.parallel_columns.columns_count >= 2 &&
                      medievalData.parallel_columns.aligned_rows.length > 0 && (
                        <button
                          type="button"
                          className="tb-btn"
                          onClick={() =>
                            copyTextWithFeedback(
                              "parallel-md",
                              buildParallelMarkdownClient(medievalData.parallel_columns)
                            )
                          }
                        >
                          <Copy size={14} />
                          <span>
                            {copiedKey === "parallel-md"
                              ? t.structMedCopiedNotice
                              : t.structMedCopyMarkdown}
                          </span>
                        </button>
                      )}
                  </div>

                  {medievalData.parallel_columns.columns_count < 2 ||
                  medievalData.parallel_columns.aligned_rows.length === 0 ? (
                    <div className="struct-ok-box">{t.structMedNoParallel}</div>
                  ) : (
                    <div className="struct-table-wrap">
                      <table className="struct-table-preview struct-parallel-table">
                        <thead>
                          <tr>
                            {medievalData.parallel_columns.column_scripts.map((sc, ci) => (
                              <th key={`pc-h-${ci}`}>
                                {ci + 1} · {sc}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {medievalData.parallel_columns.aligned_rows.map((row) => (
                            <tr key={`pc-r-${row.row_index}`}>
                              {row.columns.map((cell) => (
                                <td key={`pc-c-${row.row_index}-${cell.col_index}`} className="archival-text">
                                  {cell.text}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              {medievalSubTab === "tables" && (
                <div className="struct-list">
                  {medievalData.tables.length === 0 &&
                  medievalData.implicit_tables.length === 0 ? (
                    <div className="struct-ok-box">{t.structMedNoTables}</div>
                  ) : null}

                  {medievalData.tables.map((tbl) => (
                    <div key={tbl.region_id} className="struct-card">
                      <div className="struct-toolbar">
                        <div className="struct-kpis">
                          <span className="struct-kpi ok">
                            <Table2 size={13} />{" "}
                            <strong className="mono-num">
                              {tbl.rows_count}×{tbl.cols_count}
                            </strong>
                          </span>
                          {tbl.visual_grid &&
                            (tbl.visual_grid.v_rules.length > 0 ||
                              tbl.visual_grid.h_rules.length > 0) && (
                              <span className="cluster-reason-tag">
                                {t.structMedVisualGridBadge}
                              </span>
                            )}
                        </div>
                        <div className="struct-actions">
                          <button
                            type="button"
                            className="tb-btn"
                            onClick={() =>
                              copyTextWithFeedback(
                                `tbl-md-${tbl.region_id}`,
                                buildTableMarkdownClient(tbl)
                              )
                            }
                          >
                            <Copy size={13} />
                            <span>
                              {copiedKey === `tbl-md-${tbl.region_id}`
                                ? t.structMedCopiedNotice
                                : t.structMedCopyMarkdown}
                            </span>
                          </button>
                          <button
                            type="button"
                            className="tb-btn"
                            onClick={() =>
                              copyTextWithFeedback(
                                `tbl-csv-${tbl.region_id}`,
                                buildTableCsvClient(tbl)
                              )
                            }
                          >
                            <Copy size={13} />
                            <span>
                              {copiedKey === `tbl-csv-${tbl.region_id}`
                                ? t.structMedCopiedNotice
                                : t.structMedCopyCsv}
                            </span>
                          </button>
                        </div>
                      </div>
                      <div className="struct-table-wrap">
                        <table className="struct-table-preview">
                          <tbody>
                            {tbl.rows.map((row) => (
                              <tr
                                key={`${tbl.region_id}-r-${row.row_index}`}
                                className={row.is_header ? "is-header-row" : undefined}
                              >
                                {row.cells
                                  .filter((c) => !c.covered_by_rowspan)
                                  .map((cell) => (
                                    <td
                                      key={`${tbl.region_id}-c-${row.row_index}-${cell.col}`}
                                      colSpan={cell.colspan > 1 ? cell.colspan : undefined}
                                      rowSpan={cell.rowspan > 1 ? cell.rowspan : undefined}
                                      className="archival-text"
                                    >
                                      {cell.text}
                                    </td>
                                  ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  ))}

                  {medievalData.implicit_tables.length > 0 && (
                    <div className="muted" style={{ marginTop: 6 }}>
                      {t.structMedImplicitTablesTitle}
                    </div>
                  )}
                  {medievalData.implicit_tables.map((cand) => (
                    <div key={cand.candidate_id} className="struct-row">
                      <div className="struct-row-main">
                        <div className="struct-row-title">
                          <span className="cluster-reason-tag mono-num">
                            {cand.rows_count}×{cand.cols_count}
                          </span>
                          <span className="muted mono-num">
                            {cand.line_ids.length} lines · {cand.region_ids.join(", ")}
                          </span>
                        </div>
                        <table className="struct-table-preview struct-cand-preview">
                          <tbody>
                            {cand.preview_table.rows.slice(0, 2).map((row) => (
                              <tr key={`${cand.candidate_id}-pv-${row.row_index}`}>
                                {row.cells
                                  .filter((c) => !c.covered_by_rowspan)
                                  .map((cell) => (
                                    <td
                                      key={`${cand.candidate_id}-pv-${row.row_index}-${cell.col}`}
                                      colSpan={cell.colspan > 1 ? cell.colspan : undefined}
                                      className="archival-text"
                                    >
                                      {cell.text}
                                    </td>
                                  ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={loading}
                        onClick={() => void promoteImplicitTable(activePageId, cand.line_ids)}
                      >
                        {t.structMedPromoteTableBtn}
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : null}
        </div>
      )}

      {tab === "notes" && (
        <div className="struct-panel">
          {!activePageId ? (
            <p className="muted">{t.accuracyNeedPageHint}</p>
          ) : noteLinksData ? (
            <>
              <div className="struct-kpis">
                <span className="struct-kpi ok">
                  <strong>
                    {noteLinksData.stats.footnotes_matched}/{noteLinksData.stats.footnotes_total}
                  </strong>{" "}
                  {t.structNotesFootnotes}
                </span>
                <span className="struct-kpi ok">
                  <strong>
                    {noteLinksData.stats.marginalia_matched}/{noteLinksData.stats.marginalia_total}
                  </strong>{" "}
                  {t.structNotesMarginalia}
                </span>
                {noteLinksData.stats.footnotes_unmatched + noteLinksData.stats.unmatched_callouts > 0 && (
                  <span className="struct-kpi warn">
                    <strong>
                      {noteLinksData.stats.footnotes_unmatched + noteLinksData.stats.unmatched_callouts}
                    </strong>{" "}
                    {t.structNotesWarnings}
                  </span>
                )}
                {bookNotesData && (
                  <span className="muted mono-num">
                    {t.structNotesBookTotal}{" "}
                    {bookNotesData.totals.footnotes_matched}/{bookNotesData.totals.footnotes_total}{" "}
                    · {bookNotesData.totals.marginalia_matched}/{bookNotesData.totals.marginalia_total}
                  </span>
                )}
              </div>

              {noteLinksData.footnotes.length === 0 &&
              noteLinksData.marginalia.length === 0 &&
              noteLinksData.unmatched_callouts.length === 0 ? (
                <div className="struct-ok-box">{t.structNotesEmpty}</div>
              ) : (
                <div className="struct-list">
                  {noteLinksData.footnotes.map((fn, idx) => (
                    <div
                      key={`${fn.footnote_line_id}-${idx}`}
                      className={fn.matched ? "struct-row" : "struct-row warn"}
                    >
                      <div className="struct-row-main">
                        <div className="struct-row-title">
                          <span className="cluster-reason-tag">{fn.marker || "?"}</span>
                          <span className="archival-text">{fn.text}</span>
                        </div>
                        <div className="muted archival-text">
                          {fn.matched ? fn.anchor_excerpt : t.structNotesUnmatchedFn}
                        </div>
                      </div>
                      <div className="struct-actions">
                        {fn.matched && fn.anchor_line_id && (
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(noteLinksData.page_id, fn.anchor_line_id!);
                              onClose();
                            }}
                          >
                            {t.structNotesJumpAnchor}
                          </button>
                        )}
                        <button
                          type="button"
                          className="mini-link-btn"
                          onClick={() => {
                            onJumpLine(noteLinksData.page_id, fn.footnote_line_id);
                            onClose();
                          }}
                        >
                          {t.structNotesJumpNote}
                        </button>
                      </div>
                    </div>
                  ))}

                  {noteLinksData.marginalia.map((mg, idx) => (
                    <div key={`${mg.marginalia_line_id}-${idx}`} className="struct-row">
                      <div className="struct-row-main">
                        <div className="struct-row-title" style={{ flexWrap: "wrap" }}>
                          <span className="cluster-reason-tag">
                            {mg.side === "left" ? t.structNotesSideLeft : t.structNotesSideRight}
                          </span>
                          {mg.note_kind && (
                            <span className="cluster-reason-tag">
                              {mg.note_kind === "biblical_ref"
                                ? t.structNotesKindBiblical
                                : mg.note_kind === "liturgical_rubric"
                                  ? t.structNotesKindRubric
                                  : mg.note_kind === "callout_gloss"
                                    ? t.structNotesKindCallout
                                    : mg.note_kind === "folio_mark"
                                      ? t.structNotesKindFolio
                                      : t.structNotesKindGloss}
                            </span>
                          )}
                          {mg.match_kind && mg.matched && (
                            <span className="cluster-reason-tag">
                              {mg.match_kind === "marker"
                                ? t.structNotesMatchMarker
                                : mg.match_kind === "vertical_column"
                                  ? t.structNotesMatchColumn
                                  : t.structNotesMatchVertical}
                            </span>
                          )}
                          {mg.marker && <span className="cluster-reason-tag">{mg.marker}</span>}
                          <span className="archival-text">{mg.text}</span>
                        </div>
                        {mg.anchor_excerpt && (
                          <div className="muted archival-text">{mg.anchor_excerpt}</div>
                        )}
                      </div>
                      <div className="struct-actions">
                        {mg.matched && mg.anchor_line_id && (
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(noteLinksData.page_id, mg.anchor_line_id!);
                              onClose();
                            }}
                          >
                            {t.structNotesJumpAnchor}
                          </button>
                        )}
                        <button
                          type="button"
                          className="mini-link-btn"
                          onClick={() => {
                            onJumpLine(noteLinksData.page_id, mg.marginalia_line_id);
                            onClose();
                          }}
                        >
                          {t.structNotesJumpNote}
                        </button>
                      </div>
                    </div>
                  ))}

                  {noteLinksData.unmatched_callouts.length > 0 && (
                    <div className="muted">{t.structNotesUnmatchedCalloutTitle}</div>
                  )}
                  {noteLinksData.unmatched_callouts.map((co, idx) => (
                    <div key={`${co.line_id}-${co.offset}-${idx}`} className="struct-row warn">
                      <div className="struct-row-main">
                        <div className="struct-row-title">
                          <AlertTriangle size={14} />
                          <span className="cluster-reason-tag">{co.marker}</span>
                          <span className="archival-text">{co.excerpt}</span>
                        </div>
                      </div>
                      <button
                        type="button"
                        className="mini-link-btn"
                        onClick={() => {
                          onJumpLine(noteLinksData.page_id, co.line_id);
                          onClose();
                        }}
                      >
                        {t.structNotesJumpAnchor}
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : null}
        </div>
      )}

      {tab === "collate" && (
        <div className="struct-panel">
          <div className="struct-toolbar">
            <label className="struct-select-wrap">
              <span>{t.structCollateModeLabel}</span>
              <CustomSelect
                size="sm"
                value={collateMode}
                options={collateModeOptions}
                onChange={setCollateMode}
                ariaLabel={t.structCollateModeLabel}
              />
            </label>
            <div className="struct-actions">
              <button
                type="button"
                className="tb-btn"
                disabled={collateWitnesses.length >= 7}
                onClick={() => {
                  const nextChar = String.fromCharCode(66 + collateWitnesses.length);
                  setCollateWitnesses((prev) => [
                    ...prev,
                    { siglum: nextChar, label: `Witness ${nextChar}`, text: "" },
                  ]);
                }}
              >
                <Plus size={14} />
                <span>{t.structCollateAddWitBtn}</span>
              </button>
              <button
                type="button"
                className="tb-btn primary"
                disabled={loading}
                onClick={() => void runCollation()}
              >
                <GitCompareArrows size={14} />
                <span>{t.structCollateRunBtn}</span>
              </button>
            </div>
          </div>

          <div className="struct-list">
            {collateWitnesses.map((w, idx) => (
              <div key={idx} className="struct-row" style={{ flexDirection: "column", alignItems: "stretch", gap: 8 }}>
                <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                  <input
                    type="text"
                    value={w.siglum}
                    placeholder={t.structCollateSiglumPlaceholder}
                    style={{ width: 90 }}
                    onChange={(e) => {
                      const v = e.target.value;
                      setCollateWitnesses((prev) =>
                        prev.map((item, i) => (i === idx ? { ...item, siglum: v } : item))
                      );
                    }}
                  />
                  <input
                    type="text"
                    value={w.label}
                    placeholder={t.structCollateLabelPlaceholder}
                    style={{ flex: 1, minWidth: 160 }}
                    onChange={(e) => {
                      const v = e.target.value;
                      setCollateWitnesses((prev) =>
                        prev.map((item, i) => (i === idx ? { ...item, label: v } : item))
                      );
                    }}
                  />
                  <label className="tb-btn" style={{ cursor: "pointer" }}>
                    <Upload size={14} />
                    <span>{t.structCollateLoadFileBtn}</span>
                    <input
                      type="file"
                      accept=".txt,.xml"
                      style={{ display: "none" }}
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) void handleLoadWitnessFile(idx, f);
                        e.target.value = "";
                      }}
                    />
                  </label>
                  {collateWitnesses.length > 1 && (
                    <button
                      type="button"
                      className="tb-btn"
                      aria-label={t.structCollateRemoveBtn}
                      onClick={() =>
                        setCollateWitnesses((prev) => prev.filter((_, i) => i !== idx))
                      }
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>
                <textarea
                  rows={3}
                  value={w.text}
                  placeholder={t.structCollateTextPlaceholder}
                  style={{ width: "100%", fontFamily: "inherit" }}
                  onChange={(e) => {
                    const v = e.target.value;
                    setCollateWitnesses((prev) =>
                      prev.map((item, i) => (i === idx ? { ...item, text: v } : item))
                    );
                  }}
                />
              </div>
            ))}
          </div>

          {collateData && (
            <>
              <div className="struct-toolbar">
                <div className="struct-kpis">
                  <span className="struct-kpi ok">
                    <strong>{collateData.agreement_pct}%</strong> {t.structCollateAgreementKpi}
                  </span>
                  <span className={collateData.variant_count > 0 ? "struct-kpi warn" : "struct-kpi"}>
                    <strong>{collateData.variant_count}</strong> {t.structCollateVariantsKpi}
                  </span>
                  <span className="struct-kpi">
                    <strong>{collateData.omission_count}</strong> {t.structCollateOmissionsKpi}
                  </span>
                  <span className="struct-kpi">
                    <strong>{collateData.addition_count}</strong> {t.structCollateAdditionsKpi}
                  </span>
                  <span className={collateData.lacuna_count > 0 ? "struct-kpi warn" : "struct-kpi"}>
                    <strong>{collateData.lacuna_count}</strong> {t.structCollateLacunaeKpi}
                  </span>
                </div>
                <div className="struct-actions">
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={collateExportBusy}
                    onClick={() => void downloadCollationExport("tei")}
                  >
                    <Download size={14} />
                    <span>{t.structCollateExportTei}</span>
                  </button>
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={collateExportBusy}
                    onClick={() => void downloadCollationExport("html")}
                  >
                    <Download size={14} />
                    <span>{t.structCollateExportHtml}</span>
                  </button>
                </div>
              </div>

              {collateData.fill_suggestions.length > 0 && (
                <div className="struct-list">
                  <div className="muted">{t.structCollateRepairsTitle}</div>
                  {collateData.fill_suggestions.map((s, si) => (
                    <div key={`${s.segment_index}-${si}`} className="struct-row warn">
                      <div className="struct-row-main">
                        <div className="struct-row-title">
                          <span className="cluster-reason-tag">{s.reason}</span>
                          <span className="archival-text">
                            {s.base_reading || "∅"} → <strong>{s.suggested_reading}</strong>
                          </span>
                          <span className="muted mono-num">
                            [{s.supporting_witnesses.join(", ")}]
                          </span>
                        </div>
                      </div>
                      {s.page_id && s.line_id && (
                        <button
                          type="button"
                          className="mini-link-btn"
                          onClick={() => {
                            onJumpLine(s.page_id!, s.line_id!);
                            onClose();
                          }}
                        >
                          {t.accuracyJumpBtn}
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}

              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={collateShowAll}
                  onChange={(e) => setCollateShowAll(e.target.checked)}
                />
                <span>{t.structCollateShowAllSegs}</span>
              </label>

              {collateData.segments.filter((s) => collateShowAll || s.kind !== "invariant").length === 0 ? (
                <div className="struct-ok-box">
                  <CheckCircle2 size={18} />
                  <span>{t.structCollateNoDiffs}</span>
                </div>
              ) : (
                <div className="struct-list">
                  {collateData.segments
                    .filter((s) => collateShowAll || s.kind !== "invariant")
                    .slice(0, 200)
                    .map((seg) => (
                      <div
                        key={seg.index}
                        className={seg.kind === "invariant" ? "struct-row" : "struct-row warn"}
                      >
                        <div className="struct-row-main">
                          <div className="struct-row-title" style={{ flexWrap: "wrap" }}>
                            <span className="mono-num">#{seg.index + 1}</span>
                            <span className="cluster-reason-tag">{seg.kind}</span>
                            {collateData.witnesses.map((w) => (
                              <span key={w.siglum} className="archival-text">
                                <strong>{w.siglum}:</strong> {seg.readings[w.siglum] || "∅"}
                              </span>
                            ))}
                          </div>
                        </div>
                        {seg.base_ref?.page_id && seg.base_ref?.line_id && (
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(seg.base_ref!.page_id!, seg.base_ref!.line_id!);
                              onClose();
                            }}
                          >
                            {t.accuracyJumpBtn}
                          </button>
                        )}
                      </div>
                    ))}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {tab === "missed" && (
        <MissedTextPanel
          t={t}
          lang={lang}
          activePageId={activePageId}
          imageVersion={imageVersion}
          selectedModel={selectedModel}
          computeDevice={computeDevice}
          powerMode={powerMode}
          onJumpLine={onJumpLine}
          onRefreshPage={onRefreshPage}
          onClose={onClose}
        />
      )}

        </div>
      </div>

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
      </div>
    </ModalFrame>
  );
}
