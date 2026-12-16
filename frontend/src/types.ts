export type Point = [number, number];
export type LineStatus = "ok" | "low_conf" | "disagree" | "verified";
export type PageStatus = "new" | "segmented" | "ocr" | "verified";
export type LayoutBackend = "auto" | "onnx-layout" | "eynollah" | "projection" | "blla";
export type ComputeDevice = "auto" | "cuda" | "mps" | "cpu";
export type ScriptProfile =
  | "cu-synodal"
  | "cu-prenikon"
  | "cu-early-print"
  | "pre-1918"
  | "belarusian-hist"
  | "polytonic"
  | "en-liturgical";
export type FlaggedSortMode = "order" | "worst";
export type WorkspaceMode = "studio" | "reading";
export type CanvasTool = "select" | "edit" | "draw";
export type ThemeMode = "light" | "dark" | "slovesitsa";
export type LangCode = "ru" | "en";
export type FontPreset = "auto" | "academic" | "slavonic" | "sans" | "mono";
export type PowerMode = "quiet" | "normal" | "max";
export type RecognitionMode = "fast" | "quality";
export type RestoreScanMode = "off" | "auto" | "restore" | "neural";
export type RubricPreprocessMode = "auto" | "off" | "cinnabar";
export type ScanEnhanceMode = "auto" | "light" | "deep" | "off";
export type ScanScope = "current" | "selected" | "all";
export type SearchMode = "both" | "diplomatic" | "modern";
export type CanvasImageView = "auto" | "original" | "enhanced";
export type ScanQualityIssue = "dark" | "uneven_light" | "bleedthrough";

export interface PageScanStatus {
  page_id: string;
  enhanced: boolean;
  mode: "light" | "deep" | null;
  used_neural: boolean;
  updated_at: string | null;
  bg_luma_before?: number | null;
  bg_luma_after?: number | null;
  issues: ScanQualityIssue[];
  recommended_mode: "none" | "light" | "deep";
  has_cinnabar: boolean;
  bg_p90?: number | null;
  uneven_span?: number | null;
  bleed_fraction?: number | null;
}
export type RegionType =
  | "paragraph"
  | "heading"
  | "header"
  | "page-number"
  | "marginalia"
  | "footnote"
  | "drop-capital"
  | "ornament"
  | "table"
  | "separator";

export type SpanKind = "rubric" | "bold" | "italic" | "cs" | "spaced" | "greek" | "latin" | "superscript";

export interface ColorSpan {
  offset: number;
  length: number;
  color: string;
  kind: SpanKind;
}

export interface Hypothesis {
  source: "active" | "optical" | "optical_alt" | "vlm" | "manual";
  text: string;
  conf: number | null;
  model_id: string | null;
}

export type LexicalEditSource = "lexicon" | "doc_prior" | "lm";

export interface LexicalEdit {
  offset: number;
  length: number;
  original: string;
  replacement: string;
  source: LexicalEditSource;
  visual_delta?: number;
  score_gain?: number;
}

export type ReviewSpanSeverity = "letter" | "minor";
export type ReviewStrictness = "strict" | "standard" | "fast";

export interface ReviewSpan {
  offset: number;
  length: number;
  severity: ReviewSpanSeverity;
  risk: number;
  stratum: "A" | "B";
  candidates?: string[];
}

export interface TextLine {
  id: string;
  reading_order: number;
  baseline: Point[];
  polygon: Point[];
  raw_polygon: Point[] | null;
  text: string;
  conf: number | null;
  status: LineStatus;
  hypotheses: Hypothesis[];
  styles: ColorSpan[];
  lexical_edits?: LexicalEdit[];
  review_spans?: ReviewSpan[];
  char_positions?: number[] | null;
}

export interface TextRegion {
  id: string;
  reading_order: number;
  region_type: string;
  polygon: Point[];
  lines: TextLine[];
}

export interface Page {
  id: string;
  index: number;
  image_filename: string;
  width: number;
  height: number;
  regions: TextRegion[];
  status: PageStatus;
}

export interface PageSummary {
  id: string;
  page_index: number;
  image_filename: string;
  width: number;
  height: number;
  status: PageStatus;
  line_count: number;
  flagged_count: number;
  verified_count: number;
  enhanced_mode?: "light" | "deep" | null;
}

export interface ProjectStats {
  pages: number;
  lines: number;
  flagged: number;
  verified: number;
  disagree: number;
  low_conf: number;
}

export interface ProjectManifest {
  version: string;
  name: string;
  script_profile: string;
  raise_top_px: number;
  auto_raise_top?: boolean;
  eynollah_models_dir?: string | null;
  pages: string[];
}

export interface ProjectInfo {
  manifest: ProjectManifest;
  stats: ProjectStats;
  root: string;
}

export interface SearchMatchedSpan {
  start: number;
  end: number;
  word: string;
}

export interface SearchHit {
  page_id: string;
  line_id: string;
  page_index: number;
  reading_order: number;
  text: string;
  conf: number | null;
  status: LineStatus;
  match_layer?: "diplomatic" | "modern" | "both";
  matched_spans?: SearchMatchedSpan[];
}

export interface RegistryFileSpec {
  filename: string;
  mirrors: string[];
  sha256?: string;
  size_bytes?: number | null;
}

export interface RegistryMetrics {
  cer_label?: string | null;
  cer_label_ru?: string | null;
  speed_label?: string | null;
  speed_label_ru?: string | null;
}

export interface RegistryModelEntry {
  id: string;
  title: string;
  title_ru?: string | null;
  tagline?: string | null;
  tagline_ru?: string | null;
  description?: string | null;
  description_ru?: string | null;
  script_profile: string;
  format: string;
  status?: "available" | "coming_soon";
  recommended?: boolean;
  raise_top_px: number;
  size_mb?: number | null;
  license?: string | null;
  source_url?: string | null;
  source_repo?: string | null;
  local_filename?: string | null;
  files?: RegistryFileSpec[];
  metrics?: RegistryMetrics | null;
  notes?: string | null;
  notes_ru?: string | null;
  version?: string | null;
  legacy_filenames?: string[];
  installed_version?: string | null;
  update_available?: boolean;
  installed?: boolean;
  installed_path?: string | null;
  installed_scope?: "shared" | "project" | null;
  downloadable?: boolean;
}

export interface ModelInstallJob {
  job_id: string;
  model_id: string;
  scope: "shared" | "project";
  status: "queued" | "downloading" | "verifying" | "installed" | "error";
  progress: number;
  bytes_downloaded: number;
  bytes_total: number;
  current_file: string | null;
  files_completed: number;
  files_total: number;
  active_mirror: string | null;
  installed_path: string | null;
  saved_files: string[];
  error: string | null;
}

export interface ExportPluginInfo {
  id: string;
  label: string;
  label_ru: string;
  description: string;
  description_ru: string;
  ext: string;
  default_filename: string;
  media_type: string;
}

export interface LayoutModelInfo {
  id: string;
  name: string;
  path: string;
  source: string;
  is_default: boolean;
}

export interface HardwareProfile {
  platform: string;
  system: string;
  machine: string;
  cpu_count: number;
  onnxruntime_available: boolean;
  onnxruntime_version: string | null;
  available_providers: string[];
  selected_providers: string[];
  accelerator: string;
  int8_supported: boolean;
  recommended_batch_size: number;
  recommended_power_mode: PowerMode;
  torch_available?: boolean;
  torch_cuda_available?: boolean;
  torch_mps_available?: boolean;
  torch_device?: string;
  torch_device_name?: string | null;
  kraken_default_device?: string;
  configured_device?: string;
}

export interface RuntimeInfo {
  backend?: string;
  model_id?: string | null;
  model_file?: string | null;
  precision?: string | null;
  requested_device?: string;
  device?: string;
  providers?: string[];
  coreml_enabled?: boolean;
  is_12in1?: boolean;
  student_providers?: string[];
  skeptic_providers?: string[];
}

export interface ProcessingLogEntry {
  id: string;
  timestamp: string;
  operation: string;
  page_id: string | null;
  page_ids: string[];
  engine: string;
  model_id: string | null;
  model_file: string | null;
  device: string;
  providers: string[];
  elapsed_sec: number;
  lines_processed: number;
  details: Record<string, unknown>;
}

export interface ProcessingLogSummary {
  total_entries: number;
  by_operation: Record<string, number>;
  devices_used: string[];
  models_used: string[];
  total_elapsed_sec: number;
  last_entry: ProcessingLogEntry | null;
}

export interface ProcessingLogResponse {
  entries: ProcessingLogEntry[];
  summary: ProcessingLogSummary;
}

export interface EnginesInfo {
  layout: {
    "onnx-layout"?: boolean;
    eynollah?: boolean;
    projection: boolean;
    blla: boolean;
  };
  layout_models?: LayoutModelInfo[];
  eynollah_models_dir?: string | null;
  eynollah_models_source?: "project" | "env" | "default";
  eynollah_models_valid?: boolean | null;
  optical: {
    onnxruntime: boolean;
    onnx_providers: string[];
    kraken: boolean;
    kraken_onnx_export?: boolean;
  };
  hardware?: HardwareProfile;
  registry: {
    version?: string;
    models: RegistryModelEntry[];
  };
  local_models: string[];
  restore_model_available?: boolean;
  style_model_available?: boolean;
  export_plugins?: ExportPluginInfo[];
}

export interface SegmentResponse {
  page: Page;
  engine: string;
  stats: ProjectStats;
  runtime?: RuntimeInfo | null;
}

export interface ArbitrationReport {
  total: number;
  agreed: number;
  disagreed: number;
  auto_verified: number;
  skipped_verified: number;
  primary_model: string | null;
  secondary_model: string | null;
}

export interface ScriptRoutingReport {
  enabled: boolean;
  total_lines: number;
  skipped_verified?: number;
  routed_by_script: Record<string, number>;
  models_used: Record<string, string>;
}

export interface RecognizeResponse {
  page: Page;
  engine: string;
  stats: ProjectStats;
  arbitration?: ArbitrationReport | null;
  routing?: ScriptRoutingReport | null;
  styles_applied?: number;
  style_engine?: string | null;
  runtime?: RuntimeInfo | null;
}

export interface BatchResponse {
  processed: number;
  skipped: number;
  total_lines: number;
  engine: string;
  stats: ProjectStats;
  arbitration?: ArbitrationReport | null;
  routing?: ScriptRoutingReport | null;
}

export type BatchScope = "all" | "unverified" | "selected" | "range";
export type BatchSteps = "segment_and_ocr" | "segment_only" | "ocr_only";

export interface TwoPassSummary {
  pass1_pages: number;
  pass1_lines: number;
  book_vocab_terms: number;
  pass2_pages_touched: number;
  pass2_lines_refined: number;
  lines_resolved: number;
  still_flagged: number;
  elapsed_s: number;
}

export interface BatchProcessResult {
  scope: BatchScope;
  steps: BatchSteps;
  processed: number;
  processed_pages: string[];
  skipped_verified: string[];
  skipped_empty: string[];
  total_lines: number;
  styles_updated_lines: number;
  style_engine: string | null;
  engine: string;
  elapsed_sec: number;
  stats: ProjectStats;
  routing?: ScriptRoutingReport | null;
  two_pass?: TwoPassSummary | null;
}

export interface BatchJobFailedPage {
  page_id: string;
  error: string;
}

export type BatchJobStage =
  | "preparing"
  | "segment"
  | "ocr"
  | "pass1"
  | "pass2"
  | "styles"
  | "done";

export interface BatchJobState {
  job_id: string;
  status: "running" | "completed" | "cancelled" | "failed";
  stage: BatchJobStage;
  scope: BatchScope;
  steps: BatchSteps;
  total: number;
  done: number;
  processed: number;
  failed_count: number;
  failed_pages: BatchJobFailedPage[];
  processed_pages: string[];
  skipped_verified: string[];
  skipped_empty: string[];
  current_page_id: string | null;
  total_lines: number;
  styles_updated_lines: number;
  style_engine: string | null;
  engine: string;
  cancel_requested: boolean;
  resumed_from_job_id: string | null;
  started_at: number;
  updated_at: number;
  elapsed_sec: number;
  eta_sec: number | null;
  pages_per_min: number | null;
  two_pass: TwoPassSummary | null;
  routing: ScriptRoutingReport | null;
  stats: ProjectStats | null;
  error: string | null;
}

export interface BatchResumableSummary {
  job_id: string;
  status: string;
  scope: BatchScope;
  steps: BatchSteps;
  total: number;
  completed: number;
  skipped_empty: number;
  remaining: number;
  failed_count: number;
  failed_pages: BatchJobFailedPage[];
  updated_at: number;
  params: Record<string, unknown>;
}

export interface VerifyReport {
  total: number;
  routed: number;
  skipped_verified: number;
  skipped_ok: number;
  disagree: number;
  agreed: number;
}

export interface VerifyResponse {
  page: Page;
  report: VerifyReport;
  stats: ProjectStats;
}

export interface VerifyHardSpansResponse {
  total_words: number;
  candidates_found: number;
  routed: number;
  sheets_sent: number;
  confirmed: number;
  replaced: number;
  suggested: number;
  unresolved: number;
  pages_updated: number;
  updated_page_ids: string[];
  stats: ProjectStats;
}

export interface AlphabetCharCount {
  char: string;
  count: number;
  codepoint: string;
}

export interface AlphabetMissingChar {
  char: string;
  codepoint: string;
}

export interface AlphabetCoverage {
  unique_chars: number;
  ready_chars: number;
  min_recommended: number;
  rare_chars: AlphabetCharCount[];
  rare_chars_truncated: number;
  missing_profile_chars: AlphabetMissingChar[];
}

export interface TrainPreview {
  eligible_pages: number;
  eligible_lines: number;
  train_pages: string[];
  val_pages: string[];
  train_lines: number;
  val_lines: number;
  only_verified: boolean;
  val_ratio: number;
  warning: string | null;
  alphabet_coverage?: AlphabetCoverage;
}

export type QaIssueKind =
  | "latin_homoglyph"
  | "dangling_combining"
  | "empty_line"
  | "stub_line"
  | "unsegmented_page";

export interface QaIssue {
  kind: QaIssueKind;
  severity: "error" | "warning" | "info";
  page_id: string;
  line_id: string | null;
  reading_order: number | null;
  detail: string;
  text: string;
}

export interface QaReport {
  summary: {
    pages_scanned: number;
    lines_scanned: number;
    total: number;
    by_kind: Record<QaIssueKind, number>;
  };
  issues: QaIssue[];
  truncated: number;
}

export type WordClusterFilter = "disputed" | "typos" | "suspect" | "variants" | "low_conf" | "rare" | "all";

export interface DisputedCardOccurrence {
  page_id: string;
  page_index: number;
  line_id: string;
  text: string;
  conf: number | null;
  status: LineStatus;
  start: number;
  end: number;
  crop_box: number[] | null;
  crop_url: string;
}

export interface DisputedCardItem {
  cluster_id: string;
  word: string;
  suggested: string | null;
  occurrences_count: number;
  flagged_count: number;
  verified_count: number;
  shown_occurrences: number;
  occurrences: DisputedCardOccurrence[];
}

export interface DisputedCardsResponse {
  total_cards: number;
  shown_cards: number;
  omitted_cards: number;
  omitted_occurrences: number;
  cards: DisputedCardItem[];
}

export interface DisputedCardApplyResponse {
  target_word: string;
  replacement: string;
  updated_lines: number;
  verified_lines: number;
  pages_touched?: number;
  skipped_lines?: number;
  skipped_verified?: number;
  stats: ProjectStats;
}

export interface DomainProfilePaletteChar {
  char: string;
  label?: string;
}

export interface DomainProfilePaletteGroup {
  group: string;
  chars: DomainProfilePaletteChar[];
}

export interface DomainProfileResponse {
  id: string;
  name: string;
  strip_final_hard_sign?: boolean;
  palette?: DomainProfilePaletteGroup[];
}

export interface OrthographyIssue {
  page_id: string;
  page_index: number;
  line_id: string;
  line_status: LineStatus;
  line_text: string;
  offset: number;
  length: number;
  word: string;
  rule: string;
  severity: "error" | "warning" | "info";
  message: string;
  suggestion: string | null;
}

export interface OrthographyLintResponse {
  profile_id: string;
  profile_name: string;
  total_issues: number;
  shown_issues: number;
  omitted_issues: number;
  by_rule: Record<string, number>;
  issues: OrthographyIssue[];
}

export type QualityZone = "green" | "yellow" | "red" | "unprocessed";

export interface QualityPassportPage {
  page_id: string;
  page_index: number;
  zone: QualityZone;
  line_count: number;
  flagged_count: number;
  disagree_count: number;
  low_conf_count: number;
  verified_count: number;
  mean_conf: number | null;
  flagged_ratio: number;
  estimated_accuracy_pct: number;
}

export interface QualityPassportWorstLine {
  page_id: string;
  page_index: number;
  line_id: string;
  status: LineStatus;
  conf: number | null;
  text: string;
  zone: QualityZone;
}

export interface QualityPassportResponse {
  project: string;
  script_profile: string;
  total_pages: number;
  green_pages: number;
  yellow_pages: number;
  red_pages: number;
  unprocessed_pages: number;
  total_lines: number;
  flagged_lines: number;
  disagree_lines: number;
  verified_lines: number;
  estimated_accuracy_pct: number;
  pages: QualityPassportPage[];
  worst_lines: QualityPassportWorstLine[];
  total_flagged_lines: number;
  omitted_worst_lines: number;
}

export interface CorrectionsDatasetDryRun {
  ok: boolean;
  dry_run: boolean;
  manifest: {
    exported_samples: number;
    scanned_verified_lines: number;
    skipped_unchanged_lines: number;
  };
}

export type WordClusterReason =
  | "mixed_script"
  | "broken_diacritic"
  | "variant_conflict"
  | "low_conf"
  | "rare";

export interface WordClusterOccurrence {
  page_id: string;
  page_index: number;
  line_id: string;
  text: string;
  conf: number | null;
  status: LineStatus;
  start: number;
  end: number;
}

export interface WordClusterItem {
  word: string;
  skeleton: string;
  count: number;
  unverified_count: number;
  verified_count: number;
  min_conf: number | null;
  avg_conf: number | null;
  reasons: WordClusterReason[];
  suspect_score: number;
  suggested_fix: string | null;
  suggested_count?: number | null;
  suggested_verified_count?: number | null;
  suggestion_distance?: number | null;
  suggestion_kind?: "diacritic_ortho" | "ocr_confusion" | "edit_1" | "edit_2" | null;
  suggestion_confidence?: number | null;
  total_occurrences: number;
  occurrences: WordClusterOccurrence[];
}

export interface WordClustersResponse {
  total_tokens: number;
  unique_words: number;
  suspect_words: number;
  typo_words: number;
  variant_words: number;
  low_conf_words: number;
  rare_words: number;
  total_matched: number;
  returned: number;
  offset: number;
  limit: number;
  clusters: WordClusterItem[];
}

export interface WordClusterApplyResponse {
  word: string;
  replacement: string;
  pages_changed: number;
  lines_changed: number;
  occurrences_replaced: number;
  skipped_verified: number;
  stats: ProjectStats;
}

export interface WordClusterBatchApplyResponse {
  fixes_applied: number;
  pages_changed: number;
  lines_changed: number;
  occurrences_replaced: number;
  skipped_verified: number;
  stats: ProjectStats;
}

export interface WordClusterConfirmResponse {
  word: string;
  pages_changed: number;
  lines_changed: number;
  spans_cleared: number;
  stats: ProjectStats;
}

export interface QuickReviewOccurrence {
  word: string;
  candidates: string[];
  page_id: string;
  page_index: number;
  line_id: string;
  text: string;
  start: number;
  end: number;
  conf: number | null;
  status: LineStatus;
  severity: ReviewSpanSeverity;
  risk: number;
  est_err_chars: number;
  span_index: number | null;
  crop_box: number[] | null;
  word_crop_url: string;
}

export interface QuickReviewItem {
  item_id: string;
  word: string;
  candidates: string[];
  severity: ReviewSpanSeverity;
  max_risk: number;
  total_risk: number;
  est_err_chars: number;
  occurrences_count: number;
  book_count: number;
  in_target_budget: boolean;
  occurrences: QuickReviewOccurrence[];
}

export interface QuickReviewQueueResponse {
  target_cer_pct: number;
  total_words: number;
  total_chars: number;
  total_risky_occurrences: number;
  risky_share_pct: number;
  budget_items: number;
  budget_occurrences: number;
  budget_share_pct: number;
  estimated_cer_before_pct: number;
  estimated_cer_after_pct: number;
  target_achievable: boolean;
  total_items: number;
  shown_items: number;
  omitted_items: number;
  items: QuickReviewItem[];
}

export interface QuickReviewResolveResponse {
  action: "replace" | "keep";
  word: string;
  replacement: string | null;
  pages_changed: number;
  lines_changed: number;
  spans_resolved: number;
  stats: ProjectStats;
}

export type BuiltinExportFormat =
  | "pdf"
  | "reprint-pdf"
  | "alto"
  | "tei"
  | "tei-lex0"
  | "dict-json"
  | "dict-sqlite"
  | "docx"
  | "epub3"
  | "markdown"
  | "dual-layer"
  | "pagexml"
  | "html-reader"
  | "train-bundle";

export type ExportFormat = BuiltinExportFormat | (string & {});

export type PagePreviewFormat =
  | "reprint-pdf"
  | "pdf"
  | "html-reader"
  | "docx"
  | "markdown"
  | "tei-lex0"
  | "tei"
  | "alto"
  | "pagexml";

export interface PagePreviewEntryLine {
  line_id: string;
  text: string;
  styles: ColorSpan[];
  region_type?: string;
}

export interface PagePreviewLexEntry {
  id: string;
  headword: string;
  headword_line_id: string;
  rest_first_line: string;
  rest_first_styles: ColorSpan[];
  lines: PagePreviewEntryLine[];
  joined_text?: string;
  joined_styles?: ColorSpan[];
}

export interface PagePreviewResponse {
  page_id: string;
  format: PagePreviewFormat;
  filename: string;
  media_type: string;
  dehyphenate: boolean;
  content: string;
  entries?: PagePreviewLexEntry[];
  front_lines?: PagePreviewEntryLine[];
  headers?: Array<{ region_type: string; text: string; line_id: string }>;
  meta?: Record<string, number | string>;
}

export type ReprintPaper = "white" | "warm";

export interface ReplacePreviewItem {
  page_id: string;
  line_id: string;
  status: LineStatus;
  before: string;
  after: string;
}

export interface ReplaceResponse {
  dry_run: boolean;
  matched_lines: number;
  total_replacements: number;
  pages_affected: number;
  skipped_verified: number;
  previews: ReplacePreviewItem[];
  truncated_previews: number;
  stats: ProjectStats;
}

export interface CerDiffSegment {
  text: string;
  changed: boolean;
}

export interface CerConfusionItem {
  ref: string;
  hyp: string;
  count: number;
  diacritic_only: boolean;
}

export interface CerPageBreakdown {
  page_id: string;
  lines: number;
  cer_full_pct: number;
  cer_letters_pct: number;
  exact_count: number;
  exact_pct: number;
}

export interface CerLineResult {
  page_id: string;
  line_id: string;
  reading_order: number;
  ref: string;
  hyp: string;
  cer_full_pct: number;
  cer_letters_pct: number;
  edits_full: number;
  exact: boolean;
  ref_diff: CerDiffSegment[];
  hyp_diff: CerDiffSegment[];
  crop_url: string;
}

export interface CerMetricsSummary {
  lines_evaluated: number;
  ref_chars_full: number;
  ref_chars_letters: number;
  edits_full: number;
  edits_letters: number;
  cer_full_pct: number;
  cer_letters_pct: number;
  exact_count: number;
  exact_pct: number;
  pages: CerPageBreakdown[];
  top_confusions: CerConfusionItem[];
  line_results: CerLineResult[];
  truncated_lines: number;
  verified_total?: number;
  skipped_no_optical?: number;
  model_ids?: string[];
  model_id?: string;
  model_path?: string;
  elapsed_ms?: number;
}

export interface EvalVerifiedDelta {
  common_lines: number;
  cer_full_delta_pp: number;
  cer_letters_delta_pp: number;
  exact_delta_pp: number;
  improved_lines: number;
  worsened_lines: number;
  unchanged_lines: number;
}

export interface EvalVerifiedResponse {
  scope: "page" | "project";
  page_id: string | null;
  script_profile: string;
  verified_total: number;
  baseline: CerMetricsSummary;
  candidate: CerMetricsSummary | null;
  delta: EvalVerifiedDelta | null;
}

export type EvalReferenceFormat = "auto" | "continuous" | "lines" | "tsv" | "pagexml";

export interface EvalReferenceResponse {
  mode: "line_aligned" | "continuous";
  detected_format: "continuous" | "lines" | "tsv" | "pagexml";
  matched_by: string;
  warning: string | null;
  page_id: string;
  script_profile: string;
  source_label: string;
  elapsed_ms: number | null;
  lines_evaluated: number;
  ref_chars_full: number;
  ref_chars_letters: number;
  edits_full: number;
  edits_letters: number;
  cer_full_pct: number;
  cer_letters_pct: number;
  exact_count: number;
  exact_pct: number;
  top_confusions: CerConfusionItem[];
  line_results: CerLineResult[];
  truncated_lines: number;
  continuous_diff: {
    ref_text: string;
    hyp_text: string;
    ref_diff: CerDiffSegment[];
    hyp_diff: CerDiffSegment[];
  } | null;
}

export interface AbLineDiff {
  page_id: string;
  line_id: string;
  reading_order: number;
  text_a: string;
  text_b: string;
  conf_a: number;
  conf_b: number;
  identical: boolean;
  diacritic_only: boolean;
  diff_a: CerDiffSegment[];
  diff_b: CerDiffSegment[];
  crop_url: string;
}

export interface EvalCompareModelsResponse {
  page_id: string;
  script_profile: string;
  model_a_id: string;
  model_b_id: string;
  model_a_path: string;
  model_b_path: string;
  total_lines: number;
  identical_lines: number;
  disagree_lines: number;
  diacritic_only_disagreements: number;
  agreement_pct: number;
  mean_conf_a: number;
  mean_conf_b: number;
  elapsed_ms_a: number;
  elapsed_ms_b: number;
  lines: AbLineDiff[];
}

export type DictionaryAlphabetProfile =
  | "auto"
  | "pre-1918"
  | "cu-synodal"
  | "sreznevsky"
  | "belarusian-hist"
  | "modern-ru"
  | "greek-polytonic";

export type DictionaryLayoutMode =
  | "auto"
  | "hanging"
  | "hanging_fit"
  | "indent"
  | "numbered";

export type DictionaryNumberingMode = "auto" | "page" | "column";

export interface DictionarySettings {
  alphabet_profile: DictionaryAlphabetProfile;
  layout_mode: DictionaryLayoutMode;
  numbering_mode: DictionaryNumberingMode;
  exclude_apparatus: boolean;
  allow_multi_alphabet: boolean;
}

export interface DictionaryOverridesResponse {
  version: number;
  settings: DictionarySettings;
  force_headwords: Array<[string, string]>;
  suppress_headwords: Array<[string, string]>;
}

export interface DictionaryHeadwordEntry {
  page_id: string;
  page_index: number;
  region_id: string;
  line_id: string;
  reading_order: number;
  headword: string;
  normalized: string;
  method: string;
  line_text: string;
  sort_key: number[];
  out_of_order: boolean;
  margin_offset?: number | null;
  manual_override?: string | null;
}

export interface DictionaryOrderAnomaly {
  kind: "out_of_order" | "column_order_swap" | "duplicate_headword";
  page_id: string;
  line_id: string;
  region_id: string;
  headword: string;
  line_text: string;
  method: string;
  prev_headword: string | null;
  next_headword: string | null;
}

export interface DictionaryLineFlag {
  page_id: string;
  region_id: string;
  line_id: string;
  kind: "indent_head" | "flush_low" | "far_left";
  margin_offset: number;
  text: string;
}

export interface DictionaryAlphabetBlock {
  index: number;
  kind: "main" | "supplement";
  entry_count: number;
  lnds_pct: number;
  anomaly_count: number;
  start_page_id: string | null;
  end_page_id: string | null;
  heading?: string | null;
}

export interface DictionaryNumberingReport {
  requested_mode: DictionaryNumberingMode;
  detected_mode: string;
  numbered_pages: number;
  observed_range: [number, number] | null;
  missing_numbers: number[];
  missing_truncated: number;
  duplicate_numbers: Array<{ number: number; page_id: string; prev_page_id: string }>;
  reversals: Array<{ prev: number; cur: number; page_id: string; prev_page_id: string }>;
  gaps: Array<{
    from: number;
    to: number;
    count: number;
    after_page_id: string;
    before_page_id: string;
  }>;
  issue_count: number;
}

export interface DictionaryPageLineIssue {
  kind: "empty_page" | "low_line_count";
  page_id: string;
  line_count: number;
  median: number;
}

export interface DictionaryPageLineCountsReport {
  total_pages: number;
  median_lines: number;
  empty_pages: string[];
  low_line_pages: string[];
  issues: DictionaryPageLineIssue[];
  issue_count: number;
}

export interface DictionaryAuditResponse {
  alphabet_profile: DictionaryAlphabetProfile;
  resolved_profile: string;
  total_pages: number;
  total_headwords: number;
  anomaly_count: number;
  column_swap_suspects: number;
  truncated_entries: number;
  entries: DictionaryHeadwordEntry[];
  anomalies: DictionaryOrderAnomaly[];
}

export interface DictionaryQaResponse {
  alphabet_profile: DictionaryAlphabetProfile;
  resolved_profile: string;
  layout_mode: DictionaryLayoutMode;
  numbering_mode: DictionaryNumberingMode;
  settings: DictionarySettings;
  override_counts: {
    forced: number;
    suppressed: number;
  };
  forced_keys: Array<[string, string]>;
  suppressed_keys: Array<[string, string]>;
  total_pages: number;
  total_headwords: number;
  overall_lnds_pct: number;
  block_count: number;
  blocks: DictionaryAlphabetBlock[];
  anomaly_count: number;
  column_swap_suspects: number;
  anomalies: DictionaryOrderAnomaly[];
  line_flag_count: number;
  line_flags: DictionaryLineFlag[];
  apparatus_lines_excluded: number;
  numbering: DictionaryNumberingReport;
  page_line_counts: DictionaryPageLineCountsReport;
  truncated_entries: number;
  entries: DictionaryHeadwordEntry[];
}

export interface DehyphenationJoin {
  region_id: string;
  left_line_id: string;
  right_line_id: string;
  left_part: string;
  right_part: string;
  merged_word: string;
  kept_hyphen: boolean;
  decision_source?: string;
  cross_page?: boolean;
  from_page_id?: string;
  to_page_id?: string;
}

export interface DehyphenatedRegion {
  region_id: string;
  region_type: string;
  text: string;
  styles: ColorSpan[];
  joins: DehyphenationJoin[];
}

export interface DehyphenatedPageResponse {
  page_id: string;
  total_joins: number;
  regions: DehyphenatedRegion[];
  joins: DehyphenationJoin[];
  cross_page_joins?: DehyphenationJoin[];
}

export interface SpreadCandidate {
  page_id: string;
  is_spread: boolean;
  split_x: number;
  confidence: number;
  gutter_kind: "bright_margin" | "spine_shadow" | "none";
  aspect_ratio: number;
  width: number;
  height: number;
  left_width: number;
  right_width: number;
  has_verified: boolean;
}

export interface SplitSpreadsResponse {
  dry_run: boolean;
  candidates: SpreadCandidate[];
  detected_count: number;
  split_pages: string[];
  created_pages: string[];
  skipped_pages: Array<{ page_id: string; reason: string }>;
  stats: ProjectStats;
}

export interface DetectedStyleSuggestion {
  line_id: string;
  offset: number;
  length: number;
  kind: SpanKind;
  snippet: string;
  method: string;
  score: number;
}

export interface AmbiguousStyleSuggestion extends DetectedStyleSuggestion {
  reason?: string;
}

export interface DetectStylesResponse {
  page_id: string;
  analyze_visual: boolean;
  style_engine?: "onnx" | "heuristic";
  applied: number;
  lines_scanned: number;
  total_suggestions: number;
  by_kind: Record<string, number>;
  suggestions: DetectedStyleSuggestion[];
  book_grammar_applied?: boolean;
  book_grammar_suppressed?: number;
  book_grammar_promoted?: number;
  ambiguous_suggestions?: AmbiguousStyleSuggestion[];
}

export interface BookLexiconRule {
  src: string;
  dst: string;
  count: number;
  unchanged_count: number;
  precision: number;
  unverified_hits: number;
  examples: Array<{ page_id: string; line_id: string }>;
}

export interface BookLexiconMatch {
  page_id: string;
  page_index: number;
  line_id: string;
  before: string;
  after: string;
  applied_rules: Array<{ src: string; dst: string }>;
}

export interface BookLexiconResponse {
  ready: boolean;
  min_verified_pages: number;
  verified_pages: number;
  verified_lines_with_optical: number;
  rules_count: number;
  rules: BookLexiconRule[];
  total_matches: number;
  matches: BookLexiconMatch[];
  truncated_matches: number;
}

export interface BookLexiconApplyResponse {
  rules_applied: number;
  pages_changed: number;
  lines_changed: number;
  occurrences_replaced: number;
  skipped_verified: number;
  stats: ProjectStats;
}

export interface BookLmStatus {
  exists: boolean;
  enabled: boolean;
  ready_to_train: boolean;
  min_verified_pages: number;
  verified_pages: number;
  verified_lines: number;
  trained_at: string | null;
  trained_pages: number;
  trained_lines: number;
  order: number;
  min_count: number;
  vocab_size: number;
  book_weight: number;
  size_bytes: number;
  path: string | null;
}

export interface BookAdapterStatus {
  exists: boolean;
  enabled: boolean;
  compatible: boolean | null;
  ready_to_train: boolean;
  min_verified_lines: number;
  verified_pages: number;
  verified_lines: number;
  corrected_lines: number;
  stale_new_verified_lines: number;
  trained_at: string | null;
  trained_pages: number;
  trained_lines: number;
  trained_corrected_lines: number;
  trained_page_ids: string[];
  model_name: string | null;
  alphabet_sha: string | null;
  calibrated: boolean;
  safety_passed: boolean;
  safety_gated_noop: boolean;
  base_cer_pct: number | null;
  adapted_cer_pct: number | null;
  cer_delta_pct: number | null;
  selected_lambda: number | null;
  selected_alpha: number | null;
  active_classes: number;
  total_frames: number;
  error_frames: number;
  size_bytes: number;
  path: string | null;
}

export interface BookSelfAdaptResponse {
  optical_adapter: BookAdapterStatus;
  optical_skipped_reason: string | null;
  book_lm: BookLmStatus;
  lm_skipped_reason: string | null;
  lexicon: {
    ready: boolean;
    rules_count: number;
    total_matches: number;
  };
  refinement: {
    pages_touched: number;
    lines_refined: number;
    lines_resolved: number;
    still_flagged: number;
  } | null;
  stats: ProjectStats;
}

export interface FootnoteLink {
  marker: string;
  raw_marker: string;
  footnote_region_id: string;
  footnote_line_id: string;
  footnote_line_ids: string[];
  text: string;
  matched: boolean;
  match_kind: "exact" | "unmatched";
  anchor_region_id: string | null;
  anchor_line_id: string | null;
  anchor_offset: number | null;
  anchor_length: number | null;
  anchor_raw_marker: string | null;
  anchor_excerpt: string | null;
}

export interface MarginaliaLink {
  marginalia_region_id: string;
  cluster_index?: number;
  marginalia_line_id: string;
  marginalia_line_ids: string[];
  side: "left" | "right";
  text: string;
  note_kind?: "biblical_ref" | "liturgical_rubric" | "callout_gloss" | "folio_mark" | "gloss" | string;
  marker?: string | null;
  matched: boolean;
  match_kind?: "marker" | "vertical_column" | "vertical" | "unmatched" | string;
  anchor_region_id: string | null;
  anchor_line_id: string | null;
  anchor_excerpt: string | null;
}

export interface UnmatchedCallout {
  region_id: string;
  line_id: string;
  offset: number;
  length: number;
  raw_marker: string;
  marker: string;
  excerpt: string;
}

export interface PageNoteLinksResponse {
  page_id: string;
  footnotes: FootnoteLink[];
  marginalia: MarginaliaLink[];
  unmatched_callouts: UnmatchedCallout[];
  stats: {
    footnotes_total: number;
    footnotes_matched: number;
    footnotes_unmatched: number;
    marginalia_total: number;
    marginalia_matched: number;
    unmatched_callouts: number;
  };
}

export interface BookNoteLinksResponse {
  pages_scanned: number;
  totals: {
    pages_with_notes: number;
    footnotes_total: number;
    footnotes_matched: number;
    footnotes_unmatched: number;
    marginalia_total: number;
    marginalia_matched: number;
    unmatched_callouts: number;
  };
  pages: PageNoteLinksResponse[];
}

export interface DictionaryEntryCitation {
  quote: string;
  source: string | null;
}

export interface DictionaryEntrySense {
  index: string;
  definition: string;
  citations: DictionaryEntryCitation[];
  raw_text: string;
}

export interface DictionaryEntryCrossRef {
  marker: string;
  target: string;
}

export interface DictionaryEntryItem {
  id: string;
  seq: number;
  headword: string;
  normalized_headword: string;
  method: string;
  variants: string[];
  grammar_labels: string[];
  senses: DictionaryEntrySense[];
  cross_refs: DictionaryEntryCrossRef[];
  is_cross_ref_only: boolean;
  page_id: string;
  end_page_id: string;
  page_ids?: string[];
  spans_multiple_pages?: boolean;
  region_id: string;
  line_id: string;
  line_ids: Array<{ page_id: string; line_id: string }>;
  lines?: Array<{ page_id: string; line_id: string; text: string }>;
  manual_override?: string | null;
  raw_text: string;
}

export interface DictionaryEntriesResponse {
  alphabet_profile: string;
  layout_mode?: string;
  apparatus_lines_excluded?: number;
  pages_scanned: number;
  total_entries: number;
  with_variants: number;
  with_grammar_labels: number;
  with_multiple_senses: number;
  with_citations: number;
  with_cross_refs: number;
  cross_ref_only_count: number;
  multi_page_entries?: number;
  catchwords_stripped?: number;
  query: string;
  total_matched: number;
  truncated: number;
  entries: DictionaryEntryItem[];
}

export type CollationMode = "orthographic" | "diplomatic";

export interface CollationWitnessInput {
  siglum: string;
  label: string;
  text: string;
}

export interface CollationWitnessSummary {
  siglum: string;
  xml_id: string;
  label: string;
  is_base: boolean;
  token_count: number;
  agreement_pct: number;
  variant_count: number;
  omission_count: number;
  addition_count: number;
}

export interface CollationSegment {
  index: number;
  kind: "invariant" | "variant" | "omission" | "addition" | "lacuna";
  readings: Record<string, string>;
  base_ref: {
    page_id: string | null;
    line_id: string | null;
    confidence: number | null;
  } | null;
  diff_witnesses: string[];
}

export interface CollationFillSuggestion {
  segment_index: number;
  base_reading: string;
  base_confidence: number | null;
  suggested_reading: string;
  supporting_witnesses: string[];
  page_id: string | null;
  line_id: string | null;
  reason: "lacuna" | "low_confidence" | "missing_in_base";
}

export interface CollationResponse {
  witness_count: number;
  base_siglum: string;
  mode: CollationMode;
  conf_threshold: number;
  total_segments: number;
  invariant_count: number;
  variant_count: number;
  omission_count: number;
  addition_count: number;
  lacuna_count: number;
  agreement_pct: number;
  fill_suggestions_count: number;
  witnesses: CollationWitnessSummary[];
  fill_suggestions: CollationFillSuggestion[];
  segments: CollationSegment[];
}

export type LiveRecalcTier = "user_word_rule" | "lattice_rescore" | "font_confusion_lexicon";

export interface LiveWordRule {
  src: string;
  dst: string;
  count: number;
  confidence: number;
  source?: string;
}

export interface LiveCharConfusion {
  src: string;
  dst: string;
  count: number;
  weight?: number;
}

export interface LiveRecalcProposal {
  proposal_id: string;
  page_id: string;
  page_index: number;
  line_id: string;
  start: number;
  end: number;
  original: string;
  replacement: string;
  line_before: string;
  line_after: string;
  tier: LiveRecalcTier;
  reason_code: string;
  reason_detail: string;
  confidence: number;
  score_gain: number;
  in_review_span: boolean;
  line_status: LineStatus;
  crop_box: number[] | null;
  word_crop_url: string;
  line_crop_url: string;
}

export interface AttachedTypographyProfile {
  name: string;
  source_book: string;
  script_profile: string;
  word_rules_count: number;
  char_confusions_count: number;
  confirmed_words_count: number;
  attached_at: string;
}

export interface LiveRecalcSummary {
  verified_lines: number;
  edited_lines: number;
  word_rules_count: number;
  char_confusions_count: number;
  pass1_cache_lines: number;
  proposals_count: number;
  affected_pages: number;
  affected_lines: number;
  undo_available: boolean;
  attached_profile?: AttachedTypographyProfile | null;
  by_tier: Record<LiveRecalcTier, number>;
}

export interface BookAdapterStatusResponse {
  exists: boolean;
  enabled: boolean;
  compatible: boolean | null;
  ready_to_train: boolean;
  min_verified_lines: number;
  verified_pages: number;
  verified_lines: number;
  corrected_lines: number;
  stale_new_verified_lines: number;
  trained_at: string | null;
  trained_lines: number;
  base_cer_pct: number | null;
  adapted_cer_pct: number | null;
  cer_delta_pct: number | null;
  model_name: string | null;
}

export interface LiveIntelligenceStatus extends LiveRecalcSummary {
  elapsed_ms: number;
  top_word_rules: LiveWordRule[];
  top_char_confusions: LiveCharConfusion[];
}

export interface LiveRecalcPreviewResponse {
  elapsed_ms: number;
  summary: LiveRecalcSummary;
  word_rules: LiveWordRule[];
  char_confusions: LiveCharConfusion[];
  truncated_proposals: number;
  page_fingerprints?: Record<string, Record<string, unknown>>;
  proposals: LiveRecalcProposal[];
}

export interface LiveRecalcApplyResponse {
  elapsed_ms: number;
  op_id?: string;
  applied_proposals: number;
  pages_changed: number;
  lines_changed: number;
  skipped_verified: number;
  undo_available: boolean;
  stats: ProjectStats;
}

export interface LiveRecalcRollbackResponse {
  rolled_back_op_id?: string;
  pages_restored: number;
  lines_restored: number;
  undo_available: boolean;
  stats: ProjectStats;
}

export interface JournalOpSummary {
  op_id: string;
  origin: string;
  label: string;
  created_at: string;
  lines_count: number;
  pages_count: number;
  rolled_back: boolean;
}

export interface LiveJournalHistoryResponse {
  ops: JournalOpSummary[];
}

export interface BookAnomalyOccurrence {
  page_id: string;
  page_index: number;
  line_id: string;
  start: number;
  end: number;
  line_text: string;
  line_status: LineStatus;
  line_conf: number | null;
  crop_box: number[] | null;
  word_crop_url: string;
}

export interface BookAnomalyItem {
  word: string;
  skeleton: string;
  count: number;
  pages_count: number;
  reasons: string[];
  suggested_fix: string | null;
  suggested_count: number | null;
  suggestion_confidence: number | null;
  priority_score: number;
  matched_font_confusion: string | null;
  confirmed_fix_in_book: number;
  occurrences: BookAnomalyOccurrence[];
}

export interface BookAnomaliesResponse {
  elapsed_ms: number;
  total_tokens: number;
  total_matched: number;
  anomalies: BookAnomalyItem[];
}

export type CanonicalDiffCategory = "ocr_typo" | "ortho_variant" | "textual_variant";

export interface CanonicalDiffItem {
  item_id: string;
  category: CanonicalDiffCategory;
  op: string;
  page_id: string;
  page_index: number;
  line_id: string;
  start: number;
  end: number;
  book_word: string;
  canonical_word: string;
  line_text: string;
  line_status: LineStatus;
  line_conf: number | null;
  in_ocr_candidates: boolean;
  ocr_candidates: string[];
  ocr_distance: number | null;
  confidence: number;
  reason: string;
  can_apply: boolean;
  is_hyphenated: boolean;
  canon_index: number;
  word_crop_url: string;
  line_crop_url: string;
}

export interface CanonicalCheckResponse {
  elapsed_ms: number;
  report_id?: string;
  book_tokens: number;
  canonical_tokens: number;
  window_start: number;
  window_end: number;
  matched_tokens: number;
  exact_matches: number;
  alignment_coverage_pct: number;
  counts: Record<CanonicalDiffCategory, number>;
  page_fingerprints?: Record<string, Record<string, unknown>>;
  items: CanonicalDiffItem[];
  exported?: string;
}

export interface CanonicalApplyResponse {
  applied_fixes: number;
  pages_changed: number;
  lines_changed: number;
  skipped_verified: number;
  skipped_stale: number;
  undo_available: boolean;
  stats: ProjectStats;
}

export interface PageGeometryReport {
  page_id: string;
  width: number;
  height: number;
  archival_width?: number;
  archival_height?: number;
  manual_quad?: [number, number][] | null;
  skew_deg: number;
  skew_conf: number;
  max_curl_px: number;
  mean_curl_px: number;
  left_curl_px: number;
  right_curl_px: number;
  curl_source: string;
  poly_coeffs: number[];
  keystone_ratio: number;
  folio_quad?: {
    detected: boolean;
    keystone_ratio?: number;
    corners?: Point[];
  };
  spine_shadow_side: "left" | "right" | "none" | string;
  spine_shadow_drop: number;
  bleed_fraction: number;
  bg_unevenness: number;
  needs_perspective: boolean;
  needs_deskew: boolean;
  needs_dewarp: boolean;
  needs_cleanup: boolean;
  recommended_actions: string[];
  severity: "clean" | "mild" | "moderate" | "severe";
  rectified: boolean;
  applied_steps: string[];
  updated_at: number | null;
  transform?: Record<string, unknown> | null;
  metrics?: Record<string, unknown> | null;
}

export interface PageGeometryApplyResponse extends PageGeometryReport {
  applied?: boolean;
  reverted?: boolean;
  page?: Page;
  stats?: ProjectStats;
}

export interface BookGeometryApplyResponse {
  processed: number;
  rectified_count: number;
  skipped_count: number;
  rectified_pages: string[];
  skipped_pages: string[];
  cancelled?: boolean;
  elapsed_sec: number;
  errors?: Array<{ page_id: string; error: string }>;
  pages: Array<{
    page_id: string;
    applied: boolean;
    applied_steps: string[];
    severity?: string;
    skew_deg?: number;
    max_curl_px?: number;
    keystone_ratio?: number;
  }>;
  stats: ProjectStats;
}

export interface GeometryJobState {
  job_id: string;
  status: "running" | "completed" | "cancelled" | "failed";
  total: number;
  done: number;
  current_page_id: string | null;
  rectified_count: number;
  skipped_count: number;
  error_count: number;
  cancel_requested: boolean;
  started_at: number;
  updated_at: number;
  elapsed_sec: number;
  result: BookGeometryApplyResponse | null;
  error: string | null;
}

export interface DropCapitalBinding {
  id: string;
  source: "explicit_region" | "ornament_notch" | "paragraph_notch" | string;
  region_id: string | null;
  bbox: number[];
  is_rubric: boolean;
  rubric_ratio: number;
  recognized_letter: string;
  host_region_id: string | null;
  host_line_id: string | null;
  indented_line_ids: string[];
  span_lines: number;
  host_excerpt: string;
}

export interface VyazHeadingCandidate {
  region_id: string;
  line_id: string | null;
  region_type: string;
  bbox: number[];
  height_ratio: number;
  aspect_ratio: number;
  is_rubric: boolean;
  rubric_ratio: number;
  vyaz_score: number;
  text: string;
  suggested_type: string;
}

export interface ParallelColumnCell {
  col_index: number;
  script: string;
  region_ids: string[];
  line_ids: string[];
  text: string;
}

export interface ParallelColumnRow {
  row_index: number;
  y_top: number;
  y_bottom: number;
  anchor_marker: string | null;
  columns: ParallelColumnCell[];
}

export interface ParallelColumnsReport {
  page_id: string;
  mode: "single" | "flowing" | "parallel";
  columns_count: number;
  column_bounds: number[][];
  column_scripts: string[];
  sync_ratio: number;
  script_divergent: boolean;
  aligned_rows: ParallelColumnRow[];
}

export interface TableCellData {
  col: number;
  colspan: number;
  rowspan: number;
  text: string;
  line_ids: string[];
  covered_by_rowspan?: boolean;
}

export interface TableRowData {
  row_index: number;
  is_header: boolean;
  cells: TableCellData[];
}

export interface ReconstructedTable {
  page_id: string | null;
  region_id: string;
  rows_count: number;
  cols_count: number;
  column_bounds: number[][];
  visual_grid?: {
    v_rules: number[];
    h_rules: number[];
  };
  rows: TableRowData[];
}

export interface ImplicitTableCandidate {
  candidate_id: string;
  page_id: string;
  region_ids: string[];
  line_ids: string[];
  bbox: number[];
  rows_count: number;
  cols_count: number;
  preview_table: ReconstructedTable;
}

export interface MedievalLayoutReport {
  page_id: string;
  drop_capitals: DropCapitalBinding[];
  vyaz_headings: VyazHeadingCandidate[];
  parallel_columns: ParallelColumnsReport;
  tables: ReconstructedTable[];
  implicit_tables: ImplicitTableCandidate[];
  note_links: PageNoteLinksResponse;
  summary: {
    drop_capitals_count: number;
    vyaz_headings_count: number;
    column_mode: "single" | "flowing" | "parallel";
    columns_count: number;
    tables_count: number;
    implicit_tables_count: number;
    marginalia_count: number;
    footnotes_count: number;
  };
}

export interface PromoteTableResponse {
  page: Page;
  region_id: string;
  table: ReconstructedTable;
  stats: ProjectStats;
}

export type MissedTextKind =
  | "missed_line"
  | "marginalia"
  | "cinnabar"
  | "empty_block"
  | "baseline_gap"
  | "clipped_edge"
  | "dict_cross_page"
  | "dict_chain_break";

export type MissedTextStatus = "open" | "unclear" | "resolved" | "graphics" | "excluded";

export type MissedTextAction = "add_line" | "expand" | "graphics" | "exclude" | "unclear";

export interface MissedTextCard {
  card_id: string;
  page_id: string;
  kind: MissedTextKind;
  status: MissedTextStatus;
  is_cinnabar: boolean;
  bbox: [number, number, number, number];
  polygon: Array<[number, number]>;
  expand_polygon?: Array<[number, number]> | null;
  target_line_id?: string | null;
  region_id?: string | null;
  reason: string;
  area_px?: number;
  repeat_group_id?: string | null;
  repeat_pages_count?: number;
}

export interface VolumeCompleteness {
  pages_total: number;
  lines_total: number;
  verified_lines: number;
  open_missed_count: number;
  unclear_count: number;
  resolved_count: number;
  graphics_count: number;
  excluded_count: number;
  completeness_pct: number;
  ready_for_handover: boolean;
}

export interface MissedTextRepeatGroup {
  repeat_group_id: string;
  pages_count: number;
  card_ids: string[];
  sample_bbox: [number, number, number, number];
}

export interface MissedTextReport {
  cards: MissedTextCard[];
  pages_count?: number;
  total_lines?: number;
  verified_lines?: number;
  summary: {
    cards_total: number;
    by_kind?: Record<string, number>;
    by_status?: Record<string, number>;
  };
  completeness: VolumeCompleteness;
  repeat_groups: MissedTextRepeatGroup[];
  is_dictionary: boolean;
  scanned_pages: number;
  cached?: boolean;
}

export interface MissedTextActionResponse {
  action: MissedTextAction;
  card_id: string;
  affected_card_ids: string[];
  affected_page_ids: string[];
  page_id?: string | null;
  line_id?: string | null;
  ocr_result?: {
    ok: boolean;
    line_id: string;
    text: string;
    conf: number | null;
    status: LineStatus;
  } | null;
  completeness: VolumeCompleteness;
  cards?: MissedTextCard[];
  page?: Page | null;
}

export interface UpdateAssetInfo {
  name: string;
  size_bytes: number | null;
  download_url: string;
  sha256_url?: string | null;
}

export interface UpdateCheckInfo {
  status: "update_available" | "up_to_date" | "no_releases" | "offline" | "rate_limited" | "error";
  current_version: string;
  latest_version?: string | null;
  update_available: boolean;
  release_name?: string | null;
  release_url?: string | null;
  published_at?: string | null;
  release_notes: string;
  platform_os: string;
  platform_arch: string;
  install_kind: "desktop" | "source";
  recommended_asset?: UpdateAssetInfo | null;
  checked_at: string;
  error?: string | null;
}

export interface UpdateDownloadJob {
  job_id: string;
  version: string;
  asset_name: string;
  status: "queued" | "downloading" | "verifying" | "done" | "error";
  bytes_downloaded: number;
  bytes_total: number;
  progress_pct: number;
  saved_path?: string | null;
  sha256_actual?: string | null;
  sha256_expected?: string | null;
  sha256_verified: boolean;
  error?: string | null;
}
