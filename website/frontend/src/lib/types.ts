// Shared TypeScript types mirroring the backend API responses.

export interface ColumnDetail {
  name: string;
  type: "numeric" | "datetime" | "categorical" | "boolean" | "text";
  dtype: string;
  non_null: number;
  missing: number;
  missing_pct: number;
  unique: number;
  min?: number | string | null;
  max?: number | string | null;
  mean?: number | null;
  std?: number | null;
  top_values?: { value: string | number; count: number }[];
}

export interface DatasetProfile {
  rows: number;
  columns: number;
  total_cells: number;
  total_missing: number;
  missing_pct: number;
  duplicate_rows: number;
  column_types: Record<string, number>;
  column_details: ColumnDetail[];
  preview: Record<string, unknown>[];
  memory_usage_bytes: number;
}

export interface DatasetSummary {
  dataset_id: string;
  filename: string;
  created_at: number;
  profile: DatasetProfile;
  cleaned: boolean;
}

export interface DatasetMeta extends DatasetSummary {
  load_info: Record<string, unknown>;
}

export interface CleaningOperation {
  type: string;
  description: string;
  column?: string;
  count?: number;
  rows_removed?: number;
  strategy?: string;
}

export interface CleaningReport {
  original_shape: [number, number];
  cleaned_shape: [number, number];
  operations: CleaningOperation[];
  duplicates: { before: number; after: number };
  missing_values: { before: Record<string, number>; after: Record<string, number> };
  dtype_issues: { column: string; original_dtype: string; target_type: string; failed: number }[];
  columns: string[];
}

export interface EdaReport {
  numeric_columns: string[];
  categorical_columns: string[];
  datetime_columns: string[];
  descriptive_stats: Record<string, unknown>[];
  correlations: { x: string; y: string; correlation: number; strength: string }[];
  correlation_matrix: { columns: string[]; values: number[][] };
  insights: string[];
}

export interface ChartSpec {
  id: string;
  type: "histogram" | "bar" | "scatter" | "line" | "heatmap";
  title: string;
  description: string;
  x_label?: string;
  y_label?: string;
  data: Record<string, unknown>;
}

export interface AnomalyReport {
  method: string;
  method_description: string;
  methods_used: Record<string, number>;
  anomalies: {
    column: string;
    index: number;
    value: number;
    score?: number | null;
    lower_bound?: number | null;
    upper_bound?: number | null;
    reason: string;
  }[];
  summary: {
    total_anomalies: number;
    reported: number;
    per_column: Record<string, { method: string; count: number; reason: string }>;
    rows_analyzed: number;
  };
  isolation_forest: Record<string, unknown>;
}

export interface ForecastReport {
  applicable: boolean;
  reason?: string;
  time_column?: string;
  target_column?: string;
  method?: string;
  horizon?: number;
  historical?: { t: string; y: number }[];
  forecast?: { t: string; y: number }[];
  metrics?: { r2?: number; mape?: number | null };
  limitations?: string[];
}

export interface HealingEvent {
  event_id: string;
  step: string;
  error_category: string;
  error: { type: string; message: string } | string;
  retrieved_context: {
    backend: string;
    available: boolean;
    entries: { id: string; title: string; category: string; remedy: string; similarity: number }[];
  };
  attempts: {
    attempt: number;
    fix_id?: string;
    result: string;
    proposal: Record<string, unknown>;
    detail?: string;
  }[];
  applied_fixes: string[];
  outcome: "resolved" | "degraded" | "failed";
  llm_used: boolean;
  timestamp: number;
}

export interface ReportFile {
  name: string;
  path: string;
  size: number;
}

export interface ReportInfo {
  generated: boolean;
  directory?: string;
  files?: ReportFile[];
  error?: string;
}

export interface StepResult {
  step: string;
  status: "completed" | "failed" | "skipped";
  summary: string;
  data: Record<string, unknown>;
  healing_events: HealingEvent[];
  started_at: number;
  completed_at: number;
}

export interface QuestionInfo {
  category: string;
  confidence: number;
  target_columns: string[];
}

export interface DirectAnswer {
  text: string;
  values: Record<string, unknown>;
  clarification?: string;
}

export interface SelfHealingDemo {
  summary: string;
  scenarios: { scenario: string; outcome: string; description: string }[];
}

export interface AnalysisResult {
  dataset_id: string;
  job_id: string;
  objective: string;
  /** "direct" = simple question answered without the full pipeline; "full" = full/focused analysis; "demonstration" = controlled self-healing demo. */
  mode: "direct" | "full" | "demonstration";
  profile: DatasetProfile;
  time_column: string | null;
  question: QuestionInfo;
  /** Present in "direct" and "demonstration" modes. */
  answer?: DirectAnswer;
  /** Present only in "demonstration" mode. */
  self_healing_demo?: SelfHealingDemo;
  plan?: {
    category?: string;
    objective: string;
    plan: { step: string; title: string; description: string; operations: string[]; skip?: boolean }[];
    reasoning: string;
    llm_available: boolean;
    llm_model: string | null;
  };
  cleaning: CleaningReport | null;
  eda: EdaReport | null;
  charts: ChartSpec[];
  anomaly: AnomalyReport | null;
  forecast: ForecastReport | null;
  report: ReportInfo | null;
  self_healing_log: HealingEvent[];
  limitations: string[];
  llm: { available: boolean; configured: boolean; status: Record<string, unknown> };
  rag: Record<string, unknown>;
  timing: { elapsed_seconds: number };
}

export type JobStatus = "pending" | "running" | "completed" | "failed";

export interface Job {
  job_id: string;
  dataset_id: string;
  objective: string;
  status: JobStatus;
  progress: number;
  current_step: string | null;
  steps: Record<string, StepResult>;
  self_healing_log: HealingEvent[];
  result: AnalysisResult | null;
  error: { type: string; message: string } | null;
  llm_available: boolean | null;
  created_at: number;
  started_at: number | null;
  completed_at: number | null;
}
