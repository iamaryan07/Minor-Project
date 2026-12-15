"use client";

import PlotlyChart from "./PlotlyChart";
import DatasetOverview from "./DatasetOverview";
import { chartSpecToPlotly, forecastTraces } from "@/lib/charts";
import { api } from "@/lib/api";
import type { AnalysisResult, Job, DatasetSummary } from "@/lib/types";

interface OverviewProps {
  result: AnalysisResult | null | undefined;
  job: Job | null;
  dataset: DatasetSummary | null;
  onNavigate: (tab: string) => void;
  onRunFull: () => void;
  runningFull: boolean;
}

export default function Overview({ result, job, dataset, onNavigate, onRunFull, runningFull }: OverviewProps) {
  const profile = result?.profile ?? dataset?.profile ?? null;

  // No question submitted yet, or analysis in progress/failed without a result.
  if (!result) {
    if (!job) return <IdleOverview profile={profile} />;
    return <PendingOverview job={job} />;
  }

  const healingLog = job?.self_healing_log ?? result.self_healing_log ?? [];

  return (
    <div className="overview">
      <AnswerSection result={result} onRunFull={onRunFull} runningFull={runningFull} />

      {profile && <DatasetSummarySection profile={profile} />}

      {result.mode === "full" && result.eda?.insights?.length ? (
        <FindingsSection insights={result.eda.insights} onNavigate={onNavigate} />
      ) : null}

      {result.charts?.length ? (
        <ChartsSection charts={result.charts} onNavigate={onNavigate} />
      ) : null}

      {result.cleaning ? (
        <DataQualitySection cleaning={result.cleaning} onNavigate={onNavigate} />
      ) : null}

      {result.anomaly ? (
        <AnomaliesSection anomaly={result.anomaly} onNavigate={onNavigate} />
      ) : null}

      {result.forecast ? (
        <ForecastOverviewSection forecast={result.forecast} onNavigate={onNavigate} />
      ) : null}

      <SelfHealingSection
        events={healingLog}
        demo={result.self_healing_demo}
        onNavigate={onNavigate}
      />

      {result.report?.generated ? (
        <ReportSection report={result.report} jobId={result.job_id} onNavigate={onNavigate} />
      ) : null}
    </div>
  );
}

/* -------------------------------------------------------------------------- */

function SectionCard({
  title,
  actionLabel,
  onAction,
  children,
}: {
  title: string;
  actionLabel?: string;
  onAction?: () => void;
  children: React.ReactNode;
}) {
  return (
    <div className="card overview-section">
      <div className="panel-header" style={{ marginBottom: 10 }}>
        <h3 style={{ margin: 0, fontSize: 15 }}>{title}</h3>
        {actionLabel && onAction && (
          <button className="btn btn-secondary btn-sm" onClick={onAction}>
            {actionLabel}
          </button>
        )}
      </div>
      {children}
    </div>
  );
}

function AnswerSection({ result, onRunFull, runningFull }: { result: AnalysisResult; onRunFull: () => void; runningFull: boolean }) {
  let title = "Answer to your question";
  let text: string;
  let clarification: string | null = null;
  let values: Record<string, unknown> | null = null;

  if (result.mode === "direct") {
    text = result.answer?.text ?? "";
    clarification = result.answer?.clarification ?? null;
    values = result.answer?.values ?? null;
  } else if (result.mode === "demonstration") {
    title = "Self-healing demonstration";
    text = result.self_healing_demo?.summary ?? "Ran a controlled self-healing demonstration.";
  } else {
    text = result.plan?.reasoning || `Completed analysis: ${result.objective || "dataset analysis"}`;
    const insights = result.eda?.insights ?? [];
    if (insights.length) clarification = insights.slice(0, 2).join(" ");
  }

  return (
    <div className="card overview-answer">
      <div className="panel-header" style={{ marginBottom: 8 }}>
        <h3 style={{ margin: 0, fontSize: 16 }}>{title}</h3>
        {result.mode === "direct" && (
          <button className="btn btn-primary btn-sm" onClick={onRunFull} disabled={runningFull}>
            {runningFull ? "Running…" : "Run full analysis"}
          </button>
        )}
      </div>
      <p style={{ fontSize: 15, lineHeight: 1.6, margin: "0 0 8px" }}>{text}</p>
      {clarification && (
        <p className="small muted" style={{ lineHeight: 1.55, margin: "0 0 8px" }}>{clarification}</p>
      )}
      {values && <AnswerValues values={values} />}
    </div>
  );
}

function AnswerValues({ values }: { values: Record<string, unknown> }) {
  const stats = values.statistics as { column: string; count: number; mean: number | null; median: number | null; min: number | null; max: number | null }[] | undefined;
  if (stats?.length) {
    return (
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr><th>Column</th><th>Count</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th></tr>
          </thead>
          <tbody>
            {stats.map((s) => (
              <tr key={s.column}>
                <td className="mono">{s.column}</td><td>{s.count}</td>
                <td>{fmt(s.mean)}</td><td>{fmt(s.median)}</td><td>{fmt(s.min)}</td><td>{fmt(s.max)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  const columns = values.columns as { name: string; type: string; missing: number; unique: number }[] | undefined;
  if (columns?.length) {
    return (
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th></tr></thead>
          <tbody>
            {columns.map((c) => (
              <tr key={c.name}>
                <td className="mono">{c.name}</td>
                <td><span className="badge neutral">{c.type}</span></td>
                <td>{c.missing}</td><td>{c.unique}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  const uniqueIds = values.unique_identifiers as Record<string, number> | undefined;
  if (uniqueIds && Object.keys(uniqueIds).length) {
    return (
      <ul className="insight-list" style={{ marginTop: 4 }}>
        {Object.entries(uniqueIds).map(([col, n]) => (
          <li key={col}><span className="mono">{col}</span>: {n} unique value{n === 1 ? "" : "s"}</li>
        ))}
      </ul>
    );
  }

  const perColumn = values.per_column as Record<string, number> | undefined;
  if (perColumn && Object.keys(perColumn).length) {
    return (
      <ul className="insight-list" style={{ marginTop: 4 }}>
        {Object.entries(perColumn).map(([col, n]) => (
          <li key={col}><span className="mono">{col}</span>: {n} missing</li>
        ))}
      </ul>
    );
  }

  return null;
}

function DatasetSummarySection({ profile }: { profile: NonNullable<OverviewProps["result"]>["profile"] }) {
  const stats = [
    { label: "Rows", value: profile.rows.toLocaleString() },
    { label: "Columns", value: profile.columns.toLocaleString() },
    { label: "Missing values", value: profile.total_missing.toLocaleString() },
    { label: "Duplicate rows", value: profile.duplicate_rows.toLocaleString() },
  ];
  return (
    <SectionCard title="Dataset summary">
      <div className="grid grid-4">
        {stats.map((s) => (
          <div className="stat" key={s.label}>
            <div className="value">{s.value}</div>
            <div className="label">{s.label}</div>
          </div>
        ))}
      </div>
    </SectionCard>
  );
}

function FindingsSection({ insights, onNavigate }: { insights: string[]; onNavigate: (t: string) => void }) {
  return (
    <SectionCard title="Key findings" actionLabel="View details" onAction={() => onNavigate("eda")}>
      <ul className="insight-list">
        {insights.slice(0, 5).map((insight, i) => (
          <li key={i}>{insight}</li>
        ))}
      </ul>
    </SectionCard>
  );
}

function ChartsSection({ charts, onNavigate }: { charts: AnalysisResult["charts"]; onNavigate: (t: string) => void }) {
  const preview = charts.slice(0, 3);
  return (
    <SectionCard title="Visualizations" actionLabel="View all charts" onAction={() => onNavigate("visualization")}>
      <div className="grid grid-2">
        {preview.map((chart) => {
          const payload = chartSpecToPlotly(chart);
          return (
            <div key={chart.id}>
              <PlotlyChart data={payload.data} layout={payload.layout} config={payload.config} className="chart-sm" />
              <p className="small muted" style={{ margin: "4px 0 0" }}>{chart.description}</p>
            </div>
          );
        })}
      </div>
    </SectionCard>
  );
}

function DataQualitySection({ cleaning, onNavigate }: { cleaning: NonNullable<AnalysisResult["cleaning"]>; onNavigate: (t: string) => void }) {
  const ops = cleaning.operations ?? [];
  const missingBefore = cleaning.missing_values?.before ?? {};
  const hasMissing = Object.keys(missingBefore).length > 0;
  return (
    <SectionCard title="Data quality" actionLabel="View details" onAction={() => onNavigate("cleaning")}>
      <div className="grid grid-3" style={{ marginBottom: 10 }}>
        <div className="stat">
          <div className="value">{ops.length}</div>
          <div className="label">Cleaning operations</div>
        </div>
        <div className="stat">
          <div className="value">{cleaning.duplicates?.before ?? 0} → {cleaning.duplicates?.after ?? 0}</div>
          <div className="label">Duplicates (before → after)</div>
        </div>
        <div className="stat">
          <div className="value">{hasMissing ? "Yes" : "None"}</div>
          <div className="label">Missing values</div>
        </div>
      </div>
      {ops.length > 0 && (
        <ul className="insight-list">
          {ops.slice(0, 4).map((op, i) => (
            <li key={i}>{op.description}</li>
          ))}
        </ul>
      )}
    </SectionCard>
  );
}

function AnomaliesSection({ anomaly, onNavigate }: { anomaly: NonNullable<AnalysisResult["anomaly"]>; onNavigate: (t: string) => void }) {
  const total = anomaly.summary?.total_anomalies ?? 0;
  return (
    <SectionCard title="Anomalies" actionLabel="View details" onAction={() => onNavigate("anomaly")}>
      <p style={{ margin: "0 0 6px" }}>
        <strong>{total}</strong> potential anomal{total === 1 ? "y" : "ies"} detected
        {total > 0 ? " across the numeric columns." : "."}
      </p>
      {anomaly.method_description && (
        <p className="small muted" style={{ margin: 0 }}>{anomaly.method_description}</p>
      )}
    </SectionCard>
  );
}

function ForecastOverviewSection({ forecast, onNavigate }: { forecast: NonNullable<AnalysisResult["forecast"]>; onNavigate: (t: string) => void }) {
  if (!forecast.applicable) {
    return (
      <SectionCard title="Forecast">
        <p className="muted" style={{ margin: 0 }}>
          Forecasting was not applied: {forecast.reason || "no suitable time series."}
        </p>
      </SectionCard>
    );
  }

  const payload = forecastTraces(forecast);
  return (
    <SectionCard title="Forecast" actionLabel="View details" onAction={() => onNavigate("forecast")}>
      <p style={{ margin: "0 0 8px" }}>
        Forecast of <strong>{forecast.target_column}</strong> using {forecast.method} over {forecast.horizon} future periods.
      </p>
      <PlotlyChart data={payload.data} layout={payload.layout} config={payload.config} className="chart-sm" />
    </SectionCard>
  );
}

function SelfHealingSection({
  events,
  demo,
  onNavigate,
}: {
  events: AnalysisResult["self_healing_log"];
  demo?: AnalysisResult["self_healing_demo"];
  onNavigate: (t: string) => void;
}) {
  if (demo) {
    const outcomes = (demo.scenarios ?? []).map((s) => s.outcome);
    const resolved = outcomes.filter((o) => o === "resolved").length;
    return (
      <SectionCard title="Self-healing status" actionLabel="View recovery log" onAction={() => onNavigate("healing")}>
        <div className="callout info" style={{ marginBottom: 8 }}>
          <strong>Demonstration</strong> — a controlled, simulated recovery was run (not a real production failure).
        </div>
        <p style={{ margin: 0 }}>
          {resolved}/{outcomes.length} scenario{outcomes.length === 1 ? "" : "s"} recovered successfully.
        </p>
      </SectionCard>
    );
  }

  if (events.length === 0) {
    return (
      <SectionCard title="Self-healing status" actionLabel="View log" onAction={() => onNavigate("healing")}>
        <p className="muted" style={{ margin: 0 }}>
          No failures occurred — the self-healing agent was not triggered.
        </p>
      </SectionCard>
    );
  }

  const resolved = events.filter((e) => e.outcome === "resolved").length;
  return (
    <SectionCard title="Self-healing status" actionLabel="View recovery log" onAction={() => onNavigate("healing")}>
      <p style={{ margin: 0 }}>
        {resolved}/{events.length} failure{events.length === 1 ? "" : "s"} recovered successfully.
      </p>
    </SectionCard>
  );
}

function ReportSection({ report, jobId, onNavigate }: { report: NonNullable<AnalysisResult["report"]>; jobId: string; onNavigate: (t: string) => void }) {
  const files = report.files ?? [];
  return (
    <SectionCard title="Report download" actionLabel="View all reports" onAction={() => onNavigate("reports")}>
      {files.length === 0 ? (
        <p className="muted" style={{ margin: 0 }}>No report files available.</p>
      ) : (
        <div className="grid grid-2">
          {files.map((file) => (
            <div key={file.name} style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <span style={{ fontSize: 22 }}>{file.name.endsWith(".pdf") ? "📕" : "📊"}</span>
              <span className="mono small" style={{ flex: 1, wordBreak: "break-all" }}>{file.name}</span>
              <a className="btn btn-primary btn-sm" href={api.reportDownloadUrl(jobId, file.name)} target="_blank" rel="noreferrer" download>
                Download
              </a>
            </div>
          ))}
        </div>
      )}
    </SectionCard>
  );
}

function IdleOverview({ profile }: { profile: NonNullable<OverviewProps["result"]>["profile"] | null }) {
  return (
    <div>
      {profile && <DatasetOverview profile={profile} />}
      <div className="card empty-state" style={{ marginTop: 16 }}>
        <div className="big">💬</div>
        <h3>Ask a question about this dataset</h3>
        <p className="muted">
          Try &ldquo;How many customers are in the dataset?&rdquo; or &ldquo;Generate a
          comprehensive analytics report with charts and findings.&rdquo;
        </p>
      </div>
    </div>
  );
}

function PendingOverview({ job }: { job: Job }) {
  if (job.status === "failed") {
    return (
      <div className="card">
        <div className="callout error">
          Analysis failed: {typeof job.error === "string" ? job.error : job.error?.message}
        </div>
      </div>
    );
  }
  return (
    <div className="card empty-state">
      <div className="big">⏳</div>
      <h3>Analyzing…</h3>
      <div className="progress-track" style={{ maxWidth: 320, margin: "16px auto 0" }}>
        <div className="progress-fill" style={{ width: `${job.progress}%` }} />
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>
        Step: {job.current_step || "starting"} · {job.progress}%
      </p>
    </div>
  );
}

function fmt(v: unknown): string {
  if (v == null) return "—";
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(2) : String(v);
}
