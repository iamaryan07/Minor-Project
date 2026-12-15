"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Navbar from "@/components/Navbar";
import UploadZone from "@/components/UploadZone";
import OverviewView from "@/components/OverviewView";
import CleaningSection from "@/components/CleaningSection";
import EdaSection from "@/components/EdaSection";
import VisualizationSection from "@/components/VisualizationSection";
import AnomalySection from "@/components/AnomalySection";
import ForecastSection from "@/components/ForecastSection";
import SelfHealingLog from "@/components/SelfHealingLog";
import ReportsSection from "@/components/ReportsSection";
import StatusBadge from "@/components/StatusBadge";
import { api } from "@/lib/api";
import type { DatasetSummary, Job } from "@/lib/types";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "plan", label: "Plan" },
  { id: "cleaning", label: "Cleaning" },
  { id: "eda", label: "EDA" },
  { id: "visualization", label: "Charts" },
  { id: "anomaly", label: "Anomalies" },
  { id: "forecast", label: "Forecast" },
  { id: "healing", label: "Self-Healing" },
  { id: "reports", label: "Reports" },
];

export default function DashboardPage() {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selected, setSelected] = useState<DatasetSummary | null>(null);
  const [llmConfigured, setLlmConfigured] = useState(false);
  const [objective, setObjective] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const [uploading, setUploading] = useState(false);
  const [starting, setStarting] = useState(false);
  const [runningFull, setRunningFull] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState("overview");
  const pollTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const loadDatasets = useCallback(async () => {
    try {
      const res = await api.listDatasets();
      setDatasets(res.datasets);
      setSelected((current) => current || res.datasets[0] || null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load datasets.");
    }
  }, []);

  useEffect(() => {
    loadDatasets();
    api
      .health()
      .then((h) => {
        const llm = (h.llm as Record<string, unknown>) || {};
        setLlmConfigured(Boolean(llm.configured));
      })
      .catch(() => {});
  }, [loadDatasets]);

  const pollJob = useCallback((jobId: string) => {
    pollTimer.current = setTimeout(async () => {
      try {
        const next = await api.getJob(jobId);
        setJob(next);
        if (next.status === "running" || next.status === "pending") {
          pollJob(jobId);
        }
      } catch {
        /* stop polling on error */
      }
    }, 1500);
  }, []);

  useEffect(() => {
    return () => {
      if (pollTimer.current) clearTimeout(pollTimer.current);
    };
  }, []);

  const handleUpload = async (file: File) => {
    setUploading(true);
    setError(null);
    try {
      const res = await api.uploadDataset(file);
      const summary: DatasetSummary = {
        dataset_id: res.dataset_id,
        filename: res.filename,
        profile: res.profile,
        created_at: Date.now() / 1000,
        cleaned: false,
      };
      setDatasets((prev) => [summary, ...prev.filter((d) => d.dataset_id !== summary.dataset_id)]);
      setSelected(summary);
      setJob(null);
      setActiveTab("overview");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleRun = async () => {
    if (!selected) return;
    setStarting(true);
    setError(null);
    try {
      const res = await api.startAnalysis(selected.dataset_id, objective);
      setJob(res.status);
      setActiveTab(objective.trim() ? "overview" : "cleaning");
      pollJob(res.job_id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start analysis.");
    } finally {
      setStarting(false);
    }
  };

  const handleRunFull = async () => {
    if (!selected) return;
    setRunningFull(true);
    setError(null);
    try {
      const res = await api.startAnalysis(selected.dataset_id, "");
      setJob(res.status);
      setActiveTab("cleaning");
      pollJob(res.job_id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start full analysis.");
    } finally {
      setRunningFull(false);
    }
  };

  const result = job?.result;
  const running = job?.status === "running" || job?.status === "pending";

  return (
    <div className="dashboard">
      <Navbar llmAvailable={llmConfigured} />

      <main className="dash-main">
        <div className="container dash-layout">
          {/* Sidebar */}
          <aside className="sidebar">
            <div className="card">
              <h3 style={{ margin: "0 0 12px", fontSize: 14 }}>Upload dataset</h3>
              <UploadZone onUpload={handleUpload} uploading={uploading} />
            </div>

            <div className="card">
              <div className="panel-header" style={{ marginBottom: 10 }}>
                <h3 style={{ margin: 0, fontSize: 14 }}>Datasets</h3>
                <span className="badge neutral">{datasets.length}</span>
              </div>
              <div className="dataset-list">
                {datasets.length === 0 && <p className="small muted">No datasets yet.</p>}
                {datasets.map((d) => (
                  <div
                    key={d.dataset_id}
                    className={`dataset-item ${selected?.dataset_id === d.dataset_id ? "active" : ""}`}
                    onClick={() => {
                      setSelected(d);
                      setJob(null);
                      setActiveTab("overview");
                    }}
                  >
                    <span className="name">{d.filename}</span>
                    <span className="small muted">
                      {d.profile.rows} rows · {d.profile.columns} cols
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </aside>

          {/* Main */}
          <section>
            {error && (
              <div className="callout error" style={{ marginBottom: 16 }}>
                {error}
                <button className="btn btn-sm btn-secondary" style={{ marginLeft: 12 }} onClick={() => setError(null)}>
                  Dismiss
                </button>
              </div>
            )}

            {!selected ? (
              <div className="card empty-state">
                <div className="big">📊</div>
                <h3>Welcome to the Autonomous Data Analyst</h3>
                <p className="muted">Upload a CSV or Excel dataset to begin.</p>
              </div>
            ) : (
              <>
                {/* Header */}
                <div className="card" style={{ marginBottom: 20 }}>
                  <div className="panel-header">
                    <div>
                      <h2 style={{ margin: 0, fontSize: 20, wordBreak: "break-all" }}>{selected.filename}</h2>
                      <span className="small muted mono">{selected.dataset_id}</span>
                    </div>
                    {job && <StatusBadge status={job.status} />}
                  </div>

                  <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>
                    <input
                      type="text"
                      value={objective}
                      onChange={(e) => setObjective(e.target.value)}
                      placeholder="Ask a question, e.g. 'How many customers are in the dataset?'"
                      style={{
                        flex: 1,
                        minWidth: 220,
                        padding: "10px 14px",
                        borderRadius: 10,
                        border: "1px solid var(--border)",
                        fontSize: 14,
                      }}
                    />
                    <button className="btn btn-primary" onClick={handleRun} disabled={running || starting}>
                      {starting ? "Working…" : running ? "Analyzing…" : "Ask"}
                    </button>
                  </div>

                  {job && (running || job.status === "completed") && (
                    <div>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${job.progress}%` }} />
                      </div>
                      <div className="small muted" style={{ marginTop: 6 }}>
                        {running ? `Step: ${job.current_step || "starting"}…` : "Analysis complete"}
                        {" · "}
                        {job.progress}%
                      </div>
                    </div>
                  )}

                  {job?.status === "failed" && (
                    <div className="callout error" style={{ marginTop: 12 }}>
                      Analysis failed: {typeof job.error === "string" ? job.error : job.error?.message}
                    </div>
                  )}
                </div>

                {/* Tabs */}
                <div className="section-tabs">
                  {TABS.map((tab) => (
                    <button
                      key={tab.id}
                      className={`tab ${activeTab === tab.id ? "active" : ""}`}
                      onClick={() => setActiveTab(tab.id)}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                {/* Tab content */}
                <div className="card">
                  {activeTab === "overview" && (
                    <OverviewView
                      result={result}
                      job={job}
                      dataset={selected}
                      onNavigate={setActiveTab}
                      onRunFull={handleRunFull}
                      runningFull={runningFull}
                    />
                  )}

                  {activeTab === "plan" &&
                    (result ? (
                      <PlanView result={result} />
                    ) : (
                      <EmptyTab message="Run an analysis to see the generated plan." />
                    ))}

                  {activeTab === "cleaning" &&
                    (result?.cleaning ? (
                      <CleaningSection report={result.cleaning} />
                    ) : (
                      <EmptyTab message="Cleaning results will appear here after analysis." />
                    ))}

                  {activeTab === "eda" &&
                    (result?.eda ? (
                      <EdaSection report={result.eda} />
                    ) : (
                      <EmptyTab message="Exploratory analysis results will appear here." />
                    ))}

                  {activeTab === "visualization" &&
                    (result?.charts?.length ? (
                      <VisualizationSection charts={result.charts} />
                    ) : (
                      <EmptyTab message="Interactive charts will appear here." />
                    ))}

                  {activeTab === "anomaly" &&
                    (result?.anomaly ? (
                      <AnomalySection report={result.anomaly} />
                    ) : (
                      <EmptyTab message="Anomaly detection results will appear here." />
                    ))}

                  {activeTab === "forecast" &&
                    (result?.forecast ? (
                      <ForecastSection report={result.forecast} />
                    ) : (
                      <EmptyTab message="Forecast results will appear here if a time series exists." />
                    ))}

                  {activeTab === "healing" && (
                    <SelfHealingLog events={job?.self_healing_log ?? result?.self_healing_log ?? []} />
                  )}

                  {activeTab === "reports" &&
                    (job ? (
                      <ReportsSection report={result?.report ?? null} jobId={job.job_id} />
                    ) : (
                      <EmptyTab message="Downloadable reports will appear here." />
                    ))}
                </div>

                {/* Limitations */}
                {result && result.limitations?.length > 0 && activeTab !== "overview" && (
                  <div className="callout warning" style={{ marginTop: 16 }}>
                    <strong>Limitations:</strong>
                    <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                      {result.limitations.map((l, i) => (
                        <li key={i}>{l}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}

function EmptyTab({ message }: { message: string }) {
  return (
    <div className="empty-state" style={{ padding: "40px 16px" }}>
      <p>{message}</p>
    </div>
  );
}

function PlanView({ result }: { result: NonNullable<Job["result"]> }) {
  const plan = result.plan;
  if (!plan) return <EmptyTab message="No plan available." />;

  return (
    <div>
      <div className="callout info" style={{ marginBottom: 16 }}>
        <strong>Objective:</strong> {plan.objective}
      </div>
      <p className="small muted">{plan.reasoning}</p>

      <div style={{ marginTop: 16 }}>
        {plan.plan.map((step) => (
          <div key={step.step} style={{ display: "flex", gap: 12, padding: "10px 0", borderBottom: "1px solid var(--border)" }}>
            <span
              className={`badge ${step.skip ? "skipped" : "neutral"}`}
              style={{ alignSelf: "flex-start", minWidth: 90, justifyContent: "center" }}
            >
              {step.step}
            </span>
            <div>
              <strong>{step.title}</strong>
              <p className="small muted" style={{ margin: "4px 0 0" }}>
                {step.description}
              </p>
            </div>
          </div>
        ))}
      </div>

      <p className="small muted" style={{ marginTop: 12 }}>
        {plan.llm_available ? `LLM model: ${plan.llm_model}` : "Deterministic plan (LLM unavailable)."}
      </p>
    </div>
  );
}
