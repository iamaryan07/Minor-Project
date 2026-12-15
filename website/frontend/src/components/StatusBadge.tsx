"use client";

export type BadgeVariant = "completed" | "running" | "pending" | "failed" | "skipped" | "neutral" | "ok";

const LABELS: Record<string, string> = {
  completed: "Completed",
  running: "Running",
  pending: "Pending",
  failed: "Failed",
  skipped: "Skipped",
  neutral: "Idle",
  ok: "Healthy",
};

export default function StatusBadge({ status }: { status: string }) {
  const label = LABELS[status] || status;
  return <span className={`badge ${status}`}>{label}</span>;
}
