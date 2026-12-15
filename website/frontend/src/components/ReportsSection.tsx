"use client";

import type { ReportInfo } from "@/lib/types";
import { api } from "@/lib/api";

export default function ReportsSection({ report, jobId }: { report: ReportInfo | null; jobId: string }) {
  if (!report || !report.generated) {
    return (
      <div className="empty-state" style={{ padding: "32px 16px" }}>
        <div className="big">📄</div>
        <p>Report has not been generated yet.</p>
        {report?.error && <p className="small">{report.error}</p>}
      </div>
    );
  }

  const files = report.files || [];

  return (
    <div>
      {files.length === 0 ? (
        <p className="muted">No report files are available.</p>
      ) : (
        <div className="grid grid-2">
          {files.map((file) => (
            <div className="card" key={file.name} style={{ display: "flex", alignItems: "center", gap: 14 }}>
              <span style={{ fontSize: 26 }}>{file.name.endsWith(".pdf") ? "📕" : "📊"}</span>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div className="mono" style={{ fontWeight: 600, wordBreak: "break-all" }}>
                  {file.name}
                </div>
                <div className="small muted">{formatBytes(file.size)}</div>
              </div>
              <a
                className="btn btn-primary btn-sm"
                href={api.reportDownloadUrl(jobId, file.name)}
                target="_blank"
                rel="noreferrer"
                download
              >
                Download
              </a>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
