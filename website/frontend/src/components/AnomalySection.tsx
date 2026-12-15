"use client";

import type { AnomalyReport } from "@/lib/types";

export default function AnomalySection({ report }: { report: AnomalyReport }) {
  if (!report) {
    return <div className="callout warning">No anomaly report available.</div>;
  }

  const { method_description, summary, anomalies, methods_used, isolation_forest } = report;

  return (
    <div>
      <div className="callout info" style={{ marginBottom: 16 }}>
        {method_description}
      </div>

      <div className="grid grid-3" style={{ marginBottom: 16 }}>
        <div className="stat">
          <div className="value">{summary.total_anomalies}</div>
          <div className="label">Total anomalies</div>
        </div>
        <div className="stat">
          <div className="value">{summary.rows_analyzed.toLocaleString()}</div>
          <div className="label">Rows analyzed</div>
        </div>
        <div className="stat">
          <div className="value">{Object.keys(methods_used).join(", ") || "—"}</div>
          <div className="label">Methods used</div>
        </div>
      </div>

      {Object.keys(summary.per_column).length > 0 && (
        <>
          <h4 style={{ margin: "0 0 8px" }}>Per-column detection</h4>
          <div className="table-wrap" style={{ marginBottom: 20 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Method</th>
                  <th>Anomalies</th>
                  <th>Rationale</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(summary.per_column).map(([col, info]) => (
                  <tr key={col}>
                    <td className="mono">{col}</td>
                    <td className="mono">{info.method}</td>
                    <td>{info.count}</td>
                    <td className="muted small">{info.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {anomalies.length > 0 ? (
        <>
          <h4 style={{ margin: "0 0 8px" }}>Detected outliers</h4>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Row</th>
                  <th>Value</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {anomalies.map((a, i) => (
                  <tr key={i}>
                    <td className="mono">{a.column}</td>
                    <td>{a.index}</td>
                    <td>{a.value}</td>
                    <td className="muted small">{a.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p className="muted">No outliers were detected.</p>
      )}

      {isolation_forest && (isolation_forest.applied as boolean) && (
        <p className="small muted" style={{ marginTop: 16 }}>
          {String(isolation_forest.description)}
        </p>
      )}
    </div>
  );
}
