"use client";

import type { DatasetProfile } from "@/lib/types";

export default function DatasetOverview({ profile }: { profile: DatasetProfile }) {
  if (!profile) return null;

  const stats = [
    { label: "Rows", value: profile.rows.toLocaleString() },
    { label: "Columns", value: profile.columns.toLocaleString() },
    { label: "Missing values", value: profile.total_missing.toLocaleString() },
    { label: "Duplicate rows", value: profile.duplicate_rows.toLocaleString() },
  ];

  return (
    <div>
      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        {stats.map((s) => (
          <div className="stat" key={s.label}>
            <div className="value">{s.value}</div>
            <div className="label">{s.label}</div>
          </div>
        ))}
      </div>

      <h4 style={{ margin: "0 0 8px" }}>Column overview</h4>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Column</th>
              <th>Type</th>
              <th>Missing</th>
              <th>Unique</th>
              <th>Details</th>
            </tr>
          </thead>
          <tbody>
            {profile.column_details.map((col) => (
              <tr key={col.name}>
                <td className="mono">{col.name}</td>
                <td>
                  <span className="badge neutral">{col.type}</span>
                </td>
                <td>
                  {col.missing}
                  {col.missing > 0 && (
                    <span className="muted"> ({col.missing_pct}%)</span>
                  )}
                </td>
                <td>{col.unique}</td>
                <td className="muted">
                  {col.type === "numeric" && col.mean != null
                    ? `mean ${Number(col.mean).toFixed(2)} · ${col.min} → ${col.max}`
                    : col.top_values?.length
                      ? `top: ${String(col.top_values[0].value)} (${col.top_values[0].count})`
                      : col.min != null
                        ? `${col.min} → ${col.max}`
                        : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h4 style={{ margin: "20px 0 8px" }}>Preview</h4>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              {profile.column_details.map((col) => (
                <th key={col.name}>{col.name}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {profile.preview.map((row, i) => (
              <tr key={i}>
                {profile.column_details.map((col) => (
                  <td key={col.name} className="muted">
                    {row[col.name] == null ? "—" : String(row[col.name])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
