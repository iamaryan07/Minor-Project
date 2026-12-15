"use client";

import type { CleaningReport } from "@/lib/types";

export default function CleaningSection({ report }: { report: CleaningReport }) {
  if (!report) {
    return <div className="callout warning">No cleaning report available.</div>;
  }

  const { original_shape, cleaned_shape, operations, duplicates, missing_values, dtype_issues } = report;

  return (
    <div>
      <div className="grid grid-3" style={{ marginBottom: 16 }}>
        <div className="stat">
          <div className="value">
            {original_shape[0]} → {cleaned_shape[0]}
          </div>
          <div className="label">Rows (before → after)</div>
        </div>
        <div className="stat">
          <div className="value">
            {duplicates.before} → {duplicates.after}
          </div>
          <div className="label">Duplicates removed</div>
        </div>
        <div className="stat">
          <div className="value">{operations.length}</div>
          <div className="label">Operations applied</div>
        </div>
      </div>

      <h4 style={{ margin: "0 0 8px" }}>Operations</h4>
      {operations.length === 0 ? (
        <p className="muted">No cleaning operations were required.</p>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Operation</th>
                <th>Column</th>
                <th>Affected</th>
              </tr>
            </thead>
            <tbody>
              {operations.map((op, i) => (
                <tr key={i}>
                  <td>{op.description}</td>
                  <td className="mono">{op.column || "—"}</td>
                  <td>{op.count ?? op.rows_removed ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {dtype_issues.length > 0 && (
        <>
          <h4 style={{ margin: "20px 0 8px" }}>Data-type issues fixed</h4>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Original dtype</th>
                  <th>Target type</th>
                  <th>Failed conversions</th>
                </tr>
              </thead>
              <tbody>
                {dtype_issues.map((issue, i) => (
                  <tr key={i}>
                    <td className="mono">{issue.column}</td>
                    <td className="mono">{issue.original_dtype}</td>
                    <td>{issue.target_type}</td>
                    <td>{issue.failed}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
