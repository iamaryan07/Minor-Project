"use client";

import type { EdaReport } from "@/lib/types";

export default function EdaSection({ report }: { report: EdaReport }) {
  if (!report) {
    return <div className="callout warning">No EDA results available.</div>;
  }

  const { descriptive_stats, correlations, insights } = report;

  return (
    <div>
      <h4 style={{ margin: "0 0 8px" }}>Key insights</h4>
      {insights.length === 0 ? (
        <p className="muted">No insights were generated.</p>
      ) : (
        <ul className="insight-list">
          {insights.map((insight, i) => (
            <li key={i}>{insight}</li>
          ))}
        </ul>
      )}

      <h4 style={{ margin: "20px 0 8px" }}>Descriptive statistics</h4>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Column</th>
              <th>Count</th>
              <th>Mean</th>
              <th>Median</th>
              <th>Std</th>
              <th>Min</th>
              <th>Max</th>
              <th>Skew</th>
            </tr>
          </thead>
          <tbody>
            {descriptive_stats.map((row) => (
              <tr key={String(row.name)}>
                <td className="mono">{String(row.name)}</td>
                <td>{String(row.count)}</td>
                <td>{fmt(row.mean)}</td>
                <td>{fmt(row.median)}</td>
                <td>{fmt(row.std)}</td>
                <td>{fmt(row.min)}</td>
                <td>{fmt(row.max)}</td>
                <td>{fmt(row.skew)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {correlations.length > 0 && (
        <>
          <h4 style={{ margin: "20px 0 8px" }}>Strong correlations</h4>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature A</th>
                  <th>Feature B</th>
                  <th>r</th>
                  <th>Strength</th>
                </tr>
              </thead>
              <tbody>
                {correlations.map((c, i) => (
                  <tr key={i}>
                    <td className="mono">{c.x}</td>
                    <td className="mono">{c.y}</td>
                    <td>{c.correlation}</td>
                    <td>{c.strength}</td>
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

function fmt(v: unknown): string {
  if (v == null) return "—";
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(2) : String(v);
}
