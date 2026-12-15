"use client";

import PlotlyChart from "./PlotlyChart";
import { forecastTraces } from "@/lib/charts";
import type { ForecastReport } from "@/lib/types";

export default function ForecastSection({ report }: { report: ForecastReport }) {
  if (!report) {
    return <div className="callout warning">No forecast available.</div>;
  }

  if (!report.applicable) {
    return (
      <div className="callout warning">
        Forecasting was not applied: {report.reason || "no suitable time series."}
      </div>
    );
  }

  const payload = forecastTraces(report);

  return (
    <div>
      <div className="grid grid-3" style={{ marginBottom: 16 }}>
        <div className="stat">
          <div className="value">{report.method}</div>
          <div className="label">Method</div>
        </div>
        <div className="stat">
          <div className="value">{report.horizon}</div>
          <div className="label">Forecast horizon</div>
        </div>
        <div className="stat">
          <div className="value">
            {report.metrics?.r2 != null ? `R² ${report.metrics.r2}` : "—"}
          </div>
          <div className="label">Fit (in-sample)</div>
        </div>
      </div>

      <div className="card">
        <PlotlyChart data={payload.data} layout={payload.layout} config={payload.config} />
      </div>

      <h4 style={{ margin: "20px 0 8px" }}>Forecast values</h4>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Period</th>
              <th>Forecast</th>
            </tr>
          </thead>
          <tbody>
            {report.forecast?.map((point, i) => (
              <tr key={i}>
                <td className="mono">{point.t}</td>
                <td>{point.y}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {report.limitations && report.limitations.length > 0 && (
        <>
          <h4 style={{ margin: "20px 0 8px" }}>Limitations</h4>
          <ul className="insight-list">
            {report.limitations.map((l, i) => (
              <li key={i}>{l}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}
