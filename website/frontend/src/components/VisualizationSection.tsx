"use client";

import PlotlyChart from "./PlotlyChart";
import { chartSpecToPlotly } from "@/lib/charts";
import type { ChartSpec } from "@/lib/types";

export default function VisualizationSection({ charts }: { charts: ChartSpec[] }) {
  if (!charts || charts.length === 0) {
    return <div className="callout warning">No visualizations were generated.</div>;
  }

  return (
    <div className="grid grid-2">
      {charts.map((chart) => {
        const payload = chartSpecToPlotly(chart);
        return (
          <div className="card" key={chart.id}>
            <PlotlyChart data={payload.data} layout={payload.layout} config={payload.config} />
            <p className="small muted" style={{ margin: "8px 0 0" }}>
              {chart.description}
            </p>
          </div>
        );
      })}
    </div>
  );
}
