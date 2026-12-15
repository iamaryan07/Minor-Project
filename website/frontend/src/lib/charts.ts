// Converts backend chart specs into Plotly data/layout objects.
// Chart text/axis colors are set for the dark theme.

import type { ChartSpec } from "./types";

export interface PlotlyPayload {
  data: unknown[];
  layout: Record<string, unknown>;
  config: Record<string, unknown>;
}

const COLORS = ["#5b8cff", "#34d399", "#fbbf24", "#f87171", "#a78bfa", "#38bdf8"];

const FONT_COLOR = "#e7edf6";
const AXIS_COLOR = "#8fa0b8";
const GRID_COLOR = "rgba(148, 163, 184, 0.14)";

function axisStyle(title?: string): Record<string, unknown> {
  return {
    title: title ? { text: title, font: { color: AXIS_COLOR, size: 11 } } : undefined,
    gridcolor: GRID_COLOR,
    zerolinecolor: GRID_COLOR,
    tickfont: { color: AXIS_COLOR },
    automargin: true,
  };
}

function baseLayout(spec: ChartSpec): Record<string, unknown> {
  return {
    title: { text: spec.title, font: { size: 14, color: FONT_COLOR } },
    margin: { l: 50, r: 20, t: 44, b: 52 },
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { family: "Inter, system-ui, sans-serif", size: 11, color: FONT_COLOR },
    xaxis: axisStyle(spec.x_label),
    yaxis: axisStyle(spec.y_label),
  };
}

const CONFIG = { responsive: true, displaylogo: false };

export function chartSpecToPlotly(spec: ChartSpec): PlotlyPayload {
  const data = spec.data as Record<string, unknown>;

  switch (spec.type) {
    case "histogram":
      return {
        data: [
          {
            type: "bar",
            x: data.x as number[],
            y: data.y as number[],
            marker: { color: COLORS[0] },
            hovertemplate: "%{x}: %{y}",
          },
        ],
        layout: { ...baseLayout(spec), bargap: 0.05 },
        config: CONFIG,
      };
    case "bar":
      return {
        data: [
          {
            type: "bar",
            x: data.x as unknown[],
            y: data.y as number[],
            marker: { color: COLORS[0] },
          },
        ],
        layout: { ...baseLayout(spec), bargap: 0.3 },
        config: CONFIG,
      };
    case "scatter":
      return {
        data: [
          {
            type: "scatter",
            mode: "markers",
            x: data.x as number[],
            y: data.y as number[],
            marker: { color: COLORS[0], size: 7, opacity: 0.7 },
          },
        ],
        layout: baseLayout(spec),
        config: CONFIG,
      };
    case "line":
      return {
        data: [
          {
            type: "scatter",
            mode: "lines",
            x: data.x as unknown[],
            y: data.y as number[],
            line: { color: COLORS[0], width: 2 },
          },
        ],
        layout: baseLayout(spec),
        config: CONFIG,
      };
    case "heatmap": {
      const columns = data.columns as string[];
      const values = data.values as number[][];
      return {
        data: [
          {
            type: "heatmap",
            z: values,
            x: columns,
            y: columns,
            colorscale: "RdBu",
            zmin: -1,
            zmax: 1,
            colorbar: { thickness: 12, tickfont: { color: AXIS_COLOR } },
          },
        ],
        layout: {
          ...baseLayout(spec),
          xaxis: axisStyle(),
          yaxis: axisStyle(),
        },
        config: CONFIG,
      };
    }
    default:
      return { data: [], layout: baseLayout(spec), config: CONFIG };
  }
}

export function forecastTraces(forecast: {
  historical?: { t: string; y: number }[];
  forecast?: { t: string; y: number }[];
}): PlotlyPayload {
  const traces: unknown[] = [];
  if (forecast.historical?.length) {
    traces.push({
      type: "scatter",
      mode: "lines",
      name: "Historical",
      x: forecast.historical.map((p) => p.t),
      y: forecast.historical.map((p) => p.y),
      line: { color: COLORS[0], width: 2 },
    });
  }
  if (forecast.forecast?.length) {
    const combined = [
      ...(forecast.historical?.length ? [forecast.historical[forecast.historical.length - 1]] : []),
      ...forecast.forecast,
    ];
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: "Forecast",
      x: combined.map((p) => p.t),
      y: combined.map((p) => p.y),
      line: { color: COLORS[2], width: 2, dash: "dash" },
    });
  }
  return {
    data: traces,
    layout: {
      title: { text: "Forecast", font: { size: 14, color: FONT_COLOR } },
      margin: { l: 50, r: 20, t: 44, b: 52 },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
      font: { family: "Inter, system-ui, sans-serif", size: 11, color: FONT_COLOR },
      xaxis: axisStyle(),
      yaxis: axisStyle(),
      legend: { font: { color: FONT_COLOR } },
    },
    config: CONFIG,
  };
}
