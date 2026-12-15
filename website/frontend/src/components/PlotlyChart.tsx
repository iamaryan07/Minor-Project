"use client";

import { useEffect, useRef } from "react";

interface PlotlyChartProps {
  data: unknown[];
  layout: Record<string, unknown>;
  config?: Record<string, unknown>;
  className?: string;
}

/**
 * Thin client-only Plotly renderer. Plotly is loaded lazily in the browser via
 * a dynamic import so it never runs on the server.
 */
export default function PlotlyChart({ data, layout, config, className }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let cancelled = false;
    let plotly: unknown = null;

    (async () => {
      try {
        // plotly.js-dist-min is a UMD bundle: in a bundler it exports via
        // `module.exports` (not `window.Plotly`), so read the module default.
        const module = (await import("plotly.js-dist-min")) as Record<string, unknown>;
        plotly = module?.default ?? (window as unknown as { Plotly: unknown }).Plotly;
        if (!plotly || cancelled || !containerRef.current) return;
        const Plotly = plotly as {
          newPlot: (el: HTMLElement, data: unknown[], layout: unknown, config: unknown) => void;
          react: (el: HTMLElement, data: unknown[], layout: unknown, config: unknown) => void;
          purge: (el: HTMLElement) => void;
        };
        Plotly.newPlot(
          containerRef.current,
          data,
          layout,
          config || { responsive: true, displaylogo: false },
        );
      } catch (error) {
        console.error("Failed to load Plotly:", error);
      }
    })();

    return () => {
      cancelled = true;
      if (plotly && containerRef.current) {
        try {
          (plotly as { purge: (el: HTMLElement) => void }).purge(containerRef.current);
        } catch {
          /* ignore */
        }
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [JSON.stringify(data), JSON.stringify(layout)]);

  return <div ref={containerRef} className={className || "chart"} />;
}
