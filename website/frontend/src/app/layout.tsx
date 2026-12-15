import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Autonomous Data Analyst",
  description:
    "AI-powered data analysis with a self-healing agentic pipeline: cleaning, EDA, visualization, anomaly detection, forecasting and reports.",
  icons: { icon: "/favicon.svg" },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
