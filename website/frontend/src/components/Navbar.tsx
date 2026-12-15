"use client";

import Link from "next/link";

interface NavbarProps {
  llmAvailable: boolean | null;
  onHome?: () => void;
}

export default function Navbar({ llmAvailable }: NavbarProps) {
  return (
    <header className="dash-nav">
      <div className="container">
        <Link href="/" className="brand">
          <span className="brand-mark">◈</span>
          <span className="brand-name">Autonomous Data Analyst</span>
        </Link>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span
            className={`badge ${llmAvailable ? "ok" : "neutral"}`}
            title={llmAvailable ? "Groq LLM is connected" : "LLM unavailable — deterministic mode"}
          >
            {llmAvailable ? "LLM connected" : "LLM offline"}
          </span>
        </div>
      </div>
    </header>
  );
}
