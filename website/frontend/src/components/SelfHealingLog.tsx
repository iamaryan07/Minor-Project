"use client";

import type { HealingEvent } from "@/lib/types";

export default function SelfHealingLog({ events }: { events: HealingEvent[] }) {
  if (!events || events.length === 0) {
    return (
      <div className="empty-state" style={{ padding: "32px 16px" }}>
        <div className="big">🛡️</div>
        <p>No failures occurred — the self-healing agent was not triggered.</p>
      </div>
    );
  }

  return (
    <div>
      {events.map((event) => (
        <div className="healing-entry" key={event.event_id}>
          <div className="head">
            <strong className="mono small">#{event.event_id}</strong>
            <span className="badge neutral">{event.step}</span>
            <span className="badge neutral">{event.error_category}</span>
            <span className={`badge ${event.outcome === "resolved" ? "completed" : event.outcome === "degraded" ? "running" : "failed"}`}>
              {event.outcome}
            </span>
          </div>

          <p className="small muted" style={{ margin: "8px 0" }}>
            <strong>Error:</strong>{" "}
            {typeof event.error === "string" ? event.error : event.error.message}
          </p>

          <div className="small">
            <strong>Retrieved context</strong>{" "}
            <code>{event.retrieved_context.backend}</code>
            <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
              {event.retrieved_context.entries.map((entry) => (
                <li key={entry.id}>
                  {entry.title}{" "}
                  <span className="muted">(similarity {entry.similarity})</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="small" style={{ marginTop: 8 }}>
            <strong>Attempts</strong>
            <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
              {event.attempts.map((attempt, i) => (
                <li key={i}>
                  Attempt {attempt.attempt}: <code>{attempt.result}</code>
                  {attempt.fix_id ? ` · fix ${attempt.fix_id}` : ""}
                  {attempt.detail ? ` · ${attempt.detail}` : ""}
                </li>
              ))}
            </ul>
          </div>

          {event.applied_fixes.length > 0 && (
            <p className="small" style={{ margin: "8px 0 0" }}>
              <strong>Applied fixes:</strong> {event.applied_fixes.join(", ")}
              {event.llm_used ? " · LLM-assisted" : " · deterministic"}
            </p>
          )}
        </div>
      ))}
    </div>
  );
}
