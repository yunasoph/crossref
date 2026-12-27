"use client";

import type { HealthResponse } from "@/lib/api";

export type HealthState =
  | { phase: "loading" }
  | { phase: "ready"; data: HealthResponse }
  | { phase: "error"; message: string };

interface EngineHealthPillProps {
  state: HealthState;
  onRefresh: () => void;
}

export function EngineHealthPill({ state, onRefresh }: EngineHealthPillProps) {
  let label = "Waking API...";
  let dotColor = "var(--warn)";
  let detail: string | null = null;

  if (state.phase === "ready") {
    const { data } = state;
    if (data.db_connected) {
      label = "Engine Ready";
      dotColor = "var(--ok)";
      if (data.db_latency_ms !== null) {
        detail = `${Math.round(data.db_latency_ms)} ms`;
      }
    } else if (data.db_status === "unconfigured") {
      label = "API Online · DB Unconfigured";
      dotColor = "var(--warn)";
    } else {
      label = "API Online · DB Error";
      dotColor = "var(--err)";
    }
  } else if (state.phase === "error") {
    label = "API Unreachable";
    dotColor = "var(--err)";
  }

  return (
    <button
      type="button"
      onClick={onRefresh}
      title="Click to re-check /api/v1/health"
      className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3 py-1.5 text-[13px] font-medium text-[var(--ink)] transition-colors hover:border-[var(--code)]"
    >
      <span
        aria-hidden="true"
        className="h-2 w-2 rounded-full"
        style={{
          backgroundColor: dotColor,
          boxShadow: state.phase === "loading" ? `0 0 0 3px color-mix(in srgb, ${dotColor} 25%, transparent)` : "none",
        }}
      />
      <span>{label}</span>
      {detail && (
        <span className="tabular-nums font-mono text-[11.5px] text-[var(--mute)]">{detail}</span>
      )}
    </button>
  );
}
