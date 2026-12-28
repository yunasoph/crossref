"use client";

import type { ServiceStatus } from "@/lib/client";
import { formatMs } from "@/lib/format";

interface EngineHealthPillProps {
  status: ServiceStatus;
  onRefresh: () => void;
}

export function EngineHealthPill({ status, onRefresh }: EngineHealthPillProps) {
  let label = "Waking API…";
  let color = "var(--warn)";
  if (status.connection === "online") {
    label = "Engine Ready";
    color = "var(--ok)";
  } else if (status.connection === "limited") {
    label = "Standby";
    color = "var(--warn)";
  } else if (status.connection === "offline") {
    label = "Offline";
    color = "var(--err)";
  }

  const tooltip =
    status.connection === "online"
      ? `DB connected${status.dbLatencyMs ? ` (${formatMs(status.dbLatencyMs)})` : ""} · ONNX ${status.onnxReady ? "ready" : "pending"} · Storage ${status.storageReady ? "ready" : "unconfigured"}. Click to refresh.`
      : `Service status: ${label}. Click to refresh.`;

  return (
    <button
      type="button"
      suppressHydrationWarning
      onClick={onRefresh}
      title={tooltip}
      aria-label={`Service status: ${label}. Click to refresh.`}
      className="cr-control inline-flex items-center gap-2 text-[12.5px] font-medium text-[var(--mute)]"
    >
      <span
        aria-hidden="true"
        className={`h-[7px] w-[7px] rounded-full ${status.connection === "connecting" ? "animate-pulse" : ""}`}
        style={{ backgroundColor: color }}
      />
      <span>{label}</span>
    </button>
  );
}
