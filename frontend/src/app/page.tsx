"use client";

import { useCallback, useEffect, useState } from "react";
import { EngineHealthPill, type HealthState } from "@/components/EngineHealthPill";
import {
  API_BASE_URL,
  ApiError,
  fetchHealth,
  fetchWorkspaces,
  type WorkspaceSummary,
} from "@/lib/api";

type WorkspacesState =
  | { phase: "loading" }
  | { phase: "ready"; items: WorkspaceSummary[]; total: number }
  | { phase: "unconfigured"; message: string }
  | { phase: "error"; message: string };

function TelemetryRow({
  label,
  value,
  tone = "default",
}: {
  label: string;
  value: string;
  tone?: "default" | "ok" | "warn" | "err" | "code";
}) {
  const colorMap: Record<string, string> = {
    default: "var(--ink)",
    ok: "var(--ok)",
    warn: "var(--warn)",
    err: "var(--err)",
    code: "var(--code)",
  };

  return (
    <div className="flex items-center justify-between gap-4 border-b border-[var(--line)] py-2.5 last:border-b-0">
      <span className="text-[13.5px] text-[var(--mute)]">{label}</span>
      <span
        className="tabular-nums font-mono text-[12.5px] font-medium"
        style={{ color: colorMap[tone] }}
      >
        {value}
      </span>
    </div>
  );
}

export default function HomePage() {
  const [healthState, setHealthState] = useState<HealthState>({ phase: "loading" });
  const [workspacesState, setWorkspacesState] = useState<WorkspacesState>({ phase: "loading" });

  const loadDiagnostics = useCallback(async () => {
    setHealthState({ phase: "loading" });
    setWorkspacesState({ phase: "loading" });

    try {
      const health = await fetchHealth();
      setHealthState({ phase: "ready", data: health });

      if (!health.db_connected) {
        setWorkspacesState({
          phase: "unconfigured",
          message:
            health.db_status === "unconfigured"
              ? "Configure DATABASE_URL in .env and run migrations to list or create workspaces."
              : "Database connection failed. Verify Neon credentials and connectivity.",
        });
        return;
      }

      try {
        const res = await fetchWorkspaces();
        setWorkspacesState({ phase: "ready", items: res.workspaces, total: res.total });
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to load workspaces.";
        if (err instanceof ApiError && err.status === 503) {
          setWorkspacesState({ phase: "unconfigured", message });
        } else {
          setWorkspacesState({ phase: "error", message });
        }
      }
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : `Unable to reach ${API_BASE_URL}/api/v1/health`;
      setHealthState({ phase: "error", message });
      setWorkspacesState({
        phase: "error",
        message: `Gateway unreachable at ${API_BASE_URL}. Start FastAPI on port 8000 and retry.`,
      });
    }
  }, []);

  useEffect(() => {
    void loadDiagnostics();
  }, [loadDiagnostics]);

  const health = healthState.phase === "ready" ? healthState.data : null;

  return (
    <main className="mx-auto max-w-[1120px] px-5 py-6">
      <header className="flex flex-wrap items-center gap-3">
        <div className="mr-auto flex items-baseline gap-2.5">
          <span className="text-[20px] font-bold tracking-[-0.03em] text-[var(--ink)]">
            CrossRef
          </span>
          <span className="rounded-md border border-[var(--line)] bg-[var(--sunk)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--mute)]">
            Phase 1 · Foundation
          </span>
        </div>
        <EngineHealthPill state={healthState} onRefresh={() => void loadDiagnostics()} />
      </header>

      <section className="mt-10 max-w-[60ch]">
        <h1 className="m-0 text-[clamp(28px,4vw,42px)] font-bold leading-[1.08] tracking-[-0.035em] text-[var(--ink)]">
          Find where it&apos;s explained and where it&apos;s built.
        </h1>
        <p className="mt-3 text-[15.5px] text-[var(--mute)]">
          Foundation shell verifying live connectivity between the Next.js studio, the FastAPI
          gateway, Neon PostgreSQL with <code className="font-mono text-[13.5px]">pgvector</code>,
          and Cloudflare R2 presigned uploads.
        </p>
      </section>

      <section className="mt-7 grid grid-cols-1 gap-5 md:grid-cols-2">
        <article
          className="overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--panel)]"
          style={{ borderTop: "3px solid var(--vid)" }}
        >
          <div className="flex items-center justify-between border-b border-[var(--line)] px-4 py-3">
            <h2 className="m-0 text-[14px] font-semibold text-[var(--ink)]">
              Gateway Health Telemetry
            </h2>
            <span className="font-mono text-[11.5px] text-[var(--mute)]">GET /api/v1/health</span>
          </div>
          <div className="px-4 py-1.5">
            <TelemetryRow
              label="API Base URL"
              value={API_BASE_URL}
              tone="code"
            />
            <TelemetryRow
              label="Gateway Status"
              value={
                healthState.phase === "loading"
                  ? "checking..."
                  : healthState.phase === "error"
                    ? "unreachable"
                    : health!.status
              }
              tone={
                healthState.phase === "loading"
                  ? "warn"
                  : healthState.phase === "error"
                    ? "err"
                    : health!.status === "ok"
                      ? "ok"
                      : "warn"
              }
            />
            <TelemetryRow
              label="Neon PostgreSQL"
              value={
                health
                  ? health.db_connected
                    ? `connected (${health.db_latency_ms ?? 0} ms)`
                    : health.db_status
                  : "—"
              }
              tone={
                health
                  ? health.db_connected
                    ? "ok"
                    : health.db_status === "unconfigured"
                      ? "warn"
                      : "err"
                  : "default"
              }
            />
            <TelemetryRow
              label="pgvector Extension"
              value={health ? (health.pgvector_installed ? "installed" : "missing") : "—"}
              tone={health ? (health.pgvector_installed ? "ok" : "warn") : "default"}
            />
            <TelemetryRow
              label="Cloudflare R2 Presigner"
              value={health ? (health.r2_configured ? "configured" : "unconfigured") : "—"}
              tone={health ? (health.r2_configured ? "ok" : "warn") : "default"}
            />
            <TelemetryRow
              label="Cold Start Probe"
              value={health ? (health.cold_start ? "true (first hit)" : "false (warm)") : "—"}
            />
          </div>
        </article>

        <article
          className="overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--panel)]"
          style={{ borderTop: "3px solid var(--code)" }}
        >
          <div className="flex items-center justify-between border-b border-[var(--line)] px-4 py-3">
            <h2 className="m-0 text-[14px] font-semibold text-[var(--ink)]">
              Workspaces Registry
            </h2>
            <span className="font-mono text-[11.5px] text-[var(--mute)]">
              GET /api/v1/workspaces
            </span>
          </div>

          <div className="p-4">
            {workspacesState.phase === "loading" && (
              <p className="m-0 text-[14px] text-[var(--mute)]">Querying workspaces registry…</p>
            )}

            {workspacesState.phase === "unconfigured" && (
              <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3.5 text-[13.5px] text-[var(--mute)]">
                {workspacesState.message}
              </div>
            )}

            {workspacesState.phase === "error" && (
              <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3.5 text-[13.5px] text-[var(--err)]">
                {workspacesState.message}
              </div>
            )}

            {workspacesState.phase === "ready" && workspacesState.total === 0 && (
              <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3.5 text-[13.5px] text-[var(--mute)]">
                Database connected with <strong className="text-[var(--ink)]">0 workspaces</strong>.
                Ready for <code className="font-mono text-[12px]">POST /api/v1/workspaces</code>{" "}
                and Phase 2 ingestion.
              </div>
            )}

            {workspacesState.phase === "ready" && workspacesState.total > 0 && (
              <ul className="m-0 flex list-none flex-col gap-2 p-0">
                {workspacesState.items.map((ws) => (
                  <li
                    key={ws.id}
                    className="flex items-center justify-between gap-3 rounded-xl border border-[var(--line)] bg-[var(--sunk)] px-3.5 py-2.5"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-[14px] font-medium text-[var(--ink)]">
                        {ws.title}
                      </div>
                      <div className="truncate font-mono text-[11.5px] text-[var(--mute)]">
                        {ws.slug}
                        {ws.companion_types.length > 0
                          ? ` · ${ws.companion_types.join(" + ")}`
                          : " · video only"}
                      </div>
                    </div>
                    <span className="shrink-0 rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[var(--code)]">
                      {ws.status}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </article>
      </section>

      <footer className="mt-8 text-[13px] text-[var(--mute)]">
        Full synced video player, Follow-Along pane, Visual Storyboard, Retrieval X-Ray, GPU
        Waterfall, and Two-Part Copilot arrive in Phase 7.
      </footer>
    </main>
  );
}
