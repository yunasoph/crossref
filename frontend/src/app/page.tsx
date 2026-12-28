"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { NewWorkspaceModal } from "@/components/NewWorkspaceModal";
import {
  client,
  type RetrievalMode,
  type ServiceStatus,
  type Workspace,
} from "@/lib/client";

const MODES: Array<{ id: RetrievalMode; label: string }> = [
  { id: "hybrid_rrf_rerank", label: "Hybrid + rerank" },
  { id: "hybrid_rrf", label: "Hybrid" },
  { id: "vector_only", label: "Meaning only" },
  { id: "lexical_only", label: "Keywords only" },
];

const STATUS_META: Record<ServiceStatus["connection"], { label: string; color: string }> = {
  connecting: { label: "Checking", color: "var(--warn)" },
  online: { label: "Online", color: "var(--ok)" },
  limited: { label: "Standby", color: "var(--warn)" },
  offline: { label: "Offline", color: "var(--err)" },
};

const PHASE_LABELS: Record<Workspace["phase"], string> = {
  queued: "Queued for indexing",
  indexing: "Indexing",
  ready: "Ready",
  failed: "Indexing failed",
};

const HEATMAP_HEIGHTS = [
  16, 22, 18, 28, 34, 24, 15, 20, 30, 42, 36, 26, 18, 24, 32, 22, 19, 27, 38, 44,
  30, 21, 17, 25, 33, 29, 20, 16, 23, 35, 28, 19, 24, 31, 22, 18, 26, 36, 25, 20,
  15, 22,
];

export default function HomePage() {
  const searchInputRef = useRef<HTMLInputElement>(null);
  const [status, setStatus] = useState<ServiceStatus>({
    connection: "connecting",
    ready: false,
  });
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [selectedSlug, setSelectedSlug] = useState<string>("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rrf_rerank");
  const [query, setQuery] = useState("");
  const [note, setNote] = useState("");
  const [modalOpen, setModalOpen] = useState(false);

  const loadWorkspaceState = useCallback(async () => {
    setStatus({ connection: "connecting", ready: false });
    const nextStatus = await client.getStatus();
    setStatus(nextStatus);

    if (!nextStatus.ready) {
      setWorkspaces([]);
      setSelectedSlug("");
      return;
    }

    try {
      const items = await client.listWorkspaces();
      setWorkspaces(items);
      setSelectedSlug((prev) => {
        if (prev && items.some((w) => w.slug === prev)) return prev;
        return items[0]?.slug ?? "";
      });
    } catch {
      setWorkspaces([]);
    }
  }, []);

  useEffect(() => {
    void loadWorkspaceState();
  }, [loadWorkspaceState]);

  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      const tag = (document.activeElement?.tagName ?? "").toUpperCase();
      if (e.key === "/" && !/INPUT|SELECT|TEXTAREA/.test(tag) && !modalOpen) {
        e.preventDefault();
        searchInputRef.current?.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [modalOpen]);

  const activeWorkspace = workspaces.find((w) => w.slug === selectedSlug) ?? null;
  const statusMeta = STATUS_META[status.connection];

  function handleSearchSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) return;
    if (!activeWorkspace) {
      setNote("Create a workspace to start searching.");
      return;
    }
    setNote(
      activeWorkspace.phase === "ready"
        ? "Search results appear here."
        : "This workspace is still waiting to be indexed.",
    );
  }

  function handleWorkspaceCreated(workspace: Workspace) {
    setModalOpen(false);
    setWorkspaces((prev) => [workspace, ...prev.filter((w) => w.slug !== workspace.slug)]);
    setSelectedSlug(workspace.slug);
    setNote(`Added “${workspace.title}”.`);
  }

  const companionLabel = activeWorkspace?.companions.length
    ? activeWorkspace.companions.map((c) => (c === "code" ? "Code" : "Slides")).join(" · ")
    : "Linked source";

  return (
    <main className="cr-shell">
      <header className="flex flex-wrap items-center gap-[10px]">
        <b className="mr-auto text-[20px] font-bold tracking-[-0.03em] text-[var(--ink)]">
          CrossRef
        </b>

        <select
          aria-label="Workspace"
          value={selectedSlug}
          disabled={workspaces.length === 0}
          suppressHydrationWarning
          onChange={(e) => {
            setSelectedSlug(e.target.value);
            setNote("");
          }}
          className="cr-control max-w-full text-[13.5px]"
        >
          {workspaces.length === 0 ? (
            <option value="">No workspaces</option>
          ) : (
            workspaces.map((ws) => (
              <option key={ws.id} value={ws.slug}>
                {ws.title}
              </option>
            ))
          )}
        </select>

        <button
          type="button"
          suppressHydrationWarning
          onClick={() => void loadWorkspaceState()}
          aria-label={`Service status: ${statusMeta.label}. Click to refresh.`}
          className="cr-control inline-flex items-center gap-2 text-[13px] text-[var(--mute)]"
        >
          <span
            aria-hidden="true"
            className="h-[7px] w-[7px] rounded-full"
            style={{ backgroundColor: statusMeta.color }}
          />
          <span>{statusMeta.label}</span>
        </button>

        <button
          type="button"
          suppressHydrationWarning
          onClick={() => setModalOpen(true)}
          className="cr-control text-[13.5px]"
        >
          New workspace
        </button>
      </header>

      <h1 className="mx-0 mb-[18px] mt-10 max-w-[18ch] text-[clamp(28px,4.5vw,46px)] font-bold leading-[1.08] tracking-[-0.035em] text-[var(--ink)]">
        Find where it&apos;s explained and where it&apos;s built.
      </h1>

      <form className="cr-search" suppressHydrationWarning onSubmit={handleSearchSubmit}>
        <input
          ref={searchInputRef}
          aria-label="Question"
          suppressHydrationWarning
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask about the talk or the code (press /)"
        />
        <button type="submit" suppressHydrationWarning className="cr-primary">
          Search
        </button>
      </form>

      <div className="my-[12px] flex flex-wrap items-center gap-2">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Retrieval mode">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              suppressHydrationWarning
              className="cr-seg-btn"
              aria-pressed={mode === m.id}
              onClick={() => setMode(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>

        <span
          className="tabular-nums ml-auto text-[13px] text-[var(--mute)]"
          aria-live="polite"
        >
          {note}
        </span>
      </div>

      <section className="cr-stage">
        <article className="cr-pane cr-pane-video">
          <div className="flex aspect-video flex-col justify-end bg-[#20233a] p-5 text-white">
            <strong className="text-[22px] font-semibold leading-[1.2]">
              {activeWorkspace ? activeWorkspace.title : "Ready for your first talk"}
            </strong>
            <span className="mt-1 text-[13px] opacity-65">
              {activeWorkspace
                ? activeWorkspace.stageNote || PHASE_LABELS[activeWorkspace.phase]
                : "Select or create a workspace to index a talk."}
            </span>
          </div>

          <div className="px-[14px] py-3">
            <div className="mb-2 flex items-center justify-between gap-2 text-[13px] text-[var(--mute)]">
              <button
                type="button"
                disabled
                suppressHydrationWarning
                className="cr-control text-[13px]"
              >
                Play
              </button>
              <span className="italic opacity-85">Timeline heatmap fills after indexing</span>
            </div>
            <div className="flex h-[44px] items-end gap-[2px]" aria-hidden="true">
              {HEATMAP_HEIGHTS.map((height, idx) => (
                <div
                  key={idx}
                  className="min-w-0 flex-1 rounded-[2px] opacity-20"
                  style={{
                    height: `${height}%`,
                    backgroundColor: "var(--vid)",
                  }}
                />
              ))}
            </div>
          </div>

          <p className="m-0 px-4 pb-4 text-[15px] text-[var(--mute)]">
            {activeWorkspace
              ? `Status: ${PHASE_LABELS[activeWorkspace.phase]}`
              : "Spoken moments and visual frames align here once a workspace is added."}
          </p>
        </article>

        <div className="cr-knot" aria-hidden="true">
          <div>{activeWorkspace?.companions.length ? "Linked" : "Idle"}</div>
        </div>

        <article className="cr-pane cr-pane-source">
          <div className="border-b border-[var(--line)] px-4 py-3 font-mono text-[13px] font-semibold text-[var(--ink)]">
            {companionLabel}
          </div>
          <div className="flex h-[360px] flex-col justify-center bg-[var(--sunk)] px-6 text-[14px] text-[var(--mute)]">
            {activeWorkspace && activeWorkspace.companions.length > 0 ? (
              <div className="space-y-2">
                <p className="m-0 font-medium text-[var(--ink)]">
                  {activeWorkspace.companions.length} companion{" "}
                  {activeWorkspace.companions.length === 1 ? "source" : "sources"} attached
                </p>
                <p className="m-0 font-mono text-[12.5px]">
                  {activeWorkspace.companions
                    .map((c) => (c === "code" ? "repository" : "pdf"))
                    .join(", ")}
                </p>
              </div>
            ) : (
              <p className="m-0 max-w-[34ch]">
                Attach a repository or PDF to follow along with the talk.
              </p>
            )}
          </div>
        </article>
      </section>

      {modalOpen && (
        <NewWorkspaceModal
          open={modalOpen}
          onClose={() => setModalOpen(false)}
          onCreated={handleWorkspaceCreated}
        />
      )}
    </main>
  );
}
