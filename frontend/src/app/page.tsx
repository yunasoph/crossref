"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { AttachCompanionModal } from "@/components/AttachCompanionModal";
import { AuthModal } from "@/components/AuthModal";
import { CopilotDrawer } from "@/components/CopilotDrawer";
import { EngineHealthPill } from "@/components/EngineHealthPill";
import { FollowAlongPane } from "@/components/FollowAlongPane";
import {
  ActivityIcon,
  LayersIcon,
  LockIcon,
  MoonIcon,
  PlusIcon,
  SearchIcon,
  SparklesIcon,
  SunIcon,
  TrashIcon,
  UserIcon,
} from "@/components/icons";
import { NewWorkspaceModal } from "@/components/NewWorkspaceModal";
import { RetrievalXRayDrawer } from "@/components/RetrievalXRayDrawer";
import { SearchResultsSection } from "@/components/SearchResultsSection";
import { VideoStagePane } from "@/components/VideoStagePane";
import { VisualStoryboard } from "@/components/VisualStoryboard";
import { WaterfallModal } from "@/components/WaterfallModal";
import { useStudioState } from "@/hooks/useStudioState";
import {
  client,
  type CompanionSource,
  type CopilotDriftNote,
  type RetrievalMode,
  type SearchHit,
  type SearchOutcome,
  type SearchScope,
  type Workspace,
} from "@/lib/client";
import { formatMs } from "@/lib/format";

const MODES: Array<{ id: RetrievalMode; label: string }> = [
  { id: "hybrid_rrf_rerank", label: "Hybrid + rerank" },
  { id: "hybrid_rrf", label: "Hybrid" },
  { id: "vector_only", label: "Meaning only" },
  { id: "lexical_only", label: "Keywords only" },
  { id: "visual_only", label: "Visuals" },
];

const OPERATING_MODE_LABELS: Record<string, string> = {
  video_only: "Video Only",
  video_pdf: "Video + PDF",
  video_github: "Video + Code",
  video_both: "Video + PDF + Code",
};

export default function HomePage() {
  const studio = useStudioState();
  const searchInputRef = useRef<HTMLInputElement>(null);
  const suppressSlashUntilRef = useRef<number>(0);
  const searchAbortRef = useRef<AbortController | null>(null);

  const [mode, setMode] = useState<RetrievalMode>("hybrid_rrf_rerank");
  const [scope, setScope] = useState<SearchScope>("all");
  const [query, setQuery] = useState("");
  const [searchOutcome, setSearchOutcome] = useState<SearchOutcome | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [activeHitId, setActiveHitId] = useState<string | undefined>(undefined);
  const [statusNote, setStatusNote] = useState("");

  const [theme, setTheme] = useState<"system" | "light" | "dark">("system");
  const [newWsOpen, setNewWsOpen] = useState(false);
  const [attachOpen, setAttachOpen] = useState(false);
  const [authOpen, setAuthOpen] = useState(false);
  const [xrayOpen, setXrayOpen] = useState(false);
  const [waterfallOpen, setWaterfallOpen] = useState(false);
  const [copilotOpen, setCopilotOpen] = useState(false);

  // Sync manual theme override onto <html>.
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") {
      root.removeAttribute("data-theme");
    } else {
      root.setAttribute("data-theme", theme);
    }
  }, [theme]);

  // Clear search results when switching workspaces.
  useEffect(() => {
    setSearchOutcome(null);
    setSearchError(null);
    setActiveHitId(undefined);
    setStatusNote("");
  }, [studio.selectedSlug]);

  const anyOverlayOpen = newWsOpen || attachOpen || authOpen || xrayOpen || waterfallOpen || copilotOpen;

  // Global keyboard shortcuts: / (focus search without inserting "/"), Cmd/Ctrl+K, Cmd/Ctrl+J.
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchInputRef.current?.focus();
        searchInputRef.current?.select();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "j") {
        e.preventDefault();
        setCopilotOpen((prev) => !prev);
        return;
      }
      const tag = (document.activeElement?.tagName ?? "").toUpperCase();
      if (
        e.key === "/" &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !/INPUT|SELECT|TEXTAREA/.test(tag) &&
        !anyOverlayOpen
      ) {
        e.preventDefault();
        e.stopPropagation();
        suppressSlashUntilRef.current = performance.now() + 250;
        searchInputRef.current?.focus();
      }
    }
    function handleKeyUp(e: KeyboardEvent) {
      if (e.key === "/" && suppressSlashUntilRef.current > 0) {
        window.setTimeout(() => {
          suppressSlashUntilRef.current = 0;
        }, 0);
      }
    }
    window.addEventListener("keydown", handleKeyDown, { capture: true });
    window.addEventListener("keyup", handleKeyUp, { capture: true });
    return () => {
      window.removeEventListener("keydown", handleKeyDown, { capture: true });
      window.removeEventListener("keyup", handleKeyUp, { capture: true });
    };
  }, [anyOverlayOpen]);

  const runSearch = useCallback(
    async (
      qText: string,
      nextMode: RetrievalMode = mode,
      nextScope: SearchScope = scope,
    ) => {
      const trimmed = qText.trim();
      if (!trimmed) return;
      if (!studio.activeWorkspace) {
        setStatusNote("Create a workspace to start searching.");
        return;
      }
      if (studio.activeWorkspace.phase !== "ready") {
        setStatusNote("This workspace is still indexing.");
        return;
      }

      searchAbortRef.current?.abort();
      const ctrl = new AbortController();
      searchAbortRef.current = ctrl;
      setSearching(true);
      setSearchError(null);
      setStatusNote("Searching…");

      try {
        const result = await client.search(
          studio.activeWorkspace.slug,
          { query: trimmed, mode: nextMode, scope: nextScope, topK: 8, includeXRay: true },
          ctrl.signal,
        );
        setSearchOutcome(result);
        setStatusNote(
          `${formatMs(result.telemetry.totalMs)} total · ${formatMs(result.telemetry.rerankMs)} rerank${result.telemetry.cacheHit ? " · cached" : ""}`,
        );
      } catch (err) {
        if (!ctrl.signal.aborted) {
          setSearchError(err instanceof Error ? err.message : "Search failed.");
          setStatusNote("");
        }
      } finally {
        if (!ctrl.signal.aborted) setSearching(false);
      }
    },
    [mode, scope, studio.activeWorkspace],
  );

  function handleSearchSubmit(e: FormEvent) {
    e.preventDefault();
    void runSearch(query, mode, scope);
  }

  function handleJumpToHit(hit: SearchHit) {
    setActiveHitId(hit.id);
    if (hit.startSec !== undefined) {
      studio.seekTo(hit.startSec);
    } else if (hit.linkedVideoSec !== undefined) {
      studio.seekTo(hit.linkedVideoSec);
    }
    if (hit.modality === "github" && hit.sourceId && hit.locator) {
      studio.openCompanionTarget({
        sourceId: hit.sourceId,
        locator: hit.locator,
        kind: "code",
        highlightStart: hit.startPos,
        highlightEnd: hit.endPos,
      });
    } else if (hit.modality === "pdf" && hit.sourceId && hit.locator) {
      studio.openCompanionTarget({
        sourceId: hit.sourceId,
        locator: hit.locator,
        kind: "pdf",
        highlightStart: hit.startPos,
        highlightEnd: hit.endPos,
      });
    } else if (hit.linkedCompanions.length > 0) {
      const first = hit.linkedCompanions[0];
      studio.openCompanionTarget({
        sourceId: first.sourceId,
        locator: first.locator,
        kind: first.kind,
        highlightStart: first.startPos,
        highlightEnd: first.endPos,
      });
    }
  }

  function handleJumpToDrift(note: CopilotDriftNote) {
    studio.seekTo(note.timestampSec);
    const matching = studio.timeline?.driftAlerts.find(
      (d) => d.videoSymbol === note.videoSymbol && Math.abs(d.timestampSec - note.timestampSec) < 1,
    );
    if (matching) {
      studio.focusDriftAlert(matching);
    }
    setCopilotOpen(false);
  }

  function handleWorkspaceCreated(workspace: Workspace, jobId: string) {
    setNewWsOpen(false);
    studio.setWorkspaces((prev) => [workspace, ...prev.filter((w) => w.slug !== workspace.slug)]);
    studio.setSelectedSlug(workspace.slug);
    setStatusNote(`Indexing “${workspace.title}”…`);
    studio.watchJob(jobId, workspace.slug);
    setWaterfallOpen(true);
  }

  function handleCompanionAttached(companion: CompanionSource, jobId: string) {
    setAttachOpen(false);
    if (!studio.activeWorkspace) return;
    setStatusNote(`Aligning ${companion.title}…`);
    studio.watchJob(jobId, studio.activeWorkspace.slug);
    setWaterfallOpen(true);
  }

  const suggestionChips = useMemo(() => {
    const concepts = (studio.timeline?.chapters ?? []).flatMap((c) => c.keyConcepts);
    const unique = Array.from(new Set(concepts)).slice(0, 4);
    if (unique.length >= 2) return unique;
    if (studio.timeline?.driftAlerts.length) {
      return [
        studio.timeline.driftAlerts[0].currentSymbol ?? studio.timeline.driftAlerts[0].videoSymbol,
        "architecture diagram",
        "tail latency",
      ].filter(Boolean);
    }
    return [];
  }, [studio.timeline]);

  const knotLabel = useMemo(() => {
    if (studio.activeCodeCue) return `${Math.round(studio.activeCodeCue.score * 100)}% code`;
    if (studio.activePdfCue) return `${Math.round(studio.activePdfCue.score * 100)}% slide`;
    if (studio.timeline?.phase === "ready") return "Synced";
    if (studio.activeWorkspace?.phase === "indexing") return "Indexing";
    return "Idle";
  }, [studio.activeCodeCue, studio.activePdfCue, studio.timeline, studio.activeWorkspace]);

  const opModeBadge = studio.timeline
    ? OPERATING_MODE_LABELS[studio.timeline.operatingMode] ?? "Video Only"
    : null;

  const groupedWorkspaces = useMemo(() => {
    const personal = studio.workspaces.filter((w) => w.scope === "personal");
    const showcase = studio.workspaces.filter((w) => w.scope === "showcase");
    const community = studio.workspaces.filter((w) => w.scope === "community");
    return {
      personal,
      showcase,
      community,
      hasGroups: personal.length > 0 && (showcase.length > 0 || community.length > 0),
    };
  }, [studio.workspaces]);

  const userInitials = useMemo(() => {
    if (!studio.user?.displayName) return "";
    return studio.user.displayName
      .trim()
      .split(/\s+/)
      .slice(0, 2)
      .map((part) => part[0]?.toUpperCase() ?? "")
      .join("");
  }, [studio.user]);

  async function handleDeleteActiveWorkspace() {
    if (!studio.activeWorkspace?.canDelete) return;
    try {
      await studio.deleteWorkspaceBySlug(studio.activeWorkspace.slug);
      setStatusNote("Workspace deleted.");
    } catch (err) {
      setStatusNote(err instanceof Error ? err.message : "Could not delete workspace.");
    }
  }

  return (
    <main className="cr-shell">
      {/* Studio Top Bar */}
      <header className="flex flex-wrap items-center gap-2">
        <div className="mr-auto flex items-center gap-2.5">
          <b className="text-[20px] font-bold tracking-[-0.035em] text-[var(--ink)]">
            CrossRef
          </b>
          {opModeBadge && (
            <span className="cr-badge hidden sm:inline-flex">{opModeBadge}</span>
          )}
          {studio.activeWorkspace?.scope === "personal" && (
            <span className="cr-badge cr-badge-ok hidden items-center gap-1 sm:inline-flex">
              <LockIcon width={11} height={11} />
              <span>Private</span>
            </span>
          )}
        </div>

        <select
          aria-label="Workspace"
          value={studio.selectedSlug}
          disabled={studio.workspaces.length === 0}
          suppressHydrationWarning
          onChange={(e) => {
            studio.setSelectedSlug(e.target.value);
          }}
          className="cr-control max-w-[300px] truncate text-[13px] font-medium"
        >
          {studio.workspaces.length === 0 ? (
            <option value="">No workspaces</option>
          ) : groupedWorkspaces.hasGroups ? (
            <>
              <optgroup label="My Workspaces">
                {groupedWorkspaces.personal.map((ws) => (
                  <option key={ws.id} value={ws.slug}>
                    {ws.title}
                  </option>
                ))}
              </optgroup>
              {groupedWorkspaces.showcase.length > 0 && (
                <optgroup label="Public Showcase">
                  {groupedWorkspaces.showcase.map((ws) => (
                    <option key={ws.id} value={ws.slug}>
                      {ws.title}
                    </option>
                  ))}
                </optgroup>
              )}
              {groupedWorkspaces.community.length > 0 && (
                <optgroup label="Community">
                  {groupedWorkspaces.community.map((ws) => (
                    <option key={ws.id} value={ws.slug}>
                      {ws.title}
                    </option>
                  ))}
                </optgroup>
              )}
            </>
          ) : (
            studio.workspaces.map((ws) => (
              <option key={ws.id} value={ws.slug}>
                {ws.title}
              </option>
            ))
          )}
        </select>

        {studio.activeWorkspace?.canDelete && (
          <button
            type="button"
            onClick={() => void handleDeleteActiveWorkspace()}
            aria-label="Delete workspace"
            title="Delete this private workspace"
            className="cr-control inline-flex items-center gap-1 !px-2 text-[var(--err)]"
          >
            <TrashIcon width={14} height={14} />
            <span className="hidden lg:inline">Delete</span>
          </button>
        )}

        {studio.activeWorkspace && (
          <>
            <button
              type="button"
              onClick={() => setCopilotOpen(true)}
              className="cr-accent-btn inline-flex items-center gap-1.5"
              title="Open Two-Part AI Tutor (Ctrl/Cmd + J)"
            >
              <SparklesIcon width={14} height={14} />
              <span>AI Tutor</span>
            </button>

            <button
              type="button"
              onClick={() => setWaterfallOpen(true)}
              className="cr-control inline-flex items-center gap-1.5"
              title="Inspect GPU Fan-Out Waterfall trace"
            >
              <ActivityIcon width={14} height={14} />
              <span className="hidden sm:inline">Waterfall</span>
            </button>
          </>
        )}

        <EngineHealthPill
          status={studio.status}
          onRefresh={() => void studio.refreshHealthAndWorkspaces()}
        />

        <button
          type="button"
          onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          aria-label="Toggle color theme"
          className="cr-control inline-flex items-center justify-center !px-2"
          title="Toggle Light / Dark theme"
        >
          {theme === "dark" ? <SunIcon width={14} height={14} /> : <MoonIcon width={14} height={14} />}
        </button>

        {studio.user ? (
          <button
            type="button"
            onClick={() => void studio.signOut()}
            className="cr-control inline-flex items-center gap-1.5"
            title={`Signed in as ${studio.user.email} — click to sign out`}
          >
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-[var(--code)] text-[10px] font-bold text-white">
              {userInitials || "U"}
            </span>
            <span className="hidden max-w-[110px] truncate sm:inline">
              {studio.user.displayName}
            </span>
            <span className="text-[11.5px] text-[var(--mute)]">Sign out</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={() => setAuthOpen(true)}
            className="cr-control inline-flex items-center gap-1.5"
            title="Optional account for private workspaces and 3× daily quota"
          >
            <UserIcon width={14} height={14} />
            <span>Sign in</span>
          </button>
        )}

        <button
          type="button"
          suppressHydrationWarning
          onClick={() => setNewWsOpen(true)}
          className="cr-primary inline-flex items-center gap-1.5 !py-1.5 !text-[13px]"
        >
          <PlusIcon width={14} height={14} />
          <span>New workspace</span>
        </button>
      </header>

      {/* Compact Search Hero */}
      <div className="mt-6">
        <h1 className="mx-0 mb-3.5 mt-0 max-w-[24ch] text-[clamp(24px,3.2vw,34px)] font-bold leading-[1.1] tracking-[-0.03em] text-[var(--ink)]">
          Find where it&apos;s explained and where it&apos;s built.
        </h1>

        <form className="cr-search" suppressHydrationWarning onSubmit={handleSearchSubmit}>
          <SearchIcon width={17} height={17} className="shrink-0 text-[var(--mute)]" />
          <input
            ref={searchInputRef}
            aria-label="Question"
            suppressHydrationWarning
            value={query}
            onKeyDown={(e) => {
              if (e.key === "/" && performance.now() < suppressSlashUntilRef.current) {
                e.preventDefault();
              }
            }}
            onChange={(e) => {
              const next = e.target.value;
              if (
                performance.now() < suppressSlashUntilRef.current &&
                next.length === query.length + 1 &&
                next.endsWith("/")
              ) {
                suppressSlashUntilRef.current = 0;
                return;
              }
              setQuery(next);
            }}
            placeholder="Search spoken audio, diagrams, slides, or symbols (press /)"
          />
          <button
            type="submit"
            suppressHydrationWarning
            disabled={searching}
            className="cr-primary"
          >
            {searching ? "Searching…" : "Search"}
          </button>
        </form>

        <div className="mt-2.5 flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Retrieval mode">
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                suppressHydrationWarning
                className="cr-seg-btn"
                aria-pressed={mode === m.id}
                onClick={() => {
                  setMode(m.id);
                  if (query.trim() && studio.activeWorkspace?.phase === "ready") {
                    void runSearch(query, m.id, scope);
                  }
                }}
              >
                {m.label}
              </button>
            ))}
          </div>

          {suggestionChips.length > 0 && (
            <div className="hidden flex-wrap items-center gap-1.5 md:flex">
              {suggestionChips.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  onClick={() => {
                    setQuery(chip);
                    void runSearch(chip, mode, scope);
                  }}
                  className="cr-chip"
                >
                  {chip}
                </button>
              ))}
            </div>
          )}

          <div className="ml-auto flex items-center gap-2">
            {statusNote && (
              <span className="tabular-nums text-[12.5px] text-[var(--mute)]" aria-live="polite">
                {statusNote}
              </span>
            )}
            {searchOutcome && (
              <button
                type="button"
                onClick={() => setXrayOpen(true)}
                className="cr-control inline-flex items-center gap-1 !py-1 !text-[12px]"
              >
                <LayersIcon width={12} height={12} />
                <span>X-Ray</span>
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Synced Two-Pane Stage */}
      <section className="cr-stage">
        <VideoStagePane
          workspace={studio.activeWorkspace}
          timeline={studio.timeline}
          currentTimeSec={studio.currentTimeSec}
          setCurrentTimeSec={studio.setCurrentTimeSec}
          isPlaying={studio.isPlaying}
          setIsPlaying={studio.setIsPlaying}
          seekSignal={studio.seekSignal}
          seekTo={studio.seekTo}
          activeChapter={studio.activeChapter}
          activeKeyframe={studio.activeKeyframe}
          onDriftClick={studio.focusDriftAlert}
          onOpenWaterfall={() => setWaterfallOpen(true)}
        />

        <div className="cr-knot" aria-hidden="true">
          <div>{knotLabel}</div>
        </div>

        <FollowAlongPane
          timeline={studio.timeline}
          activeChapter={studio.activeChapter}
          activePdfCue={studio.activePdfCue}
          activeCodeCue={studio.activeCodeCue}
          manualTarget={studio.manualTarget}
          onSelectTarget={studio.openCompanionTarget}
          followAlongPaused={studio.followAlongPaused}
          onManualScroll={() => studio.setFollowAlongPaused(true)}
          onResumeSync={studio.resumeSync}
          activeDriftFocus={studio.activeDriftFocus}
          docCache={studio.docCache}
          loadingDocKey={studio.loadingDocKey}
          onSeekTo={studio.seekTo}
          onQuickSearch={(term) => {
            setQuery(term);
            void runSearch(term, mode, scope);
          }}
          onOpenAttach={() => setAttachOpen(true)}
        />
      </section>

      {/* Empty State Onboarding CTA */}
      {studio.status.ready && studio.workspaces.length === 0 && (
        <div className="mt-6 flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-dashed border-[var(--line)] bg-[var(--panel)] px-5 py-4">
          <div>
            <strong className="block text-[14.5px] text-[var(--ink)]">
              No workspaces indexed yet
            </strong>
            <span className="text-[13px] text-[var(--mute)]">
              Start with a YouTube link or upload an MP4/MP3 — optionally attach a PDF or GitHub repo now or later.
            </span>
          </div>
          <button
            type="button"
            onClick={() => setNewWsOpen(true)}
            className="cr-primary inline-flex items-center gap-1.5"
          >
            <PlusIcon width={14} height={14} />
            <span>Create your first workspace</span>
          </button>
        </div>
      )}

      {/* Search Results */}
      <SearchResultsSection
        outcome={searchOutcome}
        loading={searching}
        error={searchError}
        scope={scope}
        onScopeChange={(nextScope) => {
          setScope(nextScope);
          if (query.trim() && studio.activeWorkspace?.phase === "ready") {
            void runSearch(query, mode, nextScope);
          }
        }}
        activeHitId={activeHitId}
        onSelectHit={handleJumpToHit}
        onOpenXRay={() => setXrayOpen(true)}
      />

      {/* Visual Storyboard Strip */}
      {studio.timeline && (
        <VisualStoryboard
          frames={studio.timeline.keyframes}
          activeFrameId={studio.activeKeyframe?.id}
          onJumpToTime={studio.seekTo}
          onQuickSearch={(q) => {
            setQuery(q);
            void runSearch(q, mode, scope);
          }}
        />
      )}

      {/* Drawers & Modals */}
      <RetrievalXRayDrawer
        open={xrayOpen}
        onClose={() => setXrayOpen(false)}
        outcome={searchOutcome}
        loading={searching}
        mode={mode}
        onModeChange={(nextMode) => {
          setMode(nextMode);
          if (query.trim()) {
            void runSearch(query, nextMode, scope);
          }
        }}
        onJumpToHit={handleJumpToHit}
      />

      <CopilotDrawer
        open={copilotOpen}
        onClose={() => setCopilotOpen(false)}
        workspaceSlug={studio.selectedSlug}
        currentVideoSec={studio.currentTimeSec}
        onJumpToHit={(hit) => {
          handleJumpToHit(hit);
          setCopilotOpen(false);
        }}
        onJumpToDrift={handleJumpToDrift}
      />

      {waterfallOpen && (
        <WaterfallModal
          open={waterfallOpen}
          onClose={() => setWaterfallOpen(false)}
          trace={studio.trace}
          liveProgress={studio.liveJobProgress}
          liveSpans={studio.liveSpans}
        />
      )}

      {newWsOpen && (
        <NewWorkspaceModal
          open={newWsOpen}
          onClose={() => setNewWsOpen(false)}
          onCreated={handleWorkspaceCreated}
          user={studio.user}
          onRequestAuth={() => setAuthOpen(true)}
        />
      )}

      {authOpen && (
        <AuthModal
          open={authOpen}
          onClose={() => setAuthOpen(false)}
          onSignIn={studio.signIn}
          onSignUp={studio.signUp}
        />
      )}

      {attachOpen && studio.activeWorkspace && (
        <AttachCompanionModal
          open={attachOpen}
          workspaceSlug={studio.activeWorkspace.slug}
          onClose={() => setAttachOpen(false)}
          onAttached={handleCompanionAttached}
        />
      )}
    </main>
  );
}
