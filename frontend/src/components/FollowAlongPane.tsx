"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type {
  CompanionDocument,
  CompanionKind,
  DriftAlert,
  FollowAlongCue,
  SearchScope,
  WorkspaceTimeline,
} from "@/lib/client";
import type { ManualCompanionTarget } from "@/hooks/useStudioState";
import { formatClock, formatPct } from "@/lib/format";
import { tokenizeCodeLine } from "@/lib/syntax";
import { GeneratedSlideCard } from "./GeneratedSlideCard";
import {
  AlertIcon,
  CheckCircleIcon,
  CodeIcon,
  FileTextIcon,
  PlusIcon,
  RefreshIcon,
  SparklesIcon,
} from "./icons";

interface FollowAlongPaneProps {
  mode: "slides" | "repo";
  timeline: WorkspaceTimeline | null;
  activePdfCue: FollowAlongCue | null;
  activeCodeCue: FollowAlongCue | null;
  manualTarget: ManualCompanionTarget | null;
  onSelectTarget: (target: ManualCompanionTarget) => void;
  followAlongPaused: boolean;
  onManualScroll: () => void;
  onResumeSync: () => void;
  activeDriftFocus: DriftAlert | null;
  docCache: Record<string, CompanionDocument>;
  loadingDocKey: string | null;
  onSeekTo: (sec: number) => void;
  onOpenAttachKind: (kind: CompanionKind) => void;
  onGenerateSlides?: (regenerate?: boolean) => Promise<void>;
  generatingSlides?: boolean;
  slideGenError?: string | null;
  tutorOpen: boolean;
  onToggleTutor: () => void;
  onAskTutorAboutCurrent: (question: string, scope?: SearchScope) => void;
  showcaseSuggestion?: { slug: string; title: string } | null;
  onSelectShowcaseSlug?: (slug: string) => void;
}

const TOKEN_CLASS: Record<string, string> = {
  kw: "tok-kw",
  str: "tok-str",
  cmt: "tok-cmt",
  num: "tok-num",
  fn: "tok-fn",
  type: "tok-type",
};

function driftBadgeMeta(status: DriftAlert["status"]): {
  label: string;
  tone: string;
} {
  switch (status) {
    case "RENAMED_OR_MOVED":
      return { label: "Renamed / Moved", tone: "cr-badge-warn" };
    case "SIGNATURE_CHANGED":
      return { label: "Signature Changed", tone: "cr-badge-warn" };
    case "REMOVED":
      return { label: "Removed", tone: "cr-badge-err" };
    default:
      return { label: "Exact Match", tone: "cr-badge-ok" };
  }
}

export function FollowAlongPane({
  mode,
  timeline,
  activePdfCue,
  activeCodeCue,
  manualTarget,
  onSelectTarget,
  followAlongPaused,
  onManualScroll,
  onResumeSync,
  activeDriftFocus,
  docCache,
  loadingDocKey,
  onSeekTo,
  onOpenAttachKind,
  onGenerateSlides,
  generatingSlides = false,
  slideGenError = null,
  tutorOpen,
  onToggleTutor,
  onAskTutorAboutCurrent,
  showcaseSuggestion = null,
  onSelectShowcaseSlug,
}: FollowAlongPaneProps) {
  const [pdfZoomed, setPdfZoomed] = useState(false);
  const [showAllDrift, setShowAllDrift] = useState(false);
  const codePreRef = useRef<HTMLPreElement>(null);
  const autoScrollRef = useRef(false);

  const hasPdf = Boolean(timeline?.companions.some((c) => c.kind === "pdf"));
  const hasCode = Boolean(timeline?.companions.some((c) => c.kind === "code"));
  const aiDeckCompanion = useMemo(
    () => timeline?.companions.find((c) => c.kind === "pdf" && c.isAiGenerated) ?? null,
    [timeline],
  );

  useEffect(() => {
    setShowAllDrift(false);
    setPdfZoomed(false);
  }, [timeline?.slug, mode]);

  const codeFiles = useMemo(() => {
    if (!timeline) return [];
    const seen = new Map<string, { sourceId: string; locator: string }>();
    for (const c of timeline.followAlong) {
      if (c.kind === "code" && !seen.has(c.locator)) {
        seen.set(c.locator, { sourceId: c.sourceId, locator: c.locator });
      }
    }
    for (const d of timeline.driftAlerts) {
      if (d.currentLocator && !seen.has(d.currentLocator)) {
        seen.set(d.currentLocator, { sourceId: d.sourceId, locator: d.currentLocator });
      }
    }
    return Array.from(seen.values());
  }, [timeline]);

  const pdfPages = useMemo(() => {
    if (!timeline) return [];
    const seen = new Map<string, { sourceId: string; locator: string; page: number }>();
    for (const c of timeline.followAlong) {
      if (c.kind === "pdf" && !seen.has(c.locator)) {
        const pageNum = Number(c.locator.replace(/^page:/i, "")) || c.startPos || 1;
        seen.set(c.locator, { sourceId: c.sourceId, locator: c.locator, page: pageNum });
      }
    }
    if (aiDeckCompanion?.slideCount && aiDeckCompanion.slideCount > 0) {
      for (let i = 1; i <= aiDeckCompanion.slideCount; i += 1) {
        const loc = `page:${i}`;
        if (!seen.has(loc)) {
          seen.set(loc, { sourceId: aiDeckCompanion.id, locator: loc, page: i });
        }
      }
    }
    return Array.from(seen.values()).sort((a, b) => a.page - b.page);
  }, [timeline, aiDeckCompanion]);

  const activeCodeTarget = useMemo(() => {
    if (manualTarget?.kind === "code") return manualTarget;
    if (activeCodeCue) {
      return {
        sourceId: activeCodeCue.sourceId,
        locator: activeCodeCue.locator,
        kind: "code" as const,
        highlightStart: activeCodeCue.startPos,
        highlightEnd: activeCodeCue.endPos,
      };
    }
    if (codeFiles.length > 0) {
      return {
        sourceId: codeFiles[0].sourceId,
        locator: codeFiles[0].locator,
        kind: "code" as const,
      };
    }
    return null;
  }, [manualTarget, activeCodeCue, codeFiles]);

  const activePdfTarget = useMemo(() => {
    if (manualTarget?.kind === "pdf") return manualTarget;
    if (activePdfCue) {
      return {
        sourceId: activePdfCue.sourceId,
        locator: activePdfCue.locator,
        kind: "pdf" as const,
        highlightStart: activePdfCue.startPos,
        highlightEnd: activePdfCue.endPos,
      };
    }
    if (pdfPages.length > 0) {
      return {
        sourceId: pdfPages[0].sourceId,
        locator: pdfPages[0].locator,
        kind: "pdf" as const,
      };
    }
    return null;
  }, [manualTarget, activePdfCue, pdfPages]);

  const codeCacheKey =
    timeline && activeCodeTarget
      ? `${timeline.slug}::${activeCodeTarget.sourceId}::${activeCodeTarget.locator}`
      : null;
  const codeDoc = codeCacheKey ? docCache[codeCacheKey] ?? null : null;

  const pdfCacheKey =
    timeline && activePdfTarget
      ? `${timeline.slug}::${activePdfTarget.sourceId}::${activePdfTarget.locator}`
      : null;
  const pdfDoc = pdfCacheKey ? docCache[pdfCacheKey] ?? null : null;

  const hlStart = activeCodeTarget?.highlightStart ?? 0;
  const hlEnd = activeCodeTarget?.highlightEnd ?? 0;

  useEffect(() => {
    if (followAlongPaused || mode !== "repo" || !codePreRef.current || hlStart <= 0) return;
    const row = codePreRef.current.querySelector<HTMLDivElement>(`[data-line="${hlStart}"]`);
    if (row) {
      autoScrollRef.current = true;
      row.scrollIntoView({ behavior: "smooth", block: "center" });
      window.setTimeout(() => {
        autoScrollRef.current = false;
      }, 450);
    }
  }, [followAlongPaused, mode, hlStart, codeDoc?.locator]);

  const fileDriftAlerts = useMemo(() => {
    if (!timeline || !activeCodeTarget) return [];
    return timeline.driftAlerts.filter(
      (d) =>
        d.currentLocator === activeCodeTarget.locator ||
        d.videoFileHint === activeCodeTarget.locator,
    );
  }, [timeline, activeCodeTarget]);

  const bannerDrift =
    activeDriftFocus ??
    fileDriftAlerts.find((d) => d.status !== "EXACT_MATCH") ??
    fileDriftAlerts[0] ??
    null;

  const allNonExactDrift = useMemo(
    () => (timeline?.driftAlerts ?? []).filter((d) => d.status !== "EXACT_MATCH"),
    [timeline],
  );

  const currentPdfIdx = pdfPages.findIndex((p) => p.locator === activePdfTarget?.locator);
  const currentPdfNum = activePdfTarget
    ? activePdfTarget.locator.replace(/^page:/i, "")
    : "";

  const headerTitle =
    mode === "slides"
      ? hasPdf && currentPdfNum
        ? `Slide ${currentPdfNum}${pdfPages.length > 0 ? ` of ${pdfPages.length}` : ""}`
        : "Slides"
      : hasCode && activeCodeTarget
        ? `${activeCodeTarget.locator}${hlStart > 0 ? (hlEnd > hlStart ? ` · L${hlStart}–${hlEnd}` : ` · L${hlStart}`) : ""}`
        : "Repository";

  function handleExplainCurrent() {
    if (mode === "slides" && currentPdfNum) {
      const heading =
        pdfDoc?.generatedSlide?.title ?? pdfDoc?.chunks[0]?.titleOrSymbol ?? `Slide ${currentPdfNum}`;
      onAskTutorAboutCurrent(
        `Explain Slide ${currentPdfNum} (${heading}) clearly in plain language.`,
        "pdf",
      );
      return;
    }
    if (mode === "repo" && activeCodeTarget) {
      const lineRange = hlStart > 0 ? ` lines ${hlStart}-${hlEnd || hlStart}` : "";
      onAskTutorAboutCurrent(
        `Explain what ${activeCodeTarget.locator}${lineRange} does in simple terms and note if anything changed since the video.`,
        "github",
      );
    }
  }

  const isViewingAiSlide = Boolean(pdfDoc?.generatedSlide || (aiDeckCompanion && activePdfTarget?.sourceId === aiDeckCompanion.id));
  const canExplain = (mode === "slides" && hasPdf && Boolean(pdfDoc)) || (mode === "repo" && hasCode && Boolean(codeDoc));

  return (
    <article className="cr-pane cr-pane-source relative flex flex-col">
      {/* Focused Mode Header */}
      <div className="flex min-h-[46px] flex-wrap items-center justify-between gap-1.5 border-b border-[var(--line)] px-3 py-1.5">
        <div className="flex min-w-0 items-center gap-1.5">
          {mode === "slides" ? (
            <FileTextIcon width={14} height={14} className="shrink-0" style={{ color: "var(--pdf)" }} />
          ) : (
            <CodeIcon width={14} height={14} className="shrink-0" style={{ color: "var(--code)" }} />
          )}
          <span className="truncate font-mono text-[12px] font-semibold text-[var(--ink)]">
            {headerTitle}
          </span>
          {mode === "slides" && isViewingAiSlide && (
            <span className="hidden shrink-0 rounded-full border border-[color-mix(in_srgb,var(--pdf)_32%,var(--line))] bg-[color-mix(in_srgb,var(--pdf)_10%,var(--panel))] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--pdf)] sm:inline-flex">
              AI
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {canExplain && (
            <button
              type="button"
              onClick={handleExplainCurrent}
              className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-full border border-[color-mix(in_srgb,var(--code)_36%,var(--line))] bg-[color-mix(in_srgb,var(--code)_9%,var(--panel))] px-2.5 py-1 text-[11px] font-semibold text-[var(--code)] transition-colors hover:bg-[color-mix(in_srgb,var(--code)_15%,var(--panel))]"
            >
              <SparklesIcon width={11} height={11} />
              <span>{mode === "slides" ? "Explain slide" : "Explain code"}</span>
            </button>
          )}

          {mode === "slides" && aiDeckCompanion && onGenerateSlides && (
            <button
              type="button"
              disabled={generatingSlides}
              onClick={() => void onGenerateSlides(true)}
              className="cr-control inline-flex items-center gap-1 whitespace-nowrap !px-2 !py-1 !text-[11px]"
              title="Regenerate AI slides from the video transcript and visuals"
              aria-label="Regenerate slides"
            >
              <RefreshIcon width={11} height={11} className={generatingSlides ? "animate-spin" : ""} />
              {!tutorOpen && (
                <span className="hidden xl:inline">
                  {generatingSlides ? "Refreshing…" : "Regenerate"}
                </span>
              )}
            </button>
          )}

          <button
            type="button"
            aria-pressed={tutorOpen}
            onClick={onToggleTutor}
            className="cr-seg-btn inline-flex items-center gap-1 whitespace-nowrap !px-2 !py-1 !text-[11px]"
            title="Show or hide the non-blocking AI Tutor beside this view (Ctrl/Cmd + J)"
          >
            <SparklesIcon width={11} height={11} />
            <span className="hidden sm:inline">Tutor</span>
          </button>

          {timeline && (
            <button
              type="button"
              onClick={() => onOpenAttachKind(mode === "slides" ? "pdf" : "code")}
              className="cr-control inline-flex items-center gap-1 whitespace-nowrap !px-2 !py-1 !text-[11px]"
              title={mode === "slides" ? "Upload or link PDF slides" : "Attach a GitHub repository"}
              aria-label={mode === "slides" ? "Upload PDF slides" : "Attach GitHub repository"}
            >
              <PlusIcon width={11} height={11} />
              {!tutorOpen && (
                <span className="hidden md:inline">{mode === "slides" ? "PDF" : "Repo"}</span>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Sub-Toolbar for File / Slide Navigation */}
      {timeline && mode === "repo" && hasCode && codeFiles.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--elevated)] px-3.5 py-2 text-[12px]">
          <select
            aria-label="Select repository file"
            value={activeCodeTarget?.locator ?? ""}
            onChange={(e) => {
              const found = codeFiles.find((f) => f.locator === e.target.value);
              if (found) {
                onSelectTarget({
                  sourceId: found.sourceId,
                  locator: found.locator,
                  kind: "code",
                });
              }
            }}
            className="cr-control !py-0.5 !text-[11.5px] font-mono"
          >
            {codeFiles.map((f) => (
              <option key={f.locator} value={f.locator}>
                {f.locator}
              </option>
            ))}
          </select>

          <div className="flex items-center gap-1.5">
            {followAlongPaused && (
              <button
                type="button"
                onClick={onResumeSync}
                className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-full border border-[color-mix(in_srgb,var(--code)_38%,var(--line))] bg-[color-mix(in_srgb,var(--code)_11%,var(--panel))] px-2 py-0.5 text-[10.5px] font-semibold text-[var(--code)] transition-colors hover:bg-[color-mix(in_srgb,var(--code)_18%,var(--panel))]"
              >
                <RefreshIcon width={10} height={10} />
                <span>Resume Sync</span>
              </button>
            )}
            {allNonExactDrift.length > 0 && (
              <button
                type="button"
                onClick={() => setShowAllDrift((prev) => !prev)}
                className="cr-badge cr-badge-warn cursor-pointer"
              >
                <AlertIcon width={11} height={11} />
                <span>Drift ({allNonExactDrift.length})</span>
              </button>
            )}
          </div>
        </div>
      )}

      {timeline && mode === "slides" && hasPdf && pdfPages.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--elevated)] px-3.5 py-2 text-[11.5px]">
          <div className="flex min-w-0 items-center gap-2 overflow-x-auto">
            {activePdfCue ? (
              <span className="shrink-0 text-[var(--mute)]">
                <strong className="font-mono text-[var(--ink)]">
                  {formatClock(activePdfCue.startSec)}
                </strong>
                <span className="ml-1 text-[var(--ok)]">· {formatPct(activePdfCue.score)}</span>
              </span>
            ) : (
              <span className="shrink-0 text-[var(--mute)]">Slides</span>
            )}
            <div className="flex items-center gap-1" role="group" aria-label="Jump to slide">
              {pdfPages.map((p) => {
                const isActive = p.locator === activePdfTarget?.locator;
                return (
                  <button
                    key={p.locator}
                    type="button"
                    aria-pressed={isActive}
                    onClick={() =>
                      onSelectTarget({
                        sourceId: p.sourceId,
                        locator: p.locator,
                        kind: "pdf",
                      })
                    }
                    className={`cursor-pointer rounded-md border px-1.5 py-0.5 font-mono text-[10.5px] font-semibold tabular-nums transition-colors ${
                      isActive
                        ? "border-[var(--pdf)] bg-[color-mix(in_srgb,var(--pdf)_14%,var(--panel))] text-[var(--pdf)]"
                        : "border-[var(--line)] bg-[var(--panel)] text-[var(--mute)] hover:border-[var(--pdf)] hover:text-[var(--ink)]"
                    }`}
                  >
                    {p.page}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            {followAlongPaused && (
              <button
                type="button"
                onClick={onResumeSync}
                className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-full border border-[color-mix(in_srgb,var(--pdf)_40%,var(--line))] bg-[color-mix(in_srgb,var(--pdf)_11%,var(--panel))] px-2 py-0.5 text-[10.5px] font-semibold text-[var(--pdf)] transition-colors hover:bg-[color-mix(in_srgb,var(--pdf)_18%,var(--panel))]"
                title="Re-sync slide deck to current video timestamp"
              >
                <RefreshIcon width={10} height={10} />
                <span>Resume Sync</span>
              </button>
            )}
            <button
              type="button"
              disabled={currentPdfIdx <= 0}
              onClick={() => {
                const prev = pdfPages[currentPdfIdx - 1];
                if (prev) {
                  onSelectTarget({
                    sourceId: prev.sourceId,
                    locator: prev.locator,
                    kind: "pdf",
                  });
                }
              }}
              className="cr-control !px-2 !py-0.5 !text-[11px]"
            >
              Prev
            </button>
            <button
              type="button"
              disabled={currentPdfIdx < 0 || currentPdfIdx >= pdfPages.length - 1}
              onClick={() => {
                const next = pdfPages[currentPdfIdx + 1];
                if (next) {
                  onSelectTarget({
                    sourceId: next.sourceId,
                    locator: next.locator,
                    kind: "pdf",
                  });
                }
              }}
              className="cr-control !px-2 !py-0.5 !text-[11px]"
            >
              Next
            </button>
            {!pdfDoc?.generatedSlide && (
              <button
                type="button"
                onClick={() => setPdfZoomed((z) => !z)}
                className="cr-control !px-2 !py-0.5 !text-[11px]"
              >
                {pdfZoomed ? "Fit" : "Zoom"}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Optional All-Drift Popover List */}
      {mode === "repo" && showAllDrift && allNonExactDrift.length > 0 && (
        <div className="border-b border-[var(--line)] bg-[var(--sunk)] px-3.5 py-2.5">
          <div className="mb-1.5 flex items-center justify-between">
            <strong className="text-[12px] text-[var(--ink)]">Detected code drift events</strong>
            <button
              type="button"
              onClick={() => setShowAllDrift(false)}
              className="cursor-pointer border-0 bg-transparent text-[11.5px] text-[var(--mute)] hover:text-[var(--ink)]"
            >
              Hide
            </button>
          </div>
          <div className="flex max-h-[150px] flex-col gap-1.5 overflow-y-auto">
            {allNonExactDrift.map((ev) => {
              const meta = driftBadgeMeta(ev.status);
              return (
                <button
                  key={ev.id}
                  type="button"
                  onClick={() => {
                    onSeekTo(ev.timestampSec);
                    if (ev.currentLocator) {
                      onSelectTarget({
                        sourceId: ev.sourceId,
                        locator: ev.currentLocator,
                        kind: "code",
                        highlightStart: ev.currentStartPos,
                        highlightEnd: ev.currentEndPos,
                      });
                    }
                    setShowAllDrift(false);
                  }}
                  className="flex cursor-pointer items-start justify-between gap-2 rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-left text-[12px] hover:border-[var(--code)]"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono font-semibold text-[var(--ink)]">
                        {ev.videoSymbol}
                      </span>
                      {ev.currentSymbol && (
                        <span className="font-mono text-[var(--mute)]">→ {ev.currentSymbol}</span>
                      )}
                    </div>
                    <p className="m-0 truncate text-[11.5px] text-[var(--mute)]">{ev.explanation}</p>
                  </div>
                  <span className={`cr-badge shrink-0 !text-[10.5px] ${meta.tone}`}>
                    {meta.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Body */}
      {!timeline ? (
        <div className="flex h-[410px] flex-col items-center justify-center bg-[var(--sunk)] px-6 text-center text-[13.5px] text-[var(--mute)]">
          <p className="m-0 max-w-[34ch]">
            Select or create a workspace to explore synced slides and repository code.
          </p>
        </div>
      ) : mode === "slides" ? (
        !hasPdf ? (
          <div className="flex h-[410px] flex-col items-center justify-center gap-3.5 bg-[var(--sunk)] px-6 text-center">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-[color-mix(in_srgb,var(--pdf)_30%,var(--line))] bg-[var(--panel)] text-[var(--pdf)] shadow-sm">
              <FileTextIcon width={20} height={20} />
            </div>
            <div>
              <strong className="block text-[15.5px] text-[var(--ink)]">
                Generate slides from this video — or upload your own
              </strong>
              <p className="m-0 mt-1 max-w-[40ch] text-[13px] leading-[1.5] text-[var(--mute)]">
                Create structured, timestamp-synced study slides straight from the talk and visuals
                in seconds, or attach a lecture PDF.
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
              {onGenerateSlides && (
                <button
                  type="button"
                  disabled={generatingSlides || timeline.phase !== "ready"}
                  onClick={() => void onGenerateSlides(false)}
                  className="cr-primary inline-flex items-center gap-1.5 !text-[13px]"
                >
                  <SparklesIcon width={13} height={13} className={generatingSlides ? "animate-pulse" : ""} />
                  <span>
                    {generatingSlides ? "Generating slides…" : "Generate Slides from Video"}
                  </span>
                </button>
              )}
              <button
                type="button"
                onClick={() => onOpenAttachKind("pdf")}
                className="cr-control inline-flex items-center gap-1.5 !text-[12.5px]"
              >
                <PlusIcon width={13} height={13} />
                <span>Upload PDF / Slides</span>
              </button>
              {showcaseSuggestion && onSelectShowcaseSlug && (
                <button
                  type="button"
                  onClick={() => onSelectShowcaseSlug(showcaseSuggestion.slug)}
                  className="cr-control !text-[12.5px]"
                >
                  Try Slides showcase →
                </button>
              )}
            </div>
            {slideGenError && (
              <p className="m-0 max-w-[42ch] rounded-lg border border-[color-mix(in_srgb,var(--err)_35%,var(--line))] bg-[color-mix(in_srgb,var(--err)_8%,var(--panel))] px-3 py-1.5 text-[12px] text-[var(--err)]">
                {slideGenError}
              </p>
            )}
          </div>
        ) : (
          <div
            className="h-[446px] overflow-auto bg-[var(--sunk)] p-3"
            onWheel={() => {
              if (!followAlongPaused) onManualScroll();
            }}
          >
            {loadingDocKey === pdfCacheKey && !pdfDoc ? (
              <div className="flex h-full items-center justify-center text-[13px] text-[var(--mute)]">
                Loading slide…
              </div>
            ) : pdfDoc?.generatedSlide ? (
              <GeneratedSlideCard slide={pdfDoc.generatedSlide} onSeekTo={onSeekTo} />
            ) : pdfDoc ? (
              <div className="space-y-3">
                {pdfDoc.previewImageUrl && (
                  <div className="overflow-auto rounded-lg border border-[var(--line)] bg-white p-1.5 shadow-sm">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={pdfDoc.previewImageUrl}
                      alt={`${pdfDoc.title} ${pdfDoc.locator}`}
                      className={`mx-auto block rounded transition-all ${
                        pdfZoomed ? "w-[155%] max-w-none" : "max-h-[268px] w-auto object-contain"
                      }`}
                    />
                  </div>
                )}
                <div className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-3 text-[12.5px] leading-[1.6] text-[var(--ink)]">
                  {pdfDoc.chunks.length > 0 ? (
                    <div className="space-y-2">
                      {pdfDoc.chunks.map((c) => (
                        <div key={c.id}>
                          {c.titleOrSymbol && (
                            <div className="mb-0.5 text-[11.5px] font-semibold text-[var(--pdf)]">
                              {c.titleOrSymbol}
                            </div>
                          )}
                          <p className="m-0 whitespace-pre-wrap text-[var(--mute)]">{c.content}</p>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="m-0 whitespace-pre-wrap text-[var(--mute)]">{pdfDoc.content}</p>
                  )}
                </div>
              </div>
            ) : (
              <div className="flex h-full items-center justify-center text-[13px] text-[var(--mute)]">
                No slide aligned for this timestamp yet.
              </div>
            )}
          </div>
        )
      ) : !hasCode ? (
        <div className="flex h-[410px] flex-col items-center justify-center gap-3 bg-[var(--sunk)] px-6 text-center">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-[var(--line)] bg-[var(--panel)] text-[var(--code)] shadow-sm">
            <CodeIcon width={20} height={20} />
          </div>
          <div>
            <strong className="block text-[15px] text-[var(--ink)]">
              Connect a GitHub repository
            </strong>
            <p className="m-0 mt-1 max-w-[36ch] text-[13px] leading-[1.5] text-[var(--mute)]">
              Follow the exact files and functions live as the video plays, and flag any symbols
              renamed or modified in HEAD.
            </p>
          </div>
          <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
            <button
              type="button"
              onClick={() => onOpenAttachKind("code")}
              className="cr-primary inline-flex items-center gap-1.5 !text-[13px]"
            >
              <PlusIcon width={13} height={13} />
              <span>Attach GitHub Repo</span>
            </button>
            {showcaseSuggestion && onSelectShowcaseSlug && (
              <button
                type="button"
                onClick={() => onSelectShowcaseSlug(showcaseSuggestion.slug)}
                className="cr-control !text-[12.5px]"
              >
                Try Repo showcase →
              </button>
            )}
          </div>
        </div>
      ) : (
        <div className="flex flex-col">
          {/* Active Code Drift Banner */}
          {bannerDrift && (
            <div
              className={`flex items-start gap-2 border-b border-[var(--line)] px-3.5 py-2 text-[12px] ${
                bannerDrift.status === "REMOVED"
                  ? "bg-[color-mix(in_srgb,var(--err)_9%,var(--panel))]"
                  : bannerDrift.status === "EXACT_MATCH"
                    ? "bg-[color-mix(in_srgb,var(--ok)_8%,var(--panel))]"
                    : "bg-[color-mix(in_srgb,var(--warn)_10%,var(--panel))]"
              }`}
            >
              <span className="mt-0.5 shrink-0">
                {bannerDrift.status === "EXACT_MATCH" ? (
                  <CheckCircleIcon width={14} height={14} style={{ color: "var(--ok)" }} />
                ) : (
                  <AlertIcon
                    width={14}
                    height={14}
                    style={{
                      color: bannerDrift.status === "REMOVED" ? "var(--err)" : "var(--warn)",
                    }}
                  />
                )}
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`cr-badge !text-[10.5px] ${driftBadgeMeta(bannerDrift.status).tone}`}
                  >
                    {driftBadgeMeta(bannerDrift.status).label}
                  </span>
                  <span className="font-mono font-semibold text-[var(--ink)]">
                    {bannerDrift.videoSymbol}
                  </span>
                  {bannerDrift.currentSymbol &&
                    bannerDrift.currentSymbol !== bannerDrift.videoSymbol && (
                      <span className="font-mono text-[var(--mute)]">
                        → {bannerDrift.currentSymbol}
                      </span>
                    )}
                  {bannerDrift.commitSha && (
                    <span className="font-mono text-[11px] text-[var(--mute)]">
                      ({bannerDrift.commitSha.slice(0, 7)})
                    </span>
                  )}
                </div>
                <p className="m-0 mt-0.5 text-[11.5px] text-[var(--mute)]">
                  {bannerDrift.explanation}
                </p>
              </div>
            </div>
          )}

          {/* Syntax-Highlighted Code Viewer */}
          <pre
            ref={codePreRef}
            tabIndex={0}
            className="cr-code-pre"
            onWheel={() => {
              if (!followAlongPaused) onManualScroll();
            }}
            onTouchMove={() => {
              if (!followAlongPaused) onManualScroll();
            }}
            onScroll={() => {
              if (!autoScrollRef.current && !followAlongPaused && codePreRef.current) {
                if (codePreRef.current.scrollTop > 20) {
                  // Only pause on deliberate scroll away from auto-scroll.
                }
              }
            }}
          >
            {loadingDocKey === codeCacheKey && !codeDoc ? (
              <div className="px-5 py-4 font-sans text-[13px] text-[var(--mute)]">
                Loading repository file…
              </div>
            ) : codeDoc ? (
              codeDoc.content.split("\n").map((lineText, idx) => {
                const lineNum = idx + 1;
                const isHl = hlStart > 0 && lineNum >= hlStart && lineNum <= (hlEnd || hlStart);
                const tokens = tokenizeCodeLine(lineText, codeDoc.language);
                return (
                  <div
                    key={lineNum}
                    data-line={lineNum}
                    className={`cr-code-line ${isHl ? "cr-code-line-hl" : ""}`}
                  >
                    <span className="cr-code-ln tabular-nums">{lineNum}</span>
                    <span>
                      {tokens.map((tok, ti) =>
                        tok.kind === "plain" ? (
                          tok.text
                        ) : (
                          <span key={ti} className={TOKEN_CLASS[tok.kind]}>
                            {tok.text}
                          </span>
                        ),
                      )}
                    </span>
                  </div>
                );
              })
            ) : (
              <div className="px-5 py-4 font-sans text-[13px] text-[var(--mute)]">
                No code file aligned for this timestamp yet.
              </div>
            )}
          </pre>
        </div>
      )}
    </article>
  );
}
