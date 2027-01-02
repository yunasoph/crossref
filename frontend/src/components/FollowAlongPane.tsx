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
    return Array.from(seen.values()).sort((a, b) => a.page - b.page);
  }, [timeline]);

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
      const heading = pdfDoc?.chunks[0]?.titleOrSymbol ?? `Slide ${currentPdfNum}`;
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

  const canExplain = (mode === "slides" && hasPdf && Boolean(pdfDoc)) || (mode === "repo" && hasCode && Boolean(codeDoc));

  return (
    <article className="cr-pane cr-pane-source relative flex flex-col">
      {/* Focused Mode Header */}
      <div className="flex h-[46px] flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] px-3.5">
        <div className="flex min-w-0 items-center gap-2">
          {mode === "slides" ? (
            <FileTextIcon width={14} height={14} style={{ color: "var(--pdf)" }} />
          ) : (
            <CodeIcon width={14} height={14} style={{ color: "var(--code)" }} />
          )}
          <span className="truncate font-mono text-[12.5px] font-semibold text-[var(--ink)]">
            {headerTitle}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {canExplain && (
            <button
              type="button"
              onClick={handleExplainCurrent}
              className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[color-mix(in_srgb,var(--code)_36%,var(--line))] bg-[color-mix(in_srgb,var(--code)_9%,var(--panel))] px-2.5 py-1 text-[11.5px] font-semibold text-[var(--code)] transition-colors hover:bg-[color-mix(in_srgb,var(--code)_15%,var(--panel))]"
            >
              <SparklesIcon width={11} height={11} />
              <span>{mode === "slides" ? "Explain slide" : "Explain code"}</span>
            </button>
          )}

          <button
            type="button"
            aria-pressed={tutorOpen}
            onClick={onToggleTutor}
            className={`cr-seg-btn inline-flex items-center gap-1 !px-2.5 !py-1 !text-[11.5px]`}
            title="Show or hide the non-blocking AI Tutor beside this view (Ctrl/Cmd + J)"
          >
            <SparklesIcon width={11} height={11} />
            <span className="hidden sm:inline">Tutor</span>
          </button>

          {timeline && (
            <button
              type="button"
              onClick={() => onOpenAttachKind(mode === "slides" ? "pdf" : "code")}
              className="cr-control inline-flex items-center gap-1 !px-2 !py-1 !text-[11.5px]"
              title={mode === "slides" ? "Upload or link PDF slides" : "Attach a GitHub repository"}
            >
              <PlusIcon width={11} height={11} />
              <span className="hidden md:inline">{mode === "slides" ? "PDF" : "Repo"}</span>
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
      )}

      {timeline && mode === "slides" && hasPdf && pdfPages.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--elevated)] px-3.5 py-2 text-[11.5px]">
          {activePdfCue ? (
            <span className="text-[var(--mute)]">
              Synced to{" "}
              <strong className="font-mono text-[var(--ink)]">
                {formatClock(activePdfCue.startSec)}
              </strong>{" "}
              <span className="ml-1 text-[var(--ok)]">· {formatPct(activePdfCue.score)}</span>
            </span>
          ) : (
            <span className="text-[var(--mute)]">Aligned to playback</span>
          )}

          <div className="flex items-center gap-1">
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
            <button
              type="button"
              onClick={() => setPdfZoomed((z) => !z)}
              className="cr-control !px-2 !py-0.5 !text-[11px]"
            >
              {pdfZoomed ? "Fit" : "Zoom"}
            </button>
          </div>
        </div>
      )}

      {/* Floating Resume Sync Pill */}
      {followAlongPaused && timeline && ((mode === "slides" && hasPdf) || (mode === "repo" && hasCode)) && (
        <button type="button" onClick={onResumeSync} className="cr-resume-pill">
          <RefreshIcon width={12} height={12} />
          <span>Resume Sync</span>
        </button>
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
          <div className="flex h-[410px] flex-col items-center justify-center gap-3 bg-[var(--sunk)] px-6 text-center">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-[var(--line)] bg-[var(--panel)] text-[var(--pdf)] shadow-sm">
              <FileTextIcon width={20} height={20} />
            </div>
            <div>
              <strong className="block text-[15px] text-[var(--ink)]">
                Add slides to sync with this video
              </strong>
              <p className="m-0 mt-1 max-w-[36ch] text-[13px] leading-[1.5] text-[var(--mute)]">
                Upload a lecture PDF or paper—pages flip automatically to match what the speaker is
                explaining.
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
              <button
                type="button"
                onClick={() => onOpenAttachKind("pdf")}
                className="cr-primary inline-flex items-center gap-1.5 !text-[13px]"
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
          </div>
        ) : (
          <div
            className="h-[410px] overflow-auto bg-[var(--sunk)] p-3"
            onWheel={() => {
              if (!followAlongPaused) onManualScroll();
            }}
          >
            {loadingDocKey === pdfCacheKey && !pdfDoc ? (
              <div className="flex h-full items-center justify-center text-[13px] text-[var(--mute)]">
                Loading slide…
              </div>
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
