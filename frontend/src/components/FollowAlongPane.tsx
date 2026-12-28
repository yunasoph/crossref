"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type {
  Chapter,
  CompanionDocument,
  DriftAlert,
  FollowAlongCue,
  WorkspaceTimeline,
} from "@/lib/client";
import type { ManualCompanionTarget } from "@/hooks/useStudioState";
import { formatClock, formatPct } from "@/lib/format";
import { tokenizeCodeLine } from "@/lib/syntax";
import { AlertIcon, CheckCircleIcon, CodeIcon, FileTextIcon, PlusIcon, RefreshIcon } from "./icons";

type PaneTab = "auto" | "chapters" | "pdf" | "code";

interface FollowAlongPaneProps {
  timeline: WorkspaceTimeline | null;
  activeChapter: Chapter | null;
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
  onQuickSearch: (term: string) => void;
  onOpenAttach: () => void;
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
  timeline,
  activeChapter,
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
  onQuickSearch,
  onOpenAttach,
}: FollowAlongPaneProps) {
  const [tabPref, setTabPref] = useState<PaneTab>("auto");
  const [pdfZoomed, setPdfZoomed] = useState(false);
  const [showAllDrift, setShowAllDrift] = useState(false);
  const codePreRef = useRef<HTMLPreElement>(null);
  const autoScrollRef = useRef(false);

  const hasPdf = Boolean(timeline?.companions.some((c) => c.kind === "pdf"));
  const hasCode = Boolean(timeline?.companions.some((c) => c.kind === "code"));

  // Reset tab preference when switching workspaces.
  useEffect(() => {
    setTabPref("auto");
    setShowAllDrift(false);
    setPdfZoomed(false);
  }, [timeline?.slug]);

  const effectiveTab: "chapters" | "pdf" | "code" = useMemo(() => {
    if (manualTarget) {
      if (manualTarget.kind === "code" && hasCode) return "code";
      if (manualTarget.kind === "pdf" && hasPdf) return "pdf";
    }
    if (tabPref !== "auto") {
      if (tabPref === "pdf" && !hasPdf) return "chapters";
      if (tabPref === "code" && !hasCode) return "chapters";
      return tabPref;
    }
    if (hasCode) return "code";
    if (hasPdf) return "pdf";
    return "chapters";
  }, [manualTarget, tabPref, hasCode, hasPdf]);

  // Distinct code files and PDF pages known from followAlong & drift events.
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

  // Auto-scroll highlighted AST lines into view when Follow-Along is synced.
  useEffect(() => {
    if (followAlongPaused || effectiveTab !== "code" || !codePreRef.current || hlStart <= 0) return;
    const row = codePreRef.current.querySelector<HTMLDivElement>(`[data-line="${hlStart}"]`);
    if (row) {
      autoScrollRef.current = true;
      row.scrollIntoView({ behavior: "smooth", block: "center" });
      window.setTimeout(() => {
        autoScrollRef.current = false;
      }, 450);
    }
  }, [followAlongPaused, effectiveTab, hlStart, codeDoc?.locator]);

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

  const breadcrumb =
    effectiveTab === "code" && activeCodeTarget
      ? `${activeCodeTarget.locator}${hlStart > 0 ? ` · lines ${hlStart}–${hlEnd || hlStart}` : ""}`
      : effectiveTab === "pdf" && activePdfTarget
        ? `Page ${activePdfTarget.locator.replace(/^page:/i, "")}`
        : activeChapter
          ? `Chapter ${activeChapter.index + 1}`
          : "Follow-Along";

  const currentPdfIdx = pdfPages.findIndex((p) => p.locator === activePdfTarget?.locator);

  return (
    <article className="cr-pane cr-pane-source relative flex flex-col">
      {/* Header Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] px-3 py-2.5">
        <div className="flex items-center gap-1" role="tablist" aria-label="Follow-along mode">
          <button
            type="button"
            role="tab"
            aria-selected={effectiveTab === "chapters"}
            onClick={() => setTabPref("chapters")}
            className="cr-seg-btn !px-2.5 !py-1 !text-[12px]"
          >
            Chapters
          </button>
          {hasPdf && (
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "pdf"}
              onClick={() => setTabPref("pdf")}
              className="cr-seg-btn inline-flex items-center gap-1 !px-2.5 !py-1 !text-[12px]"
            >
              <FileTextIcon width={12} height={12} />
              <span>Slides</span>
            </button>
          )}
          {hasCode && (
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "code"}
              onClick={() => setTabPref("code")}
              className="cr-seg-btn inline-flex items-center gap-1 !px-2.5 !py-1 !text-[12px]"
            >
              <CodeIcon width={12} height={12} />
              <span>Code</span>
            </button>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          {timeline && (
            <button
              type="button"
              onClick={onOpenAttach}
              className="cr-control inline-flex items-center gap-1 !px-2 !py-1 !text-[11.5px]"
              title="Attach a PDF or GitHub repository to this workspace"
            >
              <PlusIcon width={12} height={12} />
              <span>Attach</span>
            </button>
          )}
        </div>
      </div>

      {/* Locator & Switcher Bar */}
      {timeline && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--elevated)] px-3.5 py-2 font-mono text-[12px]">
          <span className="truncate font-semibold text-[var(--ink)]">{breadcrumb}</span>

          {effectiveTab === "code" && codeFiles.length > 0 && (
            <div className="flex items-center gap-1.5 font-sans">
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

          {effectiveTab === "pdf" && pdfPages.length > 0 && (
            <div className="flex items-center gap-1 font-sans">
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
          )}
        </div>
      )}

      {/* Floating Resume Sync Pill */}
      {followAlongPaused && timeline && (
        <button
          type="button"
          onClick={onResumeSync}
          className="cr-resume-pill"
        >
          <RefreshIcon width={12} height={12} />
          <span>Resume Sync</span>
        </button>
      )}

      {/* Optional All-Drift Popover List */}
      {showAllDrift && allNonExactDrift.length > 0 && (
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
                      <span className="font-mono font-semibold text-[var(--ink)]">{ev.videoSymbol}</span>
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

      {/* Body Views */}
      {!timeline ? (
        <div className="flex h-[410px] flex-col items-center justify-center bg-[var(--sunk)] px-6 text-center text-[13.5px] text-[var(--mute)]">
          <p className="m-0 max-w-[34ch]">
            Topic chapters, synced PDF slides, and syntax-highlighted repository code appear here
            once a workspace is selected.
          </p>
        </div>
      ) : effectiveTab === "chapters" ? (
        <div className="flex h-[410px] flex-col gap-2 overflow-y-auto bg-[var(--sunk)] p-3">
          {timeline.chapters.length === 0 ? (
            <div className="m-auto text-center text-[13px] text-[var(--mute)]">
              No chapters indexed yet.
            </div>
          ) : (
            timeline.chapters.map((ch) => {
              const isActive = activeChapter?.id === ch.id;
              return (
                <div
                  key={ch.id}
                  onClick={() => onSeekTo(ch.startSec)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSeekTo(ch.startSec);
                    }
                  }}
                  className={`cursor-pointer rounded-xl border p-3 transition-colors ${
                    isActive
                      ? "border-[var(--code)] bg-[var(--panel)] shadow-sm"
                      : "border-[var(--line)] bg-[var(--panel)]/70 hover:border-[color-mix(in_srgb,var(--code)_40%,var(--line))]"
                  }`}
                >
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <span className="font-semibold text-[var(--ink)]">
                      {ch.index + 1}. {ch.title}
                    </span>
                    <span className="tabular-nums font-mono text-[11.5px] text-[var(--vid)]">
                      {formatClock(ch.startSec)}–{formatClock(ch.endSec)}
                    </span>
                  </div>
                  <p className="m-0 text-[12.5px] leading-[1.5] text-[var(--mute)]">{ch.summary}</p>
                  {ch.keyConcepts.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1">
                      {ch.keyConcepts.map((kc) => (
                        <button
                          key={kc}
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onQuickSearch(kc);
                          }}
                          className="cursor-pointer rounded-full border border-[var(--line)] bg-[var(--sunk)] px-2 py-0.5 text-[11px] text-[var(--mute)] hover:border-[var(--code)] hover:text-[var(--code)]"
                        >
                          {kc}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      ) : effectiveTab === "pdf" ? (
        <div
          className="h-[410px] overflow-auto bg-[var(--sunk)] p-3"
          onWheel={() => {
            if (!followAlongPaused) onManualScroll();
          }}
        >
          {loadingDocKey === pdfCacheKey && !pdfDoc ? (
            <div className="flex h-full items-center justify-center text-[13px] text-[var(--mute)]">
              Loading PDF page…
            </div>
          ) : pdfDoc ? (
            <div className="space-y-3">
              {activePdfCue && (
                <div className="flex items-center justify-between gap-2 text-[11.5px] text-[var(--mute)]">
                  <span>
                    Synced to{" "}
                    <strong className="font-mono text-[var(--ink)]">
                      {formatClock(activePdfCue.startSec)}
                    </strong>
                  </span>
                  <span className="cr-badge cr-badge-ok">
                    {formatPct(activePdfCue.score)} aligned
                  </span>
                </div>
              )}
              {pdfDoc.previewImageUrl && (
                <div className="overflow-auto rounded-lg border border-[var(--line)] bg-white p-1.5">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={pdfDoc.previewImageUrl}
                    alt={`${pdfDoc.title} ${pdfDoc.locator}`}
                    className={`mx-auto block rounded transition-all ${
                      pdfZoomed ? "w-[155%] max-w-none" : "max-h-[260px] w-auto object-contain"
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
              No PDF page aligned for this timestamp yet.
            </div>
          )}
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
                    style={{ color: bannerDrift.status === "REMOVED" ? "var(--err)" : "var(--warn)" }}
                  />
                )}
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className={`cr-badge !text-[10.5px] ${driftBadgeMeta(bannerDrift.status).tone}`}>
                    {driftBadgeMeta(bannerDrift.status).label}
                  </span>
                  <span className="font-mono font-semibold text-[var(--ink)]">
                    {bannerDrift.videoSymbol}
                  </span>
                  {bannerDrift.currentSymbol && bannerDrift.currentSymbol !== bannerDrift.videoSymbol && (
                    <span className="font-mono text-[var(--mute)]">→ {bannerDrift.currentSymbol}</span>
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
                  // Only pause on deliberate scroll away from auto-scroll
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
