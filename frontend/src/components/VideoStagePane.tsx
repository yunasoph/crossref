"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type {
  Chapter,
  DriftAlert,
  FollowAlongCue,
  VisualFrame,
  Workspace,
  WorkspaceTimeline,
} from "@/lib/client";
import { extractYouTubeId, formatClock } from "@/lib/format";
import { AlertIcon, PauseIcon, PlayIcon } from "./icons";

interface VideoStagePaneProps {
  workspace: Workspace | null;
  timeline: WorkspaceTimeline | null;
  currentTimeSec: number;
  setCurrentTimeSec: (sec: number) => void;
  isPlaying: boolean;
  setIsPlaying: (playing: boolean) => void;
  seekSignal: { sec: number; seq: number };
  seekTo: (sec: number) => void;
  activeChapter: Chapter | null;
  activeKeyframe: VisualFrame | null;
  onDriftClick: (alert: DriftAlert) => void;
  onOpenWaterfall: () => void;
}

const FALLBACK_HEATMAP = [
  16, 22, 18, 28, 34, 24, 15, 20, 30, 42, 36, 26, 18, 24, 32, 22, 19, 27, 38, 44,
  30, 21, 17, 25, 33, 29, 20, 16, 23, 35, 28, 19, 24, 31, 22, 18, 26, 36, 25, 20,
  15, 22,
];

const BUCKET_COUNT = 52;

function getDriftColor(status: DriftAlert["status"]): string {
  if (status === "REMOVED") return "var(--err)";
  if (status === "RENAMED_OR_MOVED" || status === "SIGNATURE_CHANGED") return "var(--warn)";
  return "var(--ok)";
}

export function VideoStagePane({
  workspace,
  timeline,
  currentTimeSec,
  setCurrentTimeSec,
  isPlaying,
  setIsPlaying,
  seekSignal,
  seekTo,
  activeChapter,
  activeKeyframe,
  onDriftClick,
  onOpenWaterfall,
}: VideoStagePaneProps) {
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [filterTarget, setFilterTarget] = useState<string>("all");
  const [iframeOriginReady, setIframeOriginReady] = useState(false);

  const ytId = useMemo(
    () => (timeline?.videoSourceType === "youtube" ? extractYouTubeId(timeline.videoUrl) : null),
    [timeline],
  );
  const duration = Math.max(timeline?.durationSec ?? workspace?.durationSec ?? 60, 1);

  const embedUrl = useMemo(() => {
    if (!ytId) return null;
    const origin =
      typeof window !== "undefined" ? `&origin=${encodeURIComponent(window.location.origin)}` : "";
    return `https://www.youtube.com/embed/${ytId}?enablejsapi=1&rel=0&modestbranding=1${origin}`;
  }, [ytId]);

  useEffect(() => {
    setFilterTarget("all");
  }, [timeline?.slug]);

  // Listen for YouTube iframe time updates when playing.
  useEffect(() => {
    if (!ytId) return;
    function onMsg(ev: MessageEvent) {
      if (typeof ev.data !== "string") return;
      try {
        const msg = JSON.parse(ev.data) as {
          event?: string;
          info?: { currentTime?: number; playerState?: number };
        };
        if (msg.event === "onReady") {
          setIframeOriginReady(true);
        }
        if (msg.info && typeof msg.info.currentTime === "number") {
          setCurrentTimeSec(msg.info.currentTime);
        }
        if (msg.info && typeof msg.info.playerState === "number") {
          if (msg.info.playerState === 1) setIsPlaying(true);
          if (msg.info.playerState === 2 || msg.info.playerState === 0) setIsPlaying(false);
        }
      } catch {
        // Ignore non-JSON postMessage events.
      }
    }
    window.addEventListener("message", onMsg);
    return () => window.removeEventListener("message", onMsg);
  }, [ytId, setCurrentTimeSec, setIsPlaying]);

  // Forward seek signals to real YouTube iframe or HTML5 video element.
  useEffect(() => {
    if (seekSignal.seq === 0) return;
    if (ytId && iframeRef.current?.contentWindow) {
      iframeRef.current.contentWindow.postMessage(
        JSON.stringify({ event: "command", func: "seekTo", args: [seekSignal.sec, true] }),
        "*",
      );
    }
    if (videoRef.current && Math.abs(videoRef.current.currentTime - seekSignal.sec) > 0.75) {
      videoRef.current.currentTime = seekSignal.sec;
    }
  }, [seekSignal, ytId]);

  // Clock timer fallback so scrubber and Follow-Along advance smoothly even when iframe is paused/blocked.
  useEffect(() => {
    if (!isPlaying || !timeline || timeline.videoSourceType === "upload") return;
    const timer = window.setInterval(() => {
      setCurrentTimeSec(currentTimeSec + 1 >= duration ? 0 : currentTimeSec + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isPlaying, timeline, currentTimeSec, duration, setCurrentTimeSec]);

  function togglePlayback() {
    const next = !isPlaying;
    setIsPlaying(next);
    if (ytId && iframeRef.current?.contentWindow && iframeOriginReady) {
      iframeRef.current.contentWindow.postMessage(
        JSON.stringify({ event: "command", func: next ? "playVideo" : "pauseVideo", args: [] }),
        "*",
      );
    }
    if (videoRef.current) {
      if (next) {
        void videoRef.current.play().catch(() => undefined);
      } else {
        videoRef.current.pause();
      }
    }
  }

  // Build filter chips from top linked files / PDF.
  const filterOptions = useMemo(() => {
    if (!timeline) return [];
    const counts = new Map<string, { label: string; kind: "pdf" | "code" }>();
    for (const cue of timeline.followAlong) {
      const key = cue.kind === "pdf" ? "pdf" : cue.locator;
      if (!counts.has(key)) {
        const shortName = cue.kind === "pdf" ? "PDF Slides" : cue.locator.split("/").pop() ?? cue.locator;
        counts.set(key, { label: shortName, kind: cue.kind });
      }
    }
    return Array.from(counts.entries())
      .slice(0, 5)
      .map(([key, meta]) => ({ key, ...meta }));
  }, [timeline]);

  const buckets = useMemo(() => {
    if (!timeline || timeline.phase !== "ready") return null;
    const step = duration / BUCKET_COUNT;
    return Array.from({ length: BUCKET_COUNT }, (_, idx) => {
      const start = idx * step;
      const mid = start + step * 0.5;
      const chapter =
        timeline.chapters.find((c) => mid >= c.startSec && mid < c.endSec) ??
        timeline.chapters[timeline.chapters.length - 1];
      const cues: FollowAlongCue[] = timeline.followAlong.filter(
        (c) => mid >= c.startSec && mid <= c.endSec,
      );
      const primaryCue = cues.find((c) => c.kind === "code") ?? cues[0];
      const matchesFilter =
        filterTarget === "all" ||
        cues.some((c) => (filterTarget === "pdf" ? c.kind === "pdf" : c.locator === filterTarget));

      const colorKey = primaryCue
        ? primaryCue.kind === "pdf"
          ? `pdf:${primaryCue.locator}`
          : `github:${primaryCue.locator}`
        : chapter
          ? `chapter:${chapter.index}`
          : "";
      const fallbackColor = primaryCue
        ? primaryCue.kind === "pdf"
          ? "var(--pdf)"
          : "var(--code)"
        : "var(--vid)";
      const color =
        timeline.heatmapColors[colorKey] ??
        (chapter ? timeline.heatmapColors[`chapter:${chapter.index}`] : undefined) ??
        fallbackColor;

      const intensity = primaryCue ? Math.min(1, Math.max(0.32, primaryCue.score)) : 0.28;
      const isCurrent = currentTimeSec >= start && currentTimeSec < start + step;
      const tip = primaryCue
        ? `${formatClock(start)} · ${primaryCue.symbolOrTitle ?? primaryCue.locator}`
        : chapter
          ? `${formatClock(start)} · ${chapter.title}`
          : formatClock(start);

      return {
        idx,
        start,
        color,
        heightPct: Math.round(24 + intensity * 74),
        isCurrent,
        matchesFilter,
        tip,
      };
    });
  }, [timeline, duration, filterTarget, currentTimeSec]);

  const driftPips = useMemo(
    () =>
      (timeline?.driftAlerts ?? []).filter((d) => d.status !== "EXACT_MATCH"),
    [timeline],
  );

  const progressPct = Math.max(0, Math.min(100, (currentTimeSec / duration) * 100));

  return (
    <article className="cr-pane cr-pane-video">
      {/* Player Surface */}
      <div className="relative aspect-video w-full overflow-hidden bg-[#181b2f] text-white">
        {timeline && timeline.phase === "ready" && embedUrl ? (
          <iframe
            ref={iframeRef}
            src={embedUrl}
            title={timeline.title}
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowFullScreen
            className="h-full w-full border-0"
          />
        ) : timeline && timeline.phase === "ready" && timeline.videoSourceType === "upload" && timeline.videoUrl ? (
          <video
            ref={videoRef}
            src={timeline.videoUrl}
            controls
            onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            className="h-full w-full object-contain"
          />
        ) : (
          <div className="flex h-full flex-col justify-between p-5">
            {activeKeyframe?.imageUrl && (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={activeKeyframe.imageUrl}
                alt={activeKeyframe.caption}
                className="absolute inset-0 h-full w-full object-cover opacity-30"
              />
            )}
            <div className="relative z-10 flex items-center justify-between gap-2">
              <span className="rounded-full border border-white/15 bg-black/35 px-2.5 py-0.5 text-[11.5px] font-medium text-white/85">
                {workspace
                  ? workspace.phase === "indexing"
                    ? `Indexing ${workspace.progressPct ?? 0}%`
                    : workspace.phase === "queued"
                      ? "Queued"
                      : workspace.phase === "failed"
                        ? "Failed"
                        : "Ready"
                  : "Studio idle"}
              </span>
              {workspace && (
                <button
                  type="button"
                  onClick={onOpenWaterfall}
                  className="cursor-pointer rounded-full border border-white/20 bg-black/40 px-2.5 py-0.5 text-[11.5px] font-medium text-white/90 hover:bg-black/60"
                >
                  View trace
                </button>
              )}
            </div>
            <div className="relative z-10">
              <strong className="block text-[21px] font-semibold leading-[1.2] tracking-[-0.02em]">
                {workspace ? workspace.title : "Ready for your first talk"}
              </strong>
              <span className="mt-1 block text-[13px] text-white/70">
                {workspace
                  ? workspace.stageNote || "Select a workspace or click Play to preview chapters."
                  : "Create a workspace with a YouTube link or upload to index audio, frames, PDFs, and code."}
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Scrubber & Heatmap Controls */}
      <div className="border-b border-[var(--line)] px-4 py-3">
        <div className="mb-2 flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!timeline || timeline.phase !== "ready"}
            onClick={togglePlayback}
            className="cr-control inline-flex items-center gap-1.5 font-medium"
          >
            {isPlaying ? <PauseIcon width={13} height={13} /> : <PlayIcon width={13} height={13} />}
            <span>{isPlaying ? "Pause" : "Play"}</span>
          </button>

          <span className="tabular-nums font-mono text-[12px] text-[var(--mute)]">
            {formatClock(currentTimeSec)} / {formatClock(duration)}
          </span>

          {filterOptions.length > 0 && (
            <div className="ml-auto flex flex-wrap items-center gap-1" role="group" aria-label="Heatmap filter">
              <button
                type="button"
                className="cr-seg-btn !px-2 !py-0.5 !text-[11px]"
                aria-pressed={filterTarget === "all"}
                onClick={() => setFilterTarget("all")}
              >
                All
              </button>
              {filterOptions.map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  className="cr-seg-btn !px-2 !py-0.5 !text-[11px] font-mono"
                  aria-pressed={filterTarget === opt.key}
                  onClick={() => setFilterTarget(opt.key)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Interactive Heatmap Track + Drift Pips */}
        <div className="relative pt-3">
          {driftPips.length > 0 && (
            <div className="pointer-events-none absolute inset-x-0 top-0 h-3" aria-label="Code drift markers">
              {driftPips.map((pip) => {
                const leftPct = Math.max(1, Math.min(99, (pip.timestampSec / duration) * 100));
                return (
                  <button
                    key={pip.id}
                    type="button"
                    onClick={() => onDriftClick(pip)}
                    title={`${pip.status.replaceAll("_", " ")}: ${pip.videoSymbol} @ ${formatClock(pip.timestampSec)} — ${pip.explanation}`}
                    aria-label={`Code drift: ${pip.videoSymbol} (${pip.status}) at ${formatClock(pip.timestampSec)}`}
                    className="pointer-events-auto absolute top-0.5 h-[10px] w-[10px] -translate-x-1/2 cursor-pointer rounded-full border-2 border-[var(--panel)] shadow-sm transition-transform hover:scale-125"
                    style={{ left: `${leftPct}%`, backgroundColor: getDriftColor(pip.status) }}
                  />
                );
              })}
            </div>
          )}

          <div
            className="relative flex h-[46px] items-end gap-[2px] rounded-md bg-[var(--sunk)] px-1 py-1"
            role="group"
            aria-label="Timeline heatmap"
          >
            {buckets
              ? buckets.map((b) => (
                  <button
                    key={b.idx}
                    type="button"
                    title={b.tip}
                    aria-label={`Seek to ${b.tip}`}
                    onClick={() => seekTo(b.start)}
                    className="min-w-0 flex-1 cursor-pointer rounded-[2px] border-0 p-0 transition-opacity hover:opacity-100"
                    style={{
                      height: `${b.heightPct}%`,
                      backgroundColor: b.color,
                      opacity: b.isCurrent ? 1 : b.matchesFilter ? 0.56 : 0.14,
                    }}
                  />
                ))
              : FALLBACK_HEATMAP.map((h, idx) => (
                  <div
                    key={idx}
                    className="min-w-0 flex-1 rounded-[2px] opacity-20"
                    style={{ height: `${h}%`, backgroundColor: "var(--vid)" }}
                  />
                ))}

            {timeline && timeline.phase === "ready" && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-y-0 w-[2px] rounded-full bg-[var(--ink)]"
                style={{ left: `${progressPct}%` }}
              />
            )}
          </div>
        </div>

        {/* Active Chapter & Drift Legend */}
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px] text-[var(--mute)]">
          <span className="truncate font-medium text-[var(--ink)]">
            {activeChapter ? activeChapter.title : timeline ? "Timeline synced" : "Timeline heatmap fills after indexing"}
          </span>
          {driftPips.length > 0 && (
            <button
              type="button"
              onClick={() => onDriftClick(driftPips[0])}
              className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[color-mix(in_srgb,var(--warn)_35%,transparent)] bg-[color-mix(in_srgb,var(--warn)_10%,transparent)] px-2 py-0.5 text-[11px] font-semibold text-[var(--warn)]"
            >
              <AlertIcon width={11} height={11} />
              <span>
                {driftPips.length} drift {driftPips.length === 1 ? "alert" : "alerts"}
              </span>
            </button>
          )}
        </div>
      </div>

      {/* Spoken Context Summary */}
      <div className="px-4 py-3 text-[13.5px] leading-[1.55] text-[var(--mute)]">
        {activeChapter ? (
          <p className="m-0 text-[var(--ink)]">{activeChapter.summary}</p>
        ) : (
          <p className="m-0">
            Spoken moments, visual frames, and companion references synchronize here during playback.
          </p>
        )}

        {timeline && timeline.chapters.length > 0 && (
          <div
            className="mt-3 flex gap-1.5 overflow-x-auto pb-0.5"
            role="list"
            aria-label="Chapters"
          >
            {timeline.chapters.map((ch) => {
              const isActive = activeChapter?.id === ch.id;
              return (
                <button
                  key={ch.id}
                  type="button"
                  onClick={() => seekTo(ch.startSec)}
                  className={`inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11.5px] transition-colors ${
                    isActive
                      ? "border-[var(--vid)] bg-[color-mix(in_srgb,var(--vid)_10%,var(--panel))] font-semibold text-[var(--ink)]"
                      : "border-[var(--line)] bg-[var(--sunk)] text-[var(--mute)] hover:border-[color-mix(in_srgb,var(--vid)_40%,var(--line))] hover:text-[var(--ink)]"
                  }`}
                >
                  <span className="max-w-[165px] truncate">
                    {ch.index + 1}. {ch.title}
                  </span>
                  <span className="tabular-nums font-mono text-[10.5px] text-[var(--vid)]">
                    {formatClock(ch.startSec)}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </article>
  );
}
