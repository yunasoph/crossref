"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { JobProgressEvent, TraceSpan, WorkspaceTrace } from "@/lib/client";
import { formatCostUsd, formatMs } from "@/lib/format";
import { ActivityIcon, CloseIcon, PlayIcon } from "./icons";

interface WaterfallModalProps {
  open: boolean;
  onClose: () => void;
  trace: WorkspaceTrace | null;
  liveProgress: JobProgressEvent | null;
  liveSpans: TraceSpan[];
}

const TIER_META: Record<TraceSpan["tier"], { label: string; color: string }> = {
  CPU: { label: "CPU", color: "#525874" },
  GPU_T4: { label: "GPU T4", color: "#3452d6" },
  GPU_L4: { label: "GPU L4", color: "#c2480f" },
};

export function WaterfallModal({
  open,
  onClose,
  trace,
  liveProgress,
  liveSpans,
}: WaterfallModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [replayPct, setReplayPct] = useState(100);
  const [replaying, setReplaying] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setReplayPct(100);
      setReplaying(false);
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  useEffect(() => {
    if (!replaying) return;
    const timer = window.setInterval(() => {
      setReplayPct((prev) => {
        if (prev >= 100) {
          setReplaying(false);
          return 100;
        }
        return Math.min(100, prev + 2.5);
      });
    }, 45);
    return () => window.clearInterval(timer);
  }, [replaying]);

  const spans = useMemo(() => {
    if (liveSpans.length > 0 && liveProgress && liveProgress.status !== "READY") {
      return liveSpans;
    }
    return trace?.spans ?? liveSpans;
  }, [trace, liveSpans, liveProgress]);

  const maxEndMs = useMemo(() => {
    const maxSpanEnd = spans.reduce((acc, s) => Math.max(acc, s.endMs), 0);
    return Math.max(trace?.wallClockMs ?? 0, maxSpanEnd, 100);
  }, [spans, trace]);

  const playheadMs = (maxEndMs * replayPct) / 100;

  if (!open) return null;

  return (
    <dialog
      ref={dialogRef}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
      className="cr-dialog m-auto w-[min(900px,95vw)] p-5"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <ActivityIcon width={18} height={18} style={{ color: "var(--vid)" }} />
          <h2 className="m-0 text-[17px] font-semibold tracking-[-0.02em]">
            GPU Fan-Out Waterfall
          </h2>
          {liveProgress && liveProgress.status !== "READY" && (
            <span className="cr-badge cr-badge-warn">
              Live · {liveProgress.progressPct}%
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {spans.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setReplayPct(0);
                setReplaying(true);
              }}
              className="cr-control inline-flex items-center gap-1"
            >
              <PlayIcon width={12} height={12} />
              <span>Replay Waterfall</span>
            </button>
          )}
          <button type="button" onClick={onClose} className="cr-control inline-flex items-center gap-1">
            <CloseIcon width={14} height={14} />
            <span>Close</span>
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="mb-4 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
        <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3">
          <div className="text-[11px] font-medium uppercase tracking-wide text-[var(--mute)]">
            Wall clock
          </div>
          <div className="tabular-nums mt-0.5 font-mono text-[16px] font-bold text-[var(--ink)]">
            {formatMs(trace?.wallClockMs ?? maxEndMs)}
          </div>
        </div>
        <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3">
          <div className="text-[11px] font-medium uppercase tracking-wide text-[var(--mute)]">
            Compute sum
          </div>
          <div className="tabular-nums mt-0.5 font-mono text-[16px] font-bold text-[var(--ink)]">
            {formatMs(trace?.cumulativeComputeMs ?? 0)}
          </div>
        </div>
        <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3">
          <div className="text-[11px] font-medium uppercase tracking-wide text-[var(--mute)]">
            Speedup
          </div>
          <div className="tabular-nums mt-0.5 font-mono text-[16px] font-bold text-[var(--ok)]">
            {(trace?.speedupRatio ?? 1).toFixed(1)}×
          </div>
        </div>
        <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3">
          <div className="text-[11px] font-medium uppercase tracking-wide text-[var(--mute)]">
            Peak workers
          </div>
          <div className="tabular-nums mt-0.5 font-mono text-[16px] font-bold text-[var(--ink)]">
            {trace?.peakWorkers ?? 1}
          </div>
        </div>
        <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3">
          <div className="text-[11px] font-medium uppercase tracking-wide text-[var(--mute)]">
            Est. cost
          </div>
          <div className="tabular-nums mt-0.5 font-mono text-[16px] font-bold text-[var(--ink)]">
            {formatCostUsd(trace?.costUsd ?? 0)}
          </div>
        </div>
      </div>

      {/* Legend */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11.5px] text-[var(--mute)]">
        <div className="flex flex-wrap items-center gap-3">
          {Object.entries(TIER_META).map(([k, meta]) => (
            <span key={k} className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-[3px]" style={{ backgroundColor: meta.color }} />
              <span>{meta.label}</span>
            </span>
          ))}
          <span className="inline-flex items-center gap-1.5">
            <span className="cr-cold-stripe h-2.5 w-4 rounded-[3px] bg-[#64748b]" />
            <span>Cold start</span>
          </span>
        </div>
        {trace && (
          <span className="tabular-nums font-mono text-[11px]">
            {trace.counts.segments} segs · {trace.counts.frames} frames ·{" "}
            {trace.counts.companionChunks} chunks · {trace.counts.crossLinks} links ·{" "}
            {trace.counts.driftEvents} drift
          </span>
        )}
      </div>

      {/* Gantt Chart */}
      <div className="relative max-h-[340px] overflow-y-auto rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3">
        {spans.length === 0 ? (
          <p className="m-0 py-8 text-center text-[13px] text-[var(--mute)]">
            No trace spans recorded for this workspace yet.
          </p>
        ) : (
          <div className="space-y-2">
            {spans.map((span) => {
              const tier = TIER_META[span.tier] ?? TIER_META.CPU;
              const startPct = Math.max(0, Math.min(100, (span.startMs / maxEndMs) * 100));
              const visibleEnd = Math.min(span.endMs, playheadMs);
              const rawWidthMs = Math.max(0, visibleEnd - span.startMs);
              const widthPct =
                playheadMs < span.startMs
                  ? 0
                  : Math.max(1.2, Math.min(100 - startPct, (rawWidthMs / maxEndMs) * 100));
              const coldWidthPct =
                span.durationMs > 0 && span.coldStartMs > 0
                  ? Math.min(100, (span.coldStartMs / span.durationMs) * 100)
                  : 0;

              return (
                <div
                  key={span.id}
                  className="grid grid-cols-[minmax(170px,240px)_minmax(0,1fr)_74px] items-center gap-3 text-[12px]"
                >
                  <div className="min-w-0">
                    <div className="truncate font-medium text-[var(--ink)]">{span.label}</div>
                    <div className="truncate font-mono text-[10.5px] text-[var(--mute)]">
                      {span.stage} · {span.workerId}
                    </div>
                  </div>
                  <div className="relative h-6 rounded-md bg-[var(--panel)]/80">
                    {widthPct > 0 && (
                      <div
                        title={`${span.label} (${tier.label}): ${formatMs(span.durationMs)} · cold start ${formatMs(span.coldStartMs)} · ${formatCostUsd(span.costUsd)}`}
                        className="absolute inset-y-1 flex overflow-hidden rounded-[4px]"
                        style={{
                          left: `${startPct}%`,
                          width: `${widthPct}%`,
                          backgroundColor: tier.color,
                        }}
                      >
                        {coldWidthPct > 0 && (
                          <div
                            className="cr-cold-stripe h-full shrink-0"
                            style={{ width: `${coldWidthPct}%` }}
                          />
                        )}
                      </div>
                    )}
                  </div>
                  <div className="tabular-nums text-right font-mono text-[11.5px] text-[var(--mute)]">
                    {formatMs(span.durationMs)}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </dialog>
  );
}
