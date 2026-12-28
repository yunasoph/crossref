"use client";

import { useMemo, useRef, useState } from "react";
import type { FrameKind, VisualFrame } from "@/lib/client";
import { formatClock } from "@/lib/format";
import { CloseIcon, CopyIcon, SearchIcon } from "./icons";

interface VisualStoryboardProps {
  frames: VisualFrame[];
  activeFrameId?: string;
  onJumpToTime: (sec: number) => void;
  onQuickSearch: (query: string) => void;
}

const FILTERS: Array<{ id: "all" | FrameKind; label: string }> = [
  { id: "all", label: "All" },
  { id: "architecture_diagram", label: "Diagrams" },
  { id: "code_editor", label: "Code" },
  { id: "terminal", label: "Terminal" },
  { id: "equation", label: "Equations" },
  { id: "slide", label: "Slides" },
];

const KIND_LABELS: Record<FrameKind, string> = {
  architecture_diagram: "Diagram",
  code_editor: "Code",
  terminal: "Terminal",
  equation: "Equation",
  slide: "Slide",
  speaker: "Speaker",
};

export function VisualStoryboard({
  frames,
  activeFrameId,
  onJumpToTime,
  onQuickSearch,
}: VisualStoryboardProps) {
  const [filter, setFilter] = useState<"all" | FrameKind>("all");
  const [inspected, setInspected] = useState<VisualFrame | null>(null);
  const [copied, setCopied] = useState(false);
  const dialogRef = useRef<HTMLDialogElement>(null);

  const nonSpeaker = useMemo(() => frames.filter((f) => f.kind !== "speaker"), [frames]);
  const counts = useMemo(() => {
    const map: Record<string, number> = { all: nonSpeaker.length };
    for (const f of nonSpeaker) {
      map[f.kind] = (map[f.kind] ?? 0) + 1;
    }
    return map;
  }, [nonSpeaker]);

  const visible = useMemo(
    () => (filter === "all" ? nonSpeaker : nonSpeaker.filter((f) => f.kind === filter)),
    [nonSpeaker, filter],
  );

  if (nonSpeaker.length === 0) return null;

  function openInspector(frame: VisualFrame) {
    setCopied(false);
    setInspected(frame);
    queueMicrotask(() => dialogRef.current?.showModal());
  }

  function closeInspector() {
    dialogRef.current?.close();
    setInspected(null);
  }

  async function copyOcr() {
    if (!inspected?.ocrText) return;
    try {
      await navigator.clipboard.writeText(inspected.ocrText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      // Clipboard blocked.
    }
  }

  return (
    <section className="mt-6" aria-label="Visual storyboard">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-baseline gap-2">
          <h2 className="m-0 text-[15.5px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
            Visual storyboard
          </h2>
          <span className="text-[12.5px] text-[var(--mute)]">
            {nonSpeaker.length} indexed keyframes
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter visual frames">
          {FILTERS.map((item) => {
            const cnt = counts[item.id] ?? 0;
            if (item.id !== "all" && cnt === 0) return null;
            return (
              <button
                key={item.id}
                type="button"
                className="cr-seg-btn !px-2.5 !py-1 !text-[12px]"
                aria-pressed={filter === item.id}
                onClick={() => setFilter(item.id)}
              >
                {item.label} <span className="opacity-60">({cnt})</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex gap-3 overflow-x-auto pb-2">
        {visible.map((frame) => {
          const isActive = frame.id === activeFrameId;
          return (
            <div
              key={frame.id}
              className={`group flex w-[230px] shrink-0 flex-col overflow-hidden rounded-xl border bg-[var(--panel)] transition-colors ${
                isActive
                  ? "border-[var(--vid)] shadow-sm"
                  : "border-[var(--line)] hover:border-[color-mix(in_srgb,var(--vid)_45%,var(--line))]"
              }`}
            >
              <button
                type="button"
                onClick={() => onJumpToTime(frame.timestampSec)}
                className="relative aspect-video w-full cursor-pointer overflow-hidden border-0 bg-[#181b2f] p-0 text-left"
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={frame.imageUrl}
                  alt={frame.caption}
                  className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                />
                <span className="tabular-nums absolute bottom-1.5 left-1.5 rounded bg-black/70 px-1.5 py-0.5 font-mono text-[10.5px] font-semibold text-white">
                  {formatClock(frame.timestampSec)}
                </span>
                <span className="absolute right-1.5 top-1.5 rounded bg-black/65 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-white/90">
                  {KIND_LABELS[frame.kind]}
                </span>
              </button>

              <div className="flex flex-1 flex-col justify-between gap-2 p-2.5">
                <p className="m-0 line-clamp-2 text-[12px] leading-[1.45] text-[var(--ink)]">
                  {frame.caption}
                </p>
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-mono text-[10.5px] text-[var(--mute)]">
                    {frame.symbols.length > 0 ? frame.symbols.slice(0, 2).join(", ") : "SigLIP + BGE"}
                  </span>
                  <button
                    type="button"
                    onClick={() => openInspector(frame)}
                    className="cr-control !px-2 !py-0.5 !text-[11px]"
                  >
                    Inspect OCR
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {inspected && (
        <dialog
          ref={dialogRef}
          onClose={closeInspector}
          onClick={(e) => {
            if (e.target === dialogRef.current) closeInspector();
          }}
          className="cr-dialog m-auto w-[min(760px,94vw)] p-5"
        >
          <div className="mb-3 flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <span className="cr-badge">{KIND_LABELS[inspected.kind]}</span>
              <span className="tabular-nums font-mono text-[12.5px] font-semibold text-[var(--vid)]">
                {formatClock(inspected.timestampSec)}
              </span>
              <span className="cr-badge cr-badge-ok">
                BGE 768d{inspected.hasVisualVector ? " · SigLIP 768d" : ""}
              </span>
            </div>
            <button type="button" onClick={closeInspector} className="cr-control inline-flex items-center gap-1">
              <CloseIcon width={14} height={14} />
              <span>Close</span>
            </button>
          </div>

          <div className="overflow-hidden rounded-xl border border-[var(--line)] bg-[#141727]">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={inspected.imageUrl}
              alt={inspected.caption}
              className="max-h-[340px] w-full object-contain"
            />
          </div>

          <p className="mb-2 mt-3 text-[13.5px] font-medium text-[var(--ink)]">{inspected.caption}</p>

          {inspected.ocrText && (
            <div className="rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11.5px] font-semibold uppercase tracking-wide text-[var(--mute)]">
                  Extracted OCR text
                </span>
                <button
                  type="button"
                  onClick={() => void copyOcr()}
                  className="cr-control inline-flex items-center gap-1 !px-2 !py-0.5 !text-[11px]"
                >
                  <CopyIcon width={12} height={12} />
                  <span>{copied ? "Copied" : "Copy"}</span>
                </button>
              </div>
              <pre className="m-0 max-h-[140px] overflow-auto whitespace-pre-wrap font-mono text-[12px] text-[var(--ink)]">
                {inspected.ocrText}
              </pre>
            </div>
          )}

          {(inspected.symbols.length > 0 || inspected.files.length > 0) && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {inspected.symbols.map((sym) => (
                <button
                  key={sym}
                  type="button"
                  onClick={() => {
                    closeInspector();
                    onQuickSearch(sym);
                  }}
                  className="cr-chip inline-flex items-center gap-1 font-mono !text-[11.5px]"
                >
                  <SearchIcon width={11} height={11} />
                  <span>{sym}</span>
                </button>
              ))}
              {inspected.files.map((f) => (
                <span key={f} className="cr-badge font-mono !text-[11px]">
                  {f}
                </span>
              ))}
            </div>
          )}
        </dialog>
      )}
    </section>
  );
}
