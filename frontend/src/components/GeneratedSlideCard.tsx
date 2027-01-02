"use client";

import { useState } from "react";
import type { GeneratedSlideSpec } from "@/lib/client";
import { formatClock } from "@/lib/format";
import { ChevronDownIcon, SparklesIcon } from "./icons";

interface GeneratedSlideCardProps {
  slide: GeneratedSlideSpec;
  onSeekTo: (sec: number) => void;
}

export function GeneratedSlideCard({ slide, onSeekTo }: GeneratedSlideCardProps) {
  const [notesOpen, setNotesOpen] = useState(false);
  const [diagramExpanded, setDiagramExpanded] = useState(false);

  const hasDiagram = Boolean(slide.diagramUrl);
  const calloutAccent =
    slide.calloutKind === "equation"
      ? "var(--pdf)"
      : slide.calloutKind === "code"
        ? "var(--code)"
        : "var(--vid)";

  return (
    <div className="flex flex-col overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--panel)] shadow-sm">
      {/* Subtle Top Accent Bar */}
      <div
        className="h-[3px] w-full"
        style={{
          background:
            "linear-gradient(90deg, var(--pdf) 0%, color-mix(in srgb, var(--code) 72%, var(--pdf)) 100%)",
        }}
      />

      <div className="flex flex-col gap-3.5 p-4 sm:p-5">
        {/* Top Meta Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 rounded-full border border-[color-mix(in_srgb,var(--pdf)_30%,var(--line))] bg-[color-mix(in_srgb,var(--pdf)_10%,var(--panel))] px-2 py-0.5 text-[10px] font-bold tracking-[0.06em] uppercase text-[var(--pdf)]">
              <SparklesIcon width={10} height={10} />
              <span>{slide.kicker}</span>
            </span>
            <span className="font-mono text-[11px] font-medium text-[var(--mute)] tabular-nums">
              {slide.slideNumber} / {slide.totalSlides}
            </span>
          </div>

          <button
            type="button"
            onClick={() => onSeekTo(slide.startSec)}
            title="Jump video to this slide's timestamp"
            className="cursor-pointer rounded-full border border-[var(--line)] bg-[var(--elevated)] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[var(--mute)] tabular-nums transition-colors hover:border-[var(--pdf)] hover:text-[var(--ink)]"
          >
            {formatClock(slide.startSec)} – {formatClock(slide.endSec)}
          </button>
        </div>

        {/* Slide Headline & Subtitle */}
        <div>
          <h3 className="m-0 text-[18px] font-bold leading-[1.22] tracking-[-0.025em] text-[var(--ink)] sm:text-[19.5px]">
            {slide.title}
          </h3>
          {slide.subtitle && (
            <p className="m-0 mt-1 text-[13px] leading-[1.45] text-[var(--mute)]">
              {slide.subtitle}
            </p>
          )}
        </div>

        {/* Main Content Area: Bullets + Callout + Optional Keyframe Diagram */}
        <div
          className={`grid gap-3.5 ${
            hasDiagram && !diagramExpanded ? "md:grid-cols-[minmax(0,1.22fr)_minmax(0,0.95fr)]" : "grid-cols-1"
          }`}
        >
          <div className="flex min-w-0 flex-col justify-between gap-3">
            {slide.bullets.length > 0 && (
              <ul className="m-0 flex list-none flex-col gap-2 p-0">
                {slide.bullets.map((bullet, idx) => (
                  <li
                    key={idx}
                    className="flex items-start gap-2.5 text-[12.8px] leading-[1.52] text-[var(--ink)]"
                  >
                    <span
                      className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ background: "var(--pdf)" }}
                      aria-hidden="true"
                    />
                    <span>{bullet}</span>
                  </li>
                ))}
              </ul>
            )}

            {slide.calloutText && (
              <div
                className="rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-3 py-2"
                style={{ borderLeft: `3px solid ${calloutAccent}` }}
              >
                {slide.calloutLabel && (
                  <div
                    className="mb-0.5 text-[10px] font-bold tracking-[0.06em] uppercase"
                    style={{ color: calloutAccent }}
                  >
                    {slide.calloutLabel}
                  </div>
                )}
                <div className="font-mono text-[11.5px] leading-[1.5] text-[var(--ink)] break-words">
                  {slide.calloutText}
                </div>
              </div>
            )}
          </div>

          {hasDiagram && (
            <div className="flex min-w-0 flex-col gap-1.5">
              <div className="overflow-hidden rounded-lg border border-[var(--line)] bg-[var(--sunk)]">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={slide.diagramUrl}
                  alt={`Visual reference for ${slide.title}`}
                  onClick={() => setDiagramExpanded((prev) => !prev)}
                  className={`block w-full cursor-pointer object-contain transition-all ${
                    diagramExpanded ? "max-h-[320px]" : "max-h-[178px]"
                  }`}
                />
              </div>
              <div className="flex items-center justify-between text-[10.5px] text-[var(--mute)]">
                <span>Matched video visual</span>
                <button
                  type="button"
                  onClick={() => setDiagramExpanded((prev) => !prev)}
                  className="cursor-pointer border-0 bg-transparent p-0 text-[10.5px] font-medium text-[var(--pdf)] hover:underline"
                >
                  {diagramExpanded ? "Compact view" : "Expand diagram"}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Takeaway Banner */}
        {slide.keyTakeaway && (
          <div className="rounded-lg border border-[color-mix(in_srgb,var(--pdf)_24%,var(--line))] bg-[color-mix(in_srgb,var(--pdf)_7%,var(--elevated))] px-3 py-2 text-[12px] leading-[1.45] text-[var(--ink)]">
            <span className="mr-1.5 text-[10.5px] font-bold tracking-[0.04em] uppercase text-[var(--pdf)]">
              Takeaway
            </span>
            {slide.keyTakeaway}
          </div>
        )}

        {/* Collapsible Speaker Notes */}
        {slide.speakerNotes && (
          <div className="border-t border-[var(--line)] pt-2">
            <button
              type="button"
              aria-expanded={notesOpen}
              onClick={() => setNotesOpen((prev) => !prev)}
              className="flex cursor-pointer items-center gap-1 border-0 bg-transparent p-0 text-[11.5px] font-medium text-[var(--mute)] transition-colors hover:text-[var(--ink)]"
            >
              <ChevronDownIcon
                width={13}
                height={13}
                className={`transition-transform ${notesOpen ? "rotate-180" : ""}`}
              />
              <span>{notesOpen ? "Hide speaker notes" : "Speaker notes"}</span>
            </button>
            {notesOpen && (
              <p className="m-0 mt-1.5 rounded-lg bg-[var(--sunk)] px-3 py-2 text-[12px] leading-[1.52] text-[var(--mute)]">
                {slide.speakerNotes}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
