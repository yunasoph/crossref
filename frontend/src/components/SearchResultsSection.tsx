"use client";

import type { SearchHit, SearchOutcome, SearchScope } from "@/lib/client";
import { formatClock, formatMs, highlightTerms } from "@/lib/format";
import { LayersIcon } from "./icons";

interface SearchResultsSectionProps {
  outcome: SearchOutcome | null;
  loading: boolean;
  error: string | null;
  scope: SearchScope;
  onScopeChange: (scope: SearchScope) => void;
  activeHitId?: string;
  onSelectHit: (hit: SearchHit) => void;
  onOpenXRay: () => void;
}

const SCOPES: Array<{ id: SearchScope; label: string }> = [
  { id: "all", label: "All" },
  { id: "video", label: "Video" },
  { id: "visual", label: "Visuals" },
  { id: "pdf", label: "PDF" },
  { id: "github", label: "Code" },
];

const CITE_CLASS: Record<SearchHit["modality"], string> = {
  video: "cr-cite-video",
  visual: "cr-cite-visual",
  pdf: "cr-cite-pdf",
  github: "cr-cite-github",
};

const MODALITY_LABEL: Record<SearchHit["modality"], string> = {
  video: "Spoken",
  visual: "Frame",
  pdf: "PDF",
  github: "Code",
};

export function SearchResultsSection({
  outcome,
  loading,
  error,
  scope,
  onScopeChange,
  activeHitId,
  onSelectHit,
  onOpenXRay,
}: SearchResultsSectionProps) {
  if (!outcome && !loading && !error) return null;

  return (
    <section className="mt-7" aria-label="Search results">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="m-0 text-[16px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
            Matching moments
          </h2>
          {outcome && (
            <span className="cr-badge tabular-nums">
              {outcome.total} results · {formatMs(outcome.telemetry.totalMs)}
              {outcome.telemetry.cacheHit ? " (cache hit)" : ""}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap gap-1" role="group" aria-label="Modality scope">
            {SCOPES.map((s) => (
              <button
                key={s.id}
                type="button"
                className="cr-seg-btn !px-2.5 !py-1 !text-[12px]"
                aria-pressed={scope === s.id}
                onClick={() => onScopeChange(s.id)}
              >
                {s.label}
              </button>
            ))}
          </div>

          {outcome && (
            <button
              type="button"
              onClick={onOpenXRay}
              className="cr-accent-btn inline-flex items-center gap-1.5 !py-1 !text-[12px]"
            >
              <LayersIcon width={13} height={13} />
              <span>Inspect X-Ray</span>
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-[color-mix(in_srgb,var(--err)_35%,var(--line))] bg-[color-mix(in_srgb,var(--err)_7%,var(--panel))] px-4 py-3 text-[13px] text-[var(--err)]">
          {error}
        </div>
      )}

      {loading && (
        <div className="rounded-xl border border-[var(--line)] bg-[var(--panel)] px-4 py-6 text-center text-[13.5px] text-[var(--mute)]">
          Searching across audio, keyframes, PDFs, and code…
        </div>
      )}

      {!loading && outcome && outcome.hits.length === 0 && (
        <div className="rounded-xl border border-[var(--line)] bg-[var(--panel)] px-4 py-6 text-center text-[13.5px] text-[var(--mute)]">
          No matches found for &ldquo;{outcome.query}&rdquo; in this scope. Try switching mode or scope.
        </div>
      )}

      {!loading && outcome && outcome.hits.length > 0 && (
        <div className="flex flex-col gap-2">
          {outcome.hits.map((hit) => {
            const isSelected = hit.id === activeHitId;
            const delta = hit.xray?.rankDelta;
            const matchedTerms = hit.xray?.matchedTerms ?? [];
            const snippetParts = highlightTerms(hit.snippet, matchedTerms);

            return (
              <button
                key={`${hit.modality}-${hit.id}`}
                type="button"
                aria-current={isSelected}
                onClick={() => onSelectHit(hit)}
                className={`grid w-full cursor-pointer grid-cols-[minmax(0,1fr)_auto] items-start gap-3 rounded-xl border bg-[var(--panel)] p-3.5 text-left transition-colors ${
                  isSelected
                    ? "border-[var(--code)] shadow-[0_0_0_1px_var(--code)]"
                    : "border-[var(--line)] hover:border-[color-mix(in_srgb,var(--code)_45%,var(--line))]"
                }`}
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className={`cr-citation-pill !m-0 ${CITE_CLASS[hit.modality]}`}>
                      {hit.citation}
                    </span>
                    <span className="cr-badge !py-0 !text-[10.5px]">
                      {MODALITY_LABEL[hit.modality]}
                    </span>
                    {hit.title && (
                      <strong className="truncate text-[13px] font-semibold text-[var(--ink)]">
                        {hit.title}
                      </strong>
                    )}
                    {hit.startSec !== undefined && (
                      <span className="tabular-nums font-mono text-[11.5px] text-[var(--vid)]">
                        {formatClock(hit.startSec)}
                      </span>
                    )}
                  </div>

                  <p className="m-0 line-clamp-2 text-[13px] leading-[1.5] text-[var(--mute)]">
                    {snippetParts.map((part, idx) =>
                      part.hit ? (
                        <mark
                          key={idx}
                          className="rounded bg-[color-mix(in_srgb,var(--code)_16%,transparent)] px-0.5 font-medium text-[var(--ink)]"
                        >
                          {part.text}
                        </mark>
                      ) : (
                        <span key={idx}>{part.text}</span>
                      ),
                    )}
                  </p>

                  {hit.linkedCompanions.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {hit.linkedCompanions.slice(0, 2).map((lc) => (
                        <span
                          key={lc.chunkId}
                          className="font-mono text-[11px] text-[var(--code)]"
                        >
                          ↗ {lc.titleOrSymbol ? `${lc.titleOrSymbol} · ` : ""}
                          {lc.locator}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div className="flex shrink-0 flex-col items-end gap-1.5">
                  <span className="tabular-nums font-mono text-[12px] font-semibold text-[var(--ink)]">
                    #{hit.xray?.finalRank ?? "–"}
                  </span>
                  {delta !== undefined && delta !== 0 && (
                    <span
                      className={`cr-badge !py-0 !text-[10.5px] tabular-nums ${
                        delta > 0 ? "cr-badge-ok" : "cr-badge-warn"
                      }`}
                    >
                      {delta > 0 ? `+${delta} ↑` : `${delta} ↓`}
                    </span>
                  )}
                  {hit.xray && hit.xray.denseRank === undefined && (
                    <span className="cr-badge !py-0 !text-[10.5px]">NEW</span>
                  )}
                  <span className="tabular-nums font-mono text-[11px] text-[var(--mute)]">
                    {hit.score.toFixed(3)}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
