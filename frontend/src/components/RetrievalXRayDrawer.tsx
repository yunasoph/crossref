"use client";

import type { RetrievalMode, SearchHit, SearchOutcome } from "@/lib/client";
import { formatMs } from "@/lib/format";
import { CloseIcon, LayersIcon } from "./icons";

interface RetrievalXRayDrawerProps {
  open: boolean;
  onClose: () => void;
  outcome: SearchOutcome | null;
  loading: boolean;
  mode: RetrievalMode;
  onModeChange: (mode: RetrievalMode) => void;
  onJumpToHit: (hit: SearchHit) => void;
}

const ALL_MODES: Array<{ id: RetrievalMode; label: string }> = [
  { id: "hybrid_rrf_rerank", label: "Hybrid + rerank" },
  { id: "hybrid_rrf", label: "Hybrid RRF" },
  { id: "vector_only", label: "Vector only" },
  { id: "lexical_only", label: "Lexical only" },
  { id: "visual_only", label: "SigLIP visual" },
];

export function RetrievalXRayDrawer({
  open,
  onClose,
  outcome,
  loading,
  mode,
  onModeChange,
  onJumpToHit,
}: RetrievalXRayDrawerProps) {
  if (!open) return null;

  const tel = outcome?.telemetry;
  const stageTotal = tel
    ? Math.max(
        tel.encodeBgeMs + tel.encodeSiglipMs + tel.dbFetchMs + tel.rrfMs + tel.rerankMs,
        tel.totalMs,
        1,
      )
    : 1;

  const segments = tel
    ? [
        { label: "BGE encode", ms: tel.encodeBgeMs, color: "#6366f1" },
        { label: "SigLIP encode", ms: tel.encodeSiglipMs, color: "#f59e0b" },
        { label: "Neon parallel DB", ms: tel.dbFetchMs, color: "#3452d6" },
        { label: "Weighted RRF", ms: tel.rrfMs, color: "#0f766e" },
        { label: "MiniLM rerank", ms: tel.rerankMs, color: "#c2480f" },
      ]
    : [];

  return (
    <div
      className="cr-drawer-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside
        className="cr-drawer cr-drawer-wide"
        role="dialog"
        aria-modal="true"
        aria-label="Retrieval X-Ray"
      >
        <div className="flex items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <LayersIcon width={17} height={17} style={{ color: "var(--code)" }} />
            <h2 className="m-0 text-[16px] font-semibold tracking-[-0.02em]">Retrieval X-Ray</h2>
            {tel?.cacheHit && <span className="cr-badge cr-badge-ok">LRU Cache Hit</span>}
          </div>
          <button type="button" onClick={onClose} className="cr-control inline-flex items-center gap-1">
            <CloseIcon width={14} height={14} />
            <span>Close</span>
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-4">
          {/* Live Mode Switcher */}
          <div className="mb-4">
            <div className="mb-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-[var(--mute)]">
              Compare retrieval mode live
            </div>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="X-Ray retrieval mode">
              {ALL_MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  disabled={loading}
                  aria-pressed={mode === m.id}
                  onClick={() => onModeChange(m.id)}
                  className="cr-seg-btn !text-[12px]"
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {!outcome ? (
            <p className="text-[13px] text-[var(--mute)]">
              Run a search to inspect stage timings and multi-channel rank fusion deltas.
            </p>
          ) : (
            <>
              {/* Stage Latency Bar */}
              <div className="mb-5 rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-3.5">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[12.5px] font-semibold text-[var(--ink)]">
                    Pipeline latency breakdown
                  </span>
                  <span className="tabular-nums font-mono text-[12.5px] font-bold text-[var(--ink)]">
                    {formatMs(outcome.telemetry.totalMs)} total · {outcome.telemetry.candidatePoolSize} candidates
                  </span>
                </div>

                <div className="flex h-3 w-full overflow-hidden rounded-full bg-[var(--line)]">
                  {segments.map((seg) =>
                    seg.ms > 0 ? (
                      <div
                        key={seg.label}
                        title={`${seg.label}: ${formatMs(seg.ms)}`}
                        style={{
                          width: `${Math.max(1.5, (seg.ms / stageTotal) * 100)}%`,
                          backgroundColor: seg.color,
                        }}
                      />
                    ) : null,
                  )}
                </div>

                <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-[var(--mute)]">
                  {segments.map((seg) => (
                    <span key={seg.label} className="inline-flex items-center gap-1.5 tabular-nums">
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: seg.color }}
                      />
                      <span>{seg.label}:</span>
                      <strong className="font-mono text-[var(--ink)]">{formatMs(seg.ms)}</strong>
                    </span>
                  ))}
                </div>
              </div>

              {/* Rank Delta Matrix */}
              <div className="overflow-x-auto rounded-xl border border-[var(--line)]">
                <table className="w-full border-collapse text-left text-[12.5px]">
                  <thead className="bg-[var(--sunk)] text-[11px] uppercase tracking-wide text-[var(--mute)]">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Candidate</th>
                      <th className="px-2 py-2 text-center font-semibold">Dense</th>
                      <th className="px-2 py-2 text-center font-semibold">Lexical</th>
                      <th className="px-2 py-2 text-center font-semibold">SigLIP</th>
                      <th className="px-2 py-2 text-center font-semibold">RRF</th>
                      <th className="px-2 py-2 text-center font-semibold">Final</th>
                      <th className="px-3 py-2 text-right font-semibold">Δ Vector</th>
                    </tr>
                  </thead>
                  <tbody>
                    {outcome.hits.map((hit) => {
                      const xr = hit.xray;
                      const delta = xr?.rankDelta;
                      return (
                        <tr
                          key={`${hit.modality}-${hit.id}`}
                          onClick={() => {
                            onJumpToHit(hit);
                            onClose();
                          }}
                          className="cursor-pointer border-t border-[var(--line)] hover:bg-[var(--sunk)]"
                        >
                          <td className="max-w-[260px] px-3 py-2.5">
                            <div className="flex items-center gap-1.5">
                              <span
                                className={`cr-citation-pill !m-0 !text-[10.5px] ${
                                  hit.modality === "video"
                                    ? "cr-cite-video"
                                    : hit.modality === "visual"
                                      ? "cr-cite-visual"
                                      : hit.modality === "pdf"
                                        ? "cr-cite-pdf"
                                        : "cr-cite-github"
                                }`}
                              >
                                {hit.citation}
                              </span>
                            </div>
                            <div className="mt-0.5 truncate text-[11.5px] text-[var(--mute)]">
                              {hit.title ?? hit.snippet}
                            </div>
                            {xr && xr.matchedTerms.length > 0 && (
                              <div className="mt-1 flex flex-wrap gap-1">
                                {xr.matchedTerms.slice(0, 4).map((t) => (
                                  <span
                                    key={t}
                                    className="rounded bg-[var(--sunk)] px-1 font-mono text-[10px] text-[var(--ink)]"
                                  >
                                    {t}
                                  </span>
                                ))}
                              </div>
                            )}
                          </td>
                          <td className="tabular-nums px-2 py-2.5 text-center font-mono text-[var(--mute)]">
                            {xr?.denseRank ?? "–"}
                          </td>
                          <td className="tabular-nums px-2 py-2.5 text-center font-mono text-[var(--mute)]">
                            {xr?.lexicalRank ?? "–"}
                          </td>
                          <td className="tabular-nums px-2 py-2.5 text-center font-mono text-[var(--mute)]">
                            {xr?.visualRank ?? "–"}
                          </td>
                          <td className="tabular-nums px-2 py-2.5 text-center font-mono text-[var(--mute)]">
                            {xr?.rrfRank ?? "–"}
                          </td>
                          <td className="tabular-nums px-2 py-2.5 text-center font-mono font-bold text-[var(--ink)]">
                            {xr?.finalRank ?? "–"}
                          </td>
                          <td className="tabular-nums px-3 py-2.5 text-right font-mono">
                            {delta !== undefined ? (
                              <span
                                className={`cr-badge !text-[10.5px] ${
                                  delta > 0
                                    ? "cr-badge-ok"
                                    : delta < 0
                                      ? "cr-badge-warn"
                                      : ""
                                }`}
                              >
                                {delta > 0 ? `+${delta} ↑` : delta < 0 ? `${delta} ↓` : "0"}
                              </span>
                            ) : (
                              <span className="cr-badge !text-[10.5px]">NEW</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}
