"use client";

import { useMemo, useRef, useState, type FormEvent } from "react";
import {
  client,
  type CopilotDonePayload,
  type CopilotDriftNote,
  type CopilotVerification,
  type SearchHit,
  type SearchScope,
} from "@/lib/client";
import { formatClock, formatMs, formatPct, tokenizeCitedText } from "@/lib/format";
import { AlertIcon, CheckCircleIcon, CloseIcon, SparklesIcon } from "./icons";

interface CopilotDrawerProps {
  open: boolean;
  onClose: () => void;
  workspaceSlug: string;
  currentVideoSec: number;
  onJumpToHit: (hit: SearchHit) => void;
  onJumpToDrift: (note: CopilotDriftNote) => void;
}

const CITE_CLASS: Record<SearchHit["modality"], string> = {
  video: "cr-cite-video",
  visual: "cr-cite-visual",
  pdf: "cr-cite-pdf",
  github: "cr-cite-github",
};

export function CopilotDrawer({
  open,
  onClose,
  workspaceSlug,
  currentVideoSec,
  onJumpToHit,
  onJumpToDrift,
}: CopilotDrawerProps) {
  const [question, setQuestion] = useState("");
  const [scope, setScope] = useState<SearchScope>("all");
  const [includeDeepDive, setIncludeDeepDive] = useState(true);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [cards, setCards] = useState<SearchHit[]>([]);
  const [driftNotes, setDriftNotes] = useState<CopilotDriftNote[]>([]);
  const [part1Text, setPart1Text] = useState("");
  const [verification, setVerification] = useState<CopilotVerification | null>(null);
  const [deepDiveTitle, setDeepDiveTitle] = useState<string | null>(null);
  const [part2Text, setPart2Text] = useState("");
  const [deepDiveExpanded, setDeepDiveExpanded] = useState(true);
  const [showAudit, setShowAudit] = useState(false);
  const [doneStats, setDoneStats] = useState<CopilotDonePayload | null>(null);
  const [hoveredCitation, setHoveredCitation] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const cardsByLabel = useMemo(() => {
    const map = new Map<string, SearchHit>();
    for (const card of cards) {
      map.set(card.citation, card);
    }
    return map;
  }, [cards]);

  const citedSegments = useMemo(() => tokenizeCitedText(part1Text), [part1Text]);

  if (!open) return null;

  async function handleAsk(e: FormEvent) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || !workspaceSlug) return;

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setStreaming(true);
    setError(null);
    setCards([]);
    setDriftNotes([]);
    setPart1Text("");
    setVerification(null);
    setDeepDiveTitle(null);
    setPart2Text("");
    setDoneStats(null);
    setHoveredCitation(null);
    setShowAudit(false);

    try {
      await client.askCopilot(
        workspaceSlug,
        {
          question: trimmed,
          scope,
          includeDeepDive,
          currentVideoSec,
        },
        {
          onEvidence: (ev) => {
            setCards(ev.cards);
            setDriftNotes(ev.driftNotes);
          },
          onSourceToken: (tok) => {
            setPart1Text((prev) => prev + tok);
          },
          onVerification: (ver) => {
            setVerification(ver);
          },
          onDeepDiveStart: (title) => {
            setDeepDiveTitle(title);
          },
          onDeepDiveToken: (tok) => {
            setPart2Text((prev) => prev + tok);
          },
          onDone: (stats) => {
            setDoneStats(stats);
          },
        },
        ctrl.signal,
      );
    } catch (err) {
      if (!ctrl.signal.aborted) {
        setError(err instanceof Error ? err.message : "Copilot request failed.");
      }
    } finally {
      setStreaming(false);
    }
  }

  function stopStreaming() {
    abortRef.current?.abort();
    setStreaming(false);
  }

  const faithBadgeClass = verification
    ? verification.abstained
      ? "cr-badge"
      : verification.faithfulnessScore >= 0.9
        ? "cr-badge cr-badge-ok"
        : verification.faithfulnessScore >= 0.7
          ? "cr-badge cr-badge-warn"
          : "cr-badge cr-badge-err"
    : "cr-badge";

  const hoveredCard = hoveredCitation ? cardsByLabel.get(hoveredCitation) ?? null : null;

  return (
    <div
      className="cr-drawer-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside
        className="cr-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Two-Part AI Tutor"
      >
        <div className="flex items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <SparklesIcon width={17} height={17} style={{ color: "var(--code)" }} />
            <h2 className="m-0 text-[16px] font-semibold tracking-[-0.02em]">
              Two-Part AI Tutor
            </h2>
          </div>
          <button type="button" onClick={onClose} className="cr-control inline-flex items-center gap-1">
            <CloseIcon width={14} height={14} />
            <span>Close</span>
          </button>
        </div>

        {/* Question Form */}
        <form onSubmit={(e) => void handleAsk(e)} className="border-b border-[var(--line)] bg-[var(--sunk)] px-5 py-3.5">
          <div className="flex gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a grounded question about the video, slides, or code…"
              disabled={!workspaceSlug || streaming}
              className="min-w-0 flex-1 rounded-lg border border-[var(--line)] bg-[var(--panel)] px-3 py-2 text-[13.5px]"
            />
            {streaming ? (
              <button type="button" onClick={stopStreaming} className="cr-control font-semibold text-[var(--err)]">
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!workspaceSlug || !question.trim()}
                className="cr-primary"
              >
                Ask
              </button>
            )}
          </div>

          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px]">
            <div className="flex items-center gap-1.5">
              <span className="text-[var(--mute)]">Scope:</span>
              <select
                aria-label="Copilot search scope"
                value={scope}
                onChange={(e) => setScope(e.target.value as SearchScope)}
                className="cr-control !py-0.5 !text-[12px]"
              >
                <option value="all">All sources</option>
                <option value="video">Video audio</option>
                <option value="visual">Keyframes</option>
                <option value="pdf">PDF slides</option>
                <option value="github">Code repo</option>
              </select>
            </div>

            <label className="inline-flex cursor-pointer items-center gap-1.5 text-[var(--mute)]">
              <input
                type="checkbox"
                checked={includeDeepDive}
                onChange={(e) => setIncludeDeepDive(e.target.checked)}
                className="accent-[var(--code)]"
              />
              <span>Include Concept Deep-Dive</span>
            </label>
          </div>
        </form>

        {/* Scrollable Answer Body */}
        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {error && (
            <div className="rounded-xl border border-[color-mix(in_srgb,var(--err)_35%,var(--line))] bg-[color-mix(in_srgb,var(--err)_8%,var(--panel))] px-3.5 py-2.5 text-[13px] text-[var(--err)]">
              {error}
            </div>
          )}

          {!streaming && !part1Text && cards.length === 0 && !error && (
            <div className="rounded-xl border border-dashed border-[var(--line)] bg-[var(--sunk)] p-5 text-[13px] text-[var(--mute)]">
              <p className="m-0 font-medium text-[var(--ink)]">Citation-locked answers + real-time NLI verification</p>
              <p className="m-0 mt-1.5">
                <strong>Part 1</strong> answers strictly from indexed video moments, keyframes,
                PDF pages, and repository code with live <code>nli-deberta-v3-small</code> verification.
                <strong> Part 2</strong> adds optional general-knowledge intuition without affecting Part 1&apos;s score.
              </p>
            </div>
          )}

          {/* Evidence Cards */}
          {cards.length > 0 && (
            <div>
              <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--mute)]">
                Retrieved evidence ({cards.length})
              </div>
              <div className="flex gap-2 overflow-x-auto pb-1">
                {cards.map((card) => (
                  <button
                    key={`${card.modality}-${card.id}`}
                    type="button"
                    onClick={() => onJumpToHit(card)}
                    className="w-[180px] shrink-0 cursor-pointer rounded-lg border border-[var(--line)] bg-[var(--sunk)] p-2 text-left transition-colors hover:border-[var(--code)]"
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className={`cr-citation-pill !m-0 !text-[10px] ${CITE_CLASS[card.modality]}`}>
                        {card.citation}
                      </span>
                      {card.startSec !== undefined && (
                        <span className="tabular-nums font-mono text-[10px] text-[var(--mute)]">
                          {formatClock(card.startSec)}
                        </span>
                      )}
                    </div>
                    <p className="m-0 mt-1 line-clamp-2 text-[11px] leading-[1.4] text-[var(--ink)]">
                      {card.title ?? card.snippet}
                    </p>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Drift Notes */}
          {driftNotes.length > 0 && (
            <div className="space-y-1.5">
              {driftNotes.map((note, idx) => (
                <button
                  key={`${note.videoSymbol}-${idx}`}
                  type="button"
                  onClick={() => onJumpToDrift(note)}
                  className="flex w-full cursor-pointer items-start gap-2 rounded-lg border border-[color-mix(in_srgb,var(--warn)_35%,var(--line))] bg-[color-mix(in_srgb,var(--warn)_9%,var(--panel))] px-3 py-2 text-left text-[12px]"
                >
                  <AlertIcon width={14} height={14} className="mt-0.5 shrink-0" style={{ color: "var(--warn)" }} />
                  <div className="min-w-0">
                    <span className="font-mono font-semibold text-[var(--ink)]">
                      {note.videoSymbol}
                    </span>
                    {note.currentSymbol && (
                      <span className="font-mono text-[var(--mute)]"> → {note.currentSymbol}</span>
                    )}{" "}
                    <span className="text-[var(--warn)]">({note.status.replaceAll("_", " ")})</span>
                    <div className="truncate text-[11.5px] text-[var(--mute)]">{note.explanation}</div>
                  </div>
                </button>
              ))}
            </div>
          )}

          {/* Part 1: Verified Source Answer */}
          {(part1Text || streaming) && (
            <div className="relative rounded-xl border border-[var(--line)] border-l-[3px] border-l-[var(--code)] bg-[var(--panel)] p-4 shadow-sm">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="text-[12px] font-semibold uppercase tracking-wide text-[var(--code)]">
                  Part 1 · Verified Source Answer
                </span>
                {verification ? (
                  <button
                    type="button"
                    onClick={() => setShowAudit((prev) => !prev)}
                    className={`${faithBadgeClass} cursor-pointer`}
                  >
                    <CheckCircleIcon width={12} height={12} />
                    <span>
                      {verification.abstained
                        ? "Not in Sources · Abstained"
                        : `${formatPct(verification.faithfulnessScore)} Verified (${verification.verifiedCount}/${verification.sentences.length})`}
                    </span>
                  </button>
                ) : (
                  <span className="cr-badge">
                    {part1Text ? "Verifying claims…" : "Streaming…"}
                  </span>
                )}
              </div>

              <div className="text-[14px] leading-[1.68] text-[var(--ink)]">
                {part1Text ? (
                  citedSegments.map((seg, idx) => {
                    if (seg.kind === "text") {
                      return <span key={idx}>{seg.value}</span>;
                    }
                    const card = cardsByLabel.get(seg.value);
                    const cls = card ? CITE_CLASS[card.modality] : "cr-cite-github";
                    return (
                      <button
                        key={idx}
                        type="button"
                        className={`cr-citation-pill ${cls}`}
                        onMouseEnter={() => setHoveredCitation(seg.value)}
                        onMouseLeave={() => setHoveredCitation((prev) => (prev === seg.value ? null : prev))}
                        onFocus={() => setHoveredCitation(seg.value)}
                        onBlur={() => setHoveredCitation((prev) => (prev === seg.value ? null : prev))}
                        onClick={() => {
                          if (card) onJumpToHit(card);
                        }}
                      >
                        {seg.value}
                      </button>
                    );
                  })
                ) : (
                  <span className="italic text-[var(--mute)]">Drafting grounded response…</span>
                )}
              </div>

              {/* Hover-Preview Citation Card */}
              {hoveredCard && (
                <div className="mt-3 rounded-lg border border-[var(--code)] bg-[var(--sunk)] p-2.5 text-[12px] shadow-sm">
                  <div className="flex items-center justify-between gap-2">
                    <strong className="font-mono text-[11px] text-[var(--code)]">
                      {hoveredCard.citation}
                    </strong>
                    <span className="text-[10.5px] text-[var(--mute)]">Click pill to jump</span>
                  </div>
                  {hoveredCard.title && (
                    <div className="mt-0.5 font-medium text-[var(--ink)]">{hoveredCard.title}</div>
                  )}
                  <p className="m-0 mt-0.5 line-clamp-3 text-[11.5px] text-[var(--mute)]">
                    {hoveredCard.snippet}
                  </p>
                </div>
              )}

              {/* Collapsible Sentence-Level NLI Audit */}
              {showAudit && verification && verification.sentences.length > 0 && (
                <div className="mt-3 space-y-1.5 border-t border-[var(--line)] pt-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--mute)]">
                    Sentence-level NLI audit ({formatMs(verification.latencyMs)})
                  </div>
                  {verification.sentences.map((s) => (
                    <div
                      key={s.index}
                      className="rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[12px]"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-[var(--ink)]">{s.cleanedClaim || s.sentence}</span>
                        <span
                          className={`cr-badge shrink-0 !text-[10px] ${
                            s.verdict === "VERIFIED"
                              ? "cr-badge-ok"
                              : s.verdict === "PARTIAL"
                                ? "cr-badge-warn"
                                : "cr-badge-err"
                          }`}
                        >
                          {s.verdict} · {formatPct(s.entailmentScore)}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Part 2: Concept Deep-Dive (General Context) */}
          {(deepDiveTitle || part2Text) && (
            <div className="rounded-xl border border-dashed border-[var(--line)] bg-[var(--sunk)] p-4">
              <div className="flex items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[12px] font-semibold text-[var(--ink)]">
                    {deepDiveTitle ?? "Part 2 · Concept Deep-Dive"}
                  </span>
                  <span className="cr-badge !text-[10.5px]">General Knowledge</span>
                </div>
                <button
                  type="button"
                  onClick={() => setDeepDiveExpanded((v) => !v)}
                  className="cursor-pointer border-0 bg-transparent text-[12px] font-medium text-[var(--code)]"
                >
                  {deepDiveExpanded ? "Collapse" : "Expand"}
                </button>
              </div>
              {deepDiveExpanded && (
                <p className="m-0 mt-2 whitespace-pre-wrap text-[13.5px] leading-[1.62] text-[var(--mute)]">
                  {part2Text || "Loading background intuition…"}
                </p>
              )}
            </div>
          )}

          {doneStats && (
            <div className="tabular-nums flex flex-wrap gap-3 font-mono text-[11px] text-[var(--mute)]">
              <span>Retrieval {formatMs(doneStats.retrievalMs)}</span>
              <span>Part 1 {formatMs(doneStats.part1Ms)}</span>
              <span>NLI {formatMs(doneStats.nliMs)}</span>
              {doneStats.part2Ms > 0 && <span>Part 2 {formatMs(doneStats.part2Ms)}</span>}
              <span>Total {formatMs(doneStats.totalMs)}</span>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
