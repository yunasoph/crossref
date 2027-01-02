"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import {
  client,
  type CopilotDonePayload,
  type CopilotDriftNote,
  type CopilotVerification,
  type SearchHit,
  type SearchScope,
} from "@/lib/client";
import {
  formatClock,
  formatFriendlyCitation,
  formatMs,
  formatPct,
  tokenizeCitedText,
} from "@/lib/format";
import {
  AlertIcon,
  CheckCircleIcon,
  ChevronDownIcon,
  CloseIcon,
  SendIcon,
  SparklesIcon,
} from "./icons";

export interface TutorQuickPrompt {
  id: number;
  question: string;
  scope?: SearchScope;
}

interface TutorTurn {
  id: number;
  question: string;
  cards: SearchHit[];
  driftNotes: CopilotDriftNote[];
  part1Text: string;
  verification: CopilotVerification | null;
  part2Text: string;
  doneStats: CopilotDonePayload | null;
  error: string | null;
  streaming: boolean;
}

interface TutorPanelProps {
  variant: "inline" | "docked";
  onClose?: () => void;
  workspaceSlug: string;
  workspaceReady: boolean;
  currentVideoSec: number;
  activeContextChip?: { label: string; prompt: string; scope?: SearchScope } | null;
  starterPrompts?: string[];
  queuedPrompt?: TutorQuickPrompt | null;
  inputRef?: React.RefObject<HTMLInputElement | null>;
  onJumpToHit: (hit: SearchHit) => void;
  onJumpToDrift: (note: CopilotDriftNote) => void;
}

const CITE_CLASS: Record<SearchHit["modality"], string> = {
  video: "cr-cite-video",
  visual: "cr-cite-visual",
  pdf: "cr-cite-pdf",
  github: "cr-cite-github",
};

export function TutorPanel({
  variant,
  onClose,
  workspaceSlug,
  workspaceReady,
  currentVideoSec,
  activeContextChip = null,
  starterPrompts = [],
  queuedPrompt = null,
  inputRef,
  onJumpToHit,
  onJumpToDrift,
}: TutorPanelProps) {
  const [question, setQuestion] = useState("");
  const [includeDeepDive, setIncludeDeepDive] = useState(true);
  const [turns, setTurns] = useState<TutorTurn[]>([]);
  const [expandedTurnId, setExpandedTurnId] = useState<number | null>(null);
  const [hoveredCite, setHoveredCite] = useState<{ turnId: number; label: string } | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const turnSeqRef = useRef(0);
  const lastQueuedIdRef = useRef<number | null>(null);
  const prevSlugRef = useRef<string>(workspaceSlug);
  const scrollBodyRef = useRef<HTMLDivElement>(null);
  const localInputRef = useRef<HTMLInputElement>(null);
  const resolvedInputRef = inputRef ?? localInputRef;

  const isStreaming = turns.some((t) => t.streaming);

  // Reset conversation cleanly only when switching to a different workspace.
  useEffect(() => {
    if (prevSlugRef.current === workspaceSlug) return;
    prevSlugRef.current = workspaceSlug;
    abortRef.current?.abort();
    lastQueuedIdRef.current = null;
    setTurns([]);
    setExpandedTurnId(null);
    setHoveredCite(null);
    setQuestion("");
  }, [workspaceSlug]);

  // Keep latest turn gently scrolled into view while streaming.
  const latestTurn = turns[turns.length - 1];
  const latestPart1Len = latestTurn?.part1Text.length ?? 0;
  const latestPart2Len = latestTurn?.part2Text.length ?? 0;
  useEffect(() => {
    const el = scrollBodyRef.current;
    if (!el || turns.length === 0) return;
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [turns.length, latestPart1Len, latestPart2Len]);

  const submitQuestion = useCallback(
    async (rawText: string, overrideScope?: SearchScope) => {
      const trimmed = rawText.trim();
      if (!trimmed || !workspaceSlug || !workspaceReady) return;

      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      turnSeqRef.current += 1;
      const turnId = turnSeqRef.current;

      const initialTurn: TutorTurn = {
        id: turnId,
        question: trimmed,
        cards: [],
        driftNotes: [],
        part1Text: "",
        verification: null,
        part2Text: "",
        doneStats: null,
        error: null,
        streaming: true,
      };

      setTurns((prev) => [
        ...prev.map((t) => (t.streaming ? { ...t, streaming: false } : t)),
        initialTurn,
      ]);
      setQuestion("");
      setHoveredCite(null);

      const patchTurn = (updater: (t: TutorTurn) => TutorTurn) => {
        setTurns((prev) => prev.map((t) => (t.id === turnId ? updater(t) : t)));
      };

      try {
        await client.askCopilot(
          workspaceSlug,
          {
            question: trimmed,
            scope: overrideScope ?? "all",
            includeDeepDive,
            currentVideoSec,
          },
          {
            onEvidence: (ev) => {
              patchTurn((t) => ({ ...t, cards: ev.cards, driftNotes: ev.driftNotes }));
            },
            onSourceToken: (tok) => {
              patchTurn((t) => ({ ...t, part1Text: t.part1Text + tok }));
            },
            onVerification: (ver) => {
              patchTurn((t) => ({ ...t, verification: ver }));
            },
            onDeepDiveToken: (tok) => {
              patchTurn((t) => ({ ...t, part2Text: t.part2Text + tok }));
            },
            onDone: (stats) => {
              patchTurn((t) => ({ ...t, doneStats: stats }));
            },
          },
          ctrl.signal,
        );
      } catch (err) {
        if (!ctrl.signal.aborted) {
          patchTurn((t) => ({
            ...t,
            error: err instanceof Error ? err.message : "Could not reach the AI Tutor.",
          }));
        }
      } finally {
        patchTurn((t) => ({ ...t, streaming: false }));
      }
    },
    [workspaceSlug, workspaceReady, includeDeepDive, currentVideoSec],
  );

  // Trigger prompts queued from sibling panes ("Explain slide", "Explain code").
  useEffect(() => {
    if (!queuedPrompt || queuedPrompt.id === lastQueuedIdRef.current) return;
    lastQueuedIdRef.current = queuedPrompt.id;
    void submitQuestion(queuedPrompt.question, queuedPrompt.scope);
  }, [queuedPrompt, submitQuestion]);

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    void submitQuestion(question);
  }

  function stopStreaming() {
    abortRef.current?.abort();
    setTurns((prev) => prev.map((t) => (t.streaming ? { ...t, streaming: false } : t)));
  }

  function clearConversation() {
    abortRef.current?.abort();
    setTurns([]);
    setExpandedTurnId(null);
    setHoveredCite(null);
  }

  const paneClass =
    variant === "docked"
      ? "cr-pane cr-pane-tutor cr-tutor-docked flex flex-col"
      : "cr-pane cr-pane-tutor flex flex-col";

  const bodyHeightClass = variant === "docked" ? "h-[410px]" : "h-[452px]";

  return (
    <aside className={paneClass} aria-label="AI Tutor">
      {/* Compact Header */}
      <div className="flex h-[46px] shrink-0 items-center justify-between gap-2 border-b border-[var(--line)] px-3.5">
        <div className="flex items-center gap-2">
          <SparklesIcon width={15} height={15} style={{ color: "var(--code)" }} />
          <span className="text-[13.5px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
            AI Tutor
          </span>
          <span className="rounded-full bg-[color-mix(in_srgb,var(--ok)_11%,transparent)] px-2 py-0.5 text-[10.5px] font-semibold text-[var(--ok)]">
            Grounded
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {turns.length > 0 && (
            <button
              type="button"
              onClick={clearConversation}
              className="cursor-pointer rounded-md border-0 bg-transparent px-1.5 py-0.5 text-[11.5px] font-medium text-[var(--mute)] transition-colors hover:bg-[var(--sunk)] hover:text-[var(--ink)]"
            >
              Clear
            </button>
          )}
          {variant === "docked" && onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Hide AI Tutor"
              title="Hide AI Tutor (Ctrl/Cmd + J)"
              className="cr-control inline-flex items-center justify-center !p-1"
            >
              <CloseIcon width={13} height={13} />
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Conversation Body */}
      <div
        ref={scrollBodyRef}
        className={`${bodyHeightClass} flex flex-col gap-4 overflow-y-auto px-4 py-4`}
      >
        {turns.length === 0 ? (
          <div className="my-auto flex flex-col items-start gap-3">
            <div>
              <p className="m-0 text-[14px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
                Ask anything about this talk
              </p>
              <p className="m-0 mt-1 text-[12.5px] leading-[1.55] text-[var(--mute)]">
                Every claim links straight to the exact timestamp, slide, or line of code—never
                blocking your view.
              </p>
            </div>

            {starterPrompts.length > 0 && (
              <div className="flex w-full flex-col gap-1.5">
                {starterPrompts.slice(0, 3).map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    disabled={!workspaceReady}
                    onClick={() => void submitQuestion(prompt)}
                    className="w-full cursor-pointer rounded-xl border border-[var(--line)] bg-[var(--sunk)] px-3 py-2 text-left text-[12.5px] leading-[1.4] text-[var(--ink)] transition-colors hover:border-[color-mix(in_srgb,var(--code)_45%,var(--line))] hover:bg-[var(--elevated)] disabled:cursor-default disabled:opacity-50"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          turns.map((turn) => {
            const cardsByLabel = new Map<string, SearchHit>();
            for (const c of turn.cards) cardsByLabel.set(c.citation, c);

            const segments = tokenizeCitedText(turn.part1Text);
            const isExpanded = expandedTurnId === turn.id;
            const hoveredCard =
              hoveredCite && hoveredCite.turnId === turn.id
                ? cardsByLabel.get(hoveredCite.label) ?? null
                : null;

            const statusDotColor = turn.verification
              ? turn.verification.abstained
                ? "var(--mute)"
                : turn.verification.faithfulnessScore >= 0.7
                  ? "var(--ok)"
                  : "var(--warn)"
              : "var(--code)";

            return (
              <div key={turn.id} className="flex flex-col gap-2.5">
                {/* User Bubble */}
                <div className="flex justify-end">
                  <div className="max-w-[88%] rounded-2xl rounded-br-sm bg-[var(--ink)] px-3.5 py-2 text-[13px] leading-[1.45] text-[var(--panel)]">
                    {turn.question}
                  </div>
                </div>

                {/* Assistant Editorial Answer */}
                <div className="flex flex-col gap-2">
                  {turn.error ? (
                    <div className="rounded-xl border border-[color-mix(in_srgb,var(--err)_35%,var(--line))] bg-[color-mix(in_srgb,var(--err)_8%,var(--panel))] px-3 py-2 text-[12.5px] text-[var(--err)]">
                      {turn.error}
                    </div>
                  ) : (
                    <>
                      <div className="text-[13.5px] leading-[1.68] text-[var(--ink)]">
                        {turn.part1Text ? (
                          segments.map((seg, idx) => {
                            if (seg.kind === "text") {
                              return <span key={idx}>{seg.value}</span>;
                            }
                            const card = cardsByLabel.get(seg.value);
                            const cls = card ? CITE_CLASS[card.modality] : "cr-cite-github";
                            const friendly = formatFriendlyCitation(seg.value, card);
                            return (
                              <button
                                key={idx}
                                type="button"
                                className={`cr-citation-pill !px-1.5 !py-0 !text-[11px] ${cls}`}
                                title={card?.title ?? seg.value}
                                onMouseEnter={() =>
                                  setHoveredCite({ turnId: turn.id, label: seg.value })
                                }
                                onMouseLeave={() =>
                                  setHoveredCite((prev) =>
                                    prev?.turnId === turn.id && prev.label === seg.value
                                      ? null
                                      : prev,
                                  )
                                }
                                onFocus={() =>
                                  setHoveredCite({ turnId: turn.id, label: seg.value })
                                }
                                onBlur={() =>
                                  setHoveredCite((prev) =>
                                    prev?.turnId === turn.id && prev.label === seg.value
                                      ? null
                                      : prev,
                                  )
                                }
                                onClick={() => {
                                  if (card) onJumpToHit(card);
                                }}
                              >
                                {friendly}
                              </button>
                            );
                          })
                        ) : (
                          <span className="inline-flex items-center gap-2 text-[12.5px] text-[var(--mute)]">
                            <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--code)]" />
                            <span>Thinking from the talk…</span>
                          </span>
                        )}
                      </div>

                      {/* Subtle Inline Citation Hover Preview */}
                      {hoveredCard && (
                        <div className="rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[11.5px]">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono font-semibold text-[var(--code)]">
                              {formatFriendlyCitation(hoveredCard.citation, hoveredCard)}
                            </span>
                            <span className="text-[10.5px] text-[var(--mute)]">Click to jump</span>
                          </div>
                          <p className="m-0 mt-0.5 line-clamp-2 leading-[1.45] text-[var(--mute)]">
                            {hoveredCard.snippet}
                          </p>
                        </div>
                      )}

                      {/* Soft Intuition / Part 2 */}
                      {turn.part2Text && (
                        <div className="border-t border-[var(--line)] pt-2">
                          <div className="mb-0.5 text-[10.5px] font-semibold uppercase tracking-wide text-[var(--mute)]">
                            Intuition · General Context
                          </div>
                          <p className="m-0 whitespace-pre-wrap text-[12.5px] leading-[1.58] text-[var(--mute)]">
                            {turn.part2Text}
                          </p>
                        </div>
                      )}

                      {/* Quiet Collapsible Verification & Sources Disclosure */}
                      {(turn.verification || turn.cards.length > 0) && (
                        <div className="pt-0.5">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedTurnId((prev) => (prev === turn.id ? null : turn.id))
                            }
                            aria-expanded={isExpanded}
                            className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-1 text-[11px] font-medium text-[var(--mute)] transition-colors hover:border-[color-mix(in_srgb,var(--code)_38%,var(--line))] hover:text-[var(--ink)]"
                          >
                            <span
                              className="h-1.5 w-1.5 rounded-full"
                              style={{ backgroundColor: statusDotColor }}
                            />
                            <span>
                              {turn.verification
                                ? turn.verification.abstained
                                  ? "Not in talk · Abstained"
                                  : turn.verification.faithfulnessScore >= 0.7
                                    ? `Verified · ${formatPct(turn.verification.faithfulnessScore)} · ${turn.cards.length} sources`
                                    : turn.verification.faithfulnessScore >= 0.4
                                      ? `Partial · ${formatPct(turn.verification.faithfulnessScore)} · ${turn.cards.length} sources`
                                      : `Checked · ${turn.cards.length} sources`
                                : `${turn.cards.length} sources · verifying…`}
                            </span>
                            {turn.driftNotes.length > 0 && (
                              <span className="font-semibold text-[var(--warn)]">
                                · {turn.driftNotes.length} drift
                              </span>
                            )}
                            <ChevronDownIcon
                              width={12}
                              height={12}
                              className={`transition-transform ${isExpanded ? "rotate-180" : ""}`}
                            />
                          </button>

                          {isExpanded && (
                            <div className="mt-2 space-y-2 rounded-xl border border-[var(--line)] bg-[var(--sunk)] p-2.5">
                              {turn.driftNotes.length > 0 && (
                                <div className="space-y-1">
                                  {turn.driftNotes.map((note, idx) => (
                                    <button
                                      key={`${note.videoSymbol}-${idx}`}
                                      type="button"
                                      onClick={() => onJumpToDrift(note)}
                                      className="flex w-full cursor-pointer items-start gap-1.5 rounded-lg border border-[color-mix(in_srgb,var(--warn)_30%,var(--line))] bg-[var(--panel)] px-2 py-1.5 text-left text-[11.5px]"
                                    >
                                      <AlertIcon
                                        width={12}
                                        height={12}
                                        className="mt-0.5 shrink-0"
                                        style={{ color: "var(--warn)" }}
                                      />
                                      <div className="min-w-0">
                                        <span className="font-mono font-semibold text-[var(--ink)]">
                                          {note.videoSymbol}
                                        </span>
                                        {note.currentSymbol && (
                                          <span className="font-mono text-[var(--mute)]">
                                            {" "}
                                            → {note.currentSymbol}
                                          </span>
                                        )}{" "}
                                        <span className="text-[var(--warn)]">
                                          ({note.status.replaceAll("_", " ").toLowerCase()})
                                        </span>
                                      </div>
                                    </button>
                                  ))}
                                </div>
                              )}

                              {turn.cards.length > 0 && (
                                <div className="space-y-1">
                                  <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[var(--mute)]">
                                    Cited Sources
                                  </div>
                                  {turn.cards.slice(0, 6).map((card) => (
                                    <button
                                      key={`${card.modality}-${card.id}`}
                                      type="button"
                                      onClick={() => onJumpToHit(card)}
                                      className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2 py-1.5 text-left text-[11.5px] hover:border-[var(--code)]"
                                    >
                                      <div className="flex min-w-0 items-center gap-1.5">
                                        <span
                                          className={`cr-citation-pill !m-0 shrink-0 !text-[10px] ${CITE_CLASS[card.modality]}`}
                                        >
                                          {formatFriendlyCitation(card.citation, card)}
                                        </span>
                                        <span className="truncate text-[var(--ink)]">
                                          {card.title ?? card.snippet}
                                        </span>
                                      </div>
                                      {card.startSec !== undefined && (
                                        <span className="tabular-nums shrink-0 font-mono text-[10px] text-[var(--mute)]">
                                          {formatClock(card.startSec)}
                                        </span>
                                      )}
                                    </button>
                                  ))}
                                </div>
                              )}

                              {turn.verification && turn.verification.sentences.length > 0 && (
                                <div className="space-y-1 border-t border-[var(--line)] pt-2">
                                  <div className="flex items-center justify-between text-[10.5px] font-semibold uppercase tracking-wide text-[var(--mute)]">
                                    <span>Claim Audit</span>
                                    <span className="tabular-nums font-mono">
                                      {formatMs(turn.verification.latencyMs)}
                                    </span>
                                  </div>
                                  {turn.verification.sentences.map((s) => (
                                    <div
                                      key={s.index}
                                      className="flex items-start justify-between gap-2 rounded-lg bg-[var(--panel)] px-2 py-1.5 text-[11px]"
                                    >
                                      <span className="text-[var(--ink)]">
                                        {s.cleanedClaim || s.sentence}
                                      </span>
                                      <span
                                        className={`cr-badge shrink-0 !px-1.5 !py-0 !text-[10px] ${
                                          s.verdict === "VERIFIED"
                                            ? "cr-badge-ok"
                                            : s.verdict === "PARTIAL"
                                              ? "cr-badge-warn"
                                              : "cr-badge-err"
                                        }`}
                                      >
                                        <CheckCircleIcon width={9} height={9} />
                                        <span>{formatPct(s.entailmentScore)}</span>
                                      </span>
                                    </div>
                                  ))}
                                </div>
                              )}

                              {turn.doneStats && (
                                <div className="tabular-nums flex flex-wrap gap-2.5 border-t border-[var(--line)] pt-1.5 font-mono text-[10px] text-[var(--mute)]">
                                  <span>Search {formatMs(turn.doneStats.retrievalMs)}</span>
                                  <span>Draft {formatMs(turn.doneStats.part1Ms)}</span>
                                  <span>Check {formatMs(turn.doneStats.nliMs)}</span>
                                  <span>Total {formatMs(turn.doneStats.totalMs)}</span>
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Pinned Minimal Composer */}
      <div className="shrink-0 border-t border-[var(--line)] px-3.5 py-2.5">
        {activeContextChip && (
          <div className="mb-2 flex items-center gap-1.5">
            <button
              type="button"
              disabled={!workspaceReady || isStreaming}
              onClick={() =>
                void submitQuestion(activeContextChip.prompt, activeContextChip.scope)
              }
              className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[color-mix(in_srgb,var(--code)_35%,var(--line))] bg-[color-mix(in_srgb,var(--code)_9%,var(--panel))] px-2.5 py-0.5 text-[11.5px] font-medium text-[var(--code)] transition-colors hover:bg-[color-mix(in_srgb,var(--code)_15%,var(--panel))] disabled:cursor-default disabled:opacity-50"
            >
              <SparklesIcon width={11} height={11} />
              <span>{activeContextChip.label}</span>
            </button>
          </div>
        )}

        <form
          onSubmit={handleSubmit}
          className="flex items-center gap-1.5 rounded-xl border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-1.5 focus-within:border-[color-mix(in_srgb,var(--code)_55%,var(--line))]"
        >
          <input
            ref={resolvedInputRef}
            type="text"
            aria-label="Ask AI Tutor"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={!workspaceSlug || !workspaceReady}
            placeholder={
              workspaceReady ? "Ask a question about this talk…" : "Indexing workspace…"
            }
            className="min-w-0 flex-1 border-0 bg-transparent px-1 py-1 text-[13px] outline-none placeholder:text-[var(--mute)]"
          />

          <button
            type="button"
            aria-pressed={includeDeepDive}
            title="Include general-knowledge intuition below the grounded answer"
            onClick={() => setIncludeDeepDive((v) => !v)}
            className={`shrink-0 cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-medium transition-colors ${
              includeDeepDive
                ? "border-[color-mix(in_srgb,var(--code)_40%,var(--line))] bg-[color-mix(in_srgb,var(--code)_12%,var(--panel))] text-[var(--code)]"
                : "border-[var(--line)] bg-transparent text-[var(--mute)]"
            }`}
          >
            Deep-dive
          </button>

          {isStreaming ? (
            <button
              type="button"
              onClick={stopStreaming}
              className="shrink-0 cursor-pointer rounded-lg border border-[color-mix(in_srgb,var(--err)_35%,var(--line))] bg-[var(--panel)] px-2 py-1 text-[11px] font-semibold text-[var(--err)]"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              aria-label="Send question"
              disabled={!workspaceSlug || !workspaceReady || !question.trim()}
              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-lg border-0 bg-[var(--ink)] text-[var(--panel)] transition-opacity hover:opacity-90 disabled:cursor-default disabled:opacity-35"
            >
              <SendIcon width={13} height={13} />
            </button>
          )}
        </form>
      </div>
    </aside>
  );
}
