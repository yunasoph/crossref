"""Two-Part Citation-Locked Copilot SSE endpoint powered by Groq + ONNX DeBERTa NLI."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, Protocol

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from backend.api.deps import (
    ensure_workspace_readable,
    get_app_settings,
    get_copilot_llm,
    get_nli_verifier,
    get_optional_current_user,
    get_presigner,
    get_query_encoder,
    get_rate_limiter,
    get_repository,
    get_reranker,
    require_db_configured,
)
from backend.api.rate_limit import SlidingWindowIpRateLimiter
from backend.config import Settings
from backend.db.repository import WorkspaceRepository
from backend.retrieval.encoders import QueryEncoderProtocol
from backend.retrieval.hybrid import execute_hybrid_search, extract_query_terms
from backend.retrieval.nli_verifier import NliVerifierProtocol
from backend.retrieval.reranker import RerankerProtocol
from backend.schemas import (
    CopilotAskRequest,
    CopilotDriftNoteOut,
    CopilotEvidenceCardOut,
    CopilotVerificationEventOut,
    SentenceVerificationOut,
)
from backend.storage.s3 import S3ObjectStorage

router = APIRouter(
    prefix="/workspaces",
    tags=["copilot"],
    dependencies=[Depends(require_db_configured)],
)

_FALLBACK_GROQ_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
_EMPTY_WORKSPACE_ABSTENTION = (
    "This topic is not covered in the indexed video segments, visual keyframes, "
    "or companion sources."
)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class CopilotLLMProtocol(Protocol):
    @property
    def is_configured(self) -> bool: ...

    def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]: ...


class ThinkTagStreamFilter:
    """Incrementally strips <think>...</think> reasoning blocks from streamed text."""

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        out: list[str] = []

        while self._buffer:
            if self._in_think:
                close_idx = self._buffer.find(_THINK_CLOSE)
                if close_idx != -1:
                    self._buffer = self._buffer[close_idx + len(_THINK_CLOSE) :]
                    self._in_think = False
                    continue
                keep = len(_THINK_CLOSE) - 1
                if len(self._buffer) > keep:
                    self._buffer = self._buffer[-keep:]
                break

            open_idx = self._buffer.find(_THINK_OPEN)
            if open_idx != -1:
                if open_idx > 0:
                    out.append(self._buffer[:open_idx])
                self._buffer = self._buffer[open_idx + len(_THINK_OPEN) :]
                self._in_think = True
                continue

            # Hold back a possible partial "<think>" prefix at the chunk tail.
            partial = 0
            max_check = min(len(_THINK_OPEN) - 1, len(self._buffer))
            for k in range(max_check, 0, -1):
                if _THINK_OPEN.startswith(self._buffer[-k:]):
                    partial = k
                    break
            emit_len = len(self._buffer) - partial
            if emit_len > 0:
                out.append(self._buffer[:emit_len])
                self._buffer = self._buffer[emit_len:]
            break

        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buffer = ""
            return ""
        tail = self._buffer
        self._buffer = ""
        return tail


class GroqStreamingChatClient:
    """OpenAI-compatible SSE streaming client targeting Groq with fallback models."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def is_configured(self) -> bool:
        return self._settings.llm_configured

    def _candidate_models(self) -> list[str]:
        models = [self._settings.copilot_model_name]
        for fallback in _FALLBACK_GROQ_MODELS:
            if fallback not in models:
                models.append(fallback)
        return models

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        if not self.is_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GROQ_API_KEY is not configured on this server.",
            )

        url = f"{self._settings.groq_api_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.groq_api_key}",
            "Content-Type": "application/json",
        }

        last_error: str | None = None
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            for model_id in self._candidate_models():
                payload: dict[str, Any] = {
                    "model": model_id,
                    "messages": list(messages),
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": True,
                }
                think_filter = ThinkTagStreamFilter()
                emitted_any = False

                async with client.stream("POST", url, headers=headers, json=payload) as response:
                    if response.status_code in {400, 404}:
                        body_bytes = await response.aread()
                        body_text = body_bytes.decode("utf-8", errors="replace")
                        low = body_text.lower()
                        if (
                            "model_not_found" in low
                            or "model_decommissioned" in low
                            or "does not exist" in low
                            or response.status_code == 404
                        ):
                            last_error = f"{model_id}: {body_text[:200]}"
                            continue
                        raise RuntimeError(
                            f"Groq API error {response.status_code}: {body_text[:300]}"
                        )

                    if response.status_code >= 400:
                        body_bytes = await response.aread()
                        body_text = body_bytes.decode("utf-8", errors="replace")
                        raise RuntimeError(
                            f"Groq API error {response.status_code}: {body_text[:300]}"
                        )

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data_raw = line[6:].strip()
                        if data_raw == "[DONE]":
                            break
                        try:
                            event_obj = json.loads(data_raw)
                        except json.JSONDecodeError:
                            continue
                        choices = event_obj.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        token = delta.get("content")
                        if not isinstance(token, str) or not token:
                            continue
                        cleaned = think_filter.feed(token)
                        if cleaned:
                            emitted_any = True
                            yield cleaned

                    flushed = think_filter.flush()
                    if flushed:
                        emitted_any = True
                        yield flushed

                if emitted_any:
                    return
                return

        raise RuntimeError(f"No available Groq chat model succeeded: {last_error}")


def _format_sse(event: str, payload: Mapping[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


def _select_relevant_drift_notes(
    drift_rows: Sequence[Mapping[str, Any]],
    question: str,
    evidence_results: Sequence[Mapping[str, Any]],
    *,
    max_notes: int = 5,
) -> list[dict[str, Any]]:
    """Select code drift events referencing symbols/files in the question or top evidence."""
    if not drift_rows:
        return []
    q_low = question.lower()
    q_terms = {t.lower() for t in extract_query_terms(question)}
    locators = {
        str(item.get("locator") or "").lower()
        for item in evidence_results
        if item.get("locator")
    }
    evidence_blob = " ".join(
        str(item.get("full_text") or item.get("snippet") or "").lower()
        for item in evidence_results
    )

    non_exact: list[tuple[int, Mapping[str, Any]]] = []
    for row in drift_rows:
        status_val = str(row.get("drift_status") or "")
        if status_val == "EXACT_MATCH":
            continue
        video_sym = str(row.get("video_symbol") or "").lower()
        current_sym = str(row.get("current_symbol") or "").lower()
        file_hint = str(row.get("video_file_hint") or "").lower()
        curr_loc = str(row.get("current_locator") or "").lower()

        score = 0
        if video_sym and (video_sym in q_low or video_sym in q_terms):
            score += 4
        if current_sym and (current_sym in q_low or current_sym in q_terms):
            score += 3
        if file_hint and (file_hint in q_low or file_hint in locators):
            score += 2
        if curr_loc and (curr_loc in q_low or curr_loc in locators):
            score += 2
        if video_sym and video_sym in evidence_blob:
            score += 1
        if current_sym and current_sym in evidence_blob:
            score += 1

        if score > 0:
            non_exact.append((score, row))

    non_exact.sort(key=lambda pair: (-pair[0], float(pair[1].get("timestamp_sec") or 0.0)))
    return [dict(row) for _, row in non_exact[:max_notes]]


def _build_part1_messages(
    question: str,
    evidence_results: Sequence[Mapping[str, Any]],
    drift_notes: Sequence[Mapping[str, Any]],
    current_video_sec: float | None,
    *,
    workspace_title: str = "",
) -> list[dict[str, str]]:
    """Build strict citation-locked system/user prompt for Part 1 (Verified Source Answer)."""
    source_blocks: list[str] = []
    valid_labels: list[str] = []
    for item in evidence_results:
        label = str(item["citation_label"])
        valid_labels.append(label)
        text = str(item.get("full_text") or item.get("snippet") or "").strip()
        title = str(item.get("title") or "").strip()
        meta_bits = [f"modality={item['modality']}"]
        if item.get("locator"):
            meta_bits.append(f"locator={item['locator']}")
        if item.get("start_sec") is not None:
            meta_bits.append(f"time={int(round(float(item['start_sec'])))}s")
        header = f"{label} ({', '.join(meta_bits)})" + (f" — {title}" if title else "")
        source_blocks.append(f"{header}\n{text}")

    drift_blocks = [
        (
            f"- {d['drift_status']}: video symbol `{d['video_symbol']}` "
            f"(at {int(round(float(d['timestamp_sec'])))}s) -> "
            f"current `{d.get('current_symbol') or 'removed'}`"
            + (f" in `{d['current_locator']}`" if d.get("current_locator") else "")
            + f" | {d['explanation']}"
        )
        for d in drift_notes
    ]

    valid_list_str = ", ".join(valid_labels)
    playback_hint = (
        f"\nActive video playback timestamp: {int(round(current_video_sec))}s."
        if current_video_sec is not None
        else ""
    )
    drift_section = (
        "\n\nCODE DRIFT NOTES (mention relevant drift with the cited video/code tags):\n"
        + "\n".join(drift_blocks)
        if drift_blocks
        else ""
    )

    system_prompt = (
        "You are CrossRef Copilot — Part 1: Verified Source Answer.\n"
        "You answer ONLY using the provided indexed evidence blocks and code drift notes.\n"
        "STRICT RULES:\n"
        "1. Every factual sentence MUST end with one or more exact inline citations copied "
        f"verbatim from: {valid_list_str}.\n"
        "2. Do NOT invent, modify, or shorten citation tags. Copy them character-for-character.\n"
        "3. State only facts directly supported by the cited evidence block so a strict "
        "sentence-by-sentence NLI entailment verifier confirms every sentence. Make every "
        "sentence self-contained: name the concrete subject explicitly instead of starting "
        "sentences with pronouns ('This mechanism', 'It', 'They'), and reuse the cited "
        "block's terminology without adding unstated qualifiers.\n"
        "4. If the question asks about a topic NOT covered by the provided evidence blocks, "
        "reply with exactly ONE short plain sentence stating: "
        "'This topic is not covered in the indexed video segments, visual keyframes, or "
        "companion sources.' Do NOT include any citation tags when abstaining.\n"
        "5. Keep Part 1 concise (2-5 short factual sentences). Do NOT add headings, general "
        "background trivia, or Markdown fences."
    )
    ws_line = f"WORKSPACE: {workspace_title}\n" if workspace_title else ""
    user_prompt = (
        f"{ws_line}QUESTION: {question}{playback_hint}\n\n"
        "INDEXED EVIDENCE BLOCKS:\n"
        + "\n\n".join(source_blocks)
        + drift_section
        + "\n\nWrite Part 1 (Verified Source Answer) following every rule strictly."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_part2_messages(
    question: str,
    part1_text: str,
    abstained: bool,
) -> list[dict[str, str]]:
    """Build clearly separated general-knowledge deep-dive prompt for Part 2."""
    context_note = (
        "Note: Part 1 determined the topic is not covered in the workspace sources, so give "
        "a clear, helpful general-knowledge explanation."
        if abstained
        else f"Part 1 summary for context only (do not repeat verbatim): {part1_text[:500]}"
    )
    system_prompt = (
        "You are CrossRef Copilot — Part 2: Concept Deep-Dive (General Context).\n"
        "Provide clear underlying intuition, prerequisites, and practical mental models "
        "from general computer science / engineering knowledge.\n"
        "STRICT RULES:\n"
        "1. Do NOT use any bracketed source citation tags such as [video:...], [frame:...], "
        "[pdf:...], or [code:...].\n"
        "2. Keep the explanation focused, well-structured, and under 180 words.\n"
        "3. Never claim that a specific video timestamp, slide, or repo line said something."
    )
    user_prompt = f"QUESTION: {question}\n{context_note}\n\nExplain the underlying concepts."
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _strip_accidental_citations(text: str) -> str:
    return re.sub(r"\[(?:video|frame|pdf|code):[^\[\]]*\]", "", text)


@router.post("/{slug}/ask")
async def ask_workspace_copilot(
    slug: str,
    payload: CopilotAskRequest,
    request: Request,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    storage: S3ObjectStorage = Depends(get_presigner),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
    encoder: QueryEncoderProtocol = Depends(get_query_encoder),  # noqa: B008
    reranker: RerankerProtocol = Depends(get_reranker),  # noqa: B008
    nli_verifier: NliVerifierProtocol = Depends(get_nli_verifier),  # noqa: B008
    llm: CopilotLLMProtocol = Depends(get_copilot_llm),  # noqa: B008
    rate_limiter: SlidingWindowIpRateLimiter = Depends(get_rate_limiter),  # noqa: B008
    current_user: dict[str, Any] | None = Depends(get_optional_current_user),  # noqa: B008
) -> StreamingResponse:
    """Two-Part SSE Copilot: evidence -> source_token -> verification -> deep_dive_token."""
    access = await ensure_workspace_readable(repo, slug, current_user)
    ws_id = access["id"]
    workspace_title = str(access.get("title") or slug)

    if not llm.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GROQ_API_KEY is not configured on this server.",
        )

    is_signed_in = current_user is not None
    decision = rate_limiter.enforce(
        request,
        bucket="copilot_ask",
        limit=settings.rate_limit_copilot_per_day * (3 if is_signed_in else 1),
        enabled=settings.rate_limit_enabled,
        subject_key=f"user:{current_user['id']}" if is_signed_in else None,
    )

    question = payload.question.strip()
    top_k = min(payload.top_k, 12)

    async def _sse_stream() -> AsyncIterator[str]:
        total_t0 = time.perf_counter()

        # 1. Multi-modal retrieval + drift context.
        search_res, drift_rows = await asyncio.gather(
            execute_hybrid_search(
                workspace_id=ws_id,
                workspace_slug=slug,
                query=question,
                mode=payload.mode,
                scope=payload.scope,
                top_k=top_k,
                include_xray=True,
                repository=repo,
                settings=settings,
                storage=storage,
                encoder=encoder,
                reranker=reranker,
                include_full_text=True,
            ),
            repo.list_workspace_drift(slug),
        )
        evidence_results: list[dict[str, Any]] = list(search_res.get("results") or [])
        retrieval_ms = float(search_res["telemetry"]["total_ms"])
        drift_notes = _select_relevant_drift_notes(
            drift_rows or [],
            question,
            evidence_results,
        )

        evidence_cards = [
            CopilotEvidenceCardOut.model_validate(
                {k: v for k, v in item.items() if k != "full_text"}
            ).model_dump(mode="json")
            for item in evidence_results
        ]
        drift_out = [
            CopilotDriftNoteOut.model_validate(d).model_dump(mode="json")
            for d in drift_notes
        ]

        yield _format_sse(
            "evidence",
            {
                "workspace_slug": slug,
                "question": question,
                "context_kind": "verified_source",
                "retrieval_ms": retrieval_ms,
                "cards": evidence_cards,
                "drift_notes": drift_out,
            },
        )

        # Build evidence map keyed by exact citation label for NLI verification.
        evidence_by_label: dict[str, str] = {}
        valid_labels: set[str] = set()
        for item in evidence_results:
            label = str(item["citation_label"])
            text = str(item.get("full_text") or item.get("snippet") or "").strip()
            valid_labels.add(label)
            item_title = str(item.get("title") or "").strip()
            prefix_bits = [f"Workspace: {workspace_title}"]
            if item_title:
                prefix_bits.append(f"Section: {item_title}")
            if item.get("locator"):
                prefix_bits.append(f"Locator: {item['locator']}")
            evidence_by_label[label] = ". ".join(prefix_bits) + f".\n{text}"
        # Append relevant drift facts only to video/visual/github citations whose text or
        # locator matches the drifted symbol so unrelated PDF premises stay crisp for NLI.
        if drift_notes and evidence_results:
            for item in evidence_results:
                modality = str(item.get("modality") or "")
                if modality == "pdf":
                    continue
                label = str(item["citation_label"])
                haystack = (
                    f"{item.get('locator') or ''} {evidence_by_label[label]}"
                ).lower()
                matching_lines = [
                    f"Code drift: {d['video_symbol']} status {d['drift_status']}; "
                    f"current symbol {d.get('current_symbol') or 'removed'}"
                    + (f" in {d['current_locator']}" if d.get("current_locator") else "")
                    + f". {d['explanation']}"
                    for d in drift_notes
                    if str(d.get("video_symbol") or "").lower() in haystack
                    or str(d.get("current_symbol") or "").lower() in haystack
                    or (
                        d.get("current_locator")
                        and str(d["current_locator"]).lower() in haystack
                    )
                ]
                if matching_lines:
                    evidence_by_label[label] = (
                        f"{evidence_by_label[label]}\n" + "\n".join(matching_lines)
                    )

        # 2. Stream Part 1 (Verified Source Answer).
        part1_t0 = time.perf_counter()
        part1_chunks: list[str] = []
        if not evidence_results:
            part1_chunks.append(_EMPTY_WORKSPACE_ABSTENTION)
            yield _format_sse(
                "source_token",
                {
                    "token": _EMPTY_WORKSPACE_ABSTENTION,
                    "index": 0,
                    "context_kind": "verified_source",
                },
            )
        else:
            p1_messages = _build_part1_messages(
                question,
                evidence_results,
                drift_notes,
                payload.current_video_sec,
                workspace_title=workspace_title,
            )
            idx = 0
            async for tok in llm.stream_chat(
                p1_messages,
                max_tokens=450,
                temperature=0.05,
            ):
                part1_chunks.append(tok)
                yield _format_sse(
                    "source_token",
                    {
                        "token": tok,
                        "index": idx,
                        "context_kind": "verified_source",
                    },
                )
                idx += 1

        part1_text = "".join(part1_chunks).strip()
        part1_ms = round((time.perf_counter() - part1_t0) * 1000.0, 2)

        # 3. Run real-time ONNX NLI verification over Part 1.
        verification_raw = await asyncio.to_thread(
            nli_verifier.verify_answer,
            part1_text,
            evidence_by_label=evidence_by_label,
            valid_labels=valid_labels,
        )
        verification_event = CopilotVerificationEventOut(
            abstained=verification_raw.abstained,
            faithfulness_score=verification_raw.faithfulness_score,
            verified_count=verification_raw.verified_count,
            partial_count=verification_raw.partial_count,
            unsupported_count=verification_raw.unsupported_count,
            nli_latency_ms=verification_raw.nli_latency_ms,
            sentences=[
                SentenceVerificationOut(
                    sentence_index=s.sentence_index,
                    sentence=s.sentence,
                    cleaned_claim=s.cleaned_claim,
                    citations=s.citations,
                    invalid_citations=s.invalid_citations,
                    supporting_citation=s.supporting_citation,
                    entailment_score=s.entailment_score,
                    contradiction_score=s.contradiction_score,
                    neutral_score=s.neutral_score,
                    verdict=s.verdict,
                )
                for s in verification_raw.sentences
            ],
        )
        yield _format_sse("verification", verification_event.model_dump(mode="json"))

        # 4. Stream Part 2 (Concept Deep-Dive — General Context) if enabled.
        part2_ms = 0.0
        if payload.include_deep_dive:
            part2_t0 = time.perf_counter()
            yield _format_sse(
                "deep_dive_start",
                {
                    "context_kind": "general_knowledge",
                    "title": "Concept Deep-Dive — General Context",
                },
            )
            p2_messages = _build_part2_messages(
                question,
                part1_text,
                abstained=verification_raw.abstained,
            )
            d_idx = 0
            async for tok in llm.stream_chat(
                p2_messages,
                max_tokens=420,
                temperature=0.35,
            ):
                safe_tok = _strip_accidental_citations(tok)
                if not safe_tok:
                    continue
                yield _format_sse(
                    "deep_dive_token",
                    {
                        "token": safe_tok,
                        "index": d_idx,
                        "context_kind": "general_knowledge",
                    },
                )
                d_idx += 1
            part2_ms = round((time.perf_counter() - part2_t0) * 1000.0, 2)

        total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)
        yield _format_sse(
            "done",
            {
                "retrieval_ms": retrieval_ms,
                "part1_ms": part1_ms,
                "nli_ms": verification_raw.nli_latency_ms,
                "part2_ms": part2_ms,
                "total_ms": total_ms,
                "abstained": verification_raw.abstained,
                "faithfulness_score": verification_raw.faithfulness_score,
            },
        )

    return StreamingResponse(
        _sse_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-RateLimit-Limit": str(decision.limit),
            "X-RateLimit-Remaining": str(decision.remaining),
        },
    )
