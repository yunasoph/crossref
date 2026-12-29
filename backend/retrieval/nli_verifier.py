"""CPU-first ONNX NLI verifier (Xenova/nli-deberta-v3-small) for Copilot Part 1 claims."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from backend.retrieval.encoders import run_with_hf_401_fallback

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

NliVerdict = Literal["VERIFIED", "PARTIAL", "UNSUPPORTED"]

_MAX_NLI_TOKENS = 512
_MAX_PREMISE_CHARS = 1600
_VERIFIED_THRESHOLD = 0.70
_PARTIAL_THRESHOLD = 0.40
_ANAPHORIC_PREFIXES = (
    "this ",
    "these ",
    "that ",
    "those ",
    "it ",
    "its ",
    "they ",
    "their ",
    "such ",
    "the mechanism",
    "the configuration",
    "the method",
    "the algorithm",
    "the theorem",
    "these roles",
)

_ABBREVIATIONS = frozenset(
    {
        "e.g",
        "i.e",
        "vs",
        "etc",
        "fig",
        "eq",
        "sec",
        "ref",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "no",
        "vol",
        "pp",
        "p",
        "al",
    }
)

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HEADER_LINE_RE = re.compile(r"^\s*#{1,6}\s+")
_CITATION_GROUP_RE = re.compile(r"\[([^\[\]]*(?:video|frame|pdf|code):[^\[\]]*)\]")
_LEADING_CITATION_ONLY_RE = re.compile(
    r"^\s*(?:\[[^\[\]]*(?:video|frame|pdf|code):[^\[\]]*\]\s*)+[.!?;:,]?\s*$"
)
_LEADING_CITATIONS_RE = re.compile(
    r"^\s*((?:\[[^\[\]]*(?:video|frame|pdf|code):[^\[\]]*\]\s*)+)"
)
_ABSTENTION_PATTERNS = (
    "not covered in",
    "not mentioned in",
    "not discussed in",
    "does not cover",
    "do not cover",
    "doesn't cover",
    "don't cover",
    "does not mention",
    "do not mention",
    "doesn't mention",
    "does not contain",
    "does not discuss",
    "no information about",
    "no evidence in",
    "not present in",
    "not found in",
    "not addressed in",
    "cannot be answered from",
    "outside the scope of",
    "isn't covered in",
    "aren't covered in",
)


@dataclass(frozen=True)
class NliScores:
    entailment: float
    contradiction: float
    neutral: float


@dataclass(frozen=True)
class SentenceVerification:
    sentence_index: int
    sentence: str
    cleaned_claim: str
    citations: list[str]
    invalid_citations: list[str]
    supporting_citation: str | None
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    verdict: NliVerdict


@dataclass(frozen=True)
class AnswerVerificationResult:
    abstained: bool
    faithfulness_score: float
    verified_count: int
    partial_count: int
    unsupported_count: int
    nli_latency_ms: float
    sentences: list[SentenceVerification] = field(default_factory=list)


class NliVerifierProtocol(Protocol):
    def verify_answer(
        self,
        answer_text: str,
        *,
        evidence_by_label: Mapping[str, str],
        valid_labels: set[str],
    ) -> AnswerVerificationResult: ...


def classify_entailment(score: float) -> NliVerdict:
    """Map entailment probability to VERIFIED (>0.70), PARTIAL (0.40-0.70), or UNSUPPORTED."""
    if score > _VERIFIED_THRESHOLD:
        return "VERIFIED"
    if score >= _PARTIAL_THRESHOLD:
        return "PARTIAL"
    return "UNSUPPORTED"


def is_explicit_abstention(text: str) -> bool:
    """Return True when Part 1 explicitly states the topic is missing from workspace sources."""
    normalized = " ".join(text.lower().split())
    return any(marker in normalized for marker in _ABSTENTION_PATTERNS)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    sums = np.sum(exps, axis=-1, keepdims=True)
    return np.asarray(exps / np.maximum(sums, 1e-12), dtype=np.float32)


def _looks_like_non_boundary_period(prefix: str, next_char: str) -> bool:
    """Guard against splitting inside decimals, headings, filenames, or abbreviations."""
    if not prefix:
        return True
    # Decimal / version / numbered heading like "0.70", "v1.5", "Theorem 3.2".
    if prefix[-1].isdigit() and (next_char.isdigit() or next_char.islower()):
        return True
    # Filename or identifier like "rate_limiter.py", "next.config.ts".
    if next_char.islower() and prefix[-1].isalnum():
        return True
    # Single-token abbreviations right before the dot ("e.g.", "Fig.", "p.").
    tail_match = re.search(r"([A-Za-z.]+)$", prefix)
    if tail_match:
        tail = tail_match.group(1).lower().rstrip(".")
        if tail in _ABBREVIATIONS or tail.endswith(".g") or tail.endswith(".e"):
            return True
    return False


def _split_prose_block(block: str) -> list[str]:
    text = block.strip()
    if not text:
        return []

    parts: list[str] = []
    start = 0
    length = len(text)
    in_bracket = 0

    for i, ch in enumerate(text):
        if ch == "[":
            in_bracket += 1
            continue
        if ch == "]":
            in_bracket = max(0, in_bracket - 1)
            continue
        if in_bracket > 0 or ch not in ".!?":
            continue

        # Look ahead past closing quotes/parens.
        j = i + 1
        while j < length and text[j] in "\"')":
            j += 1

        if j == length:
            continue
        if not text[j].isspace():
            # e.g. "0.70", "rate_limiter.py", "Theorem 3.2"
            if ch == "." and _looks_like_non_boundary_period(text[start:i], text[j]):
                continue
            # Also don't split if period is glued to a citation tag like ".[video:0]".
            if text[j] == "[":
                continue
            continue

        k = j
        while k < length and text[k].isspace():
            k += 1
        if k >= length:
            continue

        next_ch = text[k]
        if ch == "." and _looks_like_non_boundary_period(text[start:i], next_ch):
            continue
        # Don't split right before an orphan citation tag "[video:12]".
        if next_ch == "[" and _LEADING_CITATIONS_RE.match(text[k:]):
            continue
        # Only split when the next sentence looks like a sentence start or citation.
        if next_ch.isupper() or next_ch.isdigit() or next_ch in "\"'([`":
            seg = text[start:j].strip()
            if seg:
                parts.append(seg)
            start = k

    trailing = text[start:].strip()
    if trailing:
        parts.append(trailing)
    return parts


def split_claim_sentences(text: str) -> list[str]:
    """Split Part 1 Markdown/prose text into verifiable claim sentences."""
    if not text or not text.strip():
        return []

    raw_sentences: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or _HEADER_LINE_RE.match(stripped):
            continue
        cleaned_line = _BULLET_PREFIX_RE.sub("", stripped).strip()
        if not cleaned_line:
            continue
        raw_sentences.extend(_split_prose_block(cleaned_line))

    merged: list[str] = []
    for sent in raw_sentences:
        # Re-attach any orphan citation-only fragment to the previous sentence.
        if merged and _LEADING_CITATION_ONLY_RE.match(sent):
            merged[-1] = f"{merged[-1]} {sent}".strip()
            continue
        # Re-attach a leading citation tag belonging to the prior sentence if glued at start.
        if merged:
            lead = _LEADING_CITATIONS_RE.match(sent)
            if lead and lead.end() < len(sent):
                rest = sent[lead.end() :].strip()
                if rest and rest[0].isupper():
                    merged[-1] = f"{merged[-1]} {lead.group(1).strip()}".strip()
                    sent = rest
        # Clean stray leading punctuation after merging.
        sent = sent.strip()
        if sent:
            merged.append(sent)
    return merged


def _normalize_citation_token(raw_token: str, valid_labels: set[str]) -> str:
    inner = raw_token.strip().strip("[]").strip()
    candidate = f"[{inner}]"
    if candidate in valid_labels:
        return candidate
    # Accept minor trailing-seconds suffix like [video:28s] -> [video:28].
    sec_match = re.fullmatch(r"video:(\d+(?:\.\d+)?)s", inner, re.IGNORECASE)
    if sec_match:
        normalized = f"[video:{sec_match.group(1)}]"
        if normalized in valid_labels:
            return normalized
        int_match = f"[video:{int(round(float(sec_match.group(1))))}]"
        if int_match in valid_labels:
            return int_match
    return candidate


def extract_inline_citations(
    sentence: str,
    valid_labels: set[str],
) -> tuple[list[str], list[str], str]:
    """Extract valid and hallucinated inline citations and return cleaned claim prose."""
    valid_found: list[str] = []
    invalid_found: list[str] = []
    seen_valid: set[str] = set()
    seen_invalid: set[str] = set()

    for match in _CITATION_GROUP_RE.finditer(sentence):
        group_body = match.group(1)
        # Support multi-citations inside one bracket pair, e.g. [video:0, pdf:p1].
        parts = [p.strip() for p in re.split(r"[,;]+", group_body) if p.strip()]
        for part in parts:
            if not re.search(r"(?:video|frame|pdf|code):", part, re.IGNORECASE):
                continue
            tag = _normalize_citation_token(part, valid_labels)
            if tag in valid_labels:
                if tag not in seen_valid:
                    seen_valid.add(tag)
                    valid_found.append(tag)
            else:
                if tag not in seen_invalid:
                    seen_invalid.add(tag)
                    invalid_found.append(tag)

    cleaned = _CITATION_GROUP_RE.sub(" ", sentence)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned).strip()
    return valid_found, invalid_found, cleaned


class OnnxDebertaNliVerifier:
    """Lazy thread-safe ONNX CPU NLI verifier backed by Xenova/nli-deberta-v3-small."""

    def __init__(
        self,
        model_name: str = "Xenova/nli-deberta-v3-small",
        *,
        onnx_filename: str = "onnx/model_quantized.onnx",
        hf_token: str = "",
    ) -> None:
        self._model_name = model_name
        self._onnx_filename = onnx_filename
        self._hf_token = hf_token
        self._lock = threading.Lock()
        self._tokenizer: object | None = None
        self._session: object | None = None
        self._input_names: list[str] = []
        self._pad_id: int = 0
        self._contradiction_idx: int = 0
        self._entailment_idx: int = 1
        self._neutral_idx: int = 2

    def _ensure_loaded(self) -> tuple[object, object]:
        with self._lock:
            if self._tokenizer is not None and self._session is not None:
                return self._tokenizer, self._session

            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            def _download(tok: str | bool | None) -> tuple[str, str, str]:
                cfg_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename="config.json",
                    token=tok,
                )
                tok_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename="tokenizer.json",
                    token=tok,
                )
                mdl_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename=self._onnx_filename,
                    token=tok,
                )
                return cfg_path, tok_path, mdl_path

            cfg_path, tok_path, mdl_path = run_with_hf_401_fallback(_download, self._hf_token)

            with open(cfg_path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            id2label = cfg.get("id2label") or {}
            for idx_str, label_name in id2label.items():
                low = str(label_name).lower()
                idx = int(idx_str)
                if "entail" in low:
                    self._entailment_idx = idx
                elif "contra" in low:
                    self._contradiction_idx = idx
                elif "neutr" in low:
                    self._neutral_idx = idx

            tokenizer = Tokenizer.from_file(tok_path)
            tokenizer.enable_truncation(max_length=_MAX_NLI_TOKENS)
            pad_id = tokenizer.token_to_id("[PAD]")
            self._pad_id = int(pad_id) if pad_id is not None else 0

            session = ort.InferenceSession(mdl_path, providers=["CPUExecutionProvider"])
            self._input_names = [str(inp.name) for inp in session.get_inputs()]
            self._tokenizer = tokenizer
            self._session = session
            return tokenizer, session

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NliScores]:
        """Score (premise, hypothesis) pairs in one batched ONNX CPU pass."""
        if not pairs:
            return []

        tokenizer, session = self._ensure_loaded()
        with self._lock:
            encodings = [
                tokenizer.encode(premise[:_MAX_PREMISE_CHARS], pair=hypothesis)  # type: ignore[attr-defined]
                for premise, hypothesis in pairs
            ]

        max_len = max(len(enc.ids) for enc in encodings)
        batch_size = len(encodings)

        input_ids = np.full((batch_size, max_len), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_len), dtype=np.int64)

        for row_idx, enc in enumerate(encodings):
            seq_len = len(enc.ids)
            input_ids[row_idx, :seq_len] = enc.ids
            attention_mask[row_idx, :seq_len] = enc.attention_mask
            if getattr(enc, "type_ids", None) is not None:
                token_type_ids[row_idx, :seq_len] = enc.type_ids

        feed: dict[str, np.ndarray] = {}
        for name in self._input_names:
            low = name.lower()
            if "attention_mask" in low:
                feed[name] = attention_mask
            elif "token_type_ids" in low:
                feed[name] = token_type_ids
            else:
                feed[name] = input_ids

        outputs = session.run(None, feed)  # type: ignore[attr-defined]
        probs = _softmax_rows(np.asarray(outputs[0], dtype=np.float32))

        results: list[NliScores] = []
        for row in probs:
            results.append(
                NliScores(
                    entailment=float(row[self._entailment_idx]),
                    contradiction=float(row[self._contradiction_idx]),
                    neutral=float(row[self._neutral_idx]),
                )
            )
        return results

    def verify_answer(
        self,
        answer_text: str,
        *,
        evidence_by_label: Mapping[str, str],
        valid_labels: set[str],
    ) -> AnswerVerificationResult:
        """Verify every sentence of Part 1 against its cited chunk text."""
        t0 = time.perf_counter()
        raw_sentences = split_claim_sentences(answer_text)
        if not raw_sentences:
            return AnswerVerificationResult(
                abstained=is_explicit_abstention(answer_text),
                faithfulness_score=1.0 if is_explicit_abstention(answer_text) else 0.0,
                verified_count=0,
                partial_count=0,
                unsupported_count=0,
                nli_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                sentences=[],
            )

        parsed = [extract_inline_citations(s, valid_labels) for s in raw_sentences]
        any_citations = any(bool(v or inv) for v, inv, _ in parsed)

        if not any_citations and is_explicit_abstention(answer_text):
            items = [
                SentenceVerification(
                    sentence_index=idx,
                    sentence=sent,
                    cleaned_claim=cleaned,
                    citations=[],
                    invalid_citations=[],
                    supporting_citation=None,
                    entailment_score=1.0,
                    contradiction_score=0.0,
                    neutral_score=0.0,
                    verdict="VERIFIED",
                )
                for idx, (sent, (_v, _inv, cleaned)) in enumerate(
                    zip(raw_sentences, parsed, strict=True)
                )
            ]
            return AnswerVerificationResult(
                abstained=True,
                faithfulness_score=1.0,
                verified_count=len(items),
                partial_count=0,
                unsupported_count=0,
                nli_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                sentences=items,
            )

        # Build batched NLI (premise, hypothesis) pairs for all cited sentences.
        batch_pairs: list[tuple[str, str]] = []
        pair_meta: list[tuple[int, str]] = []
        for idx, (valid_cites, _invalid, cleaned) in enumerate(parsed):
            if not valid_cites or not cleaned:
                continue
            for label in valid_cites:
                premise = evidence_by_label.get(label, "")
                if premise:
                    batch_pairs.append((premise, cleaned))
                    pair_meta.append((idx, label))
            if len(valid_cites) > 1:
                combined = "\n".join(
                    evidence_by_label.get(lbl, "")
                    for lbl in valid_cites
                    if evidence_by_label.get(lbl, "")
                )
                if combined:
                    batch_pairs.append((combined, cleaned))
                    pair_meta.append((idx, valid_cites[0]))
            # For anaphoric follow-up sentences, also score against prev cited premise + current.
            if idx > 0 and cleaned.lower().startswith(_ANAPHORIC_PREFIXES):
                prev_cites = parsed[idx - 1][0]
                if prev_cites:
                    for prev_lbl in prev_cites:
                        prev_prem = evidence_by_label.get(prev_lbl, "")
                        if not prev_prem:
                            continue
                        for label in valid_cites:
                            cur_prem = evidence_by_label.get(label, "")
                            if not cur_prem or prev_lbl == label:
                                continue
                            batch_pairs.append((f"{prev_prem}\n{cur_prem}", cleaned))
                            pair_meta.append((idx, label))

        scored = self.score_pairs(batch_pairs) if batch_pairs else []
        best_by_sentence: dict[int, tuple[str, NliScores]] = {}
        for (sent_idx, label), score_obj in zip(pair_meta, scored, strict=True):
            existing = best_by_sentence.get(sent_idx)
            if existing is None or score_obj.entailment > existing[1].entailment:
                best_by_sentence[sent_idx] = (label, score_obj)

        items = []
        verified_count = 0
        partial_count = 0
        unsupported_count = 0
        score_sum = 0.0

        for idx, (sent, (valid_cites, invalid_cites, cleaned)) in enumerate(
            zip(raw_sentences, parsed, strict=True)
        ):
            best = best_by_sentence.get(idx)
            if not valid_cites or best is None:
                verdict: NliVerdict = "UNSUPPORTED"
                entail = 0.0
                contra = 0.0
                neutr = 0.0
                support_label: str | None = None
            else:
                support_label, best_scores = best
                entail = round(best_scores.entailment, 4)
                contra = round(best_scores.contradiction, 4)
                neutr = round(best_scores.neutral, 4)
                verdict = classify_entailment(entail)

            if verdict == "VERIFIED":
                verified_count += 1
            elif verdict == "PARTIAL":
                partial_count += 1
            else:
                unsupported_count += 1

            score_sum += entail if valid_cites else 0.0
            items.append(
                SentenceVerification(
                    sentence_index=idx,
                    sentence=sent,
                    cleaned_claim=cleaned,
                    citations=valid_cites,
                    invalid_citations=invalid_cites,
                    supporting_citation=support_label,
                    entailment_score=entail,
                    contradiction_score=contra,
                    neutral_score=neutr,
                    verdict=verdict,
                )
            )

        faithfulness = round(score_sum / max(len(items), 1), 4)
        return AnswerVerificationResult(
            abstained=False,
            faithfulness_score=faithfulness,
            verified_count=verified_count,
            partial_count=partial_count,
            unsupported_count=unsupported_count,
            nli_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            sentences=items,
        )
