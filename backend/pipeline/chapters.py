"""Semantic cosine-similarity boundary detector for Video-Only auto-chapters."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from backend.pipeline.audio import TranscriptSegmentDraft

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

CHAPTER_PALETTE = (
    "#c2480f",
    "#3452d6",
    "#0f766e",
    "#9333ea",
    "#b45309",
    "#be185d",
    "#0369a1",
    "#15803d",
    "#4338ca",
    "#a16207",
    "#0e7490",
    "#b91c1c",
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "can", "will", "would", "could", "should", "about", "into", "your",
        "our", "their", "there", "here", "what", "when", "where", "which", "who", "whom", "why",
        "how", "all", "any", "both", "each", "more", "most", "other", "some", "such", "only",
        "own", "same", "than", "too", "very", "just", "also", "then", "now", "like", "know",
        "going", "gonna", "want", "need", "make", "made", "take", "takes", "thing", "things",
        "really", "actually", "basically", "right", "okay", "yeah", "well", "kind", "sort",
        "because", "while", "after", "before", "over", "under", "through", "between", "being",
        "been", "does", "did", "doing", "get", "gets", "got", "one", "two", "three", "first",
        "second", "next", "back", "use", "using", "used", "you", "they", "them", "she", "him",
        "his", "her", "its", "out", "off", "down", "let", "lets", "see", "look", "say", "said",
        "something", "anything", "everything", "nothing", "way", "time", "even", "much", "many",
    }
)


@dataclass(frozen=True)
class ChapterDraft:
    chapter_index: int
    title: str
    summary: str
    start_sec: float
    end_sec: float
    key_concepts: list[str]
    segment_indices: list[int]
    color_hex: str


def _tokenize_concepts(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text) if tok.lower() not in _STOPWORDS]


def _pick_summary_sentence(texts: Sequence[str], key_concepts: Sequence[str]) -> str:
    concept_set = set(key_concepts)
    candidates: list[str] = []
    for block in texts:
        for sent in _SENTENCE_SPLIT_RE.split(block.strip()):
            cleaned = " ".join(sent.split())
            if 24 <= len(cleaned) <= 220:
                candidates.append(cleaned)

    if not candidates:
        joined = " ".join(" ".join(texts).split())
        return joined[:177].rstrip() + "..." if len(joined) > 180 else joined

    best = max(
        candidates,
        key=lambda s: (
            sum(1 for t in _tokenize_concepts(s) if t in concept_set),
            -abs(len(s) - 110),
        ),
    )
    return best[:177].rstrip() + "..." if len(best) > 180 else best


def _build_title(key_concepts: Sequence[str], fallback_text: str) -> str:
    if len(key_concepts) >= 2:
        phrase = " & ".join(term.replace("_", " ").title() for term in key_concepts[:2])
        return phrase[:64]
    if key_concepts:
        return key_concepts[0].replace("_", " ").title()[:64]
    words = " ".join(fallback_text.split()).split(" ")[:6]
    title = " ".join(words).strip(" .,;:")
    return (title[:61] + "...") if len(title) > 64 else (title or "Overview")


def detect_semantic_chapters(
    segments: Sequence[TranscriptSegmentDraft],
    embeddings: Sequence[Sequence[float]],
    *,
    window_size: int = 2,
    min_chapter_sec: float = 75.0,
    max_chapters: int = 12,
) -> list[ChapterDraft]:
    """Segment transcript into coherent chapters using windowed cosine-similarity valleys."""
    n = len(segments)
    if n == 0:
        return []
    if len(embeddings) != n:
        raise ValueError("segments and embeddings must have identical length.")

    if n < 3:
        groups = [list(range(n))]
    else:
        matrix = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        unit = matrix / norms

        # Similarity score between left window and right window at each boundary i in [1, n-1].
        sims: list[float] = []
        for i in range(1, n):
            left_start = max(0, i - window_size)
            right_end = min(n, i + window_size)
            left_vec = unit[left_start:i].mean(axis=0)
            right_vec = unit[i:right_end].mean(axis=0)
            l_norm = float(np.linalg.norm(left_vec))
            r_norm = float(np.linalg.norm(right_vec))
            if l_norm == 0.0 or r_norm == 0.0:
                sims.append(1.0)
            else:
                sims.append(float(np.dot(left_vec, right_vec) / (l_norm * r_norm)))

        sim_arr = np.asarray(sims, dtype=np.float32)
        mean_sim = float(sim_arr.mean())
        std_sim = float(sim_arr.std())
        threshold = mean_sim - (0.35 * std_sim)

        candidate_valleys: list[tuple[float, int]] = []
        for idx, score in enumerate(sims):
            is_left_ok = idx == 0 or score <= sims[idx - 1]
            is_right_ok = idx == len(sims) - 1 or score <= sims[idx + 1]
            if is_left_ok and is_right_ok and score <= threshold:
                boundary_seg_idx = idx + 1
                candidate_valleys.append((score, boundary_seg_idx))

        # Sort deepest valleys first, enforce minimum spacing and max chapter count.
        candidate_valleys.sort(key=lambda item: item[0])
        chosen: list[int] = []
        total_start = segments[0].start_sec
        total_end = segments[-1].end_sec

        for _, boundary in candidate_valleys:
            if len(chosen) >= max(0, max_chapters - 1):
                break
            b_time = segments[boundary].start_sec
            if b_time - total_start < min_chapter_sec or total_end - b_time < min_chapter_sec:
                continue
            if any(abs(segments[c].start_sec - b_time) < min_chapter_sec for c in chosen):
                continue
            chosen.append(boundary)

        chosen.sort()
        groups = []
        prev = 0
        for boundary in chosen:
            groups.append(list(range(prev, boundary)))
            prev = boundary
        groups.append(list(range(prev, n)))

    # Compute TF-IDF key concepts across chapters.
    doc_counters: list[Counter[str]] = [
        Counter(_tokenize_concepts(" ".join(segments[i].text for i in grp))) for grp in groups
    ]
    df: Counter[str] = Counter()
    for cnt in doc_counters:
        for term in cnt:
            df[term] += 1
    num_docs = len(groups)

    chapters: list[ChapterDraft] = []
    for ch_idx, (grp, cnt) in enumerate(zip(groups, doc_counters, strict=True)):
        scored_terms = [
            (
                term,
                freq * (math.log((1.0 + num_docs) / (1.0 + df[term])) + 1.0),
            )
            for term, freq in cnt.items()
        ]
        scored_terms.sort(key=lambda item: (-item[1], item[0]))
        key_concepts = [term for term, _ in scored_terms[:5]]
        texts = [segments[i].text for i in grp]
        summary = _pick_summary_sentence(texts, key_concepts)
        title = _build_title(key_concepts, texts[0])
        chapters.append(
            ChapterDraft(
                chapter_index=ch_idx,
                title=title,
                summary=summary,
                start_sec=segments[grp[0]].start_sec,
                end_sec=segments[grp[-1]].end_sec,
                key_concepts=key_concepts,
                segment_indices=grp,
                color_hex=CHAPTER_PALETTE[ch_idx % len(CHAPTER_PALETTE)],
            )
        )
    return chapters
