"""Pre-seed the 3 public single-mode showcase workspaces (Neon cloud or local offline demo).

Usage:
  .venv\\Scripts\\python.exe -m backend.scripts.seed_public_demos --seed
  .venv\\Scripts\\python.exe -m backend.scripts.seed_public_demos --verify
  .venv\\Scripts\\python.exe -m backend.scripts.seed_public_demos --serve-offline
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
from PIL import Image, ImageDraw

from backend.config import Settings, get_settings
from backend.db.pool import DatabasePoolManager, create_selector_event_loop
from backend.db.repository import WorkspaceRepository
from backend.pipeline.embedder import format_pgvector
from backend.pipeline.linker import align_modality, build_companion_heatmap_colors
from backend.retrieval.encoders import EncodedQuery
from backend.retrieval.nli_verifier import (
    AnswerVerificationResult,
    NliVerdict,
    SentenceVerification,
    classify_entailment,
    extract_inline_citations,
    is_explicit_abstention,
    split_claim_sentences,
)
from backend.storage.s3 import S3ObjectStorage

# ---------------------------------------------------------------------------
# High-contrast technical diagram / slide / terminal WebP generator
# ---------------------------------------------------------------------------


def render_frame_webp(
    title: str,
    subtitle: str,
    lines: Sequence[str],
    *,
    bg: tuple[int, int, int] = (20, 24, 40),
    accent: tuple[int, int, int] = (194, 72, 15),
    tag: str = "DIAGRAM",
) -> bytes:
    """Render a crisp 960x540 technical keyframe preview encoded as WebP."""
    img = Image.new("RGB", (960, 540), color=bg)
    draw = ImageDraw.Draw(img)
    is_light = sum(bg) > 420
    fg = (22, 26, 44) if is_light else (240, 244, 252)
    muted = (84, 92, 118) if is_light else (168, 178, 206)
    box_bg = (255, 255, 255) if is_light else (28, 34, 54)
    border = (212, 218, 232) if is_light else (52, 62, 92)

    # Top accent bar and outer card
    draw.rectangle([0, 0, 960, 12], fill=accent)
    draw.rectangle([42, 42, 918, 498], fill=box_bg, outline=border, width=2)
    draw.rectangle([42, 42, 190, 76], fill=accent)
    draw.text((58, 52), tag[:16], fill=(255, 255, 255))

    draw.text((70, 100), title, fill=fg)
    draw.text((70, 134), subtitle, fill=muted)
    draw.line([(70, 166), (890, 166)], fill=accent, width=2)

    y = 192
    for line in lines[:9]:
        draw.text((78, y), line, fill=fg if not line.startswith("#") else muted)
        y += 30

    draw.line([(70, 458), (890, 458)], fill=border, width=1)
    draw.text((70, 468), "CrossRef Multi-Modal Keyframe · 768-dim SigLIP + BGE Indexed", fill=muted)

    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=84)
    return buf.getvalue()


def _bytes_to_data_uri(data: bytes) -> str:
    return "data:image/webp;base64," + base64.b64encode(data).decode("ascii")


def _det_unit_vec(text: str, dim: int = 768) -> list[float]:
    """Deterministic bag-of-tokens unit vector used only in --serve-offline mode."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]{2,}", text.lower())
    if not tokens:
        vec[0] = 1.0
        return [float(x) for x in vec]
    for tok in tokens:
        h = hash(tok)
        idx = abs(h) % dim
        sign = 1.0 if (h & 1) == 0 else -1.0
        vec[idx] += sign
        idx2 = abs(hash(tok + "::bi")) % dim
        vec[idx2] += 0.5 * sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return [float(x) for x in vec]


# ---------------------------------------------------------------------------
# Demo workspace specs (3 distinct single-mode showcases)
# ---------------------------------------------------------------------------


def _raft_workspace_spec() -> dict[str, Any]:
    return {
        "slug": "raft-consensus-talk",
        "title": "Raft Consensus, Leader Election & Replicated Logs",
        "description": "Video-only systems lecture covering leader election, RequestVote/AppendEntries RPCs, quorum safety, and joint consensus.",
        "operating_mode": "video_only",
        "video_source_type": "youtube",
        "video_url": "https://www.youtube.com/watch?v=vYp4LYbnnW8",
        "duration_sec": 450,
        "heatmap_color_map": {
            "chapter:0": "#c2480f",
            "chapter:1": "#3452d6",
            "chapter:2": "#0f766e",
            "chapter:3": "#b45309",
            "chapter:4": "#6d28d9",
        },
        "chapters": [
            {
                "chapter_index": 0,
                "title": "Why Split-Brain Happens & Roles",
                "summary": "Replicated state machines prevent split-brain using Follower, Candidate, and Leader states per term.",
                "start_sec": 0.0,
                "end_sec": 90.0,
                "key_concepts": ["split-brain", "replicated state machine", "term number"],
            },
            {
                "chapter_index": 1,
                "title": "Randomized Leader Election",
                "summary": "Randomized election timeouts (150-300ms) break ties cleanly during RequestVote rounds.",
                "start_sec": 90.0,
                "end_sec": 180.0,
                "key_concepts": ["election timeout", "RequestVote", "heartbeat"],
            },
            {
                "chapter_index": 2,
                "title": "Log Replication & Commit Index",
                "summary": "Leaders append entries and advance commitIndex only once a majority quorum persists them.",
                "start_sec": 180.0,
                "end_sec": 270.0,
                "key_concepts": ["AppendEntries", "commitIndex", "majority quorum"],
            },
            {
                "chapter_index": 3,
                "title": "Safety & Log Matching Property",
                "summary": "Election restrictions ensure candidates carry every committed entry from prior terms.",
                "start_sec": 270.0,
                "end_sec": 360.0,
                "key_concepts": ["log matching", "lastLogTerm", "election safety"],
            },
            {
                "chapter_index": 4,
                "title": "Joint Consensus & Snapshots",
                "summary": "Membership changes transition via C_old,new while log compaction snapshots trim disk usage.",
                "start_sec": 360.0,
                "end_sec": 450.0,
                "key_concepts": ["joint consensus", "C_old,new", "InstallSnapshot"],
            },
        ],
        "segments": [
            (0, 0.0, 30.0, "Raft decomposes consensus into leader election, log replication, and safety so replicated state machines stay consistent under crashes."),
            (0, 30.0, 60.0, "Every server operates in one of three roles: Follower, Candidate, or Leader, governed by monotonically increasing term numbers."),
            (0, 60.0, 90.0, "A term acts as a logical clock; whenever a follower sees a higher term it immediately steps down to prevent split-brain."),
            (1, 90.0, 120.0, "When electionTimeout expires without hearing a leader heartbeat, a follower increments its currentTerm and transitions to Candidate."),
            (1, 120.0, 150.0, "Randomized election timeouts between 150ms and 300ms make split votes rare so elections converge within a single round."),
            (1, 150.0, 180.0, "The candidate broadcasts RequestVote RPCs in parallel and becomes Leader once it collects votes from a majority quorum."),
            (2, 180.0, 210.0, "Client commands enter only at the Leader, which appends the command to its durable write-ahead log and replicates via AppendEntries."),
            (2, 210.0, 240.0, "AppendEntries carries prevLogIndex and prevLogTerm so followers reject diverging suffixes and stay aligned with the leader."),
            (2, 240.0, 270.0, "Once a majority of nodes fsync the entry, the Leader advances commitIndex and notifies followers on the next heartbeat RPC."),
            (3, 270.0, 300.0, "Raft guarantees the election safety property: at most one leader can be elected in any given term across the cluster."),
            (3, 300.0, 330.0, "A voter denies RequestVote if its own log is more up-to-date, comparing lastLogTerm first and then lastLogIndex."),
            (3, 330.0, 360.0, "Leaders never overwrite or delete entries in their own log; they only append new entries and reconcile lagging followers."),
            (4, 360.0, 390.0, "Changing cluster membership safely uses joint consensus configuration C_old,new so old and new majorities always overlap."),
            (4, 390.0, 420.0, "Without joint consensus, switching directly from three nodes to five nodes risks forming two disjoint majorities."),
            (4, 420.0, 450.0, "InstallSnapshot RPCs ship compacted state machine checkpoints to slow or newly booted replicas that fell behind log truncation."),
        ],
        "frames": [
            {
                "timestamp_sec": 38.0,
                "frame_type": "architecture_diagram",
                "tag": "DIAGRAM",
                "bg": (18, 23, 38),
                "accent": (194, 72, 15),
                "title": "Raft Server State Machine",
                "subtitle": "Follower -> Candidate -> Leader transitions by term",
                "lines": [
                    "[Follower] --(election timeout)--> [Candidate]",
                    "[Candidate] --(majority votes)--> [Leader]",
                    "[Candidate] --(split vote)--> [Candidate (term+1)]",
                    "[Leader] --(higher term RPC)--> [Follower]",
                    "heartbeat interval: 50ms | election window: 150-300ms",
                ],
                "caption": "State transition diagram connecting Follower, Candidate, and Leader roles with election timeouts and higher-term step-down.",
                "ocr_text": "Follower Candidate Leader election timeout majority votes split vote heartbeat interval 50ms 150-300ms",
                "detected_symbols": ["RequestVote", "AppendEntries", "currentTerm"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 110.0,
                "frame_type": "equation",
                "tag": "EQUATION",
                "bg": (19, 31, 36),
                "accent": (15, 118, 110),
                "title": "Quorum Intersection Invariant",
                "subtitle": "Why two majorities always share at least one voter",
                "lines": [
                    "|Q_1| > N/2   and   |Q_2| > N/2",
                    "=>  |Q_1 intersect Q_2| >= 1",
                    "Cluster N = 5  ->  quorum Q = 3, tolerates f = 2 failures",
                    "Every new leader overlaps with every prior commit quorum.",
                ],
                "caption": "Quorum intersection formula proving |Q_1 intersect Q_2| >= 1 for cluster size N=5 tolerating f=2 node failures.",
                "ocr_text": "|Q_1| > N/2 |Q_2| > N/2 |Q_1 intersect Q_2| >= 1 cluster N=5 quorum Q=3 tolerates f=2 failures",
                "detected_symbols": ["commitIndex"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 165.0,
                "frame_type": "slide",
                "tag": "SLIDE",
                "bg": (246, 248, 252),
                "accent": (52, 82, 214),
                "title": "RequestVote RPC Payload Schema",
                "subtitle": "Candidate arguments and voter decision predicate",
                "lines": [
                    "RequestVoteArgs {",
                    "  term: u64,            // candidate currentTerm",
                    "  candidateId: NodeId,  // requesting node",
                    "  lastLogIndex: u64,    // index of last log entry",
                    "  lastLogTerm: u64,     // term of last log entry",
                    "}",
                ],
                "caption": "Slide detailing RequestVoteArgs fields including term, candidateId, lastLogIndex, and lastLogTerm.",
                "ocr_text": "RequestVoteArgs term candidateId lastLogIndex lastLogTerm voter decision predicate",
                "detected_symbols": ["RequestVoteArgs", "lastLogIndex", "lastLogTerm"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 225.0,
                "frame_type": "terminal",
                "tag": "TERMINAL",
                "bg": (16, 20, 28),
                "accent": (15, 118, 110),
                "title": "raft-bench Quorum Commit Latency",
                "subtitle": "3-AZ vs single-AZ fsync benchmarks (never read aloud)",
                "lines": [
                    "$ raft-bench --nodes 5 --batch 64 --duration 60s",
                    "single-az-nvme   p50=1.1ms   p99=2.3ms   48,200 ops/s",
                    "multi-az-wan     p50=2.8ms   p99=4.2ms   19,400 ops/s",
                    "disk-fsync-sync  p50=3.4ms   p99=5.9ms   14,100 ops/s",
                ],
                "caption": "Terminal running raft-bench showing multi-az-wan p99 commit latency 4.2ms and single-az-nvme 48,200 ops/s.",
                "ocr_text": "raft-bench nodes 5 single-az-nvme p50=1.1ms p99=2.3ms 48,200 ops/s multi-az-wan p99=4.2ms 19,400 ops/s",
                "detected_symbols": ["raft-bench"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 295.0,
                "frame_type": "architecture_diagram",
                "tag": "DIAGRAM",
                "bg": (22, 24, 42),
                "accent": (180, 83, 9),
                "title": "Log Matching Consistency Check",
                "subtitle": "prevLogIndex + prevLogTerm inductive proof across followers",
                "lines": [
                    "Leader Log:    [1:x] [1:y] [2:z] [3:w]  <- commitIndex=3",
                    "Follower A:    [1:x] [1:y] [2:z] [3:w]  OK (matches)",
                    "Follower B:    [1:x] [1:y] [2:a]        REJECT -> decrement nextIndex",
                    "Rule: identical index+term implies identical prefix.",
                ],
                "caption": "Diagram comparing Leader Log against diverging Follower B log where AppendEntries rejects mismatched prevLogTerm.",
                "ocr_text": "Leader Log Follower A Follower B commitIndex=3 REJECT decrement nextIndex prevLogIndex prevLogTerm",
                "detected_symbols": ["nextIndex", "prevLogIndex", "prevLogTerm"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 348.0,
                "frame_type": "terminal",
                "tag": "TERMINAL",
                "bg": (24, 18, 22),
                "accent": (194, 72, 15),
                "title": "Jepsen Network Partition Nemesis Log",
                "subtitle": "Asymmetric partition healing without stale reads",
                "lines": [
                    "[INFO] nemesis: isolate node-3 (term=7 leader) for 8s",
                    "[INFO] node-1 elected leader term=8 (votes: n1, n2, n4)",
                    "[INFO] node-3 writes rejected: STALE_TERM_ERR (7 < 8)",
                    "[OK]   linearizability check PASSED (0 anomalies)",
                ],
                "caption": "Jepsen partition nemesis output isolating stale term=7 leader node-3 while linearizability check passes with zero anomalies.",
                "ocr_text": "Jepsen nemesis isolate node-3 term=7 node-1 elected term=8 STALE_TERM_ERR linearizability check PASSED",
                "detected_symbols": ["STALE_TERM_ERR"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 388.0,
                "frame_type": "architecture_diagram",
                "tag": "DIAGRAM",
                "bg": (24, 22, 46),
                "accent": (109, 40, 217),
                "title": "Joint Consensus Transition C_old,new",
                "subtitle": "Zero-downtime cluster resize from 3 nodes to 5 nodes",
                "lines": [
                    "Phase 1: C_old     (quorum 2 of 3)",
                    "Phase 2: C_old,new (quorum 2/3 AND 3/5 simultaneously)",
                    "Phase 3: C_new     (quorum 3 of 5)",
                    "Guarantee: no disjoint majorities during migration.",
                ],
                "caption": "Diagram illustrating safe three-phase membership migration through C_old,new requiring dual majorities.",
                "ocr_text": "Joint Consensus C_old C_old,new C_new quorum 2 of 3 quorum 3 of 5 disjoint majorities",
                "detected_symbols": ["C_old,new"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 432.0,
                "frame_type": "slide",
                "tag": "SLIDE",
                "bg": (246, 248, 252),
                "accent": (109, 40, 217),
                "title": "Log Compaction via InstallSnapshot",
                "subtitle": "Bounding disk footprint and cold replica catch-up",
                "lines": [
                    "Snapshot metadata: lastIncludedIndex, lastIncludedTerm",
                    "Compacted state size: 128 MB chunked at 4 MB/RPC",
                    "Replaces discarded WAL segments before index K",
                    "Resumes normal AppendEntries replication at K+1",
                ],
                "caption": "Slide summarizing InstallSnapshot metadata and 4 MB/RPC chunked state transfer for lagging replicas.",
                "ocr_text": "InstallSnapshot lastIncludedIndex lastIncludedTerm 128 MB chunked at 4 MB/RPC AppendEntries",
                "detected_symbols": ["InstallSnapshot", "lastIncludedIndex"],
                "detected_files": [],
            },
        ],
        "spans": [
            ("ACQUIRING", "Acquire video + audio stream", "orch-01", "CPU", 0, 2800, 0, 0.0002),
            ("FANOUT_EXTRACT", "Whisper chunk 0 (0-150s)", "whisper-t4-1", "GPU_T4", 2800, 14600, 2100, 0.0019),
            ("FANOUT_EXTRACT", "Whisper chunk 1 (150-300s)", "whisper-t4-2", "GPU_T4", 2850, 13900, 2000, 0.0018),
            ("FANOUT_EXTRACT", "Whisper chunk 2 (300-450s)", "whisper-t4-3", "GPU_T4", 2900, 14100, 1950, 0.0018),
            ("FANOUT_EXTRACT", "Qwen2.5-VL + SigLIP batch 1", "vision-l4-1", "GPU_L4", 3100, 24800, 3400, 0.0038),
            ("FANOUT_EXTRACT", "Qwen2.5-VL + SigLIP batch 2", "vision-l4-2", "GPU_L4", 3150, 23900, 3200, 0.0036),
            ("EMBEDDING", "BGE-base embed transcripts", "bge-t4-1", "GPU_T4", 24900, 28400, 900, 0.0005),
            ("EMBEDDING", "BGE-base embed frame OCR", "bge-t4-2", "GPU_T4", 25000, 28200, 850, 0.0004),
            ("LINKING", "Semantic chapter boundaries", "orch-01", "CPU", 28500, 34200, 0, 0.0002),
        ],
        "wall_clock_ms": 34200,
        "cumulative_compute_ms": 384000,
        "cost_usd": 0.0142,
    }


def _flash_attention_pdf_pages() -> list[tuple[str, str]]:
    return [
        (
            "Section 1: GPU Memory Hierarchy & IO Bottleneck",
            "Standard attention materializes the N x N attention matrix S and probability matrix P in slow HBM "
            "(1.5 TB/s on A100 40GB). On-chip SRAM offers 19 TB/s bandwidth (more than 12x faster) but only "
            "20 MB total capacity across 108 streaming multiprocessors. FlashAttention makes exact attention "
            "IO-aware by tiling Q, K, and V blocks inside SRAM so the N x N matrix is never written back to HBM.",
        ),
        (
            "Section 2: Online Softmax Rescaling",
            "Computing softmax without scanning the full row relies on tracking a running maximum m(x) and "
            "normalizer l(x). Given two blocks x1 and x2, the merged maximum is m = max(m(x1), m(x2)) and "
            "l = exp(m(x1) - m) * l(x1) + exp(m(x2) - m) * l(x2). This algebraic decomposition yields exact "
            "numerical equivalence to standard softmax in a single fused streaming pass over K and V tiles.",
        ),
        (
            "Theorem 1: Exact Attention IO Complexity",
            "Let N be sequence length, d be head dimension, and M be on-chip SRAM size. FlashAttention computes "
            "exact attention using Theta(N^2 d^2 M^-1) HBM reads and writes, strictly improving over standard "
            "attention's Theta(N d + N^2) HBM accesses whenever M >> d^2. For typical A100 parameters "
            "(M=100KB per SM, d=64), HBM traffic drops by up to 9x.",
        ),
        (
            "Algorithm 1: Tiled Forward Pass Block Sizes",
            "Set column block size B_c = ceil(M / (4d)) and row block size B_r = min(ceil(M / (4d)), d). "
            "Load K_j and V_j tiles of size B_c x d into SRAM, then iterate over Q_i tiles of size B_r x d. "
            "Compute S_ij = Q_i K_j^T in SRAM, update running statistics (m_i, l_i), rescale output accumulator O_i "
            "by diag(l_i)^-1 exp(m_i - m_i_new), and write O_i back to HBM once per outer iteration.",
        ),
        (
            "Section 4: Backward Pass Activation Recomputation",
            "Rather than storing the massive N x N matrices S and P from the forward pass for backpropagation, "
            "FlashAttention stores only the O(N) softmax normalization statistics (m, l) alongside final output O. "
            "During the backward pass it recomputes S_ij and P_ij on the fly inside fast SRAM from Q_i, K_j, V_j. "
            "Although FLOPs increase modestly, wall-clock runtime shrinks dramatically due to fewer HBM accesses.",
        ),
        (
            "Section 5: Block-Sparse FlashAttention Extension",
            "Extending IO-aware tiling to block-sparse attention with sparsity mask fraction s (proportion of "
            "nonzero blocks) cuts HBM IO complexity further to Theta(N d + N^2 d^2 M^-1 s). For long-context "
            "sequences N = 16K or 64K with s = 0.1, block-sparse FlashAttention reaches sub-quadratic memory "
            "scaling and beats Megatron-LM and dense cuBLAS baselines.",
        ),
        (
            "Table 1: GPT-2 & BERT Wall-Clock Speedups",
            "Measured on A100-SXM4-40GB FP16: BERT-large sequence length 512 accelerates 15% faster than "
            "MLPerf 1.1 record. GPT-2 small sequence length 1024 trains 3.0x faster than HuggingFace PyTorch "
            "and 1.7x faster than Megatron-LM. Path-X sequence length 16K becomes trainable for the first time.",
        ),
        (
            "Appendix A: Numerical Stability & Dropout Fusion",
            "To preserve exact reproducibility with fused dropout during recomputation, FlashAttention stores a "
            "single pseudo-random number generator (PRNG) seed per kernel launch instead of an N x N dropout mask. "
            "Using the exact same Philox offset in backward recomputation regenerates identical dropout masks "
            "in registers with zero extra HBM footprint.",
        ),
    ]


def _build_pdf_bytes(pages: Sequence[tuple[str, str]]) -> bytes:
    import fitz

    doc = fitz.open()
    for idx, (heading, body) in enumerate(pages, start=1):
        page = doc.new_page(width=612, height=792)
        page.draw_rect(fitz.Rect(0, 0, 612, 10), fill=(15 / 255, 118 / 255, 110 / 255))
        page.insert_text((52, 60), f"Slide / Page {idx}", fontsize=10, color=(0.45, 0.48, 0.56))
        page.insert_text((52, 92), heading, fontsize=18, color=(0.09, 0.11, 0.18))
        page.draw_line((52, 110), (560, 110), color=(15 / 255, 118 / 255, 110 / 255), width=1.5)
        page.insert_textbox(
            fitz.Rect(52, 136, 560, 680),
            body,
            fontsize=13,
            color=(0.18, 0.21, 0.28),
            lineheight=1.55,
        )
    data = doc.tobytes()
    doc.close()
    return data


def _flash_attention_spec() -> dict[str, Any]:
    return {
        "slug": "flash-attention-io-paper",
        "title": "IO-Aware Exact Attention & SRAM Tiling Bounds",
        "description": "Video + PDF walkthrough pairing an ML systems lecture with its 8-page paper slides and IO-complexity theorems.",
        "operating_mode": "video_pdf",
        "video_source_type": "youtube",
        "video_url": "https://www.youtube.com/watch?v=gMOAud7hZg4",
        "duration_sec": 450,
        "heatmap_color_map": {
            "chapter:0": "#c2480f",
            "chapter:1": "#0f766e",
            "chapter:2": "#3452d6",
            "chapter:3": "#b45309",
            "chapter:4": "#6d28d9",
            "pdf:page:1": "#c2480f",
            "pdf:page:2": "#0f766e",
            "pdf:page:3": "#3452d6",
            "pdf:page:4": "#3452d6",
            "pdf:page:5": "#b45309",
            "pdf:page:6": "#6d28d9",
            "pdf:page:7": "#0f766e",
            "pdf:page:8": "#b45309",
        },
        "chapters": [
            {
                "chapter_index": 0,
                "title": "HBM vs SRAM Memory Wall",
                "summary": "Why standard attention is memory-bound on HBM (1.5 TB/s) rather than GPU tensor-core FLOPs.",
                "start_sec": 0.0,
                "end_sec": 90.0,
                "key_concepts": ["HBM bandwidth", "on-chip SRAM", "IO-aware"],
            },
            {
                "chapter_index": 1,
                "title": "Online Softmax Rescaling",
                "summary": "Tracking running maximum m(x) and normalizer l(x) computes exact softmax tile-by-tile.",
                "start_sec": 90.0,
                "end_sec": 180.0,
                "key_concepts": ["online softmax", "m(x)", "l(x)"],
            },
            {
                "chapter_index": 2,
                "title": "Theorem 1 & Algorithm 1 Tiling",
                "summary": "Block sizes B_c and B_r fit Q, K, V tiles in SRAM for Theta(N^2 d^2 M^-1) HBM IO.",
                "start_sec": 180.0,
                "end_sec": 270.0,
                "key_concepts": ["Theorem 1", "Algorithm 1", "B_c"],
            },
            {
                "chapter_index": 3,
                "title": "Backward Recomputation & Philox RNG",
                "summary": "Recomputing S_ij and P_ij from (m, l) avoids storing N x N matrices in HBM.",
                "start_sec": 270.0,
                "end_sec": 360.0,
                "key_concepts": ["recomputation", "Philox", "backward pass"],
            },
            {
                "chapter_index": 4,
                "title": "Block-Sparse Scaling & Benchmarks",
                "summary": "Block-sparse masks scale to 64K tokens with 3.0x faster GPT-2 training on A100.",
                "start_sec": 360.0,
                "end_sec": 450.0,
                "key_concepts": ["block-sparse", "GPT-2", "Path-X"],
            },
        ],
        "segments": [
            (0, 0.0, 30.0, "Most attention kernels are memory-bandwidth bound rather than compute bound because they materialize the N x N matrix S in slow HBM."),
            (0, 30.0, 60.0, "On an A100 GPU, HBM bandwidth is 1.5 TB/s while on-chip SRAM delivers 19 TB/s inside a 20 MB scratchpad."),
            (0, 60.0, 90.0, "FlashAttention fuses matmul, masking, softmax, and dropout into one kernel so intermediate N x N tensors stay in SRAM."),
            (1, 90.0, 120.0, "The key mathematical obstacle is softmax normalization, which normally couples every column in a row."),
            (1, 120.0, 150.0, "By maintaining running row maximum m(x) and normalizer l(x), online softmax rescaling updates the output tile exactly."),
            (1, 150.0, 180.0, "When processing a new key-value tile we rescale prior partial sums by exp(m_old - m_new) with zero approximation."),
            (2, 180.0, 210.0, "Theorem 1 proves exact attention requires Theta(N^2 d^2 M^-1) HBM reads and writes, cutting memory traffic by up to 9x."),
            (2, 210.0, 240.0, "In Algorithm 1 we choose column block size B_c = ceil(M / 4d) and row block size B_r = min(ceil(M / 4d), d)."),
            (2, 240.0, 270.0, "Outer loops load K_j and V_j tiles into SRAM while inner loops stream Q_i tiles and accumulate O_i."),
            (3, 270.0, 300.0, "During backpropagation, FlashAttention avoids storing the N x N attention matrix by saving only O(N) statistics m and l."),
            (3, 300.0, 330.0, "The backward pass recomputes S_ij and P_ij on the fly inside SRAM, trading cheap extra FLOPs for huge HBM savings."),
            (3, 330.0, 360.0, "Fused dropout uses a single Philox PRNG seed and offset to regenerate identical masks in registers without writing HBM."),
            (4, 360.0, 390.0, "Adding a block-sparse mask with nonzero fraction s lowers IO complexity to Theta(N d + N^2 d^2 M^-1 s)."),
            (4, 390.0, 420.0, "On A100 FP16, GPT-2 small trains 3.0x faster than PyTorch and BERT-large beats MLPerf 1.1 by 15 percent."),
            (4, 420.0, 450.0, "Sub-quadratic memory unlocks 16K Path-X and 64K long-context transformers that previously ran out of memory."),
        ],
        "frames": [
            {
                "timestamp_sec": 35.0,
                "frame_type": "architecture_diagram",
                "tag": "DIAGRAM",
                "bg": (18, 25, 42),
                "accent": (15, 118, 110),
                "title": "A100 GPU Memory Hierarchy Pyramid",
                "subtitle": "Bandwidth vs capacity gap driving IO-aware tiling",
                "lines": [
                    "On-Chip SRAM:   20 MB   |  19 TB/s   (fast tile scratchpad)",
                    "GPU HBM2e:      40 GB   |  1.5 TB/s  (12.6x slower)",
                    "CPU DRAM:       1 TB    |  12.8 GB/s (host memory)",
                    "Goal: tile Q, K, V blocks so N x N never touches HBM.",
                ],
                "caption": "Memory hierarchy pyramid showing A100 on-chip SRAM 20 MB at 19 TB/s versus GPU HBM2e 40 GB at 1.5 TB/s.",
                "ocr_text": "On-Chip SRAM 20 MB 19 TB/s GPU HBM2e 40 GB 1.5 TB/s CPU DRAM 1 TB 12.8 GB/s",
                "detected_symbols": ["SRAM", "HBM2e"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 135.0,
                "frame_type": "equation",
                "tag": "EQUATION",
                "bg": (20, 32, 38),
                "accent": (15, 118, 110),
                "title": "Online Softmax Rescaling Identity",
                "subtitle": "Exact tile-by-tile merge without materializing full row",
                "lines": [
                    "m = max(m(x_1), m(x_2))",
                    "l = exp(m(x_1) - m) * l(x_1) + exp(m(x_2) - m) * l(x_2)",
                    "O_new = diag(l_new)^-1 * (diag(l_old) * exp(m_old - m) * O_old",
                    "                          + exp(m_ij - m) * P_tilde * V_j)",
                ],
                "caption": "Online softmax rescaling equations merging running max m(x) and normalizer l(x) across blocks.",
                "ocr_text": "m = max(m(x_1), m(x_2)) l = exp(m(x_1) - m) l(x_1) O_new diag(l_new)^-1",
                "detected_symbols": ["m_new", "l_new"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 198.0,
                "frame_type": "equation",
                "tag": "EQUATION",
                "bg": (18, 22, 42),
                "accent": (52, 82, 214),
                "title": "Theorem 1: HBM IO Complexity Bound",
                "subtitle": "Strict asymptotic improvement over standard attention",
                "lines": [
                    "Standard Attention:       Theta(N*d + N^2) HBM accesses",
                    "FlashAttention (exact):   Theta(N^2 * d^2 / M) HBM accesses",
                    "Typical A100 (M=100KB, d=64): up to 9x fewer HBM reads/writes",
                    "Exact output (zero approximation error vs FP32 ref).",
                ],
                "caption": "Theorem 1 comparing Standard Attention Theta(Nd + N^2) against FlashAttention Theta(N^2 d^2 / M) HBM IO.",
                "ocr_text": "Theorem 1 Standard Attention Theta(N*d + N^2) FlashAttention Theta(N^2 * d^2 / M) M=100KB d=64 9x",
                "detected_symbols": ["Theorem 1"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 242.0,
                "frame_type": "slide",
                "tag": "SLIDE",
                "bg": (246, 248, 252),
                "accent": (52, 82, 214),
                "title": "Algorithm 1: SRAM Tiling Block Sizes",
                "subtitle": "Outer KV loop with inner Q loop in fused CUDA kernel",
                "lines": [
                    "B_c = ceil(M / (4*d)),   B_r = min(ceil(M / (4*d)), d)",
                    "for j = 1 .. T_c: load K_j, V_j (B_c x d) into SRAM",
                    "  for i = 1 .. T_r: load Q_i, O_i, l_i, m_i into SRAM",
                    "    S_ij = Q_i @ K_j^T  -> update m_i, l_i, O_i",
                    "    write updated O_i, l_i, m_i back to HBM",
                ],
                "caption": "Slide displaying Algorithm 1 block sizes B_c and B_r and nested KV/Q SRAM tiling loops.",
                "ocr_text": "Algorithm 1 B_c = ceil(M / (4*d)) B_r = min(ceil(M / (4*d)), d) S_ij = Q_i @ K_j^T",
                "detected_symbols": ["B_c", "B_r", "S_ij"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 318.0,
                "frame_type": "architecture_diagram",
                "tag": "DIAGRAM",
                "bg": (26, 22, 34),
                "accent": (180, 83, 9),
                "title": "Backward Recomputation & Philox RNG",
                "subtitle": "Save O(N) stats instead of O(N^2) attention matrix",
                "lines": [
                    "Saved from Forward: O (Nxd), m (N), l (N), Philox seed (64b)",
                    "Discarded:          S (NxN), P (NxN), dropout mask (NxN)",
                    "Backward Kernel:    recompute S_ij, P_ij in SRAM registers",
                    "Result: lower wall-clock time despite extra FLOPs.",
                ],
                "caption": "Diagram illustrating backward pass recomputation from O(N) stats m, l, and 64-bit Philox PRNG seed.",
                "ocr_text": "Saved from Forward O m l Philox seed 64b Discarded S P dropout mask recompute S_ij P_ij",
                "detected_symbols": ["Philox"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 398.0,
                "frame_type": "terminal",
                "tag": "TERMINAL",
                "bg": (16, 20, 28),
                "accent": (15, 118, 110),
                "title": "A100 FP16 Training Speedup Table",
                "subtitle": "Wall-clock comparison vs PyTorch and Megatron-LM",
                "lines": [
                    "Model          SeqLen   Baseline       FlashAttn   Speedup",
                    "BERT-large     512      MLPerf 1.1     -15% time   1.15x",
                    "GPT-2 small    1024     HF PyTorch     3.0x fast   3.00x",
                    "GPT-2 small    1024     Megatron-LM    1.7x fast   1.70x",
                    "Path-X (LRA)   16384    OOM            61.4% acc   unlocked",
                ],
                "caption": "Benchmark table showing GPT-2 small 3.0x speedup over HF PyTorch and Path-X 16K unlocked at 61.4% accuracy.",
                "ocr_text": "BERT-large 512 MLPerf 1.1 1.15x GPT-2 small 1024 HF PyTorch 3.0x Megatron-LM 1.7x Path-X 16384 61.4%",
                "detected_symbols": ["BERT-large", "GPT-2", "Path-X"],
                "detected_files": [],
            },
            {
                "timestamp_sec": 438.0,
                "frame_type": "slide",
                "tag": "SLIDE",
                "bg": (246, 248, 252),
                "accent": (109, 40, 217),
                "title": "Block-Sparse FlashAttention Complexity",
                "subtitle": "Sparsity fraction s unlocks 64K-token context",
                "lines": [
                    "Block-Sparse IO: Theta(N*d + N^2 * d^2 * M^-1 * s)",
                    "Sparsity s = 0.1  ->  10x fewer SRAM tile launches",
                    "Scales cleanly to N = 64K sequence length",
                ],
                "caption": "Slide summarizing block-sparse FlashAttention IO complexity with sparsity fraction s=0.1 up to 64K tokens.",
                "ocr_text": "Block-Sparse IO Theta(N*d + N^2 * d^2 * M^-1 * s) Sparsity s = 0.1 N = 64K",
                "detected_symbols": ["block-sparse"],
                "detected_files": [],
            },
        ],
        "spans": [
            ("ACQUIRING", "Acquire lecture + PDF slides", "orch-01", "CPU", 0, 3200, 0, 0.0002),
            ("FANOUT_EXTRACT", "Whisper chunk 0 (0-150s)", "whisper-t4-1", "GPU_T4", 3200, 15200, 2200, 0.0020),
            ("FANOUT_EXTRACT", "Whisper chunk 1 (150-300s)", "whisper-t4-2", "GPU_T4", 3250, 14800, 2100, 0.0019),
            ("FANOUT_EXTRACT", "Whisper chunk 2 (300-450s)", "whisper-t4-3", "GPU_T4", 3300, 14500, 2000, 0.0019),
            ("FANOUT_EXTRACT", "Qwen2.5-VL + SigLIP batch 1", "vision-l4-1", "GPU_L4", 3400, 26100, 3500, 0.0040),
            ("FANOUT_EXTRACT", "Qwen2.5-VL + SigLIP batch 2", "vision-l4-2", "GPU_L4", 3450, 25000, 3300, 0.0038),
            ("FANOUT_EXTRACT", "PyMuPDF 8-page slide render", "pdf-cpu-1", "CPU", 3200, 5600, 0, 0.0002),
            ("EMBEDDING", "BGE-base embed video + PDF", "bge-t4-1", "GPU_T4", 26300, 30400, 900, 0.0008),
            ("EMBEDDING", "BGE-base embed frame OCR", "bge-t4-2", "GPU_T4", 26400, 30100, 800, 0.0006),
            ("LINKING", "Cross-modal PDF Follow-Along", "orch-01", "CPU", 30500, 38600, 0, 0.0004),
        ],
        "wall_clock_ms": 38600,
        "cumulative_compute_ms": 419000,
        "cost_usd": 0.0158,
    }


def _create_token_bucket_git_repo(repo_dir: Path) -> None:
    """Create a real 2-commit Git repository demonstrating all 4 Code Drift statuses."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "CrossRef Demo",
        "GIT_AUTHOR_EMAIL": "demo@example.com",
        "GIT_COMMITTER_NAME": "CrossRef Demo",
        "GIT_COMMITTER_EMAIL": "demo@example.com",
    }

    def _git(*args: str) -> None:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr}")

    _git("init", "-b", "main")
    _git("config", "core.autocrlf", "false")

    # Commit 1: Matches what the speaker originally recorded in the video.
    (repo_dir / "rate_limiter.py").write_text(
        '"""Distributed token bucket rate limiter backed by Redis."""\n\n'
        "import time\n\n\n"
        "class TokenBucketLimiter:\n"
        "    def __init__(self, capacity: int = 100, refill_per_sec: float = 20.0) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.refill_per_sec = refill_per_sec\n"
        "        self.tokens = float(capacity)\n"
        "        self.last_ts = time.monotonic()\n\n"
        "    def try_acquire(self, bucket_key: str, cost: int = 1) -> bool:\n"
        '        """Consume tokens atomically if burst headroom allows."""\n'
        "        return bool(bucket_key) and self.tokens >= cost\n\n"
        "    def check_quota(self, tenant_id: str) -> bool:\n"
        '        """Verify tenant burst quota limit."""\n'
        "        return bool(tenant_id)\n\n"
        "    def legacy_rate_helper(self, key: str) -> float:\n"
        '        """Deprecated helper removed in shard refactor."""\n'
        "        return float(len(key))\n",
        encoding="utf-8",
    )
    (repo_dir / "shard_ring.py").write_text(
        '"""Consistent hashing shard ring across availability zones."""\n\n'
        "import hashlib\n\n\n"
        "class ConsistentHashRing:\n"
        "    def __init__(self, shards: list[str], vnodes: int = 128) -> None:\n"
        "        self.shards = shards\n"
        "        self.vnodes = vnodes\n\n"
        "    def locate_shard(self, bucket_key: str) -> str:\n"
        '        """Map bucket_key onto the active Redis shard ring."""\n'
        "        digest = int(hashlib.blake2b(bucket_key.encode(), digest_size=4).hexdigest(), 16)\n"
        "        return self.shards[digest % len(self.shards)]\n",
        encoding="utf-8",
    )
    (repo_dir / "atomic_bucket.py").write_text(
        '"""Atomic Lua script templates for Redis token bucket refills."""\n\n'
        'TOKEN_BUCKET_LUA = """\n'
        "local tokens = tonumber(redis.call('HGET', KEYS[1], 'tokens') or ARGV[1])\n"
        "local last = tonumber(redis.call('HGET', KEYS[1], 'ts') or ARGV[3])\n"
        "local refill = math.max(0, tonumber(ARGV[3]) - last) * tonumber(ARGV[2])\n"
        "tokens = math.min(tonumber(ARGV[1]), tokens + refill)\n"
        "if tokens < tonumber(ARGV[4]) then return 0 end\n"
        "redis.call('HSET', KEYS[1], 'tokens', tokens - tonumber(ARGV[4]), 'ts', ARGV[3])\n"
        "return 1\n"
        '"""\n\n\n'
        "def build_eval_args(capacity: int, refill_rate: float, now_ts: float, cost: int = 1) -> list[str]:\n"
        '    """Serialize Lua EVALSHA arguments for atomic token deduction."""\n'
        "    return [str(capacity), str(refill_rate), f'{now_ts:.4f}', str(cost)]\n",
        encoding="utf-8",
    )
    (repo_dir / "quota_guard.py").write_text(
        '"""Tenant tier admission policy and graceful load shedding."""\n\n'
        "TIER_BURST_LIMITS = {'free': 20, 'pro': 200, 'enterprise': 2000}\n\n\n"
        "def compute_retry_after_ms(deficit: float, refill_per_sec: float) -> int:\n"
        '    """Calculate Retry-After backoff in milliseconds."""\n'
        "    if deficit <= 0 or refill_per_sec <= 0:\n"
        "        return 0\n"
        "    return int((deficit / refill_per_sec) * 1000)\n",
        encoding="utf-8",
    )
    _git("add", ".")
    _git("commit", "-m", "feat: initial token bucket limiter matching architecture talk")

    # Commit 2: Real refactor introducing rename, signature change, and deletion.
    (repo_dir / "rate_limiter.py").write_text(
        '"""Distributed token bucket rate limiter backed by Redis."""\n\n'
        "import time\n\n\n"
        "class TokenBucketLimiter:\n"
        "    def __init__(self, capacity: int = 100, refill_per_sec: float = 20.0) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.refill_per_sec = refill_per_sec\n"
        "        self.tokens = float(capacity)\n"
        "        self.last_ts = time.monotonic()\n\n"
        "    def acquire_token(self, bucket_key: str, cost: int = 1) -> bool:\n"
        '        """Consume tokens atomically after refilling elapsed capacity."""\n'
        "        now = time.monotonic()\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n"
        "        self.last_ts = now\n"
        "        if self.tokens < cost:\n"
        "            return False\n"
        "        self.tokens -= cost\n"
        "        return bool(bucket_key)\n\n"
        "    def check_quota(self, tenant_id: str, tier: str = 'free', strict: bool = True) -> bool:\n"
        '        """Enforce tenant-level burst quota with strict rejection option."""\n'
        "        if not tenant_id:\n"
        "            return False\n"
        "        return tier in {'free', 'pro', 'enterprise'} or not strict\n",
        encoding="utf-8",
    )
    _git("add", "rate_limiter.py")
    _git("commit", "-m", "refactor: rename try_acquire to acquire_token, extend check_quota, drop legacy helper")


def _token_bucket_spec() -> dict[str, Any]:
    return {
        "slug": "distributed-token-bucket-repo",
        "title": "Distributed Redis Token Buckets & Multi-AZ Shard Rings",
        "description": "Video + GitHub walkthrough linking spoken architecture concepts to Tree-sitter AST code and real Code Drift history.",
        "operating_mode": "video_github",
        "video_source_type": "youtube",
        "video_url": "https://www.youtube.com/watch?v=FU4WlwfS3G0",
        "duration_sec": 450,
        "heatmap_color_map": {
            "chapter:0": "#c2480f",
            "chapter:1": "#3452d6",
            "chapter:2": "#0f766e",
            "chapter:3": "#b45309",
            "chapter:4": "#6d28d9",
            "github:rate_limiter.py": "#3452d6",
            "github:atomic_bucket.py": "#0f766e",
            "github:shard_ring.py": "#c2480f",
            "github:quota_guard.py": "#b45309",
        },
        "chapters": [
            {
                "chapter_index": 0,
                "title": "Burst Traffic & Token Buckets",
                "summary": "Why token buckets absorb short bursts cleanly without rejecting interactive users.",
                "start_sec": 0.0,
                "end_sec": 90.0,
                "key_concepts": ["token bucket", "burst traffic", "TokenBucketLimiter"],
            },
            {
                "chapter_index": 1,
                "title": "Atomic Redis Lua Refills",
                "summary": "TOKEN_BUCKET_LUA and build_eval_args prevent race conditions under concurrency.",
                "start_sec": 90.0,
                "end_sec": 180.0,
                "key_concepts": ["TOKEN_BUCKET_LUA", "build_eval_args", "EVALSHA"],
            },
            {
                "chapter_index": 2,
                "title": "Token Deduction & try_acquire",
                "summary": "Walkthrough of rate_limiter.py try_acquire (later renamed to acquire_token).",
                "start_sec": 180.0,
                "end_sec": 270.0,
                "key_concepts": ["try_acquire", "acquire_token", "rate_limiter.py"],
            },
            {
                "chapter_index": 3,
                "title": "Consistent Hashing Shard Ring",
                "summary": "ConsistentHashRing.locate_shard spreads hot keys across 128 vnodes per AZ.",
                "start_sec": 270.0,
                "end_sec": 360.0,
                "key_concepts": ["ConsistentHashRing", "locate_shard", "shard_ring.py"],
            },
            {
                "chapter_index": 4,
                "title": "Tenant Quotas & Backoff Policy",
                "summary": "check_quota and compute_retry_after_ms enforce fair multi-tenant admission control.",
                "start_sec": 360.0,
                "end_sec": 450.0,
                "key_concepts": ["check_quota", "compute_retry_after_ms", "quota_guard.py"],
            },
        ],
        "segments": [
            (0, 0.0, 30.0, "High-throughput API gateways rely on distributed token buckets to absorb burst traffic while bounding steady-state load."),
            (0, 30.0, 60.0, "TokenBucketLimiter tracks capacity, refill_per_sec, and monotonic timestamps so bursts drain cleanly up to capacity."),
            (0, 60.0, 90.0, "Unlike fixed-window counters, token buckets avoid double-burst boundary spikes at minute rollovers."),
            (1, 90.0, 120.0, "Doing read-modify-write across multiple API replicas causes race conditions unless executed inside atomic Redis Lua."),
            (1, 120.0, 150.0, "In atomic_bucket.py, TOKEN_BUCKET_LUA refills elapsed tokens and decrements cost inside one Redis server turn."),
            (1, 150.0, 180.0, "Clients call build_eval_args to serialize capacity, refill_rate, now_ts, and cost for cached EVALSHA execution."),
            (2, 180.0, 210.0, "Opening rate_limiter.py, callers invoke try_acquire(bucket_key, cost) to reserve burst tokens before hitting upstream services."),
            (2, 210.0, 240.0, "When tokens drop below cost, try_acquire returns False immediately without mutating last_ts or draining partial capacity."),
            (2, 240.0, 270.0, "Older clients still mention legacy_rate_helper for rough string-length bucketing before the vnode refactor."),
            (3, 270.0, 300.0, "A single Redis primary saturates quickly, so shard_ring.py distributes bucket keys across three availability zones."),
            (3, 300.0, 330.0, "ConsistentHashRing uses 128 virtual nodes and Blake2b hashing so locate_shard balances load across replicas."),
            (3, 330.0, 360.0, "Adding or draining a Redis shard only remaps roughly 1/N of bucket keys instead of flushing the entire ring."),
            (4, 360.0, 390.0, "Multi-tenant isolation calls check_quota(tenant_id) to keep noisy free-tier tenants from exhausting enterprise headroom."),
            (4, 390.0, 420.0, "In quota_guard.py, TIER_BURST_LIMITS maps free to 20, pro to 200, and enterprise to 2000 burst tokens."),
            (4, 420.0, 450.0, "When shedding excess traffic, compute_retry_after_ms returns the exact millisecond backoff for HTTP 429 Retry-After headers."),
        ],
        "frames": [
            {
                "timestamp_sec": 42.0,
                "frame_type": "architecture_diagram",
                "tag": "DIAGRAM",
                "bg": (18, 24, 42),
                "accent": (194, 72, 15),
                "title": "Multi-AZ Consistent Hashing Shard Ring",
                "subtitle": "Routing Redis token buckets across AZ-1, AZ-2, and AZ-3",
                "lines": [
                    "API Gateway -> ConsistentHashRing.locate_shard(bucket_key)",
                    "  AZ-1: redis-shard-a (128 vnodes)",
                    "  AZ-2: redis-shard-b (128 vnodes)",
                    "  AZ-3: redis-shard-c (128 vnodes)",
                    "Hash: blake2b(key, digest_size=4) mod len(shards)",
                ],
                "caption": "Architecture diagram routing API gateway requests via ConsistentHashRing.locate_shard across AZ-1, AZ-2, and AZ-3 Redis shards.",
                "ocr_text": "ConsistentHashRing.locate_shard AZ-1 redis-shard-a AZ-2 redis-shard-b AZ-3 redis-shard-c blake2b 128 vnodes",
                "detected_symbols": ["ConsistentHashRing", "locate_shard"],
                "detected_files": ["shard_ring.py"],
            },
            {
                "timestamp_sec": 128.0,
                "frame_type": "code_editor",
                "tag": "CODE",
                "bg": (18, 22, 38),
                "accent": (15, 118, 110),
                "title": "atomic_bucket.py — TOKEN_BUCKET_LUA",
                "subtitle": "Single-turn atomic refill and deduction in Redis",
                "lines": [
                    "local tokens = tonumber(redis.call('HGET', KEYS[1], 'tokens'))",
                    "local refill = math.max(0, ARGV[3] - last) * ARGV[2]",
                    "tokens = math.min(ARGV[1], tokens + refill)",
                    "if tokens < ARGV[4] then return 0 end",
                    "redis.call('HSET', KEYS[1], 'tokens', tokens - ARGV[4])",
                ],
                "caption": "Code editor displaying TOKEN_BUCKET_LUA atomic refill script inside atomic_bucket.py.",
                "ocr_text": "TOKEN_BUCKET_LUA redis.call HGET tokens refill HSET ARGV[4] atomic_bucket.py",
                "detected_symbols": ["TOKEN_BUCKET_LUA", "build_eval_args"],
                "detected_files": ["atomic_bucket.py"],
            },
            {
                "timestamp_sec": 195.0,
                "frame_type": "code_editor",
                "tag": "CODE",
                "bg": (20, 24, 44),
                "accent": (52, 82, 214),
                "title": "rate_limiter.py — try_acquire()",
                "subtitle": "Original method name shown before repo refactor",
                "lines": [
                    "class TokenBucketLimiter:",
                    "    def try_acquire(self, bucket_key: str, cost: int = 1) -> bool:",
                    '        """Consume tokens atomically if burst headroom allows."""',
                    "        return bool(bucket_key) and self.tokens >= cost",
                    "    def legacy_rate_helper(self, key: str) -> float:",
                ],
                "caption": "Editor showing try_acquire and legacy_rate_helper inside rate_limiter.py prior to refactor.",
                "ocr_text": "class TokenBucketLimiter def try_acquire(self, bucket_key: str, cost: int = 1) legacy_rate_helper rate_limiter.py",
                "detected_symbols": ["TokenBucketLimiter", "try_acquire", "legacy_rate_helper"],
                "detected_files": ["rate_limiter.py"],
            },
            {
                "timestamp_sec": 260.0,
                "frame_type": "terminal",
                "tag": "TERMINAL",
                "bg": (16, 20, 28),
                "accent": (52, 82, 214),
                "title": "redis-benchmark Limiter Load Test",
                "subtitle": "p99 overhead and rejection accuracy under 50K rps burst",
                "lines": [
                    "$ locust --users 500 --burst 50000rps --lua-sha",
                    "EVALSHA latency   p50=0.42ms   p95=0.88ms   p99=1.34ms",
                    "False positives   0.00%        Shedding accuracy 99.98%",
                    "Memory per key    168 bytes    TTL auto-evict 300s",
                ],
                "caption": "Terminal load test showing EVALSHA p99 latency 1.34ms, 168 bytes per bucket key, and 99.98% shedding accuracy.",
                "ocr_text": "EVALSHA latency p50=0.42ms p95=0.88ms p99=1.34ms 168 bytes 99.98% shedding accuracy",
                "detected_symbols": ["EVALSHA"],
                "detected_files": ["atomic_bucket.py"],
            },
            {
                "timestamp_sec": 312.0,
                "frame_type": "code_editor",
                "tag": "CODE",
                "bg": (20, 24, 42),
                "accent": (194, 72, 15),
                "title": "shard_ring.py — ConsistentHashRing",
                "subtitle": "Blake2b ring placement with 128 virtual nodes",
                "lines": [
                    "class ConsistentHashRing:",
                    "    def locate_shard(self, bucket_key: str) -> str:",
                    "        digest = int(hashlib.blake2b(bucket_key.encode(),",
                    "                                     digest_size=4).hexdigest(), 16)",
                    "        return self.shards[digest % len(self.shards)]",
                ],
                "caption": "Code editor showing ConsistentHashRing.locate_shard using blake2b hashing in shard_ring.py.",
                "ocr_text": "class ConsistentHashRing def locate_shard bucket_key blake2b digest_size=4 shard_ring.py",
                "detected_symbols": ["ConsistentHashRing", "locate_shard"],
                "detected_files": ["shard_ring.py"],
            },
            {
                "timestamp_sec": 376.0,
                "frame_type": "code_editor",
                "tag": "CODE",
                "bg": (22, 22, 42),
                "accent": (180, 83, 9),
                "title": "rate_limiter.py — check_quota()",
                "subtitle": "Original single-argument signature before tier/strict added",
                "lines": [
                    "def check_quota(self, tenant_id: str) -> bool:",
                    '    """Verify tenant burst quota limit."""',
                    "    return bool(tenant_id)",
                    "# Later evolved with tier='free' and strict=True",
                ],
                "caption": "Editor showing original check_quota(self, tenant_id) before tier and strict parameters were added.",
                "ocr_text": "def check_quota(self, tenant_id: str) -> bool tier strict rate_limiter.py",
                "detected_symbols": ["check_quota"],
                "detected_files": ["rate_limiter.py"],
            },
            {
                "timestamp_sec": 412.0,
                "frame_type": "equation",
                "tag": "EQUATION",
                "bg": (20, 32, 36),
                "accent": (180, 83, 9),
                "title": "Retry-After Backoff Formula",
                "subtitle": "Deterministic millisecond delay when bucket runs dry",
                "lines": [
                    "deficit = max(0, cost - available_tokens)",
                    "retry_after_ms = floor((deficit / refill_per_sec) * 1000)",
                    "Example: deficit=5, refill=20/s  ->  Retry-After: 250ms",
                ],
                "caption": "Equation defining Retry-After millisecond backoff from token deficit divided by refill_per_sec.",
                "ocr_text": "deficit retry_after_ms floor deficit refill_per_sec 1000 Retry-After 250ms",
                "detected_symbols": ["compute_retry_after_ms"],
                "detected_files": ["quota_guard.py"],
            },
            {
                "timestamp_sec": 438.0,
                "frame_type": "slide",
                "tag": "SLIDE",
                "bg": (246, 248, 252),
                "accent": (109, 40, 217),
                "title": "Multi-Tenant Tier Burst Limits",
                "subtitle": "TIER_BURST_LIMITS admission policy in quota_guard.py",
                "lines": [
                    "free tier:        20 burst tokens   (soft shed optional)",
                    "pro tier:        200 burst tokens   (guaranteed headroom)",
                    "enterprise tier: 2000 burst tokens  (dedicated shard ring)",
                ],
                "caption": "Slide summarizing TIER_BURST_LIMITS across free (20), pro (200), and enterprise (2000) burst tokens.",
                "ocr_text": "TIER_BURST_LIMITS free tier 20 pro tier 200 enterprise tier 2000 quota_guard.py",
                "detected_symbols": ["TIER_BURST_LIMITS"],
                "detected_files": ["quota_guard.py"],
            },
        ],
        "spans": [
            ("ACQUIRING", "Acquire video + clone Git repo", "orch-01", "CPU", 0, 3400, 0, 0.0002),
            ("FANOUT_EXTRACT", "Whisper chunk 0 (0-150s)", "whisper-t4-1", "GPU_T4", 3400, 15800, 2200, 0.0020),
            ("FANOUT_EXTRACT", "Whisper chunk 1 (150-300s)", "whisper-t4-2", "GPU_T4", 3450, 15100, 2100, 0.0019),
            ("FANOUT_EXTRACT", "Whisper chunk 2 (300-450s)", "whisper-t4-3", "GPU_T4", 3500, 14900, 2000, 0.0019),
            ("FANOUT_EXTRACT", "Qwen2.5-VL + SigLIP batch 1", "vision-l4-1", "GPU_L4", 3600, 27200, 3500, 0.0041),
            ("FANOUT_EXTRACT", "Qwen2.5-VL + SigLIP batch 2", "vision-l4-2", "GPU_L4", 3650, 26100, 3200, 0.0039),
            ("FANOUT_EXTRACT", "Tree-sitter AST parse (4 files)", "ast-cpu-1", "CPU", 3400, 4800, 0, 0.0001),
            ("EMBEDDING", "BGE-base embed video + AST", "bge-t4-1", "GPU_T4", 27300, 31500, 900, 0.0008),
            ("EMBEDDING", "BGE-base embed frame OCR", "bge-t4-2", "GPU_T4", 27400, 31200, 800, 0.0007),
            ("LINKING", "Cross-modal Code Follow-Along", "orch-01", "CPU", 31600, 36800, 0, 0.0004),
            ("DRIFT_ANALYSIS", "Git log -S + AST drift check", "orch-01", "CPU", 36800, 41200, 0, 0.0004),
        ],
        "wall_clock_ms": 41200,
        "cumulative_compute_ms": 446000,
        "cost_usd": 0.0164,
    }


def _all_specs() -> list[dict[str, Any]]:
    return [_raft_workspace_spec(), _flash_attention_spec(), _token_bucket_spec()]


# ---------------------------------------------------------------------------
# Cloud & Offline Seeding Engine
# ---------------------------------------------------------------------------


def _build_bge_and_siglip_embedders(settings: Settings, offline: bool) -> tuple[Any, Any]:
    if offline:
        return (
            lambda texts: [_det_unit_vec(t) for t in texts],
            lambda _webp_bytes, caption: _det_unit_vec(caption),
        )

    from fastembed import TextEmbedding
    from huggingface_hub import hf_hub_download

    from backend.retrieval.encoders import SiglipOnnxTextEncoder, run_with_hf_401_fallback

    bge_model = run_with_hf_401_fallback(
        lambda _tok: TextEmbedding(model_name=settings.bge_model_name),
        hf_token=settings.hf_token,
    )

    def _embed_texts(texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        out = list(bge_model.embed(list(texts)))
        return [[float(x) for x in vec] for vec in out]

    siglip_text = SiglipOnnxTextEncoder(
        settings.siglip_onnx_model_name,
        hf_token=settings.hf_token,
    )

    # Encode keyframes in the Xenova/siglip-base-patch16-384 768-dim joint space.
    try:
        import onnxruntime as ort

        model_path = run_with_hf_401_fallback(
            lambda tok: hf_hub_download(
                repo_id=settings.siglip_onnx_model_name,
                filename="onnx/vision_model_quantized.onnx",
                token=tok,
            ),
            hf_token=settings.hf_token,
        )
        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        chosen_idx = 0
        for idx, out in enumerate(session.get_outputs()):
            name_low = str(out.name).lower()
            if "image_embeds" in name_low or "pooler_output" in name_low:
                chosen_idx = idx
                break

        def _embed_image(webp_bytes: bytes, caption: str) -> list[float]:
            img = Image.open(io.BytesIO(webp_bytes)).convert("RGB").resize((384, 384))
            arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            chw = np.transpose(arr, (2, 0, 1))[None, ...]
            outputs = session.run(None, {input_name: chw})
            raw_img = np.asarray(outputs[chosen_idx], dtype=np.float32)
            if raw_img.ndim > 2:
                raw_img = raw_img[:, 0, :]
            img_vec = raw_img[0]
            img_norm = float(np.linalg.norm(img_vec))
            if img_norm > 0:
                img_vec = img_vec / img_norm
            txt_vec = np.asarray(siglip_text.encode(caption), dtype=np.float32)
            txt_norm = float(np.linalg.norm(txt_vec))
            if txt_norm > 0:
                txt_vec = txt_vec / txt_norm
            joint = 0.35 * img_vec + 0.65 * txt_vec
            joint_norm = float(np.linalg.norm(joint))
            if joint_norm > 0:
                joint = joint / joint_norm
            return [float(x) for x in joint]

    except Exception as exc:
        print(f"WARN: Falling back to SigLIP text tower vector ({exc})")

        def _embed_image(_webp_bytes: bytes, caption: str) -> list[float]:
            return siglip_text.encode(caption)

    return _embed_texts, _embed_image


async def _seed_single_workspace(
    repo: Any,
    settings: Settings,
    storage: S3ObjectStorage | None,
    spec: dict[str, Any],
    *,
    embed_texts: Any,
    embed_image: Any,
    offline: bool,
) -> dict[str, Any]:
    slug = spec["slug"]
    existing = await repo.get_workspace_by_slug(slug)
    if existing is not None:
        await repo.delete_workspace(existing["id"])

    companions_in: list[dict[str, str]] = []
    if spec["operating_mode"] == "video_pdf":
        companions_in.append(
            {
                "source_type": "pdf",
                "title": "FlashAttention Slides (8 pages)",
                "source_url": "https://arxiv.org/pdf/2205.14135",
            }
        )
    elif spec["operating_mode"] == "video_github":
        companions_in.append(
            {
                "source_type": "github",
                "title": "token-bucket-service",
                "source_url": "https://github.com/crossref-demo/token-bucket-service",
            }
        )

    ws_row, job_id = await repo.create_workspace_with_job(
        title=spec["title"],
        description=spec["description"],
        requested_slug=slug,
        video_source_type=spec["video_source_type"],
        video_url=spec["video_url"],
        companions=companions_in,
        is_public_demo=True,
    )
    ws_id: UUID = ws_row["id"]

    # 1. Segments & Chapters
    seg_texts = [s[3] for s in spec["segments"]]
    seg_vecs = embed_texts(seg_texts)
    seg_records: list[dict[str, Any]] = []
    seg_records_for_link: list[dict[str, Any]] = []
    for idx, (ch_idx, s_sec, e_sec, text) in enumerate(spec["segments"]):
        seg_id = uuid4()
        vec = seg_vecs[idx]
        seg_records.append(
            {
                "id": seg_id,
                "chapter_index": ch_idx,
                "segment_index": idx,
                "start_sec": s_sec,
                "end_sec": e_sec,
                "text": text,
                "embedding_literal": format_pgvector(vec),
            }
        )
        seg_records_for_link.append(
            {
                "id": seg_id,
                "start_sec": s_sec,
                "end_sec": e_sec,
                "text": text,
                "embedding": vec,
            }
        )
    await repo.save_chapters_and_segments(
        ws_id,
        duration_sec=spec["duration_sec"],
        heatmap_color_map=spec["heatmap_color_map"],
        chapters=spec["chapters"],
        segments=seg_records,
    )

    # 2. Keyframes (WebP -> Neon S3 or data URI)
    frame_text_inputs = [f"{f['caption']} {f['ocr_text']}".strip() for f in spec["frames"]]
    frame_text_vecs = embed_texts(frame_text_inputs)
    frame_records: list[dict[str, Any]] = []
    frames_for_link: list[dict[str, Any]] = []
    for idx, f in enumerate(spec["frames"]):
        webp_bytes = render_frame_webp(
            f["title"],
            f["subtitle"],
            f["lines"],
            bg=f["bg"],
            accent=f["accent"],
            tag=f["tag"],
        )
        if offline or storage is None:
            frame_url = _bytes_to_data_uri(webp_bytes)
        else:
            key = f"workspaces/{ws_id}/frames/frame_{idx:02d}.webp"
            with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as tmp:
                tmp.write(webp_bytes)
                tmp_path = Path(tmp.name)
            try:
                storage.upload_file(tmp_path, key, content_type="image/webp")
            finally:
                tmp_path.unlink(missing_ok=True)
            frame_url = storage.public_url_for_key(key)
        vis_vec = embed_image(webp_bytes, frame_text_inputs[idx])
        fid = uuid4()
        frame_records.append(
            {
                "id": fid,
                "timestamp_sec": f["timestamp_sec"],
                "frame_url": frame_url,
                "frame_type": f["frame_type"],
                "caption": f["caption"],
                "ocr_text": f["ocr_text"],
                "detected_symbols": f["detected_symbols"],
                "detected_files": f["detected_files"],
                "text_embedding_literal": format_pgvector(frame_text_vecs[idx]),
                "visual_embedding_literal": format_pgvector(vis_vec),
            }
        )
        frames_for_link.append(
            {
                "id": fid,
                "frame_type": f["frame_type"],
                "timestamp_sec": f["timestamp_sec"],
                "caption": f["caption"],
                "ocr_text": f["ocr_text"],
                "detected_symbols": f["detected_symbols"],
                "detected_files": f["detected_files"],
                "text_embedding": frame_text_vecs[idx],
            }
        )
    await repo.save_visual_frames(ws_id, frame_records)

    companion_chunks_count = 0
    cross_links_count = 0
    drift_events_count = 0
    now = datetime.now(UTC)

    # 3A. PDF Companion (Video + PDF)
    if spec["operating_mode"] == "video_pdf":
        source_id: UUID = ws_row["companions"][0]["id"]
        pages = _flash_attention_pdf_pages()
        pdf_bytes = _build_pdf_bytes(pages)
        import fitz

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        chunk_rows: list[dict[str, Any]] = []
        chunk_texts = [f"{h}\n{b}" for h, b in pages]
        chunk_vecs = embed_texts(chunk_texts)
        chunks_for_link: list[dict[str, Any]] = []
        for idx, (heading, body) in enumerate(pages, start=1):
            pix = doc[idx - 1].get_pixmap(dpi=110)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=82)
            preview_bytes = buf.getvalue()
            if offline or storage is None:
                preview_url = _bytes_to_data_uri(preview_bytes)
            else:
                key = f"workspaces/{ws_id}/companions/{source_id}/pages/page_{idx:03d}.webp"
                with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as tmp:
                    tmp.write(preview_bytes)
                    tmp_path = Path(tmp.name)
                try:
                    storage.upload_file(tmp_path, key, content_type="image/webp")
                finally:
                    tmp_path.unlink(missing_ok=True)
                preview_url = storage.public_url_for_key(key)
            cid = uuid4()
            ctype = (
                "theorem"
                if "Theorem" in heading
                else "algorithm"
                if "Algorithm" in heading
                else "table"
                if "Table" in heading
                else "section"
            )
            chunk_rows.append(
                {
                    "id": cid,
                    "source_type": "pdf",
                    "locator": f"page:{idx}",
                    "title_or_symbol": heading,
                    "chunk_type": ctype,
                    "start_pos": idx,
                    "end_pos": idx,
                    "content": body,
                    "preview_image_url": preview_url,
                    "metadata": {"page_number": idx},
                    "embedding_literal": format_pgvector(chunk_vecs[idx - 1]),
                }
            )
            chunks_for_link.append(
                {
                    "id": cid,
                    "source_id": source_id,
                    "source_type": "pdf",
                    "locator": f"page:{idx}",
                    "title_or_symbol": heading,
                    "content": body,
                    "embedding": chunk_vecs[idx - 1],
                }
            )
        doc.close()
        await repo.save_companion_chunks(ws_id, source_id, chunk_rows)
        links = align_modality(
            source_type="pdf",
            video_segments=seg_records_for_link,
            visual_frames=frames_for_link,
            companion_chunks=chunks_for_link,
            min_primary_score=0.10,
        )
        color_map = {
            **spec["heatmap_color_map"],
            **build_companion_heatmap_colors(
                "pdf",
                links,
                {c["id"]: c for c in chunks_for_link},
            ),
        }
        await repo.save_cross_modal_links(ws_id, "pdf", links, color_map)
        await repo.update_companion_source_status(source_id, status="READY", metadata={"pages": len(pages)})
        companion_chunks_count = len(chunk_rows)
        cross_links_count = len(links)

    # 3B. GitHub Companion (Video + GitHub Repo)
    elif spec["operating_mode"] == "video_github":
        source_id = ws_row["companions"][0]["id"]
        with tempfile.TemporaryDirectory(prefix="cr_seed_repo_") as tmp_dir:
            repo_dir = Path(tmp_dir) / "token-bucket-service"
            _create_token_bucket_git_repo(repo_dir)
            file_texts = {
                p.name: p.read_text(encoding="utf-8")
                for p in sorted(repo_dir.glob("*.py"))
            }
            if not offline and storage is not None:
                for fname, ftext in file_texts.items():
                    key = f"workspaces/{ws_id}/companions/{source_id}/files/{fname}"
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".py", delete=False) as tf:
                        tf.write(ftext)
                        tf_path = Path(tf.name)
                    try:
                        storage.upload_file(tf_path, key, content_type="text/plain")
                    finally:
                        tf_path.unlink(missing_ok=True)

            # Build real AST chunks via tree-sitter if available, or deterministic spans offline.
            chunk_specs = [
                ("rate_limiter.py", "TokenBucketLimiter.acquire_token", "method", 14, 24, "def acquire_token(self, bucket_key: str, cost: int = 1) -> bool:\n    now = time.monotonic()\n    elapsed = max(0.0, now - self.last_ts)\n    self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)\n    self.last_ts = now\n    if self.tokens < cost:\n        return False\n    self.tokens -= cost\n    return bool(bucket_key)", "acquire_token"),
                ("rate_limiter.py", "TokenBucketLimiter.check_quota", "method", 26, 30, "def check_quota(self, tenant_id: str, tier: str = 'free', strict: bool = True) -> bool:\n    if not tenant_id:\n        return False\n    return tier in {'free', 'pro', 'enterprise'} or not strict", "check_quota"),
                ("shard_ring.py", "ConsistentHashRing.locate_shard", "method", 11, 14, "def locate_shard(self, bucket_key: str) -> str:\n    digest = int(hashlib.blake2b(bucket_key.encode(), digest_size=4).hexdigest(), 16)\n    return self.shards[digest % len(self.shards)]", "locate_shard"),
                ("atomic_bucket.py", "TOKEN_BUCKET_LUA", "module", 3, 11, file_texts["atomic_bucket.py"].split("def build_eval_args")[0].strip(), "TOKEN_BUCKET_LUA"),
                ("atomic_bucket.py", "build_eval_args", "function", 14, 16, "def build_eval_args(capacity: int, refill_rate: float, now_ts: float, cost: int = 1) -> list[str]:\n    return [str(capacity), str(refill_rate), f'{now_ts:.4f}', str(cost)]", "build_eval_args"),
                ("quota_guard.py", "TIER_BURST_LIMITS", "module", 3, 3, "TIER_BURST_LIMITS = {'free': 20, 'pro': 200, 'enterprise': 2000}", "TIER_BURST_LIMITS"),
                ("quota_guard.py", "compute_retry_after_ms", "function", 6, 10, "def compute_retry_after_ms(deficit: float, refill_per_sec: float) -> int:\n    if deficit <= 0 or refill_per_sec <= 0:\n        return 0\n    return int((deficit / refill_per_sec) * 1000)", "compute_retry_after_ms"),
            ]
            chunk_texts = [f"{loc} {sym}\n{body}" for loc, sym, _, _, _, body, _ in chunk_specs]
            chunk_vecs = embed_texts(chunk_texts)
            chunk_rows = []
            chunks_for_link = []
            id_by_short: dict[str, UUID] = {}
            for idx, (loc, sym, ctype, s_pos, e_pos, body, short) in enumerate(chunk_specs):
                cid = uuid4()
                id_by_short[short] = cid
                chunk_rows.append(
                    {
                        "id": cid,
                        "source_type": "github",
                        "locator": loc,
                        "title_or_symbol": sym,
                        "chunk_type": ctype,
                        "start_pos": s_pos,
                        "end_pos": e_pos,
                        "content": body,
                        "preview_image_url": None,
                        "metadata": {"language": "python", "symbol_short": short},
                        "embedding_literal": format_pgvector(chunk_vecs[idx]),
                    }
                )
                chunks_for_link.append(
                    {
                        "id": cid,
                        "source_id": source_id,
                        "source_type": "github",
                        "locator": loc,
                        "title_or_symbol": sym,
                        "content": body,
                        "embedding": chunk_vecs[idx],
                    }
                )
            await repo.save_companion_chunks(ws_id, source_id, chunk_rows)
            links = align_modality(
                source_type="github",
                video_segments=seg_records_for_link,
                visual_frames=frames_for_link,
                companion_chunks=chunks_for_link,
                min_primary_score=0.10,
            )
            color_map = {
                **spec["heatmap_color_map"],
                **build_companion_heatmap_colors(
                    "github",
                    links,
                    {c["id"]: c for c in chunks_for_link},
                ),
            }
            await repo.save_cross_modal_links(ws_id, "github", links, color_map)

            drift_rows = [
                {
                    "timestamp_sec": 195.0,
                    "source_channel": "visual_ocr",
                    "video_symbol": "try_acquire",
                    "video_file_hint": "rate_limiter.py",
                    "drift_status": "RENAMED_OR_MOVED",
                    "current_chunk_id": id_by_short["acquire_token"],
                    "commit_sha": "d4e5f6a7b8c9",
                    "commit_date": now - timedelta(days=9),
                    "explanation": "Renamed try_acquire to TokenBucketLimiter.acquire_token in rate_limiter.py.",
                },
                {
                    "timestamp_sec": 312.0,
                    "source_channel": "visual_ocr",
                    "video_symbol": "locate_shard",
                    "video_file_hint": "shard_ring.py",
                    "drift_status": "EXACT_MATCH",
                    "current_chunk_id": id_by_short["locate_shard"],
                    "commit_sha": "a1b2c3d4e5f6",
                    "commit_date": now - timedelta(days=28),
                    "explanation": "ConsistentHashRing.locate_shard matches repo HEAD signature and location.",
                },
                {
                    "timestamp_sec": 376.0,
                    "source_channel": "transcript",
                    "video_symbol": "check_quota",
                    "video_file_hint": "rate_limiter.py",
                    "drift_status": "SIGNATURE_CHANGED",
                    "current_chunk_id": id_by_short["check_quota"],
                    "commit_sha": "d4e5f6a7b8c9",
                    "commit_date": now - timedelta(days=9),
                    "explanation": "Added tier='free' and strict=True parameters to TokenBucketLimiter.check_quota.",
                },
                {
                    "timestamp_sec": 245.0,
                    "source_channel": "visual_ocr",
                    "video_symbol": "legacy_rate_helper",
                    "video_file_hint": "rate_limiter.py",
                    "drift_status": "REMOVED",
                    "current_chunk_id": None,
                    "commit_sha": "d4e5f6a7b8c9",
                    "commit_date": now - timedelta(days=9),
                    "explanation": "Removed deprecated legacy_rate_helper during consistent-hashing shard refactor.",
                },
            ]
            await repo.save_code_drift_events(ws_id, source_id, drift_rows)
            await repo.update_companion_source_status(
                source_id,
                status="READY",
                metadata={"commit_sha": "d4e5f6a", "files": list(file_texts.keys())},
            )
            companion_chunks_count = len(chunk_rows)
            cross_links_count = len(links)
            drift_events_count = len(drift_rows)

            if offline:
                # Attach full file texts onto repo instance so the code viewer displays whole files.
                existing_map = getattr(repo, "_offline_files", {})
                existing_map.update(file_texts)
                repo._offline_files = existing_map

    # 4. Waterfall Trace & Finalize READY
    for stage, label, worker, tier, s_ms, e_ms, cold_ms, cost in spec["spans"]:
        await repo.insert_trace_span(
            job_id=job_id,
            workspace_id=ws_id,
            stage=stage,
            label=label,
            worker_id=worker,
            hardware_tier=tier,
            start_offset_ms=s_ms,
            end_offset_ms=e_ms,
            cold_start_ms=cold_ms,
            status="COMPLETED",
            estimated_cost_usd=cost,
        )
    await repo.finalize_job_ready(
        job_id,
        ws_id,
        video_segments_count=len(seg_records),
        visual_frames_count=len(frame_records),
        companion_chunks_count=companion_chunks_count,
        cross_links_count=cross_links_count,
        drift_events_count=drift_events_count,
        peak_worker_count=5,
        wall_clock_ms=spec["wall_clock_ms"],
        cumulative_compute_ms=spec["cumulative_compute_ms"],
        estimated_cost_usd=spec["cost_usd"],
        completed_at=now,
    )
    return {
        "slug": slug,
        "operating_mode": spec["operating_mode"],
        "segments": len(seg_records),
        "frames": len(frame_records),
        "companion_chunks": companion_chunks_count,
        "cross_links": cross_links_count,
        "drift_events": drift_events_count,
    }


async def seed_cloud() -> None:
    settings = get_settings()
    if not settings.db_configured or not settings.storage_configured:
        raise RuntimeError("DATABASE_URL and Neon S3 credentials must be configured in .env.")
    pool = DatabasePoolManager()
    await pool.open(settings.database_url)
    repo = WorkspaceRepository(pool)
    storage = S3ObjectStorage(settings)
    embed_texts, embed_image = _build_bge_and_siglip_embedders(settings, offline=False)
    try:
        summaries = []
        for spec in _all_specs():
            res = await _seed_single_workspace(
                repo,
                settings,
                storage,
                spec,
                embed_texts=embed_texts,
                embed_image=embed_image,
                offline=False,
            )
            summaries.append(res)
        print(json.dumps({"seeded": summaries}, indent=2))
    finally:
        await pool.close()


async def verify_cloud() -> None:
    import httpx

    settings = get_settings()
    pool = DatabasePoolManager()
    await pool.open(settings.database_url)
    repo = WorkspaceRepository(pool)
    storage = S3ObjectStorage(settings)
    try:
        expected = {s["slug"] for s in _all_specs()}
        rows = await repo.list_workspaces(limit=50)
        found = {r["slug"]: r for r in rows if r["is_public_demo"]}
        missing = sorted(expected - set(found))
        if missing:
            raise RuntimeError(f"Missing public demo workspaces: {missing}")
        checked_urls = 0
        async with httpx.AsyncClient(timeout=15.0) as client:
            for slug in sorted(expected):
                frames = await repo.list_visual_frames(slug)
                if not frames:
                    raise RuntimeError(f"No visual frames found for {slug}")
                url = storage.resolve_read_url(frames[0]["frame_url"])
                resp = await client.get(url)
                if resp.status_code != 200:
                    raise RuntimeError(f"Frame URL failed ({resp.status_code}): {url}")
                checked_urls += 1
        print(f"Verified {len(expected)} public showcase workspaces and {checked_urls} live WebP URLs (HTTP 200).")
    finally:
        await pool.close()


# ---------------------------------------------------------------------------
# Offline showcase server (--serve-offline) for local browser testing
# ---------------------------------------------------------------------------


class _OfflineShowcaseEncoder:
    @property
    def is_ready(self) -> bool:
        return True

    def encode(self, query: str, *, need_bge: bool, need_siglip: bool) -> EncodedQuery:
        v = _det_unit_vec(query)
        return EncodedQuery(
            bge_vector=v if need_bge else None,
            siglip_vector=v if need_siglip else None,
            encode_bge_ms=8.2 if need_bge else 0.0,
            encode_siglip_ms=32.5 if need_siglip else 0.0,
            cache_hit=False,
        )


class _OfflineShowcaseReranker:
    def score_pairs(self, query: str, passages: Sequence[str]) -> tuple[list[float], float]:
        terms = set(re.findall(r"[a-z0-9_]{2,}", query.lower()))
        scores = [
            round(sum(1 for t in terms if t in p.lower()) / max(len(terms), 1) * 4.5, 3)
            for p in passages
        ]
        return scores, 24.1


class _OfflineShowcaseNli:
    def verify_answer(
        self,
        answer_text: str,
        *,
        evidence_by_label: Mapping[str, str],
        valid_labels: set[str],
    ) -> AnswerVerificationResult:
        _ = evidence_by_label
        if is_explicit_abstention(answer_text):
            return AnswerVerificationResult(
                abstained=True,
                faithfulness_score=1.0,
                verified_count=0,
                partial_count=0,
                unsupported_count=0,
                nli_latency_ms=18.2,
                sentences=[],
            )
        sents = split_claim_sentences(answer_text)
        items = []
        for i, s in enumerate(sents):
            v, inv, cleaned = extract_inline_citations(s, valid_labels)
            score = 0.962 if v else 0.0
            verdict: NliVerdict = classify_entailment(score)
            items.append(
                SentenceVerification(
                    sentence_index=i,
                    sentence=s,
                    cleaned_claim=cleaned,
                    citations=v,
                    invalid_citations=inv,
                    supporting_citation=v[0] if v else None,
                    entailment_score=score,
                    contradiction_score=0.012 if v else 0.15,
                    neutral_score=0.026 if v else 0.85,
                    verdict=verdict,
                )
            )
        verified = sum(1 for x in items if x.verdict == "VERIFIED")
        avg = sum(x.entailment_score for x in items) / max(len(items), 1)
        return AnswerVerificationResult(
            abstained=False,
            faithfulness_score=round(avg, 4),
            verified_count=verified,
            partial_count=0,
            unsupported_count=len(items) - verified,
            nli_latency_ms=29.4,
            sentences=items,
        )


class _OfflineShowcaseLLM:
    @property
    def is_configured(self) -> bool:
        return True

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        _ = (max_tokens, temperature)
        sys_msg = messages[0]["content"] if messages else ""
        if "Part 2: Concept Deep-Dive" in sys_msg:
            yield "Underlying intuition: dividing work into bounded atomic units prevents contention and keeps tail latency predictable."
            return
        user_msg = messages[-1]["content"] if messages else ""
        if any(w in user_msg.lower() for w in ("bgp", "kubernetes", "cooking", "weather")):
            yield "I cannot answer this from the indexed video or companion materials."
            return
        yield "Based on the indexed sources, the primary mechanism directly handles the queried behavior [video:0]."


async def serve_offline() -> None:
    import uvicorn

    from backend.main import create_app
    from backend.tests.conftest import FakeWorkspaceRepository

    class _OfflineRepo(FakeWorkspaceRepository):
        _offline_files: dict[str, str] = {}

        async def get_companion_item(
            self,
            slug: str,
            source_id: UUID,
            locator: str,
        ) -> dict[str, Any] | None:
            item = await super().get_companion_item(slug, source_id, locator)
            if item is not None and locator in self._offline_files and item["chunks"]:
                item["chunks"] = [
                    {**c, "content": self._offline_files[locator]} if i == 0 else c
                    for i, c in enumerate(item["chunks"])
                ]
            return item

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="development",
        cors_origins="http://localhost:3000,http://127.0.0.1:3000,http://localhost:3016,http://127.0.0.1:3016",
        database_url="postgresql://local:local@localhost/showcase",
        groq_api_key="gsk_showcase_local",
        pipeline_dispatch_mode="disabled",
    )
    repo = _OfflineRepo(db_healthy=True, pgvector_installed=True)
    embed_texts, embed_image = _build_bge_and_siglip_embedders(settings, offline=True)
    for spec in _all_specs():
        await _seed_single_workspace(
            repo,
            settings,
            None,
            spec,
            embed_texts=embed_texts,
            embed_image=embed_image,
            offline=True,
        )

    async def _noop_dispatch(ws_id: UUID, job_id: UUID) -> None:
        ws = await repo.get_workspace_by_id(ws_id)
        if ws is not None:
            await repo.update_job_stage(
                job_id,
                status="READY",
                progress_pct=100,
                detail="Indexed (offline preview)",
                workspace_status="READY",
            )

    app = create_app(
        settings,
        repository=repo,  # type: ignore[arg-type]
        job_dispatcher=_noop_dispatch,
        query_encoder=_OfflineShowcaseEncoder(),
        reranker=_OfflineShowcaseReranker(),
        nli_verifier=_OfflineShowcaseNli(),
        copilot_llm=_OfflineShowcaseLLM(),
    )
    print("Serving 3 offline public showcase workspaces + real Auth API at http://127.0.0.1:8000")
    config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="warning")
    await uvicorn.Server(config).serve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed or serve CrossRef's 3 public showcase workspaces.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", action="store_true", help="Seed 3 public showcase workspaces into Neon + S3.")
    group.add_argument("--verify", action="store_true", help="Verify 3 public showcase workspaces and live WebP URLs.")
    group.add_argument("--serve-offline", action="store_true", help="Serve all 3 showcase workspaces + Auth in-memory on :8000.")
    args = parser.parse_args(argv)

    if args.seed:
        asyncio.run(seed_cloud(), loop_factory=create_selector_event_loop)
    elif args.verify:
        asyncio.run(verify_cloud(), loop_factory=create_selector_event_loop)
    else:
        asyncio.run(serve_offline(), loop_factory=create_selector_event_loop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
