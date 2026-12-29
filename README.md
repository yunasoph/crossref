# CrossRef — Serverless Video-First Multi-Modal Intelligence Studio

CrossRef indexes **spoken audio** and **on-screen visuals** (slides, whiteboard diagrams, equations, terminals, IDEs) across technical videos, and dynamically unlocks deeper synchronization whenever optional **PDF slides/papers** or a **GitHub repository** are attached—including **Code Drift Detection** showing when a symbol mentioned in a talk was renamed, changed, or deleted in `HEAD`.

## Demo Video

> **45-second silent demo video:** _[Upload & link demo video here once deployed]_

---

## Architecture

```mermaid
flowchart LR
  UI["Next.js 15 Studio UI (Vercel)"] -->|REST + SSE| API["FastAPI Gateway (Modal CPU · ap-southeast)"]
  API -->|"ONNX BGE + SigLIP + MiniLM + DeBERTa"| API
  API --> DB["Neon PostgreSQL 16 + pgvector (HNSW + GIN)"]
  API --> S3["Neon Object Storage (S3 WebP/Media)"]
  API -->|"SSE Part 1 + Part 2"| LLM["Groq (qwen/qwen3.8-27b)"]
  API -.->|".spawn()"| ORCH["Modal Orchestrator (ffmpeg + Tree-sitter + PyMuPDF)"]
  ORCH -.->|".map() T4"| WH["faster-whisper + BGE-base"]
  ORCH -.->|".map() L4"| VL["Qwen2.5-VL-7B + SigLIP-384"]
  WH --> DB
  VL --> DB
  VL --> S3
```

---

## Operating Modes & Access Model

| Mode | Public Showcase Example | Capabilities |
| --- | --- | --- |
| **Video Only** | `raft-consensus-talk` | Audio + Visual (SigLIP/VLM OCR) search, Auto-Chapters, Visual Storyboard, Retrieval X-Ray, GPU Waterfall, Two-Part AI Tutor |
| **Video + PDF** | `flash-attention-io-paper` | Adds Live PDF Page Follow-Along, PDF-section timeline heatmap, WebP page previews, and `[pdf:pN]` citations |
| **Video + GitHub Repo** | `distributed-token-bucket-repo` | Adds Live AST Code Follow-Along, file timeline heatmap, and Code Drift alerts (`EXACT_MATCH`, `RENAMED_OR_MOVED`, `SIGNATURE_CHANGED`, `REMOVED`) |
| **Attach Later** | Any existing workspace | Attach a PDF or GitHub repo without re-transcribing audio or re-running VLM extraction |

- **Zero-Login Public Showcases:** Anyone can immediately scrub, search, inspect Retrieval X-Ray, replay the GPU Fan-Out Waterfall, and ask the AI Tutor on public showcase workspaces with no account required.
- **Optional Accounts (`Sign in` / `Create account`):** Signing up stores custom workspaces privately under `My Workspaces`, enables workspace deletion, and unlocks **3× daily quota** (`9` custom ingestions/day, `60` AI Tutor asks/day). Guests keep `3` custom ingestions/IP/day and `20` AI Tutor asks/IP/day.

---

## Key Design Decisions & Trade-offs

1. **Dual 768-dim Vector Spaces (`BGE-base` + `SigLIP-384`):** Transcripts, VLM captions/OCR, PDF chunks, and Tree-sitter AST chunks share the `BAAI/bge-base-en-v1.5` space, while non-speaker keyframes also store a raw `google/siglip-base-patch16-384` visual embedding so diagrams never read aloud are still retrievable.
2. **CPU-First Query Path & Zero Idle Cost:** Heavy GPU models (`faster-whisper`, `Qwen2.5-VL-7B`) run only during asynchronous Modal ingestion (`min_containers=0`). Live search, cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), and real-time sentence-level NLI verification (`nli-deberta-v3-small`) run quantized ONNX models on the warm CPU FastAPI container (`scaledown_window=60`).
3. **Co-Located Region & Single-RTT Pool:** The Modal FastAPI gateway is pinned to `ap-southeast` alongside the `ap-southeast-1` Neon database, and `psycopg3` pools run with `autocommit=True` and a 25s idle check to eliminate redundant per-checkout `SELECT 1` / `ROLLBACK` round-trips.
4. **Two-Part Citation-Locked Copilot:** Part 1 strictly cites retrieved evidence (`[video:sec]`, `[frame:id]`, `[pdf:pN]`, `[code:path:lines]`) and is scored sentence-by-sentence by DeBERTa NLI (`VERIFIED > 0.70`, `PARTIAL 0.40–0.70`, `UNSUPPORTED < 0.40`). Part 2 (*Concept Deep-Dive — General Context*) streams in a visually distinct card so broader intuition never pollutes Part 1's faithfulness score.
5. **Transport-Agnostic Frontend Client:** React components consume only domain types through `frontend/src/lib/client.ts`; HTTP wire schemas, bearer token headers, XHR upload progress, and SSE framing stay encapsulated inside `frontend/src/lib/httpClient.ts`.
6. **Neon Object Storage (5 GB Free Cardless S3):** Uses path-style SigV4 via `boto3` (`backend/storage/s3.py`) for WebP keyframes, PDF page previews, and staged uploads while staying strictly within the free tier.

---

## Live Deployment

- **Backend API (Modal CPU · `ap-southeast`):** `https://ridaskadri--crossref-fastapi-app.us-east.modal.run` (`db_latency_ms: 3.22 ms` warm, co-located with Neon `ap-southeast-1`)
- **Database & Vector Store:** Neon PostgreSQL 16 + `pgvector` (`13` tables, `18` indexes incl. `4` HNSW + `3` GIN)
- **Object Storage:** Neon Object Storage (`crossref-media`, S3-compatible path-style SigV4)
- **Frontend (Next.js 15):** Ready to deploy via `npx vercel --prod --cwd frontend` (set `NEXT_PUBLIC_API_BASE_URL=https://ridaskadri--crossref-fastapi-app.us-east.modal.run`)

---

## Benchmarks & SLOs

All metrics below were measured **live against the deployed Modal `ap-southeast` gateway + Singapore Neon DB** (persisted in `eval_runs` under `run_label = "phase8-prod-v1"`, queryable at `GET /api/v1/evals/latest`):

### 60-Query 5-Mode Retrieval Ablation (`evals/run_eval.py --persist`)

| Retrieval Mode | Recall@5 | Visual Recall@5 | MRR@10 | Warm p95 Latency |
| --- | --- | --- | --- | --- |
| `vector_only` (BGE-base HNSW) | 98.3% | 100.0% | 0.953 | 51.2 ms |
| `lexical_only` (Postgres GIN FTS) | 100.0% | 100.0% | 0.938 | 12.5 ms |
| `visual_only` (SigLIP-384 HNSW) | 80.0% | 100.0% | 0.672 | 57.5 ms |
| `hybrid_rrf` (Weighted RRF, k=60) | 88.3% | 100.0% | 0.801 | 16.4 ms |
| **`hybrid_rrf_rerank`** (+ ONNX MiniLM) | **100.0%** | **100.0%** | **0.992** | **159.2 ms** (< 220 ms SLO) |

### Two-Part Copilot NLI Verification & Guardrails (`evals/run_copilot_eval.py`)

| Metric | Measured Result | Notes |
| --- | --- | --- |
| Off-Topic Trap Abstention Rate | **5 / 5 (100%)** | Zero hallucinated citations across BGP, sourdough, K8s HPA, FIFA, TLS 1.3 traps |
| Grounded Part-1 NLI Mean Score (`25` prompts) | **80.5%** (up from ~69% pre-tuning) | Strict real-time ONNX `nli-deberta-v3-small` over live Groq `qwen/qwen3.8-27b` prose; adding workspace title + anaphoric context jumped `c-01` (`0.45 -> 0.96`), `c-04` (`0.62 -> 0.95`), `c-05` (`0.39 -> 0.81`) |
| Single-User Warm Search p95 | **159.2 ms** | Under 220 ms SLO (`db_latency_ms: 3.22 ms` warm) |
| 50-VU Burst Saturation (`evals/run_load_bench.py`) | `250/250` OK (`0` err, `120.5 ms` p50) pre-autoscale; cold-start burst `p95` degrades while new ONNX containers load | `min_containers=0` trades zero idle cost for cold-start queuing under sudden 50-VU bursts |
| Parallel GPU Fan-Out Speedup Ratio | **10.83× – 11.23×** | Across the 3 showcase traces (`$0.0142 – $0.0164` estimated compute) |
| Idle Infrastructure Cost | **$0.00 / mo** | Modal `min_containers=0` + Neon Free + Vercel Hobby |

---

## Local Development (Windows PowerShell)

```powershell
# 1. Configure environment
Copy-Item .env.example .env

# 2. Apply & verify Neon schema (13 tables, 18 indexes)
.venv\Scripts\python.exe -m backend.db.migrate

# 3. Start FastAPI backend (selector event loop for psycopg3 on Windows)
.venv\Scripts\python.exe -m backend.run_dev

# 4. Start Next.js Studio UI (separate terminal)
npm --prefix frontend run dev
```

For offline local testing with all 3 showcase workspaces and real Auth API in-memory:
```powershell
.venv\Scripts\python.exe -m backend.scripts.seed_public_demos --serve-offline
```

## Production Deployment

```powershell
# Seed the 3 public showcase workspaces into Neon + Neon Object Storage
.venv\Scripts\python.exe -m backend.scripts.seed_public_demos --seed
.venv\Scripts\python.exe -m backend.scripts.seed_public_demos --verify

# Deploy FastAPI gateway (ap-southeast) + GPU workers to Modal
.venv\Scripts\python.exe -m modal deploy backend/modal_app.py

# Run live 60-query ablation, 30-prompt Copilot eval, and 50-VU load benchmark
.venv\Scripts\python.exe evals/run_eval.py --base-url https://<modal-url> --persist
.venv\Scripts\python.exe evals/run_copilot_eval.py --base-url https://<modal-url> --run-label <label> --persist
.venv\Scripts\python.exe evals/run_load_bench.py --base-url https://<modal-url> --vus 50 --requests 250

# Deploy frontend/ to Vercel (set NEXT_PUBLIC_API_BASE_URL=https://<modal-url>)
npx vercel --prod --cwd frontend
```
