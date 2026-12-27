CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS workspaces (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    description TEXT,
    is_public_demo BOOLEAN NOT NULL DEFAULT FALSE,
    video_source_type TEXT NOT NULL CHECK (video_source_type IN ('youtube', 'r2_upload')),
    video_url TEXT NOT NULL,
    video_duration_sec INTEGER,
    heatmap_color_map JSONB NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'QUEUED'
        CHECK (status IN ('QUEUED', 'PROCESSING', 'READY', 'FAILED')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS companion_sources (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL CHECK (source_type IN ('pdf', 'github')),
    title TEXT NOT NULL,
    source_url TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'QUEUED'
        CHECK (status IN ('QUEUED', 'PROCESSING', 'READY', 'FAILED')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    job_kind TEXT NOT NULL DEFAULT 'FULL_WORKSPACE'
        CHECK (job_kind IN ('FULL_WORKSPACE', 'ATTACH_COMPANION')),
    status TEXT NOT NULL DEFAULT 'QUEUED'
        CHECK (status IN (
            'QUEUED', 'ACQUIRING', 'FANOUT_EXTRACT', 'EMBEDDING',
            'LINKING', 'DRIFT_ANALYSIS', 'READY', 'FAILED'
        )),
    progress_pct INTEGER NOT NULL DEFAULT 0 CHECK (progress_pct BETWEEN 0 AND 100),
    current_stage_detail TEXT,
    peak_worker_count INTEGER DEFAULT 1,
    video_segments_count INTEGER DEFAULT 0,
    visual_frames_count INTEGER DEFAULT 0,
    companion_chunks_count INTEGER DEFAULT 0,
    cross_links_count INTEGER DEFAULT 0,
    drift_events_count INTEGER DEFAULT 0,
    wall_clock_ms INTEGER,
    cumulative_compute_ms INTEGER,
    estimated_cost_usd NUMERIC(10, 6),
    error_message TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS job_trace_spans (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID NOT NULL REFERENCES ingestion_jobs(id) ON DELETE CASCADE,
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    label TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    hardware_tier TEXT NOT NULL CHECK (hardware_tier IN ('CPU', 'GPU_T4', 'GPU_L4')),
    start_offset_ms INTEGER NOT NULL,
    end_offset_ms INTEGER NOT NULL,
    cold_start_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED', 'FAILED')),
    estimated_cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS video_chapters (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    chapter_index INTEGER NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    key_concepts TEXT[] NOT NULL DEFAULT '{}',
    UNIQUE (workspace_id, chapter_index)
);

CREATE TABLE IF NOT EXISTS video_segments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    chapter_id UUID REFERENCES video_chapters(id) ON DELETE SET NULL,
    segment_index INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    text TEXT NOT NULL,
    embedding VECTOR(768) NOT NULL,
    fts TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', coalesce(text, ''))) STORED,
    UNIQUE (workspace_id, segment_index)
);

CREATE TABLE IF NOT EXISTS visual_frames (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    timestamp_sec REAL NOT NULL,
    frame_url TEXT NOT NULL,
    frame_type TEXT NOT NULL CHECK (
        frame_type IN ('code_editor', 'terminal', 'architecture_diagram', 'equation', 'slide', 'speaker')
    ),
    caption TEXT NOT NULL,
    ocr_text TEXT NOT NULL DEFAULT '',
    detected_symbols TEXT[] NOT NULL DEFAULT '{}',
    detected_files TEXT[] NOT NULL DEFAULT '{}',
    text_embedding VECTOR(768) NOT NULL,
    visual_embedding VECTOR(768),
    fts TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(caption, '') || ' ' || coalesce(ocr_text, ''))
    ) STORED
);

CREATE TABLE IF NOT EXISTS companion_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_id UUID NOT NULL REFERENCES companion_sources(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL CHECK (source_type IN ('pdf', 'github')),
    locator TEXT NOT NULL,
    title_or_symbol TEXT,
    chunk_type TEXT NOT NULL,
    start_pos INTEGER NOT NULL,
    end_pos INTEGER NOT NULL,
    content TEXT NOT NULL,
    preview_image_url TEXT,
    metadata JSONB NOT NULL DEFAULT '{}',
    embedding VECTOR(768) NOT NULL,
    fts TSVECTOR GENERATED ALWAYS AS (
        to_tsvector(
            'english',
            coalesce(locator, '') || ' ' ||
            coalesce(title_or_symbol, '') || ' ' ||
            coalesce(content, '')
        )
    ) STORED
);

CREATE TABLE IF NOT EXISTS cross_modal_links (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    video_segment_id UUID REFERENCES video_segments(id) ON DELETE CASCADE,
    visual_frame_id UUID REFERENCES visual_frames(id) ON DELETE CASCADE,
    companion_chunk_id UUID NOT NULL REFERENCES companion_chunks(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL CHECK (source_type IN ('pdf', 'github')),
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    score REAL NOT NULL,
    match_type TEXT NOT NULL CHECK (match_type IN ('semantic', 'symbol_mention', 'visual_ocr', 'heading_match', 'hybrid')),
    matched_terms TEXT[] NOT NULL DEFAULT '{}',
    is_primary_follow_along BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS code_drift_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_id UUID NOT NULL REFERENCES companion_sources(id) ON DELETE CASCADE,
    timestamp_sec REAL NOT NULL,
    source_channel TEXT NOT NULL CHECK (source_channel IN ('transcript', 'visual_ocr')),
    video_symbol TEXT NOT NULL,
    video_file_hint TEXT,
    drift_status TEXT NOT NULL CHECK (
        drift_status IN ('EXACT_MATCH', 'RENAMED_OR_MOVED', 'SIGNATURE_CHANGED', 'REMOVED')
    ),
    current_chunk_id UUID REFERENCES companion_chunks(id) ON DELETE SET NULL,
    commit_sha TEXT,
    commit_date TIMESTAMPTZ,
    explanation TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_label TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL CHECK (
        retrieval_mode IN ('vector_only', 'lexical_only', 'visual_only', 'hybrid_rrf', 'hybrid_rrf_rerank')
    ),
    dataset_size INTEGER NOT NULL,
    recall_at_5 REAL NOT NULL,
    visual_recall_at_5 REAL,
    mrr_at_10 REAL NOT NULL,
    p95_latency_ms REAL NOT NULL,
    copilot_block1_faithfulness REAL,
    avg_cost_per_hour_usd NUMERIC(10, 6),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_companion_sources_ws ON companion_sources(workspace_id);
CREATE INDEX IF NOT EXISTS idx_trace_spans_job ON job_trace_spans(job_id, start_offset_ms);
CREATE INDEX IF NOT EXISTS idx_video_chapters_ws ON video_chapters(workspace_id, start_sec);
CREATE INDEX IF NOT EXISTS idx_video_segments_ws_time ON video_segments(workspace_id, start_sec);
CREATE INDEX IF NOT EXISTS idx_video_segments_emb ON video_segments USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_video_segments_fts ON video_segments USING gin (fts);
CREATE INDEX IF NOT EXISTS idx_visual_frames_ws_time ON visual_frames(workspace_id, timestamp_sec);
CREATE INDEX IF NOT EXISTS idx_visual_frames_text_emb ON visual_frames USING hnsw (text_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_visual_frames_vis_emb ON visual_frames USING hnsw (visual_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_visual_frames_fts ON visual_frames USING gin (fts);
CREATE INDEX IF NOT EXISTS idx_companion_chunks_ws_type ON companion_chunks(workspace_id, source_type, locator);
CREATE INDEX IF NOT EXISTS idx_companion_chunks_emb ON companion_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_companion_chunks_fts ON companion_chunks USING gin (fts);
CREATE INDEX IF NOT EXISTS idx_cross_links_ws_time ON cross_modal_links(workspace_id, source_type, start_sec);
CREATE INDEX IF NOT EXISTS idx_cross_links_chunk ON cross_modal_links(companion_chunk_id);
CREATE INDEX IF NOT EXISTS idx_drift_events_ws_time ON code_drift_events(workspace_id, timestamp_sec);
