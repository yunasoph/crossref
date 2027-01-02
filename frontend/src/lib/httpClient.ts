import type {
  AskCopilotParams,
  AttachCompanionInput,
  AuthUser,
  Chapter,
  CompanionChunkSpan,
  CompanionDocument,
  CompanionKind,
  CompanionSource,
  CopilotDonePayload,
  CopilotDriftNote,
  CopilotEvidencePayload,
  CopilotSentenceAudit,
  CopilotStreamHandlers,
  CopilotVerification,
  CrossRefClient,
  DriftAlert,
  DriftKind,
  FollowAlongCue,
  FrameKind,
  GeneratedSlideSpec,
  JobEventHandlers,
  Modality,
  NewWorkspaceInput,
  OperatingMode,
  SearchHit,
  SearchOutcome,
  SearchParams,
  ServiceStatus,
  SignInInput,
  SignUpInput,
  SlideCalloutKind,
  SlideLayoutKind,
  TraceSpan,
  UploadProgressCallback,
  VisualFrame,
  Workspace,
  WorkspacePhase,
  WorkspaceScope,
  WorkspaceTimeline,
  WorkspaceTrace,
} from "./client";

const BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://localhost:8000";

const AUTH_TOKEN_KEY = "crossref_auth_token";

function readStoredToken(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage.getItem(AUTH_TOKEN_KEY);
  } catch {
    return null;
  }
}

function writeStoredToken(token: string | null): void {
  if (typeof window === "undefined") return;
  try {
    if (token) {
      window.localStorage.setItem(AUTH_TOKEN_KEY, token);
    } else {
      window.localStorage.removeItem(AUTH_TOKEN_KEY);
    }
  } catch {
    // Ignore storage quota / privacy mode failures.
  }
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = readStoredToken();
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

interface WireAuthUser {
  id: string;
  email: string;
  display_name: string;
  created_at: string;
}

function toAuthUser(wire: WireAuthUser): AuthUser {
  return {
    id: wire.id,
    email: wire.email,
    displayName: wire.display_name,
    createdAt: wire.created_at,
  };
}

interface WireHealth {
  db_connected: boolean;
  db_latency_ms?: number | null;
  storage_configured?: boolean;
  onnx_ready?: boolean;
  cold_start?: boolean;
}

interface WireJob {
  id?: string;
  progress_pct?: number;
  current_stage_detail?: string | null;
}

interface WireCompanion {
  id: string;
  source_type: string;
  title: string;
  source_url: string;
  metadata?: Record<string, unknown>;
  status: string;
}

interface WireChapter {
  id: string;
  chapter_index: number;
  title: string;
  summary: string;
  start_sec: number;
  end_sec: number;
  key_concepts?: string[];
}

interface WireFrame {
  id: string;
  timestamp_sec: number;
  frame_url: string;
  frame_type: FrameKind;
  caption: string;
  ocr_text?: string;
  detected_symbols?: string[];
  detected_files?: string[];
  visual_embedding_dim?: number | null;
}

interface WireFollowAlong {
  link_id: string;
  source_id: string;
  source_type: string;
  companion_chunk_id: string;
  locator: string;
  title_or_symbol?: string | null;
  chunk_type: string;
  start_pos: number;
  end_pos: number;
  preview_image_url?: string | null;
  start_sec: number;
  end_sec: number;
  score: number;
  match_type: string;
  matched_terms?: string[];
}

interface WireDrift {
  id: string;
  source_id: string;
  timestamp_sec: number;
  source_channel: "transcript" | "visual_ocr";
  video_symbol: string;
  video_file_hint?: string | null;
  drift_status: DriftKind;
  current_locator?: string | null;
  current_symbol?: string | null;
  current_start_pos?: number | null;
  current_end_pos?: number | null;
  commit_sha?: string | null;
  explanation: string;
}

interface WireWorkspaceSummary {
  id: string;
  slug: string;
  title: string;
  description?: string | null;
  is_public_demo?: boolean;
  owner_scope?: WorkspaceScope;
  can_delete?: boolean;
  video_source_type?: string;
  video_url?: string;
  video_duration_sec?: number | null;
  status: string;
  companion_types?: string[];
  latest_job?: WireJob | null;
}

interface WireWorkspaceDetail {
  id: string;
  slug: string;
  title: string;
  description?: string | null;
  is_public_demo?: boolean;
  owner_scope?: WorkspaceScope;
  can_delete?: boolean;
  video_source_type?: string;
  video_url?: string;
  video_duration_sec?: number | null;
  status: string;
  companions?: WireCompanion[];
  latest_job?: WireJob | null;
}

interface WireTimeline {
  workspace_slug: string;
  title: string;
  status: string;
  operating_mode: OperatingMode;
  video_source_type: string;
  video_url: string;
  video_duration_sec?: number | null;
  heatmap_color_map?: Record<string, string>;
  companions?: WireCompanion[];
  chapters?: WireChapter[];
  keyframes?: WireFrame[];
  follow_along?: WireFollowAlong[];
  drift_events?: WireDrift[];
}

interface WireCompanionItem {
  workspace_slug: string;
  source_id: string;
  source_type: string;
  title: string;
  locator: string;
  content: string;
  preview_image_url?: string | null;
  language?: string | null;
  page_number?: number | null;
  commit_sha?: string | null;
  chunks?: Array<{
    id: string;
    title_or_symbol?: string | null;
    chunk_type: string;
    start_pos: number;
    end_pos: number;
    content: string;
    preview_image_url?: string | null;
    metadata?: Record<string, unknown>;
  }>;
}

interface WireXRay {
  dense_rank?: number | null;
  lexical_rank?: number | null;
  visual_rank?: number | null;
  rrf_rank?: number | null;
  final_rank: number;
  rank_delta_from_vector?: number | null;
  dense_score?: number | null;
  lexical_score?: number | null;
  visual_score?: number | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
  matched_terms?: string[];
}

interface WireSearchResult {
  id: string;
  modality: Modality;
  score: number;
  citation_label: string;
  title?: string | null;
  snippet: string;
  start_sec?: number | null;
  end_sec?: number | null;
  linked_video_sec?: number | null;
  source_id?: string | null;
  locator?: string | null;
  start_pos?: number | null;
  end_pos?: number | null;
  frame_type?: FrameKind | null;
  frame_url?: string | null;
  preview_image_url?: string | null;
  linked_companions?: Array<{
    companion_chunk_id: string;
    source_id: string;
    source_type: string;
    locator: string;
    title_or_symbol?: string | null;
    start_pos: number;
    end_pos: number;
    score: number;
  }>;
  xray?: WireXRay | null;
}

interface WireSearchResponse {
  workspace_slug: string;
  query: string;
  mode: SearchOutcome["mode"];
  scope: SearchOutcome["scope"];
  total: number;
  results: WireSearchResult[];
  telemetry: {
    mode: SearchOutcome["mode"];
    scope: SearchOutcome["scope"];
    cache_hit: boolean;
    encode_bge_ms: number;
    encode_siglip_ms: number;
    db_parallel_fetch_ms: number;
    rrf_fusion_ms: number;
    rerank_ms: number;
    total_ms: number;
    candidate_pool_size: number;
  };
}

interface WireTraceSpan {
  id: string;
  stage: string;
  label: string;
  worker_id: string;
  hardware_tier: "CPU" | "GPU_T4" | "GPU_L4";
  start_offset_ms: number;
  end_offset_ms: number;
  duration_ms: number;
  cold_start_ms: number;
  status: "RUNNING" | "COMPLETED" | "FAILED";
  estimated_cost_usd: number;
}

interface WireTrace {
  workspace_slug: string;
  job_id: string;
  job_kind: "FULL_WORKSPACE" | "ATTACH_COMPANION";
  job_status: string;
  progress_pct: number;
  current_stage_detail?: string | null;
  wall_clock_ms?: number | null;
  cumulative_compute_ms?: number | null;
  parallel_speedup_ratio?: number;
  peak_worker_count?: number;
  estimated_cost_usd?: number;
  error_message?: string | null;
  counts?: {
    video_segments?: number;
    visual_frames?: number;
    companion_chunks?: number;
    cross_links?: number;
    drift_events?: number;
  };
  spans?: WireTraceSpan[];
}

interface WirePresignResponse {
  upload_url: string;
  public_url: string;
  required_headers: Record<string, string>;
}

function mapPhase(status: string): WorkspacePhase {
  switch (status.toUpperCase()) {
    case "PROCESSING":
    case "ACQUIRING":
    case "FANOUT_EXTRACT":
    case "EMBEDDING":
    case "LINKING":
    case "DRIFT_ANALYSIS":
      return "indexing";
    case "READY":
      return "ready";
    case "FAILED":
      return "failed";
    default:
      return "queued";
  }
}

function mapCompanionKind(kind: string): CompanionKind {
  return kind === "pdf" ? "pdf" : "code";
}

function toCompanionSource(wire: WireCompanion): CompanionSource {
  const metadata = wire.metadata ?? {};
  const isAiGenerated =
    wire.source_type === "pdf" &&
    (wire.source_url === "generated://video-slides" || metadata.origin === "ai_generated");
  const rawCount = metadata.slide_count;
  const slideCount = typeof rawCount === "number" && rawCount > 0 ? rawCount : undefined;
  return {
    id: wire.id,
    kind: mapCompanionKind(wire.source_type),
    title: wire.title,
    sourceUrl: wire.source_url,
    status: mapPhase(wire.status),
    metadata,
    isAiGenerated,
    slideCount,
  };
}

function parseGeneratedSlide(
  chunk: NonNullable<WireCompanionItem["chunks"]>[number] | undefined,
  fallbackPreviewUrl: string | undefined,
): GeneratedSlideSpec | undefined {
  if (!chunk || !chunk.metadata || chunk.metadata.origin !== "ai_generated") {
    return undefined;
  }
  const m = chunk.metadata;
  const slideNumber = Number(m.page_number ?? chunk.start_pos ?? 1) || 1;
  const totalSlides = Number(m.total_slides ?? slideNumber) || slideNumber;
  const layoutRaw = String(m.layout ?? "key_concept");
  const layout: SlideLayoutKind =
    layoutRaw === "diagram_focus" ||
    layoutRaw === "code_or_math" ||
    layoutRaw === "takeaway"
      ? layoutRaw
      : "key_concept";
  const calloutKindRaw = typeof m.callout_kind === "string" ? m.callout_kind : undefined;
  const calloutKind: SlideCalloutKind | undefined =
    calloutKindRaw === "equation" ||
    calloutKindRaw === "code" ||
    calloutKindRaw === "metric"
      ? calloutKindRaw
      : undefined;
  const bullets = Array.isArray(m.bullets)
    ? m.bullets.filter((b): b is string => typeof b === "string" && b.trim().length > 0)
    : [];
  const diagramUrl = chunk.preview_image_url ?? fallbackPreviewUrl;
  return {
    slideNumber,
    totalSlides,
    kicker: String(m.kicker ?? "KEY CONCEPT"),
    title: String(chunk.title_or_symbol ?? `Slide ${slideNumber}`),
    subtitle: String(m.subtitle ?? ""),
    layout,
    bullets,
    calloutKind,
    calloutLabel: typeof m.callout_label === "string" ? m.callout_label : undefined,
    calloutText: typeof m.callout_text === "string" ? m.callout_text : undefined,
    keyTakeaway: typeof m.key_takeaway === "string" ? m.key_takeaway : undefined,
    speakerNotes: typeof m.speaker_notes === "string" ? m.speaker_notes : undefined,
    startSec: Number(m.start_sec ?? 0) || 0,
    endSec: Number(m.end_sec ?? 0) || 0,
    diagramUrl: diagramUrl ?? undefined,
  };
}

function toChapter(wire: WireChapter): Chapter {
  return {
    id: wire.id,
    index: wire.chapter_index,
    title: wire.title,
    summary: wire.summary,
    startSec: wire.start_sec,
    endSec: wire.end_sec,
    keyConcepts: wire.key_concepts ?? [],
  };
}

function toVisualFrame(wire: WireFrame): VisualFrame {
  return {
    id: wire.id,
    timestampSec: wire.timestamp_sec,
    imageUrl: wire.frame_url,
    kind: wire.frame_type,
    caption: wire.caption,
    ocrText: wire.ocr_text ?? "",
    symbols: wire.detected_symbols ?? [],
    files: wire.detected_files ?? [],
    hasVisualVector: wire.visual_embedding_dim !== null && wire.visual_embedding_dim !== undefined,
  };
}

function toFollowAlong(wire: WireFollowAlong): FollowAlongCue {
  return {
    id: wire.link_id,
    sourceId: wire.source_id,
    kind: mapCompanionKind(wire.source_type),
    chunkId: wire.companion_chunk_id,
    locator: wire.locator,
    symbolOrTitle: wire.title_or_symbol ?? undefined,
    chunkType: wire.chunk_type,
    startPos: wire.start_pos,
    endPos: wire.end_pos,
    previewImageUrl: wire.preview_image_url ?? undefined,
    startSec: wire.start_sec,
    endSec: wire.end_sec,
    score: wire.score,
    matchType: wire.match_type,
    matchedTerms: wire.matched_terms ?? [],
  };
}

function toDriftAlert(wire: WireDrift): DriftAlert {
  return {
    id: wire.id,
    sourceId: wire.source_id,
    timestampSec: wire.timestamp_sec,
    channel: wire.source_channel,
    videoSymbol: wire.video_symbol,
    videoFileHint: wire.video_file_hint ?? undefined,
    status: wire.drift_status,
    currentLocator: wire.current_locator ?? undefined,
    currentSymbol: wire.current_symbol ?? undefined,
    currentStartPos: wire.current_start_pos ?? undefined,
    currentEndPos: wire.current_end_pos ?? undefined,
    commitSha: wire.commit_sha ?? undefined,
    explanation: wire.explanation,
  };
}

function toSearchHit(wire: WireSearchResult): SearchHit {
  return {
    id: wire.id,
    modality: wire.modality,
    score: wire.score,
    citation: wire.citation_label,
    title: wire.title ?? undefined,
    snippet: wire.snippet,
    startSec: wire.start_sec ?? undefined,
    endSec: wire.end_sec ?? undefined,
    linkedVideoSec: wire.linked_video_sec ?? undefined,
    sourceId: wire.source_id ?? undefined,
    locator: wire.locator ?? undefined,
    startPos: wire.start_pos ?? undefined,
    endPos: wire.end_pos ?? undefined,
    frameKind: wire.frame_type ?? undefined,
    frameUrl: wire.frame_url ?? undefined,
    previewImageUrl: wire.preview_image_url ?? undefined,
    linkedCompanions: (wire.linked_companions ?? []).map((lc) => ({
      chunkId: lc.companion_chunk_id,
      sourceId: lc.source_id,
      kind: mapCompanionKind(lc.source_type),
      locator: lc.locator,
      titleOrSymbol: lc.title_or_symbol ?? undefined,
      startPos: lc.start_pos,
      endPos: lc.end_pos,
      score: lc.score,
    })),
    xray: wire.xray
      ? {
          denseRank: wire.xray.dense_rank ?? undefined,
          lexicalRank: wire.xray.lexical_rank ?? undefined,
          visualRank: wire.xray.visual_rank ?? undefined,
          rrfRank: wire.xray.rrf_rank ?? undefined,
          finalRank: wire.xray.final_rank,
          rankDelta: wire.xray.rank_delta_from_vector ?? undefined,
          denseScore: wire.xray.dense_score ?? undefined,
          lexicalScore: wire.xray.lexical_score ?? undefined,
          visualScore: wire.xray.visual_score ?? undefined,
          rrfScore: wire.xray.rrf_score ?? undefined,
          rerankScore: wire.xray.rerank_score ?? undefined,
          matchedTerms: wire.xray.matched_terms ?? [],
        }
      : undefined,
  };
}

function toTraceSpan(wire: WireTraceSpan): TraceSpan {
  return {
    id: wire.id,
    stage: wire.stage,
    label: wire.label,
    workerId: wire.worker_id,
    tier: wire.hardware_tier,
    startMs: wire.start_offset_ms,
    endMs: wire.end_offset_ms,
    durationMs: wire.duration_ms,
    coldStartMs: wire.cold_start_ms,
    status: wire.status,
    costUsd: wire.estimated_cost_usd,
  };
}

function toWorkspaceFromSummary(wire: WireWorkspaceSummary): Workspace {
  const companions = (wire.companion_types ?? []).map(mapCompanionKind);
  return {
    id: wire.id,
    slug: wire.slug,
    title: wire.title,
    description: wire.description ?? undefined,
    isPublicDemo: Boolean(wire.is_public_demo),
    scope: wire.owner_scope ?? (wire.is_public_demo ? "showcase" : "community"),
    canDelete: Boolean(wire.can_delete),
    videoSourceType: wire.video_source_type === "youtube" ? "youtube" : "upload",
    videoUrl: wire.video_url ?? "",
    durationSec: wire.video_duration_sec ?? undefined,
    phase: mapPhase(wire.status),
    progressPct: wire.latest_job?.progress_pct ?? undefined,
    stageNote: wire.latest_job?.current_stage_detail ?? undefined,
    latestJobId: wire.latest_job?.id,
    companions,
  };
}

function toWorkspaceFromDetail(wire: WireWorkspaceDetail): Workspace {
  const seen = new Set<CompanionKind>();
  for (const item of wire.companions ?? []) {
    seen.add(mapCompanionKind(item.source_type));
  }
  return {
    id: wire.id,
    slug: wire.slug,
    title: wire.title,
    description: wire.description ?? undefined,
    isPublicDemo: Boolean(wire.is_public_demo),
    scope: wire.owner_scope ?? (wire.is_public_demo ? "showcase" : "community"),
    canDelete: Boolean(wire.can_delete),
    videoSourceType: wire.video_source_type === "youtube" ? "youtube" : "upload",
    videoUrl: wire.video_url ?? "",
    durationSec: wire.video_duration_sec ?? undefined,
    phase: mapPhase(wire.status),
    progressPct: wire.latest_job?.progress_pct ?? undefined,
    stageNote: wire.latest_job?.current_stage_detail ?? undefined,
    latestJobId: wire.latest_job?.id,
    companions: Array.from(seen),
  };
}

async function readErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const payload = (await res.json()) as { detail?: string };
    if (payload?.detail) return payload.detail;
  } catch {
    // Keep fallback message.
  }
  return fallback;
}

async function uploadFileWithProgress(
  file: File,
  kind: "video" | "pdf",
  onProgress?: UploadProgressCallback,
): Promise<string> {
  const contentType = file.type || (kind === "pdf" ? "application/pdf" : "video/mp4");
  onProgress?.(5, `Preparing ${kind} upload…`);

  const presignRes = await fetch(`${BASE_URL}/api/v1/uploads/presign`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      filename: file.name,
      content_type: contentType,
      upload_kind: kind,
      file_size_bytes: file.size,
    }),
    cache: "no-store",
  });

  if (!presignRes.ok) {
    throw new Error(await readErrorMessage(presignRes, "Could not prepare upload."));
  }

  const presigned = (await presignRes.json()) as WirePresignResponse;

  await new Promise<void>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", presigned.upload_url, true);
    for (const [k, v] of Object.entries(presigned.required_headers ?? {})) {
      xhr.setRequestHeader(k, v);
    }
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) {
        const pct = Math.min(99, Math.round((ev.loaded / ev.total) * 100));
        onProgress?.(pct, `Uploading ${kind} (${pct}%)…`);
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress?.(100, `Uploaded ${kind}`);
        resolve();
      } else {
        reject(new Error(`File upload failed (${xhr.status}). Please try again.`));
      }
    };
    xhr.onerror = () => reject(new Error("Network error during upload."));
    xhr.send(file);
  });

  return presigned.public_url;
}

async function consumeSseStream(
  response: Response,
  onEvent: (eventName: string, data: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const reader = response.body?.getReader();
  if (!reader) return;

  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      if (signal?.aborted) break;
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      let sepIdx = buffer.indexOf("\n\n");
      while (sepIdx !== -1) {
        const block = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        sepIdx = buffer.indexOf("\n\n");

        if (!block.trim()) continue;
        let eventName = "message";
        const dataLines: string[] = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trimStart());
          }
        }
        if (dataLines.length > 0) {
          try {
            const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
            onEvent(eventName, parsed);
          } catch {
            // Skip malformed SSE frame.
          }
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export function createHttpClient(): CrossRefClient {
  return {
    async getStatus(): Promise<ServiceStatus> {
      try {
        const res = await fetch(`${BASE_URL}/api/v1/health`, { cache: "no-store" });
        if (!res.ok) {
          return {
            connection: "offline",
            ready: false,
            onnxReady: false,
            storageReady: false,
          };
        }
        const data = (await res.json()) as WireHealth;
        if (data.db_connected) {
          return {
            connection: "online",
            ready: true,
            onnxReady: Boolean(data.onnx_ready),
            storageReady: Boolean(data.storage_configured),
            dbLatencyMs: data.db_latency_ms ?? undefined,
            coldStart: Boolean(data.cold_start),
          };
        }
        return {
          connection: "limited",
          ready: false,
          onnxReady: Boolean(data.onnx_ready),
          storageReady: Boolean(data.storage_configured),
          coldStart: Boolean(data.cold_start),
        };
      } catch {
        return {
          connection: "offline",
          ready: false,
          onnxReady: false,
          storageReady: false,
        };
      }
    },

    async getSession(): Promise<AuthUser | null> {
      const token = readStoredToken();
      if (!token) return null;
      try {
        const res = await fetch(`${BASE_URL}/api/v1/auth/me`, {
          headers: authHeaders(),
          cache: "no-store",
        });
        if (!res.ok) return null;
        const data = (await res.json()) as { authenticated?: boolean; user?: WireAuthUser | null };
        if (!data.authenticated || !data.user) {
          writeStoredToken(null);
          return null;
        }
        return toAuthUser(data.user);
      } catch {
        return null;
      }
    },

    async signUp(input: SignUpInput): Promise<AuthUser> {
      const res = await fetch(`${BASE_URL}/api/v1/auth/signup`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: input.email.trim(),
          display_name: input.displayName.trim(),
          password: input.password,
        }),
        cache: "no-store",
      });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Could not create account."));
      }
      const data = (await res.json()) as { token: string; user: WireAuthUser };
      writeStoredToken(data.token);
      return toAuthUser(data.user);
    },

    async signIn(input: SignInInput): Promise<AuthUser> {
      const res = await fetch(`${BASE_URL}/api/v1/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: input.email.trim(),
          password: input.password,
        }),
        cache: "no-store",
      });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Invalid email or password."));
      }
      const data = (await res.json()) as { token: string; user: WireAuthUser };
      writeStoredToken(data.token);
      return toAuthUser(data.user);
    },

    async signOut(): Promise<void> {
      const token = readStoredToken();
      writeStoredToken(null);
      if (!token) return;
      try {
        await fetch(`${BASE_URL}/api/v1/auth/logout`, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
          cache: "no-store",
        });
      } catch {
        // Local session cleared regardless of network failure.
      }
    },

    async listWorkspaces(): Promise<Workspace[]> {
      const res = await fetch(`${BASE_URL}/api/v1/workspaces`, {
        headers: authHeaders(),
        cache: "no-store",
      });
      if (res.status === 503) return [];
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load workspaces."));
      }
      const data = (await res.json()) as { workspaces?: WireWorkspaceSummary[] };
      return (data.workspaces ?? []).map(toWorkspaceFromSummary);
    },

    async getWorkspace(slug: string): Promise<Workspace | null> {
      const res = await fetch(`${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}`, {
        headers: authHeaders(),
        cache: "no-store",
      });
      if (res.status === 404) return null;
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load workspace."));
      }
      const data = (await res.json()) as WireWorkspaceDetail;
      return toWorkspaceFromDetail(data);
    },

    async deleteWorkspace(slug: string): Promise<void> {
      const res = await fetch(`${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}`, {
        method: "DELETE",
        headers: authHeaders(),
        cache: "no-store",
      });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Could not delete workspace."));
      }
    },

    async createWorkspace(
      input: NewWorkspaceInput,
      onUploadProgress?: UploadProgressCallback,
    ): Promise<{ workspace: Workspace; jobId: string }> {
      let videoUrl = input.videoUrl?.trim() || "";
      let videoSourceType: "youtube" | "r2_upload" | undefined;

      if (input.videoFile) {
        videoUrl = await uploadFileWithProgress(input.videoFile, "video", onUploadProgress);
        videoSourceType = "r2_upload";
      }

      if (!videoUrl) {
        throw new Error("Add a video link or choose a video file.");
      }

      let pdfUrl = input.pdfUrl?.trim() || undefined;
      if (input.pdfFile) {
        pdfUrl = await uploadFileWithProgress(input.pdfFile, "pdf", onUploadProgress);
      }

      const res = await fetch(`${BASE_URL}/api/v1/workspaces`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          title: input.title?.trim() || undefined,
          video_source_type: videoSourceType,
          video_url: videoUrl,
          pdf_url: pdfUrl,
          repo_url: input.repoUrl?.trim() || undefined,
        }),
        cache: "no-store",
      });

      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Could not create workspace."));
      }

      const created = (await res.json()) as {
        job_id: string;
        workspace: WireWorkspaceDetail;
      };
      return {
        workspace: toWorkspaceFromDetail(created.workspace),
        jobId: created.job_id,
      };
    },

    async attachCompanion(
      slug: string,
      input: AttachCompanionInput,
      onUploadProgress?: UploadProgressCallback,
    ): Promise<{ companion: CompanionSource; jobId: string }> {
      let sourceUrl = input.url?.trim() || "";
      if (input.kind === "pdf" && input.file) {
        sourceUrl = await uploadFileWithProgress(input.file, "pdf", onUploadProgress);
      }
      if (!sourceUrl) {
        throw new Error(
          input.kind === "pdf" ? "Provide a PDF link or file." : "Provide a GitHub repository URL.",
        );
      }

      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/companions`,
        {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({
            source_type: input.kind === "pdf" ? "pdf" : "github",
            source_url: sourceUrl,
            title: input.title?.trim() || undefined,
          }),
          cache: "no-store",
        },
      );

      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Could not attach companion source."));
      }

      const payload = (await res.json()) as { job_id: string; companion: WireCompanion };
      return {
        companion: toCompanionSource(payload.companion),
        jobId: payload.job_id,
      };
    },

    async generateSlides(
      slug: string,
      options?: { regenerate?: boolean },
    ): Promise<{
      companion: CompanionSource;
      slideCount: number;
      alreadyExisted: boolean;
      generatedMs: number;
    }> {
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/slides/generate`,
        {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({ regenerate: Boolean(options?.regenerate) }),
          cache: "no-store",
        },
      );
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Could not generate slides from video."));
      }
      const data = (await res.json()) as {
        companion: WireCompanion;
        slide_count: number;
        already_existed?: boolean;
        generated_ms?: number;
      };
      return {
        companion: toCompanionSource(data.companion),
        slideCount: Number(data.slide_count ?? 0),
        alreadyExisted: Boolean(data.already_existed),
        generatedMs: Number(data.generated_ms ?? 0),
      };
    },

    async deleteGeneratedSlides(slug: string): Promise<void> {
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/slides/generated`,
        {
          method: "DELETE",
          headers: authHeaders(),
          cache: "no-store",
        },
      );
      if (!res.ok && res.status !== 204) {
        throw new Error(await readErrorMessage(res, "Could not remove generated slides."));
      }
    },

    async getTimeline(slug: string): Promise<WorkspaceTimeline | null> {
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/timeline`,
        { headers: authHeaders(), cache: "no-store" },
      );
      if (res.status === 404) return null;
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load timeline."));
      }
      const wire = (await res.json()) as WireTimeline;
      const chapters = (wire.chapters ?? []).map(toChapter);
      const maxChapterEnd = chapters.reduce((acc, c) => Math.max(acc, c.endSec), 0);
      const durationSec = Math.max(wire.video_duration_sec ?? 0, maxChapterEnd, 1);

      return {
        slug: wire.workspace_slug,
        title: wire.title,
        phase: mapPhase(wire.status),
        operatingMode: wire.operating_mode,
        videoSourceType: wire.video_source_type === "youtube" ? "youtube" : "upload",
        videoUrl: wire.video_url,
        durationSec,
        heatmapColors: wire.heatmap_color_map ?? {},
        companions: (wire.companions ?? []).map(toCompanionSource),
        chapters,
        keyframes: (wire.keyframes ?? []).map(toVisualFrame),
        followAlong: (wire.follow_along ?? []).map(toFollowAlong),
        driftAlerts: (wire.drift_events ?? []).map(toDriftAlert),
      };
    },

    async listFrames(slug: string, kind?: FrameKind): Promise<VisualFrame[]> {
      const qs = kind ? `?frame_type=${encodeURIComponent(kind)}` : "";
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/frames${qs}`,
        { headers: authHeaders(), cache: "no-store" },
      );
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load keyframes."));
      }
      const data = (await res.json()) as { frames?: WireFrame[] };
      return (data.frames ?? []).map(toVisualFrame);
    },

    async listDrift(slug: string): Promise<DriftAlert[]> {
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/drift`,
        { headers: authHeaders(), cache: "no-store" },
      );
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load code drift."));
      }
      const data = (await res.json()) as { events?: WireDrift[] };
      return (data.events ?? []).map(toDriftAlert);
    },

    async getCompanionDocument(
      slug: string,
      sourceId: string,
      locator: string,
    ): Promise<CompanionDocument | null> {
      const url =
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}` +
        `/companions/${encodeURIComponent(sourceId)}/item?locator=${encodeURIComponent(locator)}`;
      const res = await fetch(url, { headers: authHeaders(), cache: "no-store" });
      if (res.status === 404) return null;
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load companion document."));
      }
      const wire = (await res.json()) as WireCompanionItem;
      const chunks: CompanionChunkSpan[] = (wire.chunks ?? []).map((c) => ({
        id: c.id,
        titleOrSymbol: c.title_or_symbol ?? undefined,
        chunkType: c.chunk_type,
        startPos: c.start_pos,
        endPos: c.end_pos,
        content: c.content,
        previewImageUrl: c.preview_image_url ?? undefined,
      }));
      const generatedSlide = parseGeneratedSlide(
        wire.chunks?.[0],
        wire.preview_image_url ?? undefined,
      );
      return {
        slug: wire.workspace_slug,
        sourceId: wire.source_id,
        kind: mapCompanionKind(wire.source_type),
        title: wire.title,
        locator: wire.locator,
        content: wire.content,
        previewImageUrl: wire.preview_image_url ?? undefined,
        language: wire.language ?? undefined,
        pageNumber: wire.page_number ?? undefined,
        commitSha: wire.commit_sha ?? undefined,
        chunks,
        generatedSlide,
      };
    },

    async getTrace(slug: string, jobId?: string): Promise<WorkspaceTrace | null> {
      const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : "";
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/trace${qs}`,
        { headers: authHeaders(), cache: "no-store" },
      );
      if (res.status === 404) return null;
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load ingestion trace."));
      }
      const wire = (await res.json()) as WireTrace;
      return {
        slug: wire.workspace_slug,
        jobId: wire.job_id,
        jobKind: wire.job_kind,
        jobStatus: wire.job_status,
        progressPct: wire.progress_pct,
        stageDetail: wire.current_stage_detail ?? undefined,
        wallClockMs: wire.wall_clock_ms ?? 0,
        cumulativeComputeMs: wire.cumulative_compute_ms ?? 0,
        speedupRatio: wire.parallel_speedup_ratio ?? 1,
        peakWorkers: wire.peak_worker_count ?? 1,
        costUsd: wire.estimated_cost_usd ?? 0,
        errorMessage: wire.error_message ?? undefined,
        counts: {
          segments: wire.counts?.video_segments ?? 0,
          frames: wire.counts?.visual_frames ?? 0,
          companionChunks: wire.counts?.companion_chunks ?? 0,
          crossLinks: wire.counts?.cross_links ?? 0,
          driftEvents: wire.counts?.drift_events ?? 0,
        },
        spans: (wire.spans ?? []).map(toTraceSpan),
      };
    },

    async subscribeToJob(
      jobId: string,
      handlers: JobEventHandlers,
      signal?: AbortSignal,
    ): Promise<void> {
      try {
        const res = await fetch(
          `${BASE_URL}/api/v1/jobs/${encodeURIComponent(jobId)}/events`,
          {
            headers: { Accept: "text/event-stream" },
            signal,
            cache: "no-store",
          },
        );
        if (!res.ok) {
          throw new Error(await readErrorMessage(res, "Unable to stream job status."));
        }
        await consumeSseStream(
          res,
          (name, data) => {
            if (name === "progress") {
              handlers.onProgress?.({
                jobId: String(data.job_id ?? jobId),
                status: String(data.status ?? "QUEUED"),
                progressPct: Number(data.progress_pct ?? 0),
                stageDetail: data.current_stage_detail
                  ? String(data.current_stage_detail)
                  : undefined,
                peakWorkers: data.peak_worker_count ? Number(data.peak_worker_count) : undefined,
              });
            } else if (name === "span") {
              handlers.onSpan?.({
                id: String(data.id ?? ""),
                stage: String(data.stage ?? ""),
                label: String(data.label ?? ""),
                workerId: String(data.worker_id ?? ""),
                tier: (data.hardware_tier as TraceSpan["tier"]) ?? "CPU",
                startMs: Number(data.start_offset_ms ?? 0),
                endMs: Number(data.end_offset_ms ?? 0),
                durationMs: Number(data.duration_ms ?? 0),
                coldStartMs: Number(data.cold_start_ms ?? 0),
                status: (data.status as TraceSpan["status"]) ?? "COMPLETED",
                costUsd: Number(data.estimated_cost_usd ?? 0),
              });
            } else if (name === "complete") {
              handlers.onComplete?.({
                jobId: String(data.job_id ?? jobId),
                status: String(data.status ?? "READY"),
                progressPct: Number(data.progress_pct ?? 100),
              });
            } else if (name === "failed") {
              handlers.onFailed?.({
                jobId: String(data.job_id ?? jobId),
                status: String(data.status ?? "FAILED"),
                progressPct: Number(data.progress_pct ?? 0),
                errorMessage: data.error_message ? String(data.error_message) : undefined,
              });
            }
          },
          signal,
        );
      } catch (err) {
        if (signal?.aborted) return;
        handlers.onError?.(err instanceof Error ? err : new Error("Job stream failed."));
      }
    },

    async search(
      slug: string,
      params: SearchParams,
      signal?: AbortSignal,
    ): Promise<SearchOutcome> {
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/search`,
        {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({
            query: params.query,
            mode: params.mode,
            scope: params.scope,
            top_k: params.topK ?? 10,
            include_xray: params.includeXRay ?? true,
          }),
          signal,
          cache: "no-store",
        },
      );
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Search failed."));
      }
      const wire = (await res.json()) as WireSearchResponse;
      return {
        query: wire.query,
        mode: wire.mode,
        scope: wire.scope,
        total: wire.total,
        hits: (wire.results ?? []).map(toSearchHit),
        telemetry: {
          mode: wire.telemetry.mode,
          scope: wire.telemetry.scope,
          cacheHit: wire.telemetry.cache_hit,
          encodeBgeMs: wire.telemetry.encode_bge_ms,
          encodeSiglipMs: wire.telemetry.encode_siglip_ms,
          dbFetchMs: wire.telemetry.db_parallel_fetch_ms,
          rrfMs: wire.telemetry.rrf_fusion_ms,
          rerankMs: wire.telemetry.rerank_ms,
          totalMs: wire.telemetry.total_ms,
          candidatePoolSize: wire.telemetry.candidate_pool_size,
        },
      };
    },

    async askCopilot(
      slug: string,
      params: AskCopilotParams,
      handlers: CopilotStreamHandlers,
      signal?: AbortSignal,
    ): Promise<void> {
      const res = await fetch(
        `${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}/ask`,
        {
          method: "POST",
          headers: authHeaders({
            "Content-Type": "application/json",
            Accept: "text/event-stream",
          }),
          body: JSON.stringify({
            question: params.question,
            mode: params.mode ?? "hybrid_rrf_rerank",
            scope: params.scope ?? "all",
            top_k: params.topK ?? 6,
            include_deep_dive: params.includeDeepDive ?? true,
            current_video_sec: params.currentVideoSec,
          }),
          signal,
          cache: "no-store",
        },
      );

      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Copilot request failed."));
      }

      await consumeSseStream(
        res,
        (name, data) => {
          if (name === "evidence") {
            const rawCards = (data.cards as WireSearchResult[] | undefined) ?? [];
            const rawDrift = (data.drift_notes as Array<Record<string, unknown>> | undefined) ?? [];
            const driftNotes: CopilotDriftNote[] = rawDrift.map((d) => ({
              videoSymbol: String(d.video_symbol ?? ""),
              status: (d.drift_status as DriftKind) ?? "EXACT_MATCH",
              timestampSec: Number(d.timestamp_sec ?? 0),
              videoFileHint: d.video_file_hint ? String(d.video_file_hint) : undefined,
              currentLocator: d.current_locator ? String(d.current_locator) : undefined,
              currentSymbol: d.current_symbol ? String(d.current_symbol) : undefined,
              explanation: String(d.explanation ?? ""),
            }));
            const payload: CopilotEvidencePayload = {
              question: String(data.question ?? params.question),
              retrievalMs: Number(data.retrieval_ms ?? 0),
              cards: rawCards.map(toSearchHit),
              driftNotes,
            };
            handlers.onEvidence?.(payload);
          } else if (name === "source_token") {
            const tok = data.token;
            if (typeof tok === "string") handlers.onSourceToken?.(tok);
          } else if (name === "verification") {
            const rawSentences =
              (data.sentences as Array<Record<string, unknown>> | undefined) ?? [];
            const sentences: CopilotSentenceAudit[] = rawSentences.map((s) => ({
              index: Number(s.sentence_index ?? 0),
              sentence: String(s.sentence ?? ""),
              cleanedClaim: String(s.cleaned_claim ?? ""),
              citations: Array.isArray(s.citations) ? s.citations.map(String) : [],
              invalidCitations: Array.isArray(s.invalid_citations)
                ? s.invalid_citations.map(String)
                : [],
              supportingCitation: s.supporting_citation
                ? String(s.supporting_citation)
                : undefined,
              entailmentScore: Number(s.entailment_score ?? 0),
              contradictionScore: Number(s.contradiction_score ?? 0),
              neutralScore: Number(s.neutral_score ?? 0),
              verdict: (s.verdict as CopilotSentenceAudit["verdict"]) ?? "UNSUPPORTED",
            }));
            const payload: CopilotVerification = {
              abstained: Boolean(data.abstained),
              faithfulnessScore: Number(data.faithfulness_score ?? 0),
              verifiedCount: Number(data.verified_count ?? 0),
              partialCount: Number(data.partial_count ?? 0),
              unsupportedCount: Number(data.unsupported_count ?? 0),
              latencyMs: Number(data.nli_latency_ms ?? 0),
              sentences,
            };
            handlers.onVerification?.(payload);
          } else if (name === "deep_dive_start") {
            handlers.onDeepDiveStart?.(
              String(data.title ?? "Concept Deep-Dive — General Context"),
            );
          } else if (name === "deep_dive_token") {
            const tok = data.token;
            if (typeof tok === "string") handlers.onDeepDiveToken?.(tok);
          } else if (name === "done") {
            const payload: CopilotDonePayload = {
              retrievalMs: Number(data.retrieval_ms ?? 0),
              part1Ms: Number(data.part1_ms ?? 0),
              nliMs: Number(data.nli_ms ?? 0),
              part2Ms: Number(data.part2_ms ?? 0),
              totalMs: Number(data.total_ms ?? 0),
              abstained: Boolean(data.abstained),
              faithfulnessScore: Number(data.faithfulness_score ?? 0),
            };
            handlers.onDone?.(payload);
          }
        },
        signal,
      );
    },
  };
}
