export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://localhost:8000";

export interface HealthResponse {
  status: "ok" | "degraded";
  db_connected: boolean;
  db_status: "connected" | "unconfigured" | "error";
  pgvector_installed: boolean;
  db_latency_ms: number | null;
  r2_configured: boolean;
  onnx_ready: boolean;
  cold_start: boolean;
  version: string;
  timestamp: string;
}

export interface IngestionJobSummary {
  id: string;
  job_kind: "FULL_WORKSPACE" | "ATTACH_COMPANION";
  status:
    | "QUEUED"
    | "ACQUIRING"
    | "FANOUT_EXTRACT"
    | "EMBEDDING"
    | "LINKING"
    | "DRIFT_ANALYSIS"
    | "READY"
    | "FAILED";
  progress_pct: number;
  current_stage_detail: string | null;
  created_at: string;
}

export interface WorkspaceSummary {
  id: string;
  slug: string;
  title: string;
  description: string | null;
  is_public_demo: boolean;
  video_source_type: "youtube" | "r2_upload";
  video_url: string;
  video_duration_sec: number | null;
  status: "QUEUED" | "PROCESSING" | "READY" | "FAILED";
  companion_types: Array<"pdf" | "github">;
  latest_job: IngestionJobSummary | null;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceListResponse {
  workspaces: WorkspaceSummary[];
  total: number;
}

export interface CompanionSource {
  id: string;
  source_type: "pdf" | "github";
  title: string;
  source_url: string;
  metadata: Record<string, unknown>;
  status: "QUEUED" | "PROCESSING" | "READY" | "FAILED";
  created_at: string;
}

export interface VideoChapter {
  id: string;
  chapter_index: number;
  title: string;
  summary: string;
  start_sec: number;
  end_sec: number;
  key_concepts: string[];
}

export interface WorkspaceDetail {
  id: string;
  slug: string;
  title: string;
  description: string | null;
  is_public_demo: boolean;
  video_source_type: "youtube" | "r2_upload";
  video_url: string;
  video_duration_sec: number | null;
  heatmap_color_map: Record<string, unknown>;
  status: "QUEUED" | "PROCESSING" | "READY" | "FAILED";
  companions: CompanionSource[];
  chapters: VideoChapter[];
  latest_job: IngestionJobSummary | null;
  created_at: string;
  updated_at: string;
}

export interface PresignUploadRequest {
  filename: string;
  content_type: string;
  upload_kind?: "video" | "pdf";
  file_size_bytes?: number;
}

export interface PresignUploadResponse {
  upload_url: string;
  object_key: string;
  public_url: string;
  upload_kind: "video" | "pdf";
  content_type: string;
  max_bytes: number;
  expires_in_sec: number;
  required_headers: Record<string, string>;
}

export interface CreateWorkspaceRequest {
  title?: string;
  description?: string;
  slug?: string;
  video_source_type?: "youtube" | "r2_upload";
  video_url: string;
  pdf_url?: string;
  repo_url?: string;
}

export interface CreateWorkspaceResponse {
  job_id: string;
  workspace: WorkspaceDetail;
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload?.detail) detail = payload.detail;
    } catch {
      // Keep generic HTTP error detail.
    }
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>("/api/v1/health");
}

export function fetchWorkspaces(): Promise<WorkspaceListResponse> {
  return apiRequest<WorkspaceListResponse>("/api/v1/workspaces");
}

export function fetchWorkspace(slug: string): Promise<WorkspaceDetail> {
  return apiRequest<WorkspaceDetail>(`/api/v1/workspaces/${encodeURIComponent(slug)}`);
}

export function presignUpload(body: PresignUploadRequest): Promise<PresignUploadResponse> {
  return apiRequest<PresignUploadResponse>("/api/v1/uploads/presign", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function createWorkspace(body: CreateWorkspaceRequest): Promise<CreateWorkspaceResponse> {
  return apiRequest<CreateWorkspaceResponse>("/api/v1/workspaces", {
    method: "POST",
    body: JSON.stringify(body),
  });
}
