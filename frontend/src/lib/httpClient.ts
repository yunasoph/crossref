import type {
  CompanionKind,
  CrossRefClient,
  NewWorkspaceInput,
  ServiceStatus,
  Workspace,
  WorkspacePhase,
} from "./client";

const BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://localhost:8000";

interface WireHealth {
  db_connected: boolean;
}

interface WireJob {
  progress_pct?: number;
  current_stage_detail?: string | null;
}

interface WireWorkspaceSummary {
  id: string;
  slug: string;
  title: string;
  description?: string | null;
  status: string;
  companion_types?: string[];
  latest_job?: WireJob | null;
}

interface WireWorkspaceDetail {
  id: string;
  slug: string;
  title: string;
  description?: string | null;
  status: string;
  companions?: Array<{ source_type: string }>;
  latest_job?: WireJob | null;
}

interface WirePresignResponse {
  upload_url: string;
  public_url: string;
  required_headers: Record<string, string>;
}

function mapPhase(status: string): WorkspacePhase {
  switch (status.toUpperCase()) {
    case "PROCESSING":
      return "indexing";
    case "READY":
      return "ready";
    case "FAILED":
      return "failed";
    default:
      return "queued";
  }
}

function mapCompanion(kind: string): CompanionKind | null {
  if (kind === "pdf") return "pdf";
  if (kind === "github" || kind === "code") return "code";
  return null;
}

function toWorkspaceFromSummary(wire: WireWorkspaceSummary): Workspace {
  const companions = (wire.companion_types ?? [])
    .map(mapCompanion)
    .filter((item): item is CompanionKind => item !== null);

  return {
    id: wire.id,
    slug: wire.slug,
    title: wire.title,
    description: wire.description ?? undefined,
    phase: mapPhase(wire.status),
    progressPct: wire.latest_job?.progress_pct ?? undefined,
    stageNote: wire.latest_job?.current_stage_detail ?? undefined,
    companions,
  };
}

function toWorkspaceFromDetail(wire: WireWorkspaceDetail): Workspace {
  const seen = new Set<CompanionKind>();
  for (const item of wire.companions ?? []) {
    const mapped = mapCompanion(item.source_type);
    if (mapped) seen.add(mapped);
  }

  return {
    id: wire.id,
    slug: wire.slug,
    title: wire.title,
    description: wire.description ?? undefined,
    phase: mapPhase(wire.status),
    progressPct: wire.latest_job?.progress_pct ?? undefined,
    stageNote: wire.latest_job?.current_stage_detail ?? undefined,
    companions: Array.from(seen),
  };
}

async function readErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const payload = (await res.json()) as { detail?: string };
    if (payload?.detail) return payload.detail;
  } catch {
    // Keep fallback error text.
  }
  return fallback;
}

async function uploadFile(file: File, kind: "video" | "pdf"): Promise<string> {
  const contentType = file.type || (kind === "pdf" ? "application/pdf" : "video/mp4");
  const presignRes = await fetch(`${BASE_URL}/api/v1/uploads/presign`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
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
  const uploadRes = await fetch(presigned.upload_url, {
    method: "PUT",
    headers: presigned.required_headers,
    body: file,
  });

  if (!uploadRes.ok) {
    throw new Error("File upload failed. Please try again.");
  }

  return presigned.public_url;
}

export function createHttpClient(): CrossRefClient {
  return {
    async getStatus(): Promise<ServiceStatus> {
      try {
        const res = await fetch(`${BASE_URL}/api/v1/health`, { cache: "no-store" });
        if (!res.ok) return { connection: "offline", ready: false };
        const data = (await res.json()) as WireHealth;
        if (data.db_connected) {
          return { connection: "online", ready: true };
        }
        return { connection: "limited", ready: false };
      } catch {
        return { connection: "offline", ready: false };
      }
    },

    async listWorkspaces(): Promise<Workspace[]> {
      const res = await fetch(`${BASE_URL}/api/v1/workspaces`, { cache: "no-store" });
      if (res.status === 503) return [];
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load workspaces."));
      }
      const data = (await res.json()) as { workspaces?: WireWorkspaceSummary[] };
      return (data.workspaces ?? []).map(toWorkspaceFromSummary);
    },

    async getWorkspace(slug: string): Promise<Workspace | null> {
      const res = await fetch(`${BASE_URL}/api/v1/workspaces/${encodeURIComponent(slug)}`, {
        cache: "no-store",
      });
      if (res.status === 404) return null;
      if (!res.ok) {
        throw new Error(await readErrorMessage(res, "Unable to load workspace."));
      }
      const data = (await res.json()) as WireWorkspaceDetail;
      return toWorkspaceFromDetail(data);
    },

    async createWorkspace(input: NewWorkspaceInput): Promise<Workspace> {
      let videoUrl = input.videoUrl?.trim() || "";
      let videoSourceType: "youtube" | "r2_upload" | undefined;

      if (input.videoFile) {
        videoUrl = await uploadFile(input.videoFile, "video");
        videoSourceType = "r2_upload";
      }

      if (!videoUrl) {
        throw new Error("Add a video link or choose a video file.");
      }

      let pdfUrl = input.pdfUrl?.trim() || undefined;
      if (input.pdfFile) {
        pdfUrl = await uploadFile(input.pdfFile, "pdf");
      }

      const res = await fetch(`${BASE_URL}/api/v1/workspaces`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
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

      const created = (await res.json()) as { workspace: WireWorkspaceDetail };
      return toWorkspaceFromDetail(created.workspace);
    },
  };
}
