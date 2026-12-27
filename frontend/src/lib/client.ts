import { createHttpClient } from "./httpClient";

export type ServiceConnection = "connecting" | "online" | "limited" | "offline";

export interface ServiceStatus {
  connection: ServiceConnection;
  ready: boolean;
}

export type RetrievalMode =
  | "hybrid_rrf_rerank"
  | "hybrid_rrf"
  | "vector_only"
  | "lexical_only";

export type CompanionKind = "pdf" | "code";

export type WorkspacePhase = "queued" | "indexing" | "ready" | "failed";

export interface Workspace {
  id: string;
  slug: string;
  title: string;
  description?: string;
  phase: WorkspacePhase;
  progressPct?: number;
  stageNote?: string;
  companions: CompanionKind[];
}

export interface NewWorkspaceInput {
  title?: string;
  videoUrl?: string;
  videoFile?: File;
  repoUrl?: string;
  pdfUrl?: string;
  pdfFile?: File;
}

export interface CrossRefClient {
  getStatus(): Promise<ServiceStatus>;
  listWorkspaces(): Promise<Workspace[]>;
  getWorkspace(slug: string): Promise<Workspace | null>;
  createWorkspace(input: NewWorkspaceInput): Promise<Workspace>;
}

export const client: CrossRefClient = createHttpClient();
