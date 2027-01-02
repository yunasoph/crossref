import { createHttpClient } from "./httpClient";

export type ServiceConnection = "connecting" | "online" | "limited" | "offline";

export interface ServiceStatus {
  connection: ServiceConnection;
  ready: boolean;
  onnxReady: boolean;
  storageReady: boolean;
  dbLatencyMs?: number;
  coldStart?: boolean;
}

export type OperatingMode = "video_only" | "video_pdf" | "video_github" | "video_both";

export type RetrievalMode =
  | "hybrid_rrf_rerank"
  | "hybrid_rrf"
  | "vector_only"
  | "lexical_only"
  | "visual_only";

export type SearchScope = "all" | "video" | "visual" | "pdf" | "github";

export type Modality = "video" | "visual" | "pdf" | "github";

export type FrameKind =
  | "architecture_diagram"
  | "code_editor"
  | "terminal"
  | "equation"
  | "slide"
  | "speaker";

export type DriftKind = "EXACT_MATCH" | "RENAMED_OR_MOVED" | "SIGNATURE_CHANGED" | "REMOVED";

export type CompanionKind = "pdf" | "code";

export type WorkspacePhase = "queued" | "indexing" | "ready" | "failed";

export type WorkspaceScope = "showcase" | "personal" | "community";

export interface AuthUser {
  id: string;
  email: string;
  displayName: string;
  createdAt: string;
}

export interface SignUpInput {
  email: string;
  displayName: string;
  password: string;
}

export interface SignInInput {
  email: string;
  password: string;
}

export type SlideLayoutKind = "key_concept" | "diagram_focus" | "code_or_math" | "takeaway";

export type SlideCalloutKind = "equation" | "code" | "metric";

export interface GeneratedSlideSpec {
  slideNumber: number;
  totalSlides: number;
  kicker: string;
  title: string;
  subtitle: string;
  layout: SlideLayoutKind;
  bullets: string[];
  calloutKind?: SlideCalloutKind;
  calloutLabel?: string;
  calloutText?: string;
  keyTakeaway?: string;
  speakerNotes?: string;
  startSec: number;
  endSec: number;
  diagramUrl?: string;
}

export interface CompanionSource {
  id: string;
  kind: CompanionKind;
  title: string;
  sourceUrl: string;
  status: WorkspacePhase;
  metadata: Record<string, unknown>;
  isAiGenerated?: boolean;
  slideCount?: number;
}

export interface Chapter {
  id: string;
  index: number;
  title: string;
  summary: string;
  startSec: number;
  endSec: number;
  keyConcepts: string[];
}

export interface VisualFrame {
  id: string;
  timestampSec: number;
  imageUrl: string;
  kind: FrameKind;
  caption: string;
  ocrText: string;
  symbols: string[];
  files: string[];
  hasVisualVector: boolean;
}

export interface FollowAlongCue {
  id: string;
  sourceId: string;
  kind: CompanionKind;
  chunkId: string;
  locator: string;
  symbolOrTitle?: string;
  chunkType: string;
  startPos: number;
  endPos: number;
  previewImageUrl?: string;
  startSec: number;
  endSec: number;
  score: number;
  matchType: string;
  matchedTerms: string[];
}

export interface DriftAlert {
  id: string;
  sourceId: string;
  timestampSec: number;
  channel: "transcript" | "visual_ocr";
  videoSymbol: string;
  videoFileHint?: string;
  status: DriftKind;
  currentLocator?: string;
  currentSymbol?: string;
  currentStartPos?: number;
  currentEndPos?: number;
  commitSha?: string;
  explanation: string;
}

export interface Workspace {
  id: string;
  slug: string;
  title: string;
  description?: string;
  isPublicDemo: boolean;
  scope: WorkspaceScope;
  canDelete: boolean;
  videoSourceType: "youtube" | "upload";
  videoUrl: string;
  durationSec?: number;
  phase: WorkspacePhase;
  progressPct?: number;
  stageNote?: string;
  latestJobId?: string;
  companions: CompanionKind[];
}

export interface WorkspaceTimeline {
  slug: string;
  title: string;
  phase: WorkspacePhase;
  operatingMode: OperatingMode;
  videoSourceType: "youtube" | "upload";
  videoUrl: string;
  durationSec: number;
  heatmapColors: Record<string, string>;
  companions: CompanionSource[];
  chapters: Chapter[];
  keyframes: VisualFrame[];
  followAlong: FollowAlongCue[];
  driftAlerts: DriftAlert[];
}

export interface CompanionChunkSpan {
  id: string;
  titleOrSymbol?: string;
  chunkType: string;
  startPos: number;
  endPos: number;
  content: string;
  previewImageUrl?: string;
}

export interface CompanionDocument {
  slug: string;
  sourceId: string;
  kind: CompanionKind;
  title: string;
  locator: string;
  content: string;
  previewImageUrl?: string;
  language?: string;
  pageNumber?: number;
  commitSha?: string;
  chunks: CompanionChunkSpan[];
  generatedSlide?: GeneratedSlideSpec;
}

export interface SearchXRay {
  denseRank?: number;
  lexicalRank?: number;
  visualRank?: number;
  rrfRank?: number;
  finalRank: number;
  rankDelta?: number;
  denseScore?: number;
  lexicalScore?: number;
  visualScore?: number;
  rrfScore?: number;
  rerankScore?: number;
  matchedTerms: string[];
}

export interface LinkedCompanionBrief {
  chunkId: string;
  sourceId: string;
  kind: CompanionKind;
  locator: string;
  titleOrSymbol?: string;
  startPos: number;
  endPos: number;
  score: number;
}

export interface SearchHit {
  id: string;
  modality: Modality;
  score: number;
  citation: string;
  title?: string;
  snippet: string;
  startSec?: number;
  endSec?: number;
  linkedVideoSec?: number;
  sourceId?: string;
  locator?: string;
  startPos?: number;
  endPos?: number;
  frameKind?: FrameKind;
  frameUrl?: string;
  previewImageUrl?: string;
  linkedCompanions: LinkedCompanionBrief[];
  xray?: SearchXRay;
}

export interface SearchTelemetry {
  mode: RetrievalMode;
  scope: SearchScope;
  cacheHit: boolean;
  encodeBgeMs: number;
  encodeSiglipMs: number;
  dbFetchMs: number;
  rrfMs: number;
  rerankMs: number;
  totalMs: number;
  candidatePoolSize: number;
}

export interface SearchOutcome {
  query: string;
  mode: RetrievalMode;
  scope: SearchScope;
  total: number;
  hits: SearchHit[];
  telemetry: SearchTelemetry;
}

export interface TraceSpan {
  id: string;
  stage: string;
  label: string;
  workerId: string;
  tier: "CPU" | "GPU_T4" | "GPU_L4";
  startMs: number;
  endMs: number;
  durationMs: number;
  coldStartMs: number;
  status: "RUNNING" | "COMPLETED" | "FAILED";
  costUsd: number;
}

export interface WorkspaceTrace {
  slug: string;
  jobId: string;
  jobKind: "FULL_WORKSPACE" | "ATTACH_COMPANION";
  jobStatus: string;
  progressPct: number;
  stageDetail?: string;
  wallClockMs: number;
  cumulativeComputeMs: number;
  speedupRatio: number;
  peakWorkers: number;
  costUsd: number;
  errorMessage?: string;
  counts: {
    segments: number;
    frames: number;
    companionChunks: number;
    crossLinks: number;
    driftEvents: number;
  };
  spans: TraceSpan[];
}

export interface JobProgressEvent {
  jobId: string;
  status: string;
  progressPct: number;
  stageDetail?: string;
  peakWorkers?: number;
  errorMessage?: string;
}

export interface CopilotDriftNote {
  videoSymbol: string;
  status: DriftKind;
  timestampSec: number;
  videoFileHint?: string;
  currentLocator?: string;
  currentSymbol?: string;
  explanation: string;
}

export interface CopilotSentenceAudit {
  index: number;
  sentence: string;
  cleanedClaim: string;
  citations: string[];
  invalidCitations: string[];
  supportingCitation?: string;
  entailmentScore: number;
  contradictionScore: number;
  neutralScore: number;
  verdict: "VERIFIED" | "PARTIAL" | "UNSUPPORTED";
}

export interface CopilotVerification {
  abstained: boolean;
  faithfulnessScore: number;
  verifiedCount: number;
  partialCount: number;
  unsupportedCount: number;
  latencyMs: number;
  sentences: CopilotSentenceAudit[];
}

export interface CopilotEvidencePayload {
  question: string;
  retrievalMs: number;
  cards: SearchHit[];
  driftNotes: CopilotDriftNote[];
}

export interface CopilotDonePayload {
  retrievalMs: number;
  part1Ms: number;
  nliMs: number;
  part2Ms: number;
  totalMs: number;
  abstained: boolean;
  faithfulnessScore: number;
}

export interface NewWorkspaceInput {
  title?: string;
  videoUrl?: string;
  videoFile?: File;
  repoUrl?: string;
  pdfUrl?: string;
  pdfFile?: File;
}

export interface AttachCompanionInput {
  kind: CompanionKind;
  title?: string;
  url?: string;
  file?: File;
}

export interface SearchParams {
  query: string;
  mode: RetrievalMode;
  scope: SearchScope;
  topK?: number;
  includeXRay?: boolean;
}

export interface AskCopilotParams {
  question: string;
  mode?: RetrievalMode;
  scope?: SearchScope;
  topK?: number;
  includeDeepDive?: boolean;
  currentVideoSec?: number;
}

export interface JobEventHandlers {
  onProgress?: (event: JobProgressEvent) => void;
  onSpan?: (span: TraceSpan) => void;
  onComplete?: (event: JobProgressEvent) => void;
  onFailed?: (event: JobProgressEvent) => void;
  onError?: (error: Error) => void;
}

export interface CopilotStreamHandlers {
  onEvidence?: (payload: CopilotEvidencePayload) => void;
  onSourceToken?: (token: string) => void;
  onVerification?: (payload: CopilotVerification) => void;
  onDeepDiveStart?: (title: string) => void;
  onDeepDiveToken?: (token: string) => void;
  onDone?: (payload: CopilotDonePayload) => void;
}

export type UploadProgressCallback = (percent: number, label: string) => void;

export interface CrossRefClient {
  getStatus(): Promise<ServiceStatus>;
  getSession(): Promise<AuthUser | null>;
  signUp(input: SignUpInput): Promise<AuthUser>;
  signIn(input: SignInInput): Promise<AuthUser>;
  signOut(): Promise<void>;
  listWorkspaces(): Promise<Workspace[]>;
  getWorkspace(slug: string): Promise<Workspace | null>;
  deleteWorkspace(slug: string): Promise<void>;
  createWorkspace(
    input: NewWorkspaceInput,
    onUploadProgress?: UploadProgressCallback,
  ): Promise<{ workspace: Workspace; jobId: string }>;
  attachCompanion(
    slug: string,
    input: AttachCompanionInput,
    onUploadProgress?: UploadProgressCallback,
  ): Promise<{ companion: CompanionSource; jobId: string }>;
  generateSlides(
    slug: string,
    options?: { regenerate?: boolean },
  ): Promise<{
    companion: CompanionSource;
    slideCount: number;
    alreadyExisted: boolean;
    generatedMs: number;
  }>;
  deleteGeneratedSlides(slug: string): Promise<void>;
  getTimeline(slug: string): Promise<WorkspaceTimeline | null>;
  listFrames(slug: string, kind?: FrameKind): Promise<VisualFrame[]>;
  listDrift(slug: string): Promise<DriftAlert[]>;
  getCompanionDocument(
    slug: string,
    sourceId: string,
    locator: string,
  ): Promise<CompanionDocument | null>;
  getTrace(slug: string, jobId?: string): Promise<WorkspaceTrace | null>;
  subscribeToJob(jobId: string, handlers: JobEventHandlers, signal?: AbortSignal): Promise<void>;
  search(slug: string, params: SearchParams, signal?: AbortSignal): Promise<SearchOutcome>;
  askCopilot(
    slug: string,
    params: AskCopilotParams,
    handlers: CopilotStreamHandlers,
    signal?: AbortSignal,
  ): Promise<void>;
}

export const client: CrossRefClient = createHttpClient();
