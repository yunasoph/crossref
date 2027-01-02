"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  client,
  type AuthUser,
  type Chapter,
  type CompanionDocument,
  type CompanionKind,
  type DriftAlert,
  type FollowAlongCue,
  type JobProgressEvent,
  type ServiceStatus,
  type SignInInput,
  type SignUpInput,
  type TraceSpan,
  type VisualFrame,
  type Workspace,
  type WorkspaceTimeline,
  type WorkspaceTrace,
} from "@/lib/client";

export interface ManualCompanionTarget {
  sourceId: string;
  locator: string;
  kind: CompanionKind;
  highlightStart?: number;
  highlightEnd?: number;
}

export function useStudioState() {
  const [status, setStatus] = useState<ServiceStatus>({
    connection: "connecting",
    ready: false,
    onnxReady: false,
    storageReady: false,
  });
  const [user, setUser] = useState<AuthUser | null>(null);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [selectedSlug, setSelectedSlug] = useState<string>("");
  const [timeline, setTimeline] = useState<WorkspaceTimeline | null>(null);
  const [trace, setTrace] = useState<WorkspaceTrace | null>(null);
  const [loadingTimeline, setLoadingTimeline] = useState(false);

  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [seekSignal, setSeekSignal] = useState<{ sec: number; seq: number }>({ sec: 0, seq: 0 });

  const [manualTarget, setManualTarget] = useState<ManualCompanionTarget | null>(null);
  const [followAlongPaused, setFollowAlongPaused] = useState(false);
  const [activeDriftFocus, setActiveDriftFocus] = useState<DriftAlert | null>(null);
  const [docCache, setDocCache] = useState<Record<string, CompanionDocument>>({});
  const [loadingDocKey, setLoadingDocKey] = useState<string | null>(null);

  const [liveJobId, setLiveJobId] = useState<string | null>(null);
  const [liveJobProgress, setLiveJobProgress] = useState<JobProgressEvent | null>(null);
  const [liveSpans, setLiveSpans] = useState<TraceSpan[]>([]);
  const jobAbortRef = useRef<AbortController | null>(null);

  const refreshHealthAndWorkspaces = useCallback(async () => {
    setStatus((prev) => ({ ...prev, connection: "connecting" }));
    const nextStatus = await client.getStatus();
    setStatus(nextStatus);
    if (!nextStatus.ready) {
      setWorkspaces([]);
      setSelectedSlug("");
      setTimeline(null);
      setTrace(null);
      return;
    }
    try {
      const [sessionUser, items] = await Promise.all([
        client.getSession(),
        client.listWorkspaces(),
      ]);
      setUser(sessionUser);
      setWorkspaces(items);
      setSelectedSlug((prev) => {
        if (prev && items.some((w) => w.slug === prev)) return prev;
        return items[0]?.slug ?? "";
      });
    } catch {
      setWorkspaces([]);
    }
  }, []);

  const signIn = useCallback(async (input: SignInInput) => {
    const nextUser = await client.signIn(input);
    setUser(nextUser);
    const items = await client.listWorkspaces();
    setWorkspaces(items);
    setSelectedSlug((prev) => {
      if (prev && items.some((w) => w.slug === prev)) return prev;
      return items[0]?.slug ?? "";
    });
    return nextUser;
  }, []);

  const signUp = useCallback(async (input: SignUpInput) => {
    const nextUser = await client.signUp(input);
    setUser(nextUser);
    const items = await client.listWorkspaces();
    setWorkspaces(items);
    setSelectedSlug((prev) => {
      if (prev && items.some((w) => w.slug === prev)) return prev;
      return items[0]?.slug ?? "";
    });
    return nextUser;
  }, []);

  const signOut = useCallback(async () => {
    await client.signOut();
    setUser(null);
    const items = await client.listWorkspaces();
    setWorkspaces(items);
    setSelectedSlug((prev) => {
      if (prev && items.some((w) => w.slug === prev)) return prev;
      return items[0]?.slug ?? "";
    });
  }, []);

  const deleteWorkspaceBySlug = useCallback(async (slug: string) => {
    await client.deleteWorkspace(slug);
    const items = await client.listWorkspaces();
    setWorkspaces(items);
    setSelectedSlug((prev) => {
      if (prev !== slug && items.some((w) => w.slug === prev)) return prev;
      return items[0]?.slug ?? "";
    });
  }, []);

  useEffect(() => {
    void refreshHealthAndWorkspaces();
  }, [refreshHealthAndWorkspaces]);

  const loadWorkspaceDetail = useCallback(async (slug: string) => {
    if (!slug) {
      setTimeline(null);
      setTrace(null);
      return;
    }
    setLoadingTimeline(true);
    try {
      const [tl, tr] = await Promise.all([
        client.getTimeline(slug),
        client.getTrace(slug).catch(() => null),
      ]);
      setTimeline(tl);
      setTrace(tr);
      setCurrentTimeSec(0);
      setIsPlaying(false);
      setManualTarget(null);
      setFollowAlongPaused(false);
      setActiveDriftFocus(null);
      setDocCache({});
    } finally {
      setLoadingTimeline(false);
    }
  }, []);

  const reloadTimelineInPlace = useCallback(
    async (slug?: string) => {
      const targetSlug = slug || selectedSlug;
      if (!targetSlug) return;
      const [items, tl] = await Promise.all([
        client.listWorkspaces().catch(() => null),
        client.getTimeline(targetSlug),
      ]);
      if (items) {
        setWorkspaces(items);
      }
      if (targetSlug === selectedSlug) {
        setTimeline(tl);
        setManualTarget(null);
        setFollowAlongPaused(false);
        setDocCache((prev) => {
          const next: Record<string, CompanionDocument> = {};
          const prefix = `${targetSlug}::`;
          for (const [key, val] of Object.entries(prev)) {
            if (!key.startsWith(prefix)) next[key] = val;
          }
          return next;
        });
      }
    },
    [selectedSlug],
  );

  useEffect(() => {
    if (selectedSlug && status.ready) {
      void loadWorkspaceDetail(selectedSlug);
    }
  }, [selectedSlug, status.ready, loadWorkspaceDetail]);

  const watchJob = useCallback(
    (jobId: string, slugToRefresh: string) => {
      jobAbortRef.current?.abort();
      const ctrl = new AbortController();
      jobAbortRef.current = ctrl;
      setLiveJobId(jobId);
      setLiveSpans([]);
      setLiveJobProgress({ jobId, status: "QUEUED", progressPct: 5, stageDetail: "Starting…" });

      void client.subscribeToJob(
        jobId,
        {
          onProgress: (ev) => {
            setLiveJobProgress(ev);
            setWorkspaces((prev) =>
              prev.map((w) =>
                w.slug === slugToRefresh
                  ? {
                      ...w,
                      phase: ev.status === "READY" ? "ready" : ev.status === "FAILED" ? "failed" : "indexing",
                      progressPct: ev.progressPct,
                      stageNote: ev.stageDetail,
                    }
                  : w,
              ),
            );
          },
          onSpan: (span) => {
            setLiveSpans((prev) => {
              const idx = prev.findIndex((s) => s.id === span.id);
              if (idx === -1) return [...prev, span];
              const next = [...prev];
              next[idx] = span;
              return next;
            });
          },
          onComplete: async (ev) => {
            setLiveJobProgress(ev);
            await refreshHealthAndWorkspaces();
            if (slugToRefresh === selectedSlug || !selectedSlug) {
              await loadWorkspaceDetail(slugToRefresh);
            }
          },
          onFailed: async (ev) => {
            setLiveJobProgress(ev);
            await refreshHealthAndWorkspaces();
          },
        },
        ctrl.signal,
      );
    },
    [loadWorkspaceDetail, refreshHealthAndWorkspaces, selectedSlug],
  );

  useEffect(() => {
    return () => {
      jobAbortRef.current?.abort();
    };
  }, []);

  const activeWorkspace = useMemo(
    () => workspaces.find((w) => w.slug === selectedSlug) ?? null,
    [workspaces, selectedSlug],
  );

  const seekTo = useCallback((sec: number) => {
    const safe = Math.max(0, sec);
    setCurrentTimeSec(safe);
    setSeekSignal((prev) => ({ sec: safe, seq: prev.seq + 1 }));
  }, []);

  const activeChapter: Chapter | null = useMemo(() => {
    if (!timeline || timeline.chapters.length === 0) return null;
    const hit = timeline.chapters.find(
      (c) => currentTimeSec >= c.startSec && currentTimeSec < c.endSec,
    );
    if (hit) return hit;
    if (currentTimeSec >= timeline.chapters[timeline.chapters.length - 1].startSec) {
      return timeline.chapters[timeline.chapters.length - 1];
    }
    return timeline.chapters[0];
  }, [timeline, currentTimeSec]);

  const activePdfCue: FollowAlongCue | null = useMemo(() => {
    if (!timeline) return null;
    const pdfCues = timeline.followAlong.filter((c) => c.kind === "pdf");
    if (pdfCues.length === 0) return null;
    return (
      pdfCues.find((c) => currentTimeSec >= c.startSec && currentTimeSec < c.endSec) ??
      pdfCues.find((c) => c.startSec >= currentTimeSec) ??
      pdfCues[pdfCues.length - 1]
    );
  }, [timeline, currentTimeSec]);

  const activeCodeCue: FollowAlongCue | null = useMemo(() => {
    if (!timeline) return null;
    const codeCues = timeline.followAlong.filter((c) => c.kind === "code");
    if (codeCues.length === 0) return null;
    return (
      codeCues.find((c) => currentTimeSec >= c.startSec && currentTimeSec < c.endSec) ??
      codeCues.find((c) => c.startSec >= currentTimeSec) ??
      codeCues[codeCues.length - 1]
    );
  }, [timeline, currentTimeSec]);

  const activeKeyframe: VisualFrame | null = useMemo(() => {
    if (!timeline || timeline.keyframes.length === 0) return null;
    let best = timeline.keyframes[0];
    let bestDiff = Math.abs(best.timestampSec - currentTimeSec);
    for (const kf of timeline.keyframes) {
      const diff = Math.abs(kf.timestampSec - currentTimeSec);
      if (diff < bestDiff) {
        best = kf;
        bestDiff = diff;
      }
    }
    return best;
  }, [timeline, currentTimeSec]);

  const ensureDocumentLoaded = useCallback(
    async (sourceId: string, locator: string): Promise<CompanionDocument | null> => {
      if (!selectedSlug || !sourceId || !locator) return null;
      const cacheKey = `${selectedSlug}::${sourceId}::${locator}`;
      if (docCache[cacheKey]) return docCache[cacheKey];
      setLoadingDocKey(cacheKey);
      try {
        const doc = await client.getCompanionDocument(selectedSlug, sourceId, locator);
        if (doc) {
          setDocCache((prev) => ({ ...prev, [cacheKey]: doc }));
        }
        return doc;
      } catch {
        return null;
      } finally {
        setLoadingDocKey((prev) => (prev === cacheKey ? null : prev));
      }
    },
    [selectedSlug, docCache],
  );

  // Preload active PDF/code documents automatically as playback moves.
  useEffect(() => {
    if (activeCodeCue) {
      void ensureDocumentLoaded(activeCodeCue.sourceId, activeCodeCue.locator);
    }
  }, [activeCodeCue, ensureDocumentLoaded]);

  useEffect(() => {
    if (activePdfCue) {
      void ensureDocumentLoaded(activePdfCue.sourceId, activePdfCue.locator);
    }
  }, [activePdfCue, ensureDocumentLoaded]);

  useEffect(() => {
    if (manualTarget) {
      void ensureDocumentLoaded(manualTarget.sourceId, manualTarget.locator);
    }
  }, [manualTarget, ensureDocumentLoaded]);

  const resumeSync = useCallback(() => {
    setManualTarget(null);
    setFollowAlongPaused(false);
    setActiveDriftFocus(null);
  }, []);

  const focusDriftAlert = useCallback(
    (alert: DriftAlert) => {
      seekTo(alert.timestampSec);
      setActiveDriftFocus(alert);
      if (alert.currentLocator) {
        setManualTarget({
          sourceId: alert.sourceId,
          locator: alert.currentLocator,
          kind: "code",
          highlightStart: alert.currentStartPos,
          highlightEnd: alert.currentEndPos,
        });
        setFollowAlongPaused(false);
      }
    },
    [seekTo],
  );

  const openCompanionTarget = useCallback((target: ManualCompanionTarget) => {
    setManualTarget(target);
    setFollowAlongPaused(true);
  }, []);

  return {
    status,
    user,
    signIn,
    signUp,
    signOut,
    deleteWorkspaceBySlug,
    workspaces,
    setWorkspaces,
    selectedSlug,
    setSelectedSlug,
    activeWorkspace,
    timeline,
    trace,
    loadingTimeline,
    currentTimeSec,
    setCurrentTimeSec,
    isPlaying,
    setIsPlaying,
    seekSignal,
    seekTo,
    activeChapter,
    activePdfCue,
    activeCodeCue,
    activeKeyframe,
    manualTarget,
    openCompanionTarget,
    followAlongPaused,
    setFollowAlongPaused,
    resumeSync,
    activeDriftFocus,
    setActiveDriftFocus,
    focusDriftAlert,
    docCache,
    loadingDocKey,
    ensureDocumentLoaded,
    liveJobId,
    liveJobProgress,
    liveSpans,
    watchJob,
    refreshHealthAndWorkspaces,
    loadWorkspaceDetail,
    reloadTimelineInPlace,
  };
}
