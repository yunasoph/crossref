"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { client, type Workspace } from "@/lib/client";

interface NewWorkspaceModalProps {
  open: boolean;
  onClose: () => void;
  onCreated: (workspace: Workspace) => void;
}

export function NewWorkspaceModal({ open, onClose, onCreated }: NewWorkspaceModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [sourceMode, setSourceMode] = useState<"link" | "file">("link");
  const [title, setTitle] = useState("");
  const [videoUrl, setVideoUrl] = useState("");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [repoUrl, setRepoUrl] = useState("");
  const [pdfUrl, setPdfUrl] = useState("");
  const [pdfFile, setPdfFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  function resetForm() {
    setSourceMode("link");
    setTitle("");
    setVideoUrl("");
    setVideoFile(null);
    setRepoUrl("");
    setPdfUrl("");
    setPdfFile(null);
    setError(null);
  }

  function handleClose() {
    if (submitting) return;
    setError(null);
    onClose();
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);

    if (sourceMode === "link" && !videoUrl.trim()) {
      setError("Enter a video link.");
      return;
    }
    if (sourceMode === "file" && !videoFile) {
      setError("Choose a video or audio file.");
      return;
    }

    setSubmitting(true);
    try {
      const workspace = await client.createWorkspace({
        title: title.trim() || undefined,
        videoUrl: sourceMode === "link" ? videoUrl.trim() : undefined,
        videoFile: sourceMode === "file" ? videoFile ?? undefined : undefined,
        repoUrl: repoUrl.trim() || undefined,
        pdfUrl: pdfFile ? undefined : pdfUrl.trim() || undefined,
        pdfFile: pdfFile ?? undefined,
      });
      resetForm();
      onCreated(workspace);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create workspace.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      onClose={handleClose}
      onClick={(e) => {
        if (e.target === dialogRef.current) handleClose();
      }}
      className="cr-dialog m-auto w-[min(460px,92vw)] rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-[22px] text-[var(--ink)]"
    >
      <div className="mb-4 flex items-center justify-between gap-3">
        <h2 className="m-0 text-[18px] font-semibold tracking-[-0.02em]">New workspace</h2>
        <button
          type="button"
          onClick={handleClose}
          disabled={submitting}
          className="cr-control text-[13px]"
        >
          Close
        </button>
      </div>

      <form onSubmit={(e) => void handleSubmit(e)} className="flex flex-col gap-3">
        <div className="flex gap-2" role="group" aria-label="Video source">
          <button
            type="button"
            className="cr-seg-btn"
            aria-pressed={sourceMode === "link"}
            onClick={() => setSourceMode("link")}
          >
            Video link
          </button>
          <button
            type="button"
            className="cr-seg-btn"
            aria-pressed={sourceMode === "file"}
            onClick={() => setSourceMode("file")}
          >
            Upload file
          </button>
        </div>

        {sourceMode === "link" ? (
          <label className="flex flex-col gap-1 text-[13.5px] font-medium">
            Video link
            <input
              type="url"
              required
              value={videoUrl}
              onChange={(e) => setVideoUrl(e.target.value)}
              placeholder="https://youtube.com/watch?v=…"
              className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[14px] font-normal"
            />
          </label>
        ) : (
          <label className="flex flex-col gap-1 text-[13.5px] font-medium">
            Video or audio file
            <input
              type="file"
              accept="video/mp4,video/webm,video/quicktime,audio/mpeg,audio/wav"
              onChange={(e) => setVideoFile(e.target.files?.[0] ?? null)}
              className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[13px] font-normal"
            />
          </label>
        )}

        <label className="flex flex-col gap-1 text-[13.5px] font-medium">
          Title <span className="font-normal text-[var(--mute)]">(optional)</span>
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Resilient API clients"
            className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[14px] font-normal"
          />
        </label>

        <label className="flex flex-col gap-1 text-[13.5px] font-medium">
          Code repository <span className="font-normal text-[var(--mute)]">(optional)</span>
          <input
            type="url"
            value={repoUrl}
            onChange={(e) => setRepoUrl(e.target.value)}
            placeholder="https://github.com/owner/repo"
            className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[14px] font-normal"
          />
        </label>

        <div className="flex flex-col gap-1 text-[13.5px] font-medium">
          <span>
            Slides or paper PDF <span className="font-normal text-[var(--mute)]">(optional)</span>
          </span>
          <input
            type="url"
            value={pdfUrl}
            disabled={pdfFile !== null}
            onChange={(e) => setPdfUrl(e.target.value)}
            placeholder="https://example.com/slides.pdf"
            className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[14px] font-normal disabled:opacity-50"
          />
          <input
            type="file"
            accept="application/pdf"
            onChange={(e) => setPdfFile(e.target.files?.[0] ?? null)}
            className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-1.5 text-[12.5px] font-normal"
          />
        </div>

        {error && (
          <p className="m-0 rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-3 py-2 text-[13px] text-[var(--err)]">
            {error}
          </p>
        )}

        <div className="mt-1 flex justify-end gap-2">
          <button
            type="button"
            onClick={handleClose}
            disabled={submitting}
            className="cr-control text-[13.5px]"
          >
            Cancel
          </button>
          <button type="submit" disabled={submitting} className="cr-primary text-[13.5px]">
            {submitting ? "Creating…" : "Create workspace"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
