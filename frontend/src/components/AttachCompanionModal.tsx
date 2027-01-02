"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { client, type CompanionKind, type CompanionSource } from "@/lib/client";
import { CloseIcon } from "./icons";

interface AttachCompanionModalProps {
  open: boolean;
  workspaceSlug: string;
  initialKind?: CompanionKind;
  onClose: () => void;
  onAttached: (companion: CompanionSource, jobId: string) => void;
}

export function AttachCompanionModal({
  open,
  workspaceSlug,
  initialKind = "pdf",
  onClose,
  onAttached,
}: AttachCompanionModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [kind, setKind] = useState<CompanionKind>(initialKind);
  const [title, setTitle] = useState("");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uploadLabel, setUploadLabel] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      setKind(initialKind);
    }
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open, initialKind]);

  function resetForm() {
    setTitle("");
    setUrl("");
    setFile(null);
    setUploadPct(null);
    setUploadLabel("");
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
    setSubmitting(true);
    setUploadPct(null);
    setUploadLabel("");

    try {
      const res = await client.attachCompanion(
        workspaceSlug,
        {
          kind,
          title: title.trim() || undefined,
          url: file ? undefined : url.trim() || undefined,
          file: kind === "pdf" ? file ?? undefined : undefined,
        },
        (pct, label) => {
          setUploadPct(pct);
          setUploadLabel(label);
        },
      );
      resetForm();
      onAttached(res.companion, res.jobId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not attach companion source.");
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
      className="cr-dialog m-auto w-[min(460px,92vw)] p-[22px]"
    >
      <div className="mb-3 flex items-center justify-between gap-3">
        <div>
          <h2 className="m-0 text-[17px] font-semibold tracking-[-0.02em]">
            Attach companion source
          </h2>
          <p className="m-0 mt-0.5 text-[12.5px] text-[var(--mute)]">
            Links directly to the existing video without re-transcribing audio.
          </p>
        </div>
        <button
          type="button"
          onClick={handleClose}
          disabled={submitting}
          className="cr-control inline-flex items-center gap-1"
        >
          <CloseIcon width={13} height={13} />
          <span>Close</span>
        </button>
      </div>

      <form onSubmit={(e) => void handleSubmit(e)} className="flex flex-col gap-3">
        <div className="flex gap-2" role="group" aria-label="Companion type">
          <button
            type="button"
            className="cr-seg-btn"
            aria-pressed={kind === "pdf"}
            onClick={() => {
              setKind("pdf");
              setError(null);
            }}
          >
            PDF slides / paper
          </button>
          <button
            type="button"
            className="cr-seg-btn"
            aria-pressed={kind === "code"}
            onClick={() => {
              setKind("code");
              setFile(null);
              setError(null);
            }}
          >
            GitHub repository
          </button>
        </div>

        <label className="flex flex-col gap-1 text-[13.5px] font-medium">
          Title <span className="font-normal text-[var(--mute)]">(optional)</span>
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder={kind === "pdf" ? "Lecture slides" : "Companion repo"}
            className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[14px] font-normal"
          />
        </label>

        {kind === "pdf" ? (
          <div className="flex flex-col gap-1.5 text-[13.5px] font-medium">
            <span>PDF link or file upload</span>
            <input
              type="url"
              disabled={file !== null}
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://example.com/slides.pdf"
              className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[14px] font-normal disabled:opacity-50"
            />
            <input
              type="file"
              accept="application/pdf"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-1.5 text-[12.5px] font-normal"
            />
          </div>
        ) : (
          <label className="flex flex-col gap-1 text-[13.5px] font-medium">
            Public GitHub URL
            <input
              type="url"
              required
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://github.com/owner/repo"
              className="w-full rounded-lg border border-[var(--line)] bg-[var(--sunk)] px-2.5 py-2 text-[14px] font-normal"
            />
          </label>
        )}

        {uploadPct !== null && (
          <div className="space-y-1">
            <div className="flex justify-between text-[12px] text-[var(--mute)]">
              <span>{uploadLabel}</span>
              <span className="tabular-nums font-mono">{uploadPct}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--sunk)]">
              <div
                className="h-full rounded-full bg-[var(--code)] transition-all"
                style={{ width: `${uploadPct}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <p className="m-0 rounded-lg border border-[color-mix(in_srgb,var(--err)_35%,var(--line))] bg-[var(--sunk)] px-3 py-2 text-[13px] text-[var(--err)]">
            {error}
          </p>
        )}

        <div className="mt-1 flex justify-end gap-2">
          <button type="button" onClick={handleClose} disabled={submitting} className="cr-control">
            Cancel
          </button>
          <button type="submit" disabled={submitting} className="cr-primary">
            {submitting ? "Attaching…" : "Attach & align"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
