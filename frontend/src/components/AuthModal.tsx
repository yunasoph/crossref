"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import type { AuthUser, SignInInput, SignUpInput } from "@/lib/client";
import { CloseIcon, LockIcon } from "./icons";

interface AuthModalProps {
  open: boolean;
  onClose: () => void;
  onSignIn: (input: SignInInput) => Promise<AuthUser>;
  onSignUp: (input: SignUpInput) => Promise<AuthUser>;
}

export function AuthModal({ open, onClose, onSignIn, onSignUp }: AuthModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [tab, setTab] = useState<"signin" | "signup">("signin");
  const [displayName, setDisplayName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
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

  function handleClose() {
    if (submitting) return;
    setError(null);
    onClose();
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (tab === "signup") {
        await onSignUp({
          displayName: displayName.trim(),
          email: email.trim(),
          password,
        });
      } else {
        await onSignIn({
          email: email.trim(),
          password,
        });
      }
      setPassword("");
      setError(null);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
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
      className="cr-dialog m-auto w-[min(420px,92vw)] p-[22px]"
    >
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <LockIcon width={16} height={16} className="text-[var(--code)]" />
          <h2 className="m-0 text-[18px] font-semibold tracking-[-0.02em]">
            {tab === "signin" ? "Sign in" : "Create account"}
          </h2>
        </div>
        <button
          type="button"
          onClick={handleClose}
          aria-label="Close sign in dialog"
          className="cr-control !p-1.5"
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>

      <p className="mb-4 mt-0 text-[12.5px] leading-relaxed text-[var(--mute)]">
        Public showcase workspaces need zero login. An account keeps your custom
        workspaces private and unlocks 3× daily indexing &amp; AI Tutor quota.
      </p>

      <div
        role="tablist"
        aria-label="Authentication mode"
        className="mb-4 grid grid-cols-2 gap-1 rounded-[10px] border border-[var(--line)] bg-[var(--elevated)] p-1"
      >
        <button
          type="button"
          role="tab"
          aria-selected={tab === "signin"}
          onClick={() => {
            setTab("signin");
            setError(null);
          }}
          className="cr-seg-btn !border-0 !py-1.5 text-center"
        >
          Sign in
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "signup"}
          onClick={() => {
            setTab("signup");
            setError(null);
          }}
          className="cr-seg-btn !border-0 !py-1.5 text-center"
        >
          Create account
        </button>
      </div>

      <form onSubmit={handleSubmit} className="space-y-3">
        {tab === "signup" && (
          <label className="block text-[12.5px] font-medium text-[var(--ink)]">
            Display name
            <input
              type="text"
              required
              maxLength={80}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder="Alex Rivera"
              className="mt-1 w-full rounded-[9px] border border-[var(--line)] bg-[var(--panel)] px-3 py-2 text-[13.5px] text-[var(--ink)] outline-none focus:border-[var(--code)]"
            />
          </label>
        )}

        <label className="block text-[12.5px] font-medium text-[var(--ink)]">
          Email
          <input
            type="email"
            required
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
            className="mt-1 w-full rounded-[9px] border border-[var(--line)] bg-[var(--panel)] px-3 py-2 text-[13.5px] text-[var(--ink)] outline-none focus:border-[var(--code)]"
          />
        </label>

        <label className="block text-[12.5px] font-medium text-[var(--ink)]">
          Password
          <input
            type="password"
            required
            minLength={tab === "signup" ? 8 : 1}
            autoComplete={tab === "signup" ? "new-password" : "current-password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder={tab === "signup" ? "At least 8 characters" : "Enter your password"}
            className="mt-1 w-full rounded-[9px] border border-[var(--line)] bg-[var(--panel)] px-3 py-2 text-[13.5px] text-[var(--ink)] outline-none focus:border-[var(--code)]"
          />
        </label>

        {error && (
          <div
            role="alert"
            className="rounded-[9px] border border-[var(--err)]/30 bg-[var(--err)]/10 px-3 py-2 text-[12.5px] text-[var(--err)]"
          >
            {error}
          </div>
        )}

        <div className="flex items-center justify-end gap-2 pt-1">
          <button type="button" onClick={handleClose} className="cr-control">
            Cancel
          </button>
          <button type="submit" disabled={submitting} className="cr-primary">
            {submitting
              ? tab === "signin"
                ? "Signing in…"
                : "Creating…"
              : tab === "signin"
                ? "Sign in"
                : "Create account"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
