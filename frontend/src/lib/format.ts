export function formatClock(seconds: number): string {
  const safe = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

export function formatMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0 ms";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`;
}

export function formatPct(score: number): string {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(score) ? score : 0));
  return `${(clamped * 100).toFixed(clamped > 0 && clamped < 0.999 ? 1 : 0)}%`;
}

export function formatCostUsd(usd: number): string {
  if (!Number.isFinite(usd) || usd <= 0) return "$0.0000";
  if (usd < 0.01) return `$${usd.toFixed(5)}`;
  return `$${usd.toFixed(4)}`;
}

export function extractYouTubeId(url: string): string | null {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.toLowerCase();
    if (host.includes("youtu.be")) {
      const id = parsed.pathname.replace(/^\/+/, "").split("/")[0];
      return /^[A-Za-z0-9_-]{11}$/.test(id) ? id : null;
    }
    if (host.includes("youtube.com") || host.includes("youtube-nocookie.com")) {
      const v = parsed.searchParams.get("v");
      if (v && /^[A-Za-z0-9_-]{11}$/.test(v)) return v;
      const parts = parsed.pathname.split("/").filter(Boolean);
      const markerIdx = parts.findIndex((p) => p === "embed" || p === "shorts" || p === "live");
      if (markerIdx !== -1 && parts[markerIdx + 1]) {
        const id = parts[markerIdx + 1];
        return /^[A-Za-z0-9_-]{11}$/.test(id) ? id : null;
      }
    }
  } catch {
    return null;
  }
  return null;
}

export interface CitedSegment {
  kind: "text" | "citation";
  value: string;
}

const CITATION_BRACKET_RE = /\[([^\[\]]*(?:video|frame|pdf|code):[^\[\]]*)\]/g;

export function tokenizeCitedText(text: string): CitedSegment[] {
  const out: CitedSegment[] = [];
  let cursor = 0;
  CITATION_BRACKET_RE.lastIndex = 0;
  let match: RegExpExecArray | null = CITATION_BRACKET_RE.exec(text);

  while (match !== null) {
    if (match.index > cursor) {
      out.push({ kind: "text", value: text.slice(cursor, match.index) });
    }
    const body = match[1];
    const parts = body
      .split(/[,;]+/)
      .map((p) => p.trim())
      .filter((p) => /(?:video|frame|pdf|code):/i.test(p));

    if (parts.length === 0) {
      out.push({ kind: "text", value: match[0] });
    } else {
      parts.forEach((p, idx) => {
        if (idx > 0) out.push({ kind: "text", value: " " });
        out.push({ kind: "citation", value: `[${p}]` });
      });
    }
    cursor = match.index + match[0].length;
    match = CITATION_BRACKET_RE.exec(text);
  }

  if (cursor < text.length) {
    out.push({ kind: "text", value: text.slice(cursor) });
  }
  return out;
}

export function highlightTerms(
  text: string,
  terms: string[],
): Array<{ text: string; hit: boolean }> {
  const clean = terms
    .map((t) => t.trim())
    .filter((t) => t.length >= 2)
    .sort((a, b) => b.length - a.length);
  if (clean.length === 0 || !text) {
    return [{ text, hit: false }];
  }
  const escaped = clean.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  const pieces = text.split(re);
  const lowerSet = new Set(clean.map((t) => t.toLowerCase()));
  return pieces
    .filter((p) => p.length > 0)
    .map((p) => ({ text: p, hit: lowerSet.has(p.toLowerCase()) }));
}

export function formatFriendlyCitation(
  rawCitation: string,
  hit?: { modality?: string; startSec?: number; locator?: string },
): string {
  const inner = rawCitation.trim().replace(/^\[+|\]+$/g, "");
  const videoMatch = inner.match(/^video:(\d+(?:\.\d+)?)$/i);
  if (videoMatch) {
    return formatClock(Number(videoMatch[1]));
  }
  if (/^frame:/i.test(inner)) {
    if (hit?.startSec !== undefined && Number.isFinite(hit.startSec)) {
      return `Frame · ${formatClock(hit.startSec)}`;
    }
    return "Frame";
  }
  const pdfMatch = inner.match(/^pdf:p(?:age:)?(\d+)$/i);
  if (pdfMatch) {
    return `Slide ${pdfMatch[1]}`;
  }
  const codeMatch = inner.match(/^code:(.+?):(\d+)(?:-\d+)?$/i);
  if (codeMatch) {
    const file = codeMatch[1].split("/").pop() || codeMatch[1];
    return `${file}:${codeMatch[2]}`;
  }
  const codeFileOnly = inner.match(/^code:(.+)$/i);
  if (codeFileOnly) {
    return codeFileOnly[1].split("/").pop() || codeFileOnly[1];
  }
  return inner || rawCitation;
}
