"""Idempotent CLI migration runner for Neon PostgreSQL 16 + pgvector."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import psycopg

from backend.config import get_settings
from backend.db.pool import ensure_windows_selector_event_loop

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

EXPECTED_TABLES = (
    "workspaces",
    "companion_sources",
    "ingestion_jobs",
    "job_trace_spans",
    "video_chapters",
    "video_segments",
    "visual_frames",
    "companion_chunks",
    "cross_modal_links",
    "code_drift_events",
    "eval_runs",
    "users",
    "user_sessions",
)

EXPECTED_INDEXES = (
    "idx_companion_sources_ws",
    "idx_trace_spans_job",
    "idx_video_chapters_ws",
    "idx_video_segments_ws_time",
    "idx_video_segments_emb",
    "idx_video_segments_fts",
    "idx_visual_frames_ws_time",
    "idx_visual_frames_text_emb",
    "idx_visual_frames_vis_emb",
    "idx_visual_frames_fts",
    "idx_companion_chunks_ws_type",
    "idx_companion_chunks_emb",
    "idx_companion_chunks_fts",
    "idx_cross_links_ws_time",
    "idx_cross_links_chunk",
    "idx_drift_events_ws_time",
    "idx_user_sessions_token",
    "idx_workspaces_owner",
)


def compute_checksum(sql_text: str) -> str:
    return hashlib.sha256(sql_text.encode("utf-8")).hexdigest()


def ensure_ledger_table(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                checksum TEXT NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
    conn.commit()


def apply_migrations(
    conn: psycopg.Connection[tuple[object, ...]],
    migrations_dir: Path = MIGRATIONS_DIR,
) -> list[str]:
    """Apply all pending SQL migration files atomically in sorted order."""
    ensure_ledger_table(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT version, checksum FROM schema_migrations ORDER BY version;")
        applied: dict[str, str] = {str(row[0]): str(row[1]) for row in cur.fetchall()}

    newly_applied: list[str] = []
    for sql_file in sorted(migrations_dir.glob("*.sql")):
        version = sql_file.name
        sql_text = sql_file.read_text(encoding="utf-8")
        checksum = compute_checksum(sql_text)

        if version in applied:
            if applied[version] != checksum:
                raise RuntimeError(
                    f"Migration checksum mismatch for {version}: "
                    f"ledger={applied[version][:12]} file={checksum[:12]}"
                )
            continue

        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(sql_text)
                cur.execute(
                    "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s);",
                    (version, checksum),
                )
        newly_applied.append(version)

    return newly_applied


def verify_schema(
    conn: psycopg.Connection[tuple[object, ...]],
) -> tuple[list[str], list[str], int, int]:
    """Verify all expected tables and indexes exist in public schema."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename;"
        )
        tables = {str(row[0]) for row in cur.fetchall()}

        cur.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'public'
            ORDER BY indexname;
            """
        )
        index_rows = [(str(row[0]), str(row[1])) for row in cur.fetchall()]

    indexes = {name for name, _ in index_rows}
    missing_tables = [t for t in EXPECTED_TABLES if t not in tables]
    missing_indexes = [idx for idx in EXPECTED_INDEXES if idx not in indexes]

    hnsw_count = sum(
        1 for name, defn in index_rows if name in EXPECTED_INDEXES and "using hnsw" in defn.lower()
    )
    gin_count = sum(
        1 for name, defn in index_rows if name in EXPECTED_INDEXES and "using gin" in defn.lower()
    )
    return missing_tables, missing_indexes, hnsw_count, gin_count


def main(argv: list[str] | None = None) -> int:
    ensure_windows_selector_event_loop()

    parser = argparse.ArgumentParser(description="Apply and verify CrossRef Neon migrations.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify tables and indexes without applying new migrations.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if not settings.db_configured:
        print(
            "ERROR: DATABASE_URL is not configured (or still uses the .env.example placeholder).",
            file=sys.stderr,
        )
        return 1

    with psycopg.connect(settings.database_url) as conn:
        if not args.verify_only:
            applied = apply_migrations(conn)
            if applied:
                print(f"Applied migrations: {', '.join(applied)}")
            else:
                print("All migrations are already applied (no-op).")

        missing_tables, missing_indexes, hnsw_count, gin_count = verify_schema(conn)

    if missing_tables or missing_indexes:
        if missing_tables:
            print(f"MISSING TABLES: {', '.join(missing_tables)}", file=sys.stderr)
        if missing_indexes:
            print(f"MISSING INDEXES: {', '.join(missing_indexes)}", file=sys.stderr)
        return 1

    print(
        f"Schema verification passed: {len(EXPECTED_TABLES)}/{len(EXPECTED_TABLES)} tables, "
        f"{len(EXPECTED_INDEXES)}/{len(EXPECTED_INDEXES)} indexes "
        f"({hnsw_count} HNSW, {gin_count} GIN)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
