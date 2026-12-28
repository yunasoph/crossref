"""Verify SQL migration completeness against spec Section 4 and Phase 8 auth migration."""

from __future__ import annotations

import re
from pathlib import Path

from backend.db.migrate import EXPECTED_INDEXES, EXPECTED_TABLES

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "db" / "migrations"
INIT_MIGRATION_PATH = MIGRATIONS_DIR / "001_init.sql"


def test_init_migration_extensions_tables_and_indexes() -> None:
    sql = INIT_MIGRATION_PATH.read_text(encoding="utf-8")
    sql_lower = sql.lower()

    assert "create extension if not exists vector;" in sql_lower
    assert "create extension if not exists pgcrypto;" in sql_lower

    init_tables = set(
        re.findall(r"create\s+table\s+if\s+not\s+exists\s+([a-z0-9_]+)\s*\(", sql_lower)
    )
    assert len(init_tables) == 11

    init_indexes = re.findall(
        r"create\s+index\s+if\s+not\s+exists\s+([a-z0-9_]+)\s+on\s+([^;]+);",
        sql_lower,
    )
    assert len(init_indexes) == 16

    hnsw_indexes = [name for name, body in init_indexes if "using hnsw" in body]
    gin_indexes = [name for name, body in init_indexes if "using gin" in body]
    assert len(hnsw_indexes) == 4
    assert len(gin_indexes) == 3

    # Verify all migrations combined match EXPECTED_TABLES (13) and EXPECTED_INDEXES (18).
    combined_lower = "\n".join(
        p.read_text(encoding="utf-8").lower() for p in sorted(MIGRATIONS_DIR.glob("*.sql"))
    )
    all_tables = set(
        re.findall(r"create\s+table\s+if\s+not\s+exists\s+([a-z0-9_]+)\s*\(", combined_lower)
    )
    all_indexes = {
        name
        for name, _ in re.findall(
            r"create\s+index\s+if\s+not\s+exists\s+([a-z0-9_]+)\s+on\s+([^;]+);",
            combined_lower,
        )
    }
    assert set(EXPECTED_TABLES) == all_tables
    assert len(all_tables) == 13
    assert set(EXPECTED_INDEXES) == all_indexes
    assert len(all_indexes) == 18
