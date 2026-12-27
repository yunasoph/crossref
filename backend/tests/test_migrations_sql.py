"""Verify SQL migration completeness against spec Section 4."""

from __future__ import annotations

import re
from pathlib import Path

from backend.db.migrate import EXPECTED_INDEXES, EXPECTED_TABLES

MIGRATION_PATH = Path(__file__).resolve().parents[1] / "db" / "migrations" / "001_init.sql"


def test_init_migration_extensions_tables_and_indexes() -> None:
    sql = MIGRATION_PATH.read_text(encoding="utf-8")
    sql_lower = sql.lower()

    assert "create extension if not exists vector;" in sql_lower
    assert "create extension if not exists pgcrypto;" in sql_lower

    found_tables = set(
        re.findall(r"create\s+table\s+if\s+not\s+exists\s+([a-z0-9_]+)\s*\(", sql_lower)
    )
    assert set(EXPECTED_TABLES) == found_tables
    assert len(found_tables) == 11

    index_matches = re.findall(
        r"create\s+index\s+if\s+not\s+exists\s+([a-z0-9_]+)\s+on\s+([^;]+);",
        sql_lower,
    )
    found_indexes = {name for name, _ in index_matches}
    assert set(EXPECTED_INDEXES) == found_indexes
    assert len(found_indexes) == 16

    hnsw_indexes = [name for name, body in index_matches if "using hnsw" in body]
    gin_indexes = [name for name, body in index_matches if "using gin" in body]
    assert len(hnsw_indexes) == 4
    assert len(gin_indexes) == 3
