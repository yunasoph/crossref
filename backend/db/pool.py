"""Async psycopg3 connection pool lifecycle tuned for Neon scale-to-zero."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


def ensure_windows_selector_event_loop() -> None:
    """Configure SelectorEventLoop on Windows so psycopg async mode works cleanly."""
    if sys.platform == "win32":
        policy = asyncio.get_event_loop_policy()
        selector_policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if selector_policy_cls is not None and not isinstance(policy, selector_policy_cls):
            asyncio.set_event_loop_policy(selector_policy_cls())


class DatabasePoolManager:
    """Manages a lazy AsyncConnectionPool that lets Neon scale to zero when idle."""

    def __init__(self, min_size: int = 0, max_size: int = 10, max_idle: float = 60.0) -> None:
        self._min_size = min_size
        self._max_size = max_size
        self._max_idle = max_idle
        self._pool: AsyncConnectionPool[AsyncConnection[dict[str, Any]]] | None = None

    @property
    def is_open(self) -> bool:
        return self._pool is not None

    async def open(self, database_url: str) -> None:
        """Open the connection pool if not already initialized."""
        if self._pool is not None:
            return
        pool: AsyncConnectionPool[AsyncConnection[dict[str, Any]]] = AsyncConnectionPool(
            conninfo=database_url,
            min_size=self._min_size,
            max_size=self._max_size,
            max_idle=self._max_idle,
            open=False,
            check=AsyncConnectionPool.check_connection,
            kwargs={
                "row_factory": dict_row,
                "autocommit": False,
                "prepare_threshold": None,
            },
        )
        await pool.open()
        self._pool = pool

    async def close(self) -> None:
        """Close the pool and release any open connections."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        """Yield a pooled async connection."""
        if self._pool is None:
            raise RuntimeError("Database connection pool is not initialized.")
        async with self._pool.connection() as conn:
            yield conn
