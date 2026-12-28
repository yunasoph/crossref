"""Async psycopg3 connection pool lifecycle tuned for Neon scale-to-zero."""

from __future__ import annotations

import asyncio
import selectors
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


def create_selector_event_loop() -> asyncio.AbstractEventLoop:
    """Create a SelectorEventLoop for uvicorn's loop factory on Windows."""
    return asyncio.SelectorEventLoop(selectors.SelectSelector())


def ensure_windows_selector_event_loop() -> None:
    """Configure SelectorEventLoop on Windows so psycopg async mode works cleanly."""
    if sys.platform == "win32":
        policy = asyncio.get_event_loop_policy()
        selector_policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if selector_policy_cls is not None and not isinstance(policy, selector_policy_cls):
            asyncio.set_event_loop_policy(selector_policy_cls())


class DatabasePoolManager:
    """Manages a lazy AsyncConnectionPool that lets Neon scale to zero when idle."""

    def __init__(
        self,
        min_size: int = 0,
        max_size: int = 10,
        max_idle: float = 60.0,
        idle_check_sec: float = 25.0,
    ) -> None:
        self._min_size = min_size
        self._max_size = max_size
        self._max_idle = max_idle
        self._idle_check_sec = max(0.0, float(idle_check_sec))
        self._pool: AsyncConnectionPool[AsyncConnection[dict[str, Any]]] | None = None
        self._last_verified: dict[int, float] = {}

    @property
    def is_open(self) -> bool:
        return self._pool is not None

    async def _configure_connection(self, conn: AsyncConnection[dict[str, Any]]) -> None:
        self._last_verified[id(conn)] = time.monotonic()

    async def _check_connection(self, conn: AsyncConnection[dict[str, Any]]) -> None:
        if conn.closed or conn.broken:
            self._last_verified.pop(id(conn), None)
            raise psycopg.OperationalError("Pooled connection is closed or broken.")
        last = self._last_verified.get(id(conn), 0.0)
        if (time.monotonic() - last) >= self._idle_check_sec:
            await AsyncConnectionPool.check_connection(conn)
            self._last_verified[id(conn)] = time.monotonic()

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
            configure=self._configure_connection,
            check=self._check_connection,
            kwargs={
                "row_factory": dict_row,
                "autocommit": True,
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
        self._last_verified.clear()

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        """Yield a pooled async connection."""
        if self._pool is None:
            raise RuntimeError("Database connection pool is not initialized.")
        async with self._pool.connection() as conn:
            try:
                yield conn
            except (psycopg.OperationalError, psycopg.InterfaceError):
                self._last_verified.pop(id(conn), None)
                raise
            else:
                self._last_verified[id(conn)] = time.monotonic()
