"""In-memory sliding-window IP rate limiter for custom ingestions and Copilot asks."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Request, status


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_sec: int


def extract_client_ip(request: Request) -> str:
    """Resolve client IP from X-Forwarded-For, X-Real-IP, or direct socket address."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first = forwarded.split(",", 1)[0].strip()
        if first:
            return first
    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip
    if request.client and request.client.host:
        return request.client.host
    return "127.0.0.1"


class SlidingWindowIpRateLimiter:
    """Thread-safe bounded sliding-window rate limiter keyed by (bucket, client_ip)."""

    def __init__(
        self,
        *,
        window_sec: float = 86400.0,
        max_keys: int = 10000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._window_sec = max(1.0, float(window_sec))
        self._max_keys = max(1, int(max_keys))
        self._clock = clock
        self._lock = threading.Lock()
        self._events: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()

    def enforce(
        self,
        request: Request,
        *,
        bucket: str,
        limit: int,
        enabled: bool = True,
        subject_key: str | None = None,
    ) -> RateLimitDecision:
        """Record one request for (bucket, subject_key or client_ip) or raise HTTP 429."""
        bounded_limit = max(1, int(limit))
        if not enabled:
            return RateLimitDecision(
                allowed=True,
                limit=bounded_limit,
                remaining=bounded_limit,
                retry_after_sec=0,
            )

        actor = subject_key.strip() if subject_key and subject_key.strip() else extract_client_ip(request)
        key = (bucket, actor)
        now = float(self._clock())
        cutoff = now - self._window_sec

        with self._lock:
            dq = self._events.get(key)
            if dq is None:
                dq = deque()
                self._events[key] = dq
            else:
                self._events.move_to_end(key)

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= bounded_limit:
                retry_after = max(1, int(math.ceil(self._window_sec - (now - dq[0]))))
                scope_label = "account" if (subject_key and subject_key.startswith("user:")) else "IP"
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        f"Rate limit exceeded for {bucket} ({bounded_limit}/day per {scope_label}). "
                        f"Retry after {retry_after}s."
                    ),
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(bounded_limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )

            dq.append(now)
            while len(self._events) > self._max_keys:
                self._events.popitem(last=False)
            remaining = bounded_limit - len(dq)

        return RateLimitDecision(
            allowed=True,
            limit=bounded_limit,
            remaining=remaining,
            retry_after_sec=0,
        )
