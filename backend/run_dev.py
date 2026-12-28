"""Windows-safe local development launcher using SelectorEventLoop for psycopg3."""

from __future__ import annotations

import argparse
import sys

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CrossRef FastAPI dev server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload on file changes")
    args = parser.parse_args()

    loop_opt = "backend.db.pool:create_selector_event_loop" if sys.platform == "win32" else "auto"
    config = uvicorn.Config(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        loop=loop_opt,
    )
    uvicorn.Server(config).run()


if __name__ == "__main__":
    main()
