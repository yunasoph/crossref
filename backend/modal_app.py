"""Modal serverless entrypoint for the CrossRef FastAPI gateway and workers."""

from __future__ import annotations

import modal

app = modal.App("crossref")

api_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi>=0.115.0,<1.0.0",
        "psycopg[binary,pool]>=3.2.0,<4.0.0",
        "pydantic>=2.9.0,<3.0.0",
        "pydantic-settings>=2.6.0,<3.0.0",
        "boto3>=1.35.0,<2.0.0",
    )
    .add_local_python_source("backend")
)


@app.function(
    image=api_image,
    scaledown_window=60,
    secrets=[modal.Secret.from_name("crossref-env")],
)
@modal.asgi_app()
def fastapi_app() -> object:
    """Serve the CrossRef FastAPI gateway on a CPU container with 60s scaledown."""
    from backend.main import create_app

    return create_app()


# Phase 2 & Phase 3 async pipeline workers (Whisper T4, BGE T4, Qwen2.5-VL + SigLIP L4)
# will be registered here with min_containers=0 strictly enforced for $0 idle cost.
