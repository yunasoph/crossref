"""Phase 1 API endpoint tests (health, CORS, R2 presigning, workspaces)."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest
from httpx import ASGITransport, AsyncClient

from backend.config import Settings
from backend.main import create_app
from backend.tests.conftest import FakeWorkspaceRepository


async def test_health_cold_start_and_cors(client: AsyncClient) -> None:
    first = await client.get("/api/v1/health")
    assert first.status_code == 200
    body1 = first.json()
    assert body1["status"] == "ok"
    assert body1["db_connected"] is True
    assert body1["db_status"] == "connected"
    assert body1["pgvector_installed"] is True
    assert body1["storage_configured"] is True
    assert body1["r2_configured"] is True
    assert isinstance(body1["onnx_ready"], bool)
    assert body1["cold_start"] is True
    assert body1["db_latency_ms"] is not None

    second = await client.get("/api/v1/health")
    assert second.status_code == 200
    assert second.json()["cold_start"] is False

    preflight = await client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"


async def test_health_degraded_when_unconfigured(unconfigured_settings: Settings) -> None:
    fake_repo = FakeWorkspaceRepository()
    app = create_app(unconfigured_settings, repository=fake_repo)  # type: ignore[arg-type]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        res = await ac.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "degraded"
    assert body["db_connected"] is False
    assert body["db_status"] == "unconfigured"
    assert body["storage_configured"] is False
    assert body["r2_configured"] is False


async def test_health_degraded_when_db_errors(configured_settings: Settings) -> None:
    failing_repo = FakeWorkspaceRepository(db_healthy=False)
    app = create_app(configured_settings, repository=failing_repo)  # type: ignore[arg-type]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        res = await ac.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "degraded"
    assert body["db_connected"] is False
    assert body["db_status"] == "error"


async def test_presign_upload_valid_video_and_pdf(client: AsyncClient) -> None:
    video_res = await client.post(
        "/api/v1/uploads/presign",
        json={
            "filename": "../talks/My System Design Talk.mp4",
            "content_type": "video/mp4",
            "file_size_bytes": 1024 * 1024,
        },
    )
    assert video_res.status_code == 200
    vbody = video_res.json()
    assert vbody["upload_kind"] == "video"
    assert vbody["object_key"].startswith("uploads/video/")
    assert ".." not in vbody["object_key"]
    assert vbody["public_url"].startswith(
        "https://br-test.storage.c-1.us-east-1.aws.neon.tech/crossref-test/uploads/video/"
    )
    assert vbody["required_headers"] == {"Content-Type": "video/mp4"}

    parsed = urlparse(vbody["upload_url"])
    assert parsed.netloc == "br-test.storage.c-1.us-east-1.aws.neon.tech"
    assert parsed.path.startswith("/crossref-test/uploads/video/")
    qs = parse_qs(parsed.query)
    assert qs.get("X-Amz-Algorithm") == ["AWS4-HMAC-SHA256"]

    pdf_res = await client.post(
        "/api/v1/uploads/presign",
        json={
            "filename": "lecture-slides.pdf",
            "content_type": "application/pdf",
            "upload_kind": "pdf",
            "file_size_bytes": 5 * 1024 * 1024,
        },
    )
    assert pdf_res.status_code == 200
    assert pdf_res.json()["upload_kind"] == "pdf"
    assert pdf_res.json()["max_bytes"] == 50 * 1024 * 1024


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"filename": "notes.txt", "content_type": "text/plain"}, 422),
        (
            {
                "filename": "slides.pdf",
                "content_type": "application/pdf",
                "upload_kind": "video",
            },
            422,
        ),
        (
            {
                "filename": "huge.pdf",
                "content_type": "application/pdf",
                "file_size_bytes": 51 * 1024 * 1024,
            },
            413,
        ),
    ],
)
async def test_presign_upload_validation(
    client: AsyncClient,
    payload: dict[str, object],
    expected_status: int,
) -> None:
    res = await client.post("/api/v1/uploads/presign", json=payload)
    assert res.status_code == expected_status


async def test_presign_upload_503_when_unconfigured(unconfigured_settings: Settings) -> None:
    fake_repo = FakeWorkspaceRepository()
    app = create_app(unconfigured_settings, repository=fake_repo)  # type: ignore[arg-type]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        res = await ac.post(
            "/api/v1/uploads/presign",
            json={"filename": "slides.pdf", "content_type": "application/pdf"},
        )
    assert res.status_code == 503


async def test_workspaces_create_list_detail_and_slug_collision(client: AsyncClient) -> None:
    empty_res = await client.get("/api/v1/workspaces")
    assert empty_res.status_code == 200
    assert empty_res.json() == {"workspaces": [], "total": 0}

    create1 = await client.post(
        "/api/v1/workspaces",
        json={
            "title": "Resilient API Clients",
            "video_url": "https://www.youtube.com/watch?v=abc123",
            "pdf_url": "https://pub-test.r2.dev/uploads/pdf/slides.pdf",
            "repo_url": "https://github.com/example/resilient-client",
        },
    )
    assert create1.status_code == 202
    c1 = create1.json()
    assert c1["job_id"]
    ws1 = c1["workspace"]
    assert ws1["slug"] == "resilient-api-clients"
    assert ws1["status"] == "QUEUED"
    assert ws1["video_source_type"] == "youtube"
    assert ws1["latest_job"]["status"] == "QUEUED"
    assert ws1["latest_job"]["id"] == c1["job_id"]
    assert {c["source_type"] for c in ws1["companions"]} == {"pdf", "github"}

    # Duplicate title should generate a collision-safe slug suffix.
    create2 = await client.post(
        "/api/v1/workspaces",
        json={
            "title": "Resilient API Clients",
            "video_url": "https://pub-test.r2.dev/uploads/video/talk.mp4",
        },
    )
    assert create2.status_code == 202
    ws2 = create2.json()["workspace"]
    assert ws2["slug"] == "resilient-api-clients-2"
    assert ws2["video_source_type"] == "r2_upload"

    list_res = await client.get("/api/v1/workspaces")
    assert list_res.status_code == 200
    lbody = list_res.json()
    assert lbody["total"] == 2
    assert {w["slug"] for w in lbody["workspaces"]} == {
        "resilient-api-clients",
        "resilient-api-clients-2",
    }

    detail_res = await client.get("/api/v1/workspaces/resilient-api-clients")
    assert detail_res.status_code == 200
    assert detail_res.json()["slug"] == "resilient-api-clients"

    missing_res = await client.get("/api/v1/workspaces/does-not-exist")
    assert missing_res.status_code == 404


def test_private_bucket_presigned_read_url(configured_settings: Settings) -> None:
    from backend.storage.s3 import S3ObjectStorage

    private_cfg = configured_settings.model_copy(update={"s3_sign_read_urls": True})
    storage = S3ObjectStorage(private_cfg)
    raw_url = (
        "https://br-test.storage.c-1.us-east-1.aws.neon.tech/"
        "crossref-test/workspaces/abc/frames/frame_000.webp"
    )
    signed = storage.resolve_read_url(raw_url)
    parsed = urlparse(signed)
    assert parsed.netloc == "br-test.storage.c-1.us-east-1.aws.neon.tech"
    assert parsed.path == "/crossref-test/workspaces/abc/frames/frame_000.webp"
    assert parse_qs(parsed.query).get("X-Amz-Algorithm") == ["AWS4-HMAC-SHA256"]


def test_create_selector_event_loop_returns_selector_loop() -> None:
    import asyncio

    from backend.db.pool import create_selector_event_loop

    loop = create_selector_event_loop()
    try:
        assert isinstance(loop, asyncio.SelectorEventLoop)
    finally:
        loop.close()
