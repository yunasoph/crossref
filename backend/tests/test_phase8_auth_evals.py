"""Phase 8 tests: optional accounts, private workspace isolation, delete, and evals readout."""

from __future__ import annotations

from httpx import AsyncClient

from backend.tests.conftest import FakeWorkspaceRepository


async def test_auth_signup_login_me_logout_lifecycle(client: AsyncClient) -> None:
    guest_me = await client.get("/api/v1/auth/me")
    assert guest_me.status_code == 200
    assert guest_me.json() == {"authenticated": False, "user": None}

    signup_res = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "Alex@Example.com",
            "display_name": "Alex Rivera",
            "password": "strong-password-123",
        },
    )
    assert signup_res.status_code == 201
    signup_data = signup_res.json()
    token = signup_data["token"]
    assert token.startswith("crs_")
    assert signup_data["user"]["email"] == "alex@example.com"
    assert signup_data["user"]["display_name"] == "Alex Rivera"

    dup_res = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "alex@example.com",
            "display_name": "Duplicate Alex",
            "password": "strong-password-123",
        },
    )
    assert dup_res.status_code == 409

    bad_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "alex@example.com", "password": "wrong-password"},
    )
    assert bad_login.status_code == 401

    good_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "alex@example.com", "password": "strong-password-123"},
    )
    assert good_login.status_code == 200
    login_token = good_login.json()["token"]

    me_res = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {login_token}"},
    )
    assert me_res.status_code == 200
    assert me_res.json()["authenticated"] is True
    assert me_res.json()["user"]["email"] == "alex@example.com"

    logout_res = await client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {login_token}"},
    )
    assert logout_res.status_code == 204

    after_logout = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {login_token}"},
    )
    assert after_logout.status_code == 200
    assert after_logout.json()["authenticated"] is False


async def test_private_workspace_isolation_and_public_demo_access(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
) -> None:
    # Create a public showcase workspace visible to everyone with zero login.
    await fake_repo.create_workspace_with_job(
        title="Public Raft Demo",
        description="Showcase demo",
        requested_slug="public-raft",
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=vYp4LYbnnW8",
        companions=[],
        is_public_demo=True,
    )

    # Sign up two separate users.
    user_a = (
        await client.post(
            "/api/v1/auth/signup",
            json={"email": "a@example.com", "display_name": "User A", "password": "password-aaa"},
        )
    ).json()
    user_b = (
        await client.post(
            "/api/v1/auth/signup",
            json={"email": "b@example.com", "display_name": "User B", "password": "password-bbb"},
        )
    ).json()
    headers_a = {"Authorization": f"Bearer {user_a['token']}"}
    headers_b = {"Authorization": f"Bearer {user_b['token']}"}

    # User A creates a private workspace.
    created = await client.post(
        "/api/v1/workspaces",
        headers=headers_a,
        json={
            "title": "User A Private Talk",
            "slug": "user-a-private",
            "video_url": "https://www.youtube.com/watch?v=FU4WlwfS3G0",
        },
    )
    assert created.status_code == 202
    assert created.json()["workspace"]["owner_scope"] == "personal"
    assert created.json()["workspace"]["can_delete"] is True

    # Guest sees ONLY the public showcase workspace and gets 404 on User A's private workspace.
    guest_list = (await client.get("/api/v1/workspaces")).json()["workspaces"]
    assert [w["slug"] for w in guest_list] == ["public-raft"]
    assert guest_list[0]["owner_scope"] == "showcase"
    assert (await client.get("/api/v1/workspaces/user-a-private")).status_code == 404
    assert (await client.get("/api/v1/workspaces/user-a-private/timeline")).status_code == 404
    assert (
        await client.post("/api/v1/workspaces/user-a-private/search", json={"query": "raft"})
    ).status_code == 404

    # User B also cannot see, read, or delete User A's workspace.
    b_list = (await client.get("/api/v1/workspaces", headers=headers_b)).json()["workspaces"]
    assert [w["slug"] for w in b_list] == ["public-raft"]
    assert (
        await client.get("/api/v1/workspaces/user-a-private", headers=headers_b)
    ).status_code == 404
    assert (
        await client.delete("/api/v1/workspaces/user-a-private", headers=headers_b)
    ).status_code == 404

    # User A sees personal workspace first, then public showcase.
    a_list = (await client.get("/api/v1/workspaces", headers=headers_a)).json()["workspaces"]
    assert [w["slug"] for w in a_list] == ["user-a-private", "public-raft"]
    assert a_list[0]["owner_scope"] == "personal"
    assert a_list[1]["owner_scope"] == "showcase"

    # Nobody can delete a public demo.
    assert (
        await client.delete("/api/v1/workspaces/public-raft", headers=headers_a)
    ).status_code == 403
    assert (await client.delete("/api/v1/workspaces/user-a-private")).status_code == 401

    # Owner deletes their private workspace cleanly.
    assert (
        await client.delete("/api/v1/workspaces/user-a-private", headers=headers_a)
    ).status_code == 204
    assert (
        await client.get("/api/v1/workspaces/user-a-private", headers=headers_a)
    ).status_code == 404


async def test_latest_evals_endpoint(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
) -> None:
    empty_res = await client.get("/api/v1/evals/latest")
    assert empty_res.status_code == 200
    assert empty_res.json() == {"run_label": None, "runs": []}

    await fake_repo.insert_eval_run(
        run_label="phase8-v1",
        retrieval_mode="vector_only",
        dataset_size=60,
        recall_at_5=0.72,
        visual_recall_at_5=0.40,
        mrr_at_10=0.58,
        p95_latency_ms=48.5,
    )
    await fake_repo.insert_eval_run(
        run_label="phase8-v1",
        retrieval_mode="hybrid_rrf_rerank",
        dataset_size=60,
        recall_at_5=0.95,
        visual_recall_at_5=0.93,
        mrr_at_10=0.88,
        p95_latency_ms=142.3,
        copilot_block1_faithfulness=0.97,
        avg_cost_per_hour_usd=0.016,
    )

    res = await client.get("/api/v1/evals/latest")
    assert res.status_code == 200
    data = res.json()
    assert data["run_label"] == "phase8-v1"
    assert [r["retrieval_mode"] for r in data["runs"]] == ["vector_only", "hybrid_rrf_rerank"]
    assert data["runs"][1]["recall_at_5"] == 0.95
    assert data["runs"][1]["copilot_block1_faithfulness"] == 0.97
