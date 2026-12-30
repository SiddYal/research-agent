"""The connectors, uploads and tokens API, and the agent as an MCP server."""

from __future__ import annotations

import socket
import threading
import time

import anyio
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from research_agent.api import connections, tokens
from research_agent.connectors.postgres import PostgresConnector
from research_agent.db import ApiToken, session_scope
from tests.test_auth import QUESTION, alice, app, bob, github_mode, start_job, svc  # noqa: F401  (fixtures)
from tests.test_connectors import make_pdf


def upload(client, name="notes.pdf", data=None):
    return client.post("/uploads", files={"file": (name, data or make_pdf(["Some text here"]), "application/pdf")})


def test_uploads_belong_to_their_user(alice, bob):  # noqa: F811
    r = upload(alice)
    assert r.status_code == 201 and r.json()["pages"] == 1
    uid = r.json()["id"]
    assert uid in [u["id"] for u in alice.get("/uploads").json()] and bob.get("/uploads").json() == []
    assert bob.delete(f"/uploads/{uid}").status_code == 404
    assert bob.post("/research", json={"question": QUESTION, "uploads": [uid]}).status_code == 422
    assert alice.delete(f"/uploads/{uid}").status_code == 200


def test_upload_limits(alice, monkeypatch, github_mode):  # noqa: F811
    assert upload(alice, data=b"not a pdf").status_code == 422
    monkeypatch.setattr(github_mode, "upload_max_mb", 0)
    assert upload(alice).status_code == 413


def test_postgres_connection_is_saved_encrypted_and_never_returned(alice, bob, monkeypatch):  # noqa: F811
    monkeypatch.setattr(PostgresConnector, "tables", lambda self, dsn: ["public.orders"])
    dsn = "postgresql://u:hunter2@db.example/x"
    body = {"connection_string": dsn, "tables": ["public.orders"]}
    assert alice.post("/connectors/postgres", json=body | {"tables": ["public.other"]}).status_code == 422
    r = alice.post("/connectors/postgres", json=body)
    assert r.status_code == 200 and "hunter2" not in r.text
    listing = alice.get("/connectors")
    assert "hunter2" not in listing.text
    assert next(c for c in listing.json() if c["id"] == "postgres")["connected"] is True
    assert next(c for c in bob.get("/connectors").json() if c["id"] == "postgres")["connected"] is False
    assert bob.delete("/connectors/postgres").status_code == 404
    assert alice.delete("/connectors/postgres").status_code == 200


def test_drive_callback_stores_a_refresh_token_only_for_the_user_who_started(alice, monkeypatch, svc):  # noqa: F811
    class FakeGoogle:
        scope = connections.SCOPE

        async def authorize_redirect(self, request, uri, **params):
            assert params == {"access_type": "offline", "prompt": "consent"}
            from fastapi.responses import RedirectResponse

            return RedirectResponse(str(uri))

        async def authorize_access_token(self, request):
            return {"access_token": "at", "refresh_token": "rt", "expires_in": 3600, "scope": self.scope}

    monkeypatch.setattr(connections, "google", FakeGoogle)
    # A callback nobody started (a forged link) connects nothing.
    r = alice.get("/connectors/gdrive/callback", follow_redirects=False)
    assert r.headers["location"] == "/?connect_error=gdrive"
    r = alice.get("/connectors/gdrive/authorize", follow_redirects=False)
    r = alice.get(r.headers["location"], follow_redirects=False)
    assert r.headers["location"] == "/?connected=gdrive"
    user = tokens.user_for(tokens.create(_id(alice), "t")["token"])
    assert svc.connectors.vault.load(user.id, "gdrive")["refresh_token"] == "rt"
    # Unticking the Drive permission on Google's page must not count as connected.
    monkeypatch.setattr(FakeGoogle, "scope", "openid")
    alice.get("/connectors/gdrive/authorize", follow_redirects=False)
    r = alice.get("/connectors/gdrive/callback", follow_redirects=False)
    assert r.headers["location"] == "/?connect_error=gdrive"


def _id(client) -> int:
    from research_agent.db import User

    with session_scope() as s:
        return s.scalar(select(User.id).where(User.login == client.get("/me").json()["user"]["login"]))


# ------------------------------------------------------------ MCP server


def new_token(client) -> str:
    return client.post("/tokens", json={"name": "laptop"}).json()["token"]


def rpc(client, token, tool, **args):
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}}
    headers = {"accept": "application/json, text/event-stream"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    return client.post("/mcp/", json=msg, headers=headers)


def test_tokens_are_stored_hashed_shown_once_and_revocable(alice, bob):  # noqa: F811
    token = new_token(alice)
    listing = alice.get("/tokens")
    assert token not in listing.text
    with session_scope() as s:
        assert token not in "".join(s.scalars(select(ApiToken.token_hash)))
    tid = listing.json()[-1]["id"]
    assert bob.delete(f"/tokens/{tid}").status_code == 404
    assert rpc(alice, token, "get_status", job_id="x").status_code == 200
    assert alice.delete(f"/tokens/{tid}").status_code == 200
    assert rpc(alice, token, "get_status", job_id="x").status_code == 401


def test_mcp_needs_a_token_and_the_session_cookie_is_not_one(alice):  # noqa: F811
    assert rpc(alice, None, "get_status", job_id="x").status_code == 401
    assert rpc(alice, "ra_wrong", "get_status", job_id="x").status_code == 401
    # And a token opens only /mcp, not the web API.
    token = new_token(alice)
    with TestClient(alice.app) as fresh:
        assert fresh.get("/research", headers={"authorization": f"Bearer {token}"}).status_code == 401


def test_mcp_users_only_reach_their_own_jobs_even_at_the_same_time(alice, bob):  # noqa: F811
    job_id, a, b = start_job(alice), new_token(alice), new_token(bob)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        got = list(
            pool.map(lambda i: rpc(alice, (a, b)[i % 2], "get_status", job_id=job_id).json()["result"], range(24))
        )
    assert not any(r.get("isError") for r in got[0::2])
    assert all(r["isError"] and "job not found" in r["content"][0]["text"] for r in got[1::2])


def test_mcp_applies_spend_caps_and_rate_limits(alice, svc, monkeypatch, github_mode):  # noqa: F811
    token = new_token(alice)
    monkeypatch.setattr(svc, "spent_today", lambda user_id=None: 0.0 if user_id is None else 9.0)
    r = rpc(alice, token, "start_research", question=QUESTION).json()["result"]
    assert r["isError"] and "daily limit" in r["content"][0]["text"]
    monkeypatch.setattr(svc, "spent_today", lambda user_id=None: 0.0)
    results = [rpc(alice, token, "start_research", question=QUESTION).json()["result"] for _ in range(6)]
    assert any("rate limit" in r["content"][0]["text"] for r in results if r.get("isError"))


@pytest.fixture
def live_server(app, alice):  # noqa: F811
    """The real app on a real port, for a real MCP client: (url, a token). The token is made
    first: starting the server replaces the /mcp app that alice's test client uses."""
    token = new_token(alice)
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    yield f"http://127.0.0.1:{port}", token
    server.should_exit = True
    thread.join(10)


def test_a_real_mcp_client_runs_a_research_job(live_server):
    from mcp import Client
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

    url, token = live_server

    async def session():
        http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
        async with Client(streamable_http_client(f"{url}/mcp/", http_client=http)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            started = (await c.call_tool("start_research", {"question": QUESTION})).structured_content
            with anyio.fail_after(20):
                while True:
                    status = (await c.call_tool("get_status", {"job_id": started["job_id"]})).structured_content
                    if status["status"] in ("completed", "failed"):
                        break
                    await anyio.sleep(0.1)
            report = await c.call_tool("get_report", {"job_id": started["job_id"]})
            return names, status, report.content[0].text

    names, status, report = anyio.run(session)
    assert names == {"start_research", "get_status", "get_report", "ask_followup"}
    assert status["status"] == "completed", status["error"]
    assert report.startswith("# ") and "## References" in report
