"""Sign-in, per-user isolation (IDOR), limits and CSRF checks, in GitHub mode.

Users sign in through the real /auth/callback route with GitHub's side stubbed, so every
request below carries a genuine signed session cookie, as it would in production.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import update

from research_agent.api import auth
from research_agent.config import get_settings
from research_agent.db import ResearchJob, session_scope
from research_agent.db.vectors import SqlVectorStore
from research_agent.llm import HashingEmbedder
from research_agent.nodes import Deps
from research_agent.service import ACTIVE, ResearchService
from tests.fakes import FakeFetcher, FakeLLM, FakeSearch

QUESTION = "What are the key facts about the Eiffel Tower?"


class FakeGitHub:
    """Stands in for Authlib's GitHub client: GitHub "approves" and returns this profile."""

    def __init__(self, profile: dict):
        self.profile = profile

    async def authorize_access_token(self, request):
        return {"access_token": "test-token"}

    async def get(self, path, token=None):
        return SimpleNamespace(json=lambda: self.profile)


@pytest.fixture
def github_mode(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "auth_mode", "github")
    monkeypatch.setattr(s, "github_client_id", "test-client-id")
    monkeypatch.setattr(s, "github_client_secret", "test-client-secret")
    return s


@pytest.fixture
def svc(settings):
    deps = Deps(
        llm=FakeLLM(),
        embedder=HashingEmbedder(settings.embedding_dim),
        store=SqlVectorStore(),
        search=FakeSearch(),
        fetcher=FakeFetcher(),
        settings=settings,
    )
    svc = ResearchService(settings, deps=deps, checkpointer=InMemorySaver())
    yield svc
    # Running and queued jobs reserve budget against the spend caps. Let this test's background
    # jobs finish, and close any it created but never ran, so nothing carries into the next test.
    svc.pool.shutdown(wait=True)
    with session_scope() as s:
        s.execute(update(ResearchJob).where(ResearchJob.status.in_(ACTIVE)).values(status="failed"))


@pytest.fixture
def app(svc, github_mode):
    from research_agent.api.main import app, limiter

    limiter.reset()
    app.state.service = svc
    yield app
    app.state.service = None


def sign_in(app, monkeypatch, github_id: int, login: str) -> TestClient:
    """A client signed in as this GitHub user, via the real callback route."""
    client = TestClient(app)
    client.__enter__()
    monkeypatch.setattr(auth, "github", lambda: FakeGitHub({"id": github_id, "login": login}))
    r = client.get("/auth/callback", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/", r.headers
    return client


@pytest.fixture
def alice(app, monkeypatch):
    c = sign_in(app, monkeypatch, 9001, "alice")
    yield c
    c.__exit__(None, None, None)


@pytest.fixture
def bob(app, monkeypatch):
    c = sign_in(app, monkeypatch, 9002, "bob")
    yield c
    c.__exit__(None, None, None)


@pytest.fixture
def anon(app):
    with TestClient(app) as c:
        yield c


def start_job(client) -> str:
    r = client.post("/research", json={"question": QUESTION})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    deadline = time.time() + 10
    while client.get(f"/research/{job_id}").json()["status"] != "awaiting_approval":
        assert time.time() < deadline, "job never reached approval"
        time.sleep(0.05)
    return job_id


# ------------------------------------------------------------- sign-in


def test_signed_out_visitors_get_401_on_research_but_public_routes_work(anon):
    assert anon.get("/me").json() == {"auth_mode": "github", "user": None}
    for method, path in [
        ("get", "/research"),
        ("post", "/research"),
        ("get", "/research/some-id"),
        ("post", "/research/some-id/approve"),
        ("post", "/research/some-id/resume"),
        ("post", "/research/some-id/followup"),
        ("get", "/research/some-id/report"),
    ]:
        kwargs = {"json": {"question": QUESTION}} if method == "post" else {}
        assert getattr(anon, method)(path, **kwargs).status_code == 401, (method, path)
    for path in ("/", "/health", "/models", "/examples"):
        assert anon.get(path).status_code == 200, path
    assert anon.get("/").headers["cache-control"] == "no-cache"  # never a stale page after an update


def test_login_sets_a_session_and_logout_ends_it(alice):
    assert alice.get("/me").json()["user"] == {"login": "alice", "local": False}
    assert alice.get("/research").status_code == 200
    assert alice.post("/auth/logout").status_code == 200
    assert alice.get("/me").json()["user"] is None
    assert alice.get("/research").status_code == 401


def test_allowlist_turns_away_other_github_accounts(app, monkeypatch, github_mode):
    monkeypatch.setattr(github_mode, "allowed_github_users", "Alice, carol")
    with TestClient(app) as c:
        monkeypatch.setattr(auth, "github", lambda: FakeGitHub({"id": 9003, "login": "mallory"}))
        r = c.get("/auth/callback", follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/?login_error=not_allowed"
        assert c.get("/me").json()["user"] is None
        monkeypatch.setattr(auth, "github", lambda: FakeGitHub({"id": 9001, "login": "alice"}))
        c.get("/auth/callback", follow_redirects=False)  # case-insensitive match
        assert c.get("/me").json()["user"]["login"] == "alice"


def test_github_mode_refuses_to_start_without_credentials(app, monkeypatch, github_mode):
    monkeypatch.setattr(github_mode, "github_client_secret", None)
    with pytest.raises(RuntimeError, match="GITHUB_CLIENT_SECRET"), TestClient(app):
        pass


# ------------------------------------------------------ isolation (IDOR)


def test_another_users_job_is_a_404_on_every_route(alice, bob):
    job_id = start_job(alice)
    assert alice.get(f"/research/{job_id}").status_code == 200

    missing = bob.get("/research/no-such-job")
    for method, path in [
        ("get", f"/research/{job_id}"),
        ("post", f"/research/{job_id}/approve"),
        ("post", f"/research/{job_id}/resume"),
        ("post", f"/research/{job_id}/followup"),
        ("get", f"/research/{job_id}/report"),
        ("get", f"/research/{job_id}/report?format=json"),
    ]:
        kwargs = {"json": {"approved": True, "question": QUESTION}} if method == "post" else {}
        r = getattr(bob, method)(path, **kwargs)
        # Indistinguishable from a job that doesn't exist, so ids reveal nothing.
        assert (r.status_code, r.json()) == (missing.status_code, missing.json()) == (404, {"detail": "job not found"})

    assert job_id in [j["job_id"] for j in alice.get("/research").json()]
    assert job_id not in [j["job_id"] for j in bob.get("/research").json()]
    # Bob's attempts changed nothing: the job is still waiting for Alice.
    assert alice.get(f"/research/{job_id}").json()["status"] == "awaiting_approval"


def test_jobs_from_before_sign_in_are_unreachable_when_signed_in(alice, svc):
    legacy = svc.create_job("A job created before sign-in existed")  # user_id NULL
    assert alice.get(f"/research/{legacy}").status_code == 404
    assert legacy not in [j["job_id"] for j in alice.get("/research").json()]


def test_local_mode_owns_jobs_from_before_sign_in(svc, monkeypatch):
    from research_agent.api.main import app

    monkeypatch.setattr(get_settings(), "auth_mode", "local")
    legacy = svc.create_job("Another job from before sign-in")
    app.state.service = svc
    with TestClient(app) as c:
        assert c.get("/me").json()["user"] == {"login": "local", "local": True}
        assert c.get(f"/research/{legacy}").status_code == 200
    app.state.service = None


# -------------------------------------------------------------- limits


def test_per_user_and_global_caps_trigger_independently(alice, svc, monkeypatch, github_mode):
    spend = {"global": 0.0, "user": 0.0}
    monkeypatch.setattr(svc, "spent_today", lambda user_id=None: spend["global" if user_id is None else "user"])

    spend["user"] = github_mode.user_daily_cost_cap_usd  # this user is at their limit
    r = alice.post("/research", json={"question": QUESTION})
    assert r.status_code == 429 and "your daily limit" in r.json()["detail"]

    spend.update(user=0.0, **{"global": github_mode.daily_cost_cap_usd})  # everyone is at the demo cap
    r = alice.post("/research", json={"question": QUESTION})
    assert r.status_code == 429 and "demo's daily spend cap" in r.json()["detail"]


def test_rate_limit_is_per_user_not_shared(alice, bob, svc, monkeypatch):
    monkeypatch.setattr(svc, "spent_today", lambda user_id=None: 0.0)
    payload = {"question": QUESTION, "auto_approve": True}
    codes = [alice.post("/research", json=payload).status_code for _ in range(6)]
    assert codes[:5] == [202] * 5 and codes[5] == 429
    assert bob.post("/research", json=payload).status_code == 202  # Bob has his own allowance


def test_jobs_record_their_owner(alice):
    from sqlalchemy import select

    from research_agent.db import User

    job_id = start_job(alice)
    with session_scope() as s:
        owner = s.get(ResearchJob, job_id).user_id
        alice_id = s.scalar(select(User.id).where(User.github_id == 9001))
    assert owner == alice_id is not None


# ---------------------------------------------------------------- CSRF


def test_cross_site_and_non_json_writes_are_refused(alice):
    r = alice.post("/research", json={"question": QUESTION}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    r = alice.post(
        "/research", content=f"question={QUESTION}", headers={"content-type": "application/x-www-form-urlencoded"}
    )
    assert r.status_code == 415
    # Same-origin requests (what the app's own page sends) are fine.
    r = alice.post("/research", json={"question": QUESTION}, headers={"origin": "http://testserver"})
    assert r.status_code == 202


def test_examples_are_public_and_slugs_cannot_escape(anon):
    examples = anon.get("/examples").json()
    assert len(examples) == 3 and all(x["evaluation"]["citation_coverage"] > 0 for x in examples)
    one = anon.get(f"/examples/{examples[0]['slug']}").json()
    assert one["report"].startswith("# ") and one["question"]
    assert anon.get("/examples/..%2F..%2FREADME").status_code == 404
    assert anon.get("/examples/not-an-example").status_code == 404
