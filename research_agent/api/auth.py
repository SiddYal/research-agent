"""Sign-in: GitHub OAuth, a signed session cookie, and the current-user dependency.

    GET  /auth/login      redirect to GitHub
    GET  /auth/callback   GitHub redirects back here; sets the session
    POST /auth/logout     clears the session
    GET  /me              {"auth_mode", "user"}; user is null when signed out

The session cookie holds only the user's id, signed with SESSION_SECRET. In local mode
(AUTH_MODE=local, the default without a GitHub client id) there is no sign-in: every
request is one built-in "local" user, who also owns the jobs from before sign-in existed.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse
from sqlalchemy import select

from research_agent.config import get_settings
from research_agent.db import User, session_scope
from research_agent.logging import get_logger

log = get_logger(__name__)
router = APIRouter()


@dataclass(frozen=True)
class AuthUser:
    id: int
    login: str
    local: bool = False  # the built-in local-mode user

    def owns(self, job_user_id: int | None) -> bool:
        """Jobs with no owner predate sign-in; only the local user may reach them."""
        return job_user_id == self.id or (self.local and job_user_id is None)


_local_lock = threading.Lock()
_local_user: AuthUser | None = None


def local_user() -> AuthUser:
    global _local_user
    with _local_lock:
        if _local_user is None:
            with session_scope() as s:
                row = s.scalar(select(User).where(User.github_id.is_(None), User.login == "local"))
                if row is None:
                    row = User(login="local")
                    s.add(row)
                    s.flush()
                _local_user = AuthUser(row.id, row.login, local=True)
        return _local_user


def optional_user(request: Request) -> AuthUser | None:
    if get_settings().resolved_auth_mode == "local":
        return local_user()
    user_id = request.session.get("user_id")
    if user_id is None:
        return None
    with session_scope() as s:
        row = s.get(User, user_id)
        return AuthUser(row.id, row.login) if row else None


def current_user(request: Request) -> AuthUser:
    user = optional_user(request)
    if user is None:
        raise HTTPException(401, "sign in with GitHub to do this")
    return user


_oauth: OAuth | None = None


def github() -> object:
    global _oauth
    settings = get_settings()
    if settings.resolved_auth_mode != "github":
        raise HTTPException(404, "sign-in is off: this server runs in local mode")
    if _oauth is None:
        _oauth = OAuth()
        _oauth.register(
            "github",
            client_id=settings.github_client_id,
            client_secret=settings.github_client_secret,
            access_token_url="https://github.com/login/oauth/access_token",
            authorize_url="https://github.com/login/oauth/authorize",
            api_base_url="https://api.github.com/",
            client_kwargs={"scope": ""},  # public profile only: id and login
        )
    return _oauth.github


@router.get("/auth/login", include_in_schema=False)
async def login(request: Request):
    return await github().authorize_redirect(request, request.url_for("auth_callback"))  # type: ignore[attr-defined]


@router.get("/auth/callback", name="auth_callback", include_in_schema=False)
async def callback(request: Request):
    client = github()
    try:
        token = await client.authorize_access_token(request)  # type: ignore[attr-defined]
        profile = (await client.get("user", token=token)).json()  # type: ignore[attr-defined]
    except OAuthError as e:
        log.warning("login_failed", error=str(e))
        return RedirectResponse("/?login_error=failed", status_code=303)

    github_id, login_name = int(profile["id"]), str(profile["login"])
    allowed = get_settings().allowed_logins
    if allowed is not None and login_name.lower() not in allowed:
        log.warning("login_not_allowed", login=login_name)
        return RedirectResponse("/?login_error=not_allowed", status_code=303)

    with session_scope() as s:
        user = s.scalar(select(User).where(User.github_id == github_id))
        if user is None:
            user = User(github_id=github_id, login=login_name)
            s.add(user)
        user.login = login_name  # GitHub logins can be renamed; the id is what's stable
        s.flush()
        user_id = user.id
    request.session.clear()  # a fresh session on every login (no session fixation)
    request.session["user_id"] = user_id
    log.info("login", user_id=user_id, login=login_name)
    return RedirectResponse("/", status_code=303)


@router.post("/auth/logout")
def logout(request: Request):
    request.session.clear()
    return {"signed_out": True}


@router.get("/me")
def me(request: Request):
    user = optional_user(request)
    return {
        "auth_mode": get_settings().resolved_auth_mode,
        "user": {"login": user.login, "local": user.local} if user else None,
    }
