"""Personal API tokens for the MCP server: shown once, stored only as a SHA-256 hash.

A plain hash is enough here, unlike for passwords: tokens are 256 random bits, so there is
nothing to guess.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime

from sqlalchemy import delete, func, select

from research_agent.api.auth import AuthUser
from research_agent.db import ApiToken, User, session_scope

PREFIX = "ra_"
MAX_PER_USER = 10


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create(user_id: int, name: str) -> dict:
    token = PREFIX + secrets.token_urlsafe(32)
    with session_scope() as s:
        count = s.scalar(select(func.count()).select_from(ApiToken).where(ApiToken.user_id == user_id)) or 0
        if count >= MAX_PER_USER:
            raise ValueError(f"you already have {count} tokens; revoke one first")
        row = ApiToken(user_id=user_id, token_hash=_hash(token), name=name)
        s.add(row)
        s.flush()
        return {"id": row.id, "name": row.name, "token": token}


def listing(user_id: int) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(ApiToken).where(ApiToken.user_id == user_id).order_by(ApiToken.id))
        return [{"id": r.id, "name": r.name, "created_at": r.created_at, "last_used": r.last_used} for r in rows]


def revoke(user_id: int, token_id: int) -> bool:
    with session_scope() as s:
        q = delete(ApiToken).where(ApiToken.id == token_id, ApiToken.user_id == user_id)
        return s.execute(q).rowcount > 0  # type: ignore[attr-defined]


def user_for(token: str) -> AuthUser | None:
    if not token.startswith(PREFIX):
        return None
    with session_scope() as s:
        row = s.scalar(select(ApiToken).where(ApiToken.token_hash == _hash(token)))
        user = s.get(User, row.user_id) if row else None
        if row is None or user is None:
            return None
        row.last_used = datetime.now(UTC)
        return AuthUser(user.id, user.login, local=user.github_id is None)
