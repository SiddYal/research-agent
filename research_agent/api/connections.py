"""Connectors, uploads and API tokens, all per user.

GET    /connectors                    what this server offers and what you've connected
POST   /connectors/postgres/tables    test a connection string and list its tables
POST   /connectors/postgres           save the connection and the tables to research
GET    /connectors/gdrive/authorize   connect Google Drive (read-only)
GET    /connectors/gdrive/files?q=    your files, to pick which ones a job may read
DELETE /connectors/{id}               disconnect and delete the saved credentials
GET/POST /uploads, DELETE /uploads/{id}
GET/POST /tokens,  DELETE /tokens/{id}
"""

from __future__ import annotations

import time
from typing import Annotated

import httpx
from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, Depends, HTTPException, Query, Request, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from research_agent.api import tokens
from research_agent.api.auth import AuthUser, current_user
from research_agent.config import get_settings
from research_agent.connectors import uploads
from research_agent.connectors.base import ConnectorError
from research_agent.connectors.gdrive import SCOPE, TOKEN_URL
from research_agent.connectors.hub import ConnectorHub
from research_agent.connectors.postgres import PostgresConnector
from research_agent.connectors.vault import Vault, forget
from research_agent.logging import get_logger

log = get_logger(__name__)
router = APIRouter()
CurrentUser = Annotated[AuthUser, Depends(current_user)]


def hub(request: Request) -> ConnectorHub:
    return request.app.state.service.connectors


Hub = Annotated[ConnectorHub, Depends(hub)]


def _vault(h: ConnectorHub) -> Vault:
    if h.vault is None:
        raise HTTPException(404, "this server can't store connections (VAULT_KEY isn't set)")
    return h.vault


@router.get("/connectors")
def list_connectors(user: CurrentUser, h: Hub):
    return h.status(user.id)


class PostgresTarget(BaseModel):
    connection_string: str = Field(max_length=2000)
    tables: list[str] = Field(default_factory=list, max_length=20)


def _postgres(h: ConnectorHub) -> PostgresConnector:
    try:
        return h.get("postgres")  # type: ignore[return-value]
    except ConnectorError as e:
        raise HTTPException(404, str(e)) from None


@router.post("/connectors/postgres/tables")
def postgres_tables(body: PostgresTarget, user: CurrentUser, h: Hub):
    try:
        return {"tables": _postgres(h).tables(body.connection_string)}
    except ConnectorError as e:
        raise HTTPException(422, str(e)) from None


@router.post("/connectors/postgres")
def connect_postgres(body: PostgresTarget, user: CurrentUser, h: Hub):
    pg, vault = _postgres(h), _vault(h)
    try:
        unknown = set(body.tables) - set(pg.tables(body.connection_string))
    except ConnectorError as e:
        raise HTTPException(422, str(e)) from None
    if not body.tables or unknown:
        raise HTTPException(422, f"pick tables from the database: {', '.join(sorted(unknown)) or 'none picked'}")
    vault.save(user.id, "postgres", {"dsn": body.connection_string, "tables": body.tables})
    return {"connected": True}


_google: OAuth | None = None


def google():
    global _google
    s = get_settings()
    if not (s.google_client_id and s.google_client_secret and s.vault_key):
        raise HTTPException(404, "Google Drive isn't set up on this server")
    if _google is None:
        _google = OAuth()
        _google.register(
            "google",
            client_id=s.google_client_id,
            client_secret=s.google_client_secret,
            authorize_url="https://accounts.google.com/o/oauth2/v2/auth",
            access_token_url=TOKEN_URL,
            client_kwargs={"scope": SCOPE, "code_challenge_method": "S256"},
        )
    return _google.google


@router.get("/connectors/gdrive/authorize", include_in_schema=False)
async def gdrive_authorize(request: Request, user: CurrentUser):
    request.session["gdrive_user"] = user.id
    # offline + consent: Google only sends a refresh token when consent is asked for again.
    return await google().authorize_redirect(
        request, request.url_for("gdrive_callback"), access_type="offline", prompt="consent"
    )


@router.get("/connectors/gdrive/callback", name="gdrive_callback", include_in_schema=False)
async def gdrive_callback(request: Request, user: CurrentUser, h: Hub):
    client = google()
    if request.session.pop("gdrive_user", None) != user.id:  # signed in as someone else meanwhile
        return RedirectResponse("/?connect_error=gdrive", status_code=303)
    try:
        token = await client.authorize_access_token(request)
    except OAuthError as e:
        log.warning("gdrive_connect_failed", error=e.error)
        return RedirectResponse("/?connect_error=gdrive", status_code=303)
    if SCOPE not in token.get("scope", "").split() or not token.get("refresh_token"):
        return RedirectResponse("/?connect_error=gdrive", status_code=303)
    creds = {
        "access_token": token["access_token"],
        "refresh_token": token["refresh_token"],
        "expires_at": time.time() + token.get("expires_in", 3600),
        "scope": SCOPE,
    }
    _vault(h).save(user.id, "gdrive", creds, scopes=SCOPE)
    return RedirectResponse("/?connected=gdrive", status_code=303)


@router.get("/connectors/gdrive/files")
def gdrive_files(user: CurrentUser, h: Hub, q: Annotated[str, Query(max_length=200)] = ""):
    try:
        drive = h.get("gdrive")
        return drive.search_files(h.credentials(user.id, drive), q)  # type: ignore[attr-defined]
    except ConnectorError as e:
        raise HTTPException(422, str(e)) from None
    except httpx.HTTPError as e:
        log.warning("gdrive_search_failed", error_type=type(e).__name__)
        raise HTTPException(502, "Google Drive didn't answer; try again") from None


@router.delete("/connectors/{connector_id}")
def disconnect(connector_id: str, user: CurrentUser, h: Hub):
    if h.vault:
        try:  # withdraw access on the provider's side too, when it can
            creds = h.vault.load(user.id, connector_id)
            revoke = getattr(h.get(connector_id), "revoke", None)
            if creds and revoke:
                revoke(creds)
        except Exception as e:
            log.warning("connector_revoke_failed", connector=connector_id, error_type=type(e).__name__)
    if not forget(user.id, connector_id):
        raise HTTPException(404, "not connected")
    return {"connected": False}


@router.get("/uploads")
def list_uploads(user: CurrentUser):
    return uploads.list_uploads(user.id)


@router.post("/uploads", status_code=201)
def upload(file: UploadFile, user: CurrentUser):
    s = get_settings()
    limit = s.upload_max_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"files can be up to {s.upload_max_mb} MB")
    try:
        return uploads.save_upload(user.id, file.filename or "document.pdf", data, s.upload_max_files)
    except ConnectorError as e:
        raise HTTPException(422, str(e)) from None


@router.delete("/uploads/{upload_id}")
def delete_upload(upload_id: str, user: CurrentUser):
    if not uploads.delete_upload(user.id, upload_id):
        raise HTTPException(404, "no such upload")
    return {"deleted": True}


class TokenRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


@router.get("/tokens")
def list_tokens(user: CurrentUser):
    return tokens.listing(user.id)


@router.post("/tokens", status_code=201)
def create_token(body: TokenRequest, user: CurrentUser):
    try:
        return tokens.create(user.id, body.name.strip() or "token")  # the only time it's shown
    except ValueError as e:
        raise HTTPException(409, str(e)) from None


@router.delete("/tokens/{token_id}")
def revoke_token(token_id: int, user: CurrentUser):
    if not tokens.revoke(user.id, token_id):
        raise HTTPException(404, "no such token")
    return {"revoked": True}
