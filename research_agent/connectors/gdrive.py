"""Google Drive, read-only: the Google Docs, PDFs and text files the user picks for a job.

Files are picked one by one, never matched automatically: in a Drive full of long documents a
keyword search catches files that have nothing to do with the question, and their text would go
to the model provider.

Sign-in is the OAuth web flow in api/connectors.py, with the drive.readonly scope only. The
access token lasts an hour, so the refresh token (encrypted in the vault) renews it.
"""

from __future__ import annotations

import json
import time

import httpx

from research_agent.connectors.base import AuthType, ConnectorError, Credentials, Document, Item, plain
from research_agent.connectors.postgres import search_terms
from research_agent.connectors.uploads import pages_markdown, pdf_pages
from research_agent.resilience import with_retry

SCOPE = "https://www.googleapis.com/auth/drive.readonly"
TOKEN_URL = "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com/drive/v3/files"
GOOGLE_DOC = "application/vnd.google-apps.document"
READABLE = (GOOGLE_DOC, "application/pdf", "text/plain", "text/markdown")
MAX_FILE_BYTES = 20 * 1024 * 1024
FIELDS = "id,name,mimeType,modifiedTime"


def link(file_id: str) -> str:
    return f"https://drive.google.com/open?id={file_id}"


class GoogleDriveConnector:
    id = "gdrive"
    label = "Google Drive"
    auth_type: AuthType = "oauth2"
    picked = True

    def __init__(self, client_id: str, client_secret: str, max_chars: int, timeout_s: float = 20.0, transport=None):
        self.client_id, self.client_secret, self.max_chars = client_id, client_secret, max_chars
        self._http = httpx.Client(timeout=timeout_s, transport=transport)

    def refresh(self, creds: Credentials) -> Credentials | None:
        """New credentials when the access token is about to expire, else None."""
        if creds.get("expires_at", 0) > time.time() + 60:
            return None
        resp = self._post_token(
            {
                "grant_type": "refresh_token",
                "refresh_token": creds.get("refresh_token", ""),
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            }
        )
        if resp.status_code in (400, 401):  # revoked, or the consent expired
            raise ConnectorError("Google Drive access has expired; connect it again")
        resp.raise_for_status()
        new = resp.json()
        return {**creds, "access_token": new["access_token"], "expires_at": time.time() + new.get("expires_in", 3600)}

    @with_retry(max_attempts=3)
    def _post_token(self, data: dict) -> httpx.Response:
        resp = self._http.post(TOKEN_URL, data=data)
        if resp.status_code == 429 or resp.status_code >= 500:
            resp.raise_for_status()
        return resp

    @with_retry(max_attempts=3)
    def _get(self, creds: Credentials, url: str, params: dict) -> bytes:
        headers = {"Authorization": f"Bearer {creds['access_token']}"}
        with self._http.stream("GET", url, params=params, headers=headers) as resp:
            resp.raise_for_status()
            body = b""
            for part in resp.iter_bytes():
                body += part
                if len(body) > MAX_FILE_BYTES:
                    raise ConnectorError("a Drive file is too large to read")
            return body

    def _files(self, creds: Credentials, url: str, params: dict) -> dict:
        try:
            return json.loads(self._get(creds, url, params))
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403, 404):
                raise ConnectorError("a Google Drive file can't be opened; it may be deleted or not shared") from None
            raise

    def search_files(self, creds: Credentials, text: str, limit: int = 20) -> list[dict]:
        """For the picker: readable files matching by name or content, or the newest ones."""
        condition = f"trashed = false and ({' or '.join(f"mimeType = '{m}'" for m in READABLE)})"
        params = {"pageSize": limit, "fields": f"files({FIELDS})"}
        terms = search_terms([text])  # bare words, so nothing can break out of Drive's query language
        if terms:
            name = " and ".join(f"name contains '{t}'" for t in terms)
            condition = f"(({name}) or fullText contains '{' '.join(terms)}') and {condition}"
        elif text.strip():
            return []
        else:
            params["orderBy"] = "modifiedTime desc"  # Drive can't combine this with a text search
        found = self._files(creds, API, {"q": condition, **params}).get("files", [])
        return [{"id": f["id"], "name": f["name"], "modified_at": f.get("modifiedTime")} for f in found]

    def list_items(self, creds: Credentials, query: str, limit: int) -> list[Item]:
        return [Item(id=i, title="Google Drive file", url=link(i)) for i in creds["ids"]]

    def fetch(self, creds: Credentials, item: Item) -> Document:
        if item.id not in creds["ids"]:
            raise ConnectorError("that Google Drive file wasn't picked for this job")
        meta = self._files(creds, f"{API}/{item.id}", {"fields": FIELDS})
        mime, name = meta["mimeType"], meta["name"]
        if mime not in READABLE:
            raise ConnectorError(f"{name} isn't a Google Doc, PDF or text file")
        cut = False
        if mime == GOOGLE_DOC:
            raw = self._get(creds, f"{API}/{item.id}/export", {"mimeType": "text/plain"})
        else:
            raw = self._get(creds, f"{API}/{item.id}", {"alt": "media"})
        if mime == "application/pdf":
            text, cut = pages_markdown(pdf_pages(raw), self.max_chars)
        else:
            text = plain(raw.decode("utf-8-sig", errors="replace").replace("\x00", ""))
            text, cut = text[: self.max_chars], len(text) > self.max_chars
        return Document(
            id=item.id,
            title=name,
            text=text,
            url=item.url,
            mime=mime,
            modified_at=meta.get("modifiedTime"),
            metadata={"truncated": cut},
        )

    def revoke(self, creds: Credentials) -> None:
        """Best effort: also withdraws the app's access on Google's side."""
        token = creds.get("refresh_token") or creds.get("access_token")
        self._http.post("https://oauth2.googleapis.com/revoke", data={"token": token})
