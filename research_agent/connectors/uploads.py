"""PDFs the user uploads. Text is extracted page by page, so citations can name the page."""

from __future__ import annotations

import io
import uuid

from pypdf import PdfReader
from sqlalchemy import delete, func, select

from research_agent.connectors.base import AuthType, ConnectorError, Credentials, Document, Item, plain
from research_agent.db import Upload, session_scope
from research_agent.logging import get_logger

log = get_logger(__name__)

MAX_PAGES = 500


def pdf_pages(data: bytes) -> list[str]:
    """The text of each page. Raises ConnectorError for anything that isn't a readable PDF."""
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise ConnectorError("that file isn't a PDF")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ConnectorError("that PDF is password-protected")
        if len(reader.pages) > MAX_PAGES:
            raise ConnectorError(f"that PDF has {len(reader.pages)} pages; the limit is {MAX_PAGES}")
        pages = [(p.extract_text() or "").replace("\x00", "").strip() for p in reader.pages]
    except ConnectorError:
        raise
    except Exception as e:  # pypdf raises many kinds of error on malformed files
        log.info("pdf_unreadable", error=repr(e)[:200])
        raise ConnectorError("that PDF couldn't be read; it may be damaged") from e
    if not any(pages):
        raise ConnectorError("no text found in that PDF; it may be a scan")
    return pages


def pages_markdown(pages: list[str], max_chars: int) -> tuple[str, bool]:
    """Pages under "# Page N" headings, whole pages only up to max_chars. (text, truncated)"""
    out: list[str] = []
    size = 0
    for n, text in enumerate(pages, 1):
        if not text:
            continue
        block = f"# Page {n}\n\n{plain(text)}"
        if out and size + len(block) > max_chars:
            return "\n\n".join(out), True
        out.append(block[:max_chars])
        size += len(block)
    return "\n\n".join(out), False


def save_upload(user_id: int, filename: str, data: bytes, max_files: int) -> dict:
    pages = pdf_pages(data)
    with session_scope() as s:
        count = s.scalar(select(func.count()).select_from(Upload).where(Upload.user_id == user_id)) or 0
        if count >= max_files:
            raise ConnectorError(f"you already have {count} uploads; delete one first")
        name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()[:255] or "document.pdf"
        row = Upload(id=str(uuid.uuid4()), user_id=user_id, filename=name, pages=pages)
        s.add(row)
        s.flush()
        return _summary(row)


def _summary(row: Upload) -> dict:
    return {"id": row.id, "filename": row.filename, "pages": len(row.pages), "created_at": row.created_at}


def list_uploads(user_id: int) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(Upload).where(Upload.user_id == user_id).order_by(Upload.created_at.desc()))
        return [_summary(r) for r in rows]


def delete_upload(user_id: int, upload_id: str) -> bool:
    with session_scope() as s:
        q = delete(Upload).where(Upload.id == upload_id, Upload.user_id == user_id)
        return s.execute(q).rowcount > 0  # type: ignore[attr-defined]


def owned(user_id: int, upload_ids: list[str]) -> bool:
    with session_scope() as s:
        found = s.scalars(select(Upload.id).where(Upload.user_id == user_id, Upload.id.in_(upload_ids)))
        return set(found) == set(upload_ids)


class UploadsConnector:
    """The files picked for a job. All of them are always read: the user chose them, and
    retrieval finds the relevant passages. `creds` carries the user id and the picked ids."""

    id = "uploads"
    label = "PDF uploads"
    auth_type: AuthType = "none"
    picked = True

    def __init__(self, max_chars: int):
        self.max_chars = max_chars

    def list_items(self, creds: Credentials, query: str, limit: int) -> list[Item]:
        with session_scope() as s:
            q = select(Upload.id, Upload.filename, Upload.created_at)
            q = q.where(Upload.user_id == creds["user_id"], Upload.id.in_(creds["ids"]))
            return [Item(id=i, title=name, url=f"upload:{i}", modified_at=at) for i, name, at in s.execute(q)]

    def fetch(self, creds: Credentials, item: Item) -> Document:
        with session_scope() as s:
            row = s.get(Upload, item.id)
            if row is None or row.user_id != creds["user_id"]:
                raise ConnectorError(f"{item.title} was deleted")
            text, cut = pages_markdown(row.pages, self.max_chars)
        return Document(**item.model_dump(exclude={"mime"}), mime="application/pdf", text=text).model_copy(
            update={"metadata": {"truncated": cut}}
        )
