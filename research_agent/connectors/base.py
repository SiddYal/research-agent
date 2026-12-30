from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

AuthType = Literal["none", "oauth2", "db"]
Credentials = dict[str, Any]


class ConnectorError(RuntimeError):
    """A connector couldn't do its job. The message is shown to the user: no secrets in it."""


class Item(BaseModel):
    """Something a connector found for a query, not yet read."""

    id: str
    title: str
    url: str = ""
    mime: str = ""
    modified_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    id: str
    title: str
    text: str  # Markdown; headings such as "# Page 4" become the location in citations
    url: str = ""
    mime: str = "text/plain"
    modified_at: datetime | None = None
    source_kind: str = ""  # the connector's id
    metadata: dict[str, Any] = Field(default_factory=dict)


class Connector(Protocol):
    """Searches for each query by default. One with `picked = True` instead reads exactly the
    items the user chose for the job, whose ids arrive in creds["ids"]."""

    id: str
    label: str
    auth_type: AuthType

    def list_items(self, creds: Credentials, query: str, limit: int) -> list[Item]: ...

    def fetch(self, creds: Credentials, item: Item) -> Document: ...


def plain(text: str) -> str:
    """Escapes line-leading # so a document's own text can't pose as a location heading."""
    return "\n".join("\\" + line if line.lstrip().startswith("#") else line for line in text.splitlines())
