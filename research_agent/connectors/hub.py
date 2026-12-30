"""Which connectors a user has, and the documents they return for a research pass."""

from __future__ import annotations

from dataclasses import dataclass

from research_agent.config import Settings
from research_agent.connectors import uploads
from research_agent.connectors.base import Connector, ConnectorError, Credentials, Document, Item
from research_agent.connectors.gdrive import GoogleDriveConnector
from research_agent.connectors.postgres import PostgresConnector
from research_agent.connectors.vault import Vault, connected
from research_agent.logging import get_logger

log = get_logger(__name__)


@dataclass
class Found:
    subquestion_id: str
    query: str
    connector: str
    document: Document


class ConnectorHub:
    def __init__(self, settings: Settings, connectors: list[Connector] | None = None):
        self.settings = settings
        self.vault = Vault(settings.vault_key) if settings.vault_key else None
        self._connectors = {c.id: c for c in (connectors if connectors is not None else self._configured())}

    def _configured(self) -> list[Connector]:
        s = self.settings
        on = {c.strip() for c in s.connectors_enabled.split(",")}
        out: list[Connector] = []
        if "uploads" in on:
            out.append(uploads.UploadsConnector(s.connector_max_chars))
        if "postgres" in on and self.vault:
            local = s.resolved_auth_mode == "local"  # your own machine may reach its own network
            out.append(PostgresConnector(allow_private=local, timeout_s=s.connector_timeout_s))
        if "gdrive" in on and self.vault and s.google_client_id and s.google_client_secret:
            out.append(
                GoogleDriveConnector(
                    s.google_client_id, s.google_client_secret, s.connector_max_chars, s.connector_timeout_s
                )
            )
        if s.mcp_servers:
            from research_agent.connectors.mcp_client import McpConnector

            for name, spec in s.mcp_servers.items():
                out.append(McpConnector(name, spec, s.connector_timeout_s, s.connector_max_chars))
        return out

    def get(self, connector_id: str) -> Connector:
        try:
            return self._connectors[connector_id]
        except KeyError:
            raise ConnectorError(f"the {connector_id!r} connector isn't available on this server") from None

    def status(self, user_id: int) -> list[dict]:
        have = connected(user_id)
        return [
            {
                "id": c.id,
                "label": c.label,
                "auth_type": c.auth_type,
                "picked": getattr(c, "picked", False),
                "connected": c.auth_type == "none" or c.id in have,
            }
            for c in self._connectors.values()
        ]

    def check(
        self, user_id: int, connector_ids: list[str], upload_ids: list[str], drive_files: list[str] | None = None
    ) -> None:
        """Refuses, before a job starts, anything this user can't actually research."""
        have = connected(user_id)
        for cid in connector_ids + (["gdrive"] if drive_files else []):
            c = self.get(cid)
            if cid in connector_ids and getattr(c, "picked", False):
                raise ConnectorError(f"pick files from {c.label} instead of naming the connector")
            if c.auth_type != "none" and cid not in have:
                raise ConnectorError(f"connect {c.label} first")
        if upload_ids:
            self.get("uploads")
            if not uploads.owned(user_id, upload_ids):
                raise ConnectorError("one of those uploads doesn't exist")

    def credentials(self, user_id: int, connector: Connector) -> Credentials:
        if connector.auth_type == "none":
            return {"user_id": user_id}
        creds = self.vault.load(user_id, connector.id) if self.vault else None
        if creds is None:
            raise ConnectorError(f"{connector.label} isn't connected")
        refresh = getattr(connector, "refresh", None)
        if refresh and (new := refresh(creds)):
            assert self.vault is not None
            self.vault.save(user_id, connector.id, new, scopes=new.get("scope"))
            creds = new
        return creds

    def find(
        self,
        user_id: int,
        connector_ids: list[str],
        picks: dict[str, list[str]],  # connector id -> the items picked from it
        queries: list[tuple[str, str]],  # (subquestion_id, query)
        seen: set[str],  # document urls the job already has
        errors: list[str],
    ) -> list[Found]:
        """Documents for these queries. One connector failing is reported, not fatal."""
        s = self.settings
        # Picked items first, and all of them; the cap is for what searching turns up.
        wanted = [c for c, ids in picks.items() if ids] + [c for c in connector_ids if c not in picks]
        searched = 0
        out: list[Found] = []
        for cid in wanted:
            try:
                connector = self.get(cid)
                creds = self.credentials(user_id, connector)
                picked = getattr(connector, "picked", False)
                if picked:
                    creds = {**creds, "ids": picks.get(cid, [])}
                items: dict[str, tuple[str, str, Item]] = {}
                for sq_id, query in queries[:1] if picked else queries:
                    for item in connector.list_items(creds, query, s.connector_results_per_query):
                        first = items.setdefault(item.id, (sq_id, query, item))[2]
                        first.metadata.setdefault("queries", []).append(query)
            except Exception as e:
                self._failed(cid, e, errors)
                continue
            for sq_id, query, item in items.values():
                if item.url in seen:
                    continue
                if not picked and searched >= s.connector_max_sources:
                    break
                try:
                    doc = connector.fetch(creds, item)
                except Exception as e:
                    self._failed(cid, e, errors)
                    continue
                if doc.metadata.get("truncated"):
                    errors.append(f"{doc.title} is long; only its first part was read")
                if doc.text.strip():
                    seen.add(item.url)
                    searched += not picked
                    out.append(Found(sq_id, query, cid, doc))
        return out

    @staticmethod
    def _failed(cid: str, e: Exception, errors: list[str]) -> None:
        # Only our own messages reach the user: other errors can quote URLs or credentials.
        errors.append(f"{cid}: {e if isinstance(e, ConnectorError) else 'the connector failed'}")
        log.warning("connector_failed", connector=cid, error_type=type(e).__name__)
