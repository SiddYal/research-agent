"""Encrypted storage for connector credentials.

Credentials are Fernet-encrypted with VAULT_KEY, which lives only in the environment, so a
copy of the database alone reveals nothing. The user and connector are sealed inside the
encrypted blob and checked on the way out: a blob copied onto another user's row won't open.
"""

from __future__ import annotations

import json
from datetime import datetime

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from sqlalchemy import delete, select

from research_agent.connectors.base import ConnectorError, Credentials
from research_agent.db import ConnectorCredential, session_scope


class Vault:
    def __init__(self, keys: str):
        """`keys`: comma-separated Fernet keys. The first encrypts; all of them decrypt."""
        try:
            self._fernet = MultiFernet([Fernet(k.strip()) for k in keys.split(",") if k.strip()])
        except ValueError:
            raise ValueError(
                "VAULT_KEY must be Fernet keys; make one with: python -c "
                '"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
            ) from None

    def save(
        self,
        user_id: int,
        connector: str,
        creds: Credentials,
        scopes: str | None = None,
        expires_at: datetime | None = None,
    ) -> None:
        sealed = json.dumps({"user_id": user_id, "connector": connector, "creds": creds}).encode()
        blob = self._fernet.encrypt(sealed).decode()
        with session_scope() as s:
            row = s.scalar(self._query(user_id, connector))
            if row is None:
                row = ConnectorCredential(user_id=user_id, connector=connector)
                s.add(row)
            row.enc_blob, row.scopes, row.expires_at = blob, scopes, expires_at

    def load(self, user_id: int, connector: str) -> Credentials | None:
        with session_scope() as s:
            row = s.scalar(self._query(user_id, connector))
            blob = row.enc_blob if row else None
        if blob is None:
            return None
        try:
            sealed = json.loads(self._fernet.decrypt(blob.encode()))
        except InvalidToken:
            raise ConnectorError(f"the saved {connector} connection can't be read; reconnect it") from None
        if (sealed["user_id"], sealed["connector"]) != (user_id, connector):
            raise ConnectorError(f"the saved {connector} connection can't be read; reconnect it")
        return sealed["creds"]

    @staticmethod
    def _query(user_id: int, connector: str):
        return select(ConnectorCredential).where(
            ConnectorCredential.user_id == user_id, ConnectorCredential.connector == connector
        )


def connected(user_id: int) -> set[str]:
    """The connectors this user has saved credentials for."""
    with session_scope() as s:
        return set(s.scalars(select(ConnectorCredential.connector).where(ConnectorCredential.user_id == user_id)))


def forget(user_id: int, connector: str) -> bool:
    with session_scope() as s:
        q = delete(ConnectorCredential).where(
            ConnectorCredential.user_id == user_id, ConnectorCredential.connector == connector
        )
        return s.execute(q).rowcount > 0  # type: ignore[attr-defined]
