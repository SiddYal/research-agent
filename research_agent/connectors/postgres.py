"""Rows from a user's own Postgres database, read-only.

The connection string comes from the user, so it is treated as hostile: only a fixed set of
connection options is honoured, private and loopback addresses are refused unless the app
runs in local mode, and the address that was checked is the one connected to. Every query runs
in a read-only transaction with a statement timeout, over the tables the user picked.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from contextlib import contextmanager
from datetime import UTC, datetime

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from research_agent.connectors.base import AuthType, ConnectorError, Credentials, Document, Item, plain

OPTIONS = {"host", "port", "dbname", "user", "password", "sslmode", "channel_binding"}
STOPWORDS = set(
    "the and for are was were with what which who how why when where does did has have had from into "
    "that this these those our your their its about between than then best most more vs versus".split()
)


def parse_dsn(dsn: str, allow_private: bool) -> dict:
    """Connection options from a postgres:// URL, pinned to a checked address."""
    if not dsn.strip().startswith(("postgres://", "postgresql://")):
        raise ConnectorError("the connection string must start with postgresql://")
    try:
        info = {k: v for k, v in conninfo_to_dict(dsn.strip()).items() if k in OPTIONS and v}
    except psycopg.Error:
        raise ConnectorError("that connection string isn't valid") from None
    host = str(info.get("host", ""))
    if not host or "," in host or host.startswith(("/", "@")):
        raise ConnectorError("the connection string must name one host")
    try:
        found = socket.getaddrinfo(host, int(info.get("port", 5432)), type=socket.SOCK_STREAM)
    except (OSError, ValueError):
        raise ConnectorError(f"couldn't find the host {host}") from None
    addresses = [str(a[4][0]).split("%")[0] for a in found]
    if not allow_private and not all(ipaddress.ip_address(a).is_global for a in addresses):
        raise ConnectorError("that host is on a private network, which this server doesn't connect to")
    # IPv4 first: many hosts can't reach IPv6. hostaddr skips a second lookup, so the name can't
    # be re-pointed at a private address after the check; host still drives TLS and routing.
    info["hostaddr"] = sorted(addresses, key=lambda a: ":" in a)[0]
    if not allow_private:
        info.setdefault("sslmode", "require")
        if info["sslmode"] in ("disable", "allow", "prefer"):
            raise ConnectorError("the connection must use TLS (sslmode=require)")
    return info


def search_terms(queries: list[str]) -> list[str]:
    words = [w for q in queries for w in re.findall(r"[^\W_]{3,}", q.lower()) if w not in STOPWORDS]
    return list(dict.fromkeys(words))[:20]


class PostgresConnector:
    id = "postgres"
    label = "Postgres database"
    auth_type: AuthType = "db"

    def __init__(self, allow_private: bool = False, timeout_s: float = 20.0, max_rows: int = 30):
        self.allow_private, self.timeout_s, self.max_rows = allow_private, timeout_s, max_rows

    @contextmanager
    def _cursor(self, dsn: str):
        info = parse_dsn(dsn, self.allow_private)
        try:
            with psycopg.connect(**info, connect_timeout=10, prepare_threshold=None) as conn:
                conn.read_only = True
                with conn.cursor() as cur:
                    cur.execute(sql.SQL("SET LOCAL statement_timeout = {}").format(int(self.timeout_s * 1000)))
                    yield cur
        except psycopg.errors.QueryCanceled:
            raise ConnectorError("the database took too long to answer") from None
        except psycopg.OperationalError:
            raise ConnectorError("couldn't connect to the database; check the address and password") from None
        except psycopg.Error as e:
            raise ConnectorError(f"the database refused a query ({type(e).__name__})") from None

    def tables(self, dsn: str) -> list[str]:
        with self._cursor(dsn) as cur:
            cur.execute(
                "SELECT table_schema, table_name FROM information_schema.tables "
                "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') ORDER BY 1, 2 LIMIT 200"
            )
            return [f"{schema}.{name}" for schema, name in cur.fetchall()]

    def _columns(self, cur, table: str) -> list[str]:
        schema, _, name = table.partition(".")
        cur.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s "
            "AND data_type NOT IN ('bytea', 'USER-DEFINED') ORDER BY ordinal_position LIMIT 50",
            (schema, name),
        )
        return [c for (c,) in cur.fetchall()]

    def _match(self, table: str, columns: list[str], terms: list[str]):
        """(searchable text, WHERE matches any term, how many terms match), safely quoted."""
        text = sql.SQL("concat_ws(' ', {})").format(
            sql.SQL(", ").join(sql.SQL("{}::text").format(sql.Identifier(c)) for c in columns)
        )
        patterns = [f"%{t}%" for t in terms]  # terms are bare words: no LIKE wildcards to escape
        hits = sql.SQL(" + ").join(sql.SQL("({} ILIKE {})::int").format(text, p) for p in patterns)
        return sql.SQL(".").join(map(sql.Identifier, table.split(".", 1))), hits

    def list_items(self, creds: Credentials, query: str, limit: int) -> list[Item]:
        terms = search_terms([query])
        found: list[tuple[int, str]] = []
        with self._cursor(creds["dsn"]) as cur:
            db = cur.connection.info.dbname
            for table in creds.get("tables", []) if terms else []:
                columns = self._columns(cur, table)
                if not columns:
                    continue
                name, hits = self._match(table, columns, terms)
                cur.execute(sql.SQL("SELECT max({}) FROM {}").format(hits, name))
                best = (cur.fetchone() or [0])[0] or 0
                if best:
                    found.append((best, table))
        found.sort(key=lambda f: -f[0])
        return [Item(id=t, title=f"{db}: {t}", url=f"postgres:{db}/{t}") for _, t in found[:limit]]

    def fetch(self, creds: Credentials, item: Item) -> Document:
        """The rows matching any of the job's queries, best matches first, one section per row."""
        terms = search_terms(item.metadata.get("queries", []))
        if item.id not in creds.get("tables", []) or not terms:
            raise ConnectorError(f"{item.id} isn't one of the tables you picked")
        with self._cursor(creds["dsn"]) as cur:
            columns = self._columns(cur, item.id)
            name, hits = self._match(item.id, columns, terms)
            cells = sql.SQL(", ").join(sql.SQL("left({}::text, 500)").format(sql.Identifier(c)) for c in columns)
            cur.execute(
                sql.SQL("SELECT {} FROM {} WHERE {} > 0 ORDER BY {} DESC LIMIT {}").format(
                    cells, name, hits, hits, self.max_rows
                )
            )
            rows = cur.fetchall()
        short = item.id.split(".", 1)[-1]
        blocks = []
        for row in rows:
            values = [(c, plain(v)) for c, v in zip(columns, row, strict=True) if v is not None]
            if values:
                where = " ".join(f"{values[0][0]}={values[0][1][:60]}".split())
                blocks.append(f"# {short}, {where}\n\n" + "\n".join(f"{short}.{c}: {v}" for c, v in values))
        return Document(
            **item.model_dump(exclude={"modified_at"}), modified_at=datetime.now(UTC), text="\n\n".join(blocks)
        )
