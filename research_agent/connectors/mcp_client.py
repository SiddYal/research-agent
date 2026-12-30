"""Research documents behind a remote MCP server.

Servers are configured by the operator (MCP_SERVERS), never by users: a "command" server runs
a program on this machine. For each one the operator names the tool that searches and,
optionally, the one that reads; those are the only tools ever called. The server's own tool
descriptions are never read into a prompt, since they could carry instructions, and what the
tools return is untrusted text like any web page.
"""

from __future__ import annotations

import json
from typing import Any

import anyio

from research_agent.connectors.base import AuthType, ConnectorError, Credentials, Document, Item, plain


class McpConnector:
    auth_type: AuthType = "none"

    def __init__(self, name: str, spec: dict, timeout_s: float, max_chars: int, target: Any = None):
        """spec: url (with optional headers) or command (with optional args, env); search_tool,
        and optionally query_arg, read_tool, read_arg, label. `target` overrides the server in tests."""
        if not spec.get("search_tool") or not (target or spec.get("url") or spec.get("command")):
            raise ValueError(f"MCP_SERVERS[{name!r}] needs a url or command, and a search_tool")
        self.id, self.label = f"mcp-{name}", spec.get("label", name)
        self.spec, self.timeout_s, self.max_chars, self._target = spec, timeout_s, max_chars, target

    def _call(self, tool: str, arguments: dict) -> Any:
        if tool not in (self.spec["search_tool"], self.spec.get("read_tool")):
            raise ConnectorError(f"{tool} isn't an allowed tool on {self.label}")
        try:
            return anyio.run(self._call_async, tool, arguments)
        except TimeoutError:
            raise ConnectorError(f"{self.label} took too long to answer") from None

    async def _call_async(self, tool: str, arguments: dict) -> Any:
        from mcp import Client, StdioServerParameters
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

        target = self._target
        if target is None and "url" in self.spec:
            http = create_mcp_http_client(headers=self.spec.get("headers"))
            target = streamable_http_client(self.spec["url"], http_client=http)
        elif target is None:
            target = StdioServerParameters(
                command=self.spec["command"], args=self.spec.get("args", []), env=self.spec.get("env")
            )
        with anyio.fail_after(self.timeout_s):
            async with Client(target) as client:
                result = await client.call_tool(tool, arguments)
        if result.is_error:
            raise ConnectorError(f"{self.label} reported an error")
        if result.structured_content is not None:
            return result.structured_content
        text = "\n\n".join(getattr(c, "text", None) or "" for c in result.content)[: 4 * self.max_chars]
        try:
            return json.loads(text)
        except ValueError:
            return text

    @staticmethod
    def _entries(value: Any) -> list[dict]:
        """The list of results in whatever shape the server used: a list, or a dict holding one."""
        if isinstance(value, dict):
            value = next((v for v in value.values() if isinstance(v, list)), [value])
        if isinstance(value, str):
            value = [{"text": value}] if value.strip() else []
        return [e if isinstance(e, dict) else {"text": str(e)} for e in value]

    @staticmethod
    def _text(entry: dict) -> str:
        return str(next((entry[k] for k in ("text", "content", "body", "snippet", "result") if entry.get(k)), ""))

    def list_items(self, creds: Credentials, query: str, limit: int) -> list[Item]:
        found = self._call(self.spec["search_tool"], {self.spec.get("query_arg", "query"): query})
        items = []
        for n, e in enumerate(self._entries(found)[:limit]):
            text = self._text(e)
            ident = str(e.get("id") or e.get("uri") or e.get("url") or f"{query}#{n}")
            link = str(e.get("url") or "")
            items.append(
                Item(
                    id=ident,
                    title=str(e.get("title") or e.get("name") or text[:60] or ident)[:150],
                    url=link if link.startswith(("https://", "http://")) else f"{self.id}:{ident}",
                    metadata={"text": text},
                )
            )
        return items

    def fetch(self, creds: Credentials, item: Item) -> Document:
        text = item.metadata.get("text", "")
        if self.spec.get("read_tool"):
            read = self._call(self.spec["read_tool"], {self.spec.get("read_arg", "id"): item.id})
            text = "\n\n".join(self._text(e) for e in self._entries(read)) or text
        return Document(
            **item.model_dump(exclude={"metadata"}),
            text=plain(text[: self.max_chars]),
            metadata={"truncated": len(text) > self.max_chars},
        )
