"""Record and replay the web, so benchmark runs compare changes against the same pages.

Research plans are recorded too (see nodes/planner.py): replaying a question's plan makes the
agent run the same searches, which is what lets the saved pages be found again.

Search results and fetched pages change from day to day, which would make a before/after
comparison measure the web instead of the change. In `record` mode every search and fetch
goes out live and is saved under `snapshot_dir`; in `replay` mode the saved copy is served
and anything not saved counts as a miss (an empty result); `auto` replays when it can and
records otherwise. Hits and misses are counted, so a run reports how much of it was replayed.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from research_agent.logging import get_logger
from research_agent.tools.fetch import FetchedPage
from research_agent.tools.search import SearchProvider, SearchResult

log = get_logger(__name__)

Mode = Literal["record", "replay", "auto"]


class SnapshotStore:
    def __init__(self, root: str | Path, mode: Mode):
        self.root, self.mode = Path(root), mode
        self.hits = self.misses = self.recorded = 0
        self._lock = threading.Lock()

    def _path(self, kind: str, key: str) -> Path:
        return self.root / kind / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"

    def load(self, kind: str, key: str) -> tuple[bool, object]:
        """(found, value). In record mode nothing is read: every call goes out live."""
        path = self._path(kind, key)
        if self.mode != "record" and path.exists():
            with self._lock:
                self.hits += 1
            return True, json.loads(path.read_text(encoding="utf-8"))["value"]
        if self.mode == "replay":
            with self._lock:
                self.misses += 1
            log.info("snapshot_miss", kind=kind, key=key[:120])
        return False, None

    def save(self, kind: str, key: str, value: object) -> None:
        path = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": key, "value": value}, ensure_ascii=False, indent=1), encoding="utf-8")
        with self._lock:
            self.recorded += 1

    def stats(self) -> dict:
        return {"mode": self.mode, "hits": self.hits, "misses": self.misses, "recorded": self.recorded}


class SnapshotSearch:
    def __init__(self, inner: SearchProvider, store: SnapshotStore):
        self.inner, self.store = inner, store

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        key = f"{query}\n{max_results}"
        found, value = self.store.load("search", key)
        if found:
            return [SearchResult(**r) for r in value]  # type: ignore[attr-defined]
        if self.store.mode == "replay":
            return []
        results = self.inner.search(query, max_results)
        self.store.save("search", key, [asdict(r) for r in results])
        return results


class SnapshotFetcher:
    def __init__(self, inner, store: SnapshotStore):
        self.inner, self.store = inner, store

    def fetch(self, url: str) -> FetchedPage | None:
        found, value = self.store.load("fetch", url)
        if found:
            return FetchedPage(**value) if value else None  # type: ignore[arg-type]
        if self.store.mode == "replay":
            return None
        page = self.inner.fetch(url)
        self.store.save("fetch", url, asdict(page) if page else None)
        return page
