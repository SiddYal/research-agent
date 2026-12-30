from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update

from research_agent.db import session_scope
from research_agent.db.models import CachedPage
from research_agent.service import default_deps
from research_agent.tools import page_cache
from research_agent.tools.fetch import FetchedPage
from research_agent.tools.page_cache import CachedFetcher


class CountingFetcher:
    def __init__(self):
        self.urls = []

    def fetch(self, url):
        self.urls.append(url)
        return (
            None
            if "down" in url
            else FetchedPage(url=url, text=f"Text\x00 of {url}", title="T", published="2026-01-01")
        )


def test_pages_are_reused_until_they_expire_and_failures_are_not_remembered():
    web = CountingFetcher()
    cache = CachedFetcher(web, hours=24)
    a, down = "https://a.example/cache-test", "https://down.example/cache-test"
    first = cache.fetch(a)
    again = cache.fetch(a)
    assert web.urls == [a] and (again.url, again.title, again.published) == (a, first.title, first.published)
    assert again.text == f"Text of {a}"
    assert cache.fetch(down) is None and cache.fetch(down) is None
    assert web.urls == [a, down, down]

    with session_scope() as s:
        s.execute(update(CachedPage).values(fetched_at=datetime.now(UTC) - timedelta(hours=25)))
    cache.fetch("https://b.example/cache-test")  # saving a page clears out expired ones
    with session_scope() as s:
        assert s.scalar(select(func.count()).select_from(CachedPage)) == 1
    cache.fetch(a)
    assert web.urls.count(a) == 2


def test_a_broken_cache_never_costs_a_source(monkeypatch):
    def broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(page_cache, "session_scope", broken)
    assert CachedFetcher(CountingFetcher(), 24).fetch("https://c.example/x").title == "T"


def test_the_cache_stays_out_of_benchmarks(settings, tmp_path):
    assert isinstance(default_deps(settings).fetcher, CachedFetcher)
    replay = settings.model_copy(update={"web_snapshots": "replay", "snapshot_dir": str(tmp_path)})
    assert not isinstance(default_deps(replay).fetcher.inner, CachedFetcher)
    assert not isinstance(default_deps(settings.model_copy(update={"page_cache_hours": 0})).fetcher, CachedFetcher)
