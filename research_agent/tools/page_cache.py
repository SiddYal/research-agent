"""Reuse web pages fetched recently by any job, instead of downloading and cleaning them again.

Only public pages found by web search come through here; users' own documents never do.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete

from research_agent.db.models import CachedPage
from research_agent.db.session import session_scope
from research_agent.logging import get_logger
from research_agent.tools.fetch import FetchedPage

log = get_logger(__name__)


class CachedFetcher:
    def __init__(self, inner, hours: float):
        self.inner, self.max_age = inner, timedelta(hours=hours)

    def fetch(self, url: str) -> FetchedPage | None:
        key = hashlib.sha256(url.encode()).hexdigest()
        oldest = datetime.now(UTC) - self.max_age
        # A cache problem must never cost a source, so every failure falls back to fetching.
        try:
            with session_scope() as s:
                row = s.get(CachedPage, key)
                if row is not None:
                    at = row.fetched_at if row.fetched_at.tzinfo else row.fetched_at.replace(tzinfo=UTC)
                    if at > oldest:
                        log.info("page_cache", hit=True)
                        return FetchedPage(url=url, text=row.text, title=row.title, published=row.published)
        except Exception as e:
            log.warning("page_cache_failed", error_type=type(e).__name__)
        log.info("page_cache", hit=False)
        page = self.inner.fetch(url)
        if page is not None:  # failures aren't remembered: the site may be back in a minute
            try:
                with session_scope() as s:
                    s.execute(delete(CachedPage).where(CachedPage.fetched_at <= oldest))
                    published = (page.published or "")[:32] or None
                    text = page.text.replace("\x00", "")  # Postgres refuses NUL
                    row = CachedPage(key=key, url=url, title=page.title, published=published, text=text)
                    row.fetched_at = datetime.now(UTC)
                    s.merge(row)
            except Exception as e:  # e.g. another job saved the same page first
                log.info("page_cache_not_saved", error_type=type(e).__name__)
        return page
