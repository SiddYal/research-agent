"""Search (collect candidate sources) and Ingest (fetch, clean, sanitize, chunk, embed)."""

from __future__ import annotations

from research_agent.logging import get_logger
from research_agent.nodes.base import Deps, traced
from research_agent.parallel import pmap
from research_agent.state import Chunk, ResearchState, Source
from research_agent.tools.chunking import chunk_markdown
from research_agent.tools.quality import CONNECTOR_QUALITY, source_quality
from research_agent.tools.sanitize import sanitize_text
from research_agent.tools.search import SKIP_DOMAINS, SearchResult, domain_of, normalize_url

log = get_logger(__name__)


def plausible_date(published: str | None) -> str | None:
    """Drops extractor artefacts such as '2000-01-01' or dates in the future."""
    from datetime import date

    if not published or not published[:4].isdigit():
        return None
    year = int(published[:4])
    return published if 2005 <= year <= date.today().year else None


def collect_sources(
    deps: Deps,
    queries: list[tuple[str, str]],  # (subquestion_id, query)
    existing: list[Source],
    limit: int,
    per_query: int,
    errors: list[str],
) -> list[Source]:
    """Runs the queries and returns new, de-duplicated sources, spread across subquestions."""
    seen = {normalize_url(s.url) for s in existing}
    buckets: dict[str, list[Source]] = {}

    def run(query: str) -> list[SearchResult] | Exception:
        try:
            return deps.search.search(query, per_query)
        except Exception as e:
            log.warning("search_failed", query=query, error=repr(e))
            return e

    found = pmap(run, [q for _, q in queries], deps.settings.search_concurrency)
    for (sq_id, query), results in zip(queries, found, strict=True):
        if isinstance(results, Exception):
            errors.append(f"search failed for {query!r}: {results!r}"[:300])
            continue
        for r in results:
            key, domain = normalize_url(r.url), domain_of(r.url)
            if key in seen or domain in SKIP_DOMAINS or not r.url.startswith("http"):
                continue
            seen.add(key)
            buckets.setdefault(sq_id, []).append(
                Source(
                    id="",
                    url=r.url,
                    title=r.title,
                    snippet=r.snippet,
                    query=query,
                    subquestion_id=sq_id,
                    domain=domain,
                    quality=source_quality(domain),
                )
            )
    # Round-robin across subquestions so one broad query can't crowd out the rest.
    picked: list[Source] = []
    while len(picked) < limit and any(buckets.values()):
        for sq_id in list(buckets):
            if buckets[sq_id] and len(picked) < limit:
                picked.append(buckets[sq_id].pop(0))
    for i, s in enumerate(picked, len(existing) + 1):
        s.id = f"S{i}"
    return picked


def connector_sources(
    state: ResearchState, deps: Deps, queries: list[tuple[str, str]], first_id: int, errors: list[str]
) -> list[Source]:
    """The user's own documents for these queries, as sources numbered from first_id."""
    if deps.connectors is None or state.user_id is None or not state.uses_own_data():
        return []
    seen = {s.url for s in state.sources}
    picks = {"uploads": state.uploads, "gdrive": state.drive_files}
    found = deps.connectors.find(state.user_id, state.connectors, picks, queries, seen, errors)
    return [
        Source(
            id=f"S{n}",
            url=f.document.url,
            title=f.document.title[:150],
            query=f.query,
            subquestion_id=f.subquestion_id,
            domain=f.connector,
            published=f.document.modified_at.date().isoformat() if f.document.modified_at else None,
            content=f.document.text,
            quality=CONNECTOR_QUALITY,
            kind="connector",
        )
        for n, f in enumerate(found, first_id)
    ]


def ingest_sources(deps: Deps, job_id: str, sources: list[Source]) -> tuple[list[Source], list[Chunk]]:
    """Fetches, cleans, sanitizes, chunks and embeds the given sources."""
    s = deps.settings
    # Connector documents arrive with their text; only web pages need fetching.
    pages = pmap(lambda src: None if src.kind == "connector" else deps.fetcher.fetch(src.url), sources, 8)

    sanitizer_llm = deps.llm_for("sanitize") if s.llm_sanitizer else None
    out_sources: list[Source] = []
    raws: list[str] = []
    for src, page in zip(sources, pages, strict=True):
        src = src.model_copy()
        if page:
            src.fetched = True
            # The page's own title beats the search engine's, which can be a mash-up.
            src.title = (page.title or src.title or "")[:150]
            src.published = plausible_date(page.published)
            raw = page.text
        elif src.kind == "connector":
            src.fetched, raw, src.content = True, src.content, ""  # the chunks hold it from here
        else:
            raw = src.snippet  # fall back to the search snippet
        out_sources.append(src)
        raws.append(raw)

    chunks: list[Chunk] = []
    cleaned = pmap(lambda raw: sanitize_text(raw, sanitizer_llm), raws, s.llm_concurrency)
    for src, page, (text, flags) in zip(out_sources, pages, cleaned, strict=True):
        src.injection_flags = flags
        if flags:  # a page that tries to steer the agent is a weaker witness, too
            src.quality = round(src.quality * 0.5, 3)
            log.warning("injection_flagged", source=src.id, url=src.url, count=len(flags))
        if src.kind == "connector":  # a database row is short but complete: keep small pieces
            pieces = chunk_markdown(text, s.chunk_tokens, s.chunk_overlap_tokens, min_tokens=5)
        else:
            pieces = chunk_markdown(text, s.chunk_tokens, s.chunk_overlap_tokens) if page else [("", text)]
        for n, (section, chunk_text) in enumerate(pieces):
            if chunk_text.strip() and chunk_text.strip() != "[removed: suspected prompt-injection text]":
                chunks.append(
                    Chunk(id=f"{src.id}-c{n}", source_id=src.id, text=chunk_text, section=section, position=n)
                )

    if chunks:
        titles = {src.id: src.title for src in out_sources}
        vectors = deps.embedder.embed([f"{titles[c.source_id]}\n{c.section}\n{c.text}" for c in chunks])
        deps.store.add(job_id, [(c.id, c.source_id, c.text, v) for c, v in zip(chunks, vectors, strict=True)])
    return out_sources, chunks


@traced("search")
def search_node(state: ResearchState, deps: Deps) -> dict:
    s = deps.settings
    queries = [(sq.id, q) for sq in state.active_subquestions() for q in sq.search_queries]
    errors = list(state.errors)
    # Follow-ups and reflection rounds research a small slice, so they fetch fewer pages.
    narrow = state.pending_followup() or state.reflect_feedback
    limit = s.followup_max_sources if narrow else s.max_sources
    # Reflection queries are written from the draft, which may quote the user's own documents:
    # those must not reach a search engine, so such a round looks only in the documents.
    private = bool(state.reflect_feedback) and state.uses_own_data()
    new = [] if private else collect_sources(deps, queries, state.sources, limit, s.results_per_query, errors)
    new += connector_sources(state, deps, queries, len(state.sources) + len(new) + 1, errors)
    # A follow-up can still draw on the sources the report already has.
    if not new and not state.sources:
        raise RuntimeError("web search returned no usable sources")
    return {"sources": state.sources + new, "errors": errors}


@traced("ingest")
def ingest_node(state: ResearchState, deps: Deps) -> dict:
    chunked = {c.source_id for c in state.chunks}
    todo = [s for s in state.sources if s.id not in chunked and not s.fetched]
    ingested, chunks = ingest_sources(deps, state.job_id, todo)
    if not chunks and not state.chunks:
        raise RuntimeError("no text could be extracted from any source")
    by_id = {s.id: s for s in ingested}
    sources = [by_id.get(s.id, s) for s in state.sources]
    log.info("ingested", fetched=sum(s.fetched for s in ingested), sources=len(ingested), chunks=len(chunks))
    return {"sources": sources, "chunks": state.chunks + chunks}
