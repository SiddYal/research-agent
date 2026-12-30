from __future__ import annotations

from research_agent.nodes.base import Deps, traced
from research_agent.parallel import pmap
from research_agent.state import ResearchState, SubQuestion
from research_agent.tools.retrieval import HybridRetriever, llm_rerank


def make_retriever(state: ResearchState, deps: Deps) -> HybridRetriever:
    return HybridRetriever(state.job_id, state.chunks, deps.embedder, deps.store)


@traced("retrieve")
def retrieve_node(state: ResearchState, deps: Deps) -> dict:
    s = deps.settings
    retriever = make_retriever(state, deps)
    retrieved = dict(state.retrieved)
    subquestions = state.active_subquestions()
    queries = {sq.id: " ".join([sq.question] + sq.search_queries[:1]) for sq in subquestions}
    retriever.prepare(list(queries.values()))

    def best(sq: SubQuestion) -> list[str]:
        top = retriever.search(queries[sq.id], s.retrieval_candidates)
        if s.reranker == "llm":
            top = llm_rerank(deps.llm_for("rerank"), sq.question, top, s.top_k_chunks)
        return [c.id for c in top[: s.top_k_chunks]]

    for sq, ids in zip(subquestions, pmap(best, subquestions, s.llm_concurrency), strict=True):
        retrieved[sq.id] = ids
    return {"retrieved": retrieved}
