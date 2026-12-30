"""The reflection loop and the low-confidence review.

After `evaluate` scores a first report, a weak draft (low citation coverage or unsupported
sentences) goes to `reflect`: a cheap model call sorts each flagged sentence into "find evidence"
(with a short search query) or "drop". The evidence queries become temporary subquestions
that run through the usual search -> ingest -> retrieve -> extract -> verify steps, then the
writer drafts again with the feedback and `evaluate` scores it.

It can only get better: every draft is scored (coverage - 2 * hallucination risk), the best
one is kept, and `finalize` restores it if a later round did worse. The loop stops at
`max_reflect_rounds`, as soon as a round fails to improve, or when the remaining budget is
too thin for another round. Follow-up passes edit an existing report and never reflect.
"""

from __future__ import annotations

from typing import Literal

from langgraph.types import interrupt
from pydantic import BaseModel, Field

from research_agent.config import Settings
from research_agent.evaluation import _CITE_GROUP, report_body, statements
from research_agent.nodes.base import Deps, traced
from research_agent.state import Evaluation, Reflection, ResearchState, SubQuestion

MAX_FLAGGED = 12  # sentences sent to triage per round


def score(ev: Evaluation | None) -> float:
    """One number per draft: coverage, with unsupported sentences counting double against it."""
    return ev.citation_coverage - 2 * ev.hallucination_risk if ev else float("-inf")


def is_weak(ev: Evaluation | None, min_coverage: float, max_hallucination: float) -> bool:
    return ev is None or ev.citation_coverage < min_coverage or ev.hallucination_risk > max_hallucination


def needs_revision(state: ResearchState, settings: Settings) -> bool:
    if state.followups or not is_weak(
        state.evaluation, settings.reflect_min_coverage, settings.reflect_max_hallucination
    ):
        return False
    if state.reflect_round >= settings.max_reflect_rounds:
        return False
    if state.reflections and not state.reflections[-1].kept:
        return False  # the last round didn't improve: another is unlikely to
    # A round re-runs part of the pipeline; don't start one the budget can't finish.
    return state.cost_usd * 1.4 < settings.max_job_cost_usd


def flagged_sentences(state: ResearchState) -> list[str]:
    """Unsupported sentences first (the judge's list), then the ones with no citation."""
    ev = state.evaluation
    unsupported = list(ev.unsupported_statements) if ev else []
    uncited = [s for s in statements(report_body(state.report or "")) if not _CITE_GROUP.search(s)]
    out: list[str] = []
    for s in unsupported + uncited:
        if s not in out:
            out.append(s)
    return out[:MAX_FLAGGED]


class _Fix(BaseModel):
    index: int
    action: Literal["needs_evidence", "remove"]
    query: str = Field(default="", description="needs_evidence only: a short keyword web search query")


class _Triage(BaseModel):
    fixes: list[_Fix]


TRIAGE_SYSTEM = """You review sentences that a research report could not back with citations.
For each numbered sentence decide:
- "needs_evidence": it states a specific, checkable fact worth keeping. Give a short keyword-style
  web search query that would find a source for it.
- "remove": it is filler, a vague generalization, speculation, or not worth sourcing.
Judge every index."""


@traced("reflect")
def reflect_node(state: ResearchState, deps: Deps) -> dict:
    flagged = flagged_sentences(state)
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(flagged))
    out = deps.llm_for("reflect").structured(
        TRIAGE_SYSTEM, f"Research question: {state.question}\n\n{numbered}", _Triage, max_tokens=1200
    )
    decided = {f.index: f for f in out.fixes if 0 <= f.index < len(flagged)}
    feedback, queries = [], []
    for i, sentence in enumerate(flagged):
        fix = decided.get(i)
        if fix and fix.action == "needs_evidence" and fix.query.strip():
            feedback.append(f"FIX (keep only if a verified claim supports it, with its citation): {sentence}")
            if fix.query.strip() not in queries:
                queries.append(fix.query.strip())
        else:
            feedback.append(f"DROP: {sentence}")

    round_no = state.reflect_round + 1
    plan = state.require_plan()
    new = [SubQuestion(id=f"R{round_no}.{n}", question=q, search_queries=[q]) for n, q in enumerate(queries[:4], 1)]
    reflection = Reflection(
        round=round_no,
        queries=[q.question for q in new],
        fixes=sum(f.startswith("FIX") for f in feedback),
        drops=sum(f.startswith("DROP") for f in feedback),
        score_before=score(state.evaluation),
    )
    return {
        "plan": plan.model_copy(update={"subquestions": plan.subquestions + new}),
        "active": [sq.id for sq in new],  # research only these; none means straight to the writer
        "verification_round": 0,
        "reflect_round": round_no,
        "reflect_feedback": feedback,
        "reflections": state.reflections + [reflection],
    }


def after_reflect(state: ResearchState) -> str:
    return "search" if state.active else "writer"


def track_best(state: ResearchState, ev: Evaluation) -> dict:
    """Called by evaluate: remembers the best-scoring draft so far."""
    update: dict = {}
    if state.followups:  # a follow-up edits an accepted report; nothing to compare against
        return update
    s = score(ev)
    improved = state.best_score is None or s > state.best_score
    if improved:
        update.update(best_report=state.report, best_evaluation=ev, best_score=s)
    if state.reflections and state.reflections[-1].score_after is None:
        last = state.reflections[-1].model_copy(update={"score_after": round(s, 4), "kept": improved})
        update["reflections"] = state.reflections[:-1] + [last]
    return update


@traced("finalize")
def finalize_node(state: ResearchState, deps: Deps) -> dict:
    """Never regress: if a later draft scored worse, the best one is the report."""
    if state.followups:
        return {}
    if state.best_report and state.best_score is not None and score(state.evaluation) < state.best_score:
        return {"report": state.best_report, "evaluation": state.best_evaluation}
    return {}


def needs_review(state: ResearchState, settings: Settings) -> bool:
    return (
        settings.review_low_confidence
        and not state.followups
        and is_weak(state.evaluation, settings.review_min_coverage, settings.review_max_hallucination)
    )


CAVEAT = (
    "> **Low confidence:** this report scored below the quality bar ({coverage:.0%} of sentences cited, "
    "{risk:.0%} judged unsupported). Read it with care and check the sources."
)


def with_caveat(report: str, ev: Evaluation | None) -> str:
    if not ev or "**Low confidence:**" in report:
        return report
    note = CAVEAT.format(coverage=ev.citation_coverage, risk=ev.hallucination_risk)
    title, _, rest = report.partition("\n")
    return f"{title}\n\n{note}\n{rest}" if title.startswith("# ") else f"{note}\n\n{report}"


@traced("review")
def review_node(state: ResearchState, deps: Deps) -> dict:
    """Pauses a weak final report for the user: accept it (with a caveat) or reject it.
    Resume with Command(resume={"approved": bool, "report": <optional edited Markdown>}).
    Auto-approved jobs don't pause; they get the caveat."""
    ev = state.evaluation
    if state.auto_approve:
        return {"low_confidence": True, "report": with_caveat(state.report or "", ev)}
    decision = interrupt(
        {
            "type": "review",
            "citation_coverage": ev.citation_coverage if ev else None,
            "hallucination_risk": ev.hallucination_risk if ev else None,
            "unsupported": list(ev.unsupported_statements) if ev else [],
        }
    )
    if not decision.get("approved"):
        return {"review_rejected": True}
    report = decision.get("report") or state.report or ""
    return {"low_confidence": True, "report": with_caveat(report, ev)}
