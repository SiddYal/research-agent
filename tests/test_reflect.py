"""The reflection loop and the low-confidence review, with the scripted fake model.

The fake writer ends each first draft with one uncited sentence (coverage below the 80% target),
drops it when asked to revise unless `stubborn`, and the judge marks statements unsupported per
draft as each test scripts it.
"""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from research_agent.db.vectors import SqlVectorStore
from research_agent.llm import BudgetExceeded, HashingEmbedder
from research_agent.nodes import Deps
from research_agent.nodes import reflect as reflect_mod
from research_agent.nodes.reflect import score
from research_agent.service import ResearchService
from tests.fakes import FakeFetcher, FakeLLM, FakeSearch

QUESTION = "What are the key facts about the Eiffel Tower?"
UNCITED = "The evidence above is drawn from the verified claims only."


def make_svc(settings, llm=None, **overrides) -> tuple[ResearchService, FakeLLM]:
    settings = settings.model_copy(update={"max_reflect_rounds": 2, "review_low_confidence": False, **overrides})
    llm = llm or FakeLLM()
    deps = Deps(
        llm=llm,
        embedder=HashingEmbedder(settings.embedding_dim),
        store=SqlVectorStore(),
        search=FakeSearch(),
        fetcher=FakeFetcher(),
        settings=settings,
    )
    return ResearchService(settings, deps=deps, checkpointer=InMemorySaver()), llm


def run(svc, auto_approve=True) -> str:
    job_id = svc.create_job(QUESTION, auto_approve=auto_approve)
    status = svc.run(job_id)
    if status == "awaiting_approval":
        status = svc.approve(job_id, background=False)
    return job_id


def steps(svc, job_id) -> list[str]:
    return [e["node"] for e in svc.get_job(job_id)["timeline"] if e["success"]]


def test_unsupported_draft_is_reflected_once_and_ends_clean(settings):
    svc, llm = make_svc(settings)
    llm.unsupported_by_draft = {1: [0]}  # the judge flags the first statement of the first draft
    job_id = run(svc)
    job, st = svc.get_job(job_id), svc.state(job_id)

    assert job["status"] == "completed"
    assert steps(svc, job_id).count("reflect") == 1
    assert st.reflections[0].fixes >= 1 and st.reflections[0].queries == ["eiffel tower visitors per year"]
    assert st.reflections[0].kept is True and st.reflections[0].score_after > st.reflections[0].score_before
    # The redraft is clean: every sentence cited, nothing unsupported, and the evidence search found
    # a new source that is now cited.
    assert job["evaluation"]["citation_coverage"] == 1.0 and job["evaluation"]["hallucination_risk"] == 0.0
    report = svc.get_job_row(job_id).report
    assert UNCITED not in report and "7 million visitors" in report
    assert job["reflections"][0]["kept"] is True and not job["low_confidence"]


def test_stubborn_draft_stops_after_a_round_that_does_not_improve(settings):
    svc, llm = make_svc(settings)
    llm.stubborn = True  # ignores feedback: the redraft scores the same
    job_id = run(svc)
    st = svc.state(job_id)
    assert steps(svc, job_id).count("reflect") == 1 and st.reflections[0].kept is False
    assert svc.get_job(job_id)["status"] == "completed"


def test_loop_stops_at_the_round_cap(settings):
    svc, llm = make_svc(settings)
    llm.stubborn = True  # coverage stays below target, but each draft has fewer unsupported statements
    llm.unsupported_by_draft = {1: [0, 1], 2: [0], 3: []}
    job_id = run(svc)
    st = svc.state(job_id)
    assert steps(svc, job_id).count("reflect") == 2  # max_reflect_rounds
    assert [r.kept for r in st.reflections] == [True, True]


def test_a_worse_revision_is_discarded(settings):
    svc, llm = make_svc(settings, max_reflect_rounds=1)
    llm.stubborn = True
    llm.unsupported_by_draft = {2: [0, 1]}  # the redraft is worse than the first draft
    job_id = run(svc)
    st = svc.state(job_id)
    first_draft = st.best_report
    assert st.reflections[0].kept is False
    assert svc.get_job_row(job_id).report == first_draft  # the better first draft was kept
    assert score(st.evaluation) == st.best_score


def test_running_out_of_budget_mid_reflection_finishes_with_the_best_draft(settings):
    class BrokeLLM(FakeLLM):
        def structured(self, system, user, schema, max_tokens=4000):
            if schema is reflect_mod._Triage:
                raise BudgetExceeded("job cost $0.51 exceeded budget $0.50")
            return super().structured(system, user, schema, max_tokens)

    svc, _ = make_svc(settings, llm=BrokeLLM())
    job_id = run(svc)
    job = svc.get_job(job_id)
    assert job["status"] == "completed", job["error"]
    assert UNCITED in svc.get_job_row(job_id).report  # the first (and best) draft


def test_weak_report_pauses_for_review_then_accept_adds_a_caveat(settings):
    svc, llm = make_svc(settings, max_reflect_rounds=0, review_low_confidence=True, review_min_coverage=0.9)
    job_id = run(svc, auto_approve=False)
    job = svc.get_job(job_id)
    assert job["status"] == "review_required"
    assert job["review"]["citation_coverage"] < 0.9 and "unsupported" in job["review"]
    assert job["has_report"] and job["evaluation"]  # the draft is readable while it waits

    assert svc.approve(job_id, approved=True, background=False) == "completed"
    job, report = svc.get_job(job_id), svc.get_job_row(job_id).report
    assert job["low_confidence"] is True and "**Low confidence:**" in report
    assert report.splitlines()[0].startswith("# ")  # the caveat sits under the title


def test_weak_report_can_be_rejected_at_review(settings):
    svc, _ = make_svc(settings, max_reflect_rounds=0, review_low_confidence=True, review_min_coverage=0.9)
    job_id = run(svc, auto_approve=False)
    assert svc.approve(job_id, approved=False, background=False) == "rejected"


def test_auto_approved_weak_report_gets_the_caveat_without_pausing(settings):
    svc, _ = make_svc(settings, max_reflect_rounds=0, review_low_confidence=True, review_min_coverage=0.9)
    job_id = run(svc, auto_approve=True)
    assert svc.get_job(job_id)["status"] == "completed"
    assert "**Low confidence:**" in svc.get_job_row(job_id).report


def test_followups_never_reflect_or_roll_back(settings):
    class DropOnlyLLM(FakeLLM):
        """Reflection only drops sentences here, so the follow-up still has news to add."""

        def structured(self, system, user, schema, max_tokens=4000):
            if schema is reflect_mod._Triage:
                return schema(fixes=[])
            return super().structured(system, user, schema, max_tokens)

    svc, _ = make_svc(settings, llm=DropOnlyLLM())
    job_id = run(svc)
    rounds = steps(svc, job_id).count("reflect")
    assert svc.ask(job_id, "How many people visit the Eiffel Tower each year?", background=False) == "completed"
    assert steps(svc, job_id).count("reflect") == rounds
    assert svc.get_job(job_id)["version"] == 2  # the follow-up's edit stands


@pytest.mark.parametrize(
    "coverage,risk,expected",
    [(0.9, 0.0, 0.9), (0.9, 0.1, 0.7), (1.0, 0.5, 0.0)],
)
def test_score_counts_unsupported_sentences_double(coverage, risk, expected):
    from research_agent.state import Evaluation

    assert score(Evaluation(citation_coverage=coverage, hallucination_risk=risk)) == pytest.approx(expected)
