"""Benchmark tooling: metrics, run comparison, the CI gate, judge agreement, web replay."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_agent.bench import aggregate, agreement, compare, gate, load_questions, must_cover_recall
from research_agent.tools.fetch import FetchedPage
from research_agent.tools.search import SearchResult
from research_agent.tools.snapshot import SnapshotFetcher, SnapshotSearch, SnapshotStore

ROOT = Path(__file__).resolve().parents[1]


def row(qid, repeat, coverage, risk, **extra):
    from research_agent.nodes.reflect import score
    from research_agent.state import Evaluation

    s = score(Evaluation(citation_coverage=coverage, hallucination_risk=risk))
    return {"id": qid, "repeat": repeat, "status": "completed", "citation_coverage": coverage,
            "hallucination_risk": risk, "score": s, **extra}  # fmt: skip


def run_file(rows):
    return {"meta": {}, "aggregate": aggregate(rows), "questions": rows}


def test_question_set_has_dev_and_held_out_questions():
    qs = load_questions(ROOT / "bench" / "questions.yaml")
    dev, holdout = qs.select("dev"), qs.select("holdout")
    assert len(dev) >= 15 and len(holdout) >= 4
    assert not {q.id for q in dev} & {q.id for q in holdout}
    assert {q.type for q in dev} == {"comparison", "explanation", "current-events", "ambiguous"}
    assert all(q.must_cover for q in qs.questions)


def test_must_cover_recall_counts_terms_in_the_body_only():
    report = "# T\n\nUses HNSW graphs [S1].\n\n## References\n\n- [S1] Postgres docs"
    assert must_cover_recall(report, ["hnsw", "Postgres"]) == 0.5  # "Postgres" is only in the references
    assert must_cover_recall(report, []) == 1.0


def test_aggregate_reports_spread_between_repeats():
    rows = [row("a", 1, 0.8, 0.0), row("b", 1, 0.6, 0.0), row("a", 2, 0.9, 0.0), row("b", 2, 0.7, 0.0)]
    rows.append({"id": "c", "repeat": 1, "status": "failed"})
    agg = aggregate(rows)
    assert (agg["completed"], agg["attempted"]) == (4, 5)
    assert agg["citation_coverage"]["mean"] == pytest.approx(0.75)
    # Repeat means 0.7 and 0.8: their stdev is the run-to-run spread.
    assert agg["citation_coverage"]["stdev_between_repeats"] == pytest.approx(0.0707, abs=1e-3)


def test_compare_shows_deltas_and_worst_regressions():
    a = run_file([row("q1", 1, 0.8, 0.0), row("q2", 1, 0.8, 0.0)])
    b = run_file([row("q1", 1, 0.9, 0.0), row("q2", 1, 0.5, 0.1)])
    result = compare(a, b)
    assert result["deltas"]["hallucination_risk"]["better"] is False
    assert result["worst_regressions"] == [{"id": "q2", "score_delta": pytest.approx(-0.5)}]


def test_gate_fails_on_a_planted_regression_and_passes_otherwise():
    baseline = run_file([row("q1", 1, 0.80, 0.02)])
    assert gate(baseline, run_file([row("q1", 1, 0.78, 0.04)])) == []  # within 5 / 3 points
    failures = gate(baseline, run_file([row("q1", 1, 0.70, 0.02)]))
    assert len(failures) == 1 and "citation coverage fell" in failures[0]
    failures = gate(baseline, run_file([row("q1", 1, 0.80, 0.10)]))
    assert len(failures) == 1 and "hallucination risk rose" in failures[0]


@pytest.mark.parametrize(
    "human,judge,kappa",
    [
        ([True, True, False, False], [True, True, False, False], 1.0),
        ([True, True, False, False], [True, False, False, False], 0.5),  # 3/4 observed, 1/2 by chance
        ([True, False], [False, True], -1.0),
    ],
)
def test_agreement_kappa_matches_hand_worked_values(human, judge, kappa):
    assert agreement(human, judge)["kappa"] == pytest.approx(kappa)


def test_agreement_precision_and_recall_treat_unsupported_as_positive():
    m = agreement([True, True, False, False, False], [True, False, True, False, False])
    assert (m["precision"], m["recall"], m["accuracy"]) == (0.5, 0.5, 0.6)


class CountingSearch:
    def __init__(self):
        self.calls = 0

    def search(self, query, max_results):
        self.calls += 1
        return [SearchResult("A page", "https://a.example/x", f"about {query}")]


class CountingFetcher:
    def __init__(self):
        self.calls = 0

    def fetch(self, url):
        self.calls += 1
        return FetchedPage(url=url, text="body text", title="A page") if "a.example" in url else None


def test_record_then_replay_serves_the_same_web_without_going_live(tmp_path):
    live_search, live_fetch = CountingSearch(), CountingFetcher()
    rec = SnapshotStore(tmp_path, "record")
    s, f = SnapshotSearch(live_search, rec), SnapshotFetcher(live_fetch, rec)
    recorded = (s.search("eiffel height", 5), f.fetch("https://a.example/x"), f.fetch("https://gone.example/"))

    replay_search, replay_fetch = CountingSearch(), CountingFetcher()
    rep = SnapshotStore(tmp_path, "replay")
    s2, f2 = SnapshotSearch(replay_search, rep), SnapshotFetcher(replay_fetch, rep)
    replayed = (s2.search("eiffel height", 5), f2.fetch("https://a.example/x"), f2.fetch("https://gone.example/"))
    assert replayed == recorded and recorded[2] is None  # a failed fetch replays as a failure too
    assert replay_search.calls == replay_fetch.calls == 0
    # Anything not recorded is a counted miss, never a live call.
    assert s2.search("something new", 5) == [] and replay_search.calls == 0
    assert rep.stats() == {"mode": "replay", "hits": 3, "misses": 1, "recorded": 0}


def test_auto_mode_records_misses_then_replays_them(tmp_path):
    live = CountingSearch()
    store = SnapshotStore(tmp_path, "auto")
    s = SnapshotSearch(live, store)
    first, second = s.search("q", 3), s.search("q", 3)
    assert first == second and live.calls == 1 and store.stats()["hits"] == 1


def test_a_separate_judge_model_grades_the_report(settings):
    from langgraph.checkpoint.memory import InMemorySaver

    from research_agent.db.vectors import SqlVectorStore
    from research_agent.llm import HashingEmbedder, model_option
    from research_agent.nodes import Deps
    from research_agent.service import ResearchService
    from tests.fakes import FakeFetcher, FakeLLM, FakeSearch

    writer, judge = FakeLLM(), FakeLLM()
    deps = Deps(
        llm=writer,
        embedder=HashingEmbedder(settings.embedding_dim),
        store=SqlVectorStore(),
        search=FakeSearch(),
        fetcher=FakeFetcher(),
        settings=settings,
        judge_llm=judge,
    )
    svc = ResearchService(settings, deps=deps, checkpointer=InMemorySaver())
    job_id = svc.create_job("What are the key facts about the Eiffel Tower?", auto_approve=True)
    assert svc.run(job_id) == "completed"
    assert [n for n, _ in judge.calls] == ["_Judgement"]
    assert "_Judgement" not in [n for n, _ in writer.calls]
    assert model_option("openai/gpt-4.1").provider == "openai"
    with pytest.raises(ValueError):
        model_option("gpt-4.1")


def test_replayed_runs_reuse_the_recorded_plan(settings, tmp_path):
    """Replaying the plan is what makes the agent repeat the same searches."""
    from langgraph.checkpoint.memory import InMemorySaver

    from research_agent.db.vectors import SqlVectorStore
    from research_agent.llm import HashingEmbedder
    from research_agent.nodes import Deps
    from research_agent.service import ResearchService
    from tests.fakes import FakeFetcher, FakeLLM, FakeSearch

    def run_with(mode):
        llm, store = FakeLLM(), SnapshotStore(tmp_path, mode)
        deps = Deps(
            llm=llm,
            embedder=HashingEmbedder(settings.embedding_dim),
            store=SqlVectorStore(),
            search=SnapshotSearch(FakeSearch(), store),
            fetcher=SnapshotFetcher(FakeFetcher(), store),
            settings=settings,
            snapshots=store,
        )
        svc = ResearchService(settings, deps=deps, checkpointer=InMemorySaver())
        job_id = svc.create_job("What are the key facts about the Eiffel Tower?", auto_approve=True)
        assert svc.run(job_id) == "completed"
        return llm, store, svc.state(job_id).plan

    rec_llm, _, rec_plan = run_with("record")
    rep_llm, rep_store, rep_plan = run_with("replay")
    assert "_PlanOut" in [n for n, _ in rec_llm.calls] and "_PlanOut" not in [n for n, _ in rep_llm.calls]
    assert rep_plan == rec_plan and rep_store.stats()["misses"] == 0
