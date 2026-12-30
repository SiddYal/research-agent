import threading
import time

import pytest

from research_agent.llm import BudgetExceeded, _record, metered
from research_agent.nodes.retrieve import retrieve_node
from research_agent.nodes.search import ingest_node, search_node
from research_agent.nodes.verify import extract_node, verify_node
from research_agent.parallel import pmap
from research_agent.state import Plan, SubQuestion
from tests.fakes import FakeLLM


def test_order_is_kept_and_the_limit_is_respected():
    running, peak, lock = 0, 0, threading.Lock()

    def work(n):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.02 * (5 - n % 5))  # later items often finish first
        with lock:
            running -= 1
        return n * 10

    assert pmap(work, range(12), 3) == [n * 10 for n in range(12)]
    assert peak == 3


def test_cost_from_threads_counts_and_the_budget_stops_new_calls():
    with metered() as meter:
        pmap(lambda _: _record("gpt-4.1-mini", 1000, 100), range(10), 4)
    assert meter.calls == 10 and meter.input_tokens == 10_000

    started = []

    def spend(n):
        started.append(n)
        _record("gpt-4.1-mini", 1_000_000, 0)
        time.sleep(0.05)

    with metered(budget_usd=0.01), pytest.raises(BudgetExceeded):
        pmap(spend, range(50), 2)
    assert len(started) < 10


def test_first_failure_in_input_order_is_raised():
    def fail(n):
        time.sleep(0.05 if n == 0 else 0.1)
        raise ValueError(n)

    with pytest.raises(ValueError, match="0"):
        pmap(fail, range(3), 3)


class SlowLLM(FakeLLM):
    def structured(self, *args, **kwargs):
        time.sleep(0.15)
        return super().structured(*args, **kwargs)


def test_parallel_nodes_give_the_same_result_sooner(deps, state):
    subquestions = [
        SubQuestion(id=f"Q{n}", question=f"Eiffel Tower fact {n}?", search_queries=[f"eiffel tower {n}"])
        for n in range(1, 7)
    ]
    state.plan = Plan(objective="Facts", scope="Facts", outline=["Facts"], subquestions=subquestions)

    def run(concurrency):
        deps.llm, st = SlowLLM(), state.model_copy(deep=True)
        limits = {"llm_concurrency": concurrency, "search_concurrency": concurrency}
        deps.settings = deps.settings.model_copy(update=limits)
        t0 = time.perf_counter()
        for node in (search_node, ingest_node, retrieve_node, extract_node, verify_node):
            st = st.model_copy(update=node(st, deps))
        took = time.perf_counter() - t0
        return st.model_dump(exclude={"timeline", "cost_usd"}), took, len(deps.llm.calls)

    one, slow, calls = run(1)
    many, fast, same_calls = run(8)
    assert many == one and same_calls == calls and one["verified_claims"]
    assert fast < slow * 0.6
