"""Live progress (server-sent events) and a different model per step."""

import json
import threading

import httpx
import pytest

from research_agent.live import MAX_WATCHERS
from research_agent.llm import OpenAILLM, metered
from research_agent.service import default_deps
from tests.fakes import FakeLLM
from tests.test_workflow import client, sql_deps, svc, wait_for  # noqa: F401

QUESTION = "What are the key facts about the Eiffel Tower?"


def sse(text):
    blocks = [b for b in text.split("\n\n") if b.startswith("event: ")]
    return [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in blocks]


def test_a_watcher_sees_progress_and_the_report_being_written(client, svc):  # noqa: F811
    go, watching = threading.Event(), threading.Event()
    write, watch = svc.deps.llm.text, svc.live.watch
    svc.deps.llm.text = lambda *a, **kw: go.wait(10) and write(*a, **kw)

    def watch_then_go(job_id):
        queue = watch(job_id)
        go.set()
        watching.set()
        return queue

    svc.live.watch = watch_then_go
    job_id = client.post("/research", json={"question": QUESTION, "auto_approve": True}).json()["job_id"]
    r = client.get(f"/research/{job_id}/events")  # returns once the job is done
    assert r.headers["content-type"].startswith("text/event-stream") and watching.is_set()
    events = sse(r.text)
    kinds = [k for k, _ in events]
    assert "update" in kinds and "reset" in kinds and kinds[-1] == "done"
    draft = "".join(data for kind, data in events if kind == "draft")
    report = client.get(f"/research/{job_id}/report").text
    assert len(draft) > 100 and draft.strip() in report
    assert not svc.live._watchers and not svc.live._drafts  # nothing left behind

    assert sse(client.get(f"/research/{job_id}/events").text) == [("done", None)]  # already finished
    assert client.get("/research/nope/events").status_code == 404
    svc.live._watchers[job_id] = [None] * MAX_WATCHERS
    assert client.get(f"/research/{job_id}/events").status_code == 429
    svc.live._watchers.clear()


def test_each_step_can_use_its_own_model(svc):  # noqa: F811
    small = FakeLLM()
    svc.deps.routes = {"verify": small, "rerank": small}
    job_id = svc.create_job(QUESTION, auto_approve=True)
    assert svc.run(job_id) == "completed"
    assert {name for name, _ in small.calls} == {"_Verdicts", "_Scores"}
    main = {name for name, _ in svc.deps.llm.calls}
    assert "_ClaimsOut" in main and "text" in main and "_Scores" not in main


def test_model_routes_come_from_settings(settings):
    s = settings.model_copy(update={"model_routes": {"verify": "openai/gpt-4.1-nano"}, "anthropic_api_key": None})
    deps = default_deps(s)
    assert deps.llm_for("verify").model == "gpt-4.1-nano" and deps.llm_for("writer") is deps.llm
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        default_deps(s.model_copy(update={"model_routes": {"verify": "anthropic/claude-haiku-5-5"}}))


def test_openai_text_streams_and_starts_again_after_a_cut_off_reply(settings, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    llm, calls, seen = OpenAILLM(settings), [], []

    def chunk(text=None, usage=None):
        choices = [] if usage else [{"index": 0, "delta": {"content": text}, "finish_reason": None}]
        body = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": choices}
        return f"data: {json.dumps(body | {'usage': usage})}\n\n"

    def handler(req):
        calls.append(json.loads(req.content))
        out = chunk("Hello ") if len(calls) == 1 else chunk("Hello ") + chunk("world")
        if len(calls) > 1:
            usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
            usage["prompt_tokens_details"] = {"cached_tokens": 512}
            out += chunk(usage=usage)
        return httpx.Response(200, text=out + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})

    import openai

    http = httpx.Client(transport=httpx.MockTransport(handler))
    llm.client = openai.OpenAI(api_key="k", http_client=http, max_retries=0)
    with metered() as meter:
        assert llm.text("s", "u", on_text=seen.append) == "Hello world"
    assert seen == [None, "Hello ", None, "Hello ", "world"]
    assert len(calls) == 2 and meter.calls == 1
    # 512 of the 1,000 prompt tokens came from OpenAI's cache, at a quarter of the price.
    assert meter.cached_tokens == 512
    assert meter.cost_usd == pytest.approx((488 * 0.40 + 512 * 0.10 + 100 * 1.60) / 1_000_000)
