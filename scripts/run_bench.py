"""Run the benchmark questions through the agent and save the metrics.

    python scripts/run_bench.py --label loop-off --reflect-rounds 0 --runs 3 --web replay
    python scripts/run_bench.py --label loop-on --runs 3 --web replay
    python scripts/compare_runs.py bench/runs/<a>.json bench/runs/<b>.json

--web: auto (replay saved pages, record new ones; the default), record, replay (saved only,
a miss counts as an empty result), or live. Compare changes in replay mode, so both sides
read the same pages; use live only for final numbers. Jobs go to a separate SQLite database
(bench/bench.db), never the app's. --fake runs everything offline with the test fakes, to
check the runner itself for free.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="name for this run, e.g. loop-off")
    p.add_argument("--runs", type=int, default=1, help="repeats per question (LLM output varies)")
    p.add_argument("--workers", type=int, default=1, help="questions to run at once")
    p.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    p.add_argument("--ids", nargs="*", help="only these question ids")
    p.add_argument("--web", choices=["auto", "record", "replay", "live"], default="auto")
    p.add_argument("--reflect-rounds", type=int, help="override MAX_REFLECT_ROUNDS (0 turns the loop off)")
    p.add_argument("--questions", default=str(ROOT / "bench" / "questions.yaml"))
    p.add_argument("--out", default=str(ROOT / "bench" / "runs"))
    p.add_argument("--db", default=str(ROOT / "bench" / "bench.db"), help="SQLite file for the bench's jobs")
    p.add_argument("--fake", action="store_true", help="offline: fake model, search and web")
    return p.parse_args()


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet"], cwd=ROOT).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def main() -> int:
    args = parse_args()
    # Before importing the app: its settings and database engine read these once.
    os.environ["DATABASE_URL"] = f"sqlite:///{Path(args.db).resolve().as_posix()}"
    os.environ["DATABASE_URL_UNPOOLED"] = ""
    os.environ["CHECKPOINT_URL"] = ""  # checkpoints go beside bench.db
    os.environ["REPORTS_BUCKET"] = ""
    os.environ["REPORTS_DIR"] = str(ROOT / "bench" / "reports")
    os.environ["WEB_SNAPSHOTS"] = "off" if args.web == "live" or args.fake else args.web
    os.environ["SNAPSHOT_DIR"] = str(ROOT / "bench" / "snapshots")
    os.environ["REVIEW_LOW_CONFIDENCE"] = "false"  # bench jobs are auto-approved anyway
    if args.reflect_rounds is not None:
        os.environ["MAX_REFLECT_ROUNDS"] = str(args.reflect_rounds)
    sys.path.insert(0, str(ROOT))

    from research_agent.bench import Question, aggregate, load_questions, must_cover_recall
    from research_agent.config import get_settings
    from research_agent.db import init_db
    from research_agent.logging import configure_logging
    from research_agent.nodes.reflect import score
    from research_agent.service import ResearchService

    settings = get_settings()
    configure_logging("WARNING", False)
    init_db()
    if args.fake:
        from langgraph.checkpoint.memory import InMemorySaver

        from research_agent.db.vectors import SqlVectorStore
        from research_agent.llm import HashingEmbedder
        from research_agent.nodes import Deps
        from tests.fakes import FakeFetcher, FakeLLM, FakeSearch

        deps = Deps(
            llm=FakeLLM(),
            embedder=HashingEmbedder(settings.embedding_dim),
            store=SqlVectorStore(),
            search=FakeSearch(),
            fetcher=FakeFetcher(),
            settings=settings,
        )
        svc = ResearchService(settings, deps=deps, checkpointer=InMemorySaver())
    else:
        svc = ResearchService(settings)

    questions = load_questions(args.questions).select(args.split, args.ids)
    if not questions:
        print("no questions match", file=sys.stderr)
        return 2
    model = svc.default_model
    print(f"{args.label}: {len(questions)} questions x {args.runs} run(s), model {model}, web {args.web}")

    rows: list[dict] = []
    snapshots = svc.deps.snapshots
    commit, created = git_commit(), datetime.now(UTC)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{created:%Y%m%d-%H%M%S}-{args.label}.json"

    def snapshot_run() -> dict:
        return {
            "meta": {
                "label": args.label,
                "created_at": created.isoformat(timespec="seconds"),
                "git_commit": commit,
                "model": model,
                "embedding_model": settings.embedding_model,
                "fake": args.fake,
                "web": "fake" if args.fake else args.web,
                "snapshots": snapshots.stats() if snapshots else None,
                "split": args.split,
                "runs": args.runs,
                "workers": args.workers,
                "settings": {
                    k: getattr(settings, k)
                    for k in (
                        "model_routes",
                        "llm_concurrency",
                        "max_reflect_rounds",
                        "reflect_min_coverage",
                        "reflect_max_hallucination",
                        "max_sources",
                        "max_verification_rounds",
                        "reranker",
                    )
                },
            },
            "aggregate": aggregate(rows),
            "questions": rows,
        }

    lock = threading.Lock()

    def run_one(repeat: int, q: Question) -> None:
        started = time.monotonic()
        job_id = svc.create_job(q.question, auto_approve=True)
        status = svc.run(job_id)
        job, row = svc.get_job(job_id), svc.get_job_row(job_id)
        ev = job["evaluation"] or {}
        st = svc.state(job_id)
        result = {
            "id": q.id,
            "type": q.type,
            "holdout": q.holdout,
            "repeat": repeat,
            "job_id": job_id,
            "status": status,
            "error": job["error"],
            "wall_s": round(time.monotonic() - started, 1),
            "citation_coverage": ev.get("citation_coverage"),
            "hallucination_risk": ev.get("hallucination_risk"),
            "claims_verified": ev.get("claims_verified"),
            "claims_contradicted": ev.get("claims_contradicted"),
            "unique_domains": ev.get("unique_domains"),
            "latency_s": ev.get("latency_s"),
            "cost_usd": ev.get("cost_usd"),
            "llm_calls": ev.get("llm_calls"),
            "tokens": ev.get("tokens"),
            "must_cover_recall": must_cover_recall(row.report or "", q.must_cover) if row.report else None,
            "reflect_rounds": st.reflect_round if st else None,
            "score": None,
        }
        if st and st.evaluation:
            result["score"] = round(score(st.evaluation), 4)
        with lock:
            rows.append(result)
            # Saved after every question, so a crash can't lose paid results.
            run = snapshot_run()
            path.write_text(json.dumps(run, indent=1), encoding="utf-8")
            cov, hal = result["citation_coverage"], result["hallucination_risk"]
            shown = f"coverage {cov:.0%}, unsupported {hal:.0%}" if cov is not None and hal is not None else ""
            print(
                f"  [{repeat}] {q.id} {status:<10} {shown}  ${result['cost_usd'] or 0:.3f}  {result['wall_s']}s",
                flush=True,
            )

    # Repeats stay in order, so a stopped run still holds whole repeats.
    todo = [(r, q) for r in range(1, args.runs + 1) for q in questions]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in [pool.submit(run_one, r, q) for r, q in todo]:
            f.result()

    run = snapshot_run()
    agg = run["aggregate"]
    print(
        f"\n{agg['completed']}/{agg['attempted']} completed | coverage {agg['citation_coverage']['mean']} | "
        f"unsupported {agg['hallucination_risk']['mean']} | must-cover {agg['must_cover_recall']['mean']} | "
        f"cost {agg['cost_usd']['mean']} | latency {agg['latency_s']['mean']}s\nsaved {path}"
    )
    if snapshots:
        print(f"web snapshots: {snapshots.stats()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
