"""Calibrate the hallucination judge against human labels.

1. Export statements to label, from benchmark jobs (run scripts/run_bench.py first):

       python scripts/judge_labels.py export --n 40

   This writes bench/judge_labels.jsonl: one statement per line, with the verified claims the
   judge sees for that report and "label": null.

2. Label them by hand. For each line set "label" to "supported" or "unsupported", using the
   judge's own rule: a statement is supported if every factual assertion in it is backed by
   the listed claims (paraphrase and synthesis are fine), or if it makes no factual assertion;
   unsupported if it asserts any fact, figure or name not in the claims. Decide from the claims
   alone, without looking at what any model said.

3. Score candidate judge models against your labels:

       python scripts/judge_labels.py score --models openai/gpt-4.1-mini anthropic/claude-haiku-5-5

   It prints accuracy, precision, recall and Cohen's kappa for each, treating "unsupported"
   as the positive class. Record the numbers in docs/evals.md and set JUDGE_MODEL to the
   model that agrees best and differs from the writer.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "bench" / "judge_labels.jsonl"


def export(args) -> int:
    import os

    os.environ["DATABASE_URL"] = f"sqlite:///{Path(args.db).resolve().as_posix()}"
    os.environ["DATABASE_URL_UNPOOLED"] = ""
    os.environ["CHECKPOINT_URL"] = ""  # the bench's checkpoints sit beside bench.db
    sys.path.insert(0, str(ROOT))
    from research_agent.evaluation import report_body, statements
    from research_agent.service import ResearchService

    if LABELS.exists() and not args.force:
        print(f"{LABELS} exists (it may hold your labels); pass --force to overwrite", file=sys.stderr)
        return 2
    svc = ResearchService()
    jobs = [j for j in svc.list_jobs(limit=500) if j["status"] == "completed"]
    pool = []
    for j in jobs:
        st = svc.state(j["job_id"])
        if not st or not st.report:
            continue
        claims = [c.text for c in st.verified_claims if c.status == "verified"]
        for sent in statements(report_body(st.report)):
            pool.append({"job_id": j["job_id"], "question": st.question, "statement": sent, "claims": claims})
    if not pool:
        print("no completed benchmark jobs found; run scripts/run_bench.py first", file=sys.stderr)
        return 2
    random.Random(args.seed).shuffle(pool)
    picked = pool[: args.n]
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    with LABELS.open("w", encoding="utf-8") as f:
        for i, row in enumerate(picked, 1):
            f.write(json.dumps({"id": f"s{i:03d}", **row, "label": None}, ensure_ascii=False) + "\n")
    print(f"wrote {len(picked)} statements from {len({r['job_id'] for r in picked})} reports to {LABELS}")
    return 0


def score(args) -> int:
    sys.path.insert(0, str(ROOT))
    from research_agent.bench import agreement
    from research_agent.config import get_settings
    from research_agent.evaluation import judge_statements
    from research_agent.llm import make_llm, model_option

    rows = [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    labelled = [r for r in rows if r.get("label") in ("supported", "unsupported")]
    if not labelled:
        print(f"no labels yet in {LABELS}: set each 'label' to supported or unsupported", file=sys.stderr)
        return 2
    print(f"{len(labelled)} of {len(rows)} statements labelled\n")
    human = [r["label"] == "unsupported" for r in labelled]
    settings = get_settings()
    results = {}
    for model_id in args.models:
        llm = make_llm(settings, model_option(model_id))
        verdicts = []
        # One call per statement, with its report's claims: the same question evaluate() asks.
        for r in labelled:
            verdicts.append(0 in judge_statements(llm, r["claims"], [r["statement"]]))
        results[model_id] = agreement(human, verdicts)
        m = results[model_id]
        print(
            f"{model_id:<34} accuracy {m['accuracy']:.2f}  precision {m['precision']}  "
            f"recall {m['recall']}  kappa {m['kappa']:.2f}  {m['confusion']}"
        )
    out = ROOT / "bench" / "judge_results.json"
    out.write_text(json.dumps({"labelled": len(labelled), "results": results}, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="sample statements to label from benchmark jobs")
    e.add_argument("--n", type=int, default=40)
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--db", default=str(ROOT / "bench" / "bench.db"))
    e.add_argument("--force", action="store_true")
    s = sub.add_parser("score", help="compare judge models with your labels")
    s.add_argument("--models", nargs="+", required=True)
    args = p.parse_args()
    return export(args) if args.cmd == "export" else score(args)


if __name__ == "__main__":
    sys.exit(main())
