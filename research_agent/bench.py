"""Benchmark logic: the question set, per-question metrics, aggregates and run comparisons.

scripts/run_bench.py runs the questions through ResearchService and saves a run file;
scripts/compare_runs.py compares two of them. Every number is averaged over the run's
repeats (LLM output varies), with the spread reported beside it.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from research_agent.evaluation import report_body

# Higher is better for these; the rest (latency, cost, ...) lower is better.
HIGHER_IS_BETTER = {"citation_coverage", "must_cover_recall", "claims_verified", "unique_domains", "score"}
METRICS = [
    "score",
    "citation_coverage",
    "hallucination_risk",
    "must_cover_recall",
    "claims_verified",
    "claims_contradicted",
    "unique_domains",
    "latency_s",
    "cost_usd",
    "llm_calls",
    "tokens",
    "reflect_rounds",
]


@dataclass
class Question:
    id: str
    question: str
    type: str
    must_cover: list[str]
    freshness_required: bool = False
    holdout: bool = False
    notes: str = ""


@dataclass
class QuestionSet:
    questions: list[Question] = field(default_factory=list)

    def select(self, split: str = "dev", ids: list[str] | None = None) -> list[Question]:
        """dev (tuning), holdout (reporting only), or all; ids picks specific questions."""
        qs = [q for q in self.questions if (split == "all") or (q.holdout == (split == "holdout"))]
        return [q for q in qs if q.id in ids] if ids else qs


def load_questions(path: str | Path) -> QuestionSet:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return QuestionSet([Question(**q) for q in raw["questions"]])


def must_cover_recall(report: str, terms: list[str]) -> float:
    """Share of the must-cover terms the report body mentions (case-insensitive substring)."""
    if not terms:
        return 1.0
    body = report_body(report).lower()
    return sum(t.lower() in body for t in terms) / len(terms)


def aggregate(rows: list[dict]) -> dict:
    """Mean and spread of each metric over the completed rows (every question, every repeat).
    The spread is between repeats: each repeat's mean over questions, then their stdev."""
    done = [r for r in rows if r.get("status") == "completed"]
    out: dict = {"completed": len(done), "attempted": len(rows)}
    repeats = sorted({r["repeat"] for r in done})
    for m in METRICS:
        per_repeat = [
            statistics.fmean(vals)
            for rep in repeats
            if (vals := [r[m] for r in done if r["repeat"] == rep and r.get(m) is not None])
        ]
        overall = [r[m] for r in done if r.get(m) is not None]
        out[m] = {
            "mean": round(statistics.fmean(overall), 4) if overall else None,
            "stdev_between_repeats": round(statistics.stdev(per_repeat), 4) if len(per_repeat) > 1 else 0.0,
        }
    return out


def per_question_means(rows: list[dict], metric: str = "score") -> dict[str, float]:
    by_q: dict[str, list[float]] = {}
    for r in rows:
        if r.get("status") == "completed" and r.get(metric) is not None:
            by_q.setdefault(r["id"], []).append(r[metric])
    return {q: statistics.fmean(v) for q, v in by_q.items()}


def compare(a: dict, b: dict, worst: int = 5) -> dict:
    """Aggregate deltas (b - a) and the questions whose score dropped the most."""
    deltas = {}
    for m in METRICS:
        ma, mb = a["aggregate"].get(m, {}).get("mean"), b["aggregate"].get(m, {}).get("mean")
        if ma is None or mb is None:
            continue
        d = mb - ma
        deltas[m] = {
            "a": ma,
            "b": mb,
            "delta": round(d, 4),
            "better": (d > 0) == (m in HIGHER_IS_BETTER) if d else None,
        }
    qa, qb = per_question_means(a["questions"]), per_question_means(b["questions"])
    changes = sorted((qb[q] - qa[q], q) for q in qa.keys() & qb.keys())
    return {
        "deltas": deltas,
        "worst_regressions": [{"id": q, "score_delta": round(d, 4)} for d, q in changes[:worst] if d < 0],
    }


def gate(baseline: dict, run: dict, max_coverage_drop: float = 0.05, max_hallucination_rise: float = 0.03) -> list[str]:
    """CI gate: the reasons a run fails against the baseline (empty = pass)."""
    failures = []
    cov_a = baseline["aggregate"]["citation_coverage"]["mean"]
    cov_b = run["aggregate"]["citation_coverage"]["mean"]
    hal_a = baseline["aggregate"]["hallucination_risk"]["mean"]
    hal_b = run["aggregate"]["hallucination_risk"]["mean"]
    if cov_b is None or hal_b is None:
        return ["the run completed no questions"]
    if cov_a - cov_b > max_coverage_drop:
        failures.append(f"citation coverage fell {cov_a:.1%} -> {cov_b:.1%} (more than {max_coverage_drop:.0%})")
    if hal_b - hal_a > max_hallucination_rise:
        failures.append(f"hallucination risk rose {hal_a:.1%} -> {hal_b:.1%} (more than {max_hallucination_rise:.0%})")
    return failures


def agreement(human: list[bool], judge: list[bool]) -> dict:
    """How well the judge's "unsupported" calls match the human labels.

    Positive = unsupported (what the judge exists to catch). Cohen's kappa is agreement beyond
    what two raters would reach by chance given how often each says "unsupported": 1 is perfect,
    0 is chance level, negative is worse than chance.
    """
    if len(human) != len(judge) or not human:
        raise ValueError("need the same, non-zero number of human and judge labels")
    n = len(human)
    tp = sum(h and j for h, j in zip(human, judge, strict=True))
    tn = sum(not h and not j for h, j in zip(human, judge, strict=True))
    fp = sum(j and not h for h, j in zip(human, judge, strict=True))
    fn = sum(h and not j for h, j in zip(human, judge, strict=True))
    observed = (tp + tn) / n
    p_h, p_j = sum(human) / n, sum(judge) / n
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {
        "n": n,
        "accuracy": round(observed, 3),
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "kappa": round(kappa, 3),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
