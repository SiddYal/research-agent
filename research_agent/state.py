"""The single ResearchState object passed between every workflow node.

Nodes return partial updates (a dict of changed fields); LangGraph merges them and
checkpoints the result after each node, which is what makes a job resumable and
each node testable against a fixed state fixture.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ClaimStatus = Literal["verified", "uncertain", "contradicted"]
Stance = Literal["supports", "contradicts", "irrelevant"]


class SubQuestion(BaseModel):
    id: str
    question: str
    search_queries: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    objective: str
    scope: str = ""
    outline: list[str] = Field(default_factory=list)
    subquestions: list[SubQuestion] = Field(default_factory=list)


class Source(BaseModel):
    id: str  # "S1", "S2", ... – the citation key used in the report
    url: str
    title: str = ""
    snippet: str = ""
    query: str = ""
    subquestion_id: str = ""
    domain: str = ""
    published: str | None = None
    fetched: bool = False
    content: str = ""
    quality: float = 0.5
    # "connector": from the user's own documents or data. `content` then carries the text from
    # search to ingest, which clears it.
    kind: Literal["web", "connector"] = "web"
    injection_flags: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    id: str  # "<source_id>-c<n>"
    source_id: str
    text: str
    section: str = ""
    position: int = 0
    flagged: bool = False


class Claim(BaseModel):
    id: str
    text: str
    source_id: str
    chunk_id: str
    subquestion_id: str
    entities: list[str] = Field(default_factory=list)
    numbers: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    confidence: float = 0.5


class Evidence(BaseModel):
    source_id: str
    chunk_id: str
    stance: Stance
    note: str = ""


class VerifiedClaim(Claim):
    status: ClaimStatus = "uncertain"
    supporting_sources: list[str] = Field(default_factory=list)
    contradicting_sources: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    notes: str = ""
    freshness: str | None = None
    final_confidence: float = 0.0


class TimelineEvent(BaseModel):
    node: str
    started_at: datetime
    ended_at: datetime
    duration_ms: int
    success: bool
    error: str | None = None
    cost_usd: float = 0.0
    llm_calls: int = 0
    tokens: int = 0


class Evaluation(BaseModel):
    citation_coverage: float = 0.0
    cited_sources: int = 0
    unique_domains: int = 0
    source_diversity: float = 0.0
    invalid_citations: list[str] = Field(default_factory=list)
    hallucination_risk: float = 0.0
    unsupported_statements: list[str] = Field(default_factory=list)
    claims_total: int = 0
    claims_verified: int = 0
    claims_uncertain: int = 0
    claims_contradicted: int = 0
    injection_flags: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    tokens: int = 0
    llm_calls: int = 0


FollowUpStatus = Literal["planning", "awaiting_approval", "running", "completed", "rejected"]


class FollowUp(BaseModel):
    """A reader's question about a finished report, researched and merged into it."""

    question: str
    asked_at: datetime
    status: FollowUpStatus = "planning"
    subquestion_ids: list[str] = Field(default_factory=list)
    base_cost_usd: float = 0.0  # job cost when asked; each follow-up gets its own budget
    summary: str = ""  # what changed in the report
    changed_sections: list[str] = Field(default_factory=list)
    version: int | None = None  # the report version it produced (None: report unchanged)


class Reflection(BaseModel):
    """One round of the reflection loop: what it tried and whether the draft got better."""

    round: int
    queries: list[str] = Field(default_factory=list)  # searches for evidence
    fixes: int = 0  # sentences to support with new evidence or drop
    drops: int = 0  # sentences to remove
    score_before: float = 0.0
    score_after: float | None = None
    kept: bool | None = None  # did this round's draft become the best one


class ResearchState(BaseModel):
    job_id: str
    question: str
    user_id: int | None = None  # whose connectors to use; credentials never enter the state
    connectors: list[str] = Field(default_factory=list)
    uploads: list[str] = Field(default_factory=list)
    drive_files: list[str] = Field(default_factory=list)
    auto_approve: bool = False
    approved: bool | None = None
    plan: Plan | None = None
    followups: list[FollowUp] = Field(default_factory=list)
    # Subquestions the current pass researches; empty means all of them (the first run).
    active: list[str] = Field(default_factory=list)
    report_versions: list[str] = Field(default_factory=list)  # earlier reports, oldest first
    # Reflection loop (first report only) and the low-confidence review
    reflect_round: int = 0
    reflections: list[Reflection] = Field(default_factory=list)
    reflect_feedback: list[str] = Field(default_factory=list)  # for the writer's next draft
    best_report: str | None = None
    best_evaluation: Evaluation | None = None
    best_score: float | None = None
    low_confidence: bool = False  # shown with a caveat after review or auto-approval
    review_rejected: bool = False
    sources: list[Source] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    retrieved: dict[str, list[str]] = Field(default_factory=dict)  # subquestion id -> chunk ids
    extracted_claims: list[Claim] = Field(default_factory=list)
    verified_claims: list[VerifiedClaim] = Field(default_factory=list)
    verification_round: int = 0
    report: str | None = None
    evaluation: Evaluation | None = None
    timeline: list[TimelineEvent] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0

    def uses_own_data(self) -> bool:
        return bool(self.connectors or self.uploads or self.drive_files)

    def active_subquestions(self) -> list[SubQuestion]:
        subqs = self.plan.subquestions if self.plan else []
        return [sq for sq in subqs if sq.id in self.active] if self.active else subqs

    def require_plan(self) -> Plan:
        """The plan; the planner sets it before any step that reads it."""
        if self.plan is None:
            raise ValueError("no research plan yet")
        return self.plan

    def require_followup(self) -> FollowUp:
        """The follow-up being worked on; only follow-up steps call this."""
        fu = self.pending_followup()
        if fu is None:
            raise ValueError("no follow-up in progress")
        return fu

    def pending_followup(self) -> FollowUp | None:
        """The follow-up being worked on, if any."""
        last = self.followups[-1] if self.followups else None
        return last if last and last.status in ("planning", "awaiting_approval", "running") else None

    def source(self, source_id: str) -> Source | None:
        return next((s for s in self.sources if s.id == source_id), None)

    def chunk_map(self) -> dict[str, Chunk]:
        return {c.id: c for c in self.chunks}

    def next_source_id(self) -> str:
        return f"S{len(self.sources) + 1}"
