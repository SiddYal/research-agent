from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Role = Literal["planner", "sanitize", "rerank", "extract", "verify", "writer", "reflect"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM provider. Left unset, it is picked from whichever API key is present.
    llm_provider: Literal["openai", "anthropic"] | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    anthropic_model: str = "claude-haiku-5-5"
    # A different model for some steps, as JSON: {"verify": "openai/gpt-4.1-nano"}. Steps not
    # named use the job's model. Measure quality on the benchmark before changing these.
    model_routes: dict[Role, str] = {}
    llm_timeout_s: float = 120.0
    llm_max_attempts: int = 4
    # How many independent calls one job makes at once. Each running job has its own allowance.
    llm_concurrency: int = 8
    search_concurrency: int = 2  # low: DuckDuckGo throttles, and then returns empty results

    # Embeddings: OpenAI when a key is present, otherwise a local hashing embedder.
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # Search
    tavily_api_key: str | None = None
    results_per_query: int = 5
    max_sources: int = 15
    fetch_timeout_s: float = 15.0
    page_cache_hours: float = 24.0  # reuse pages fetched by any job this recently; 0 = off
    max_doc_chars: int = 40_000

    # Planning / retrieval / verification
    max_subquestions: int = 5
    chunk_tokens: int = 450
    chunk_overlap_tokens: int = 50
    retrieval_candidates: int = 20
    top_k_chunks: int = 6
    reranker: Literal["llm", "none"] = "llm"
    max_claims_per_subquestion: int = 6
    max_verification_rounds: int = 1
    llm_sanitizer: bool = True

    # Reflection: after scoring, redo weak drafts (find evidence for unsupported or uncited
    # sentences, or drop them) while the score improves. Score = coverage - 2 * hallucination.
    max_reflect_rounds: int = 2
    # The hallucination judge, as "<provider>/<model>". Unset = the writer's model, which then
    # grades its own work; a different model avoids that bias (see docs/evals.md).
    judge_model: str | None = None
    reflect_min_coverage: float = 0.8
    reflect_max_hallucination: float = 0.05
    # A final report still below these pauses for the user's review (auto-approved jobs just
    # get a caveat). Looser than the reflection targets, so only clearly weak reports pause.
    review_low_confidence: bool = True
    review_min_coverage: float = 0.6
    review_max_hallucination: float = 0.15

    # Bench: record or replay the web so before/after comparisons see the same pages.
    # off | record (live, saved) | replay (saved only; a miss is empty) | auto (saved, else record)
    web_snapshots: Literal["off", "record", "replay", "auto"] = "off"
    snapshot_dir: str = "bench/snapshots"

    # Follow-up questions on a finished report (each researches a smaller slice)
    followup_max_subquestions: int = 3
    followup_max_sources: int = 8

    # Storage. On Neon, DATABASE_URL is the pooled endpoint for app queries and
    # DATABASE_URL_UNPOOLED the direct one for migrations and the checkpointer.
    database_url: str = "sqlite:///./data/research.db"
    database_url_unpooled: str | None = None
    checkpoint_url: str | None = None  # defaults to a sibling of database_url
    reports_dir: str = "./data/reports"

    # Object storage for report artifacts (any S3-compatible service; `neon deploy`
    # writes the AWS_* variables). Off unless REPORTS_BUCKET is set.
    reports_bucket: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_endpoint_url_s3: str | None = None
    aws_region: str | None = None

    # Guardrails for the public API
    rate_limit: str = "5/minute"
    daily_cost_cap_usd: float = 2.00  # all users together
    user_daily_cost_cap_usd: float = 0.50  # each signed-in user
    max_job_cost_usd: float = 0.50
    worker_threads: int = 2

    # Sign-in. "github": GitHub OAuth, each user sees only their own jobs (required when
    # hosted). "local": no sign-in; every request is one built-in local user, which also
    # owns jobs from before sign-in existed. Unset: github if a client id is set, else local.
    auth_mode: Literal["github", "local"] | None = None
    github_client_id: str | None = None
    github_client_secret: str | None = None
    session_secret: str | None = None  # signs the session cookie; random per process if unset
    allowed_github_users: str | None = None  # comma-separated logins; unset = anyone
    secure_cookies: bool = False  # set true behind HTTPS so the cookie is never sent over plain HTTP

    # Connectors: research a user's own documents and data beside the web.
    connectors_enabled: str = "uploads,postgres,gdrive"  # comma-separated; MCP servers are listed below
    connector_results_per_query: int = 3
    connector_max_sources: int = 8  # per research pass, on top of the web sources
    connector_max_chars: int = 200_000  # per document
    connector_timeout_s: float = 20.0
    upload_max_mb: int = 10
    upload_max_files: int = 20  # per user
    # Encrypts stored connector credentials: one Fernet key, or several separated by commas
    # (the first encrypts, all decrypt) to rotate. Unset: connectors that need credentials are off.
    vault_key: str | None = None
    google_client_id: str | None = None
    google_client_secret: str | None = None
    # Remote MCP servers to research, as JSON; set by the operator, never by users:
    # {"notes": {"label": "Team notes", "url": "https://...", "search_tool": "search", "read_tool": "get"}}
    mcp_servers: dict[str, dict] = {}

    log_level: str = "INFO"
    log_json: bool = False

    @field_validator("database_url", "database_url_unpooled", "checkpoint_url", mode="after")
    @classmethod
    def _psycopg_driver(cls, url: str | None) -> str | None:
        """Hosted Postgres (Neon, Render) hands out postgres:// URLs; SQLAlchemy needs the driver named."""
        if not url:
            return None
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url.removeprefix(prefix)
        return url

    @field_validator(
        "reports_bucket",
        "auth_mode",
        "github_client_id",
        "github_client_secret",
        "session_secret",
        "allowed_github_users",
        "vault_key",
        "google_client_id",
        "google_client_secret",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, v):
        return v or None

    @property
    def resolved_auth_mode(self) -> Literal["github", "local"]:
        return self.auth_mode or ("github" if self.github_client_id else "local")

    @property
    def allowed_logins(self) -> set[str] | None:
        if not self.allowed_github_users:
            return None
        return {u.strip().lower() for u in self.allowed_github_users.split(",") if u.strip()}

    @property
    def migration_url(self) -> str:
        """Direct connection for schema changes (a pooler can't hold session state)."""
        return self.database_url_unpooled or self.database_url

    @property
    def provider(self) -> Literal["openai", "anthropic"]:
        if self.llm_provider:
            return self.llm_provider
        if self.openai_api_key:
            return "openai"
        if self.anthropic_api_key:
            return "anthropic"
        raise RuntimeError("No LLM configured: set OPENAI_API_KEY or ANTHROPIC_API_KEY.")

    @property
    def model(self) -> str:
        return self.openai_model if self.provider == "openai" else self.anthropic_model

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


@lru_cache
def get_settings() -> Settings:
    return Settings()
