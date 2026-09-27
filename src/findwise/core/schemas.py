"""Pydantic v2 domain models and API request/response contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

StrategyId = Literal[
    "S0_none",
    "S1_bm25",
    "S2_dense",
    "S3_hybrid_rrf",
    "S4_multi_algo_mmr",
    "S5_agentic_crag",
]
FusionMethod = Literal["rrf", "dbsf", "comb_mnz"]
IntentType = Literal[
    "compatibility",
    "fact_lookup",
    "opinion_consensus",
    "comparative_multi_hop",
    "general_product",
    "blocked_injection",
    "out_of_scope",
]
SufficiencyGrade = Literal["STRONG", "AMBIGUOUS", "INSUFFICIENT", "SKIPPED"]
AnswerKind = Literal["grounded", "general", "not_sure", "fallback", "no_evidence", "blocked"]


class AlgorithmScores(BaseModel):
    bm25: float = 0.0
    bm25_plus: float = 0.0
    phrase_tfidf: float = 0.0
    char_ngram: float = 0.0
    qlm_dirichlet: float = 0.0
    dense: float = 0.0
    hyde_dense: float = 0.0
    fused: float = 0.0
    rerank: float = 0.0


class PassageHit(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    asin: str
    source: str
    rating: float | None = None
    text: str
    highlight: str = ""
    score: float
    cited: bool = False
    scores: AlgorithmScores = Field(default_factory=AlgorithmScores)


class AgentStep(BaseModel):
    step: str
    status: Literal["completed", "skipped", "triggered", "blocked", "degraded"]
    latency_ms: float
    detail: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationReport(BaseModel):
    grounding_score: float = Field(ge=0.0, le=1.0)
    citation_coverage: float = Field(ge=0.0, le=1.0)
    entity_grounding: float = Field(ge=0.0, le=1.0)
    unsupported_entities: list[str] = Field(default_factory=list)
    invalid_citations_dropped: list[int] = Field(default_factory=list)
    verdict: Literal["VERIFIED", "PARTIALLY_GROUNDED", "UNVERIFIED", "ABSTAINED", "BYPASSED"]
    notes: str = ""


class AskRequest(BaseModel):
    asin: str = Field(..., min_length=4, max_length=32, examples=["6073894996"])
    question: str = Field(..., min_length=2, max_length=500, examples=["Can it charge an iPad?"])
    strategy: StrategyId = Field(default="S5_agentic_crag")
    top_k: int = Field(default=8, ge=1, le=15)
    fusion: FusionMethod = Field(default="rrf")
    use_mmr: bool = Field(default=True)
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    use_reranker: bool = Field(default=True)
    enable_hyde: bool = Field(default=True)
    enable_verification: bool = Field(default=True)


class RetrieveRequest(BaseModel):
    asin: str = Field(..., min_length=4, max_length=32)
    question: str = Field(..., min_length=2, max_length=500)
    strategy: StrategyId = Field(default="S4_multi_algo_mmr")
    top_k: int = Field(default=8, ge=1, le=15)
    fusion: FusionMethod = Field(default="rrf")
    use_mmr: bool = Field(default=True)
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    use_reranker: bool = Field(default=True)


class CompareRequest(BaseModel):
    asin: str = Field(..., min_length=4, max_length=32)
    question: str = Field(..., min_length=2, max_length=500)
    strategies: list[StrategyId] = Field(
        default_factory=lambda: ["S0_none", "S1_bm25", "S3_hybrid_rrf", "S5_agentic_crag"],
        min_length=2,
        max_length=4,
    )
    top_k: int = Field(default=8, ge=1, le=12)
    fusion: FusionMethod = Field(default="rrf")


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=6, max_length=64)
    helpful: bool
    comment: str = Field(default="", max_length=300)


class ProductSummary(BaseModel):
    asin: str
    title: str
    brand: str = ""
    price: str = ""
    reviews: int = 0
    avg_rating: float | None = None
    examples: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    request_id: str
    asin: str
    product_title: str
    question: str
    normalized_question: str
    strategy: str
    intent: IntentType
    sufficiency: SufficiencyGrade
    crag_hops: int = 1
    kind: AnswerKind
    answer: str
    yes_no: Literal["yes", "no", "none"] = "none"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    consensus: str = ""
    sources: list[int] = Field(default_factory=list)
    passages: list[PassageHit] = Field(default_factory=list)
    verification: VerificationReport | None = None
    trace: list[AgentStep] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    latency_ms: float
    retrieval_ms: float
    llm_ms: float | None = None
    cache_status: Literal["miss", "exact", "semantic"] = "miss"
    cache_similarity: float | None = None
    tokens: int = 0
    degraded: bool = False
    fallback_note: str | None = None


class RetrieveResponse(BaseModel):
    asin: str
    product_title: str
    question: str
    normalized_question: str
    strategy: str
    intent: IntentType
    fusion: FusionMethod
    mmr_enabled: bool
    reranker_enabled: bool
    algorithms_used: list[str]
    retrieval_ms: float
    passages: list[PassageHit]
    fallback_note: str | None = None
