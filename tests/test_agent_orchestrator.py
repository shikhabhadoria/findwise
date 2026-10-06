"""Tests for intent routing, query decomposition, CRAG grading, Self-RAG verification, and orchestrator."""

from findwise.agent.grader import grade_evidence
from findwise.agent.query_transform import decompose_query, expand_query_lexically
from findwise.agent.router import route_query
from findwise.agent.verifier import verify_grounding
from findwise.core.schemas import AskRequest
from .conftest import FakeLLMClient


def test_intent_router_classifies_queries():
    assert route_query("Will this fit my Galaxy S4?").intent == "compatibility"
    assert route_query("Is it durable and worth buying?").intent == "opinion_consensus"
    assert route_query("Does it charge an iPad and also come with a lightning cable?").intent == "comparative_multi_hop"
    assert route_query("What is the voltage output?").intent == "fact_lookup"


def test_query_decomposition_and_expansion():
    subs = decompose_query("Does it charge an iPad and also include a USB cable?")
    assert len(subs) >= 2
    expanded = expand_query_lexically("Does it fast charge my battery?")
    assert "mah" in expanded or "2.1a" in expanded


def test_self_rag_verifier_drops_invalid_citations_and_flags_unsupported_entities():
    passages = [
        {"n": 1, "text": "Compatible with iPad Air and Galaxy S4 with 2.1A dual USB output."},
    ]
    sources, rep = verify_grounding(
        answer="Yes, it supports iPad Air [1] and also Pixel 9 Pro [99].",
        cited_sources=[1, 99],
        passages=passages,
        not_sure=False,
        question="Does it charge iPad?",
    )
    assert sources == [1]
    assert 99 in rep.invalid_citations_dropped
    assert any("pixel" in e for e in rep.unsupported_entities)


def test_orchestrator_end_to_end_and_cache_hit(test_service):
    req = AskRequest(asin="TESTCHARGER", question="Can it charge an iPad?", strategy="S5_agentic_crag")
    resp1 = test_service.orchestrator.run(req)
    assert resp1.kind == "grounded"
    assert resp1.yes_no == "yes"
    assert resp1.sources == [1, 2]
    assert resp1.verification is not None and resp1.verification.grounding_score > 0.5
    assert resp1.cache_status == "miss"

    # Exact repeat hits semantic cache with zero extra LLM calls
    calls_before = test_service.llm.calls
    resp2 = test_service.orchestrator.run(req)
    assert resp2.cache_status == "exact"
    assert test_service.llm.calls == calls_before


def test_orchestrator_falls_back_gracefully_on_llm_outage(test_service):
    test_service.orchestrator.llm = FakeLLMClient(fail=True)  # type: ignore[assignment]
    req = AskRequest(asin="TESTCHARGER", question="Does it have a blue LED?", strategy="S5_agentic_crag")
    resp = test_service.orchestrator.run(req)
    assert resp.degraded is True
    assert resp.kind == "fallback"
    assert len(resp.passages) >= 3
