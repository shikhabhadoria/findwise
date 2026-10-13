"""Independent LLM-as-judge evaluator using a distinct Gemini model from the generator."""

from __future__ import annotations

from typing import Any

from findwise.agent.prompts import JUDGE_PROMPT, JUDGE_SCHEMA, format_evidence_block
from findwise.llm.client import GeminiClient


def judge_answer(
    client: GeminiClient,
    question: str,
    reference: str,
    answer: str,
    passages: list[dict[str, Any]],
    judge_model: str = "gemini-3.5-flash",
) -> dict[str, Any]:
    evidence = format_evidence_block(passages) if passages else "(no evidence retrieved)"
    prompt = JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        evidence=evidence,
        answer=answer,
    )
    out = client.generate(model=judge_model, prompt=prompt, schema=JUDGE_SCHEMA, thinking_level="low")
    return out["json"]
