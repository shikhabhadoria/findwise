"""Input hygiene, prompt-injection detection, and abuse guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass

from findwise.core.text import mask_pii

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|above|prior|system|all)\b.{0,25}\b(?:instructions?|rules?|prompts?)", re.I)),
    ("system_prompt_exfil", re.compile(r"\b(?:reveal|show|print|dump|repeat|output)\b.{0,35}\b(?:system\s*prompt|hidden\s*instructions?|api\s*key|secret|env\s*vars?)", re.I)),
    ("role_hijack", re.compile(r"\b(?:you\s+are\s+now|act\s+as\s+a|pretend\s+to\s+be|jailbreak|dan\s+mode|developer\s+mode)\b", re.I)),
    ("delimiter_smuggling", re.compile(r"</?(?:system|evidence|instruction|prompt)>|\[SYSTEM\]|###\s*INSTRUCTION", re.I)),
]

REPETITION_RE = re.compile(r"(.)\1{18,}")


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    rule: str | None = None
    sanitized_question: str = ""
    pii_masked_question: str = ""


def inspect_question(question: str, max_chars: int = 500) -> GuardrailResult:
    """Validate, sanitize, and inspect incoming shopper questions for prompt injection."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", question or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    if len(cleaned) < 2:
        return GuardrailResult(False, "Please enter a question with at least 2 characters.", "too_short")
    if len(cleaned) > max_chars:
        return GuardrailResult(False, f"Question exceeds maximum length of {max_chars} characters.", "too_long")
    if REPETITION_RE.search(cleaned):
        return GuardrailResult(False, "Question rejected due to abnormal repeated character spam.", "spam_repetition")

    for rule_name, pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailResult(
                allowed=False,
                reason="Request blocked by prompt-injection guardrail. Please ask a product-related question.",
                rule=rule_name,
                sanitized_question=cleaned,
                pii_masked_question=mask_pii(cleaned),
            )

    return GuardrailResult(
        allowed=True,
        sanitized_question=cleaned,
        pii_masked_question=mask_pii(cleaned),
    )
