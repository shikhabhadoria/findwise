# Agentic CRAG & Self-RAG Pipeline

Findwise executes an explicit, observable **8-node agentic state machine** (`AgenticRAGOrchestrator`) that streams live node telemetry over Server-Sent Events (`POST /api/v1/agent/stream`).

## Execution Graph

1. **`guardrail_check`**: Strips control characters, detects prompt-injection / jailbreak / repetition-spam attacks, and masks PII before logging. Blocked queries terminate immediately at $0 LLM cost.
2. **`intent_routing`**: Classifies query into `compatibility`, `fact_lookup`, `opinion_consensus`, `comparative_multi_hop`, or `general_product`, selecting intent-conditioned retriever weights, MMR $\lambda$, and query decomposition policy.
3. **`semantic_cache`**: Checks Tier-1 exact normalized hash and Tier-2 per-product embedding cosine similarity ($\ge 0.96$). Cache hits bypass synthesis completely.
4. **`multi_algo_retrieval`**: Runs parallel lexical, probabilistic, and dense retrieval over normalized or decomposed sub-queries, followed by fusion, MMR, and LTR reranking.
5. **`crag_grader` (Corrective RAG)**: Grades evidence sufficiency (`STRONG`, `AMBIGUOUS`, `INSUFFICIENT`) using dense top score, lexical overlap, and technical entity coverage.
6. **`crag_corrective_hop` (Conditional Hop-2)**: When Pass 1 is `AMBIGUOUS` or `INSUFFICIENT`, automatically triggers a corrective pass combining **HyDE** (hypothetical specification/review generation via `gemini-2.5-flash` embedded in document space) and **domain lexical query expansion**. Keeps the higher-scoring evidence pool.
7. **`grounded_synthesis`**: Calls `gemini-3.8-flash` with strict `<evidence>...</evidence>` anti-injection delimiters and enforced JSON schema (`answer`, `yes_no`, `not_sure`, `confidence`, `consensus`, `sources`). Falls back cleanly to evidence-only mode if the circuit breaker is open or global budget is reached.
8. **`self_rag_verifier`**: Deterministically audits citations and generated claims in <1 ms:
   - Strips hallucinated out-of-range citation indices.
   - Verifies that every technical entity (phone model, amperage, carrier) in the answer exists in cited passages or the user's question.
   - Outputs `grounding_score`, `citation_coverage`, `entity_grounding`, `unsupported_entities`, and `verdict` (`VERIFIED`, `PARTIALLY_GROUNDED`, `UNVERIFIED`, `ABSTAINED`).
