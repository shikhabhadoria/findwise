# Security, Guardrails & Public Rate Limiting

Because Findwise is deployed on public domains using a shared Gemini API key, defense-in-depth is engineered into every request path.

## Loopholes Fixed from Prototype Deployments

1. **Reverse-Proxy IP Spoofing / Collapsing**: Naively reading `request.client.host` collapses all visitors behind Caddy to `127.0.0.1`, while blindly trusting `X-Forwarded-For` lets attackers spoof arbitrary IPs. `resolve_client_ip()` only parses forwarded headers when the TCP peer belongs to `TRUSTED_PROXIES` and selects the rightmost non-trusted IP.
2. **API Key Leakage in URLs & Logs**: Gemini credentials are sent exclusively in the `x-goog-api-key` HTTP header (never `?key=...`), and `SecretRedactingFilter` scrubs keys from all JSON logs and exception strings.
3. **Cost-Amplification Attacks on `/compare`**: Endpoints carry explicit quota weights (`/retrieve`: `0.5`, `/ask`: `1.0`, `/agent/stream`: `1.25`, `/compare`: `2.0–3.0`).
4. **Persistent Global Daily Budget Circuit Breaker**: Daily Gemini calls (`GLOBAL_DAILY_LLM_CALLS`) and tokens (`GLOBAL_DAILY_TOKEN_BUDGET`) are tracked in WAL SQLite so container restarts never reset cost caps. If exhausted, the API automatically degrades to **Retrieval-Only Fallback Mode** rather than incurring runaway billing.
5. **Memory-Safe Rate Limiter**: Client IP buckets are stored in an `OrderedDict` capped at `10,000` active keys with automatic LRU eviction.
6. **Multi-Window Enforcement**: Every client IP is bounded simultaneously by:
   - Token-bucket burst (`RATE_LIMIT_BURST=6`)
   - Sliding 1-minute window (`RATE_LIMIT_PER_MINUTE=12`)
   - Sliding 1-hour window (`RATE_LIMIT_PER_HOUR=60`)
   - Sliding 24-hour window (`RATE_LIMIT_PER_DAY=180`)
   Standard headers (`X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, `Retry-After`) are emitted on responses and HTTP 429 rejections.
7. **Payload & Prompt Guardrails**: `MaxBodySize` rejects bodies `> 32 KB` with HTTP 413; `inspect_question()` blocks instruction overrides, prompt exfiltration, role hijacking, delimiter smuggling, and spam repetition before retrieval/LLM execution.
8. **Feedback Integrity**: `/api/v1/feedback` verifies `request_id` exists in SQLite and deduplicates votes per `(request_id, client_hash)`.
