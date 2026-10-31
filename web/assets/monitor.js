const pct = v => (v == null ? "-" : Math.round(v * 100) + "%");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const tile = (label, value, note = "", tone = "") =>
  `<div class="card kpi-card ${tone}"><div class="kpi-label">${label}</div><div class="kpi-value">${value}</div>${note ? `<div class="kpi-note">${note}</div>` : ""}</div>`;

function barRow(label, count, maxVal) {
  const w = maxVal > 0 ? Math.max(4, Math.round((count / maxVal) * 100)) : 0;
  return `<div class="bar-row"><span class="bar-label">${esc(label)}</span><div class="bar-track"><div class="bar-fill" style="width:${w}%"></div></div><span class="bar-num mono">${count}</span></div>`;
}

async function refresh() {
  const m = await (await fetch("/api/v1/metrics")).json();
  const cb = m.system?.circuit_breakers || {};
  document.getElementById("alerts").innerHTML = m.alerts.length
    ? m.alerts.map(a => `<div class="banner banner-err">${esc(a)}</div>`).join("")
    : `<div class="banner banner-ok"><span class="status-dot"></span> All service health checks passing. LLM breaker: <strong>${esc(cb.llm?.state || "CLOSED")}</strong>, Embedding breaker: <strong>${esc(cb.embeddings?.state || "CLOSED")}</strong>.</div>`;

  const d = m.daily_usage || {};
  const b = m.budgets || {};
  document.getElementById("tiles").innerHTML = [
    tile("Requests Tracked", m.requests, `Uptime: ${m.uptime_minutes} min`),
    tile("Live Latency P50", m.latency_p50_ms == null ? "-" : `${m.latency_p50_ms} ms`, "Uncached end-to-end"),
    tile("Live Latency P95", m.latency_p95_ms == null ? "-" : `${m.latency_p95_ms} ms`, "Target <= 5500 ms", m.latency_p95_ms && m.latency_p95_ms > 5500 ? "kpi-warn" : "kpi-ok"),
    tile("Retrieval P50", m.retrieval_p50_ms == null ? "-" : `${m.retrieval_p50_ms} ms`, "6-algorithm hybrid engine", "kpi-ok"),
    tile("Avg Grounding", pct(m.avg_grounding_score), "Citation & entity verifier", "kpi-ok"),
    tile("Grounded Share", pct(m.grounded_rate), "Evidence-backed answers"),
    tile("Cache Hit Rate", pct(m.cache_hit_rate), `Semantic hits: ${pct(m.semantic_cache_rate)}`, "kpi-ok"),
    tile("CRAG Hop-2 Rate", pct(m.crag_correction_rate), "Self-corrected queries"),
    tile("Rate Limited (429)", d.rate_limited ?? 0, "Public abuse throttles", (d.rate_limited ?? 0) > 0 ? "kpi-warn" : ""),
    tile("Guardrail Blocks", d.blocked_requests ?? 0, "Prompt-injection rejections", (d.blocked_requests ?? 0) > 0 ? "kpi-warn" : ""),
    tile("Cached Embeddings", (m.system?.cached_embeddings ?? 0).toLocaleString(), "SQLite vector cache"),
    tile("User Helpfulness", pct(m.helpful_rate), `${m.feedback_count} deduplicated votes`),
  ].join("");

  const callPct = b.global_daily_calls_limit ? Math.min(100, Math.round(((d.llm_calls || 0) / b.global_daily_calls_limit) * 100)) : 0;
  const tokPct = b.global_daily_tokens_limit ? Math.min(100, Math.round(((d.tokens_used || 0) / b.global_daily_tokens_limit) * 100)) : 0;
  document.getElementById("budgetPanel").innerHTML = `
    <div class="meter-block">
      <div class="meter-head"><span>Daily LLM Calls</span><span class="mono">${d.llm_calls || 0} / ${b.global_daily_calls_limit || 0} (${callPct}%)</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${callPct}%"></div></div>
    </div>
    <div class="meter-block">
      <div class="meter-head"><span>Daily Token Budget</span><span class="mono">${(d.tokens_used || 0).toLocaleString()} / ${(b.global_daily_tokens_limit || 0).toLocaleString()} (${tokPct}%)</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${tokPct}%"></div></div>
    </div>
    <div class="cb-row">
      <span class="pill pill-ok">LLM Breaker: ${esc(cb.llm?.state || "CLOSED")} (trips: ${cb.llm?.total_trips ?? 0})</span>
      <span class="pill pill-ok">Embed Breaker: ${esc(cb.embeddings?.state || "CLOSED")} (trips: ${cb.embeddings?.total_trips ?? 0})</span>
    </div>`;

  const strats = Object.entries(m.by_strategy || {});
  const intents = Object.entries(m.by_intent || {});
  const maxS = Math.max(1, ...strats.map(([, c]) => c));
  const maxI = Math.max(1, ...intents.map(([, c]) => c));
  document.getElementById("mixPanel").innerHTML =
    (strats.length ? strats.map(([k, v]) => barRow(k, v, maxS)).join("") : '<div class="muted-note">No strategy data yet.</div>') +
    (intents.length ? '<div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line)">' + intents.map(([k, v]) => barRow(k, v, maxI)).join("") + "</div>" : "");

  document.getElementById("recent").innerHTML = (m.recent || []).map(r => `<tr>
    <td class="mono">${esc(r.time.slice(11, 19))}</td>
    <td class="mono">${esc(r.strategy)}</td>
    <td>${esc(r.intent)}</td>
    <td>${esc(r.question)}</td>
    <td><span class="pill pill-${esc(r.kind)}">${esc(r.kind)}</span></td>
    <td class="mono">${r.grounding_score == null ? "-" : Math.round(r.grounding_score * 100) + "%"}</td>
    <td class="mono">${r.crag_hops}</td>
    <td>${esc(r.cache_status)}</td>
    <td class="mono">${r.latency_ms} ms</td>
  </tr>`).join("") || '<tr><td colspan="9" class="empty-state">No requests logged yet.</td></tr>';

  document.getElementById("lastUpdated").textContent = "Updated " + new Date().toLocaleTimeString();
}

document.getElementById("refreshBtn").onclick = refresh;
refresh();
setInterval(refresh, 5000);
