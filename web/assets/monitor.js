const pct = v => (v == null ? "-" : Math.round(v * 100) + "%");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function heroTile(label, value, sub) {
  return `<div class="surface-card hero-kpi"><div class="kpi-label">${label}</div><div class="kpi-val">${value}</div><div class="kpi-sub">${sub}</div></div>`;
}

function statRow(label, value) {
  return `<div class="kv-row"><span>${label}</span><strong class="mono">${value}</strong></div>`;
}

function barRow(label, count, maxVal) {
  const w = maxVal > 0 ? Math.max(5, Math.round((count / maxVal) * 100)) : 0;
  return `<div class="bar-item"><span class="bar-name">${esc(label)}</span><div class="bar-bg"><div class="bar-fg" style="width:${w}%"></div></div><span class="bar-val mono">${count}</span></div>`;
}

async function refresh() {
  const m = await (await fetch("/api/v1/metrics")).json();
  const cb = m.system?.circuit_breakers || {};
  const d = m.daily_usage || {};
  const b = m.budgets || {};

  document.getElementById("statusLine").textContent =
    `Uptime ${m.uptime_minutes} min | ${m.system?.catalog?.total_products?.toLocaleString() || 0} products indexed | ${(m.system?.cached_embeddings || 0).toLocaleString()} cached vectors`;

  document.getElementById("alerts").innerHTML = m.alerts.length
    ? m.alerts.map(a => `<div class="alert-strip err">${esc(a)}</div>`).join("")
    : `<div class="alert-strip ok"><span class="dot"></span> Healthy. All latency and error thresholds are within target.</div>`;

  const p50 = m.latency_p50_ms == null ? "-" : `${Math.round(m.latency_p50_ms)} ms`;
  const p95 = m.latency_p95_ms == null ? "-" : `${Math.round(m.latency_p95_ms)} ms`;
  document.getElementById("heroKpis").innerHTML = [
    heroTile("Live Latency (P50 / P95)", `${p50} / ${p95}`, `Retrieval P50: ${m.retrieval_p50_ms == null ? "-" : m.retrieval_p50_ms + " ms"}`),
    heroTile("Grounding Quality", pct(m.avg_grounding_score), `Grounded share: ${pct(m.grounded_rate)}`),
    heroTile("Cache Hit Rate", pct(m.cache_hit_rate), `Semantic hits: ${pct(m.semantic_cache_rate)}`),
    heroTile("Daily LLM Budget", `${d.llm_calls || 0} / ${b.global_daily_calls_limit || 0}`, `${(d.tokens_used || 0).toLocaleString()} tokens used today`),
  ].join("");

  const callPct = b.global_daily_calls_limit ? Math.min(100, Math.round(((d.llm_calls || 0) / b.global_daily_calls_limit) * 100)) : 0;
  const tokPct = b.global_daily_tokens_limit ? Math.min(100, Math.round(((d.tokens_used || 0) / b.global_daily_tokens_limit) * 100)) : 0;
  document.getElementById("budgetPanel").innerHTML = `
    <div class="meter"><div class="meter-row"><span>LLM Calls</span><span class="mono">${callPct}%</span></div><div class="bar-bg"><div class="bar-fg" style="width:${callPct}%"></div></div></div>
    <div class="meter"><div class="meter-row"><span>Token Cap</span><span class="mono">${tokPct}%</span></div><div class="bar-bg"><div class="bar-fg" style="width:${tokPct}%"></div></div></div>
    ${statRow("LLM Circuit Breaker", cb.llm?.state || "CLOSED")}
    ${statRow("Embedding Circuit Breaker", cb.embeddings?.state || "CLOSED")}`;

  document.getElementById("opsPanel").innerHTML = [
    statRow("Requests Tracked", m.requests),
    statRow("CRAG Hop-2 Correction Rate", pct(m.crag_correction_rate)),
    statRow("Rate Limited (HTTP 429)", d.rate_limited ?? 0),
    statRow("Guardrail Blocks", d.blocked_requests ?? 0),
    statRow("User Helpfulness", `${pct(m.helpful_rate)} (${m.feedback_count} votes)`),
  ].join("");

  const strats = Object.entries(m.by_strategy || {});
  const intents = Object.entries(m.by_intent || {});
  const maxS = Math.max(1, ...strats.map(([, c]) => c));
  const maxI = Math.max(1, ...intents.map(([, c]) => c));
  document.getElementById("mixPanel").innerHTML =
    (strats.length ? strats.map(([k, v]) => barRow(k, v, maxS)).join("") : '<div class="muted-small">No requests recorded yet.</div>') +
    (intents.length ? '<div class="divider"></div>' + intents.map(([k, v]) => barRow(k.replaceAll("_", " "), v, maxI)).join("") : "");

  document.getElementById("reqSummary").textContent = `Showing latest ${(m.recent || []).length} of ${m.requests}`;
  document.getElementById("recent").innerHTML = (m.recent || []).map(r => `<tr>
    <td class="mono muted-cell">${esc(r.time.slice(11, 19))}</td>
    <td class="q-cell">${esc(r.question)}</td>
    <td class="mono">${esc(r.strategy)}</td>
    <td>${esc(r.intent.replaceAll("_", " "))}</td>
    <td><span class="tag tag-${esc(r.kind)}">${esc(r.kind)}</span></td>
    <td class="mono">${r.grounding_score == null ? "-" : Math.round(r.grounding_score * 100) + "%"}</td>
    <td>${esc(r.cache_status)}</td>
    <td class="mono">${r.latency_ms} ms</td>
  </tr>`).join("") || '<tr><td colspan="8" class="empty-msg">No requests logged yet.</td></tr>';

  document.getElementById("lastUpdated").textContent = "Updated " + new Date().toLocaleTimeString();
}

document.getElementById("refreshBtn").onclick = refresh;
refresh();
setInterval(refresh, 5000);
