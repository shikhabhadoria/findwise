const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

const STRAT_LABELS = {
  S0_none: "S0 · No-Retrieval Baseline",
  S1_bm25: "S1 · BM25Okapi",
  S2_dense: "S2 · Dense Gemini Embeddings",
  S3_hybrid_rrf: "S3 · Hybrid RRF",
  S4_multi_algo_mmr: "S4 · 6-Algo Fusion + MMR + LTR",
  S5_agentic_crag: "S5 · Agentic CRAG + Self-RAG",
};

const KIND_LABELS = {
  grounded: "✓ Grounded in Evidence",
  general: "⚠ Labelled General Guidance",
  not_sure: "Abstained (Not in KB)",
  fallback: "Degraded Evidence-Only Fallback",
  no_evidence: "⚠ No Evidence Checked",
  blocked: "🛡 Blocked by Guardrail",
};

let currentProduct = null;
let strategy = "S5_agentic_crag";

async function apiJson(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || data.detail || `HTTP ${r.status}`);
  return data;
}

async function refreshQuota() {
  try {
    const q = await apiJson("/api/v1/limits");
    const rem = Math.max(0, q.per_minute.limit - q.per_minute.used);
    $("#quotaPill").textContent = `Quota: ${rem.toFixed(0)}/${q.per_minute.limit}/min · Global: ${q.global_daily_calls.used}/${q.global_daily_calls.limit}/day`;
  } catch {}
}

function getLabOptions() {
  return {
    strategy,
    top_k: Number($("#topKRange").value),
    fusion: $("#fusionSel").value,
    use_mmr: $("#chkMmr").checked,
    mmr_lambda: Number($("#mmrRange").value),
    use_reranker: $("#chkRerank").checked,
    enable_hyde: $("#chkHyde").checked,
    enable_verification: $("#chkVerify").checked,
  };
}

async function loadProducts(q = "") {
  const list = await apiJson("/api/v1/products?limit=40&q=" + encodeURIComponent(q));
  $("#catCount").textContent = `${list.length} shown`;
  $("#plist").innerHTML = list.map(p => `
    <div class="pitem ${currentProduct && currentProduct.asin === p.asin ? "on" : ""}" data-a="${esc(p.asin)}">
      ${esc(p.title.length > 84 ? p.title.slice(0, 84) + "…" : p.title)}
      <div class="meta">${esc(p.brand || "Generic")} ${p.price ? "· " + esc(p.price) : ""} · ${p.reviews} reviews${p.avg_rating ? " · ★" + p.avg_rating : ""}</div>
    </div>`).join("") || '<div class="empty">No matching products.</div>';
  document.querySelectorAll(".pitem").forEach(el => { el.onclick = () => selectProduct(el.dataset.a); });
  if (!currentProduct && list.length) selectProduct(list[0].asin);
}

async function selectProduct(asin) {
  currentProduct = await apiJson("/api/v1/products/" + encodeURIComponent(asin));
  document.querySelectorAll(".pitem").forEach(el => el.classList.toggle("on", el.dataset.a === asin));
  $("#product").innerHTML = `
    <h2>${esc(currentProduct.title)}</h2>
    <div class="product-meta">
      <span>Brand: <b>${esc(currentProduct.brand || "Unknown")}</b></span>
      ${currentProduct.price ? `<span>Price: <b>${esc(currentProduct.price)}</b></span>` : ""}
      <span><b>${currentProduct.reviews}</b> customer reviews</span>
      ${currentProduct.avg_rating ? `<span>Avg ★${currentProduct.avg_rating}</span>` : ""}
      <span>ASIN <code>${esc(asin)}</code></span>
    </div>
    ${currentProduct.examples.length ? `
      <div style="margin-top:12px;font-size:12px;color:var(--muted)">Unseen test-set shopper questions (click to load):</div>
      <div class="chips">${currentProduct.examples.map(q => `<button class="chip">${esc(q)}</button>`).join("")}</div>` : ""}`;
  document.querySelectorAll(".chip").forEach(c => { c.onclick = () => { $("#question").value = c.textContent; }; });
  $("#results").innerHTML = "";
  $("#traceBox").style.display = "none";
}

function renderScores(sc) {
  if (!sc) return "";
  const items = [
    ["BM25", sc.bm25], ["BM25+", sc.bm25_plus], ["Phrase", sc.phrase_tfidf],
    ["CharNG", sc.char_ngram], ["QLM", sc.qlm_dirichlet], ["Dense", sc.dense],
    ["HyDE", sc.hyde_dense], ["Fused", sc.fused], ["LTR", sc.rerank],
  ].filter(([, v]) => v && Math.abs(v) > 0.0001);
  return `<div class="score-grid">${items.map(([k, v]) => `<span class="score-chip">${k}: <b>${v}</b></span>`).join("")}</div>`;
}

function renderPassages(passages, openByDefault = false) {
  if (!passages || !passages.length) return '<div style="font-size:12.5px;color:var(--muted)">No evidence passages retrieved.</div>';
  const citedCount = passages.filter(p => p.cited).length;
  return `<details ${openByDefault ? "open" : ""}>
    <summary style="cursor:pointer;color:var(--accent);font-size:13px">Evidence Pool: ${passages.length} passages (${citedCount} cited) — inspect 6-algorithm scores</summary>
    ${passages.map(p => `
      <div class="passage ${p.cited ? "used" : ""}">
        <div class="passage-head">
          <span><b>[${p.n}]</b> ${p.source === "review" ? "Customer Review" + (p.rating ? " · " + "★".repeat(Math.round(p.rating)) : "") : "Product Spec Page"}${p.cited ? " · <b style='color:var(--green)'>CITED</b>" : ""}</span>
          <span>score=${p.score}</span>
        </div>
        <div>${esc(p.text)}</div>
        ${renderScores(p.scores)}
      </div>`).join("")}
  </details>`;
}

function renderCard(r) {
  const v = r.verification;
  const gBadge = v ? `<span class="badge b-${v.verdict}">${v.verdict} (${Math.round(v.grounding_score * 100)}%)</span>` : "";
  const cBadge = r.sufficiency && r.sufficiency !== "SKIPPED" ? `<span class="badge b-${r.sufficiency}">CRAG: ${r.sufficiency} (${r.crag_hops} hop)</span>` : "";
  const cacheTag = r.cache_status !== "miss" ? ` · ⚡ ${r.cache_status} cache${r.cache_similarity ? " (" + r.cache_similarity + ")" : ""}` : "";
  return `<div class="panel card">
    <div class="card-head">
      <span style="font-weight:750">${esc(STRAT_LABELS[r.strategy] || r.strategy)}</span>
      <span class="badge b-${r.kind}">${KIND_LABELS[r.kind] || r.kind}</span>
      <span class="badge b-intent">${esc(r.intent)}</span>
      ${cBadge} ${gBadge}
      <span class="stats-line">${r.latency_ms} ms (ret ${r.retrieval_ms} ms) · ${r.tokens} tok${cacheTag}</span>
    </div>
    <div class="answer-text">${esc(r.answer)}</div>
    ${r.consensus ? `<div class="consensus-box"><b>Evidence Consensus:</b> ${esc(r.consensus)}</div>` : ""}
    ${r.fallback_note ? `<div style="font-size:12px;color:var(--amber);margin-bottom:8px">Notice: ${esc(r.fallback_note)}</div>` : ""}
    ${renderPassages(r.passages, r.kind === "fallback")}
    <div class="fb-bar">Helpful? <button data-id="${esc(r.request_id)}" data-h="1">👍 Yes</button><button data-id="${esc(r.request_id)}" data-h="0">👎 No</button></div>
  </div>`;
}

function bindFeedback() {
  document.querySelectorAll(".fb-bar button").forEach(btn => {
    btn.onclick = async () => {
      try {
        await apiJson("/api/v1/feedback", { request_id: btn.dataset.id, helpful: btn.dataset.h === "1" });
        btn.parentElement.textContent = "Feedback recorded in telemetry DB.";
      } catch (e) { btn.parentElement.textContent = e.message; }
    };
  });
}

function appendTraceStep(step) {
  const el = document.createElement("div");
  el.className = `trace-step st-${step.status}`;
  el.innerHTML = `<span class="step-name">${esc(step.step)}</span><span>${esc(step.detail)}</span><span class="step-ms">${step.latency_ms} ms</span>`;
  $("#traceList").appendChild(el);
}

async function runStream() {
  const question = $("#question").value.trim();
  if (!currentProduct || !question) return;
  const btn = $("#askBtn");
  btn.disabled = true; btn.textContent = "Streaming Agent…";
  $("#traceBox").style.display = "block";
  $("#traceList").innerHTML = "";
  $("#traceSummary").textContent = "Executing agent graph…";
  $("#results").className = "results";
  $("#results").innerHTML = "";

  try {
    const resp = await fetch("/api/v1/agent/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ asin: currentProduct.asin, question, ...getLabOptions() }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
      throw new Error(err.error || err.detail || `HTTP ${resp.status}`);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const blocks = buf.split("\n\n");
      buf = blocks.pop() || "";
      for (const blk of blocks) {
        const lines = blk.split("\n");
        const ev = (lines.find(l => l.startsWith("event:")) || "").slice(6).trim();
        const dataLine = lines.filter(l => l.startsWith("data:")).map(l => l.slice(5).trim()).join("");
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);
        if (ev === "step") appendTraceStep(payload);
        if (ev === "final") {
          $("#traceSummary").textContent = `Completed in ${payload.latency_ms} ms`;
          $("#results").innerHTML = renderCard(payload);
          bindFeedback();
        }
      }
    }
  } catch (e) {
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false; btn.textContent = "Run Agent (Live Stream)";
    refreshQuota();
  }
}

async function runRetrieveOnly() {
  const question = $("#question").value.trim();
  if (!currentProduct || !question) return;
  const btn = $("#retBtn");
  btn.disabled = true;
  $("#traceBox").style.display = "none";
  try {
    const opts = getLabOptions();
    const res = await apiJson("/api/v1/retrieve", {
      asin: currentProduct.asin, question,
      strategy: opts.strategy === "S0_none" ? "S4_multi_algo_mmr" : opts.strategy,
      top_k: opts.top_k, fusion: opts.fusion, use_mmr: opts.use_mmr,
      mmr_lambda: opts.mmr_lambda, use_reranker: opts.use_reranker,
    });
    $("#results").className = "results";
    $("#results").innerHTML = `<div class="panel card">
      <div class="card-head">
        <span style="font-weight:750">Retrieval-Only Inspection (0 LLM Tokens)</span>
        <span class="badge b-intent">${esc(res.intent)}</span>
        <span class="badge b-grounded">${esc(res.algorithms_used.join(" + "))}</span>
        <span class="stats-line">${res.retrieval_ms} ms · fusion=${esc(res.fusion)}</span>
      </div>
      ${renderPassages(res.passages, true)}
    </div>`;
  } catch (e) {
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally { btn.disabled = false; refreshQuota(); }
}

async function runCompare() {
  const question = $("#question").value.trim();
  if (!currentProduct || !question) return;
  const btn = $("#cmpBtn");
  btn.disabled = true; btn.textContent = "Comparing 4 Strategies…";
  $("#traceBox").style.display = "none";
  try {
    const opts = getLabOptions();
    const res = await apiJson("/api/v1/compare", {
      asin: currentProduct.asin, question, top_k: opts.top_k, fusion: opts.fusion,
      strategies: ["S0_none", "S1_bm25", "S3_hybrid_rrf", "S5_agentic_crag"],
    });
    $("#results").className = "results compare";
    $("#results").innerHTML = ["S0_none", "S1_bm25", "S3_hybrid_rrf", "S5_agentic_crag"].map(s => renderCard(res[s])).join("");
    bindFeedback();
  } catch (e) {
    $("#results").className = "results";
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally { btn.disabled = false; btn.textContent = "Compare Strategies"; refreshQuota(); }
}

document.querySelectorAll("#strategy button").forEach(b => {
  b.onclick = () => {
    strategy = b.dataset.s;
    document.querySelectorAll("#strategy button").forEach(x => x.classList.toggle("on", x === b));
  };
});
$("#topKRange").oninput = e => { $("#topKVal").textContent = e.target.value; };
$("#mmrRange").oninput = e => { $("#mmrVal").textContent = Number(e.target.value).toFixed(2); };
$("#askBtn").onclick = runStream;
$("#retBtn").onclick = runRetrieveOnly;
$("#cmpBtn").onclick = runCompare;
$("#question").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); runStream(); } });
let searchTimer;
$("#search").addEventListener("input", e => { clearTimeout(searchTimer); searchTimer = setTimeout(() => loadProducts(e.target.value), 250); });

(async () => {
  await loadProducts();
  refreshQuota();
  const params = new URLSearchParams(location.search);
  if (params.get("asin")) {
    await selectProduct(params.get("asin"));
    if (params.get("q")) {
      $("#question").value = params.get("q");
      params.get("compare") ? runCompare() : runStream();
    }
  }
})();
