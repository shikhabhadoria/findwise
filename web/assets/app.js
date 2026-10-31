const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const STRAT_LABELS = {
  S0_none: "Baseline (No Retrieval)",
  S1_bm25: "BM25Okapi",
  S2_dense: "Dense Embeddings",
  S3_hybrid_rrf: "Hybrid RRF",
  S4_multi_algo_mmr: "6-Algo + MMR + LTR",
  S5_agentic_crag: "Agentic CRAG",
};

const STRAT_HINTS = {
  S0_none: "Model answers from product title alone without checking specifications or reviews.",
  S1_bm25: "Classic BM25Okapi lexical keyword retrieval over product specs and reviews.",
  S2_dense: "768-dimensional Gemini semantic embedding cosine similarity retrieval.",
  S3_hybrid_rrf: "BM25Okapi combined with Gemini dense embeddings using Reciprocal Rank Fusion.",
  S4_multi_algo_mmr: "BM25, BM25+, Word Bigram TF-IDF, Char N-gram TF-IDF, QLM-Dirichlet, and Dense fused with MMR and LTR reranking.",
  S5_agentic_crag: "Intent routing, 6-algorithm retrieval, MMR diversification, LTR reranking, CRAG Hop-2 self-correction, and citation verification.",
};

const KIND_LABELS = {
  grounded: "Grounded",
  general: "General Guidance",
  not_sure: "Insufficient Evidence",
  fallback: "Evidence Fallback",
  no_evidence: "Unchecked Baseline",
  blocked: "Blocked by Guardrail",
};

const STEP_LABELS = {
  guardrail_check: "Input Guardrails",
  intent_routing: "Intent Router",
  semantic_cache: "Semantic Cache",
  multi_algo_retrieval: "Hybrid Retrieval",
  crag_grader: "Evidence Grader",
  crag_corrective_hop: "Corrective Hop-2",
  grounded_synthesis: "Answer Synthesis",
  self_rag_verifier: "Citation Verifier",
};

let currentProduct = null;
let loadedProducts = [];
let sortMode = "featured";
let strategy = "S5_agentic_crag";

async function apiJson(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || data.detail || `Request failed (HTTP ${r.status})`);
  return data;
}

async function refreshQuota() {
  try {
    const q = await apiJson("/api/v1/limits");
    const rem = Math.max(0, q.per_minute.limit - q.per_minute.used);
    $("#quotaText").textContent = `${rem.toFixed(0)}/${q.per_minute.limit} req/min left | Daily budget ${q.global_daily_calls.used}/${q.global_daily_calls.limit}`;
    $("#budgetDot").classList.toggle("warn", !q.global_budget_healthy || rem <= 2);
  } catch {
    $("#quotaText").textContent = "Quota unavailable";
  }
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

function renderProductList() {
  const list = [...loadedProducts];
  if (sortMode === "reviews") list.sort((a, b) => (b.reviews || 0) - (a.reviews || 0));
  if (sortMode === "rating") list.sort((a, b) => (b.avg_rating || 0) - (a.avg_rating || 0));

  $("#catCount").textContent = `${list.length} products shown`;
  $("#plist").innerHTML = list.map(p => `
    <div class="pitem ${currentProduct && currentProduct.asin === p.asin ? "on" : ""}" data-a="${esc(p.asin)}">
      <div class="pitem-title">${esc(p.title.length > 78 ? p.title.slice(0, 78) + "..." : p.title)}</div>
      <div class="pitem-meta">
        <span>${esc(p.brand || "Unbranded")}</span>
        ${p.price ? `<span>${esc(p.price)}</span>` : ""}
        <span>${p.reviews} reviews</span>
        ${p.avg_rating ? `<span>${p.avg_rating} / 5</span>` : ""}
      </div>
    </div>`).join("") || '<div class="empty-state">No matching products found.</div>';

  document.querySelectorAll(".pitem").forEach(el => { el.onclick = () => selectProduct(el.dataset.a); });
}

async function loadProducts(q = "") {
  loadedProducts = await apiJson("/api/v1/products?limit=45&q=" + encodeURIComponent(q));
  renderProductList();
  if (!currentProduct && loadedProducts.length) selectProduct(loadedProducts[0].asin);
}

function makeNoisyQuery(sample) {
  return sample.replace(/charge/gi, "chrg").replace(/with/gi, "w/").replace(/your/gi, "ur").replace(/phone/gi, "phne").replace(/cable/gi, "cabl");
}

function updateCharCount() {
  $("#charCounter").textContent = `${$("#question").value.length} / 500`;
}

async function selectProduct(asin) {
  currentProduct = await apiJson("/api/v1/products/" + encodeURIComponent(asin));
  renderProductList();
  const sampleQ = (currentProduct.examples && currentProduct.examples[0]) || "Does this work well and feel durable?";
  $("#product").innerHTML = `
    <h1 class="product-title">${esc(currentProduct.title)}</h1>
    <div class="product-facts">
      <span class="fact-tag">${esc(currentProduct.brand || "Generic Brand")}</span>
      ${currentProduct.price ? `<span class="fact-tag">${esc(currentProduct.price)}</span>` : ""}
      <span class="fact-tag">${currentProduct.reviews} customer reviews</span>
      ${currentProduct.avg_rating ? `<span class="fact-tag">Rated ${currentProduct.avg_rating} / 5</span>` : ""}
      <button class="asin-copy mono" id="copyAsinBtn" title="Copy product ASIN">ASIN: ${esc(asin)}</button>
    </div>
    ${currentProduct.examples.length ? `
      <div class="sample-row">
        <span class="sample-label">Sample shopper questions from held-out test split:</span>
        <div class="chips">
          ${currentProduct.examples.map(q => `<button class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("")}
          <button class="chip chip-alt" data-q="${esc(makeNoisyQuery(sampleQ))}">Try typo query</button>
        </div>
      </div>` : ""}`;

  const copyBtn = $("#copyAsinBtn");
  if (copyBtn) {
    copyBtn.onclick = () => {
      navigator.clipboard?.writeText(asin).catch(() => {});
      copyBtn.textContent = "Copied " + asin;
      setTimeout(() => { copyBtn.textContent = "ASIN: " + asin; }, 1200);
    };
  }
  document.querySelectorAll(".chip").forEach(c => {
    c.onclick = () => {
      $("#question").value = c.dataset.q;
      updateCharCount();
      $("#question").focus();
    };
  });
  $("#results").innerHTML = "";
  $("#traceBox").hidden = true;
}

function formatAnswerWithCitations(answerText, cardId) {
  return esc(answerText).replace(/\[(\d+)\]/g, (_, n) =>
    `<button type="button" class="cite-link" data-card="${cardId}" data-cite="${n}" title="Jump to passage ${n}">[${n}]</button>`
  );
}

function renderScoreChips(sc) {
  if (!sc) return "";
  const items = [
    ["BM25", sc.bm25], ["BM25+", sc.bm25_plus], ["Phrase", sc.phrase_tfidf],
    ["CharNG", sc.char_ngram], ["QLM", sc.qlm_dirichlet], ["Dense", sc.dense],
    ["HyDE", sc.hyde_dense], ["Fused", sc.fused], ["LTR", sc.rerank],
  ].filter(([, v]) => v && Math.abs(v) > 0.0001);
  return `<div class="score-chips">${items.map(([k, v]) => `<span class="score-chip">${k}: <strong>${v}</strong></span>`).join("")}</div>`;
}

function renderScoreMatrix(passages) {
  return `<div class="table-scroll"><table class="data-table">
    <thead><tr><th>#</th><th>Source</th><th>BM25</th><th>BM25+</th><th>Phrase</th><th>CharNG</th><th>QLM</th><th>Dense</th><th>Fused</th><th>LTR</th></tr></thead>
    <tbody>${passages.map(p => {
      const s = p.scores || {};
      const fmt = v => (v && Math.abs(v) > 0.0001 ? v : "-");
      return `<tr>
        <td class="mono"><strong>[${p.n}]</strong>${p.cited ? " *" : ""}</td>
        <td>${p.source === "review" ? "Review" : "Product Spec"}</td>
        <td class="mono">${fmt(s.bm25)}</td><td class="mono">${fmt(s.bm25_plus)}</td>
        <td class="mono">${fmt(s.phrase_tfidf)}</td><td class="mono">${fmt(s.char_ngram)}</td>
        <td class="mono">${fmt(s.qlm_dirichlet)}</td><td class="mono">${fmt(s.dense)}</td>
        <td class="mono">${fmt(s.fused)}</td><td class="mono"><strong>${fmt(s.rerank)}</strong></td>
      </tr>`;
    }).join("")}</tbody>
  </table></div>`;
}

function renderEvidenceSection(passages, cardId, startOpen = false) {
  if (!passages || !passages.length) {
    return '<div class="muted-note" style="margin-top:8px">No evidence passages were retrieved in this mode.</div>';
  }
  const citedCount = passages.filter(p => p.cited).length;
  return `<div class="ev-section" data-ev-card="${cardId}">
    <div class="ev-toolbar">
      <span class="section-label">Retrieved Evidence (${passages.length} passages, ${citedCount} cited)</span>
      <div class="ev-tabs">
        <button type="button" class="ev-tab ${startOpen ? "on" : ""}" data-tab="passages">Passages</button>
        <button type="button" class="ev-tab" data-tab="cited">Cited Only (${citedCount})</button>
        <button type="button" class="ev-tab" data-tab="matrix">Score Matrix</button>
        <button type="button" class="ev-tab ${startOpen ? "" : "on"}" data-tab="closed">Collapse</button>
      </div>
    </div>
    <div class="ev-pane" data-pane="passages" ${startOpen ? "" : "hidden"}>
      ${passages.map(p => `
        <div class="passage ${p.cited ? "used" : ""}" data-passage-n="${p.n}">
          <div class="passage-head">
            <span><strong>[${p.n}]</strong> ${p.source === "review" ? "Customer Review" + (p.rating ? ` (${Math.round(p.rating)}/5 stars)` : "") : "Product Specification"}${p.cited ? " | Cited" : ""}</span>
            <span class="mono">rank score: ${p.score}</span>
          </div>
          <div class="passage-text">${esc(p.text)}</div>
          ${renderScoreChips(p.scores)}
        </div>`).join("")}
    </div>
    <div class="ev-pane" data-pane="matrix" hidden>${renderScoreMatrix(passages)}</div>
  </div>`;
}

function renderCard(r, idx = 0) {
  const cardId = `card_${idx}_${r.request_id || "ret"}`;
  const v = r.verification;
  const gBadge = v ? `<span class="pill pill-${v.verdict}">${v.verdict.replace("_", " ")} (${Math.round(v.grounding_score * 100)}%)</span>` : "";
  const cBadge = r.sufficiency && r.sufficiency !== "SKIPPED" ? `<span class="pill pill-${r.sufficiency}">CRAG: ${r.sufficiency} (${r.crag_hops} hop)</span>` : "";
  const cacheTag = r.cache_status !== "miss" ? ` | ${r.cache_status} cache${r.cache_similarity ? " (" + r.cache_similarity + ")" : ""}` : "";
  return `<article class="card result-card" id="${cardId}">
    <div class="result-head">
      <span class="result-title">${esc(STRAT_LABELS[r.strategy] || r.strategy)}</span>
      <span class="pill pill-${r.kind}">${KIND_LABELS[r.kind] || r.kind}</span>
      <span class="pill pill-intent">${esc(r.intent.replaceAll("_", " "))}</span>
      ${cBadge} ${gBadge}
      <span class="stats-line">${r.latency_ms} ms (ret ${r.retrieval_ms} ms) | ${r.tokens} tok${cacheTag}</span>
    </div>
    <div class="answer-body">${formatAnswerWithCitations(r.answer, cardId)}</div>
    ${r.consensus ? `<div class="consensus-callout"><strong>Evidence Consensus:</strong> ${esc(r.consensus)}</div>` : ""}
    ${r.fallback_note ? `<div class="notice-callout">${esc(r.fallback_note)}</div>` : ""}
    ${renderEvidenceSection(r.passages, cardId, r.kind === "fallback")}
    <div class="fb-bar">
      <span>Was this answer helpful?</span>
      <button type="button" class="fb-btn" data-id="${esc(r.request_id)}" data-h="1">Helpful</button>
      <button type="button" class="fb-btn" data-id="${esc(r.request_id)}" data-h="0">Needs work</button>
    </div>
  </article>`;
}

function bindResultInteractions() {
  document.querySelectorAll(".ev-section").forEach(sec => {
    const passPane = sec.querySelector('[data-pane="passages"]');
    const matPane = sec.querySelector('[data-pane="matrix"]');
    sec.querySelectorAll(".ev-tab").forEach(tab => {
      tab.onclick = () => {
        const mode = tab.dataset.tab;
        sec.querySelectorAll(".ev-tab").forEach(t => t.classList.toggle("on", t === tab));
        if (mode === "closed") {
          passPane.hidden = true; matPane.hidden = true;
        } else if (mode === "matrix") {
          passPane.hidden = true; matPane.hidden = false;
        } else {
          matPane.hidden = true; passPane.hidden = false;
          passPane.querySelectorAll(".passage").forEach(p => {
            p.hidden = mode === "cited" && !p.classList.contains("used");
          });
        }
      };
    });
  });

  document.querySelectorAll(".cite-link").forEach(link => {
    link.onclick = () => {
      const sec = document.querySelector(`[data-ev-card="${link.dataset.card}"]`);
      if (!sec) return;
      const passTab = sec.querySelector('[data-tab="passages"]');
      if (passTab) passTab.click();
      const target = sec.querySelector(`[data-passage-n="${link.dataset.cite}"]`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        target.classList.add("flash");
        setTimeout(() => target.classList.remove("flash"), 1400);
      }
    };
  });

  document.querySelectorAll(".fb-btn").forEach(btn => {
    btn.onclick = async () => {
      try {
        await apiJson("/api/v1/feedback", { request_id: btn.dataset.id, helpful: btn.dataset.h === "1" });
        btn.parentElement.innerHTML = '<span class="muted-note">Thanks, feedback recorded.</span>';
      } catch (e) {
        btn.parentElement.innerHTML = `<span class="muted-note">${esc(e.message)}</span>`;
      }
    };
  });
}

function appendTraceStep(step) {
  const el = document.createElement("div");
  el.className = `trace-step st-${step.status}`;
  const label = STEP_LABELS[step.step] || step.step;
  el.innerHTML = `<span class="step-label"><span class="step-dot"></span>${esc(label)}</span><span class="step-detail">${esc(step.detail)}</span><span class="step-ms">${step.latency_ms} ms</span>`;
  $("#traceList").appendChild(el);
}

async function runStream() {
  const question = $("#question").value.trim();
  if (!currentProduct || !question) return;
  const btn = $("#askBtn");
  btn.disabled = true; btn.textContent = "Answering...";
  $("#traceBox").hidden = false;
  $("#traceList").classList.remove("collapsed");
  $("#traceList").innerHTML = "";
  $("#traceChevron").textContent = "Hide steps";
  $("#traceDot").classList.remove("done");
  $("#traceSummary").textContent = "Running pipeline...";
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
    let stepCount = 0;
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
        if (ev === "step") { stepCount += 1; appendTraceStep(payload); }
        if (ev === "final") {
          $("#traceDot").classList.add("done");
          $("#traceSummary").textContent = `${stepCount} steps completed in ${payload.latency_ms} ms`;
          $("#results").innerHTML = renderCard(payload, 0);
          bindResultInteractions();
        }
      }
    }
  } catch (e) {
    $("#traceBox").hidden = true;
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false; btn.textContent = "Ask Question";
    refreshQuota();
  }
}

async function runRetrieveOnly() {
  const question = $("#question").value.trim();
  if (!currentProduct || !question) return;
  const btn = $("#retBtn");
  btn.disabled = true; btn.textContent = "Retrieving...";
  $("#traceBox").hidden = true;
  try {
    const opts = getLabOptions();
    const res = await apiJson("/api/v1/retrieve", {
      asin: currentProduct.asin, question,
      strategy: opts.strategy === "S0_none" ? "S4_multi_algo_mmr" : opts.strategy,
      top_k: opts.top_k, fusion: opts.fusion, use_mmr: opts.use_mmr,
      mmr_lambda: opts.mmr_lambda, use_reranker: opts.use_reranker,
    });
    $("#results").className = "results";
    $("#results").innerHTML = `<article class="card result-card">
      <div class="result-head">
        <span class="result-title">Retrieval Inspector (0 LLM Tokens)</span>
        <span class="pill pill-intent">${esc(res.intent.replaceAll("_", " "))}</span>
        <span class="pill pill-grounded">${esc(res.algorithms_used.join(", "))}</span>
        <span class="stats-line">${res.retrieval_ms} ms | fusion: ${esc(res.fusion)}</span>
      </div>
      ${renderEvidenceSection(res.passages, "card_ret", true)}
    </article>`;
    bindResultInteractions();
  } catch (e) {
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false; btn.textContent = "Inspect Retrieval Only";
    refreshQuota();
  }
}

async function runCompare() {
  const question = $("#question").value.trim();
  if (!currentProduct || !question) return;
  const btn = $("#cmpBtn");
  btn.disabled = true; btn.textContent = "Comparing...";
  $("#traceBox").hidden = true;
  try {
    const opts = getLabOptions();
    const strats = ["S0_none", "S1_bm25", "S3_hybrid_rrf", "S5_agentic_crag"];
    const res = await apiJson("/api/v1/compare", {
      asin: currentProduct.asin, question, top_k: opts.top_k, fusion: opts.fusion, strategies: strats,
    });
    $("#results").className = "results compare";
    $("#results").innerHTML = strats.map((s, i) => renderCard(res[s], i)).join("");
    bindResultInteractions();
  } catch (e) {
    $("#results").className = "results";
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false; btn.textContent = "Compare 4 Strategies";
    refreshQuota();
  }
}

document.querySelectorAll("#strategy button").forEach(b => {
  b.onclick = () => {
    strategy = b.dataset.s;
    document.querySelectorAll("#strategy button").forEach(x => x.classList.toggle("on", x === b));
    $("#strategyHint").textContent = STRAT_HINTS[strategy] || "";
  };
});

document.querySelectorAll("#sortPills button").forEach(b => {
  b.onclick = () => {
    sortMode = b.dataset.sort;
    document.querySelectorAll("#sortPills button").forEach(x => x.classList.toggle("on", x === b));
    renderProductList();
  };
});

$("#toggleParamsBtn").onclick = () => {
  const d = $("#paramsDrawer");
  d.hidden = !d.hidden;
  $("#toggleParamsBtn").textContent = d.hidden ? "Parameters" : "Hide Parameters";
};

$("#traceToggle").onclick = () => {
  const list = $("#traceList");
  list.classList.toggle("collapsed");
  $("#traceChevron").textContent = list.classList.contains("collapsed") ? "Show steps" : "Hide steps";
};

$("#topKRange").oninput = e => { $("#topKVal").textContent = e.target.value; };
$("#mmrRange").oninput = e => { $("#mmrVal").textContent = Number(e.target.value).toFixed(2); };
$("#question").addEventListener("input", updateCharCount);
$("#question").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); runStream(); } });
$("#askBtn").onclick = runStream;
$("#retBtn").onclick = runRetrieveOnly;
$("#cmpBtn").onclick = runCompare;

let searchTimer;
$("#search").addEventListener("input", e => {
  $("#clearSearch").style.display = e.target.value ? "block" : "none";
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadProducts(e.target.value), 220);
});
$("#clearSearch").onclick = () => {
  $("#search").value = "";
  $("#clearSearch").style.display = "none";
  loadProducts("");
};
document.addEventListener("keydown", e => {
  if (e.key === "/" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "TEXTAREA") {
    e.preventDefault();
    $("#search").focus();
  }
});

(async () => {
  await loadProducts();
  refreshQuota();
  const params = new URLSearchParams(location.search);
  if (params.get("asin")) {
    await selectProduct(params.get("asin"));
    if (params.get("q")) {
      $("#question").value = params.get("q");
      updateCharCount();
      params.get("compare") ? runCompare() : runStream();
    }
  }
})();
