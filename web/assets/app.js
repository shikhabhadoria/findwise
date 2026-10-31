const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const STRAT_NAMES = {
  S0_none: "Baseline",
  S1_bm25: "BM25",
  S2_dense: "Dense",
  S3_hybrid_rrf: "Hybrid RRF",
  S4_multi_algo_mmr: "6-Algo + MMR",
  S5_agentic_crag: "Agentic CRAG",
};

const STEP_NAMES = {
  guardrail_check: "Guardrails",
  intent_routing: "Intent Router",
  semantic_cache: "Semantic Cache",
  multi_algo_retrieval: "Hybrid Retrieval",
  crag_grader: "Evidence Grader",
  crag_corrective_hop: "Corrective Hop-2",
  grounded_synthesis: "Synthesis",
  self_rag_verifier: "Citation Verifier",
};

let currentProduct = null;
let loadedProducts = [];
let isBusy = false;

function syncControls() {
  const len = $("#question").value.trim().length;
  const canRun = Boolean(currentProduct) && len >= 2 && !isBusy;
  $("#askBtn").disabled = !canRun;
  $("#retBtn").disabled = !canRun;
  $("#cmpBtn").disabled = !canRun;
  $("#question").disabled = isBusy;
  $("#strategySel").disabled = isBusy;
  const hint = len < 2 ? "Type at least 2 characters to ask" : "";
  $("#askBtn").title = hint;
  $("#retBtn").title = hint || "Inspect 6-algorithm retrieval without calling the LLM";
  $("#cmpBtn").title = hint || "Compare 4 strategies side by side";
}

function showSkeleton() {
  return `<div class="skeleton-card">
    <div class="skel-line sm"></div>
    <div class="skel-line lg"></div>
    <div class="skel-line lg"></div>
    <div class="skel-line md"></div>
  </div>`;
}

async function apiJson(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  if (r.status === 401) {
    location.replace("/login?next=" + encodeURIComponent(location.pathname + location.search));
    throw new Error("Session expired. Redirecting to sign in...");
  }
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || data.detail || `Request failed (HTTP ${r.status})`);
  return data;
}

async function refreshQuota() {
  try {
    const q = await apiJson("/api/v1/limits");
    if (q.account) {
      const hr = q.account.hourly;
      const dy = q.account.daily;
      $("#quotaText").textContent = `${hr.remaining}/${hr.limit} hr · ${dy.remaining}/${dy.limit} day`;
      $("#budgetDot").classList.toggle("warn", hr.remaining <= 2 || dy.remaining <= 10 || !q.global_budget_healthy);
      $("#userName").textContent = q.account.display_name;
      $("#userAvatar").textContent = (q.account.display_name || "U").slice(0, 1).toUpperCase();
      $("#userPill").hidden = false;
      return;
    }
    const rem = Math.max(0, q.per_minute.limit - q.per_minute.used);
    $("#quotaText").textContent = `${rem.toFixed(0)}/${q.per_minute.limit} req/min`;
    $("#budgetDot").classList.toggle("warn", !q.global_budget_healthy || rem <= 2);
  } catch {
    $("#quotaText").textContent = "Online";
  }
}

function getOptions() {
  return {
    strategy: $("#strategySel").value,
    top_k: Number($("#topKRange").value),
    fusion: $("#fusionSel").value,
    use_mmr: $("#chkMmr").checked,
    mmr_lambda: Number($("#mmrRange").value),
    use_reranker: $("#chkRerank").checked,
    enable_hyde: $("#chkHyde").checked,
    enable_verification: $("#chkVerify").checked,
  };
}

function renderCatalog() {
  const sortMode = $("#sortSelect").value;
  const list = [...loadedProducts];
  if (sortMode === "reviews") list.sort((a, b) => (b.reviews || 0) - (a.reviews || 0));
  if (sortMode === "rating") list.sort((a, b) => (b.avg_rating || 0) - (a.avg_rating || 0));

  $("#catCount").textContent = `${list.length} products`;
  $("#plist").innerHTML = list.map(p => {
    const bits = [p.brand || "Generic", `${p.reviews} reviews`, p.avg_rating ? `${p.avg_rating}/5` : ""].filter(Boolean);
    return `<div class="pitem ${currentProduct && currentProduct.asin === p.asin ? "on" : ""}" data-a="${esc(p.asin)}">
      <div class="pitem-title">${esc(p.title)}</div>
      <div class="pitem-meta">${esc(bits.join(" · "))}</div>
    </div>`;
  }).join("") || '<div class="empty-msg">No products match your search.</div>';

  document.querySelectorAll(".pitem").forEach(el => {
    el.onclick = () => selectProduct(el.dataset.a);
  });
}

async function loadProducts(q = "") {
  loadedProducts = await apiJson("/api/v1/products?limit=45&q=" + encodeURIComponent(q));
  renderCatalog();
  if (!currentProduct && loadedProducts.length) selectProduct(loadedProducts[0].asin);
}

function updateCounter() {
  $("#charCounter").textContent = `${$("#question").value.length}/500`;
  syncControls();
}

function makeTypoExample(q) {
  const noisy = q
    .replace(/charge/gi, "chrg")
    .replace(/with/gi, "w/")
    .replace(/your/gi, "ur")
    .replace(/phone/gi, "phne")
    .replace(/cable/gi, "cabl")
    .replace(/work/gi, "wrk")
    .replace(/fit/gi, "fitt");
  return noisy === q ? `does it wrk w/ my ${q.toLowerCase().slice(0, 32)}` : noisy;
}

function renderStarterCanvas() {
  if (!currentProduct) { $("#starterBox").hidden = true; return; }
  const examples = (currentProduct.examples || []).slice(0, 3);
  const fallbacks = [
    "Is this durable for daily use?",
    "What devices is this compatible with?",
    "What is included in the box?",
  ];
  const qs = examples.length ? examples : fallbacks;
  const typoQ = makeTypoExample(qs[0]);

  const cards = [
    ...qs.map(q => ({ tag: "Customer question", cls: "", q })),
    { tag: "Typo resilience test", cls: "typo", q: typoQ },
  ];

  $("#starterBox").innerHTML = `
    <div class="starter-head">
      <span>Suggested questions for this product</span>
      <span>Click any card to ask immediately</span>
    </div>
    <div class="starter-grid">
      ${cards.map(c => `
        <button type="button" class="starter-card" data-q="${esc(c.q)}">
          <span class="starter-tag ${c.cls}"><span>${c.tag}</span><span>Ask &rarr;</span></span>
          <span class="starter-q">${esc(c.q)}</span>
        </button>`).join("")}
    </div>
    <div class="starter-footer">
      <span>Indexed context: <strong>1 product spec + ${currentProduct.reviews} customer reviews</strong></span>
      <span>6 IR algorithms ready · Press Enter to submit</span>
    </div>`;
  $("#starterBox").hidden = false;

  document.querySelectorAll(".starter-card").forEach(btn => {
    btn.onclick = () => {
      if (isBusy) return;
      $("#question").value = btn.dataset.q;
      updateCounter();
      runStream();
    };
  });
}

async function selectProduct(asin) {
  currentProduct = await apiJson("/api/v1/products/" + encodeURIComponent(asin));
  renderCatalog();

  const brand = currentProduct.brand || "Unbranded";
  const ratingHtml = currentProduct.avg_rating
    ? `<span class="rating-badge"><span class="rating-star">&#9733;</span> ${currentProduct.avg_rating}</span><span>(${currentProduct.reviews} reviews)</span>`
    : `<span>${currentProduct.reviews} reviews</span>`;

  $("#product").innerHTML = `
    <div class="product-top-row">
      <div class="product-eyebrow">
        <span class="brand-badge">${esc(brand)}</span>
        ${ratingHtml}
      </div>
      <div class="product-right-meta">
        ${currentProduct.price ? `<span class="price-pill">${esc(currentProduct.price)}</span>` : ""}
        <button type="button" class="asin-pill" id="copyAsinBtn" title="Copy ASIN">${esc(asin)}</button>
      </div>
    </div>
    <h1 class="product-title" title="${esc(currentProduct.title)}">${esc(currentProduct.title)}</h1>`;

  const copyBtn = $("#copyAsinBtn");
  if (copyBtn) {
    copyBtn.onclick = () => {
      navigator.clipboard?.writeText(asin).catch(() => {});
      copyBtn.textContent = "Copied";
      setTimeout(() => { copyBtn.textContent = asin; }, 1100);
    };
  }
  $("#question").value = "";
  updateCounter();
  $("#results").innerHTML = "";
  $("#traceBox").hidden = true;
  renderStarterCanvas();
}

function formatAnswer(text, cardId) {
  return esc(text).replace(/\[(\d+)\]/g, (_, n) =>
    `<button type="button" class="cite-btn" data-card="${cardId}" data-cite="${n}" title="View source ${n}">[${n}]</button>`
  );
}

function trustSummary(r) {
  const v = r.verification;
  if (r.kind === "blocked") return { dot: "red", text: "Blocked by security guardrail" };
  if (r.kind === "fallback") return { dot: "red", text: "Evidence fallback (LLM unavailable)" };
  if (r.kind === "no_evidence") return { dot: "amber", text: "Unchecked baseline (no evidence)" };
  if (r.kind === "general") return { dot: "amber", text: "General guidance (not in product info)" };
  if (r.kind === "not_sure") return { dot: "neutral", text: "Insufficient evidence in product info" };
  if (v) return { dot: v.verdict === "VERIFIED" ? "" : "amber", text: `${v.verdict === "VERIFIED" ? "Verified grounded" : "Partially grounded"} (${Math.round(v.grounding_score * 100)}%)` };
  return { dot: "", text: "Grounded in product evidence" };
}

function renderMatrix(passages) {
  const fmt = v => (v && Math.abs(v) > 0.0001 ? v : "-");
  return `<div class="table-scroll"><table class="clean-table">
    <thead><tr><th>#</th><th>Source</th><th>BM25</th><th>BM25+</th><th>Phrase</th><th>CharNG</th><th>QLM</th><th>Dense</th><th>Fused</th><th>LTR</th></tr></thead>
    <tbody>${passages.map(p => {
      const s = p.scores || {};
      return `<tr>
        <td class="mono"><strong>[${p.n}]</strong>${p.cited ? "*" : ""}</td>
        <td>${p.source === "review" ? "Review" : "Spec"}</td>
        <td class="mono">${fmt(s.bm25)}</td><td class="mono">${fmt(s.bm25_plus)}</td>
        <td class="mono">${fmt(s.phrase_tfidf)}</td><td class="mono">${fmt(s.char_ngram)}</td>
        <td class="mono">${fmt(s.qlm_dirichlet)}</td><td class="mono">${fmt(s.dense)}</td>
        <td class="mono">${fmt(s.fused)}</td><td class="mono"><strong>${fmt(s.rerank)}</strong></td>
      </tr>`;
    }).join("")}</tbody>
  </table></div>`;
}

function renderSourceStrip(passages, cardId) {
  const cited = passages.filter(p => p.cited);
  const items = cited.length ? cited.slice(0, 4) : passages.slice(0, 3);
  if (!items.length) return "";
  return `<div class="source-strip">${items.map(p => `
    <button type="button" class="source-pill" data-card="${cardId}" data-cite="${p.n}">
      <div class="source-pill-top">
        <span>[${p.n}] ${p.source === "review" ? "Review" : "Product Spec"}</span>
        <span>${p.rating ? `${Math.round(p.rating)}/5` : "Official"}</span>
      </div>
      <div class="source-pill-text">${esc(p.highlight || p.text)}</div>
    </button>`).join("")}</div>`;
}

function renderPassageCard(p) {
  const s = p.scores || {};
  const chips = [
    ["BM25", s.bm25], ["BM25+", s.bm25_plus], ["Phrase", s.phrase_tfidf],
    ["CharNG", s.char_ngram], ["QLM", s.qlm_dirichlet], ["Dense", s.dense],
    ["HyDE", s.hyde_dense], ["Fused", s.fused], ["LTR", s.rerank],
  ].filter(([, v]) => v && Math.abs(v) > 0.0001);
  return `<div class="passage ${p.cited ? "used" : ""}" data-pn="${p.n}">
    <div class="passage-head">
      <span><strong>[${p.n}]</strong> ${p.source === "review" ? "Customer Review" + (p.rating ? ` (${Math.round(p.rating)}/5)` : "") : "Product Specification"}${p.cited ? " · Cited" : ""}</span>
      <span class="mono">score ${p.score}</span>
    </div>
    <div class="passage-body">${esc(p.text)}</div>
    <div class="passage-scores">${chips.map(([k, v]) => `<span class="s-chip">${k}: ${v}</span>`).join("")}</div>
  </div>`;
}

function renderEvidence(passages, cardId, openByDefault = false) {
  if (!passages || !passages.length) return "";
  const citedCount = passages.filter(p => p.cited).length;
  return `<div class="ev-wrap" data-ev="${cardId}">
    <div class="ev-bar">
      <div class="ev-tabs">
        <button type="button" class="ev-tab ${openByDefault ? "on" : ""}" data-tab="all">Passages (${passages.length})</button>
        ${citedCount ? `<button type="button" class="ev-tab" data-tab="cited">Cited (${citedCount})</button>` : ""}
        <button type="button" class="ev-tab" data-tab="matrix">Algorithm Matrix</button>
        <button type="button" class="ev-tab ${openByDefault ? "" : "on"}" data-tab="hide">Hide</button>
      </div>
      <label class="score-toggle"><input type="checkbox" class="chk-scores"> Show scores</label>
    </div>
    <div class="ev-pane" data-pane="list" ${openByDefault ? "" : "hidden"}>${passages.map(renderPassageCard).join("")}</div>
    <div class="ev-pane" data-pane="matrix" hidden>${renderMatrix(passages)}</div>
  </div>`;
}

function renderCard(r, idx = 0) {
  const cardId = `c_${idx}_${r.request_id || "ret"}`;
  const trust = trustSummary(r);
  const strat = STRAT_NAMES[r.strategy] || r.strategy;
  const cacheTxt = r.cache_status !== "miss" ? ` · ${r.cache_status} cache` : "";
  const diagTxt = `${r.intent.replaceAll("_", " ")}${r.sufficiency && r.sufficiency !== "SKIPPED" ? ` · CRAG ${r.sufficiency.toLowerCase()} (${r.crag_hops} hop)` : ""}`;
  return `<article class="answer-card" id="${cardId}">
    <div class="answer-top">
      <span class="trust-line"><span class="trust-dot ${trust.dot}"></span>${esc(trust.text)}</span>
      <span class="meta-right">${esc(strat)} · ${(r.latency_ms / 1000).toFixed(2)}s · ${r.tokens} tok${cacheTxt}</span>
    </div>
    <p class="answer-prose">${formatAnswer(r.answer, cardId)}</p>
    ${r.consensus ? `<div class="consensus-line">${esc(r.consensus)}</div>` : ""}
    ${r.fallback_note ? `<div class="warn-line">${esc(r.fallback_note)}</div>` : ""}
    ${renderSourceStrip(r.passages || [], cardId)}
    ${renderEvidence(r.passages || [], cardId, r.kind === "fallback")}
    <div class="card-footer">
      <span>${esc(diagTxt)}</span>
      <span class="fb-group">
        <button type="button" class="fb-btn reset-btn">Suggestions</button>
        <span>Helpful?</span>
        <button type="button" class="fb-btn" data-id="${esc(r.request_id)}" data-h="1">Yes</button>
        <button type="button" class="fb-btn" data-id="${esc(r.request_id)}" data-h="0">No</button>
      </span>
    </div>
  </article>`;
}

function bindCardEvents() {
  document.querySelectorAll(".ev-wrap").forEach(wrap => {
    const listPane = wrap.querySelector('[data-pane="list"]');
    const matPane = wrap.querySelector('[data-pane="matrix"]');
    wrap.querySelectorAll(".ev-tab").forEach(tab => {
      tab.onclick = () => {
        const mode = tab.dataset.tab;
        wrap.querySelectorAll(".ev-tab").forEach(t => t.classList.toggle("on", t === tab));
        if (mode === "hide") { listPane.hidden = true; matPane.hidden = true; }
        else if (mode === "matrix") { listPane.hidden = true; matPane.hidden = false; }
        else {
          matPane.hidden = true; listPane.hidden = false;
          listPane.querySelectorAll(".passage").forEach(p => { p.hidden = mode === "cited" && !p.classList.contains("used"); });
        }
      };
    });
    const chk = wrap.querySelector(".chk-scores");
    if (chk) chk.onchange = () => { listPane.classList.toggle("show-scores", chk.checked); };
  });

  document.querySelectorAll(".cite-btn, .source-pill").forEach(btn => {
    btn.onclick = () => {
      const wrap = document.querySelector(`[data-ev="${btn.dataset.card}"]`);
      if (!wrap) return;
      const allTab = wrap.querySelector('[data-tab="all"]');
      if (allTab) allTab.click();
      const target = wrap.querySelector(`[data-pn="${btn.dataset.cite}"]`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        target.classList.add("flash");
        setTimeout(() => target.classList.remove("flash"), 1400);
      }
    };
  });

  document.querySelectorAll(".reset-btn").forEach(btn => {
    btn.onclick = () => {
      $("#results").innerHTML = "";
      $("#traceBox").hidden = true;
      $("#question").value = "";
      updateCounter();
      renderStarterCanvas();
      $("#question").focus();
    };
  });

  document.querySelectorAll(".fb-btn[data-id]").forEach(btn => {
    btn.onclick = async () => {
      try {
        await apiJson("/api/v1/feedback", { request_id: btn.dataset.id, helpful: btn.dataset.h === "1" });
        btn.parentElement.innerHTML = "<span>Feedback saved.</span>";
      } catch (e) { btn.parentElement.innerHTML = `<span>${esc(e.message)}</span>`; }
    };
  });
}

function appendTrace(step) {
  const row = document.createElement("div");
  row.className = "trace-row";
  row.innerHTML = `<span class="trace-step-name">${esc(STEP_NAMES[step.step] || step.step)}</span><span class="trace-step-detail">${esc(step.detail)}</span><span class="trace-step-ms">${step.latency_ms} ms</span>`;
  $("#traceList").appendChild(row);
}

async function runStream() {
  const question = $("#question").value.trim();
  if (!currentProduct || question.length < 2 || isBusy) return;
  isBusy = true;
  syncControls();
  $("#askBtn").textContent = "Thinking...";
  $("#starterBox").hidden = true;
  $("#traceBox").hidden = false;
  $("#traceList").innerHTML = "";
  $("#traceList").classList.remove("collapsed");
  $("#traceChevron").textContent = "Hide trace";
  $("#traceDot").className = "dot pulse";
  $("#traceSummary").textContent = "Running agent pipeline...";
  $("#results").className = "results";
  $("#results").innerHTML = showSkeleton();

  try {
    const resp = await fetch("/api/v1/agent/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ asin: currentProduct.asin, question, ...getOptions() }),
    });
    if (resp.status === 401) {
      location.replace("/login?next=" + encodeURIComponent(location.pathname + location.search));
      return;
    }
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
      throw new Error(err.error || err.detail || `HTTP ${resp.status}`);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let steps = 0;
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
        if (ev === "step") {
          steps += 1;
          appendTrace(payload);
          $("#traceSummary").textContent = `${STEP_NAMES[payload.step] || payload.step}...`;
        }
        if (ev === "final") {
          $("#traceDot").className = "dot";
          $("#traceSummary").textContent = `Completed ${steps} steps in ${(payload.latency_ms / 1000).toFixed(2)}s`;
          $("#traceList").classList.add("collapsed");
          $("#traceChevron").textContent = "View trace";
          $("#results").innerHTML = renderCard(payload, 0);
          bindCardEvents();
        }
      }
    }
  } catch (e) {
    $("#traceBox").hidden = true;
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally {
    isBusy = false;
    $("#askBtn").textContent = "Ask";
    syncControls();
    refreshQuota();
  }
}

async function runRetrieveOnly() {
  const question = $("#question").value.trim();
  if (!currentProduct || question.length < 2 || isBusy) return;
  isBusy = true;
  syncControls();
  $("#retBtn").textContent = "Searching...";
  $("#starterBox").hidden = true;
  $("#traceBox").hidden = true;
  $("#results").className = "results";
  $("#results").innerHTML = showSkeleton();
  try {
    const opts = getOptions();
    const res = await apiJson("/api/v1/retrieve", {
      asin: currentProduct.asin, question,
      strategy: opts.strategy === "S0_none" ? "S4_multi_algo_mmr" : opts.strategy,
      top_k: opts.top_k, fusion: opts.fusion, use_mmr: opts.use_mmr,
      mmr_lambda: opts.mmr_lambda, use_reranker: opts.use_reranker,
    });
    $("#results").innerHTML = `<article class="answer-card">
      <div class="answer-top">
        <span class="trust-line"><span class="trust-dot"></span>Retrieval Lab (0 LLM tokens)</span>
        <span class="meta-right">${res.retrieval_ms} ms · ${esc(res.fusion)} · ${esc(res.algorithms_used.join(", "))}</span>
      </div>
      ${renderEvidence(res.passages, "c_ret", true)}
    </article>`;
    bindCardEvents();
    const chk = $("#results .chk-scores");
    if (chk) { chk.checked = true; chk.dispatchEvent(new Event("change")); }
  } catch (e) {
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally {
    isBusy = false;
    $("#retBtn").textContent = "Retrieval";
    syncControls();
    refreshQuota();
  }
}

async function runCompare() {
  const question = $("#question").value.trim();
  if (!currentProduct || question.length < 2 || isBusy) return;
  isBusy = true;
  syncControls();
  $("#cmpBtn").textContent = "Comparing...";
  $("#starterBox").hidden = true;
  $("#traceBox").hidden = true;
  $("#results").className = "results";
  $("#results").innerHTML = showSkeleton();
  try {
    const opts = getOptions();
    const strats = ["S0_none", "S1_bm25", "S3_hybrid_rrf", "S5_agentic_crag"];
    const res = await apiJson("/api/v1/compare", {
      asin: currentProduct.asin, question, top_k: opts.top_k, fusion: opts.fusion, strategies: strats,
    });
    $("#results").className = "results compare";
    $("#results").innerHTML = strats.map((s, i) => renderCard(res[s], i)).join("");
    bindCardEvents();
  } catch (e) {
    $("#results").className = "results";
    $("#results").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
  } finally {
    isBusy = false;
    $("#cmpBtn").textContent = "Compare";
    syncControls();
    refreshQuota();
  }
}

$("#toggleParamsBtn").onclick = () => {
  const drawer = $("#paramsDrawer");
  drawer.hidden = !drawer.hidden;
  $("#toggleParamsBtn").setAttribute("aria-expanded", String(!drawer.hidden));
};
$("#traceToggle").onclick = () => {
  const body = $("#traceList");
  body.classList.toggle("collapsed");
  $("#traceChevron").textContent = body.classList.contains("collapsed") ? "View trace" : "Hide trace";
};
$("#sortSelect").onchange = renderCatalog;
$("#topKRange").oninput = e => { $("#topKVal").textContent = e.target.value; };
$("#mmrRange").oninput = e => { $("#mmrVal").textContent = Number(e.target.value).toFixed(2); };
$("#question").addEventListener("input", updateCounter);
$("#question").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); runStream(); } });
$("#askBtn").onclick = runStream;
$("#retBtn").onclick = runRetrieveOnly;
$("#cmpBtn").onclick = runCompare;

let searchTimer;
$("#search").addEventListener("input", e => {
  const hasVal = Boolean(e.target.value);
  $("#clearSearch").style.display = hasVal ? "block" : "none";
  $("#kbdHint").style.display = hasVal ? "none" : "block";
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadProducts(e.target.value), 220);
});
$("#clearSearch").onclick = () => {
  $("#search").value = "";
  $("#clearSearch").style.display = "none";
  $("#kbdHint").style.display = "block";
  loadProducts("");
};
document.addEventListener("keydown", e => {
  if (e.key === "/" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "TEXTAREA") {
    e.preventDefault();
    $("#search").focus();
  }
});

$("#logoutBtn").onclick = async () => {
  await fetch("/api/v1/auth/logout", { method: "POST" }).catch(() => {});
  location.replace("/login");
};

(async () => {
  syncControls();
  try {
    const authRes = await fetch("/api/v1/auth/me");
    if (!authRes.ok) {
      location.replace("/login?next=" + encodeURIComponent(location.pathname + location.search));
      return;
    }
    const authData = await authRes.json();
    if (authData.user) {
      $("#userName").textContent = authData.user.display_name;
      $("#userAvatar").textContent = (authData.user.display_name || "U").slice(0, 1).toUpperCase();
      $("#userPill").hidden = false;
    }
  } catch {
    location.replace("/login");
    return;
  }
  await loadProducts();
  refreshQuota();
  const params = new URLSearchParams(location.search);
  if (params.get("asin")) {
    await selectProduct(params.get("asin"));
    if (params.get("q")) {
      $("#question").value = params.get("q");
      updateCounter();
      params.get("compare") ? runCompare() : runStream();
    }
  }
})();
