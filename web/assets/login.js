const $ = s => document.querySelector(s);
let mode = "login";
let busy = false;

function nextTarget() {
  const p = new URLSearchParams(location.search).get("next");
  return p && p.startsWith("/") && !p.startsWith("//") ? p : "/";
}

function showError(msg) {
  const box = $("#authError");
  if (!msg) { box.hidden = true; box.textContent = ""; return; }
  box.textContent = msg;
  box.hidden = false;
}

function syncSubmit() {
  const email = $("#emailInput").value.trim();
  const pass = $("#passInput").value;
  const name = $("#nameInput").value.trim();
  const validEmail = email.includes("@") && email.includes(".");
  const validPass = mode === "register" ? pass.length >= 8 : pass.length >= 6;
  const validName = mode === "login" || name.length >= 2;
  $("#submitBtn").disabled = busy || !(validEmail && validPass && validName);
  $("#demoLoginBtn").disabled = busy;
}

async function postAuth(url, payload) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: payload ? JSON.stringify(payload) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || data.detail || `Request failed (HTTP ${r.status})`);
  return data;
}

document.querySelectorAll(".auth-tab").forEach(tab => {
  tab.onclick = () => {
    mode = tab.dataset.mode;
    document.querySelectorAll(".auth-tab").forEach(t => t.classList.toggle("on", t === tab));
    $("#nameField").hidden = mode !== "register";
    $("#passInput").autocomplete = mode === "register" ? "new-password" : "current-password";
    $("#submitBtn").textContent = mode === "register" ? "Create account" : "Sign in";
    showError("");
    syncSubmit();
  };
});

$("#togglePassBtn").onclick = () => {
  const inp = $("#passInput");
  const isPass = inp.type === "password";
  inp.type = isPass ? "text" : "password";
  $("#togglePassBtn").textContent = isPass ? "Hide" : "Show";
};

["#nameInput", "#emailInput", "#passInput"].forEach(sel => {
  $(sel).addEventListener("input", () => { showError(""); syncSubmit(); });
});

$("#demoLoginBtn").onclick = async () => {
  busy = true;
  syncSubmit();
  $("#demoLoginBtn").textContent = "Signing in as Demo User...";
  showError("");
  try {
    await postAuth("/api/v1/auth/demo");
    location.replace(nextTarget());
  } catch (e) {
    showError(e.message);
    busy = false;
    $("#demoLoginBtn").textContent = "Continue as Demo User";
    syncSubmit();
  }
};

$("#authForm").onsubmit = async e => {
  e.preventDefault();
  if ($("#submitBtn").disabled) return;
  busy = true;
  syncSubmit();
  $("#submitBtn").textContent = mode === "register" ? "Creating account..." : "Signing in...";
  showError("");
  try {
    if (mode === "register") {
      await postAuth("/api/v1/auth/register", {
        display_name: $("#nameInput").value.trim(),
        email: $("#emailInput").value.trim(),
        password: $("#passInput").value,
      });
    } else {
      await postAuth("/api/v1/auth/login", {
        email: $("#emailInput").value.trim(),
        password: $("#passInput").value,
      });
    }
    location.replace(nextTarget());
  } catch (err) {
    showError(err.message);
    busy = false;
    $("#submitBtn").textContent = mode === "register" ? "Create account" : "Sign in";
    syncSubmit();
  }
};

(async () => {
  syncSubmit();
  try {
    const me = await fetch("/api/v1/auth/me");
    if (me.ok) { location.replace(nextTarget()); return; }
  } catch {}

  try {
    const h = await (await fetch("/api/v1/health")).json();
    const prods = h.catalog?.total_products?.toLocaleString() || "3,614";
    const docs = h.catalog?.total_documents?.toLocaleString() || "108,788";
    $("#liveHealth").innerHTML = `<span class="dot"></span><span>Service online · ${prods} products · ${docs} indexed documents</span>`;
  } catch {
    $("#liveHealth").innerHTML = `<span class="dot warn"></span><span>Connecting to backend service...</span>`;
  }

  try {
    const info = await (await fetch("/api/v1/auth/demo-info")).json();
    $("#demoQuotaText").textContent = `${info.hourly_limit} requests/hour · ${info.daily_limit} requests/day`;
  } catch {}
})();
