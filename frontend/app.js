/* VoltSage AI — Interactive Electronics Book Assistant & Symbolic Workbench */

const state = {
  llm: { provider: "none", api_key: "", model: "" },
  inspector: { doc_id: null, short_title: "", page: 1, query: "", top_5: [] },
  activeCircuit: "voltage_divider",
  quiz: { questions: [], answered: {} },
};

const CIRCUIT_CONFIGS = {
  voltage_divider: {
    title: "Voltage Divider (Unloaded & Loaded)",
    params: { vin: 12, r1: 2000, r2: 4000, rl: 4000 },
    sliders: [
      { key: "vin", label: "Input Voltage (Vin)", min: 1, max: 30, step: 0.5, unit: "V" },
      { key: "r1", label: "Top Resistor (R1)", min: 100, max: 20000, step: 100, unit: "Ω" },
      { key: "r2", label: "Bottom Resistor (R2)", min: 100, max: 20000, step: 100, unit: "Ω" },
      { key: "rl", label: "Load Resistor (RL, 0 = Unloaded)", min: 0, max: 20000, step: 200, unit: "Ω" },
    ],
  },
  rc_timing: {
    title: "RC Transient Response Simulator",
    params: { vs: 5, r: 10000, c_uf: 100, t: 1.0, mode: "charging" },
    sliders: [
      { key: "mode", label: "Transient Mode", type: "select", options: ["charging", "discharging"] },
      { key: "vs", label: "Source / Initial Voltage (Vs)", min: 1, max: 24, step: 0.5, unit: "V" },
      { key: "r", label: "Series Resistance (R)", min: 500, max: 50000, step: 500, unit: "Ω" },
      { key: "c_uf", label: "Capacitance (C)", min: 10, max: 470, step: 10, unit: "µF" },
      { key: "t", label: "Evaluation Time (t)", min: 0.1, max: 10, step: 0.1, unit: "s" },
    ],
  },
  led_resistor: {
    title: "LED & Diode Current-Limiting Resistor",
    params: { vs: 5, vf: 2.0, r: 330 },
    sliders: [
      { key: "vs", label: "Supply Voltage (Vs)", min: 2, max: 15, step: 0.1, unit: "V" },
      { key: "vf", label: "Forward Voltage Drop (Vf)", min: 0.7, max: 3.6, step: 0.1, unit: "V" },
      { key: "r", label: "Series Resistor (R)", min: 47, max: 2200, step: 10, unit: "Ω" },
    ],
  },
  op_amp: {
    title: "Operational Amplifier Gain & Rail Clipping",
    params: { topology: "non_inverting", rf: 47000, rin: 10000, vin: 0.5, vrail: 12 },
    sliders: [
      { key: "topology", label: "Topology", type: "select", options: ["non_inverting", "inverting"] },
      { key: "rf", label: "Feedback Resistor (Rf)", min: 1000, max: 100000, step: 1000, unit: "Ω" },
      { key: "rin", label: "Input / Ground Resistor (Rin / Rg)", min: 1000, max: 50000, step: 1000, unit: "Ω" },
      { key: "vin", label: "Input Voltage (Vin)", min: -3, max: 3, step: 0.1, unit: "V" },
      { key: "vrail", label: "Supply Rails (±Vrail)", min: 3, max: 18, step: 1, unit: "V" },
    ],
  },
  bjt_bias: {
    title: "BJT Voltage-Divider Bias Q-Point",
    params: { vcc: 15, r1: 10000, r2: 4700, rc: 2200, re: 1000, beta: 100 },
    sliders: [
      { key: "vcc", label: "Supply Voltage (Vcc)", min: 5, max: 24, step: 0.5, unit: "V" },
      { key: "r1", label: "Upper Bias Resistor (R1)", min: 2200, max: 47000, step: 500, unit: "Ω" },
      { key: "r2", label: "Lower Bias Resistor (R2)", min: 1000, max: 22000, step: 200, unit: "Ω" },
      { key: "rc", label: "Collector Resistor (Rc)", min: 470, max: 10000, step: 100, unit: "Ω" },
      { key: "re", label: "Emitter Resistor (Re)", min: 220, max: 4700, step: 100, unit: "Ω" },
    ],
  },
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderKatexIn(el) {
  if (window.renderMathInElement) {
    try {
      window.renderMathInElement(el, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
      });
    } catch (_) {}
  }
}

function fmtEng(v, u) {
  if (Math.abs(v) >= 1000) return `${(v / 1000).toFixed(2).replace(/\.00$/, "")} k${u}`;
  return `${v} ${u}`;
}

/* ---------- Navigation & Theme ---------- */
function switchTab(tabName) {
  $$(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "lab") {
    renderLabControls();
    updateCircuitLab();
  } else if (tabName === "eval") {
    loadEvalResults();
  } else if (tabName === "quiz") {
    loadQuiz();
  }
}

$$(".nav-tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

$("#btn-theme-toggle").addEventListener("click", () => {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  $("#btn-theme-toggle").textContent = next === "dark" ? "☀" : "🌙";
});

/* ---------- LLM Settings Modal ---------- */
$("#btn-llm-settings").addEventListener("click", () => $("#llm-modal").classList.add("open"));
$("#btn-close-modal").addEventListener("click", () => $("#llm-modal").classList.remove("open"));
$("#btn-save-llm").addEventListener("click", () => {
  state.llm.provider = $("#cfg-provider").value;
  state.llm.api_key = $("#cfg-api-key").value.trim();
  state.llm.model = $("#cfg-model").value.trim();
  const labelMap = {
    none: "Offline + SymPy",
    gemini: "Gemini + SymPy",
    openai: "OpenAI + SymPy",
    groq: "Groq + SymPy",
    ollama: "Ollama + SymPy",
  };
  $("#llm-mode-label").textContent = labelMap[state.llm.provider] || "Offline + SymPy";
  $("#llm-modal").classList.remove("open");
});

/* ---------- Health Check ---------- */
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const total = data.manifest?.total_chunks || 0;
    $("#index-status-text").textContent = `${total.toLocaleString()} Chunks Ready`;
  } catch {
    $("#index-status-text").textContent = "Backend Offline";
  }
}

/* ---------- Inspector: Live PDF Page & Chunks ---------- */
$$(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    $$(".inspector-view").forEach((v) => v.classList.toggle("active", v.id === `view-${btn.dataset.view}`));
  });
});

function openPdfPage(docId, page, shortTitle = "", query = "") {
  if (!docId || !page) return;
  state.inspector.doc_id = docId;
  state.inspector.page = Number(page);
  if (shortTitle) state.inspector.short_title = shortTitle;
  if (query !== undefined) state.inspector.query = query;

  // Switch to tutor tab if triggered from Lab/Quiz
  if (!$("#tab-tutor").classList.contains("active")) {
    switchTab("tutor");
  }
  // Ensure PDF view active
  $$(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === "pdf"));
  $$(".inspector-view").forEach((v) => v.classList.toggle("active", v.id === "view-pdf"));

  $("#inspector-doc-label").textContent = `${state.inspector.short_title || docId} — PDF Page ${state.inspector.page}`;
  $("#pdf-page-indicator").textContent = `PDF Page ${state.inspector.page}`;
  $("#btn-prev-page").disabled = state.inspector.page <= 1;
  $("#btn-next-page").disabled = false;

  const qParam = encodeURIComponent(state.inspector.query || "");
  const imgUrl = `/api/page-image/${docId}/${state.inspector.page}?q=${qParam}`;
  $("#pdf-stage").innerHTML = `<img src="${imgUrl}" alt="Textbook PDF Page ${state.inspector.page}" />`;
}

$("#btn-prev-page").addEventListener("click", () => {
  if (state.inspector.doc_id && state.inspector.page > 1) {
    openPdfPage(state.inspector.doc_id, state.inspector.page - 1, state.inspector.short_title, state.inspector.query);
  }
});
$("#btn-next-page").addEventListener("click", () => {
  if (state.inspector.doc_id) {
    openPdfPage(state.inspector.doc_id, state.inspector.page + 1, state.inspector.short_title, state.inspector.query);
  }
});

function renderChunksInspector(top5, query) {
  state.inspector.top_5 = top5 || [];
  if (!top5 || !top5.length) {
    $("#chunks-list").innerHTML = `<div class="pdf-placeholder"><p>No matching textbook chunks retrieved.</p></div>`;
    return;
  }
  $("#chunks-list").innerHTML = top5
    .map(
      (c, i) => `
      <div class="chunk-card">
        <div class="chunk-card-head">
          <span class="pill-cyan">#${i + 1} • ${escapeHtml(c.short_title)} (PDF p. ${c.page})</span>
          <button class="btn-ghost btn-sm" onclick="window.__openPdf('${c.doc_id}', ${c.page}, '${escapeHtml(c.short_title)}', '${escapeHtml(query).replaceAll("'", "")}')">View Page</button>
        </div>
        <div class="muted" style="font-size:0.74rem;margin-bottom:5px;">
          Section: <strong>${escapeHtml(c.section)}</strong> • Score: <span class="mono">${c.rerank_score ?? c.vector_score}</span>
        </div>
        <div class="chunk-card-text">${escapeHtml(c.text)}</div>
      </div>
    `
    )
    .join("");
}

window.__openPdf = openPdfPage;

/* ---------- Markdown + Inline Citation Formatter ---------- */
function formatAnswerMarkdown(md, citations = [], query = "") {
  const citeMap = {};
  (citations || []).forEach((c) => {
    citeMap[`${c.short_title.toLowerCase()}::${c.page}`] = c;
  });

  // Fallback mapping by keyword if LLM cited full title
  function resolveDocId(titleStr) {
    const low = titleStr.toLowerCase();
    if (low.includes("semiconductor")) return "fiore_semi";
    if (low.includes("reference")) return "ref_pack";
    return "fiore_dc";
  }

  let html = escapeHtml(md);
  // Headings
  html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  // Bold
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Inline code
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bullet lists
  html = html.replace(/^- (.+)$/gm, "<li>$1</li>");
  html = html.replace(/(<li>.*<\/li>\n?)+/g, (m) => `<ul>${m}</ul>`);
  // Line breaks
  html = html.replace(/\n{2,}/g, "<br><br>").replace(/\n/g, "<br>");

  // Turn [Book Title, PDF p. 83] into clickable citation pills
  html = html.replace(/\[([^\]]+?),\s*(?:PDF\s*)?p\.?\s*(\d+)\]/gi, (_, title, pageStr) => {
    const p = parseInt(pageStr, 10);
    const docId = resolveDocId(title);
    const cleanTitle = title.trim();
    const safeQ = escapeHtml(query).replaceAll("'", "");
    return `<button type="button" class="cite-pill" onclick="window.__openPdf('${docId}', ${p}, '${cleanTitle.replaceAll("'", "")}', '${safeQ}')">📄 ${cleanTitle}, PDF p. ${p}</button>`;
  });

  return html;
}

/* ---------- Chat Submission ---------- */
async function sendQuery(queryText) {
  const q = queryText.trim();
  if (!q) return;

  const messagesEl = $("#chat-messages");
  const welcome = messagesEl.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const userDiv = document.createElement("div");
  userDiv.className = "msg-user";
  userDiv.textContent = q;
  messagesEl.appendChild(userDiv);

  const loadingDiv = document.createElement("div");
  loadingDiv.className = "msg-bot";
  loadingDiv.innerHTML = `<div class="muted">Running Hybrid Search (BGE + BM25 → RRF Top-15 → MiniLM Rerank) &amp; SymPy Solver...</div>`;
  messagesEl.appendChild(loadingDiv);
  messagesEl.scrollTop = messagesEl.scrollHeight;

  $("#btn-send").disabled = true;

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: q,
        retrieval_mode: $("#retrieval-mode").value,
        doc_filter: $("#doc-filter").value,
        provider: state.llm.provider,
        api_key: state.llm.api_key || null,
        model: state.llm.model || null,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Request failed");

    const ret = data.retrieval || {};
    const top5 = ret.top_5 || [];
    const rrf15 = ret.rrf_top_15 || [];
    const calc = data.calculation;

    // Build SymPy Card HTML
    let sympyHtml = "";
    if (calc && calc.detected) {
      const cite = calc.citation;
      const citeBtn = cite
        ? `<button type="button" class="cite-pill" onclick="window.__openPdf('${cite.doc_id}', ${cite.page}, '${escapeHtml(cite.book).replaceAll("'", "")}', '${escapeHtml(q).replaceAll("'", "")}')">📘 Formula: ${escapeHtml(cite.book)}, PDF p. ${cite.page}</button>`
        : "";
      sympyHtml = `
        <div class="sympy-card">
          <div class="sympy-card-head">
            <strong>🧮 SymPy Symbolic Verification — ${escapeHtml(calc.problem_type)}</strong>
            ${citeBtn}
          </div>
          <div class="sympy-formula-box">$$${calc.latex_formula}$$</div>
          <div class="sympy-kpis">
            ${(calc.results || []).map((r) => `<div class="kpi-chip"><small>${escapeHtml(r.label)}</small><strong>${escapeHtml(r.value)}</strong></div>`).join("")}
          </div>
          <div class="sympy-steps">
            ${(calc.steps || []).map((s) => `<div>• ${escapeHtml(s)}</div>`).join("")}
          </div>
        </div>
      `;
    }

    // Build Pipeline X-Ray HTML
    let xrayHtml = "";
    if (rrf15.length > 0) {
      const rows = rrf15
        .slice(0, 10)
        .map((c) => {
          const inTop5 = (c.final_rank || 99) <= 5;
          const delta = c.rank_delta || 0;
          const deltaBadge =
            delta > 0
              ? `<span class="pill-green">↑+${delta}</span>`
              : delta < 0
              ? `<span class="pill-amber">↓${delta}</span>`
              : `<span class="pill-cyan">—</span>`;
          return `
            <tr style="${inTop5 ? "background:rgba(0,229,255,0.06);" : "opacity:0.68;"}">
              <td><strong>#${c.final_rank}</strong> ${inTop5 ? "✓" : ""}</td>
              <td>${escapeHtml(c.short_title)} p.${c.page}</td>
              <td class="mono">${c.vector_rank ?? "—"}</td>
              <td class="mono">${c.bm25_rank ?? "—"}</td>
              <td class="mono">${c.rrf_score}</td>
              <td class="mono">${c.rerank_score}</td>
              <td>${deltaBadge}</td>
            </tr>
          `;
        })
        .join("");
      xrayHtml = `
        <details class="xray-details">
          <summary>🔬 Pipeline X-Ray: RRF Top-15 → Cross-Encoder Reranker Best-5 (${ret.latency_ms} ms)</summary>
          <table class="xray-table">
            <thead><tr><th>Final</th><th>Source</th><th>Vec#</th><th>BM25#</th><th>RRF</th><th>Rerank</th><th>Shift</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </details>
      `;
    }

    const confClass = ret.has_evidence ? "pill-green" : "pill-rose";
    const confLabel = ret.has_evidence ? `${ret.confidence}% Grounded` : `Out-of-Scope (${ret.confidence}%)`;
    const modeLabel = data.retrieval_mode === "vector_only" ? "Baseline Vector-Only" : "Hybrid + Reranker";

    const citeButtonsHtml = (data.citations || [])
      .map(
        (c) =>
          `<button type="button" class="cite-pill" onclick="window.__openPdf('${c.doc_id}', ${c.page}, '${escapeHtml(c.short_title).replaceAll("'", "")}', '${escapeHtml(q).replaceAll("'", "")}')">📖 ${escapeHtml(c.short_title)}, PDF p. ${c.page}</button>`
      )
      .join("");

    loadingDiv.innerHTML = `
      <div class="msg-meta-bar">
        <div class="meta-badges">
          <span class="${confClass}">${confLabel}</span>
          <span class="pill-cyan">${modeLabel}</span>
          <span class="pill-amber">${escapeHtml(data.synthesis_mode)}</span>
        </div>
        <span class="muted">${ret.latency_ms} ms</span>
      </div>
      ${sympyHtml}
      <div class="answer-prose">${formatAnswerMarkdown(data.answer_markdown, data.citations, q)}</div>
      ${citeButtonsHtml ? `<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:2px;">${citeButtonsHtml}</div>` : ""}
      ${xrayHtml}
    `;

    renderKatexIn(loadingDiv);
    renderChunksInspector(top5, q);

    // Auto-load top citation PDF page when evidence exists
    if (data.answered && data.citations && data.citations.length > 0) {
      const c0 = data.citations[0];
      openPdfPage(c0.doc_id, c0.page, c0.short_title, q);
    } else if (data.answered && top5.length > 0) {
      openPdfPage(top5[0].doc_id, top5[0].page, top5[0].short_title, q);
    }
  } catch (err) {
    loadingDiv.innerHTML = `<span class="pill-rose">Error: ${escapeHtml(err.message)}</span>`;
  } finally {
    $("#btn-send").disabled = false;
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }
}

$("#chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const inp = $("#chat-input");
  const val = inp.value;
  inp.value = "";
  sendQuery(val);
});

$$("#prompt-chips .chip").forEach((chip) => {
  chip.addEventListener("click", () => sendQuery(chip.dataset.q));
});

$("#btn-clear-chat").addEventListener("click", () => {
  $("#chat-messages").innerHTML = `
    <div class="welcome-card">
      <div class="welcome-badge">CHAT CLEARED • READY</div>
      <h2>Ask any question from James M. Fiore's Electronics Textbooks</h2>
      <p>Use the quick prompt chips above or type your own conceptual or numerical question below.</p>
    </div>
  `;
});

/* ---------- TAB 2: INTERACTIVE CIRCUIT & SYMPY LAB ---------- */
$$("#lab-menu .lab-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$("#lab-menu .lab-item").forEach((b) => b.classList.toggle("active", b === btn));
    state.activeCircuit = btn.dataset.circuit;
    renderLabControls();
    updateCircuitLab();
  });
});

function renderLabControls() {
  const cfg = CIRCUIT_CONFIGS[state.activeCircuit];
  $("#lab-circuit-title").textContent = cfg.title;
  $("#lab-sliders").innerHTML = cfg.sliders
    .map((s) => {
      const cur = cfg.params[s.key];
      if (s.type === "select") {
        return `
          <div class="slider-row">
            <div class="slider-row-head"><span>${s.label}</span></div>
            <select data-param="${s.key}">
              ${s.options.map((o) => `<option value="${o}" ${cur === o ? "selected" : ""}>${o.replace("_", " ").toUpperCase()}</option>`).join("")}
            </select>
          </div>
        `;
      }
      return `
        <div class="slider-row">
          <div class="slider-row-head">
            <span>${s.label}</span>
            <strong class="mono" id="val-${s.key}">${s.unit === "Ω" ? fmtEng(cur, "Ω") : `${cur} ${s.unit}`}</strong>
          </div>
          <input type="range" data-param="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" value="${cur}" />
        </div>
      `;
    })
    .join("");

  $$("#lab-sliders input, #lab-sliders select").forEach((el) => {
    el.addEventListener("input", () => {
      const k = el.dataset.param;
      const sliderMeta = cfg.sliders.find((x) => x.key === k);
      cfg.params[k] = sliderMeta.type === "select" ? el.value : parseFloat(el.value);
      if (sliderMeta.type !== "select") {
        $(`#val-${k}`).textContent = sliderMeta.unit === "Ω" ? fmtEng(cfg.params[k], "Ω") : `${cfg.params[k]} ${sliderMeta.unit}`;
      }
      drawCircuitSchematic(state.activeCircuit, cfg.params);
      updateCircuitLab();
    });
  });

  drawCircuitSchematic(state.activeCircuit, cfg.params);
}

function drawCircuitSchematic(type, p) {
  const box = $("#lab-schematic-svg");
  const stroke = "#00E5FF";
  const txt = "#E2E8F0";
  const accent = "#10B981";
  if (type === "voltage_divider") {
    box.innerHTML = `
      <svg viewBox="0 0 420 200">
        <circle cx="55" cy="100" r="24" fill="none" stroke="${stroke}" stroke-width="2.2"/>
        <text x="55" y="104" fill="${txt}" font-size="12" text-anchor="middle" font-family="JetBrains Mono">${p.vin}V</text>
        <path d="M55 76 V35 H185 V52" fill="none" stroke="${stroke}" stroke-width="2"/>
        <rect x="172" y="52" width="26" height="44" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="210" y="78" fill="${txt}" font-size="12" font-family="JetBrains Mono">R1=${fmtEng(p.r1, "Ω")}</text>
        <path d="M185 96 V118 H280" fill="none" stroke="${stroke}" stroke-width="2"/>
        <circle cx="280" cy="118" r="4" fill="${accent}"/>
        <text x="290" y="122" fill="${accent}" font-size="12" font-weight="700" font-family="JetBrains Mono">Vout</text>
        <rect x="172" y="126" width="26" height="44" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="210" y="152" fill="${txt}" font-size="12" font-family="JetBrains Mono">R2=${fmtEng(p.r2, "Ω")}</text>
        ${p.rl > 0 ? `<path d="M280 118 V126" stroke="${accent}" stroke-width="2"/><rect x="267" y="126" width="26" height="44" rx="4" fill="rgba(16,185,129,0.14)" stroke="${accent}" stroke-width="2"/><text x="302" y="152" fill="${accent}" font-size="12" font-family="JetBrains Mono">RL=${fmtEng(p.rl, "Ω")}</text><path d="M280 170 V182 H185" stroke="${accent}" stroke-width="2"/>` : ""}
        <path d="M185 118 V126 M185 170 V182 H55 V124" fill="none" stroke="${stroke}" stroke-width="2"/>
      </svg>`;
  } else if (type === "rc_timing") {
    box.innerHTML = `
      <svg viewBox="0 0 420 200">
        <circle cx="65" cy="105" r="24" fill="none" stroke="${stroke}" stroke-width="2.2"/>
        <text x="65" y="109" fill="${txt}" font-size="12" text-anchor="middle" font-family="JetBrains Mono">${p.vs}V</text>
        <path d="M65 81 V45 H140" fill="none" stroke="${stroke}" stroke-width="2"/>
        <rect x="140" y="33" width="65" height="24" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="172" y="25" fill="${txt}" font-size="12" text-anchor="middle" font-family="JetBrains Mono">R=${fmtEng(p.r, "Ω")}</text>
        <path d="M205 45 H290 V92" fill="none" stroke="${stroke}" stroke-width="2"/>
        <line x1="265" y1="92" x2="315" y2="92" stroke="${accent}" stroke-width="3.5"/>
        <line x1="265" y1="106" x2="315" y2="106" stroke="${accent}" stroke-width="3.5"/>
        <text x="326" y="104" fill="${accent}" font-size="12" font-family="JetBrains Mono">C=${p.c_uf}µF</text>
        <path d="M290 106 V165 H65 V129" fill="none" stroke="${stroke}" stroke-width="2"/>
        <text x="200" y="185" fill="${txt}" font-size="11" text-anchor="middle" font-family="JetBrains Mono">Mode: ${p.mode.toUpperCase()} • t = ${p.t}s</text>
      </svg>`;
  } else if (type === "led_resistor") {
    box.innerHTML = `
      <svg viewBox="0 0 420 200">
        <circle cx="70" cy="100" r="24" fill="none" stroke="${stroke}" stroke-width="2.2"/>
        <text x="70" y="104" fill="${txt}" font-size="12" text-anchor="middle" font-family="JetBrains Mono">${p.vs}V</text>
        <path d="M70 76 V45 H145" fill="none" stroke="${stroke}" stroke-width="2"/>
        <rect x="145" y="33" width="65" height="24" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="177" y="25" fill="${txt}" font-size="12" text-anchor="middle" font-family="JetBrains Mono">R=${p.r}Ω</text>
        <path d="M210 45 H285 V84" fill="none" stroke="${stroke}" stroke-width="2"/>
        <polygon points="268,84 302,84 285,118" fill="rgba(16,185,129,0.22)" stroke="${accent}" stroke-width="2.2"/>
        <line x1="268" y1="118" x2="302" y2="118" stroke="${accent}" stroke-width="2.5"/>
        <text x="315" y="104" fill="${accent}" font-size="12" font-family="JetBrains Mono">LED Vf=${p.vf}V</text>
        <path d="M285 118 V160 H70 V124" fill="none" stroke="${stroke}" stroke-width="2"/>
      </svg>`;
  } else if (type === "op_amp") {
    box.innerHTML = `
      <svg viewBox="0 0 420 200">
        <polygon points="155,55 155,145 255,100" fill="rgba(0,229,255,0.1)" stroke="${stroke}" stroke-width="2.2"/>
        <text x="170" y="85" fill="${txt}" font-size="14" font-family="JetBrains Mono">−</text>
        <text x="170" y="126" fill="${txt}" font-size="14" font-family="JetBrains Mono">+</text>
        <path d="M65 80 H155 M115 80 V35 H275 V100 M255 100 H340" fill="none" stroke="${stroke}" stroke-width="2"/>
        <rect x="165" y="23" width="60" height="22" rx="4" fill="rgba(16,185,129,0.16)" stroke="${accent}" stroke-width="2"/>
        <text x="195" y="16" fill="${accent}" font-size="11" text-anchor="middle" font-family="JetBrains Mono">Rf=${fmtEng(p.rf, "Ω")}</text>
        <text x="345" y="104" fill="${accent}" font-size="12" font-family="JetBrains Mono">Vout</text>
        <text x="205" y="178" fill="${txt}" font-size="11" text-anchor="middle" font-family="JetBrains Mono">${p.topology.toUpperCase()} • Rin=${fmtEng(p.rin, "Ω")} • ±${p.vrail}V</text>
      </svg>`;
  } else {
    box.innerHTML = `
      <svg viewBox="0 0 420 200">
        <text x="210" y="24" fill="${accent}" font-size="12" text-anchor="middle" font-family="JetBrains Mono">Vcc = ${p.vcc}V</text>
        <line x1="90" y1="34" x2="320" y2="34" stroke="${stroke}" stroke-width="2"/>
        <rect x="115" y="48" width="22" height="38" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="72" y="72" fill="${txt}" font-size="11" font-family="JetBrains Mono">R1=${fmtEng(p.r1, "Ω")}</text>
        <rect x="115" y="114" width="22" height="38" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="72" y="138" fill="${txt}" font-size="11" font-family="JetBrains Mono">R2=${fmtEng(p.r2, "Ω")}</text>
        <path d="M126 34 V48 M126 86 V114 M126 152 V175 H255" fill="none" stroke="${stroke}" stroke-width="2"/>
        <circle cx="255" cy="100" r="24" fill="rgba(16,185,129,0.12)" stroke="${accent}" stroke-width="2"/>
        <path d="M126 100 H245 M245 86 V114 M255 34 V88 M255 112 V175" fill="none" stroke="${stroke}" stroke-width="2"/>
        <rect x="244" y="44" width="22" height="32" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="276" y="65" fill="${txt}" font-size="11" font-family="JetBrains Mono">Rc=${fmtEng(p.rc, "Ω")}</text>
        <rect x="244" y="128" width="22" height="32" rx="4" fill="rgba(0,229,255,0.12)" stroke="${stroke}" stroke-width="2"/>
        <text x="276" y="148" fill="${txt}" font-size="11" font-family="JetBrains Mono">Re=${fmtEng(p.re, "Ω")}</text>
      </svg>`;
  }
}

function drawSvgCurve(chart) {
  const pts = chart?.points || [];
  if (!pts.length) return "";
  const w = 420, h = 155, padL = 44, padR = 14, padT = 24, padB = 26;
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || 1;
  const minY = Math.min(0, ...ys), maxY = Math.max(...ys, minY + 1e-3);
  const sx = (x) => padL + ((x - minX) / (maxX - minX || 1)) * (w - padL - padR);
  const sy = (y) => h - padB - ((y - minY) / (maxY - minY || 1)) * (h - padT - padB);
  const poly = pts.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
  return `
    <div style="font-size:0.78rem;font-weight:600;margin-bottom:4px;color:var(--cyan);">${escapeHtml(chart.title)}</div>
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:155px;display:block;">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="rgba(148,163,184,0.35)"/>
      <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="rgba(148,163,184,0.35)"/>
      <polyline fill="none" stroke="#00E5FF" stroke-width="2.5" points="${poly}"/>
      <text x="${padL - 5}" y="${padT + 8}" fill="#94a3b8" font-size="9.5" text-anchor="end">${maxY.toFixed(1)}</text>
      <text x="${padL - 5}" y="${h - padB}" fill="#94a3b8" font-size="9.5" text-anchor="end">${minY.toFixed(1)}</text>
      <text x="${w / 2}" y="${h - 6}" fill="#94a3b8" font-size="10" text-anchor="middle">${escapeHtml(chart.x_label)}</text>
    </svg>
  `;
}

let labTimer = null;
function updateCircuitLab() {
  clearTimeout(labTimer);
  labTimer = setTimeout(async () => {
    const cfg = CIRCUIT_CONFIGS[state.activeCircuit];
    const resp = await fetch("/api/circuit-lab", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ circuit_type: state.activeCircuit, params: cfg.params }),
    });
    const data = await resp.json();
    $("#lab-latex-box").innerHTML = `$$${data.latex_formula}$$`;
    renderKatexIn($("#lab-latex-box"));

    $("#lab-kpis").innerHTML = (data.results || [])
      .map((r) => `<div class="kpi-chip"><small>${escapeHtml(r.label)}</small><strong>${escapeHtml(r.value)}</strong></div>`)
      .join("");
    $("#lab-steps").innerHTML = (data.steps || []).map((s) => `<div>• ${escapeHtml(s)}</div>`).join("");
    renderKatexIn($("#lab-steps"));
    $("#lab-chart-box").innerHTML = drawSvgCurve(data.chart);

    const cite = data.citation;
    if (cite) {
      $("#lab-formula-cite").innerHTML = `<span style="cursor:pointer;" onclick="window.__openPdf('${cite.doc_id}', ${cite.page}, '${escapeHtml(cite.book).replaceAll("'", "")}', '')">📖 ${escapeHtml(cite.book.split(" (")[0])}, PDF p. ${cite.page}</span>`;
    }
  }, 80);
}

/* ---------- TAB 3: EVALUATION BENCHMARK ---------- */
async function loadEvalResults() {
  const res = await fetch("/api/eval-results");
  const data = await res.json();
  if (data.status !== "completed") return;
  renderEvalDashboard(data);
}

function renderEvalDashboard(data) {
  const s = data.summary;
  const b = s.baseline;
  const imp = s.improved;
  $("#eval-kpis").innerHTML = `
    <div class="card eval-kpi-card"><small>Baseline Hit@5 (Vector-Only)</small><div class="eval-kpi-val" style="color:var(--amber)">${b.hit_rate_at_5}%</div><span class="muted">${b.hits_at_5}/${b.total} questions</span></div>
    <div class="card eval-kpi-card"><small>Improved Hit@5 (Hybrid+Rerank)</small><div class="eval-kpi-val" style="color:var(--emerald)">${imp.hit_rate_at_5}%</div><span class="muted">${imp.hits_at_5}/${imp.total} questions</span></div>
    <div class="card eval-kpi-card"><small>Hit@5 Lift</small><div class="eval-kpi-val" style="color:var(--cyan)">+${s.delta_hit_rate_pp} pp</div><span class="muted">Same ${b.total} textbook questions</span></div>
    <div class="card eval-kpi-card"><small>MRR@5 Improvement</small><div class="eval-kpi-val" style="color:var(--cyan)">${imp.mrr_at_5}</div><span class="muted">Baseline: ${b.mrr_at_5} (+${s.delta_mrr})</span></div>
  `;

  $("#eval-bar-chart").innerHTML = `
    <svg viewBox="0 0 420 190" style="width:100%;height:190px;display:block;">
      <text x="105" y="175" fill="#94a3b8" font-size="11" text-anchor="middle">Top-5 Hit Rate (%)</text>
      <text x="305" y="175" fill="#94a3b8" font-size="11" text-anchor="middle">MRR@5 (×100)</text>
      <rect x="55" y="${150 - b.hit_rate_at_5 * 1.2}" width="42" height="${b.hit_rate_at_5 * 1.2}" rx="6" fill="#f59e0b"/>
      <text x="76" y="${142 - b.hit_rate_at_5 * 1.2}" fill="#f59e0b" font-size="11" font-weight="700" text-anchor="middle">${b.hit_rate_at_5}%</text>
      <rect x="110" y="${150 - imp.hit_rate_at_5 * 1.2}" width="42" height="${imp.hit_rate_at_5 * 1.2}" rx="6" fill="#10b981"/>
      <text x="131" y="${142 - imp.hit_rate_at_5 * 1.2}" fill="#10b981" font-size="11" font-weight="700" text-anchor="middle">${imp.hit_rate_at_5}%</text>

      <rect x="255" y="${150 - b.mrr_at_5 * 120}" width="42" height="${b.mrr_at_5 * 120}" rx="6" fill="#f59e0b"/>
      <text x="276" y="${142 - b.mrr_at_5 * 120}" fill="#f59e0b" font-size="11" font-weight="700" text-anchor="middle">${b.mrr_at_5}</text>
      <rect x="310" y="${150 - imp.mrr_at_5 * 120}" width="42" height="${imp.mrr_at_5 * 120}" rx="6" fill="#10b981"/>
      <text x="331" y="${142 - imp.mrr_at_5 * 120}" fill="#10b981" font-size="11" font-weight="700" text-anchor="middle">${imp.mrr_at_5}</text>

      <rect x="130" y="6" width="10" height="10" rx="2" fill="#f59e0b"/><text x="145" y="15" fill="#94a3b8" font-size="10">Baseline Vector-Only</text>
      <rect x="258" y="6" width="10" height="10" rx="2" fill="#10b981"/><text x="273" y="15" fill="#94a3b8" font-size="10">Hybrid + Rerank</text>
    </svg>
  `;

  $("#eval-tbody").innerHTML = (data.details || [])
    .map((d) => {
      const bBadge = d.baseline_hit
        ? `<span class="pill-green">HIT @${d.baseline_rank}</span>`
        : `<span class="pill-rose">MISS</span>`;
      const iBadge = d.improved_hit
        ? `<span class="pill-green">HIT @${d.improved_rank}</span>`
        : `<span class="pill-rose">MISS</span>`;
      return `
        <tr>
          <td class="mono">${d.id}</td>
          <td><strong>${escapeHtml(d.topic)}</strong></td>
          <td>${escapeHtml(d.question)}</td>
          <td class="mono">${d.expected_doc_id.replace("fiore_", "").toUpperCase()} p.${d.expected_pages.join(",")}</td>
          <td>${bBadge}<div class="muted" style="font-size:0.71rem;margin-top:3px;">${escapeHtml((d.baseline_top_pages || []).slice(0, 3).join(", "))}</div></td>
          <td>${iBadge}<div class="muted" style="font-size:0.71rem;margin-top:3px;">${escapeHtml((d.improved_top_pages || []).slice(0, 3).join(", "))}</div></td>
        </tr>
      `;
    })
    .join("");
}

$("#btn-run-eval").addEventListener("click", async () => {
  const btn = $("#btn-run-eval");
  btn.disabled = true;
  btn.textContent = "Running 14-Question Suite...";
  try {
    const res = await fetch("/api/eval-run", { method: "POST" });
    const data = await res.json();
    renderEvalDashboard(data);
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ Run Live Benchmark";
  }
});

/* ---------- TAB 4: QUICK QUIZ ---------- */
async function loadQuiz() {
  if (state.quiz.questions.length > 0) return;
  const res = await fetch("/api/quiz");
  const data = await res.json();
  state.quiz.questions = data.questions || [];
  renderQuiz();
}

function renderQuiz() {
  const qs = state.quiz.questions;
  const score = Object.entries(state.quiz.answered).filter(([id, idx]) => {
    const q = qs.find((x) => String(x.id) === id);
    return q && q.answer_index === idx;
  }).length;
  $("#quiz-score-label").textContent = `Score: ${score} / ${qs.length}`;

  $("#quiz-grid").innerHTML = qs
    .map((q) => {
      const chosen = state.quiz.answered[q.id];
      const isDone = chosen !== undefined;
      return `
        <div class="card quiz-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <span class="pill-cyan">${escapeHtml(q.topic)}</span>
            <button class="cite-pill" onclick="window.__openPdf('${q.citation.doc_id}', ${q.citation.page}, '${escapeHtml(q.citation.short_title)}', '')">📄 ${escapeHtml(q.citation.short_title)}, p. ${q.citation.page}</button>
          </div>
          <div style="font-weight:600;font-size:0.92rem;">${escapeHtml(q.question)}</div>
          <div class="quiz-options">
            ${q.options
              .map((opt, idx) => {
                let cls = "quiz-opt";
                if (isDone) {
                  if (idx === q.answer_index) cls += " correct";
                  else if (idx === chosen) cls += " wrong";
                }
                return `<button class="${cls}" ${isDone ? "disabled" : ""} onclick="window.__pickQuiz(${q.id}, ${idx})">${escapeHtml(opt)}</button>`;
              })
              .join("")}
          </div>
          ${isDone ? `<div class="quiz-exp"><strong>Explanation:</strong> ${escapeHtml(q.explanation)}</div>` : ""}
        </div>
      `;
    })
    .join("");
}

window.__pickQuiz = (qid, idx) => {
  state.quiz.answered[qid] = idx;
  renderQuiz();
};

$("#btn-reset-quiz").addEventListener("click", () => {
  state.quiz.answered = {};
  renderQuiz();
});

loadHealth();
