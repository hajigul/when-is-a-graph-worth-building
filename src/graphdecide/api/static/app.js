/* graphdecide UI.
   No build step and no external libraries: charts are hand-rolled SVG, so the
   app loads instantly and works with no network. History lives in localStorage,
   which keeps it on this machine and out of any server. */
"use strict";

const SYSTEMS = ["bm25", "vector", "graph", "hybrid"];
const LABEL = {
  bm25: "Keyword search", vector: "Vector RAG", graph: "GraphRAG",
  hybrid: "Hybrid", none: "Nothing adequate",
};
const QTYPES = [
  ["single_hop", "Single fact lookup"],
  ["two_hop", "Two-step (join two facts)"],
  ["three_hop", "Three-step chain"],
  ["set_list", "List everything matching"],
  ["aggregation_count", "Count / aggregate"],
  ["comparison", "Compare two things"],
  ["negation", "Which do NOT match"],
];
const QTYPE_LABEL = Object.fromEntries(QTYPES);
const PRESETS = {
  "Support FAQ": { single_hop: 70, set_list: 20, aggregation_count: 10 },
  "Analyst research": { two_hop: 30, three_hop: 20, set_list: 20, aggregation_count: 15, comparison: 15 },
  "Compliance audit": { single_hop: 30, negation: 20, set_list: 20, aggregation_count: 30 },
  "Entity 360 / CRM": { single_hop: 20, two_hop: 40, set_list: 30, comparison: 10 },
  "Even mix": Object.fromEntries(QTYPES.map(([k]) => [k, 14])),
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v === undefined || v === null || Number.isNaN(v) ? "-" : (v * 100).toFixed(1) + "%");
const num = (v, d = 0) => (v === undefined || v === null || Number.isNaN(v) ? "-" :
  Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const colorOf = (sys) => css(`--series-${sys}`) || css("--series-none");

/* In the standalone export there is no server: a data blob is inlined into the
   page and every request is answered from it. Everything else in this file is
   unchanged, so the two versions cannot drift apart. */
const OFFLINE = typeof window !== "undefined" && window.__GD__ !== undefined;

async function api(path, body) {
  if (OFFLINE) return offlineApi(path, body);
  const opts = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const res = await fetch(path, opts);
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { detail: text }; }
  if (!res.ok) throw new Error(data.detail || `request failed (${res.status})`);
  return data;
}

/* ─────────────────────────── glossary ─────────────────────────── */
const GLOSSARY = {
  answerability: "Whether the facts behind a question can be recovered from what the retriever returned. It needs no language model, so it measures retrieval rather than how lucky a model got.",
  dispersion: "How far apart the facts behind one answer sit. At 0 a single passage answers the question; at 1 you must join several, which is where a graph can help.",
  budget: "The tokens of context each system may put in the prompt. Holding it equal is what makes the comparison fair.",
  precision: "Of the edges your extraction pipeline produces, the share that are correct.",
  recall: "Of the true facts in your corpus, the share your pipeline actually extracts.",
  hop: "One step along an edge of the graph. Joining two facts is a two-hop question.",
  rrf: "Reciprocal rank fusion: combines several rankings by position rather than score, because BM25 scores and cosine similarities are not comparable.",
  bootstrap: "Resampling the per-question differences thousands of times to see whether a gap between two systems survives. Without it, a sweep this size produces a long list of wins that are really noise.",
  tie: "Two systems are tied when the 95% interval around their difference contains zero: the evidence does not show one is better.",
  oracle: "A perfect graph, handed over rather than extracted. It is a ceiling no real pipeline reaches, included to show the best case.",
};
const term = (key, text) =>
  `<span class="term" tabindex="0" data-tip="${esc(GLOSSARY[key] || "")}">${esc(text || key)}</span>`;

/* ──────────────────────────── history ─────────────────────────── */
const History = {
  KEY: "graphdecide.history.v2",
  MAX: 30,
  restorers: {},

  read() {
    try { return JSON.parse(localStorage.getItem(this.KEY) || "[]"); }
    catch { return []; }
  },
  write(items) {
    try { localStorage.setItem(this.KEY, JSON.stringify(items.slice(0, this.MAX))); }
    catch { /* private browsing or a full quota: history simply does not persist */ }
    this.render();
  },
  add(entry) {
    const items = this.read();
    items.unshift({ id: `h${Date.now()}${Math.random().toString(36).slice(2, 6)}`,
                    ts: Date.now(), ...entry });
    this.write(items);
  },
  remove(id) { this.write(this.read().filter((e) => e.id !== id)); },
  clear() { this.write([]); },

  when(ts) {
    const secs = Math.round((Date.now() - ts) / 1000);
    if (secs < 60) return "just now";
    if (secs < 3600) return `${Math.floor(secs / 60)} min ago`;
    if (secs < 86400) return `${Math.floor(secs / 3600)} h ago`;
    const d = new Date(ts);
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  },

  render() {
    const items = this.read();
    $("#histCount").textContent = items.length;
    $("#histList").innerHTML = items.length
      ? items.map((e) => `
        <div class="hist" data-id="${esc(e.id)}" tabindex="0" role="button">
          <div class="top">
            <span class="kind">${esc(e.kind)}</span>
            <span class="when">${esc(this.when(e.ts))}</span>
            <button class="del" data-del="${esc(e.id)}" title="Remove">&times;</button>
          </div>
          <div class="label">${esc(e.label)}</div>
          <div class="meta">${(e.meta || []).map((m) => m.color
            ? `<span><i class="dot" style="background:${m.color}"></i> ${esc(m.text)}</span>`
            : `<span>${esc(m.text)}</span>`).join("")}</div>
        </div>`).join("")
      : `<div class="empty">Nothing yet. Runs you make in the Playground, Advisor and
           Your data tabs are saved here so you can come back to them.</div>`;

    // Inline "recent" chips beside each tool.
    const chips = (kind, target, max = 4) => {
      const el = $(target);
      if (!el) return;
      const mine = items.filter((e) => e.kind === kind).slice(0, max);
      el.innerHTML = mine.length
        ? `<span class="hint" style="margin:0;align-self:center">Recent:</span>` +
          mine.map((e) => `<button data-id="${esc(e.id)}" title="${esc(e.label)}">${esc(e.label)}</button>`).join("")
        : "";
    };
    chips("playground", "#pgRecents");
    chips("advisor", "#advRecents");
    chips("your data", "#udRecents", 3);
  },

  restore(id) {
    const entry = this.read().find((e) => e.id === id);
    if (!entry) return;
    const fn = this.restorers[entry.kind];
    if (fn) fn(entry);
    closeDrawer();
  },
};

function openDrawer() { $("#drawer").classList.add("open"); $("#scrim").classList.add("open"); }
function closeDrawer() { $("#drawer").classList.remove("open"); $("#scrim").classList.remove("open"); }

$("#histBtn").addEventListener("click", openDrawer);
$("#histClose").addEventListener("click", closeDrawer);
$("#scrim").addEventListener("click", closeDrawer);
$("#histClear").addEventListener("click", () => {
  if (confirm("Remove every saved run from this browser?")) History.clear();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
document.addEventListener("click", (e) => {
  const del = e.target.closest("[data-del]");
  if (del) { e.stopPropagation(); History.remove(del.dataset.del); return; }
  const item = e.target.closest(".hist, .recents button");
  if (item && item.dataset.id) History.restore(item.dataset.id);
});

/* ───────────────────────────── chrome ─────────────────────────── */
function showPanel(name) {
  $$(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.panel === name)));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === name));
  if (name === "evidence") loadEvidence();
  if (name === "playground") loadQuestions();
  if (name === "how") loadStory();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
$$(".tab").forEach((tab) => tab.addEventListener("click", () => showPanel(tab.dataset.panel)));
document.addEventListener("click", (e) => {
  const go = e.target.closest("[data-goto]");
  if (go) showPanel(go.dataset.goto);
});

$("#theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme === "dark";
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  $("#theme").textContent = dark ? "Dark" : "Light";
  try { localStorage.setItem("graphdecide.theme", dark ? "light" : "dark"); } catch { /* ignore */ }
  if (lastEvidence) renderEvidence(lastEvidence);
  if (lastAdvice) renderAdvice(lastAdvice);
  if (storyData) renderStory();
});
try {
  const saved = localStorage.getItem("graphdecide.theme");
  if (saved === "dark") { document.documentElement.dataset.theme = "dark"; $("#theme").textContent = "Light"; }
} catch { /* ignore */ }

/* ──────────────────────────── charts ──────────────────────────── */
const ordered = (series) => SYSTEMS.filter((s) => series[s]);

function barChart(labels, series, { height = 230, yMax = 1 } = {}) {
  const names = ordered(series);
  const W = 860, left = 46, right = 14, top = 14, bottom = 54;
  const plotW = W - left - right, plotH = height - top - bottom;
  const groupW = plotW / labels.length, barW = Math.min(26, (groupW - 10) / names.length);
  let svg = `<svg viewBox="0 0 ${W} ${height}" width="100%" style="height:auto;display:block" role="img">`;
  for (let i = 0; i <= 4; i++) {
    const y = top + plotH * (i / 4);
    svg += `<line x1="${left}" y1="${y}" x2="${W - right}" y2="${y}" stroke="${css("--border")}" stroke-width="1"/>`;
    svg += `<text x="${left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${css("--text-2")}">${((1 - i / 4) * yMax).toFixed(1)}</text>`;
  }
  labels.forEach((label, gi) => {
    const gx = left + groupW * gi + groupW / 2;
    names.forEach((name, si) => {
      const v = series[name][gi];
      if (v === null || v === undefined || Number.isNaN(v)) return;
      const h = Math.max(1, (v / yMax) * plotH);
      const x = gx - (names.length * barW) / 2 + si * barW;
      svg += `<rect x="${x}" y="${top + plotH - h}" width="${barW - 2}" height="${h}" rx="3" fill="${colorOf(name)}">`
           + `<title>${esc(LABEL[name] || name)} — ${esc(label)}: ${v.toFixed(3)}</title></rect>`;
      if (barW >= 18) svg += `<text x="${x + (barW - 2) / 2}" y="${top + plotH - h - 4}" text-anchor="middle" font-size="9" fill="${css("--text-1")}">${v.toFixed(2)}</text>`;
    });
    const parts = String(label).replace(/_/g, " ").split(" ");
    svg += `<text x="${gx}" y="${top + plotH + 16}" text-anchor="middle" font-size="11" fill="${css("--text-1")}">${esc(parts[0])}</text>`;
    if (parts[1]) svg += `<text x="${gx}" y="${top + plotH + 29}" text-anchor="middle" font-size="11" fill="${css("--text-1")}">${esc(parts.slice(1).join(" "))}</text>`;
  });
  return svg + "</svg>";
}

function lineChart(xs, series, xlabel) {
  const names = ordered(series);
  const W = 420, H = 230, left = 44, right = 58, top = 16, bottom = 44;
  const plotW = W - left - right, plotH = H - top - bottom;
  const xv = xs.map(Number);
  const xmin = Math.min(...xv), xmax = Math.max(...xv);
  const sx = (v) => left + (xmax === xmin ? plotW / 2 : ((v - xmin) / (xmax - xmin)) * plotW);
  const sy = (v) => top + plotH - v * plotH;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="height:auto;display:block" role="img">`;
  for (let i = 0; i <= 4; i++) {
    const y = top + plotH * (i / 4);
    svg += `<line x1="${left}" y1="${y}" x2="${W - right}" y2="${y}" stroke="${css("--border")}"/>`
         + `<text x="${left - 7}" y="${y + 4}" text-anchor="end" font-size="10" fill="${css("--text-2")}">${(1 - i / 4).toFixed(1)}</text>`;
  }
  const ends = [];
  names.forEach((name) => {
    const pts = xv.map((x, i) => [sx(x), sy(series[name][i])]).filter((p) => !Number.isNaN(p[1]));
    if (!pts.length) return;
    svg += `<polyline fill="none" stroke="${colorOf(name)}" stroke-width="2" stroke-linejoin="round" points="${pts.map((p) => p.join(",")).join(" ")}"/>`;
    pts.forEach((p, i) => {
      svg += `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="${colorOf(name)}" stroke="${css("--surface-1")}" stroke-width="1.5">`
           + `<title>${esc(LABEL[name] || name)} at ${esc(xs[i])}: ${series[name][i].toFixed(3)}</title></circle>`;
    });
    ends.push({ name, x: pts[pts.length - 1][0], y: pts[pts.length - 1][1] });
  });
  ends.sort((a, b) => a.y - b.y);
  ends.forEach((e, i) => {
    if (i && e.y - ends[i - 1].y < 12) e.y = ends[i - 1].y + 12;
    svg += `<text x="${e.x + 7}" y="${e.y + 4}" font-size="11" fill="${css("--text-1")}">${esc(e.name)}</text>`;
  });
  svg += `<text x="${left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="11" fill="${css("--text-2")}">${esc(xlabel)}</text>`;
  xs.forEach((x, i) => {
    if (xs.length > 7 && i % 2) return;
    svg += `<text x="${sx(xv[i])}" y="${top + plotH + 15}" text-anchor="middle" font-size="10" fill="${css("--text-2")}">${esc(x)}</text>`;
  });
  return svg + "</svg>";
}

const legend = (names = SYSTEMS) => `<div class="legend">` +
  names.map((n) => `<span><i style="background:${colorOf(n)}"></i>${esc(LABEL[n] || n)}</span>`).join("") + `</div>`;

function tableFrom(headers, rows, highlight) {
  return `<table><thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>`
    + rows.map((r) => `<tr${r[0] === highlight ? ' class="highlight"' : ""}>`
      + r.map((c, i) => `<td${i ? ' class="num"' : ""}>${esc(c)}</td>`).join("") + "</tr>").join("")
    + "</tbody></table>";
}

/* ═════════════════════════ HOW IT WORKS ═══════════════════════════ */
let storyData = null;

async function loadStory() {
  if (storyData) return;
  try {
    const [results, questions] = await Promise.all([
      api("/api/results").catch(() => null),
      api("/api/questions?dispersion=scattered&graph=extracted").catch(() => null),
    ]);
    storyData = { results, questions };
  } catch { storyData = { results: null, questions: null }; }
  renderStory();
}

/* The dispersion widget. Two facts answer one question; the slider moves them
   apart. The point it makes is not that retrieval gets harder in general, but
   that the second passage stops sharing any word with the question. */
function dispersionFigure(d) {
  const N = 8, W = 780, H = 128, gap = 9;
  const bw = (W - gap * (N - 1)) / N;
  const spacing = Math.round(d * 3);
  const slots = [0, Math.min(N - 1, 0 + spacing)];
  const facts = [
    { txt: "Priya Raman — member of — Granite", short: "fact 1" },
    { txt: "Granite — based in — Lisbon", short: "fact 2" },
  ];
  const colours = [css("--series-graph"), css("--series-hybrid")];
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="height:auto;display:block" role="img">`;
  for (let i = 0; i < N; i++) {
    const x = i * (bw + gap);
    const holds = slots.map((s, k) => (s === i ? k : -1)).filter((k) => k >= 0);
    svg += `<rect x="${x}" y="30" width="${bw}" height="72" rx="7" fill="${css("--surface-2")}"
             stroke="${holds.length ? css("--accent") : css("--border")}" stroke-width="${holds.length ? 2 : 1}"/>`;
    svg += `<text x="${x + bw / 2}" y="22" text-anchor="middle" font-size="10" fill="${css("--text-2")}">passage ${i + 1}</text>`;
    holds.forEach((k, j) => {
      svg += `<rect x="${x + 7}" y="${40 + j * 26}" width="${bw - 14}" height="20" rx="5" fill="${colours[k]}"/>`
           + `<text x="${x + bw / 2}" y="${54 + j * 26}" text-anchor="middle" font-size="10"
                 fill="#fff" font-weight="700">${facts[k].short}</text>`;
    });
  }
  svg += "</svg>";
  const distinct = new Set(slots).size;
  const caption = distinct === 1
    ? `Both facts sit in <b>one passage</b>. Any retriever that finds it can answer. A graph adds nothing here.`
    : `The facts are now in <b>${distinct} different passages</b>. And notice the second one: it says
       “Granite is based in Lisbon”. The question — <i>“In which city does Priya Raman's team sit?”</i> —
       never mentions Granite or Lisbon, so that passage shares <b>no word and no meaning</b> with the
       question. Keyword and vector search rank by similarity to the question, so they cannot find it.
       A graph walks <i>Priya → Granite → Lisbon</i> and reaches it regardless.`;
  return { svg, caption, distinct };
}

function budgetFigure() {
  const budget = 1200, perPassage = 72, perFact = 12;
  const vectorPassages = Math.floor(budget / perPassage);
  const factTokens = Math.round(budget * 0.35);
  const graphFacts = Math.floor(factTokens / perFact);
  const graphPassages = Math.floor((budget - factTokens) / perPassage);
  const block = (n, colour, w) =>
    Array.from({ length: n }, () => `<i style="background:${colour};width:${w}%"></i>`).join("");
  return `
    <div class="budgetrow">
      <div class="lbl"><span>${esc(LABEL.vector)}</span><b>${vectorPassages} passages</b></div>
      <div class="budgetbar">${block(vectorPassages, colorOf("vector"), 100 / vectorPassages)}</div>
    </div>
    <div class="budgetrow">
      <div class="lbl"><span>${esc(LABEL.graph)}</span><b>${graphFacts} facts + ${graphPassages} passages</b></div>
      <div class="budgetbar">
        <i style="background:${colorOf("graph")};width:35%"></i>
        ${block(graphPassages, colorOf("bm25"), 65 / graphPassages)}
      </div>
    </div>
    <figcaption>Both rows are exactly ${budget} tokens. GraphRAG spends about a third of its budget on
      facts it read off the graph and the rest on passages. It does not get a bigger prompt, it spends
      the same one differently.</figcaption>`;
}

function renderStory() {
  const r = storyData && storyData.results;
  const byType = r && r.by_qtype ? r.by_qtype : null;
  const cell = (qtype, system) => {
    if (!byType) return null;
    const i = byType.index.indexOf(qtype);
    return i < 0 ? null : byType.series[system]?.[i];
  };
  const fmt = (v) => (v === null || v === undefined ? "—" : pct(v));
  const scn = storyData && storyData.questions ? storyData.questions.scenario : null;

  const contradiction = byType ? `
    <div class="twoup">
      <div>
        <h3>“Vector search is fine”</h3>
        <p>Ask <b>how many projects use Kafka</b>. Every passage that names Kafka is a good match for the
           question, so an ordinary index retrieves them all.</p>
        <div class="bars">
          ${["vector", "graph"].map((s) => `<div class="brow"><span>${esc(LABEL[s])}</span>
            <span class="track"><span class="fill" style="width:${(cell("aggregation_count", s) || 0) * 100}%;background:${colorOf(s)}"></span></span>
            <span class="n">${fmt(cell("aggregation_count", s))}</span></div>`).join("")}
        </div>
        <p class="hint" style="margin-top:8px">Vector search wins. The graph is overhead.</p>
      </div>
      <div>
        <h3>“You need a graph”</h3>
        <p>Ask <b>in which city Priya's team sits</b>. The passage holding the answer never mentions
           Priya, so similarity to the question cannot find it.</p>
        <div class="bars">
          ${["vector", "graph"].map((s) => `<div class="brow"><span>${esc(LABEL[s])}</span>
            <span class="track"><span class="fill" style="width:${(cell("two_hop", s) || 0) * 100}%;background:${colorOf(s)}"></span></span>
            <span class="n">${fmt(cell("two_hop", s))}</span></div>`).join("")}
        </div>
        <p class="hint" style="margin-top:8px">The graph wins by a wide margin.</p>
      </div>
    </div>
    <div class="takeaway"><b>Same corpus, same systems, opposite conclusions.</b> Both camps are
      reporting honestly. They are just asking different questions.</div>`
    : `<p class="hint">Run the benchmark to fill this section with live numbers.</p>`;

  const findings = r && r.summary ? `
    <div class="statline">
      ${SYSTEMS.filter((s) => r.summary[s]).map((s) => `<div class="stat">
        <b style="color:${colorOf(s)}">${pct(r.summary[s].answerable)}</b>
        <span>${esc(LABEL[s])}</span></div>`).join("")}
    </div>
    <p class="hint">Averaged over every condition — which is exactly the number that misleads people.
      Split it by question type and the averages stop being useful:</p>
    ${legend()}
    ${barChart(byType.index, byType.series)}
    <div class="takeaway"><b>A graph is transformative for joins, lists and negation, and a liability
      for counting.</b> One headline number for “GraphRAG” hides both halves.</div>` : "";

  $("#storyBody").innerHTML = `
    <div class="card">
      <h2>The same benchmark supports both claims</h2>
      ${contradiction}
    </div>

    <div class="card">
      <h2>So the benchmark builds worlds where the answer is known exactly</h2>
      <p>Real corpora cannot settle this, because nobody knows which passage “really” contains an
         answer, and you cannot turn the difficulty up and down. So this project generates a corporate
         knowledge base — people, teams, projects, technologies, incidents — writes every fact into
         exactly one passage, and then asks questions whose evidence it therefore knows precisely.</p>
      <div class="pipeline">
        <div class="stage"><h4>World</h4><span>Entities and the true facts between them.</span></div>
        <div class="arrow">→</div>
        <div class="stage"><h4>Passages</h4><span>Each fact written once, in varied wording, padded with
          distractors and near-miss names.</span></div>
        <div class="arrow">→</div>
        <div class="stage"><h4>Questions</h4><span>Seven types, each carrying its answer, its facts and
          the passages that state them.</span></div>
        <div class="arrow">→</div>
        <div class="stage"><h4>Graph</h4><span>Perfect, extracted, or deliberately damaged — and
          measured either way.</span></div>
      </div>
      ${scn ? `<p class="hint" style="margin-top:12px">The world loaded right now holds
        <b>${num(scn.n_chunks)}</b> passages, <b>${num(scn.n_facts)}</b> gold facts and a graph of
        <b>${num(scn.graph.nodes)}</b> entities joined by <b>${num(scn.graph.edges)}</b> edges, extracted
        at ${pct(scn.graph_precision)} precision.</p>` : ""}
      <div class="takeaway">Because every fact has a known home, we can ask something most RAG
        evaluations cannot: <b>did the retriever actually find the evidence</b>, separately from whether
        a language model then phrased a good answer.</div>
    </div>

    <div class="card">
      <h2>The dial that decides everything</h2>
      <p>Whether a graph helps turns mostly on one property of your corpus: how far apart the facts
         behind a single answer sit. Drag the slider.</p>
      <figure class="demo" style="margin:0">
        <div class="ctl">
          <label for="dispDemo">Evidence ${term("dispersion", "dispersion")}</label>
          <input type="range" id="dispDemo" min="0" max="1" step="0.5" value="1">
          <span class="readout" id="dispRead"></span>
        </div>
        <div id="dispSvg"></div>
        <figcaption id="dispCap"></figcaption>
      </figure>
      <div class="takeaway">If your answers already live in single passages, a graph is expensive
        scaffolding. <b>The further the evidence scatters, the more structure earns its keep.</b></div>
    </div>

    <div class="card">
      <h2>Four ways to find the evidence</h2>
      <div class="sysgrid">
        <div class="s" style="border-top-color:${colorOf("bm25")}">
          <h4>${esc(LABEL.bm25)}</h4>
          <p>Ranks passages by word overlap with the question. Old, fast, and surprisingly hard to beat
             when the question happens to name the words in the answer.</p>
          <div class="cost"><b>Cost:</b> an index. Minutes.</div>
        </div>
        <div class="s" style="border-top-color:${colorOf("vector")}">
          <h4>${esc(LABEL.vector)}</h4>
          <p>Ranks passages by meaning rather than wording, so it survives paraphrase. It still ranks
             passages <i>against the question</i>, so a passage sharing nothing with the question is
             invisible to it.</p>
          <div class="cost"><b>Cost:</b> embed the corpus. Hours.</div>
        </div>
        <div class="s" style="border-top-color:${colorOf("graph")}">
          <h4>${esc(LABEL.graph)}</h4>
          <p>Finds the entities named in the question, then walks the graph outward to gather connected
             facts and the passages that state them. It can also sweep a whole relation for counting
             and “which do not” questions.</p>
          <div class="cost"><b>Cost:</b> extract a graph and keep it fresh. Weeks, then forever.</div>
        </div>
        <div class="s" style="border-top-color:${colorOf("hybrid")}">
          <h4>${esc(LABEL.hybrid)}</h4>
          <p>Fuses all three rankings with ${term("rrf", "reciprocal rank fusion")} and prepends the
             graph's facts. Usually the best, and the most machinery to run.</p>
          <div class="cost"><b>Cost:</b> everything above, together.</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Making the contest fair</h2>
      <p>Most published comparisons give the graph system a larger prompt, which quietly measures who
         was allowed to send more text. Here every system is packed to the same
         ${term("budget", "token budget")} and has to choose what to spend it on.</p>
      <div class="demo">${budgetFigure()}</div>
    </div>

    <div class="card">
      <h2>What gets measured, and why not just ask a model</h2>
      <p>The obvious test is to generate an answer and grade it. That conflates two different things:
         a weak model fails on a perfect context, and a strong one guesses correctly with no evidence
         at all. Neither tells you whether retrieval did its job.</p>
      <p>So the headline metric is ${term("answerability", "answerability")}: could the facts behind
         the question be recovered from what came back? It is measured at the level of <b>facts</b>
         rather than passages, so a graph that hands over a fact directly and a passage system that
         finds the paragraph stating it are judged on the same footing.</p>
      <p>Differences are then tested with a ${term("bootstrap", "paired bootstrap")}, and a gap whose
         interval crosses zero is recorded as a ${term("tie", "tie")} rather than a win.</p>
      <div class="takeaway">A real generator is still supported and reported separately. The headline
        number simply does not depend on which model you happened to use.</div>
    </div>

    <div class="card">
      <h2>What the sweep found</h2>
      ${findings}
      <h3 style="margin-top:20px">The finding that surprised us</h3>
      <p>Three-step questions fail even with a <b>perfect</b> graph. The natural assumption is that the
         retriever cannot walk far enough — and that assumption is wrong. Traversal reaches
         <b>100%</b> of the needed facts at depth two. The ranker then throws a third of them away to
         fit the budget, and answerability collapses to about 18%. Raising the depth moves it under
         three points.</p>
      <div class="takeaway"><b>Multi-hop GraphRAG fails at ranking, not at reach.</b> If yours
        underperforms, the fix is in how you choose which facts reach the prompt, not in how deep
        you walk.</div>
    </div>

    <div class="card">
      <h2>Turning that into a decision</h2>
      <p>Knowing which system scores highest is not the decision. A graph has to be built, refreshed and
         kept correct, so the useful question is: <b>what is the cheapest option that is not measurably
         worse than the best?</b> Every cell of the sweep is labelled that way, and a small decision
         tree is fitted to the labels.</p>
      <p>Following that rule lands within half a point of always using GraphRAG while skipping the graph
         entirely for about one case in six. It is a modest, real saving — and it is reported as such:
         the rule does <i>not</i> beat a majority-class baseline when it has to generalise to a graph
         quality it never saw.</p>
      <div class="cta" style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px">
        <button class="primary" style="width:auto" data-goto="playground">Watch one question run</button>
        <button class="ghost" data-goto="advisor">Get a recommendation for my case</button>
        <button class="ghost" data-goto="evidence">Show me all the numbers</button>
        <button class="ghost" data-goto="yourdata">Test it on my own data</button>
      </div>
    </div>`;

  const slider = $("#dispDemo");
  const paint = () => {
    const { svg, caption } = dispersionFigure(Number(slider.value));
    $("#dispSvg").innerHTML = svg;
    $("#dispCap").innerHTML = caption;
    $("#dispRead").textContent =
      Number(slider.value) === 0 ? "co-located" : Number(slider.value) === 0.5 ? "mixed" : "scattered";
  };
  slider.addEventListener("input", paint);
  paint();
}

/* ═══════════════════════════ PLAYGROUND ═══════════════════════════ */
let questionsLoaded = "";

async function loadQuestions() {
  const key = `${$("#pgDispersion").value}|${$("#pgGraph").value}`;
  if (questionsLoaded === key) return;
  $("#pgMeta").textContent = "Building that scenario…";
  try {
    const data = await api(`/api/questions?dispersion=${$("#pgDispersion").value}&graph=${$("#pgGraph").value}`);
    const groups = {};
    data.questions.forEach((q) => { (groups[q.qtype] ||= []).push(q); });
    $("#pgQuestion").innerHTML = QTYPES.filter(([k]) => groups[k]).map(([k, label]) =>
      `<optgroup label="${esc(label)}">` + groups[k].map((q) =>
        `<option value="${esc(q.id)}">${esc(q.text)}</option>`).join("") + "</optgroup>").join("");
    $("#pgMeta").innerHTML =
      `${num(data.scenario.n_chunks)} passages · ${num(data.scenario.n_facts)} gold facts · graph of `
      + `${num(data.scenario.graph.nodes)} entities and ${num(data.scenario.graph.edges)} edges · `
      + `${term("precision", "precision")} ${pct(data.scenario.graph_precision)}, `
      + `${term("recall", "recall")} ${pct(data.scenario.graph_recall)}`;
    questionsLoaded = key;
    updateTip();
  } catch (err) { $("#pgMeta").textContent = err.message; }
}

function updateTip() {
  const opt = $("#pgQuestion").selectedOptions[0];
  const group = opt && opt.parentElement.label ? opt.parentElement.label : "";
  const hops = Number($("#pgHops").value);
  const tips = {
    "Three-step chain": "Three-step questions are where everything struggles. Watch the graph reach the facts and still fail: the ranking drops them before they fit the budget.",
    "Count / aggregate": "Counting is the case where a plain index wins. Every passage naming the term matches the question, so there is nothing for a graph to add.",
    "Which do NOT match": "Answering this needs every team's location, not just the ones in the city named. Passage retrieval cannot enumerate; the graph sweeps the whole relation.",
    "Two-step (join two facts)": "The clearest win for structure: the second passage shares no wording with the question, so similarity search cannot reach it.",
    "List everything matching": "The answer is spread over many passages, so top-k retrieval truncates it.",
  };
  let text = tips[group] || "";
  if (group === "Three-step chain" && hops < 3) {
    text += " Traversal depth is set to " + hops + ", below the three hops this question needs.";
  }
  const el = $("#pgTip");
  el.hidden = !text;
  el.textContent = text;
}
["pgQuestion", "pgHops"].forEach((id) => $("#" + id).addEventListener("change", updateTip));
["pgDispersion", "pgGraph"].forEach((id) =>
  $("#" + id).addEventListener("change", () => { questionsLoaded = ""; loadQuestions(); }));

async function runPlayground() {
  const btn = $("#pgRun");
  btn.disabled = true; btn.textContent = "Running…";
  const scenario = {
    question_id: $("#pgQuestion").value,
    dispersion: $("#pgDispersion").value,
    graph: $("#pgGraph").value,
    max_hops: Number($("#pgHops").value),
  };
  try {
    const data = await api("/api/playground", scenario);
    renderPlayground(data);
    const winners = data.systems.filter((s) => s.answerable === 1).map((s) => s.system);
    History.add({
      kind: "playground",
      label: data.question.text,
      meta: [
        { text: `${QTYPE_LABEL[data.question.qtype] || data.question.qtype}` },
        { text: scenario.graph + " graph" },
        ...(winners.length
          ? winners.map((w) => ({ text: LABEL[w], color: colorOf(w) }))
          : [{ text: "none answered" }]),
      ],
      payload: { scenario, data: trimPlayground(data) },
    });
  } catch (err) {
    $("#pgResults").innerHTML = `<div class="card"><div class="note warn">${esc(err.message)}</div></div>`;
  } finally { btn.disabled = false; btn.textContent = "Run"; }
}

/* Keep stored runs small: history is for revisiting a verdict, not for archiving
   every passage the retriever touched. */
function trimPlayground(d) {
  return {
    ...d,
    systems: d.systems.map((s) => ({
      ...s,
      passages: s.passages.slice(0, 6).map((p) => ({ ...p, text: p.text.slice(0, 320) })),
    })),
  };
}

History.restorers["playground"] = (entry) => {
  const { scenario, data } = entry.payload;
  showPanel("playground");
  $("#pgDispersion").value = scenario.dispersion;
  $("#pgGraph").value = scenario.graph;
  $("#pgHops").value = String(scenario.max_hops);
  questionsLoaded = "";
  loadQuestions().then(() => { $("#pgQuestion").value = scenario.question_id; updateTip(); });
  renderPlayground(data, true);
};

function renderPlayground(d, fromHistory = false) {
  const q = d.question;
  const answered = d.systems.filter((s) => s.answerable === 1).map((s) => LABEL[s.system]);
  const head = `<div class="card">
    ${fromHistory ? `<div class="note">Showing a saved run from your history. Press <b>Run</b> to repeat it live.</div>` : ""}
    <h2>${esc(q.text)}</h2>
    <p class="hint">${esc(QTYPE_LABEL[q.qtype] || q.qtype)} · needs ${q.hops ?? "?"} hop(s) ·
      correct answer: <b>${esc((q.answers || []).join(", ")) || "unknown"}</b> ·
      ${d.gold_chunks.length} passage(s) truly contain it</p>
    <div class="takeaway" style="margin-top:10px">
      ${answered.length
        ? `<b>${esc(answered.join(" and "))}</b> recovered every fact needed. The others retrieved
           readable text that does not contain the answer.`
        : `<b>No system recovered every fact.</b> Compare the “facts missing” list in each column to see
           what each one failed to reach.`}
    </div></div>`;

  const cards = d.systems.map((s) => {
    const ok = s.answerable === 1;
    return `<div class="syscard">
      <div class="head" style="background:${colorOf(s.system)}">
        <span>${esc(LABEL[s.system] || s.system)}</span>
        <span class="badge">${s.answerable === undefined ? "" : ok ? "ANSWERABLE" : "CANNOT ANSWER"}</span>
      </div>
      <div class="body">
        <div class="kv"><span>Facts recovered</span><b>${pct(s.fact_recall)}</b></div>
        <div class="kv"><span>Gold passages found</span><b>${pct(s.chunk_recall)}</b></div>
        <div class="kv"><span>Context used</span><b>${num(s.context_tokens)} tok</b></div>
        <div class="kv"><span>Latency</span><b>${num(s.latency_ms, 2)} ms</b></div>
        ${s.facts && s.facts.length ? `<details><summary>${s.facts.length} fact(s) handed to the model</summary>
          <ul class="factlist">${s.facts.map((f) => `<li><b>${esc(f.head)}</b> ${esc(f.rel.replace(/_/g, " "))} <b>${esc(f.tail)}</b></li>`).join("")}</ul></details>` : ""}
        ${s.missing_facts && s.missing_facts.length ? `<details><summary style="color:var(--bad)">${s.missing_facts.length} fact(s) missing</summary>
          <ul class="factlist">${s.missing_facts.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></details>` : ""}
        ${s.trace && s.trace.seeds ? `<details><summary>How it searched</summary>
          <ul class="factlist"><li>entities linked: ${esc((s.trace.seeds || []).join(", ") || "none")}</li>
          <li>relations inferred: ${esc(Object.keys(s.trace.relations || {}).join(", ") || "none")}</li>
          ${(s.trace.relation_complete || []).length ? `<li>whole relation swept: ${esc(s.trace.relation_complete.join(", "))}</li>` : ""}
          </ul></details>` : ""}
        <details${fromHistory ? "" : " open"}><summary>${s.n_passages} passage(s) retrieved</summary>
          ${s.passages.map((p) => `<div class="passage${p.is_gold ? " gold" : ""}">
            <span class="pid">${esc(p.id)}${p.is_gold ? " · contains the answer" : ""}</span><br>${esc(p.text)}</div>`).join("")}
        </details>
      </div></div>`;
  }).join("");

  $("#pgResults").innerHTML = head + `<div class="cols" style="margin-top:18px">${cards}</div>`;
}
$("#pgRun").addEventListener("click", runPlayground);

/* ════════════════════════════ ADVISOR ═════════════════════════════ */
function buildMix() {
  $("#mix").innerHTML = QTYPES.map(([key, label]) => `
    <label class="field"><span class="row"><span>${esc(label)}</span>
      <span class="val" id="w_${key}_v">0%</span></span>
      <input type="range" class="mixw" id="w_${key}" data-key="${key}" min="0" max="100" step="5" value="0"></label>`).join("");
  $("#presets").innerHTML = Object.keys(PRESETS)
    .map((name) => `<button class="ghost preset" data-name="${esc(name)}">${esc(name)}</button>`).join("");
  $$(".preset").forEach((b) => b.addEventListener("click", () => {
    applyPreset(PRESETS[b.dataset.name]);
    $$(".preset").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  }));
  $$(".mixw").forEach((s) => s.addEventListener("input", () => {
    $$(".preset").forEach((x) => x.setAttribute("aria-pressed", "false"));
    refreshMix();
  }));
}

function applyPreset(preset) {
  QTYPES.forEach(([k]) => { $(`#w_${k}`).value = preset[k] || 0; });
  refreshMix();
}

function readMix() {
  const raw = {};
  QTYPES.forEach(([k]) => { const v = Number($(`#w_${k}`).value); if (v > 0) raw[k] = v; });
  return raw;
}

function refreshMix() {
  const raw = readMix();
  const total = Object.values(raw).reduce((a, b) => a + b, 0);
  QTYPES.forEach(([k]) => {
    const v = raw[k] || 0;
    $(`#w_${k}_v`).textContent = total ? ((v / total) * 100).toFixed(0) + "%" : "0%";
  });
}

const DISP_WORDS = [
  [0.2, "one passage usually holds the whole answer"],
  [0.5, "answers often span two passages"],
  [0.8, "answers usually span several passages"],
  [1.01, "evidence is scattered right across the corpus"],
];

function syncAdvisor() {
  $("#corpusVal").textContent = num(Math.round(10 ** Number($("#corpusSize").value)));
  $("#dispVal").textContent = Number($("#dispersion").value).toFixed(2);
  $("#dispWord").textContent = DISP_WORDS.find(([t]) => Number($("#dispersion").value) < t)[1];
  $("#gpVal").textContent = Number($("#graphPrecision").value).toFixed(2);
  $("#grVal").textContent = Number($("#graphRecall").value).toFixed(2);
  $("#hopVal").textContent = $("#maxHops").value;
  $("#mqVal").textContent = num(Math.round(10 ** Number($("#monthlyQueries").value)));
}
["corpusSize", "dispersion", "graphPrecision", "graphRecall", "maxHops", "monthlyQueries"]
  .forEach((id) => $("#" + id).addEventListener("input", syncAdvisor));

let lastAdvice = null;

function advisorInputs() {
  return {
    question_mix: readMix(),
    corpus_size: Math.round(10 ** Number($("#corpusSize").value)),
    dispersion: Number($("#dispersion").value),
    graph_precision: Number($("#graphPrecision").value),
    graph_recall: Number($("#graphRecall").value),
    max_hops: Number($("#maxHops").value),
    monthly_queries: Math.round(10 ** Number($("#monthlyQueries").value)),
    usd_per_1k_context_tokens: Number($("#usdPer1k").value),
  };
}

async function requestAdvice() {
  const payload = advisorInputs();
  if (!Object.keys(payload.question_mix).length) {
    $("#verdictCard").innerHTML = `<div class="note warn">Give at least one question type a weight above zero.</div>`;
    return;
  }
  const btn = $("#adviseBtn");
  btn.disabled = true; btn.textContent = "Working…";
  try {
    lastAdvice = await api("/api/advise", payload);
    renderAdvice(lastAdvice);
    const top = Object.entries(payload.question_mix).sort((a, b) => b[1] - a[1])[0];
    History.add({
      kind: "advisor",
      label: `${QTYPE_LABEL[top[0]] || top[0]}-led mix · ${num(payload.corpus_size)} passages`,
      meta: [
        { text: lastAdvice.recommended_label, color: colorOf(lastAdvice.recommended) },
        { text: `precision ${payload.graph_precision.toFixed(2)}` },
        { text: `dispersion ${payload.dispersion.toFixed(2)}` },
      ],
      payload: { inputs: payload, advice: lastAdvice },
    });
  } catch (err) {
    $("#verdictCard").innerHTML = `<div class="note warn">${esc(err.message)}</div>`;
  } finally { btn.disabled = false; btn.textContent = "Get a recommendation"; }
}

History.restorers["advisor"] = (entry) => {
  const { inputs, advice } = entry.payload;
  showPanel("advisor");
  QTYPES.forEach(([k]) => { $(`#w_${k}`).value = inputs.question_mix[k] || 0; });
  $("#corpusSize").value = String(Math.log10(inputs.corpus_size));
  $("#dispersion").value = String(inputs.dispersion);
  $("#graphPrecision").value = String(inputs.graph_precision);
  $("#graphRecall").value = String(inputs.graph_recall);
  $("#maxHops").value = String(inputs.max_hops);
  $("#monthlyQueries").value = String(Math.log10(inputs.monthly_queries));
  $("#usdPer1k").value = String(inputs.usd_per_1k_context_tokens);
  $$(".preset").forEach((x) => x.setAttribute("aria-pressed", "false"));
  syncAdvisor(); refreshMix();
  lastAdvice = advice;
  renderAdvice(advice, true);
};

function renderAdvice(a, fromHistory = false) {
  const rec = a.recommended;
  const exp = a.expected_answerable || {};
  const cheapest = exp.vector !== undefined ? "vector" : SYSTEMS.find((s) => exp[s] !== undefined);
  const gain = exp[rec] !== undefined && exp[cheapest] !== undefined ? exp[rec] - exp[cheapest] : null;

  const why = rec === "none"
    ? "On this mix, nothing tested reaches a usable level. Rethink the questions or the corpus before choosing a retriever."
    : rec === "graph" || rec === "hybrid"
      ? `A graph earns its place here: ${gain !== null ? "about " + (gain * 100).toFixed(0) + " points of answerability over vector RAG" : "it leads on this mix"}.`
      : "A graph is not worth building for this mix. Plain retrieval handles the questions you actually get.";

  $("#verdictCard").innerHTML = `
    ${fromHistory ? `<div class="note">Showing a saved recommendation. The inputs on the left have been restored too.</div>` : ""}
    <h2>Recommendation</h2>
    <div class="verdict">
      <span class="pill sw-${esc(rec)}">${esc(a.recommended_label || LABEL[rec] || rec)}</span>
      <span class="why">${esc(why)}</span>
    </div>
    <h3>Expected ${term("answerability", "answerability")} on your mix</h3>
    ${legend()}
    <div class="bars">${SYSTEMS.filter((s) => exp[s] !== undefined).map((s) => `
      <div class="brow"><span>${esc(LABEL[s])}</span>
        <span class="track"><span class="fill" style="width:${(exp[s] * 100).toFixed(1)}%;background:${colorOf(s)}"></span></span>
        <span class="n">${pct(exp[s])}</span></div>`).join("")}</div>
    <p class="hint" style="margin-top:12px">Values come from the benchmark cells nearest to your
      settings, not from a model of them.</p>
    ${(a.caveats || []).length ? `<ul class="caveats">${a.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>` : ""}`;

  const sys = (a.economics && a.economics.systems) || {};
  const rows = SYSTEMS.filter((s) => sys[s]).map((s) => [
    LABEL[s], pct(sys[s].expected_answerable),
    sys[s].graph_build_usd ? "$" + num(sys[s].graph_build_usd, 2) : "-",
    "$" + num(sys[s].monthly_query_usd, 2), "$" + num(sys[s].monthly_total_usd, 2),
    sys[s].gain_over_vector === undefined ? "-" : (sys[s].gain_over_vector * 100).toFixed(1),
    sys[s].usd_per_point_gained === null || sys[s].usd_per_point_gained === undefined
      ? "-" : "$" + num(sys[s].usd_per_point_gained, 2),
  ]);
  $("#econCard").hidden = false;
  $("#econCard").innerHTML = `<h2>What each option costs</h2>
    <p class="hint">At ${num(a.economics.assumptions.monthly_queries)} queries a month.
      ${esc(a.economics.assumptions.note)}</p>
    ${tableFrom(["System", "Answerable", "Graph build", "Queries / mo", "Total / mo", "Gain (pts)", "$ per point"], rows, LABEL[rec])}`;

  $("#breakdownCard").hidden = false;
  $("#breakdownCard").innerHTML = `<h2>Why, question type by question type</h2>
    <p class="hint">The rule is a small decision tree. This is the branch each of your question types
      takes, and how much of your traffic it speaks for.</p>
    ${tableFrom(["Question type", "Weight", "Hops", "Pick", "Confidence", "Because"],
      a.per_question_type.map((r) => [
        QTYPE_LABEL[r.qtype] || r.qtype, pct(r.weight), r.required_hops,
        LABEL[r.recommended] || r.recommended, pct(r.confidence), r.path.join("  and  "),
      ]))}`;
}
$("#adviseBtn").addEventListener("click", requestAdvice);

/* ════════════════════════════ EVIDENCE ════════════════════════════ */
let lastEvidence = null;

async function loadEvidence() {
  if (lastEvidence) return;
  try {
    lastEvidence = await api("/api/results");
    renderEvidence(lastEvidence);
  } catch (err) {
    $("#evBody").innerHTML = `<div class="card"><div class="note warn">${esc(err.message)}</div></div>`;
  }
}

function renderEvidence(d) {
  const summaryRows = SYSTEMS.filter((s) => d.summary[s]).map((s) => [
    LABEL[s], pct(d.summary[s].answerable), pct(d.summary[s].fact_recall),
    pct(d.summary[s].chunk_sufficiency), num(d.summary[s].context_tokens),
    num(d.summary[s].latency_ms, 2),
  ]);
  const pol = d.policies || {};
  const polRows = Object.keys(pol).map((k) => [
    k.replace(/_/g, " "), pct(pol[k].answerability), pct(pol[k].share_needing_graph),
    (pol[k].answerability_vs_always_graph * 100).toFixed(2),
    pct(pol[k].graph_builds_avoided),
  ]);

  $("#evBody").innerHTML = `
    <div class="card">
      <h2>What the sweep found</h2>
      <p class="hint">${num(d.n_rows)} measurements across ${num(d.n_conditions)} conditions. Every
        system saw the same questions under the same ${term("budget", "token budget")}.</p>
      ${tableFrom(["System", term("answerability", "Answerable"), "Fact recall", "Gold passages found", "Context tokens", "Latency (ms)"], summaryRows)}
      <p class="hint" style="margin-top:10px">“Gold passages found” is lower than “fact recall” for the
        hybrid because it supplies some facts directly from the graph without retrieving the passage
        that states them — which is exactly why this benchmark scores facts rather than passages.</p>
    </div>

    <div class="card" style="margin-top:18px">
      <h2>By question type</h2>
      <p class="hint">Hover any bar for the exact value. The table repeats the same numbers for reading
        and for screen readers.</p>
      ${legend()}
      ${barChart(d.by_qtype.index, d.by_qtype.series)}
      ${tableFrom(["Question type", ...SYSTEMS.map((s) => LABEL[s])],
        d.by_qtype.index.map((label, i) => [QTYPE_LABEL[label] || label.replace(/_/g, " "),
          ...SYSTEMS.map((s) => pct(d.by_qtype.series[s]?.[i]))]))}
    </div>

    <div class="card" style="margin-top:18px">
      <h2>What makes a graph stop helping</h2>
      <div class="grid" style="grid-template-columns:1fr 1fr">
        <div>${lineChart(d.by_precision.index, d.by_precision.series, "graph precision")}</div>
        <div>${lineChart(d.by_dispersion.index, d.by_dispersion.series, "evidence dispersion")}</div>
      </div>
      <p class="hint">Left: as extraction quality falls, so does the graph's advantage — which is why a
        comparison run on a hand-curated graph tells you very little. Right: when the evidence for one
        answer already sits in a single passage, plain retrieval catches up.</p>
    </div>

    ${polRows.length ? `<div class="card" style="margin-top:18px">
      <h2>Does following the rule actually pay?</h2>
      <p class="hint">Scored with whole graph-quality regimes held out, so no cell is judged by a tree
        that saw its own regime. “Oracle” picks the best system for every cell and cannot be reached.</p>
      ${tableFrom(["Policy", "Answerable", "Needs a graph", "vs always-graph (pts)", "Graph builds avoided"], polRows, "rule")}
    </div>` : ""}

    <div class="card" style="margin-top:18px">
      <h2>The fitted rule</h2>
      <p class="hint">Read it as a flowchart: each line tests one property of your deployment.</p>
      <pre class="rules">${esc(d.rules_text || "run `graphdecide fit` to produce the rule")}</pre>
    </div>`;
}

/* ═══════════════════════════ YOUR DATA ════════════════════════════ */
const SAMPLE_PASSAGES = `Ada Lovelace worked with Charles Babbage on the Analytical Engine in London.
The Analytical Engine was designed in 1837 and was never completed.
Grace Hopper developed the COBOL language while at Remington Rand.
Remington Rand was based in New York and later merged with Sperry.
Alan Turing worked at Bletchley Park on the Bombe machine.
The Bombe was used to break the Enigma cipher during the war.`;
const SAMPLE_QUESTIONS = `Who worked with Charles Babbage? :: Ada Lovelace
Where was Remington Rand based? :: New York
Which machine did Alan Turing work on? :: Bombe
Which company did Grace Hopper work for? :: Remington Rand`;

$("#udSample").addEventListener("click", () => {
  $("#udPassages").value = SAMPLE_PASSAGES;
  $("#udQuestions").value = SAMPLE_QUESTIONS;
});

function parseQuestions(raw) {
  const out = [];
  raw.split("\n").map((l) => l.trim()).filter(Boolean).forEach((line) => {
    if (line.startsWith("{")) {
      try { out.push(JSON.parse(line)); return; } catch { /* fall through to :: form */ }
    }
    const parts = line.split("::");
    if (parts.length >= 2) {
      out.push({ question: parts[0].trim(), answers: parts.slice(1).join("::").split("|").map((a) => a.trim()) });
    }
  });
  return out;
}

async function runUserData() {
  const passages = $("#udPassages").value.split(/\n\s*\n|\n/).map((p) => p.trim()).filter(Boolean);
  const questions = parseQuestions($("#udQuestions").value);
  if (!passages.length || !questions.length) {
    $("#udResults").innerHTML = `<div class="note warn">Add passages and at least one
      <code>question :: answer</code> line.</div>`;
    return;
  }
  const btn = $("#udRun");
  btn.disabled = true; btn.textContent = "Scoring…";
  try {
    const d = await api("/api/upload", { passages, questions });
    renderUserData(d);
    History.add({
      kind: "your data",
      label: `${num(d.n_passages)} passages, ${num(d.n_questions)} questions`,
      meta: [{ text: LABEL[d.recommended] || d.recommended, color: colorOf(d.recommended) }],
      payload: { data: d, passages: $("#udPassages").value, questions: $("#udQuestions").value },
    });
  } catch (err) {
    $("#udResults").innerHTML = `<div class="note warn">${esc(err.message)}</div>`;
  } finally { btn.disabled = false; btn.textContent = "Score my data"; }
}

History.restorers["your data"] = (entry) => {
  showPanel("yourdata");
  $("#udPassages").value = entry.payload.passages;
  $("#udQuestions").value = entry.payload.questions;
  renderUserData(entry.payload.data, true);
};

function renderUserData(d, fromHistory = false) {
  const rows = SYSTEMS.map((s) => [
    LABEL[s], pct(d.means[s]), num(d.context_tokens[s]), num(d.latency_ms[s], 2),
  ]);
  $("#udResults").innerHTML = `
    ${fromHistory ? `<div class="note">Showing a saved run. Press <b>Score my data</b> to repeat it.</div>` : ""}
    <h2>Your data</h2>
    <p class="hint">${num(d.n_passages)} passages · ${num(d.n_questions)} questions ·
      co-occurrence graph with ${num(d.graph.entities)} entities and ${num(d.graph.edges)} edges</p>
    <div class="verdict" style="margin:12px 0">
      <span class="pill sw-${esc(d.recommended)}">${esc(LABEL[d.recommended] || d.recommended)}</span>
      <span class="why">Cheapest option that is not measurably worse than the best on your
        questions${d.ties.length > 1 ? ` (tied with ${esc(d.ties.filter((t) => t !== d.recommended).map((t) => LABEL[t]).join(", "))})` : ""}.</span>
    </div>
    ${legend()}
    <div class="bars">${SYSTEMS.map((s) => `<div class="brow"><span>${esc(LABEL[s])}</span>
      <span class="track"><span class="fill" style="width:${(d.means[s] * 100).toFixed(1)}%;background:${colorOf(s)}"></span></span>
      <span class="n">${pct(d.means[s])}</span></div>`).join("")}</div>
    <h3>Detail</h3>
    ${tableFrom(["System", "Answer found in context", "Context tokens", "Latency (ms)"], rows, LABEL[d.recommended])}
    <h3>Read this with care</h3>
    <ul class="caveats">${d.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>`;
}
$("#udRun").addEventListener("click", runUserData);

/* ═════════════════════════════ start ══════════════════════════════ */
buildMix();
syncAdvisor();
applyPreset(PRESETS["Analyst research"]);
$$(".preset")[1]?.setAttribute("aria-pressed", "true");
History.render();
loadStory();

/* ═════════════════════ standalone (no-server) mode ════════════════════
   Everything below runs only in the exported single-file page. It answers
   the same endpoints from an inlined blob, and reimplements the advisor's
   arithmetic — a tree walk, a nearest-neighbour lookup and a cost model —
   so a reader with no Python still gets a real recommendation rather than a
   screenshot of one. */

const QTYPE_HOPS = {
  single_hop: 1, two_hop: 2, three_hop: 3, set_list: 1,
  aggregation_count: 1, comparison: 2, negation: 1,
};
const FEATURE_SCALES = {
  dispersion: 1, log_corpus_size: 1.5, graph_precision: 1, graph_recall: 1, max_hops: 2,
};

function qtypeFeatures(q) {
  return {
    required_hops: QTYPE_HOPS[q] || 1,
    is_aggregation: q === "aggregation_count" ? 1 : 0,
    is_set: q === "set_list" ? 1 : 0,
    is_negation: q === "negation" ? 1 : 0,
    is_comparison: q === "comparison" ? 1 : 0,
  };
}

function predictRule(tree, feats) {
  let node = tree;
  const path = [];
  while (!node.leaf) {
    const value = Number(feats[node.feature] || 0);
    if (value <= node.threshold) { path.push(`${node.feature} <= ${node.threshold}`); node = node.left; }
    else { path.push(`${node.feature} > ${node.threshold}`); node = node.right; }
  }
  return { prediction: node.prediction, confidence: node.confidence, support: node.support, path };
}

function nearestCells(evidence, qtype, feats, k = 5) {
  const rows = evidence.filter((r) => r.qtype === qtype);
  if (!rows.length) return [];
  return rows
    .map((r) => {
      let d = 0;
      for (const [key, scale] of Object.entries(FEATURE_SCALES)) {
        const a = Number(feats[key] || 0), b = Number(r[key] || 0);
        d += ((a - b) / scale) ** 2;
      }
      return { d, r };
    })
    .sort((x, y) => x.d - y.d)
    .slice(0, k)
    .map((x) => x.r);
}

function expectedFrom(rows) {
  const out = {};
  SYSTEMS.forEach((s) => {
    const scores = rows.map((r) => r[`score_${s}`]).filter((v) => typeof v === "number" && !Number.isNaN(v));
    const toks = rows.map((r) => r[`tokens_${s}`]).filter((v) => typeof v === "number" && !Number.isNaN(v));
    if (scores.length) {
      out[s] = {
        answerable: scores.reduce((a, b) => a + b, 0) / scores.length,
        context_tokens: toks.length ? toks.reduce((a, b) => a + b, 0) / toks.length : 0,
      };
    }
  });
  return out;
}

function computeAdvice(req, rule) {
  const mixRaw = req.question_mix || {};
  const total = Object.values(mixRaw).reduce((a, b) => a + Math.max(0, b), 0);
  if (total <= 0) throw new Error("question_mix must contain at least one positive weight");
  const mix = {};
  Object.entries(mixRaw).forEach(([k, v]) => { if (v > 0) mix[k] = v / total; });

  const base = {
    dispersion: req.dispersion,
    log_corpus_size: Math.log10(Math.max(10, req.corpus_size)),
    graph_precision: req.graph_precision,
    graph_recall: req.graph_recall,
    max_hops: req.max_hops,
  };

  const votes = {}, perType = [];
  const blended = {}, blendedTok = {}, covered = {};
  SYSTEMS.forEach((s) => { blended[s] = 0; blendedTok[s] = 0; covered[s] = 0; });

  Object.keys(mix).sort().forEach((qtype) => {
    const weight = mix[qtype];
    const feats = { ...base, ...qtypeFeatures(qtype) };
    const vector = {};
    rule.features.forEach((f) => { vector[f] = feats[f] || 0; });
    const decision = predictRule(rule.tree, vector);
    const neighbours = nearestCells(rule.evidence, qtype, feats);
    const expected = expectedFrom(neighbours);

    votes[decision.prediction] = (votes[decision.prediction] || 0) + weight;
    Object.entries(expected).forEach(([s, stats]) => {
      blended[s] += weight * stats.answerable;
      blendedTok[s] += weight * stats.context_tokens;
      covered[s] += weight;
    });
    perType.push({
      qtype, weight: +weight.toFixed(4), required_hops: QTYPE_HOPS[qtype] || 1,
      recommended: decision.prediction, confidence: decision.confidence,
      path: decision.path,
      expected: Object.fromEntries(Object.entries(expected).map(([s, v]) =>
        [s, { answerable: +v.answerable.toFixed(4), context_tokens: +v.context_tokens.toFixed(1) }])),
      n_evidence_rows: neighbours.length,
    });
  });

  const expectedOverall = {}, expectedTokens = {};
  SYSTEMS.forEach((s) => {
    if (covered[s] > 0) {
      expectedOverall[s] = +(blended[s] / covered[s]).toFixed(4);
      expectedTokens[s] = +(blendedTok[s] / covered[s]).toFixed(1);
    }
  });

  const costOrder = ["bm25", "vector", "graph", "hybrid"];
  const recommended = Object.keys(votes).sort((a, b) =>
    votes[b] - votes[a] || costOrder.indexOf(a) - costOrder.indexOf(b))[0];

  const perToken = req.usd_per_1k_context_tokens, queries = req.monthly_queries;
  const buildUsd = (req.corpus_size * 420 / 1000) * perToken;
  const systems = {};
  Object.keys(expectedOverall).forEach((s) => {
    const needsGraph = s === "graph" || s === "hybrid";
    const monthly = (expectedTokens[s] / 1000) * perToken * queries;
    systems[s] = {
      graph_build_usd: needsGraph ? +buildUsd.toFixed(2) : 0,
      monthly_query_usd: +monthly.toFixed(2),
      monthly_total_usd: +(monthly + (needsGraph ? buildUsd : 0)).toFixed(2),
      expected_answerable: expectedOverall[s],
    };
  });
  const baseline = systems.vector || systems[Object.keys(systems)[0]];
  Object.values(systems).forEach((row) => {
    row.gain_over_vector = +(row.expected_answerable - baseline.expected_answerable).toFixed(4);
    const extra = row.monthly_total_usd - baseline.monthly_total_usd;
    row.extra_monthly_usd = +extra.toFixed(2);
    row.usd_per_point_gained = row.gain_over_vector > 0.0001 && extra > 0
      ? +(extra / (row.gain_over_vector * 100)).toFixed(2) : null;
  });

  const caveats = [];
  const deepest = Math.max(...Object.keys(mix).map((q) => QTYPE_HOPS[q] || 1));
  if (deepest > req.max_hops) {
    caveats.push(`Some of your questions need ${deepest} hops but traversal is capped at `
      + `${req.max_hops}. A graph cannot answer them at this depth.`);
  }
  if (req.graph_precision >= 0.99) {
    caveats.push("A graph precision of 1.0 is an upper bound, not something an extraction "
      + "pipeline reaches. Re-run with the precision you actually measure.");
  }
  if (req.graph_precision < 0.7) {
    caveats.push("Below roughly 0.7 precision the graph tends to mislead rather than help; "
      + "fixing extraction matters more than choosing a retriever.");
  }

  return {
    recommended,
    recommended_label: LABEL[recommended] || recommended,
    vote_share: votes,
    expected_answerable: expectedOverall,
    expected_context_tokens: expectedTokens,
    economics: {
      assumptions: {
        monthly_queries: queries,
        usd_per_1k_context_tokens: perToken,
        note: "The graph build cost is charged once per month, assuming a monthly "
            + "re-extraction of the whole corpus. Incremental updates cost less.",
      },
      systems,
    },
    per_question_type: perType,
    inputs: req,
    caveats,
  };
}

function offlineApi(path, body) {
  const D = window.__GD__;
  if (path === "/api/results") return D.results;
  if (path.startsWith("/api/questions")) {
    const q = new URLSearchParams(path.split("?")[1] || "");
    const dispersion = q.get("dispersion") || "scattered";
    const key = `${dispersion}|${q.get("graph") || "extracted"}`;
    const found = D.scenarios[key];
    if (!found) throw new Error(`This offline page has no pre-built scenario for "${key}".`);
    // Offer only questions that were pre-run, so every option in the list works.
    const playable = new Set();
    Object.entries(D.runs).forEach(([k, v]) => {
      if (k.split("|")[0] === dispersion) Object.keys(v).forEach((id) => playable.add(id));
    });
    return { ...found, questions: found.questions.filter((x) => playable.has(x.id)) };
  }
  if (path === "/api/playground") {
    const key = `${body.dispersion}|${body.graph}|${body.max_hops}`;
    const run = (D.runs[key] || {})[body.question_id];
    if (!run) {
      throw new Error("This offline page stores a selection of pre-run questions. Pick another "
        + "question from the list, or run the full app with Start.command to try any question "
        + "against any scenario.");
    }
    return run;
  }
  if (path === "/api/advise") return computeAdvice(body, D.rule);
  if (path === "/api/upload") {
    throw new Error("Scoring your own corpus needs the retrieval engine, which this single file "
      + "does not carry. Run the full app with Start.command to use this tab.");
  }
  throw new Error(`unknown endpoint ${path}`);
}

function initOffline() {
  const D = window.__GD__;
  // Offer only the scenarios that were actually pre-computed.
  const combos = Object.keys(D.runs).map((k) => k.split("|"));
  const allow = (sel, idx) => {
    const ok = new Set(combos.map((c) => c[idx]));
    [...$(sel).options].forEach((o) => { if (!ok.has(o.value)) o.remove(); });
  };
  allow("#pgDispersion", 0);
  allow("#pgGraph", 1);
  allow("#pgHops", 2);

  const tab = $('[data-panel="yourdata"]');
  if (tab) { tab.disabled = true; tab.title = "Needs the full app"; tab.style.opacity = ".45"; }

  const banner = document.createElement("div");
  banner.className = "note";
  banner.style.margin = "0 22px";
  banner.innerHTML = `<b>Standalone copy.</b> This single file carries the full benchmark results,
    the decision rule and a selection of pre-run questions, so the tour, the charts and the advisor
    all work with no installation. Running new questions or scoring your own corpus needs the full
    app — open <span class="kbd">Start.command</span> for that.
    ${D.generated ? `Built from run “${esc(D.run)}” on ${esc(D.generated)}.` : ""}`;
  document.querySelector("main").prepend(banner);
}

if (OFFLINE) initOffline();
