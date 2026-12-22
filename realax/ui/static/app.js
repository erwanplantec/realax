// realax experiment browser (data from realax/ui/server.py).
"use strict";
const $ = (id) => document.getElementById(id);
const ui = { crumbs: $("crumbs"), bfilter: $("bfilter"), bsort: $("bsort"), blist: $("blist"), bpreview: $("bpreview") };
const st = {
  path: "", view: null, nav: 0,                // nav: number of the last navigation (late answers are dropped)
  cmp: null, cmpPath: null, cmpHl: null, cmpHidden: new Set(), timer: null,
  cmpKey: localStorage.getItem("realax.cmpKey") || "", smooth: localStorage.getItem("realax.smooth") || "0",
  logy: localStorage.getItem("realax.logy") === "1",   // log scales of the curves
  logx: localStorage.getItem("realax.logx") === "1",
  note: null, editing: false, dirty: false,    // note of the current view, editor state
  gal: { metric: localStorage.getItem("realax.galMetric") || "", image: localStorage.getItem("realax.galImage") || "",
         sort: localStorage.getItem("realax.galSort") || "name", per: Number(localStorage.getItem("realax.galPer")) || 20,
         page: 0, path: null, data: null, nav: 0 },
};

const esc = (x) => String(x ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fileUrl = (rel) => "/files/" + rel.split("/").map(encodeURIComponent).join("/");
const parentOf = (p) => p.split("/").slice(0, -1).join("/");
const num = (v) => (v == null ? "–" : v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e6) ? v.toExponential(2) : String(+v.toPrecision(4)));
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const shq = (s) => (/^[\w./=,:@%+-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`);
const MARK = { done: "✓", running: "…", failed: "✗", started: "…" };

// --- theme (light / dark): CSS variables; canvases and plot images follow ----------------------
const theme = () => document.documentElement.dataset.theme || "dark";
function setTheme(t) {
  document.documentElement.dataset.theme = t; localStorage.setItem("realax.theme", t);
  for (const b of document.querySelectorAll(".themebtn")) b.textContent = t === "light" ? "☾" : "☀";
  for (const img of document.querySelectorAll('img[src*="/api/plot.svg"]')) img.src = themedPlot(img.getAttribute("src"));
  draw(); if (typeof drawEdges === "function" && bd.data) drawEdges();
}
function themedPlot(src) {   // /api/plot.svg url in the current theme
  const [path, query = ""] = src.split("?"), q = new URLSearchParams(query);
  q.set("theme", theme()); return `${path}?${q}`;
}
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
document.addEventListener("click", (e) => { if (e.target.closest(".themebtn")) setTheme(theme() === "light" ? "dark" : "light"); });
window.addEventListener("DOMContentLoaded", () => setTheme(theme()));

async function api(name, params, init) {
  const res = await fetch(`/api/${name}?${new URLSearchParams(params)}`, init);
  const j = await res.json();
  if (!res.ok) throw Object.assign(new Error(j.error || res.statusText), { status: res.status });
  return j;
}

// --- navigation --------------------------------------------------------------
// The URL hash is the current path: reload, back / forward and bookmarks work.
const readHash = () => { try { return decodeURIComponent(location.hash.slice(1)); } catch { return ""; } };
function leaveNote() {   // unsaved note: ask before leaving it
  return !st.dirty || confirm("The note has unsaved changes. Discard them?");
}
function browseTo(path) {
  if (path === readHash()) return show(path);
  if (!leaveNote()) return;
  st.dirty = false; location.hash = encodeURIComponent(path);
}
window.addEventListener("hashchange", () => {
  const h = readHash();
  if (st.dirty && h !== st.path && !leaveNote()) { history.replaceState(null, "", "#" + encodeURIComponent(st.path)); return; }
  if (boardDirty() && h !== BOARD && !confirm("The note has unsaved changes. Discard them?")) { history.replaceState(null, "", "#" + BOARD); return; }
  st.dirty = false; route();
});
function route() {   // "#~board": the notes board (board.js); "#~plot?...": the plot tool (plot.js); else a folder / run
  const h = readHash();
  if (h === BOARD) { closePlot(); return openBoard(); }
  if (bd.editing) closeEditor(true);
  if (h === PLOT || h.startsWith(`${PLOT}?`)) { closeBoard(); return openPlot(); }
  closePlot(); closeBoard(); show(h);
}
function plotHere() {   // the plot tool, with the folder shown and its metric
  openPlotTool(st.path ? { src: [st.path], key: st.cmp?.key || "" } : {});
}
window.addEventListener("beforeunload", (e) => { if (st.dirty || boardDirty()) { e.preventDefault(); e.returnValue = ""; } });

async function show(path, refresh = false) {
  const id = ++st.nav;
  clearTimeout(st.timer);
  let view;
  try { view = await api("browse", { path, refresh }); }
  catch (e) {
    if (id !== st.nav) return;
    ui.bpreview.innerHTML = `<p class="muted">${esc(e.message)} · <a href="#">back to the project</a></p>`;
    return;
  }
  if (id !== st.nav) return;
  const same = st.view && st.path === path, draft = same && st.editing ? $("notetext")?.value : null;
  Object.assign(st, { view, path, note: same && st.editing ? st.note : view.note, editing: same && st.editing, draft });
  $("project").textContent = view.project;
  document.title = `${path || view.project} · realax`;
  renderCrumbs(); renderSort(); renderList(); renderPreview();
  if (!same) ui.bpreview.scrollTop = 0;
}

function renderCrumbs() {
  const parts = st.path ? st.path.split("/") : [];
  ui.crumbs.innerHTML = [`<a data-p="">data</a>`].concat(
    parts.map((p, i) => `<a data-p="${esc(parts.slice(0, i + 1).join("/"))}">${esc(p)}</a>`)).join("<span>/</span>");
}
ui.crumbs.addEventListener("click", (e) => { const a = e.target.closest("a"); if (a) browseTo(a.dataset.p); });

// --- list --------------------------------------------------------------------
function renderSort() {
  const keys = st.view.headline, cur = ui.bsort.value;
  ui.bsort.innerHTML = `<option value="">name</option><option value="step">steps</option><option value="failed">failed first</option>` +
    keys.map((k) => `<option value="${esc(k)}">${esc(k)} ↓</option>`).join("");
  ui.bsort.value = [...ui.bsort.options].some((o) => o.value === cur) ? cur : "";
}
function entries() {   // filtered and sorted (the server sorts by name)
  const q = ui.bfilter.value.toLowerCase().split(/\s+/).filter(Boolean), by = ui.bsort.value;
  const out = st.view.entries.filter((e) => q.every((w) => e.name.toLowerCase().includes(w) || (e.note_status || "").toLowerCase().includes(w)));
  const val = (e) => (by === "step" ? e.step_max : by === "failed" ? e.n_failed : e.last[by]) ?? -Infinity;
  return by ? out.sort((a, b) => (val(a) === val(b) ? 0 : val(b) - val(a))) : out;
}
const ICON = { folder: "▸", experiment: "◆", combo: "▹", run: "●" };
function progress(e) {
  if (e.kind === "run") {
    const r = e.run;
    return `<span class="st-${r.state}">${r.state === "done" ? "✓" : r.state === "failed" ? "✗ failed" : `${r.step}/${r.train_steps ?? "?"}`}</span>`;
  }
  if (!e.n_runs) return e.kind === "experiment" ? "not started" : "";
  return (e.n_failed ? `<span class="st-failed">${e.n_failed} ✗</span> · ` : "") + `${e.n_done}/${e.n_runs} done`;
}
function renderList() {
  const listing = st.view.listing;
  const up = st.path ? `<li class="up" data-p="${esc(st.view.kind === "run" ? parentOf(listing) : parentOf(st.path))}"><span class="ic">↰</span><span class="nm">..</span><span></span></li>` : "";
  ui.blist.innerHTML = up + entries().map((e) =>
    `<li class="${e.path === st.path ? "sel" : ""} ${e.kind === "experiment" && !e.n_runs ? "planned" : ""}" data-p="${esc(e.path)}" title="${esc(e.path)}${e.note_status ? ` · ${esc(e.note_status)}` : ""}">` +
    `<span class="ic">${ICON[e.kind]}</span><span class="nm">${esc(e.name)}${e.has_note ? ' <span class="muted" title="has a note">✎</span>' : ""}</span>` +
    `<span class="meta">${progress(e)}</span></li>`).join("") || `<li class="muted"><span></span><span class="nm">no experiment yet</span><span></span></li>`;
  ui.blist.querySelector("li.sel")?.scrollIntoView({ block: "nearest" });
}
ui.blist.addEventListener("click", (e) => { const li = e.target.closest("li[data-p]"); if (li) browseTo(li.dataset.p); });
let filterTimer = null;
for (const el of [ui.bfilter, ui.bsort]) el.addEventListener("input", () => {
  if (!st.view) return;
  renderList(); const t = $("btable"); if (t) t.innerHTML = entryTable();
  if (el === ui.bfilter && $("gallery")) { clearTimeout(filterTimer); filterTimer = setTimeout(() => { st.gal.page = 0; loadGallery(st.view.path); }, 250); }
});

// --- preview -----------------------------------------------------------------
function renderPreview() {
  const v = st.view;
  ui.bpreview.innerHTML = v.kind === "run" ? runPreview(v) : v.kind === "folder" ? folderPreview(v) : experimentPreview(v);
  renderNote();
  st.cmp = null;
  if (v.path && (v.kind !== "experiment" || v.experiment.seeds.length)) loadCurves(v.path);
  if ($("gallery")) loadGallery(v.path);
}

// --- run cards ---------------------------------------------------------------
// The runs under the folder, a page at a time (paged by the server): label (combo / seed),
// status, last value of the chosen metric, and the chosen image of the run folder. The choices
// are kept (localStorage); the text filter of the list also filters the cards.
async function loadGallery(path) {
  const g = st.gal, id = ++g.nav;
  if (g.path !== path) { g.page = 0; g.path = path; }
  let d;
  try {
    d = await api("gallery", { path, metric: g.metric, image: g.image, sort: g.sort, q: ui.bfilter.value, page: g.page, per_page: g.per });
  } catch (e) { if (id === g.nav && $("gallery")) $("gallery").innerHTML = `<p class="muted">${esc(e.message)}</p>`; return; }
  if (id !== g.nav || st.view?.path !== path || !$("gallery")) return;
  g.data = d; g.page = d.page;
  renderGallery();
}
function pager(d) {
  if (d.pages < 2) return "";
  return `<span class="pager"><button data-page="${d.page - 1}" ${d.page ? "" : "disabled"} title="Previous page ([)">‹</button>` +
    `<span class="mono">${d.page + 1} / ${d.pages}</span><button data-page="${d.page + 1}" ${d.page + 1 < d.pages ? "" : "disabled"} title="Next page (])">›</button></span>`;
}
function renderGallery() {
  const d = st.gal.data, box = $("gallery"); if (!d || !box) return;
  const first = d.page * d.per_page;
  $("galtitle").textContent = `Runs · ${d.total}${ui.bfilter.value.trim() ? " matching the filter" : ""}`;
  const opt = (v, l, cur) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`;
  const bar = `<div class="galbar">` +
    `<label>metric <select id="galmetric">${d.metrics.map((k) => opt(k, k, d.metric)).join("") || opt("", "none", "")}</select></label>` +
    `<label>sort <select id="galsort">${[["name", "name"], ["desc", "metric ↓"], ["asc", "metric ↑"]].map(([v, l]) => opt(v, l, d.sort)).join("")}</select></label>` +
    `<label>image <select id="galimage">${d.images.map((x) => opt(x.name, `${x.name}${x.n < d.total ? ` (${x.n})` : ""}`, d.image)).join("") || opt("", "none", "")}</select></label>` +
    `<label>per page <select id="galper">${[20, 50, 100].map((n) => opt(String(n), String(n), String(d.per_page))).join("")}</select></label>` +
    `<span class="galinfo muted small">${d.total ? `${first + 1}–${first + d.cards.length} of ${d.total}` : ""}</span>${pager(d)}</div>`;
  const card = (c) => {
    const prog = c.state === "done" ? "✓" : c.state === "failed" ? "✗ failed" : `${c.step}/${c.train_steps ?? "?"}`;
    const label = c.label.map(esc).join(` <span class="muted">/</span> `);
    return `<div class="card st-border-${c.state}" data-p="${esc(c.path)}" title="${esc(c.path)}">` +
      (c.image ? `<img loading="lazy" src="${fileUrl(c.image)}" alt="">` : `<div class="noimg">${d.image ? "no " + esc(d.image) : "no image"}</div>`) +
      `<div class="lbl"><div class="nm">${label}</div><div class="mono"><span class="st-${c.state}">${prog}</span>` +
      `<span title="${esc(d.metric)}">${d.metric ? `${esc(d.metric)} <b>${num(c.value)}</b>` : ""}</span></div></div></div>`;
  };
  box.innerHTML = bar + (d.cards.length ? `<div class="gallery">${d.cards.map(card).join("")}</div>` : `<p class="muted">No run here${ui.bfilter.value.trim() ? " matches the filter" : ""}.</p>`) +
    (d.pages > 1 ? `<div class="galfoot">${pager(d)}</div>` : "");
}
function setGallery(key, value, store) {
  const g = st.gal; g[key] = value; if (store) localStorage.setItem(store, String(value));
  if (key !== "page") g.page = 0;
  loadGallery(st.view.path);
}
const curveBlock = () => `<h3>Metrics</h3><div class="curvebox"><div class="cmpbar"><span id="cmpctl" class="cmpbar" style="margin:0"></span><span id="cmpinfo" class="muted small">loading metrics…</span></div>` +
  `<div class="chart"><canvas id="cmpchart"></canvas><div id="cmptip" class="tip hidden"></div></div><div id="cmplegend" class="legend2"></div></div>`;
const galleryBlock = () => `<h3 id="galtitle">Runs</h3><div id="gallery" class="galbox"><p class="muted small">loading runs…</p></div>`;
const noteBlock = (title = "Note") => `<h3>${title}</h3><div id="note" class="notebox"></div>`;

function entryTable() {
  const v = st.view, rows = entries(), cols = v.headline.filter((k) => v.entries.some((e) => e.last[k] != null));
  const notes = v.entries.some((e) => e.note_status), groups = v.entries.some((e) => e.kind !== "run");
  return `<table><tr><th>name</th>${notes ? "<th>status (note)</th>" : ""}<th>runs</th><th>steps</th>` + cols.map((k) => `<th>${esc(k)}</th>`).join("") + `</tr>` +
    rows.map((e) => `<tr class="link" data-p="${esc(e.path)}"><td>${ICON[e.kind]} ${esc(e.name)}</td>${notes ? `<td>${esc(e.note_status ?? "–")}</td>` : ""}` +
      `<td class="num">${groups ? (e.n_runs ? `${e.n_done}/${e.n_runs} done${e.n_failed ? ` · <span class="st-failed">${e.n_failed} failed</span>` : ""}` : "–") : `<span class="st-${e.run.state}">${esc(e.run.state)}</span>`}</td>` +
      `<td class="num">${!e.n_runs ? "–" : e.step_min === e.step_max ? e.step_max : `${e.step_min}–${e.step_max}`}${e.n_runs ? ` / ${e.train_steps}` : ""}</td>` +
      cols.map((k) => `<td class="num">${num(e.last[k])}</td>`).join("") + `</tr>`).join("") + `</table>` +
    (rows.length ? "" : `<p class="muted">Nothing here.</p>`);
}
function folderPreview(v) {
  const n = v.entries.reduce((a, e) => a + e.n_runs, 0), done = v.entries.reduce((a, e) => a + e.n_done, 0);
  const failed = v.entries.reduce((a, e) => a + e.n_failed, 0);
  return `<h2>${esc(v.path || v.project)}</h2><div class="sub">${plural(n, "run")} · ${done} done${failed ? ` · <span class="st-failed">${failed} failed</span>` : ""}</div>` +
    (v.path ? curveBlock() + galleryBlock() : "") + `<h3>${v.entries.some((e) => e.kind === "experiment") ? "Experiments" : "Folders"} · last logged values (mean over runs)</h3>` +
    `<div id="btable" class="tablebox">${entryTable()}</div>`;
}

function experimentPreview(v) {
  const x = v.experiment, combo = v.kind === "combo";
  const rows = combo ? x.rows.filter((r) => r.name === v.path.slice(x.name.length + 1)) : x.rows;
  const all = rows.flatMap((r) => Object.values(r.cells)), count = (s) => all.filter((c) => c.state === s).length;
  const params = combo && rows[0] ? Object.entries(rows[0].params).map(([k, p]) => ` · ${esc(k)} = ${esc(fmtParam(p))}`).join("") : "";
  return `<h2>${esc(v.path)}</h2><div class="sub">${combo ? `combo ${rows[0]?.index ?? "?"} of ${esc(x.name)}` : "experiment"}${params} · ` +
    `${plural(all.length, "run")}${all.length ? ` · ${count("done")} done` : ""}${count("running") + count("started") ? ` · ${count("running") + count("started")} running` : ""}` +
    `${count("failed") ? ` · <span class="st-failed">${count("failed")} failed</span>` : ""}${x.config_path ? ` · <code>${esc(x.config_path)}</code>` : " · config not found"}</div>` +
    noteBlock(combo ? `Note of ${esc(x.name)}` : "Note") + (all.length ? curveBlock() + galleryBlock() : "") +
    `<h3>Runs · combo × seed</h3>` + gridTable(x, rows) +
    (x.config ? `<details ${all.length ? "" : "open"}><summary><b>Config</b> · ${esc(x.config_path)}</summary><pre>${esc(x.config)}</pre></details>` : "");
}
const fmtParam = (p) => (typeof p === "object" ? JSON.stringify(p) : String(p));
function gridTable(x, rows) {
  const seeds = x.seeds.length ? x.seeds : [0], n = x.n_combos, cfg = x.config_path;
  const cmd = (args) => cfg ? `realax run ${shq(cfg)} ${args}` : "";
  const cell = (r, s) => {
    const c = r.cells[s], id = r.index == null ? null : s * n + r.index;
    const tip = id == null ? "combo no longer in the sweep" : `task id ${id}\n${cmd(`--task-id ${id}`)}`;
    if (!c) return `<td class="cell none" title="${esc(`not started\n${tip}`)}">${id ?? "–"}</td>`;
    const prog = c.state === "done" ? "✓" : c.state === "failed" ? "✗" : `${c.step}/${c.train_steps ?? "?"}`;
    return `<td class="cell st-${c.state}" data-p="${esc(c.path)}" title="${esc(`${c.state} · step ${c.step}${c.error ? `\n${c.error}` : ""}\n${tip}`)}">${prog}</td>`;
  };
  const sweep = rows.some((r) => r.name);
  const table = `<div class="tablebox"><table class="grid"><tr>${sweep ? "<th>#</th><th>combo</th>" : "<th></th>"}` +
    seeds.map((s) => `<th class="seed">seed ${s}</th>`).join("") + (sweep ? "<th>swept values</th>" : "") + `</tr>` +
    rows.map((r) => `<tr>${sweep ? `<td class="num">${r.index ?? "–"}</td><td class="${r.name ? "link" : ""}" ${r.name ? `data-p="${esc(`${x.name}/${r.name}`)}"` : ""}>${esc(r.name ?? "")}</td>` : "<td></td>"}` +
      seeds.map((s) => cell(r, s)).join("") +
      (sweep ? `<td class="params" title="${esc(Object.entries(r.params).map(([k, p]) => `${k} = ${fmtParam(p)}`).join("\n"))}">${esc(Object.entries(r.params).map(([k, p]) => `${k}=${fmtParam(p)}`).join(" · "))}</td>` : "") +
      `</tr>`).join("") + `</table></div>`;
  const ids = rows.filter((r) => r.index != null).map((r) => r.index);
  const seedSpec = x.seeds.length ? compress(x.seeds) : "0";
  const launch = cfg && ids.length ? `<div class="cmd"><code id="launch">${esc(cmd(`${sweep ? `--combo ${compress(ids)} ` : ""}--seeds ${seedSpec}`))}</code>` +
    `<button data-copy="launch" title="Copy">copy</button></div>` : "";
  return table + launch + `<p class="muted small">Cell: progress of the run (click to open it); hover for its task id and launch command. ` +
    `Task id = seed × ${n || 1} + combo, as in <code>realax utils ids</code>.</p>`;
}
function compress(ids) {   // [0,1,2,5] -> "0-2,5"
  ids = [...new Set(ids)].sort((a, b) => a - b); const out = [];
  for (let i = 0; i < ids.length; i++) { let j = i; while (j + 1 < ids.length && ids[j + 1] === ids[j] + 1) j++; out.push(j > i ? `${ids[i]}-${ids[j]}` : `${ids[i]}`); i = j; }
  return out.join(",");
}

function runPreview(v) {
  const r = v.run, chip = (val, label) => `<div class="chip"><b>${esc(val)}</b><span>${esc(label)}</span></div>`;
  const git = r.git.map((g) => `<tr><td class="num">${esc(g.started_at)}</td><td class="num">${esc((g.commit || "–").slice(0, 8))}</td>` +
    `<td>${esc(g.branch)}</td><td>${g.dirty ? "uncommitted changes" : "clean"}</td>` +
    `<td class="num">${esc(g.realax?.version ?? "–")}${g.realax?.commit ? ` @ ${esc(g.realax.commit.slice(0, 8))}${g.realax.dirty ? " (dirty)" : ""}` : ""}</td></tr>`).join("");
  const params = Object.entries(r.params).map(([k, x]) => ` · ${esc(k)} = ${esc(fmtParam(x))}`).join("");
  const heads = v.headline.filter((k) => k in r.last);
  const finals = Object.entries(r.final || {}).map(([name, f]) => `<tr><td>${esc(name)}</td>` +
    `<td class="st-${f.state === "failed" ? "failed" : "done"}">${esc(f.state ?? "?")}</td><td class="num">${esc(f.step ?? "")}</td>` +
    `<td>${f.error ? `<span class="error">${esc(f.error)}</span>` : Object.entries(f.metrics || {}).map(([k, x]) =>
      `${esc(k)} = ${typeof x === "number" ? num(x) : esc(JSON.stringify(x).slice(0, 80))}`).join(" · ")}</td>` +
    `<td class="num">${esc(f.updated_at ?? "")}</td></tr>`).join("");
  return `<h2>${esc(r.path)}</h2><div class="sub"><span class="st-${r.state}">${MARK[r.state] ?? ""} ${esc(r.state)}</span> · step ${r.step} / ${r.train_steps ?? "?"} · seed ${esc(r.seed ?? "?")}${params}` +
    `${r.updated_at ? ` · updated ${esc(r.updated_at)}` : ""}${r.slurm?.job_id ? ` · slurm job ${esc(r.slurm.array_job_id ?? r.slurm.job_id)}${r.slurm.array_task_id != null ? `_${esc(r.slurm.array_task_id)}` : ""}` : ""}</div>` +
    (r.error ? `<div class="error">${esc(r.error)}</div>` : "") +
    `<div class="chips">` + heads.map((k) => chip(num(r.last[k]), k)).join("") + `</div>` +
    (st.note ? noteBlock(`Note of ${esc(st.note.experiment)}`) : "") + curveBlock() +
    (r.images.length ? `<h3>Figures</h3><div class="media">` + r.images.map((f) =>
      `<figure><img src="${fileUrl(f)}"><figcaption>${esc(f.split("/").pop())}</figcaption></figure>`).join("") + `</div>` : "") +
    (finals ? `<h3>End of training</h3><table><tr><th>script</th><th>state</th><th>step</th><th>metrics</th><th>updated</th></tr>${finals}</table>` : "") +
    `<h3>Checkpoints</h3><p class="${r.checkpoints.length ? "" : "muted"}">${r.checkpoints.length ? r.checkpoints.map((s) => `<code>step-${s}</code>`).join(" ") +
      ` <span class="muted small">· load with <code>realax.experiment.load_run(dir).load_checkpoint(step)</code></span>` : "none yet"}</p>` +
    (git ? `<h3>Code</h3><table><tr><th>started</th><th>commit</th><th>branch</th><th>state</th><th>realax</th></tr>${git}</table>` +
      (r.diffs.length ? `<p class="small">Uncommitted changes: ${r.diffs.map((d) => `<a href="${fileUrl(d)}" target="_blank">${esc(d.split("/").pop())}</a>`).join(" · ")}</p>` : "") : "") +
    `<h3>Config</h3><pre>${esc(r.config)}</pre>`;
}

// --- note ----------------------------------------------------------------------
// The note of the experiment (notes/<xx>/<cfg>.md): rendered, or edited in place (⌘/ctrl-S saves).
const TEMPLATE = (name) => `# ${name}\n\n**Status:** planned\n\n## Question\n\n\n## Setup\n\n\n## Results\n\n\n## Conclusions\n`;
function renderNote(msg = "") {
  const box = $("note"), n = st.note; if (!box || !n) return;
  const bar = (buttons) => `<div class="notebar"><span class="path" title="${esc(n.path)}">${esc(n.path)}${n.exists ? "" : " (none yet)"}</span>` +
    `<span class="msg muted" id="notemsg">${esc(msg)}</span>${buttons}</div>`;
  if (st.editing) {
    const text = $("notetext")?.value ?? st.draft ?? (n.exists ? n.text : TEMPLATE(n.experiment));
    st.draft = null;
    box.innerHTML = bar(`<button id="notelink" title="Insert a link to another note or experiment (drawn on the notes board)">Link…</button>` +
      `<button id="noteimg" title="Insert an image: a run figure, a saved plot or an upload (or paste / drop one)">Image…</button>` +
      `<button id="notecancel" title="Discard (esc)">Cancel</button><button id="notesave" class="primary" title="⌘/ctrl-S">Save</button>`) +
      `<textarea id="notetext" spellcheck="true" placeholder="Markdown. Paste or drop images here."></textarea>`;
    const ta = $("notetext"); ta.value = text; ta.focus();
    ta.addEventListener("input", () => { st.dirty = true; });
    enableImagePaste(ta, dirOf(n.path), $("notemsg"));
    return;
  }
  box.innerHTML = bar(`<button id="noteedit" title="Edit (n)">${n.exists ? "Edit" : "Write a note"}</button>`) +
    (n.exists ? `<div class="notebody md">${markdown(n.text, dirOf(n.path))}</div>` : `<div class="notebody empty">No note for this experiment yet: write down the question, the setup and the results.</div>`);
}
async function saveNote() {
  const text = $("notetext").value, n = st.note;
  try {
    st.note = await api("note", { path: n.experiment }, { method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, modified: n.modified }) });
  } catch (e) {
    $("notemsg").textContent = e.status === 409 ? "changed on disk: copy your text, cancel and reopen" : `not saved: ${e.message}`;
    $("notemsg").className = "msg st-failed";
    return;
  }
  st.editing = false; st.dirty = false;
  renderNote("saved"); refreshEntries();
}
async function refreshEntries() {   // the note status of the listed experiments may have changed
  try { const v = await api("browse", { path: st.path }); if (v.path === st.path) { st.view.entries = v.entries; renderList(); } } catch {}
}
function editNote() { if (!st.note || st.editing) return; st.editing = true; renderNote(); }
function cancelNote() { if (st.dirty && !confirm("Discard the changes to the note?")) return; st.editing = false; st.dirty = false; renderNote(); }

// --- curves ------------------------------------------------------------------
// One series per child (a run, or the mean over the runs of a combo with a min..max band).
// Colours in fixed order (8 hues); series past 8 are neutral. Legend: hover highlights, click hides.
const PAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"], OTHER = "#6f6e66";
const ink = () => ({ grid: cssVar("--line"), text: cssVar("--muted"), bg: cssVar("--bg"), fg: cssVar("--text") });
const colorOf = (i) => PAL[i] ?? OTHER;

async function loadCurves(path) {
  const key = st.cmpKey, current = () => st.view?.path === path && st.cmpKey === key && $("cmpchart");
  clearTimeout(st.timer);
  let d;
  try {
    d = await api("curves", { path, key: key || "_" });
    if (!d.keys.includes(key) && d.keys.length) d = await api("curves", { path, key: st.view.headline.find((k) => d.keys.includes(k)) ?? d.keys[0] });
  } catch (e) { if (current()) $("cmpinfo").textContent = `no metrics: ${e.message}`; return; }
  if (!current()) return;   // navigated away, or another metric picked
  if (st.cmpPath !== path) { st.cmpHidden = new Set(); st.cmpHl = null; st.cmpPath = path; }
  st.cmp = d;
  $("cmptip").classList.add("hidden");
  renderControls(); renderLegend(); draw();
  const v = st.view, unfinished = v.kind === "run" ? v.run.state !== "done" && v.run.state !== "failed"
    : v.entries.some((e) => e.n_running + e.n_started > 0);
  if (unfinished) st.timer = setTimeout(() => { if (!st.editing) show(path); }, 30000);   // the files are growing
}
function renderControls() {
  const d = st.cmp;
  $("cmpctl").innerHTML = `<label>metric <select id="cmpselect" title="Metric to plot">` + d.keys.map((k) => `<option ${k === d.key ? "selected" : ""}>${esc(k)}</option>`).join("") + `</select></label>` +
    `<label>smoothing <select id="cmpsmooth">` + [["0", "none"], ["0.8", "light"], ["0.95", "strong"]].map(([v, l]) => `<option value="${v}" ${st.smooth === v ? "selected" : ""}>${l}</option>`).join("") + `</select></label>` +
    `<label title="Logarithmic x axis (step 0 is not drawn)"><input type="checkbox" id="cmplogx" ${st.logx ? "checked" : ""}> log x</label>` +
    `<label title="Logarithmic y axis (values ≤ 0 are not drawn)"><input type="checkbox" id="cmplog" ${st.logy ? "checked" : ""}> log y</label>`;
  const bands = d.series.some((s) => s.n_runs > 1);
  $("cmpinfo").textContent = d.grid.length ? `up to step ${d.grid.at(-1)}${bands ? " · band: min–max over seeds" : ""}` : "nothing logged yet";
}
function renderLegend() {
  const s = st.cmp.series;
  $("cmplegend").innerHTML = s.length < 2 ? "" : s.map((x, i) => !x.n_runs ? "" : `<span class="li ${st.cmpHidden.has(i) ? "off" : ""}" data-i="${i}">` +
    `<i style="background:${colorOf(i)}"></i>${esc(x.name)}<em>${x.n_runs > 1 ? `n=${x.n_runs} · ` : ""}last ${num(x.last)}</em></span>`).join("");
}
function visible() {   // series to draw, smoothed (exponential moving average)
  const a = Number(st.smooth);
  const ema = (arr) => { let m = null; return !a ? arr : arr.map((v) => (m = v == null ? null : m == null ? v : a * m + (1 - a) * v)); };
  // log scale: drawn in log10 space (values <= 0 dropped); r* keep the values, for the tooltip
  // log x: steps <= 0 dropped
  const grid = st.cmp.grid, tr = (arr) => (st.logy ? arr.map((v) => (v != null && v > 0 ? Math.log10(v) : null)) : arr).map((v, k) => (st.logx && !(grid[k] > 0) ? null : v));
  return st.cmp.series.map((x, i) => ({ ...x, i, color: colorOf(i) })).filter((x) => x.n_runs && !st.cmpHidden.has(x.i))
    .map((x) => { const mean = ema(x.mean), lo = ema(x.lo), hi = ema(x.hi);
      return { ...x, rmean: mean, rlo: lo, rhi: hi, mean: tr(mean), lo: tr(lo), hi: tr(hi) }; });
}
function logTicks(a, b) {   // ticks of a log axis spanning log10 values a..b: [log10 value, value]
  const out = [], mult = b - a < 1.5 ? [1, 2, 5] : b - a < 4 ? [1, 3] : [1];
  for (let e = Math.floor(a); e <= Math.ceil(b); e++) for (const m of mult) {
    const v = Math.log10(m) + e; if (v >= a - 1e-9 && v <= b + 1e-9) out.push([v, m * 10 ** e]);
  }
  return out;
}
function yTicks(y0, y1) {   // [value in plot space, label]
  if (!st.logy) { const ys = niceStep(y1 - y0, 5), out = []; for (let k = Math.ceil(y0 / ys); k * ys <= y1; k++) out.push([k * ys, num(k * ys)]); return out; }
  return logTicks(y0, y1).map(([v, x]) => [v, x >= 1e-3 && x < 1e4 ? num(x) : x.toExponential(0).replace("e+", "e")]);
}
const stepLabel = (s) => (s >= 1000 ? `${+(s / 1000).toFixed(2)}k` : `${+s.toPrecision(6)}`);
const showBand = (x, ser) => x.n_runs > 1 && (st.cmpHl === x.i || (st.cmpHl == null && ser.length <= 4));
function niceStep(span, n) {
  const raw = span / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function geom(cv, ser) {
  const W = cv.clientWidth, H = cv.clientHeight, pad = { l: 62, r: 14, t: 10, b: 26 }, grid = st.cmp.grid;
  let y0 = Infinity, y1 = -Infinity;
  for (const x of ser) for (const k of x.n_runs > 1 && ser.length <= 4 ? ["lo", "hi"] : ["mean"]) for (const v of x[k]) if (v != null) { y0 = Math.min(y0, v); y1 = Math.max(y1, v); }
  if (st.cmpHl != null) for (const x of ser) if (x.i === st.cmpHl) for (const k of ["lo", "hi"]) for (const v of x[k]) if (v != null) { y0 = Math.min(y0, v); y1 = Math.max(y1, v); }
  if (!Number.isFinite(y0)) return null;   // nothing to draw (log scale: no positive value)
  if (!(y1 > y0)) { const m = Math.abs(y0) * 0.1 || 1; y0 -= m; y1 += m; }
  const m = (y1 - y0) * 0.04; y0 -= m; y1 += m;
  const x1 = grid.at(-1);
  // x axis: linear 0..x1, or log10 over the positive steps
  let xa = 0, xb = x1 || 1, fx = (s) => s;
  if (st.logx) {
    const pos = grid.filter((s) => s > 0); if (!pos.length) return null;
    fx = Math.log10; xa = fx(pos[0]); xb = fx(pos.at(-1));
    if (!(xb > xa)) { xa -= 0.5; xb += 0.5; }
  }
  return { W, H, pad, y0, y1, x1, xa, xb, X: (s) => pad.l + (fx(s) - xa) / (xb - xa) * (W - pad.l - pad.r), Y: (v) => pad.t + (y1 - v) / (y1 - y0) * (H - pad.t - pad.b) };
}
function draw(hover = null) {
  const cv = $("cmpchart"), d = st.cmp; if (!cv || !d) return;
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr);
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const ser = visible(); if (!ser.length || !d.grid.length) return;
  const INK = ink(), g = geom(cv, ser);
  ctx.font = "11px ui-monospace, Menlo, monospace"; ctx.fillStyle = INK.text;
  if (!g) { ctx.textAlign = "center"; ctx.fillText("nothing to draw on a log scale (no positive value or step)", cv.clientWidth / 2, cv.clientHeight / 2); return; }
  const { W, H, pad, X, Y } = g, grid = d.grid, hl = st.cmpHl;
  ctx.strokeStyle = INK.grid; ctx.lineWidth = 1;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const [v, label] of yTicks(g.y0, g.y1)) {
    const y = Math.round(Y(v)) + 0.5; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(label, pad.l - 6, y);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  if (st.logx) {
    let last = -Infinity;   // skip labels that would overlap
    for (const [, s] of logTicks(g.xa, g.xb)) { const x = X(s); if (x - last < 40) continue; ctx.fillText(stepLabel(s), x, H - pad.b + 7); last = x; }
  } else {
    const xs = Math.max(1, niceStep(g.x1, Math.max(2, Math.floor((W - pad.l - pad.r) / 90))));
    for (let s = 0; s <= g.x1; s += xs) ctx.fillText(stepLabel(s), X(s), H - pad.b + 7);
  }
  const line = (arr) => { let on = false; arr.forEach((v, k) => { if (v == null) { on = false; return; } ctx[on ? "lineTo" : "moveTo"](X(grid[k]), Y(v)); on = true; }); };
  for (const x of ser) if (showBand(x, ser)) {
    const ok = grid.map((_, k) => k).filter((k) => x.lo[k] != null);
    ctx.globalAlpha = 0.16; ctx.fillStyle = x.color; ctx.beginPath();
    for (const k of ok) ctx.lineTo(X(grid[k]), Y(x.hi[k]));
    for (const k of ok.reverse()) ctx.lineTo(X(grid[k]), Y(x.lo[k]));
    ctx.closePath(); ctx.fill();
  }
  ctx.lineJoin = "round";
  for (const x of ser.slice().sort((a, b) => (a.i === hl) - (b.i === hl))) {   // highlighted on top
    ctx.globalAlpha = hl == null || hl === x.i ? 1 : 0.22;
    ctx.strokeStyle = x.color; ctx.lineWidth = hl === x.i ? 2.5 : 1.5; ctx.beginPath(); line(x.mean); ctx.stroke();
    if (x.mean.filter((v) => v != null).length === 1) {   // a single point: no line to see
      const k = x.mean.findIndex((v) => v != null); ctx.fillStyle = x.color; ctx.beginPath(); ctx.arc(X(grid[k]), Y(x.mean[k]), 3, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
  if (hover == null) return;
  const x = X(grid[hover]);
  ctx.globalAlpha = 0.35; ctx.strokeStyle = INK.fg; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke(); ctx.globalAlpha = 1;
  for (const s of ser) if (s.mean[hover] != null) {
    ctx.beginPath(); ctx.arc(x, Y(s.mean[hover]), 4, 0, 2 * Math.PI); ctx.fillStyle = s.color; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = INK.bg; ctx.stroke();
  }
}
function hoverCurves(e) {
  const cv = $("cmpchart"), d = st.cmp, tip = $("cmptip"); if (!d || !d.grid.length) return;
  const ser = visible(); if (!ser.length) return;
  const g = geom(cv, ser); if (!g) return;
  const px = e.clientX - cv.getBoundingClientRect().left;
  if (px < g.pad.l || px > g.W - g.pad.r) { tip.classList.add("hidden"); return draw(); }
  let k = -1;   // the nearest logged step on screen (log x: positive steps only)
  d.grid.forEach((v, j) => { if ((!st.logx || v > 0) && (k < 0 || Math.abs(g.X(v) - px) < Math.abs(g.X(d.grid[k]) - px))) k = j; });
  if (k < 0) return;
  draw(k);
  const rows = ser.filter((x) => x.mean[k] != null).sort((a, b) => b.rmean[k] - a.rmean[k]);
  tip.innerHTML = `<div class="tt">step ${k && d.grid[k] - d.grid[k - 1] > 1 ? `${d.grid[k - 1] + 1}–` : ""}${d.grid[k]} · ${esc(d.key)}${Number(st.smooth) ? " (smoothed)" : ""}</div>` +
    rows.slice(0, 14).map((x) => `<div><span><i style="background:${x.color}"></i>${esc(x.name)}${x.n_runs > 1 ? ` (n=${x.n[k]})` : ""}</span>` +
      `<b>${num(x.rmean[k])}${x.n_runs > 1 ? ` [${num(x.rlo[k])}, ${num(x.rhi[k])}]` : ""}</b></div>`).join("") +
    (rows.length > 14 ? `<div class="tt">+ ${rows.length - 14} more</div>` : "") + (rows.length ? "" : `<div class="tt">no value here</div>`);
  tip.classList.remove("hidden");
  const x = g.X(d.grid[k]), tw = tip.offsetWidth;
  tip.style.left = `${x + 12 + tw > g.W ? Math.max(0, x - tw - 12) : x + 12}px`; tip.style.top = `${g.pad.t + 4}px`;
}
function pickMetric(key) { st.cmpKey = key; localStorage.setItem("realax.cmpKey", key); loadCurves(st.view.path); }

ui.bpreview.addEventListener("mousemove", (e) => {
  if (e.target.id === "cmpchart") return hoverCurves(e);
  const li = e.target.closest("#cmplegend .li"), hl = li ? Number(li.dataset.i) : null;
  if (st.cmp && hl !== st.cmpHl) { st.cmpHl = hl; draw(); }
});
ui.bpreview.addEventListener("mouseout", (e) => { if (e.target.id === "cmpchart") { $("cmptip").classList.add("hidden"); draw(); } });
ui.bpreview.addEventListener("click", (e) => {
  const id = e.target.id;
  if (id === "noteedit") return editNote();
  if (id === "notesave") return saveNote();
  if (id === "notecancel") return cancelNote();
  if (id === "notelink") return pickNote(dirOf(st.note.path), st.note.path).then((x) => { if (x) { insertAtCursor($("notetext"), x, true); st.dirty = true; } });
  if (id === "noteimg") return pickImage({ base: dirOf(st.note.path), path: st.view.path }).then((x) => { if (x) insertAtCursor($("notetext"), `![${x.alt}](${x.src})`); });
  const pg = e.target.closest("[data-page]");
  if (pg) { if (!pg.disabled) setGallery("page", Number(pg.dataset.page)); return; }
  const copy = e.target.closest("[data-copy]");
  if (copy) { navigator.clipboard?.writeText($(copy.dataset.copy).textContent); copy.textContent = "copied"; return; }
  if (e.target.closest("a, .md, textarea")) return;
  const row = e.target.closest("[data-p]"); if (row) return browseTo(row.dataset.p);
  const li = e.target.closest("#cmplegend .li"); if (!li) return;
  const i = Number(li.dataset.i); if (!st.cmpHidden.delete(i)) st.cmpHidden.add(i);
  renderLegend(); draw();
});
ui.bpreview.addEventListener("change", (e) => {
  const id = e.target.id;
  if (id === "galmetric") return setGallery("metric", e.target.value, "realax.galMetric");
  if (id === "galsort") return setGallery("sort", e.target.value, "realax.galSort");
  if (id === "galimage") return setGallery("image", e.target.value, "realax.galImage");
  if (id === "galper") return setGallery("per", Number(e.target.value), "realax.galPer");
  if (e.target.id === "cmpselect") pickMetric(e.target.value);
  if (e.target.id === "cmpsmooth") { st.smooth = e.target.value; localStorage.setItem("realax.smooth", st.smooth); draw(); }
  if (e.target.id === "cmplogx") { st.logx = e.target.checked; localStorage.setItem("realax.logx", st.logx ? "1" : "0"); draw(); }
  if (e.target.id === "cmplog") { st.logy = e.target.checked; localStorage.setItem("realax.logy", st.logy ? "1" : "0"); draw(); }
});
window.addEventListener("resize", () => draw());

// --- keyboard ----------------------------------------------------------------
const rescan = () => show(st.path, true);
$("brefresh").addEventListener("click", rescan);
document.addEventListener("keydown", (e) => {
  if (!$("board").classList.contains("hidden")) return;   // board.js
  if (st.editing) {
    if ((e.metaKey || e.ctrlKey) && e.key === "s") { e.preventDefault(); saveNote(); }
    else if (e.key === "Escape") { e.preventDefault(); cancelNote(); }
    return;
  }
  if (e.target.matches("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey || !st.view) return;
  const items = entries(), idx = items.findIndex((x) => x.path === st.path);
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {   // previous / next in the list
    e.preventDefault();
    const next = idx < 0 ? items[0] : items[idx + (e.key === "ArrowDown" ? 1 : -1)];
    if (next) browseTo(next.path);
  } else if (e.key === "ArrowLeft" || e.key === "Backspace") { e.preventDefault(); if (st.path) browseTo(parentOf(st.path)); }
  else if ((e.key === "ArrowRight" || e.key === "Enter") && st.view.kind !== "run" && items.length) { e.preventDefault(); browseTo(items[0].path); }
  else if (e.key === "/") { e.preventDefault(); ui.bfilter.focus(); }
  else if (e.key === "r") rescan();
  else if (e.key === "n") { e.preventDefault(); editNote(); }
  else if (e.key === "b") location.hash = BOARD;
  else if (e.key === "p") plotHere();
  else if ((e.key === "[" || e.key === "]") && st.gal.data && $("gallery")) {   // previous / next page of runs
    const p = st.gal.page + (e.key === "]" ? 1 : -1); if (p >= 0 && p < st.gal.data.pages) setGallery("page", p);
  }
});

window.addEventListener("DOMContentLoaded", route);   // once board.js is loaded too

$("bplot").addEventListener("click", plotHere);
