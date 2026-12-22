// Plot tool (#~plot?src=..&key=..): curves of experiments, conditions or runs (the seeds of a
// condition together: mean, min-max band), some conditions hidden. A plot goes to the board (a live
// plot, redrawn from the metrics), to a note (copied markdown), or to a file of the project (plots/).
// Uses $, esc, api, colorOf, themedPlot, st (app.js), relPath (images.js), bd, json (board.js).
"use strict";
const PLOT = "~plot";
const PL_DEFAULT = { src: [], keys: [], hide: [], title: null, width: 720, height: 380, log: false, logx: false, smooth: 0,
  xmin: null, xmax: null, ymin: null, ymax: null };
const LIMITS = ["xmin", "xmax", "ymin", "ymax"];
function normSpec(s) {   // older plots: a single "key"
  const keys = s.keys ?? (Array.isArray(s.key) ? s.key : s.key ? [s.key] : []);
  const out = { ...PL_DEFAULT, ...s, keys: [...keys] }; delete out.key; return out;
}
const pl = { spec: { ...PL_DEFAULT }, info: null, card: null, timer: null };

function plotQuery(spec) {   // url parameters of a plot (no theme: the page adds its own)
  const q = new URLSearchParams();
  for (const s of spec.src) q.append("src", s);
  for (const k of spec.keys) q.append("key", k);
  for (const l of LIMITS) if (spec[l] != null && spec[l] !== "") q.set(l, spec[l]);
  for (const h of spec.hide) q.append("hide", h);
  if (spec.title != null) q.set("title", spec.title);
  q.set("width", spec.width); q.set("height", spec.height);
  if (spec.log) q.set("log", "1");
  if (spec.logx) q.set("logx", "1");
  if (Number(spec.smooth)) q.set("smooth", spec.smooth);
  return q;
}
function plotSpec(q) {   // a plot from url parameters (also the first live plots: path=)
  const on = (k) => ["1", "true"].includes(q.get(k));
  const num = (k) => (q.has(k) && q.get(k) !== "" && Number.isFinite(Number(q.get(k))) ? Number(q.get(k)) : null);
  const s = { ...PL_DEFAULT, src: q.getAll("src"), hide: q.getAll("hide"), keys: q.getAll("key").filter(Boolean),
    xmin: num("xmin"), xmax: num("xmax"), ymin: num("ymin"), ymax: num("ymax"),
    title: q.has("title") ? q.get("title") : null, width: Number(q.get("width")) || 720, height: Number(q.get("height")) || 380,
    log: on("log"), logx: on("logx"), smooth: Number(q.get("smooth")) || 0 };
  if (!s.src.length && q.get("path")) s.src = [q.get("path")];
  return s;
}
const DASH_CSS = ["", 'stroke-dasharray="7 4"', 'stroke-dasharray="2 3"', 'stroke-dasharray="9 3 2 3"', 'stroke-dasharray="14 5"', 'stroke-dasharray="1 5"'];   // as plot.py
const plotUrl = (spec = pl.spec) => `/api/plot.svg?${plotQuery(spec)}`;
const plotMarkdown = (spec = pl.spec) => `![${(spec.title || spec.keys.join(", ")).replace(/[\[\]]/g, "")}](${plotUrl(spec)})`;
function openPlotTool(spec, card = null) {   // from elsewhere: the tool with this plot
  const q = plotQuery(normSpec(spec)); if (card) q.set("card", card);
  location.hash = `${PLOT}?${q}`;
}

async function openPlot() {
  $("browser").classList.add("hidden"); $("board").classList.add("hidden"); $("plot").classList.remove("hidden");
  document.title = "plot · realax";
  const raw = location.hash.slice(1), q = new URLSearchParams(raw.includes("?") ? raw.slice(raw.indexOf("?") + 1) : "");
  pl.spec = plotSpec(q); pl.card = q.get("card");
  $("plupdate").classList.toggle("hidden", !pl.card);
  api("experiments", {}).then((xs) => { $("plexps").innerHTML = xs.map((x) => `<option value="${esc(x)}">`).join(""); }).catch(() => {});
  plMsg(""); await plLoad(); plSaved();
}
function closePlot() { $("plot").classList.add("hidden"); }
function plMsg(html, bad = false) { $("plmsg").innerHTML = html; $("plmsg").className = `small ${bad ? "st-failed" : "muted"}`; }
function plSync() {   // the url keeps the plot (reload, bookmarks)
  const q = plotQuery(pl.spec); if (pl.card) q.set("card", pl.card);
  history.replaceState(null, "", `#${PLOT}?${q}`);
}

async function plLoad() {   // metrics and conditions of the sources
  const s = pl.spec;
  $("plsrcs").innerHTML = s.src.map((x, i) => `<li><span title="${esc(x)}">${esc(x)}</span><button data-rm="${i}" title="Remove">✕</button></li>`).join("") ||
    `<li class="muted small">Nothing yet: add an experiment, a condition or a run below.</li>`;
  pl.info = null;
  if (s.src.length) {
    const q = new URLSearchParams(); for (const x of s.src) q.append("src", x);
    try { pl.info = await api("plot/info", q); } catch (e) { plMsg(esc(e.message), true); }
  }
  const keys = pl.info?.keys ?? [];
  if (pl.info) s.keys = s.keys.filter((k) => keys.includes(k));
  if (keys.length && !s.keys.length) s.keys = [(st.view?.headline || []).find((k) => keys.includes(k)) ?? keys[0]];
  const names = new Set((pl.info?.series ?? []).map((x) => x.name)); s.hide = s.hide.filter((h) => names.has(h));
  plSide(); plPreview();
}
function plSide() {
  const s = pl.spec, series = pl.info?.series ?? [];
  // metrics: the chosen ones (a line style each when there are several conditions), and a menu to add one
  const several = s.keys.length > 1, conds = series.filter((x) => !s.hide.includes(x.name)).length > 1;
  $("plkeys").innerHTML = s.keys.map((k, i) => `<li><span>${several ? (conds ? `<svg width="22" height="6"><line x1="0" x2="22" y1="3" y2="3" stroke="currentColor" stroke-width="2" ${DASH_CSS[i % DASH_CSS.length]}/></svg>` : `<i style="background:${colorOf(i)}"></i>`) : ""}${esc(k)}</span>` +
    `<button data-rmkey="${i}" title="Remove this metric">✕</button></li>`).join("");
  const rest = (pl.info?.keys ?? []).filter((k) => !s.keys.includes(k));
  $("plkey").innerHTML = `<option value="">${s.keys.length ? "+ add a metric…" : "metric…"}</option>` + rest.map((k) => `<option>${esc(k)}</option>`).join("");
  $("plkey").disabled = !rest.length;
  for (const l of LIMITS) $(`pl${l}`).value = s[l] ?? "";
  const shown = series.filter((x) => !s.hide.includes(x.name)).length;
  $("plcount").textContent = series.length ? `${shown} of ${series.length} shown` : "";
  $("plseries").innerHTML = series.map((x, i) => `<li><label title="${esc(x.name)}"><input type="checkbox" data-ser="${esc(x.name)}" ${s.hide.includes(x.name) ? "" : "checked"}>` +
    `<i style="background:${colorOf(i)}"></i><span>${esc(x.name)}</span><em>${x.n_runs} run${x.n_runs === 1 ? "" : "s"}</em></label></li>`).join("");
  $("pltitleon").checked = s.title !== ""; $("pltitle").disabled = s.title === "";
  $("pltitle").value = s.title ?? ""; $("pltitle").placeholder = s.src.join(", ") || "automatic";
  $("plsmooth").value = String(s.smooth || 0); $("pllog").checked = s.log; $("pllogx").checked = s.logx;
  $("plw").value = s.width; $("plh").value = s.height;
}
function plPreview() {
  clearTimeout(pl.timer);
  pl.timer = setTimeout(() => {
    const ok = pl.spec.src.length && pl.spec.keys.length;
    for (const id of ["pltoboard", "plcopy", "plsave", "plupdate"]) $(id).disabled = !ok;
    $("plprev").innerHTML = ok ? `<img src="${esc(themedPlot(plotUrl()))}" alt="plot">` : `<p class="muted">Add data on the left to see the plot.</p>`;
    plSync();
  }, 120);
}
async function plSaved() {   // the plots saved in the project
  let xs = []; try { xs = await api("plots", {}); } catch {}
  $("plsaved").innerHTML = xs.length ? xs.map((x, i) => `<figure data-i="${i}"><img loading="lazy" src="${esc(x.url)}?t=${x.modified}">` +
    `<figcaption><b>${esc(x.name)}</b><span>${x.spec ? `<a data-sopen="${i}" title="Load this plot in the tool">edit</a>` : ""}` +
    `<a data-sboard="${i}" title="Put the file on the board">to board</a></span></figcaption></figure>`).join("")
    : `<p class="muted small">No plot saved yet: "Save to project" writes one in the project's plots folder.</p>`;
  pl.saved = xs;
}
const plLinks = (info = pl.info) => (info?.experiments ?? []).map((e) => `exp:${e}`);   // the experiments of the data
async function plToBoard(text, title, links = plLinks()) {   // a card linked to the experiments of its data
  try {
    await api("board/note", {}, json("POST", { title, text: `${text}\n`, w: 420, links }));
    plMsg(`Added to the board${links.length ? `, linked to ${links.length} experiment${links.length === 1 ? "" : "s"}` : ""}. <a href="#${BOARD}">Open the board</a>`);
  } catch (e) { plMsg(`not added: ${esc(e.message)}`, true); }
}
async function plSave(overwrite = false) {
  const s = pl.spec, def = (s.title || `${s.src[0]?.split("/").pop() ?? "plot"}-${s.keys.join("-")}`).replace(/[^A-Za-z0-9._-]+/g, "-");
  const name = overwrite ? pl.saveName : prompt("Name of the plot file (in the project's plots folder)", def);
  if (!name) return;
  pl.saveName = name;
  const q = plotQuery(s); q.set("name", name); q.set("theme", $("plftheme").value); if (overwrite) q.set("overwrite", "1");
  try {
    const r = await api("plot/save", q, { method: "POST" });
    plMsg(`Saved: <a href="${esc(r.url)}" target="_blank">${esc(r.path)}</a> (a file: the data as it is now)`); plSaved();
  } catch (e) {
    if (e.status === 409 && confirm(`${e.message}: replace it?`)) return plSave(true);
    plMsg(`not saved: ${esc(e.message)}`, true);
  }
}
async function plUpdateCard() {   // the board card this plot was opened from
  try {
    const d = await api("board", {}), n = d.nodes.find((x) => x.id === pl.card);
    if (!n) throw new Error("the card is no longer on the board");
    const text = n.text.replace(/\/api\/plot\.svg\?[^)\s]*/, plotUrl());
    await api("board/note", { id: n.key }, json("PUT", { text, modified: n.modified }));
    if (n.kind === "note" && plLinks().length) await api("board/links", { id: n.key }, json("POST", { links: plLinks() }));
    plMsg(`Card updated. <a href="#${BOARD}">Back to the board</a>`);
  } catch (e) { plMsg(`not updated: ${esc(e.message)}`, true); }
}
function plAdd() {
  const v = $("pladd").value.trim().replace(/^\/+|\/+$/g, ""); if (!v) return;
  if (!pl.spec.src.includes(v)) pl.spec.src.push(v);
  $("pladd").value = ""; plLoad();
}

$("plot").addEventListener("click", (e) => {
  const t = e.target, s = pl.spec;
  if (t.closest("#plback")) { location.hash = encodeURIComponent(st.path || ""); return; }
  if (t.closest("#plboard")) { location.hash = BOARD; return; }
  const rm = t.closest("[data-rm]"); if (rm) { s.src.splice(Number(rm.dataset.rm), 1); return plLoad(); }
  const rk = t.closest("[data-rmkey]"); if (rk) { s.keys.splice(Number(rk.dataset.rmkey), 1); plSide(); return plPreview(); }
  if (t.id === "plresetax") { e.preventDefault(); for (const l of LIMITS) s[l] = null; plSide(); return plPreview(); }
  if (t.id === "pladdbtn") return plAdd();
  if (t.id === "plall") { e.preventDefault(); s.hide = []; plSide(); return plPreview(); }
  if (t.id === "plnone") { e.preventDefault(); s.hide = (pl.info?.series ?? []).map((x) => x.name); plSide(); return plPreview(); }
  if (t.id === "pltoboard") return plToBoard(plotMarkdown(), s.title || s.keys.join(", "));
  if (t.id === "plcopy") {
    return navigator.clipboard.writeText(plotMarkdown()).then(() => plMsg("Markdown copied: paste it in a note (a live plot)."),
      () => { prompt("Copy this markdown into a note:", plotMarkdown()); });
  }
  if (t.id === "plsave") return plSave();
  if (t.id === "plupdate") return plUpdateCard();
  const so = t.closest("[data-sopen]"); if (so) { pl.spec = normSpec(pl.saved[so.dataset.sopen].spec); pl.card = null; $("plupdate").classList.add("hidden"); return plLoad(); }
  const sb = t.closest("[data-sboard]");
  if (sb) {
    const x = pl.saved[sb.dataset.sboard];
    const q = new URLSearchParams(); for (const s of x.spec?.src ?? []) q.append("src", s);
    const info = x.spec?.src?.length ? api("plot/info", q).catch(() => null) : Promise.resolve(null);
    return Promise.all([api("board", {}), info])
      .then(([d, inf]) => plToBoard(`![${x.name}](${relPath(d.path, x.path)})`, x.name, plLinks(inf))).catch((err) => plMsg(esc(err.message), true));
  }
});
$("plot").addEventListener("change", (e) => {
  const t = e.target, s = pl.spec;
  if (t.dataset.ser != null) { s.hide = t.checked ? s.hide.filter((h) => h !== t.dataset.ser) : [...s.hide, t.dataset.ser]; plSide(); return plPreview(); }
  if (t.id === "plkey") { if (t.value && !s.keys.includes(t.value)) s.keys.push(t.value); plSide(); }
  else if (LIMITS.includes(t.id.slice(2))) { const v = t.value.trim(); s[t.id.slice(2)] = v === "" || !Number.isFinite(Number(v)) ? null : Number(v); }
  else if (t.id === "pltitleon") { s.title = t.checked ? null : ""; plSide(); }
  else if (t.id === "plsmooth") s.smooth = Number(t.value);
  else if (t.id === "pllog") s.log = t.checked;
  else if (t.id === "pllogx") s.logx = t.checked;
  else if (t.id === "plw") s.width = Math.max(200, Math.min(2400, Number(t.value) || 720));
  else if (t.id === "plh") s.height = Math.max(120, Math.min(1600, Number(t.value) || 380));
  else return;
  plPreview();
});
$("pltitle").addEventListener("input", (e) => { pl.spec.title = e.target.value || null; plPreview(); });
$("pladd").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); plAdd(); } });
