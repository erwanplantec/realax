// Notes board (realax/ui/board.py): experiment notes and extra notes as cards on a canvas.
// Drag a card to move it, drag its ● handle onto another card to link them, double-click a card
// to edit its note, double-click the background (or "+ Note") to add a note. Pan: drag the
// background or scroll; zoom: pinch or ctrl + scroll. Uses $, esc, api, markdown, browseTo (app.js).
"use strict";
const BOARD = "~board";
const bd = {
  data: null, nodes: new Map(), edges: [], sel: null,            // sel: {type: "node" | "edge", id}
  view: JSON.parse(localStorage.getItem("realax.boardView") || "null") || { x: 40, y: 40, k: 1 },
  drag: null, pan: null, link: null, editing: null, dirty: false, saveTimer: null, loaded: false,
  level: null, trail: [], multi: new Set(), lay: null, dropOn: null,   // level: the group whose board is shown (null: the top)
};
const bdui = { canvas: $("bdcanvas"), world: $("bdworld"), cards: $("bdcards"), frames: $("bdframes"), edges: $("bdedgelayer"), temp: $("bdtemp"), panel: $("bdpanel") };
const boardDirty = () => bd.dirty;
const rid = () => Math.random().toString(36).slice(2, 10);
// side colours of the extra notes (experiment notes are always blue)
const COLORS = { blue: "#338ced", orange: "#e76624", green: "#00a888", yellow: "#d28e05", pink: "#e24d8b", purple: "#9887ef", red: "#eb6263", grey: "#8d8b83" };
const swatches = (cur, attr) => Object.entries(COLORS).map(([k, v]) =>
  `<button ${attr}="${k}" class="${cur === k ? "on" : ""}" style="background:${v}" title="${k}"></button>`).join("") +
  `<button ${attr}="" class="none ${cur ? "" : "on"}" title="no colour (the status of the note)">✕</button>`;
function setColor(id, c) {
  const n = bd.nodes.get(id); if (!n || n.kind !== "note") return;
  n.c = c || null; rerenderCard(id); saveLayout(); showSwatches();
  const row = $("bdpanelcolors"); if (row && bd.editing === id) row.innerHTML = swatches(n.c, "data-pc");
}
function showSwatches() {   // in the header, for the selected extra note
  const box = $("bdcolors"), n = bd.sel?.type === "node" ? bd.nodes.get(bd.sel.id) : null;
  box.classList.toggle("hidden", !n || n.kind !== "note");
  if (n && n.kind === "note") box.innerHTML = swatches(n.c, "data-c");
}

async function openBoard(refresh = false) {
  $("browser").classList.add("hidden"); $("board").classList.remove("hidden");
  document.title = "notes board · realax";
  let d;
  try { d = await api("board", { refresh }); }
  catch (e) { bdui.cards.innerHTML = ""; $("bdinfo").textContent = `board not available: ${e.message}`; return; }
  bd.data = d; bd.edges = d.edges; bd.nodes = new Map(d.nodes.map((n) => [n.id, n]));
  if (bd.sel && !(bd.sel.type === "node" ? bd.nodes.has(bd.sel.id) : bd.edges.some((e) => e.id === bd.sel.id))) bd.sel = null;
  if (bd.level && !isGroup(bd.nodes.get(bd.level))) { bd.level = null; bd.trail = []; }
  for (const id of [...bd.multi]) if (!bd.nodes.has(id)) bd.multi.delete(id);
  $("bdexp").innerHTML = `<option value="">+ Experiment…</option>` + d.experiments.map((x) => `<option>${esc(x)}</option>`).join("");
  $("bdexp").disabled = !d.experiments.length;
  renderCards(); renderPath();
  if (placeUnplaced()) saveLayout();
  if (!bd.loaded) { bd.loaded = true; if (!localStorage.getItem("realax.boardView")) fit(); }
  applyView(); drawEdges(); info();
  if (bd.pending) {   // a note link clicked elsewhere: open that note
    const id = bd.pending; bd.pending = null;
    if (bd.nodes.has(id)) showNode(id);
  }
}
function closeBoard() { $("board").classList.add("hidden"); $("browser").classList.remove("hidden"); }
function info() {
  const n = bd.data.nodes, exp = n.filter((x) => x.kind === "exp").length;
  const r = noteRefs().length;
  $("bdinfo").textContent = `${exp} experiment${exp === 1 ? "" : "s"} · ${n.length - exp} extra note${n.length - exp === 1 ? "" : "s"} · ${bd.edges.length} link${bd.edges.length === 1 ? "" : "s"}` +
    (r ? ` · ${r} reference${r === 1 ? "" : "s"}` : "");
}

// --- text size: board-wide (A− / A+, kept in the browser) x per card (`f`, in board.json) ------
const FONT_STEPS = [0.8, 0.9, 1, 1.15, 1.3, 1.5, 1.75, 2, 2.5, 3];
function boardFont(step = 0) {
  const cur = Number(localStorage.getItem("realax.cardFont")) || 1;
  let i = FONT_STEPS.findIndex((f) => f >= cur - 1e-9); if (i < 0) i = FONT_STEPS.length - 1;
  const f = FONT_STEPS[Math.max(0, Math.min(FONT_STEPS.length - 1, i + step))];
  localStorage.setItem("realax.cardFont", String(f));
  bdui.world.style.setProperty("--bf", String(f));
  $("bdfontdown").title = `Smaller text on the cards (now ${Math.round(f * 100)}%)`; $("bdfontup").title = `Larger text on the cards (now ${Math.round(f * 100)}%)`;
  if (bd.lay) drawEdges();
}
function cardFont(id, step) {   // one card's own size (x the board's)
  const n = bd.nodes.get(id); if (!n) return;
  const cur = n.f || 1; let i = FONT_STEPS.findIndex((f) => f >= cur - 1e-9); if (i < 0) i = FONT_STEPS.length - 1;
  const f = FONT_STEPS[Math.max(0, Math.min(FONT_STEPS.length - 1, i + step))];
  n.f = f === 1 ? null : f; rerenderCard(id); drawEdges(); saveLayout();
  const lab = $("bdcardfont"); if (lab) lab.textContent = `${Math.round(f * 100)}%`;
}
boardFont();

// --- groups (sub-boards) ----------------------------------------------------------
// A group is an extra note with `grp`: "open", a frame around its members on the board that holds
// it (everything stays visible); "closed", a card, and its members on their own board (double-click
// the card). Members have `g` = the group's id. bd.level is the group whose board is shown.
const PAD = 18;
const headOf = (n) => Math.round(36 * (Number(localStorage.getItem("realax.cardFont")) || 1) * (n?.f || 1));   // room for a frame header
const isGroup = (n) => !!n && n.kind === "note" && !!n.grp;
const groupOf = (id) => { const p = bd.nodes.get(id)?.g; return p && isGroup(bd.nodes.get(p)) ? p : null; };
const kidsOf = (gid) => [...bd.nodes.values()].filter((n) => groupOf(n.id) === gid);
function descendants(gid, out = []) {
  for (const k of kidsOf(gid)) if (!out.includes(k.id) && k.id !== gid) { out.push(k.id); if (isGroup(k)) descendants(k.id, out); }
  return out;
}
const ancestors = (id) => { const out = []; for (let p = groupOf(id); p && !out.includes(p) && p !== id; p = groupOf(p)) out.push(p); return out; };
function computeLayout() {   // what the current level shows: cards, and frames (open groups; outer ones first)
  const cards = [], frames = [];
  const walk = (gid, depth) => {
    if (depth > 30) return;
    for (const n of kidsOf(gid)) {
      if (isGroup(n) && n.grp === "open") { frames.push({ id: n.id, depth }); walk(n.id, depth + 1); } else cards.push(n.id);
    }
  };
  walk(bd.level, 0);
  return { cards, frames, shown: new Set([...cards, ...frames.map((f) => f.id)]) };
}
const isFrame = (id) => bd.lay?.frames.some((f) => f.id === id);
function rep(id) {   // what stands for a node at this level: itself, or the closed group card (or frame) holding it
  for (let x = id, i = 0; x && i < 40; x = groupOf(x), i++) if (bd.lay.shown.has(x)) return x;
  return null;
}
const union = (a, b) => { const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
  return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y }; };
function frameRect(gid, depth = 0) {   // around the members; while one is dragged, its old frames keep their extent
  const n = bd.nodes.get(gid), skip = bd.drag?.id;
  const rs = kidsOf(gid).filter((k) => k.id !== skip || !bd.drag?.frozen?.has(gid)).map((k) => rectOf(k.id, depth + 1)).filter(Boolean);
  let r = rs.length ? (() => {
    const x0 = Math.min(...rs.map((q) => q.x)), y0 = Math.min(...rs.map((q) => q.y));
    const x1 = Math.max(...rs.map((q) => q.x + q.w)), y1 = Math.max(...rs.map((q) => q.y + q.h));
    return { x: x0 - PAD, y: y0 - headOf(n), w: x1 - x0 + 2 * PAD, h: y1 - y0 + headOf(n) + PAD };
  })() : null;
  const frozen = bd.drag?.frozen?.get(gid);
  if (frozen) r = r ? union(r, frozen) : frozen;
  return r || { x: n.x, y: n.y, w: Math.max(n.w, 260), h: 120 };
}
function frameAt(x, y, exclude = []) {   // the innermost frame holding a point
  let best = null;
  for (const f of bd.lay.frames) {
    if (exclude.includes(f.id)) continue;
    const r = frameRect(f.id);
    if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h && (!best || f.depth >= best.depth)) best = f;
  }
  return best?.id ?? null;
}
function drawFrames() {
  bdui.frames.innerHTML = bd.lay.frames.map(({ id, depth }) => {
    const n = bd.nodes.get(id), r = frameRect(id), k = descendants(id).length;
    const cls = `${n.c ? `c-${n.c}` : statusClass(n.status)}${bd.sel?.type === "node" && bd.sel.id === id ? " sel" : ""}` +
      `${bd.multi.has(id) ? " msel" : ""}${bd.dropOn === id ? " drop" : ""}`;
    return `<div class="bframe ${cls}" data-id="${esc(id)}" style="left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px;z-index:${depth};${n.f ? `--nf:${n.f};` : ""}">` +
      `<div class="bfhead" title="Drag to move the group · double-click to edit its note"><span class="bftitle">▣ ${esc(n.title)}</span>` +
      `<span class="muted small">${k} note${k === 1 ? "" : "s"}</span><span class="spacer"></span>` +
      `<a data-mode="${esc(id)}" title="Show the group as a card (its notes on their own board)">collapse</a>` +
      `<a data-enter="${esc(id)}" title="Open the group's own board">open ↘</a>` +
      `<span class="bchandle" title="Drag onto another note to link them">●</span></div></div>`;
  }).join("");
}
function renderPath() {   // breadcrumbs: board › group › group
  const chain = bd.level ? [...ancestors(bd.level).reverse(), bd.level] : [];
  $("bdpath").innerHTML = `<a data-level="" title="The top board">${esc(bd.data.path)}</a>` + chain.map((id) =>
    ` › <a data-level="${esc(id)}">${esc(bd.nodes.get(id).title)}</a>`).join("") +
    (bd.level ? ` <a data-edit="${esc(bd.level)}" title="Edit the group's note">✎</a>` : "");
}
function goLevel(level) {   // show the board of a group (null: the top)
  level = level || null;
  if (level === bd.level) return;
  const back = bd.trail.findIndex((t) => t.level === level);
  if (back >= 0) { bd.view = bd.trail[back].view; bd.trail = bd.trail.slice(0, back); }
  else bd.trail.push({ level: bd.level, view: { ...bd.view } });
  bd.level = level; bd.multi.clear(); bd.sel = null;
  renderCards(); renderPath(); showSwatches();
  if (back >= 0) applyView(); else fit();
  drawEdges();
}
const levelUp = () => goLevel(ancestors(bd.level).find((a) => bd.nodes.get(a).grp === "closed") ?? null);
function setMode(id, mode) {   // open (a frame) <-> closed (a card), keeping the group where it is
  const n = bd.nodes.get(id); if (!isGroup(n) || n.grp === mode) return;
  if (mode === "open") {
    const desc = descendants(id).map((d) => bd.nodes.get(d)).filter((d) => d.x != null);
    if (desc.length) {
      const dx = n.x + PAD - Math.min(...desc.map((d) => d.x)), dy = n.y + headOf(n) - Math.min(...desc.map((d) => d.y));
      for (const d of desc) { d.x += dx; d.y += dy; }
    }
  } else { const r = rectOf(id); if (r) { n.x = r.x; n.y = r.y; } }
  n.grp = mode; renderCards(); drawEdges(); saveLayout();
}
async function makeGroup() {   // a group of the selected notes (or an empty one)
  let ids = [...new Set([...bd.multi, ...(bd.sel?.type === "node" ? [bd.sel.id] : [])])].filter((id) => bd.lay.shown.has(id));
  ids = ids.filter((id) => !ancestors(id).some((a) => ids.includes(a)));   // inside a selected group: stays in it
  const parents = new Set(ids.map(groupOf)), g = parents.size === 1 ? [...parents][0] : bd.level;
  const rs = ids.map((id) => rectOf(id)).filter(Boolean), c = bdui.canvas.getBoundingClientRect(), v = bd.view;
  const x = rs.length ? Math.min(...rs.map((r) => r.x)) - PAD : (c.width / 2 - v.x) / v.k - 140;
  const y = rs.length ? Math.min(...rs.map((r) => r.y)) - headOf(null) : (c.height / 2 - v.y) / v.k - 60;
  let n;
  try { n = await api("board/note", {}, json("POST", { title: "Group", text: "# Group\n\n", x, y, g, grp: "open" })); }
  catch (e) { $("bdinfo").textContent = `group not created: ${e.message}`; return; }
  bd.data.nodes.push(n); bd.nodes.set(n.id, n);
  for (const id of ids) bd.nodes.get(id).g = n.id;
  bd.multi.clear(); renderCards(); saveLayout(); info(); select("node", n.id); openEditor(n.id);
}
function ungroup(id) {   // the members go up one level; the group becomes a plain note
  const n = bd.nodes.get(id); if (!isGroup(n)) return;
  if (n.grp === "closed") setMode(id, "open");
  for (const k of kidsOf(id)) k.g = n.g ?? null;
  n.grp = null; renderCards(); drawEdges(); saveLayout(); info();
  if (bd.editing === id) openEditor(id, true);
}
function toggleMulti(id) {   // shift-click: select several notes (to group them)
  if (bd.sel?.type === "node" && bd.sel.id !== id) bd.multi.add(bd.sel.id);
  if (bd.multi.has(id)) bd.multi.delete(id); else bd.multi.add(id);
  for (const el of bdui.cards.querySelectorAll(".bcard")) el.classList.toggle("msel", bd.multi.has(el.dataset.id));
  drawEdges();
}

// --- cards -----------------------------------------------------------------------
const statusClass = (s) => !s ? "" : /done|finish|complete|✓/i.test(s) ? "s-done" : /fail|abandon|drop|✗/i.test(s) ? "s-failed"
  : /run|progress|ongoing|wip/i.test(s) ? "s-running" : /plan|todo|idea|next/i.test(s) ? "s-planned" : "s-other";
const nodeBase = (n) => dirOf(n.path);   // folder of the note: its relative image paths start there
function excerpt(n) {
  const lines = n.text.split("\n"); const i = lines.findIndex((l) => l.trim());
  if (i >= 0 && /^#\s/.test(lines[i])) lines.splice(i, 1);   // the title is shown above
  return markdown(lines.join("\n").replace(/^\s*\*\*Status:\*\*.*$/m, "").trim(), nodeBase(n));
}
// An image card: a note that is only an image (and maybe a title / status line).
const isImageNote = (n) => n.exists && /^\s*(#[^\n]*\n+)?(\*\*Status:\*\*[^\n]*\n+)?\s*!\[[^\]]*\]\([^)\s]+\)\s*$/.test(n.text);
function cardHtml(n) {
  const sel = (bd.sel?.type === "node" && bd.sel.id === n.id ? " sel" : "") + (bd.multi.has(n.id) ? " msel" : ""), s = n.summary;
  const k = isGroup(n) ? descendants(n.id).length : 0;
  const foot = isGroup(n)
    ? `<span>${k} note${k === 1 ? "" : "s"} inside</span><a data-mode="${esc(n.id)}" title="Show its notes here, in a frame">expand</a>` +
      `<a data-enter="${esc(n.id)}" title="Open the group's board (or double-click)">open ↘</a>`
    : n.kind === "exp"
    ? `<span>${s.n_runs ? `${s.n_done}/${s.n_runs} runs done${s.n_failed ? ` · <span class="st-failed">${s.n_failed} failed</span>` : ""}${s.n_running + s.n_started ? ` · ${s.n_running + s.n_started} running` : ""}` : "not started"}</span>` +
      `<a data-open="${esc(n.experiment)}" title="Open the experiment">open ↗</a>`
    : `<span>extra note</span>`;
  const img = isImageNote(n), size = `width:${n.w}px;${n.h ? `height:${n.h}px;` : ""}`;
  const side = n.kind === "exp" ? "" : n.c ? `c-${n.c}` : statusClass(n.status);
  return `<div class="bcard k-${n.kind} ${isGroup(n) ? "k-group " : ""}${img ? "k-img " : ""}${n.h ? "sized " : ""}${side}${sel}" data-id="${esc(n.id)}" style="left:${n.x}px;top:${n.y}px;${size}${n.f ? `--nf:${n.f};` : ""}">` +
    `<div class="bchead"><span class="bctitle" title="${esc(n.path)}">${n.kind === "exp" ? "◆ " : isGroup(n) ? "▣ " : ""}${esc(n.title)}</span>` +
    (n.status ? `<span class="bcstatus">${esc(n.status)}</span>` : "") + `<span class="bchandle" title="Drag onto another note to link them">●</span></div>` +
    `<div class="bcbody md">${n.exists ? excerpt(n) || `<p class="muted">(empty)</p>` : `<p class="muted">No note yet: double-click to write one.</p>`}</div>` +
    (img && n.kind === "note" ? "" : `<div class="bcfoot">${foot}</div>`) + `<span class="bcresize" title="Drag to resize (double-click: automatic height)"></span></div>`;
}
function renderCards() {
  bd.lay = computeLayout();
  bdui.cards.innerHTML = bd.lay.cards.map((id) => cardHtml(bd.nodes.get(id))).join("");
}
function rerenderCard(id) {
  const el = cardEl(id), n = bd.nodes.get(id); if (!el || !n) return;
  el.outerHTML = cardHtml(n); drawEdges();
}
const cardEl = (id) => bdui.cards.querySelector(`.bcard[data-id="${CSS.escape(id)}"]`);
function placeUnplaced() {   // notes never placed: in rows below the placed ones
  const todo = bd.data.nodes.filter((n) => n.x == null || n.y == null); if (!todo.length) return false;
  const placed = bd.data.nodes.filter((n) => n.x != null && n.y != null && bd.lay.shown.has(n.id));
  let y0 = placed.length ? Math.max(...placed.map((n) => n.y + (cardEl(n.id)?.offsetHeight ?? 200))) + 60 : 0;
  const x0 = placed.length ? Math.min(...placed.map((n) => n.x)) : 0, cols = 4;
  todo.forEach((n, i) => { n.x = x0 + (i % cols) * (n.w + 40); n.y = y0 + Math.floor(i / cols) * 260; });
  renderCards();
  return true;
}

// --- edges -------------------------------------------------------------------------
function rectOf(id, depth = 0) {
  const n = bd.nodes.get(id); if (!n || depth > 30) return null;
  if (n.grp === "open" && isFrame(id)) return frameRect(id, depth);
  const el = cardEl(id); if (!el) return null;
  return { x: n.x, y: n.y, w: el.offsetWidth, h: el.offsetHeight };
}
function clip(r, tx, ty) {   // point where the segment from the centre of r towards (tx, ty) leaves r
  const cx = r.x + r.w / 2, cy = r.y + r.h / 2, dx = tx - cx, dy = ty - cy;
  if (!dx && !dy) return [cx, cy];
  const s = Math.min(dx ? (r.w / 2 + 6) / Math.abs(dx) : Infinity, dy ? (r.h / 2 + 6) / Math.abs(dy) : Infinity);
  return [cx + dx * Math.min(s, 1), cy + dy * Math.min(s, 1)];
}
// references: markdown links between notes ([text](path/to/note.md)), drawn dashed; computed from
// the texts (edit the text to remove one), at most one per pair, none where a drawn link exists
function linkPaths(text, base) {
  const out = [];
  for (const m of String(text || "").matchAll(/(?<!!)\[[^\]]*\]\(([^)\s]+)\)/g)) { const p = mdNotePath(m[1], base); if (p != null) out.push(p); }
  return out;
}
function noteRefs() {
  const byPath = new Map([...bd.nodes.values()].map((n) => [n.path, n.id]));
  const pair = (a, b) => [a, b].sort().join("\u0000"), seen = new Set(bd.edges.map((e) => pair(e.from, e.to))), out = [];
  for (const n of bd.nodes.values()) for (const p of linkPaths(n.text, nodeBase(n))) {
    const to = byPath.get(p); if (!to || to === n.id || seen.has(pair(n.id, to))) continue;
    seen.add(pair(n.id, to)); out.push({ from: n.id, to });
  }
  return out;
}
function showNode(id) {   // select a card, bring it into view and open its note
  if (!bd.lay.shown.has(id)) goLevel(ancestors(id).find((a) => bd.nodes.get(a).grp === "closed") ?? null);
  select("node", id);
  const r = rectOf(id), W = bdui.canvas.clientWidth, H = bdui.canvas.clientHeight, v = bd.view;
  if (r) {
    const x = r.x * v.k + v.x, y = r.y * v.k + v.y;
    if (x < 0 || y < 0 || x + r.w * v.k > W || y + r.h * v.k > H) {
      bd.view = { ...v, x: W / 2 - (r.x + r.w / 2) * v.k, y: H / 3 - (r.y + r.h / 2) * v.k }; applyView();
    }
  }
  openEditor(id);
}
async function openNoteLink(path) {
  let r;
  try { r = await api("link", { path }); } catch (e) { alert(`No note at ${path}`); return; }
  const onBoard = !$("board").classList.contains("hidden");
  if (onBoard && bd.nodes.has(r.node)) return showNode(r.node);
  if (onBoard && !r.experiment) { bd.pending = r.node; return openBoard(); }
  if (r.experiment && !onBoard) { location.hash = encodeURIComponent(r.experiment); return; }
  if (r.experiment) { if (!bd.dirty || closeEditor()) { closeEditor(true); location.hash = encodeURIComponent(r.experiment); } return; }
  bd.pending = r.node; location.hash = BOARD;   // an extra note, from an experiment page: the board
}
document.addEventListener("click", (e) => {
  const a = e.target.closest?.("a[data-note]"); if (!a) return;
  e.preventDefault(); e.stopPropagation(); openNoteLink(a.dataset.note);
}, true);

function drawEdges() {
  if (!bd.lay) return;
  drawFrames();
  // links to notes inside a closed group end at its card; links inside one card are not drawn
  const seen = new Set(), ends = (e) => {
    const a = rep(e.from), b = rep(e.to); if (!a || !b || a === b) return null;
    return [a, b, a === e.from && b === e.to];
  };
  const seg = (a, b) => {
    const p = rectOf(a), q = rectOf(b); if (!p || !q) return null;
    const [x1, y1] = clip(p, q.x + q.w / 2, q.y + q.h / 2), [x2, y2] = clip(q, p.x + p.w / 2, p.y + p.h / 2);
    return [x1, y1, x2, y2];
  };
  const once = (a, b, kind) => { const k = `${kind}${[a, b].sort().join("\u0000")}`; if (seen.has(k)) return false; seen.add(k); return true; };
  bdui.edges.innerHTML = noteRefs().map((e) => {
    const r = ends(e); if (!r || !once(r[0], r[1], "r")) return "";
    const p = seg(r[0], r[1]); if (!p) return "";
    return `<g class="bref"><path class="line" d="M${p[0]},${p[1]} L${p[2]},${p[3]}"/></g>`;
  }).join("") + bd.edges.map((e) => {
    const r = ends(e); if (!r) return "";
    const p = seg(r[0], r[1]); if (!p) return "";
    const [x1, y1, x2, y2] = p;
    if (!r[2]) return once(r[0], r[1], "e") ? `<g class="bedge proxy"><path class="line" d="M${x1},${y1} L${x2},${y2}"/></g>` : "";
    const sel = bd.sel?.type === "edge" && bd.sel.id === e.id ? " sel" : "", d = `M${x1},${y1} L${x2},${y2}`;
    return `<g class="bedge${sel}" data-e="${esc(e.id)}"><path class="hit" d="${d}"/><path class="line" d="${d}"/>` +
      (e.label ? `<text x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2}">${esc(e.label)}</text>` : "") + `</g>`;
  }).join("");
}

// --- view ------------------------------------------------------------------------
function applyView() {
  const v = bd.view; bdui.world.style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.k})`;
  bdui.canvas.style.backgroundPosition = `${v.x}px ${v.y}px`; bdui.canvas.style.backgroundSize = `${24 * v.k}px ${24 * v.k}px`;
  localStorage.setItem("realax.boardView", JSON.stringify(v));
}
function toWorld(e) {
  const r = bdui.canvas.getBoundingClientRect(), v = bd.view;
  return [(e.clientX - r.left - v.x) / v.k, (e.clientY - r.top - v.y) / v.k];
}
function zoomAt(cx, cy, f) {
  const v = bd.view, k = Math.min(2.5, Math.max(0.15, v.k * f));
  v.x = cx - (cx - v.x) * k / v.k; v.y = cy - (cy - v.y) * k / v.k; v.k = k; applyView();
}
function fit() {
  const rs = [...(bd.lay?.shown ?? [])].map((id) => rectOf(id)).filter(Boolean); if (!rs.length) { bd.view = { x: 40, y: 40, k: 1 }; return applyView(); }
  const x0 = Math.min(...rs.map((r) => r.x)), y0 = Math.min(...rs.map((r) => r.y));
  const x1 = Math.max(...rs.map((r) => r.x + r.w)), y1 = Math.max(...rs.map((r) => r.y + r.h));
  const W = bdui.canvas.clientWidth, H = bdui.canvas.clientHeight, pad = 40;
  const k = Math.min(1.2, Math.max(0.15, Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1))));
  bd.view = { k, x: (W - (x1 - x0) * k) / 2 - x0 * k, y: (H - (y1 - y0) * k) / 2 - y0 * k }; applyView();
}

// --- saving ----------------------------------------------------------------------
function saveLayout() {
  clearTimeout(bd.saveTimer);
  bd.saveTimer = setTimeout(async () => {
    const nodes = {}; for (const [id, n] of bd.nodes) nodes[id] = { x: n.x, y: n.y, w: n.w, h: n.h ?? null, c: n.c ?? null, g: n.g ?? null, grp: n.grp ?? null, f: n.f ?? null };
    try { await api("board/layout", {}, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ nodes, edges: bd.edges }) }); }
    catch (e) { $("bdinfo").textContent = `layout not saved: ${e.message}`; }
  }, 300);
}
const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

async function addNote(x, y) {
  const r = bdui.canvas.getBoundingClientRect(), v = bd.view;
  const g = x == null ? bd.level : frameAt(x + 140, y + 30) ?? bd.level;   // in the frame clicked, or the group shown
  if (x == null) { x = (r.width / 2 - v.x) / v.k - 140; y = (r.height / 2 - v.y) / v.k - 60; }
  let n;
  try { n = await api("board/note", {}, json("POST", { title: "New note", x, y, g })); }
  catch (e) { $("bdinfo").textContent = `note not created: ${e.message}`; return; }
  bd.data.nodes.push(n); bd.nodes.set(n.id, n); renderCards(); drawEdges(); info();
  select("node", n.id); openEditor(n.id);
}
async function addExperiment(exp) {   // an experiment without a note: on the board, its note written later
  const r = bdui.canvas.getBoundingClientRect(), v = bd.view;
  const n = { id: `exp:${exp}`, kind: "exp", key: exp, experiment: exp, title: exp, exists: false, text: "", status: null,
    path: "", w: 280, x: (r.width / 2 - v.x) / v.k - 140, y: (r.height / 2 - v.y) / v.k - 60,
    summary: { n_runs: 0, n_done: 0, n_failed: 0, n_running: 0, n_started: 0 } };
  try { await api("board/layout", {}, json("PUT", { nodes: { [n.id]: { x: n.x, y: n.y, w: n.w, g: bd.level } } })); }
  catch (e) { $("bdinfo").textContent = `not added: ${e.message}`; return; }
  await openBoard();   // the server fills in the summary and the note path
  select("node", n.id);
}
async function removeSelected() {
  const s = bd.sel; if (!s) return;
  if (s.type === "edge") { bd.edges = bd.edges.filter((e) => e.id !== s.id); bd.sel = null; drawEdges(); saveLayout(); return info(); }
  const n = bd.nodes.get(s.id); if (!n) return;
  if (n.kind === "note") {
    if (!confirm(`Delete the ${isGroup(n) ? "group" : "note"} "${n.title}" (${n.path})?${isGroup(n) ? " Its notes are kept (one level up)." : ""}`)) return;
    try { await api("board/note", { id: n.key }, { method: "DELETE" }); } catch (e) { return alert(e.message); }
    if (bd.editing === n.id) closeEditor(true);
  } else if (n.exists) {
    return alert("Experiment notes stay on the board: empty the note to delete it.");
  } else {
    await api("board/layout", {}, json("PUT", { nodes: { [n.id]: { remove: true } }, edges: bd.edges.filter((e) => e.from !== n.id && e.to !== n.id) }));
  }
  bd.sel = null; openBoard();
}
function select(type, id) {
  bd.sel = type ? { type, id } : null; bd.multi.clear();
  bdui.cards.querySelectorAll(".bcard.sel, .bcard.msel").forEach((el) => el.classList.remove("sel", "msel"));
  if (type === "node") cardEl(id)?.classList.add("sel");
  drawEdges(); showSwatches();
}

// --- editor ------------------------------------------------------------------------
function openEditor(id, force = false) {
  if (bd.editing && bd.editing !== id && !closeEditor()) return;
  if (force) closeEditor(true);
  const n = bd.nodes.get(id); if (!n) return;
  bd.editing = id; bd.dirty = false;
  const text = n.exists ? n.text : `# ${n.title}\n\n**Status:** planned\n\n## Question\n\n\n## Setup\n\n\n## Results\n\n\n## Conclusions\n`;
  bdui.panel.innerHTML = `<div class="bphead"><b>${esc(n.title)}</b><span class="muted small">${esc(n.path || "")}</span></div>` +
    `<textarea id="bdtext" spellcheck="true" placeholder="Markdown. Paste or drop images here."></textarea><div class="bpbar"><span id="bdmsg" class="small muted"></span>` +
    `<button id="bdlink" title="Insert a link to another note or experiment (drawn on the board)">Link…</button>` +
    `<button id="bdimg" title="Insert an image: a run figure, a saved plot or an upload">Image…</button>` +
    (/\/api\/plot\.svg\?/.test(n.text) ? `<button id="bdeditplot" title="Open this card's plot in the plot tool (then: Update card)">Edit plot</button>` : "") +
    (n.kind === "exp" ? `<button data-open="${esc(n.experiment)}">Open experiment</button>` : `<button id="bddelete" title="Delete this note">Delete</button>`) +
    `<button id="bdclose" title="Close (esc)">Close</button><button id="bdsave" class="primary" title="⌘/ctrl-S">Save</button></div>` +
    `<div class="bpbar"><span class="small muted">text size</span><span class="fontctl"><button data-cf="-1" title="Smaller text on this card">A−</button>` +
      `<button data-cf="1" title="Larger text on this card">A+</button></span><span id="bdcardfont" class="small muted">${Math.round((n.f || 1) * 100)}%</span></div>` +
    (n.kind === "note" ? `<div class="bpbar"><span class="small muted">colour</span><span id="bdpanelcolors" class="swatches">${swatches(n.c, "data-pc")}</span>` +
      (isGroup(n) ? `<span class="spacer"></span><span class="small muted">group:</span><button data-mode="${esc(n.id)}">${n.grp === "open" ? "Collapse to a card" : "Expand to a frame"}</button>` +
        `<button id="bdungroup" title="The notes go up one level; this note stays, as a plain note">Ungroup</button>` : "") + `</div>` : "") +
    `<div class="bppreview md" id="bdpreview"></div>`;
  bdui.panel.classList.remove("hidden");
  const ta = $("bdtext"), base = nodeBase(n); ta.value = text; $("bdpreview").innerHTML = markdown(text, base); ta.focus();
  ta.addEventListener("input", () => { bd.dirty = true; $("bdpreview").innerHTML = markdown(ta.value, base); $("bdmsg").textContent = "unsaved"; });
  enableImagePaste(ta, base, $("bdmsg"));
}
function closeEditor(force = false) {
  if (!force && bd.dirty && !confirm("The note has unsaved changes. Discard them?")) return false;
  bd.editing = null; bd.dirty = false; bdui.panel.classList.add("hidden"); bdui.panel.innerHTML = ""; return true;
}
async function saveEditor() {
  const n = bd.nodes.get(bd.editing); if (!n) return;
  const text = $("bdtext").value;
  try {
    if (n.kind === "exp") {
      const r = await api("note", { path: n.experiment }, json("PUT", { text, modified: n.modified }));
      Object.assign(n, { text: r.text, exists: r.exists, status: r.status, modified: r.modified, path: r.path });
    } else {
      const r = await api("board/note", { id: n.key }, json("PUT", { text, modified: n.modified }));
      Object.assign(n, { text: r.text, exists: true, status: r.status, modified: r.modified, title: r.title });
    }
  } catch (e) {
    $("bdmsg").textContent = e.status === 409 ? "changed on disk: copy your text, close and reopen" : `not saved: ${e.message}`;
    $("bdmsg").className = "small st-failed"; return;
  }
  bd.dirty = false; $("bdmsg").textContent = "saved"; $("bdmsg").className = "small muted";
  if (n.kind === "exp" && !n.exists) { closeEditor(true); return openBoard(); }   // emptied: the note is gone
  rerenderCard(n.id); bdui.panel.querySelector(".bphead b").textContent = n.title;
  const paths = new Set([...bd.nodes.values()].map((x) => x.path));
  if (linkPaths(n.text, nodeBase(n)).some((p) => !paths.has(p))) return openBoard();   // a new experiment referred to
  drawEdges(); info();
}

// --- pointer -------------------------------------------------------------------------
function itemAt(x, y) {   // the card or frame (by its header) under a screen point: [element, id]
  const t = document.elementFromPoint(x, y), el = t?.closest(".bcard") || t?.closest(".bfhead")?.parentElement;
  return el ? [el, el.dataset.id] : [null, null];
}
function startDrag(id, e) {   // a card, or a frame (and its notes); its old frames keep their extent meanwhile
  const n = bd.nodes.get(id), [x, y] = toWorld(e), frame = isFrame(id);
  const moving = frame ? [id, ...descendants(id)] : [id];
  const frozen = new Map(ancestors(id).filter(isFrame).map((a) => [a, frameRect(a)]));
  bd.drag = { id, x, y, moved: false, frame, frozen, start: new Map(moving.map((m) => [m, [bd.nodes.get(m).x, bd.nodes.get(m).y]])),
    exclude: frame ? [id, ...descendants(id)] : [id] };
  select("node", n.id);
}
function dropTarget() {   // the frame the dragged item is over (by its centre)
  const r = rectOf(bd.drag.id); if (!r) return null;
  return frameAt(r.x + r.w / 2, r.y + Math.min(r.h / 2, 40), bd.drag.exclude);
}
bdui.canvas.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || e.target.closest("a, button")) return;
  const card = e.target.closest(".bcard"), head = e.target.closest(".bfhead"), edge = e.target.closest(".bedge:not(.proxy)");
  const item = card || head?.parentElement;
  if (item && e.shiftKey) { toggleMulti(item.dataset.id); e.preventDefault(); return; }
  if (head && e.target.closest(".bchandle")) {
    const [x, y] = toWorld(e); bd.link = { from: item.dataset.id, x, y };
  } else if (head) {
    startDrag(item.dataset.id, e);
  } else if (card && e.target.closest(".bcresize")) {
    const n = bd.nodes.get(card.dataset.id);
    select("node", n.id); bd.resize = { id: n.id, sx: e.clientX, sy: e.clientY, w: card.offsetWidth, h: card.offsetHeight };
  } else if (card && e.target.closest(".bchandle")) {
    const [x, y] = toWorld(e); bd.link = { from: card.dataset.id, x, y };
  } else if (card) {
    startDrag(card.dataset.id, e);
  } else if (edge) {
    select("edge", edge.dataset.e); return;
  } else {
    select(null); bd.pan = { sx: e.clientX, sy: e.clientY, vx: bd.view.x, vy: bd.view.y };
  }
  bdui.canvas.setPointerCapture(e.pointerId); e.preventDefault();
});
bdui.canvas.addEventListener("pointermove", (e) => {
  if (bd.resize) {
    const r = bd.resize, n = bd.nodes.get(r.id), el = cardEl(r.id), k = bd.view.k;
    n.w = Math.max(160, Math.round(r.w + (e.clientX - r.sx) / k)); n.h = Math.max(70, Math.round(r.h + (e.clientY - r.sy) / k));
    el.style.width = `${n.w}px`; el.style.height = `${n.h}px`; el.classList.add("sized"); r.moved = true; drawEdges();
  } else if (bd.drag) {
    const [x, y] = toWorld(e), dx = Math.round(x - bd.drag.x), dy = Math.round(y - bd.drag.y);
    for (const [id, [x0, y0]] of bd.drag.start) {
      const n = bd.nodes.get(id); n.x = x0 + dx; n.y = y0 + dy;
      const el = cardEl(id); if (el) { el.style.left = `${n.x}px`; el.style.top = `${n.y}px`; }
    }
    bd.drag.moved = true;
    const t = dropTarget(); bd.dropOn = t !== groupOf(bd.drag.id) ? t : null; drawEdges();
  } else if (bd.pan) {
    bd.view.x = bd.pan.vx + e.clientX - bd.pan.sx; bd.view.y = bd.pan.vy + e.clientY - bd.pan.sy; applyView();
  } else if (bd.link) {
    const [x, y] = toWorld(e), r = rectOf(bd.link.from), [x1, y1] = clip(r, x, y);
    bdui.temp.setAttribute("d", `M${x1},${y1} L${x},${y}`);
    document.querySelectorAll(".bcard.target, .bframe.target").forEach((c) => c.classList.remove("target"));
    const [over, id] = itemAt(e.clientX, e.clientY);
    if (over && id !== bd.link.from) over.classList.add("target");
  }
});
bdui.canvas.addEventListener("pointerup", (e) => {
  if (bd.drag) {   // dropped in a frame: joins its group; out of its frame: leaves it
    const drag = bd.drag, n = bd.nodes.get(drag.id), to = drag.moved ? dropTarget() ?? bd.level : undefined;
    bd.drag = null; bd.dropOn = null;
    if (to !== undefined && to !== (groupOf(n.id) ?? null)) { n.g = to; renderCards(); select("node", n.id); }
    drawEdges();
    if (drag.moved) saveLayout();
  }
  if (bd.resize?.moved) saveLayout();
  if (bd.link) {
    const [over, to] = itemAt(e.clientX, e.clientY), from = bd.link.from;
    bdui.temp.setAttribute("d", ""); document.querySelectorAll(".bcard.target, .bframe.target").forEach((c) => c.classList.remove("target"));
    // links are undirected: one per pair of notes
    if (over && to !== from && !bd.edges.some((x) => (x.from === from && x.to === to) || (x.from === to && x.to === from))) {
      const edge = { id: rid(), from, to, label: "" };
      bd.edges.push(edge); select("edge", edge.id); saveLayout(); info();
    }
  }
  bd.drag = bd.pan = bd.link = bd.resize = null;
});
bdui.canvas.addEventListener("dblclick", (e) => {
  // what is under the pointer: the canvas captures the pointer on pointerdown (to drag), and
  // browsers then send the click / dblclick to the canvas instead of the card
  const t = document.elementFromPoint(e.clientX, e.clientY) || e.target;
  if (!bdui.canvas.contains(t) || t.closest("a, button")) return;
  const card = t.closest(".bcard"), edge = t.closest(".bedge:not(.proxy)"), head = t.closest(".bfhead");
  if (head) return openEditor(head.parentElement.dataset.id);
  if (card && isGroup(bd.nodes.get(card.dataset.id)) && !t.closest(".bcresize")) return goLevel(card.dataset.id);
  if (card && t.closest(".bcresize")) {   // back to the automatic height
    const n = bd.nodes.get(card.dataset.id); n.h = null; card.style.height = ""; card.classList.remove("sized"); drawEdges(); return saveLayout();
  }
  if (card) return openEditor(card.dataset.id);
  if (edge) {
    const x = bd.edges.find((y) => y.id === edge.dataset.e), label = prompt("Label of the link (empty: none)", x.label);
    if (label != null) { x.label = label.trim(); drawEdges(); saveLayout(); }
    return;
  }
  const [x, y] = toWorld(e); addNote(x - 140, y - 30);
});
bdui.canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = bdui.canvas.getBoundingClientRect();
  if (e.ctrlKey || e.metaKey) zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * 0.01));
  else { bd.view.x -= e.deltaX; bd.view.y -= e.deltaY; applyView(); }
}, { passive: false });

// --- buttons and keys ------------------------------------------------------------------
$("bdback").addEventListener("click", () => { location.hash = encodeURIComponent(st.path); });
$("bboard").addEventListener("click", () => { location.hash = BOARD; });
$("bdadd").addEventListener("click", () => addNote());
$("bdgroup").addEventListener("click", () => makeGroup());
$("bdplot").addEventListener("click", () => { if (!bd.dirty || closeEditor()) { closeEditor(true); location.hash = PLOT; } });
$("bdfontdown").addEventListener("click", () => boardFont(-1));
$("bdfontup").addEventListener("click", () => boardFont(1));
$("bdaddimg").addEventListener("click", async () => {
  const x = await pickImage({ base: bd.data?.path ?? null }); if (x) addImageNote(x);
});
// A card that is only an image (a run figure, a live plot or an upload), at (x, y) or the centre.
async function addImageNote({ src, alt }, x, y) {
  const r = bdui.canvas.getBoundingClientRect(), v = bd.view;
  let n;
  const g = x == null ? bd.level : frameAt(x + 180, y + 120) ?? bd.level;
  if (x == null) { x = (r.width / 2 - v.x) / v.k - 180; y = (r.height / 2 - v.y) / v.k - 120; }
  try { n = await api("board/note", {}, json("POST", { title: alt || "image", text: `![${alt || ""}](${src})\n`, x, y, w: 360, g })); }
  catch (e) { $("bdinfo").textContent = `image not added: ${e.message}`; return; }
  bd.data.nodes.push(n); bd.nodes.set(n.id, n); renderCards(); drawEdges(); info(); select("node", n.id);
}
async function dropImages(files, x, y) {
  for (const [i, f] of files.entries()) {
    try {
      $("bdinfo").textContent = "uploading…";
      const img = await uploadImage(f);
      await addImageNote({ src: imageRef(img, bd.data.path), alt: (f.name || "image").replace(/\.\w+$/, "") }, x == null ? null : x + 30 * i, y == null ? null : y + 30 * i);
    } catch (e) { $("bdinfo").textContent = `upload failed: ${e.message}`; }
  }
}
bdui.canvas.addEventListener("dragover", (e) => { if ([...(e.dataTransfer?.items || [])].some((i) => i.kind === "file")) e.preventDefault(); });
bdui.canvas.addEventListener("drop", (e) => {
  const files = imageFiles(e.dataTransfer); if (!files.length) return;
  e.preventDefault(); const [x, y] = toWorld(e); dropImages(files, x - 180, y - 120);
});
document.addEventListener("paste", (e) => {   // an image pasted on the board (not in the editor): a new image card
  if ($("board").classList.contains("hidden") || e.target.closest?.("textarea, input") || document.querySelector(".modal")) return;
  const files = [...(e.clipboardData?.items || [])].filter((i) => i.kind === "file").map((i) => i.getAsFile()).filter(isImageFile);
  if (files.length) { e.preventDefault(); dropImages(files); }
});
bdui.cards.addEventListener("load", () => { clearTimeout(bd.imgTimer); bd.imgTimer = setTimeout(drawEdges, 50); }, true);   // images change card heights
$("bdfit").addEventListener("click", fit);
$("bdrefresh").addEventListener("click", () => openBoard(true));
$("bdexp").addEventListener("change", (e) => { if (e.target.value) addExperiment(e.target.value); e.target.value = ""; });
$("board").addEventListener("click", (e) => {
  const o = e.target.closest("[data-open]"); if (o) { e.preventDefault(); if (!bd.dirty || closeEditor()) { closeEditor(true); location.hash = encodeURIComponent(o.dataset.open); } return; }
  const sw = e.target.closest("[data-c], [data-pc]");
  if (sw) return setColor(sw.dataset.c !== undefined ? bd.sel?.id : bd.editing, sw.dataset.c ?? sw.dataset.pc);
  const lv = e.target.closest("[data-level]"); if (lv) { e.preventDefault(); return goLevel(lv.dataset.level); }
  const en = e.target.closest("[data-enter]"); if (en) { e.preventDefault(); return goLevel(en.dataset.enter); }
  const md = e.target.closest("[data-mode]");
  if (md) { e.preventDefault(); const n = bd.nodes.get(md.dataset.mode); setMode(n.id, n.grp === "open" ? "closed" : "open"); if (bd.editing === n.id) openEditor(n.id, !bd.dirty); return; }
  const ed = e.target.closest("[data-edit]"); if (ed) { e.preventDefault(); return openEditor(ed.dataset.edit); }
  if (e.target.id === "bdungroup") return ungroup(bd.editing);
  if (e.target.id === "bdeditplot") {
    const n = bd.nodes.get(bd.editing), m = n.text.match(/\/api\/plot\.svg\?([^)\s]*)/);
    if (m && (!bd.dirty || closeEditor())) { closeEditor(true); openPlotTool(plotSpec(new URLSearchParams(m[1].replace(/&amp;/g, "&"))), n.id); }
    return;
  }
  const cf = e.target.closest("[data-cf]"); if (cf) return cardFont(bd.editing, Number(cf.dataset.cf));
  if (e.target.id === "bdsave") return saveEditor();
  if (e.target.id === "bdlink") {
    const n = bd.nodes.get(bd.editing);
    return pickNote(nodeBase(n), n.path).then((x) => { if (x) insertAtCursor($("bdtext"), x, true); });
  }
  if (e.target.id === "bdimg") {
    const n = bd.nodes.get(bd.editing), ta = $("bdtext");
    return pickImage({ base: nodeBase(n), path: n.kind === "exp" ? n.experiment : "" }).then((x) => { if (x) insertAtCursor(ta, `![${x.alt}](${x.src})`); });
  }
  if (e.target.id === "bdclose") return closeEditor();
  if (e.target.id === "bddelete") { bd.sel = { type: "node", id: bd.editing }; return removeSelected(); }
});
document.addEventListener("keydown", (e) => {
  if ($("board").classList.contains("hidden")) return;
  if (bd.editing && (e.metaKey || e.ctrlKey) && e.key === "s") { e.preventDefault(); return saveEditor(); }
  if (e.key === "Escape") {
    if (bd.editing) return closeEditor();
    if (bd.sel || bd.multi.size) return select(null);
    if (bd.level) return levelUp();
    return;
  }
  if (e.target.matches("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); removeSelected(); }
  else if (e.key === "n") { e.preventDefault(); addNote(); }
  else if (e.key === "g") { e.preventDefault(); makeGroup(); }
  else if (e.key === "f") fit();
  else if (e.key === "Enter" && bd.sel?.type === "node") { e.preventDefault(); openEditor(bd.sel.id); }
  else if (e.key === "+" || e.key === "=") { const r = bdui.canvas.getBoundingClientRect(); zoomAt(r.width / 2, r.height / 2, 1.2); }
  else if (e.key === "-") { const r = bdui.canvas.getBoundingClientRect(); zoomAt(r.width / 2, r.height / 2, 1 / 1.2); }
}, true);
window.addEventListener("resize", () => { if (!$("board").classList.contains("hidden")) drawEdges(); });
