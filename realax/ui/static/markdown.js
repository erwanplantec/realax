// Small markdown renderer for the notes (no dependency): headings, paragraphs, lists (and task
// lists), block quotes, fenced code, rules, tables, `code`, **bold**, *italic*, ~~strike~~, links,
// images. The text is escaped first: a note cannot inject HTML.
// markdown(text, base): `base` is the folder of the note, relative to the project root. Relative
// image paths are relative to it (as in any markdown viewer) and served by /project/<path>;
// absolute ones (/api/plot.svg?..., /files/...) and http(s) URLs are kept. Links to other notes,
// [text](relative/path.md), become <a data-note="<path from the project root>"> (opened by the page).
"use strict";
let MD_BASE = null;
function mdUrl(src) {
  if (/^\/api\/plot\.svg(\?|$)/.test(src)) {   // live plots: drawn in the theme of the page
    const [path, query = ""] = src.replace(/&amp;/g, "&").split("?"), q = new URLSearchParams(query);
    q.set("theme", (typeof document !== "undefined" && document.documentElement.dataset.theme) || "dark");
    return mdEsc(`${path}?${q}`);
  }
  if (/^(https?:|data:image\/|\/)/i.test(src)) return src;
  if (/^[a-z][\w+.-]*:/i.test(src)) return null;   // javascript: and other schemes
  return "/project/" + mdJoin(MD_BASE, src);
}
function mdJoin(base, rel) {   // base folder + relative path, ".." resolved
  const out = [];
  for (const p of [...(base ? base.split("/") : []), ...rel.split("/")]) {
    if (p === "..") out.pop(); else if (p && p !== ".") out.push(p);
  }
  return out.join("/");
}
const MD_NOTE = /^(?![a-z][\w+.-]*:|\/|#)[^?#]*\.md(#.*)?$/i;   // a relative link to a note file
function mdNotePath(url, base) {   // project path of a note link, else null
  if (!MD_NOTE.test(url)) return null;
  let p = url.split("#")[0]; try { p = decodeURIComponent(p); } catch {}
  return mdJoin(base, p);
}
const mdEsc = (x) => String(x ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function mdInline(s) {
  const codes = [], html = [];   // placeholders: code spans, and the generated tags (their urls are not markdown)
  const keep = (h) => `\u0001${html.push(h) - 1}\u0001`;
  s = mdEsc(s).replace(/`([^`]+)`/g, (_, c) => `\u0000${codes.push(c) - 1}\u0000`);
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (m, alt, src) => {
    const url = mdUrl(src);
    return url ? keep(`<img src="${url}" alt="${alt}" title="${alt}" loading="lazy">`) : m;
  });
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (m, text, url) =>
    MD_BASE != null && mdNotePath(url.replace(/&amp;/g, "&"), MD_BASE) != null
      ? `${keep(`<a href="#" class="notelink" data-note="${mdEsc(mdNotePath(url.replace(/&amp;/g, "&"), MD_BASE))}" title="Open the note">`)}${text}${keep("</a>")}` :
    /^(https?:|mailto:|#|\/|\.{0,2}\/|[\w.-]+(\/|$))/i.test(url) && !/^javascript:/i.test(url)
      ? `${keep(`<a href="${url}" target="_blank" rel="noopener">`)}${text}${keep("</a>")}` : m)
    .replace(/(^|[\s(])(https?:\/\/[^\s<)\u0001]+)/g, (_, pre, url) => `${pre}${keep(`<a href="${url}" target="_blank" rel="noopener">${url}</a>`)}`)
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/__([^_]+)__/g, "<b>$1</b>")
    .replace(/(^|[^*\w])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>").replace(/(^|[^_\w])_([^_\s][^_]*)_(?!\w)/g, "$1<i>$2</i>")
    .replace(/~~([^~]+)~~/g, "<s>$1</s>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[i]}</code>`).replace(/\u0001(\d+)\u0001/g, (_, i) => html[i]);
}

function markdown(text, base) {
  if (base === undefined) return mdRender(text);
  const prev = MD_BASE; MD_BASE = base;
  try { return mdRender(text); } finally { MD_BASE = prev; }
}

function mdRender(text) {
  const lines = String(text ?? "").replace(/\r\n?/g, "\n").split("\n"), out = [];
  let i = 0;
  const isTableSep = (l) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => mdInline(c.trim()));
  while (i < lines.length) {
    const l = lines[i];
    if (/^\s*$/.test(l)) { i++; continue; }
    let m;
    if ((m = l.match(/^\s*(```|~~~)(.*)$/))) {   // fenced code
      const fence = m[1], body = [];
      for (i++; i < lines.length && !lines[i].trim().startsWith(fence); i++) body.push(lines[i]);
      i++; out.push(`<pre><code>${mdEsc(body.join("\n"))}</code></pre>`); continue;
    }
    if ((m = l.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/))) { out.push(`<h${m[1].length}>${mdInline(m[2])}</h${m[1].length}>`); i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { out.push("<hr>"); i++; continue; }
    if (/^\s*>/.test(l)) {
      const body = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) body.push(lines[i].replace(/^\s*>\s?/, ""));
      out.push(`<blockquote>${mdRender(body.join("\n"))}</blockquote>`); continue;
    }
    if (l.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const head = cells(l), rows = [];
      for (i += 2; i < lines.length && lines[i].includes("|") && lines[i].trim(); i++) rows.push(cells(lines[i]));
      out.push(`<table><tr>${head.map((c) => `<th>${c}</th>`).join("")}</tr>` +
        rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("") + `</table>`);
      continue;
    }
    if ((m = l.match(/^(\s*)([-*+]|\d+[.)])\s+/))) {   // list (nested by indentation)
      const ordered = /\d/.test(m[2]), items = [], base = m[1].length;
      while (i < lines.length) {
        const li = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
        if (li && li[1].length <= base + 1 && /\d/.test(li[2]) === ordered) { items.push([li[3]]); i++; continue; }
        if (items.length && /^\s+\S/.test(lines[i]) && !/^\s*$/.test(lines[i])) { items.at(-1).push(lines[i].slice(Math.min(base + 2, lines[i].search(/\S/)))); i++; continue; }
        break;
      }
      out.push(`<${ordered ? "ol" : "ul"}>` + items.map(([first, ...rest]) => {
        const task = first.match(/^\[([ xX])\]\s+(.*)$/);
        const head = task ? `${task[1] === " " ? "☐" : "☑"} ${mdInline(task[2])}` : mdInline(first);
        return `<li${task ? ' class="task"' : ""}>${head}${rest.length ? mdRender(rest.join("\n")) : ""}</li>`;
      }).join("") + `</${ordered ? "ol" : "ul"}>`);
      continue;
    }
    const para = [];
    for (; i < lines.length && lines[i].trim() && !/^(#{1,6}\s|\s*(```|~~~)|\s*>|\s*([-*+]|\d+[.)])\s)/.test(lines[i]); i++) para.push(lines[i].trim());
    out.push(`<p>${para.map(mdInline).join("<br>")}</p>`);
  }
  return out.join("\n");
}
