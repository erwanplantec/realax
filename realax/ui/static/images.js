// Images in the notes (shared by app.js and board.js): the image picker (figures of the runs, live
// plots saved by the plot tool, uploads) and the uploads of pasted / dropped images (saved in <board>/assets/).
// A note refers to an image by a path relative to its own folder (as in any markdown viewer), or
// by an absolute url (/api/plot.svg?..., /files/... when data/ is outside the project).
"use strict";
const dirOf = (p) => (p || "").split("/").slice(0, -1).join("/");
function relPath(fromDir, to) {   // both relative to the project root
  const a = fromDir ? fromDir.split("/") : [], b = to.split("/");
  let i = 0; while (i < a.length && i < b.length - 1 && a[i] === b[i]) i++;
  return [...Array(a.length - i).fill(".."), ...b.slice(i)].join("/") || ".";
}
const imageRef = (img, base) => (img.path != null && base != null ? relPath(base, img.path) : img.url);
const isImageFile = (f) => f && /^image\/(png|jpe?g|gif|svg\+xml|webp)$/.test(f.type);

async function uploadImage(file) {
  const ext = { "image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/svg+xml": ".svg", "image/webp": ".webp" }[file.type] || ".png";
  const name = file.name && /\.\w+$/.test(file.name) ? file.name : `pasted${ext}`;
  const res = await fetch(`/api/board/asset?${new URLSearchParams({ name })}`, { method: "POST", body: file });
  const j = await res.json(); if (!res.ok) throw new Error(j.error || res.statusText);
  return j;   // {path, url}
}
function imageFiles(dt) { return [...(dt?.files || [])].filter(isImageFile); }

// Insert text at the cursor of a textarea (and tell its listeners).
function insertAtCursor(ta, text, inline = false) {   // on its own line, or (inline) where the cursor is
  const s = ta.selectionStart ?? ta.value.length, e = ta.selectionEnd ?? s;
  const before = ta.value.slice(0, s), pre = !inline && before && !before.endsWith("\n") ? "\n" : "", post = inline ? "" : "\n";
  ta.value = before + pre + text + post + ta.value.slice(e);
  ta.selectionStart = ta.selectionEnd = s + pre.length + text.length + post.length;
  ta.dispatchEvent(new Event("input")); ta.focus();
}
// Paste or drop images into a note's textarea: uploaded, then linked at the cursor.
function enableImagePaste(ta, base, msg) {
  const handle = async (files, e) => {
    if (!files.length) return; e.preventDefault();
    for (const f of files) {
      try { if (msg) msg.textContent = "uploading…"; const img = await uploadImage(f); insertAtCursor(ta, `![${(f.name || "image").replace(/\.\w+$/, "")}](${imageRef(img, base)})`); if (msg) msg.textContent = "image added"; }
      catch (err) { if (msg) msg.textContent = `upload failed: ${err.message}`; }
    }
  };
  ta.addEventListener("paste", (e) => handle([...(e.clipboardData?.items || [])].filter((i) => i.kind === "file").map((i) => i.getAsFile()).filter(isImageFile), e));
  ta.addEventListener("dragover", (e) => { if ([...(e.dataTransfer?.items || [])].some((i) => i.kind === "file")) e.preventDefault(); });
  ta.addEventListener("drop", (e) => handle(imageFiles(e.dataTransfer), e));
}

// --- picker ----------------------------------------------------------------------
// pickImage({base, path}) -> Promise<{src, alt} | null>; base: folder of the note (relative refs).
function pickImage({ base = null, path = "" } = {}) {
  return new Promise((resolve) => {
    const box = document.createElement("div"); box.className = "modal";
    box.innerHTML = `<div class="mpanel"><div class="mhead"><div class="seg" id="mtabs">` +
      `<button data-t="runs" class="on">Run figures</button><button data-t="plot">Saved plots</button><button data-t="upload">Upload</button></div>` +
      `<span class="spacer"></span><button id="mclose" title="Close (esc)">✕</button></div><div class="mbody" id="mbody"></div></div>`;
    document.body.appendChild(box);
    const done = (v) => { box.remove(); document.removeEventListener("keydown", onKey, true); resolve(v); };
    const onKey = (e) => { if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); done(null); } };
    document.addEventListener("keydown", onKey, true);
    box.addEventListener("click", (e) => { if (e.target === box || e.target.id === "mclose") done(null); });
    const body = box.querySelector("#mbody");
    const tabs = {
      async runs() {
        body.innerHTML = `<input id="mq" type="search" placeholder="Filter: experiment, combo, seed, file name…" value="${esc(path)}">` +
          `<p id="minfo" class="muted small"></p><div class="mgrid" id="mgrid"></div>`;
        const q = body.querySelector("#mq"); let t = null;
        const load = async () => {
          let d; try { d = await api("images", { q: q.value, limit: 120 }); } catch (e) { body.querySelector("#minfo").textContent = e.message; return; }
          body.querySelector("#minfo").textContent = d.total ? `${d.total} image${d.total > 1 ? "s" : ""}${d.total > d.images.length ? ` · showing ${d.images.length}: filter to see the others` : ""}` :
            "No image in the run folders" + (q.value ? " matching the filter." : ": runs can save figures (png, jpg, gif, svg, webp) in their folder.");
          body.querySelector("#mgrid").innerHTML = d.images.map((x, i) => `<figure data-i="${i}" title="${esc(x.run)}/${esc(x.name)}"><img loading="lazy" src="${esc(x.url)}">` +
            `<figcaption>${esc(x.run)}<br><b>${esc(x.name)}</b></figcaption></figure>`).join("");
          body.querySelector("#mgrid").onclick = (e) => {
            const f = e.target.closest("figure"); if (!f) return; const x = d.images[f.dataset.i];
            done({ src: imageRef(x, base), alt: `${x.run} · ${x.name.replace(/\.\w+$/, "")}` });
          };
        };
        q.addEventListener("input", () => { clearTimeout(t); t = setTimeout(load, 200); }); q.focus(); load();
      },
      async plot() {   // the plots saved by the plot tool (files)
        let xs = []; try { xs = await api("plots", {}); } catch {}
        body.innerHTML = `<p class="muted small">Plots saved by the <b>Plot</b> tool (in the project's plots folder). For a live plot, use "Copy markdown" in the Plot tool.</p>` +
          (xs.length ? `<div class="mgrid">${xs.map((x, i) => `<figure data-i="${i}" title="${esc(x.path)}"><img loading="lazy" src="${esc(x.url)}?t=${x.modified}"><figcaption><b>${esc(x.name)}</b></figcaption></figure>`).join("")}</div>`
            : `<p class="muted">No plot saved yet.</p>`);
        body.onclick = (e) => {
          const f = e.target.closest("figure"); if (!f) return; const x = xs[f.dataset.i];
          done({ src: imageRef(x, base), alt: x.name });
        };
      },
    };
    box.querySelector("#mtabs").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      box.querySelectorAll("#mtabs button").forEach((x) => x.classList.toggle("on", x === b)); box.onpaste = null; body.onclick = null; tabs[b.dataset.t]();
    });
    tabs.runs();
  });
}

// --- note links: [title](relative/path.md) to another note or experiment ---------------------
function pickNote(base, self = null) {   // Promise of the markdown link text, or null
  return new Promise(async (resolve) => {
    let d; try { d = await api("board", {}); } catch (e) { alert(`notes not available: ${e.message}`); return resolve(null); }
    const items = [
      ...d.nodes.filter((n) => n.path !== self).map((n) => ({ title: n.title, kind: n.kind === "exp" ? "experiment" : "note", path: n.path })),
      ...d.experiments.map((x) => ({ title: x, kind: "experiment (no note yet)", path: `${d.notes}/${x}.md` })),
    ];
    const box = document.createElement("div"); box.className = "modal";
    box.innerHTML = `<div class="mpanel mnarrow"><div class="mhead"><b>Link to a note</b><span class="spacer"></span><button id="mclose" title="Close (esc)">✕</button></div>` +
      `<div class="mbody"><input id="mq" type="search" placeholder="Filter notes and experiments…"><ul class="mlist" id="mlist"></ul></div></div>`;
    document.body.appendChild(box);
    const done = (v) => { box.remove(); document.removeEventListener("keydown", onKey, true); resolve(v); };
    const onKey = (e) => { if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); done(null); } };
    document.addEventListener("keydown", onKey, true);
    const q = box.querySelector("#mq"), list = box.querySelector("#mlist");
    const shown = () => items.filter((x) => `${x.title} ${x.path}`.toLowerCase().includes(q.value.trim().toLowerCase()));
    const render = () => { list.innerHTML = shown().map((x, i) => `<li data-i="${i}"><b>${esc(x.title)}</b> <span class="muted small">${esc(x.kind)} · ${esc(x.path)}</span></li>`).join("") || `<li class="muted">nothing matches</li>`; };
    const choose = (x) => done(`[${x.title.replace(/[\[\]]/g, "")}](${relPath(base, x.path).split("/").map(encodeURIComponent).join("/")})`);
    box.addEventListener("click", (e) => {
      if (e.target === box || e.target.id === "mclose") return done(null);
      const li = e.target.closest("li[data-i]"); if (li) choose(shown()[li.dataset.i]);
    });
    q.addEventListener("input", render);
    q.addEventListener("keydown", (e) => { if (e.key === "Enter" && shown().length) { e.preventDefault(); choose(shown()[0]); } });
    render(); q.focus();
  });
}
