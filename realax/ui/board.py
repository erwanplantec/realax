"""Notes board of `realax ui`: the experiment notes and extra notes as cards on a canvas, placed
by hand and linked by arrows.

    <board>/board.json     {"nodes": {node id: {"x", "y", "w", "h"?, "c"?, "g"?, "grp"?, "f"?}}, "edges": [{"id", "from", "to", "label"}]}
    <board>/<id>.md        extra notes (not tied to an experiment)

(<board>: [tool.realax] board, default notes/board.) "c" is the side colour of an extra note (one of
COLORS; experiment notes are always blue). Edges are undirected: "from" / "to" is only the order in
which they were drawn. Node ids: "exp:<xx>/<cfg>" for the note of an
experiment (notes/experiments/<xx>/<cfg>.md), "note:<id>" for an extra note. Every experiment
note and every extra note is on the board; an experiment without a note is on it once placed.
Positions of the notes never placed are left to the page (null). Edges between nodes that no
longer exist are dropped when the board is read.

Groups (sub-boards): an extra note with "grp" ("open": drawn as a frame around its members;
"closed": a card that opens its own board) is a group; "g" is the group a node belongs to. Groups
nest; a "g" that is not a group (or makes a cycle) is ignored. Deleting a group's note moves its
members up to the group's own group.

Notes can refer to each other with markdown links to their files, relative to the linking note:
[warmup](../experiments/warmup.md), [idea](idea-1a2b.md). The page draws them as dashed links
(computed from the texts, not stored); an experiment referred to is on the board.
"""
import json, re, secrets
from urllib.parse import unquote
from pathlib import Path
from typing import Any

from .server import ConflictError, Index, _write_atomic, note_status, write_note

NOTE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
EDGE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
DEFAULT_WIDTH = 280
GROUP_MODES = ("open", "closed")
COLORS = {"blue", "orange", "green", "yellow", "pink", "purple", "red", "grey"}   # side colours of extra notes
TEMPLATE = "# {title}\n\n"


NOTE_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")   # [text](path), not an image


def note_links(text: str) -> list[str]:
    """Relative .md paths linked from a markdown text (no urls, no absolute paths)."""
    out = []
    for url in NOTE_LINK.findall(text or ""):
        path = unquote(url.split("#")[0])
        if path.lower().endswith(".md") and not re.match(r"^([a-z][\w+.-]*:|/)", path, re.I):
            out.append(path)
    return out


IMAGE_LINE = re.compile(r"^\s*!\[([^\]]*)\]\(([^)\s]+)\)\s*$")


def _title(text: str, default: str) -> str:
    """First heading (or first line) of a note; for an image, its caption or file name."""
    for line in text.splitlines():
        if line.strip():
            m = IMAGE_LINE.match(line)
            if m:
                return m.group(1).strip() or Path(m.group(2).split("?")[0]).name or default
            return re.sub(r"^#+\s*", "", line).strip() or default
    return default


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-")
    return slug or "note"


class Board:
    def __init__(self, index: Index):
        self.index = index
        self.dir = index.project.board.resolve()
        self.file = self.dir / "board.json"

    # --- layout -----------------------------------------------------------
    def _layout(self) -> dict:
        try:
            raw = json.loads(self.file.read_text())
        except (OSError, ValueError):
            raw = {}
        nodes = raw.get("nodes") if isinstance(raw.get("nodes"), dict) else {}
        edges = raw.get("edges") if isinstance(raw.get("edges"), list) else []
        return {"nodes": nodes, "edges": edges}

    def _save_layout(self, layout: dict):
        _write_atomic(self.file, json.dumps(layout, indent=1, sort_keys=True))

    # --- notes ------------------------------------------------------------
    def note_file(self, note_id: str) -> Path:
        if not NOTE_ID.match(note_id):
            raise ValueError(f"invalid note id {note_id!r}")
        return self.dir / f"{note_id}.md"

    def extra_notes(self) -> list[str]:
        if not self.dir.is_dir():
            return []
        return sorted(f.stem for f in self.dir.glob("*.md") if NOTE_ID.match(f.stem))

    def _rel(self, f: Path) -> str:
        root = self.index.project.root.resolve()
        return f.relative_to(root).as_posix() if f.is_relative_to(root) else str(f)

    def _node(self, node_id: str, pos: dict | None) -> dict | None:
        kind, _, key = node_id.partition(":")
        if kind == "exp":
            if key not in self.index.experiments() and not self.index.is_experiment(key):
                return None
            f = self.index.note_file(key)
            runs = [r for r in self.index.runs() if r.startswith(key + "/")]
            extra = {"experiment": key, "summary": self.index.summary(runs)}
            title = key
        elif kind == "note":
            f = self.note_file(key)
            if not f.is_file():
                return None
            extra, title = {}, None
        else:
            return None
        text = f.read_text() if f.is_file() else None
        pos = pos if isinstance(pos, dict) else {}
        return {"id": node_id, "kind": kind, "key": key, "path": self._rel(f), "exists": text is not None,
                "text": text or "", "status": note_status(text), "title": title or _title(text or "", key),
                "modified": f.stat().st_mtime if text is not None else None,
                "x": pos.get("x"), "y": pos.get("y"), "w": pos.get("w") or DEFAULT_WIDTH, "h": pos.get("h"),
                "c": pos.get("c") if pos.get("c") in COLORS else None,
                "g": pos.get("g") if isinstance(pos.get("g"), str) else None,
                "f": pos.get("f") if isinstance(pos.get("f"), (int, float)) else None,
                "grp": pos.get("grp") if kind == "note" and pos.get("grp") in GROUP_MODES else None, **extra}

    def node_of(self, f: Path) -> str | None:
        """Node id of a note file: an extra note of the board, or the note of an experiment."""
        f = f.resolve()
        if f.suffix != ".md":
            return None
        if f.parent == self.dir:
            return f"note:{f.stem}" if NOTE_ID.match(f.stem) else None
        notes = self.index.project.notes.resolve()
        if f.is_relative_to(notes):
            exp = f.relative_to(notes).with_suffix("").as_posix()
            if exp in self.index.experiments() or self.index.is_experiment(exp):
                return f"exp:{exp}"
        return None

    def link(self, path: str) -> dict:
        """Target of a link to a note file (`path` relative to the project root): its node id, and
        the experiment for an experiment note."""
        root = self.index.project.root.resolve()
        node = self.node_of(root / path) if path and ".." not in Path(path).parts else None
        if node is None or (node.startswith("note:") and not (root / path).is_file()):
            raise ValueError(f"no note at {path}")
        kind, _, key = node.partition(":")
        return {"node": node, "experiment": key if kind == "exp" else None}

    def get(self, refresh: bool = False) -> dict:
        """Nodes (experiment notes, placed experiments, extra notes), edges, and the experiments that
        are not on the board (to add them)."""
        self.index.refresh(refresh)
        layout = self._layout()
        ids = list(layout["nodes"])
        for exp in sorted({*self.index.experiments(), *self._experiments_with_notes()}):
            if self.index.note_file(exp).is_file() and f"exp:{exp}" not in ids:
                ids.append(f"exp:{exp}")
        ids += [f"note:{n}" for n in self.extra_notes() if f"note:{n}" not in ids]
        nodes = [n for i in ids if (n := self._node(i, layout["nodes"].get(i))) is not None]
        present = {n["id"] for n in nodes}
        root = self.index.project.root.resolve()
        for n in list(nodes):   # experiments referred to by a note are on the board too
            for rel in note_links(n["text"]):
                target = self.node_of((root / n["path"]).parent / rel)
                if target and target not in present and (new := self._node(target, None)) is not None:
                    nodes.append(new)
                    present.add(target)
        _clean_groups(nodes)
        edges = [e for e in layout["edges"] if isinstance(e, dict) and e.get("from") in present
                 and e.get("to") in present]
        on_board = {n["key"] for n in nodes if n["kind"] == "exp"}
        all_exps = sorted({*self.index.experiments(), *self._data_experiments()})
        return {"path": self._rel(self.dir), "notes": self._rel(self.index.project.notes.resolve()),
                "nodes": nodes, "edges": edges,
                "experiments": [e for e in all_exps if e not in on_board]}

    def _experiments_with_notes(self) -> list[str]:
        notes = self.index.notes
        if not notes.is_dir():
            return []
        return [f.relative_to(notes).with_suffix("").as_posix() for f in notes.rglob("*.md")
                if self.index.is_experiment(f.relative_to(notes).with_suffix("").as_posix())]

    def _data_experiments(self) -> set[str]:
        out = set()
        for r in self.index.runs():
            exp = self.index.experiment_of(r)
            if exp is not None:
                out.add(exp)
        return out

    def save_layout(self, body: dict) -> dict:
        """Positions ({node id: {x, y, w}}) and edges ([{id, from, to, label}]) of the page. Nodes
        and edges are checked; positions of nodes missing from `body` are kept."""
        nodes, edges = body.get("nodes", {}), body.get("edges")
        if not isinstance(nodes, dict) or (edges is not None and not isinstance(edges, list)):
            raise ValueError("body: {nodes: {id: {x, y, w}}, edges: [...]}")
        layout = self._layout()
        for node_id, pos in nodes.items():
            kind, _, key = str(node_id).partition(":")
            if kind not in ("exp", "note") or not key or not isinstance(pos, dict):
                raise ValueError(f"invalid node {node_id!r}")
            if pos.get("remove"):
                layout["nodes"].pop(node_id, None)
                continue
            try:
                entry = {k: round(float(pos[k]), 1) for k in ("x", "y", "w", "h") if pos.get(k) is not None}
            except (TypeError, ValueError):
                raise ValueError(f"invalid position of {node_id!r}: {pos!r}")
            if pos.get("c"):
                if pos["c"] not in COLORS:
                    raise ValueError(f"invalid colour {pos['c']!r} (colours: {sorted(COLORS)})")
                entry["c"] = pos["c"]
            entry.update(_group_fields(node_id, pos))
            if pos.get("f") is not None:   # text size of the card
                try:
                    entry["f"] = min(4.0, max(0.5, round(float(pos["f"]), 2)))
                except (TypeError, ValueError):
                    raise ValueError(f"invalid text size {pos['f']!r}")
            layout["nodes"][node_id] = entry
        if edges is not None:
            clean = []
            for e in edges:
                if not (isinstance(e, dict) and EDGE_ID.match(str(e.get("id", ""))) and
                        isinstance(e.get("from"), str) and isinstance(e.get("to"), str) and e["from"] != e["to"]):
                    raise ValueError(f"invalid edge {e!r}")
                clean.append({"id": e["id"], "from": e["from"], "to": e["to"], "label": str(e.get("label") or "")[:200]})
            layout["edges"] = clean
        self._save_layout(layout)
        return {"ok": True}

    def _link(self, layout: dict, node_id: str, targets: list) -> None:
        """Links node_id to each target (experiments not on the board are put on it, unplaced)."""
        nodes = layout["nodes"]
        for t in targets:
            kind, _, key = str(t).partition(":")
            if kind == "exp":
                if not (key in self.index.experiments() or self.index.is_experiment(key)):
                    raise ValueError(f"no experiment {key!r}")
                nodes.setdefault(t, {})
            elif not (kind == "note" and NOTE_ID.match(key) and self.note_file(key).is_file()):
                raise ValueError(f"no note {t!r}")
            if t != node_id and not any({e.get("from"), e.get("to")} == {node_id, t} for e in layout["edges"]):
                layout["edges"].append({"id": secrets.token_hex(4), "from": node_id, "to": t, "label": ""})

    def add_links(self, note_id: str, links: list) -> dict:
        """Links an extra note to notes / experiments (POST /api/board/links)."""
        if not self.note_file(note_id).is_file():
            raise FileNotFoundError(f"no note {note_id!r}")
        layout = self._layout()
        self._link(layout, f"note:{note_id}", list(links))
        self._save_layout(layout)
        return {"ok": True}

    def create_note(self, body: dict) -> dict:
        """A new extra note: {title?, text?, x?, y?, w?, h?, g?, grp?, links?}; its id is made from the
        title. links: node ids to link it to (a plot to its experiments); without a position, the
        note goes to the right of the first of them that is placed."""
        title = str(body.get("title") or "").strip() or "New note"
        text = str(body.get("text") or "") or TEMPLATE.format(title=title)
        base, note_id = _slug(title), None
        for _ in range(100):
            candidate = f"{base}-{secrets.token_hex(2)}"
            if not self.note_file(candidate).exists():
                note_id = candidate
                break
        f = self.note_file(note_id)
        write_note(f, text, None, delete_empty=False)
        layout = self._layout()
        pos = {k: float(body[k]) for k in ("x", "y", "w", "h") if isinstance(body.get(k), (int, float))}
        links = list(body.get("links") or [])
        if "x" not in pos:   # next to what it is linked to
            for t in links:
                p = layout["nodes"].get(t) or {}
                if isinstance(p.get("x"), (int, float)) and isinstance(p.get("y"), (int, float)):
                    pos.update(x=p["x"] + (p.get("w") or DEFAULT_WIDTH) + 80, y=p["y"])
                    break
        node = f"note:{note_id}"
        layout["nodes"][node] = {"w": DEFAULT_WIDTH, **pos, **_group_fields(node, body)}
        try:
            self._link(layout, node, links)
        except ValueError:
            f.unlink()
            raise
        self._save_layout(layout)
        return self._node(f"note:{note_id}", layout["nodes"][f"note:{note_id}"])

    def save_note(self, note_id: str, text: str, modified: float | None) -> dict:
        f = self.note_file(note_id)
        if not f.is_file():
            raise FileNotFoundError(f"no note {note_id!r}")
        write_note(f, text, modified, delete_empty=False)
        return self._node(f"note:{note_id}", self._layout()["nodes"].get(f"note:{note_id}"))

    def delete_note(self, note_id: str) -> dict:
        """Deletes an extra note, its position and its edges."""
        f = self.note_file(note_id)
        if not f.is_file():
            raise FileNotFoundError(f"no note {note_id!r}")
        f.unlink()
        layout, node_id = self._layout(), f"note:{note_id}"
        parent = (layout["nodes"].pop(node_id, None) or {}).get("g")
        for entry in layout["nodes"].values():   # the members of a group: up to the group's own group
            if isinstance(entry, dict) and entry.get("g") == node_id:
                if parent:
                    entry["g"] = parent
                else:
                    entry.pop("g")
        layout["edges"] = [e for e in layout["edges"] if node_id not in (e.get("from"), e.get("to"))]
        self._save_layout(layout)
        return {"ok": True}


def _group_fields(node_id: str, pos: dict) -> dict:
    """"g" (the group of a node) and "grp" (the mode of a group) of a layout entry, checked."""
    out = {}
    g, grp = pos.get("g"), pos.get("grp")
    if g:
        if not (isinstance(g, str) and g.startswith("note:") and NOTE_ID.match(g[5:]) and g != node_id):
            raise ValueError(f"invalid group {g!r} of {node_id!r}")
        out["g"] = g
    if grp:
        if grp not in GROUP_MODES or not node_id.startswith("note:"):
            raise ValueError(f"invalid group mode {grp!r} of {node_id!r} (an extra note: {GROUP_MODES})")
        out["grp"] = grp
    return out


def _clean_groups(nodes: list[dict]):
    """Drops the "g" that are not groups, and those that make cycles."""
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:
        if n["g"] is not None and not (by_id.get(n["g"]) or {}).get("grp"):
            n["g"] = None
    for n in nodes:
        seen, x = {n["id"]}, n["g"]
        while x is not None:
            if x in seen:
                n["g"] = None
                break
            seen.add(x)
            x = by_id[x]["g"]


__all__ = ["Board", "ConflictError"]
