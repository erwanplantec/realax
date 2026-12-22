"""Web interface of a realax project: browse experiments and runs, plot their metrics, take notes.

    realax ui [--project .] [--host 127.0.0.1] [--port 8000] [--no-browser]

Reads the project's folders ([tool.realax] of its pyproject.toml, see realax.experiment.project):

    configs/<xx>/<cfg>.yml          experiment configs (blocks: files without train_steps / trainer)
    data/<xx>/<cfg>/[<combo>/]seed_<N>/   run folders (layout: realax.experiment.manager)
    notes/experiments/<xx>/<cfg>.md       one note per experiment, edited from the page

The page lists the data folders and the experiment configs (those not started yet too). An
experiment shows its runs as a grid (sweep combo x seed, with task ids and launch commands), its
metrics (one curve per combo: mean and min..max over seeds), its config and its note. Every
folder below the data root shows its runs as cards, a page at a time: label (combo / seed), status,
the last value of a chosen metric and a chosen image of the run folder. A run shows
its status, metrics, config, git provenance, checkpoints and figures (*.png).

The notes board (realax.ui.board) shows the experiment notes and extra notes as cards on a canvas,
placed by hand and linked by arrows.

Only notes and the board are written (atomically, inside the notes and board folders). No JAX import: starts instantly,
also on a login node. Files: server.py (folders -> JSON), static/ (the page, plain JS, no build step).
"""
import json, os, re, time, traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from ..experiment.config import load_config
from ..experiment.project import Project

STATIC = Path(__file__).resolve().parent / "static"
# metrics shown in the tables and as shortcuts above the curves (those present), unless the project
# sets [tool.realax.ui] headline = [...]
DEFAULT_HEADLINE = ["best_fitness", "fitness_mean", "fitness_max", "loss", "best_loss", "coverage", "qd_score"]
SEED_DIR = re.compile(r"^seed_(\d+)$")
CKPT_FILE = re.compile(r"^step-(\d+)\.eqx$")
CONFIG_SUFFIXES = (".yml", ".yaml")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
IMAGE_DEPTH = 2          # images are looked for in a run folder and its sub-folders, this deep
PER_PAGE = (20, 50, 100)
MAX_UPLOAD = 20 << 20    # bytes, images pasted or dropped into notes


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def natural_key(name: str) -> list:
    """Sort key with numbers compared as numbers (decimals too: 0.25 < 0.5 < 1.0)."""
    return [(0, float(t), "") if i % 2 else (1, 0.0, t) for i, t in enumerate(re.split(r"(\d+(?:\.\d+)?)", name))]


_CACHE: dict[tuple, tuple] = {}


def _cached(kind: str, f: Path, compute: Callable[[], Any]) -> Any:
    """compute() cached until the file changes (metrics.jsonl grows while a run trains)."""
    try:
        st = f.stat()
    except OSError:
        return compute()
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _CACHE.get((kind, f))
    if hit is None or hit[0] != stamp:
        hit = _CACHE[kind, f] = (stamp, compute())
    return hit[1]


def _yaml(f: Path, default: Any = None) -> Any:
    def read():
        try:
            return yaml.safe_load(f.read_text())
        except (OSError, yaml.YAMLError):
            return default
    return _cached("yaml", f, read) if f.exists() else default


def _rows(lines):
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:   # line being written, or cut by a killed job
            continue
        if isinstance(row, dict) and "step" in row:
            yield row


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


METRIC_FILES = ("metrics.jsonl", "evals.jsonl")   # evals: `<name>/<metric>` columns


def metric_columns(run_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """metrics.jsonl and evals.jsonl as {metric: (steps, values)} (scalar metrics, rows where they
    were logged)."""
    out = dict(_file_columns(run_dir / METRIC_FILES[0]))
    out.update({k: v for k, v in _file_columns(run_dir / METRIC_FILES[1]).items() if "/" in k})
    return out


def _file_columns(f: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:

    def read():
        cols: dict[str, tuple[list, list]] = {}
        with f.open() as fh:
            for row in _rows(fh):
                for k, v in row.items():
                    if k != "step" and _number(v):
                        c = cols.setdefault(k, ([], []))
                        c[0].append(row["step"]); c[1].append(v)
        return {k: (np.asarray(s), np.asarray(v, dtype=float)) for k, (s, v) in cols.items()}
    return _cached("columns", f, read) if f.exists() else {}


def last_metrics(run_dir: Path, tail: int = 1 << 16) -> dict[str, float]:
    """Last logged value of every scalar metric (and "step", that of the training metrics), from
    the end of metrics.jsonl and evals.jsonl only, and the scalar metrics of the end-of-training
    scripts (final.yaml, as `<script>/<metric>`)."""
    out = {}
    for fname in reversed(METRIC_FILES):
        out.update(_file_last(run_dir / fname, tail))
    final = _yaml(run_dir / "final.yaml", {}) or {}
    if isinstance(final, dict):
        for name, rec in final.items():
            metrics = rec.get("metrics") if isinstance(rec, dict) else None
            if isinstance(metrics, dict):
                out.update({f"{name}/{k}": v for k, v in metrics.items() if _number(v)})
    return out


def _file_last(f: Path, tail: int) -> dict[str, float]:

    def read():
        with f.open("rb") as fh:
            fh.seek(max(0, f.stat().st_size - tail))
            lines = fh.read().decode(errors="replace").splitlines()
        out = {}
        for row in _rows(lines):
            out.update({k: v for k, v in row.items() if _number(v)})
        return out
    return _cached("last", f, read) if f.exists() else {}


def checkpoints(run_dir: Path) -> list[int]:
    try:
        return sorted(int(m.group(1)) for f in (run_dir / "ckpts").iterdir() if (m := CKPT_FILE.match(f.name)))
    except OSError:
        return []


def run_images(run_dir: Path, depth: int = IMAGE_DEPTH) -> list[str]:
    """Images of a run folder (relative paths, sub-folders down to `depth`; not in ckpts/)."""
    out = []

    def walk(d: Path, prefix: str, level: int):
        try:
            entries = sorted(os.scandir(d), key=lambda e: natural_key(e.name))
        except OSError:
            return
        for e in entries:
            if e.name.startswith("."):
                continue
            if e.is_file() and Path(e.name).suffix.lower() in IMAGE_SUFFIXES:
                out.append(prefix + e.name)
            elif e.is_dir() and level < depth and e.name != "ckpts":
                walk(Path(e.path), f"{prefix}{e.name}/", level + 1)
    walk(run_dir, "", 1)
    return out


def card_label(rel: str) -> list[str]:
    """Parts of a run path relative to the folder shown, seed_<N> as "seed N"."""
    return [f"seed {m.group(1)}" if (m := SEED_DIR.match(p)) else p for p in rel.split("/")]


def run_status(run_dir: Path) -> dict[str, Any]:
    """state (done / running / failed / started), step, train_steps, updated_at, error."""
    status = _yaml(run_dir / "status.yaml", {}) or {}
    config = _yaml(run_dir / "config.yaml", {}) or {}
    last = last_metrics(run_dir)
    ckpts = checkpoints(run_dir)
    step = max(int(status.get("step") or 0), int(last.get("step", 0)), ckpts[-1] if ckpts else 0)
    train_steps = status.get("train_steps", config.get("train_steps"))
    state = status.get("state")
    if state is None:   # no status.yaml (runs not made by realax): done once train_steps is reached
        try:
            state = "done" if train_steps is not None and step >= int(train_steps) else "started"
        except (TypeError, ValueError):
            state = "started"
    return {"state": state, "step": step, "train_steps": train_steps,
            "updated_at": status.get("updated_at"), "error": status.get("error")}


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

def curves(root: Path, groups: list[tuple[str, list[str]]], key: str, points: int = 400) -> dict:
    """Metric `key` against steps for groups of runs, on a common grid.

    The steps are cut into at most `points` equal intervals; a run's value is its mean over each
    interval (linear interpolation where nothing was logged, nothing outside its logged range).
    Per group: mean, min and max over its runs and `n`, the number of runs that reached that point.
    `grid` holds the last step of each interval."""
    cols = {r: metric_columns(root / r) for _, runs in groups for r in runs}
    keys = sorted({k for c in cols.values() for k in c}, key=natural_key)
    data = {r: c[key] for r, c in cols.items() if key in c}
    out = {"key": key, "keys": keys, "grid": [], "series": []}
    if not data:
        return out
    last = max(1, max(int(s[-1]) for s, _ in data.values()))
    P = max(1, min(points, max(len(s) for s, _ in data.values())))
    grid = np.arange(1, P + 1) * last / P

    def on_grid(steps, values):
        # interval of each logged step, mean per interval, interpolation between them
        i = np.clip(np.ceil(steps * P / last - 1e-9).astype(int) - 1, 0, P - 1)
        n = np.bincount(i, minlength=P)
        at = np.flatnonzero(n)
        means = np.bincount(i, weights=values, minlength=P)[at] / n[at]
        return np.interp(np.arange(P), at, means, left=np.nan, right=np.nan)

    clean = lambda a: [float(v) if np.isfinite(v) else None for v in a]
    for name, runs in groups:
        runs = [r for r in runs if r in data]
        if not runs:
            out["series"].append({"name": name, "n_runs": 0})   # kept: the colour of a series is its index
            continue
        arr = np.stack([on_grid(*data[r]) for r in runs])
        ok = np.isfinite(arr)
        n = ok.sum(0)
        mean = np.where(n > 0, np.where(ok, arr, 0).sum(0) / np.maximum(n, 1), np.nan)
        out["series"].append({"name": name, "n_runs": len(runs), "n": n.tolist(), "mean": clean(mean),
                              "lo": clean(np.where(ok, arr, np.inf).min(0)),
                              "hi": clean(np.where(ok, arr, -np.inf).max(0)),
                              "last": float(np.mean([data[r][1][-1] for r in runs]))})
    out["grid"] = np.round(grid).astype(int).tolist()
    return out


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------

def note_status(text: str | None) -> str | None:
    """`**Status:** ...` line of a note (shown in the tables)."""
    m = re.search(r"\*\*Status:\*\*\s*(.+)", text or "")
    return m.group(1).strip() if m else None


def _write_atomic(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_note(f: Path, text: str, modified: float | None, delete_empty: bool = True):
    """Write a note file. `modified`: the modification time the editor started from (None: the
    note did not exist); a note changed on disk since then is not overwritten (ConflictError).
    An empty text deletes the note (delete_empty)."""
    current = f.stat().st_mtime if f.is_file() else None
    if modified != current:
        raise ConflictError("the note changed on disk since it was opened: reload it first")
    if text.strip() or not delete_empty:
        _write_atomic(f, text if text.endswith("\n") else text + "\n")
    elif f.is_file():
        f.unlink()


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

class Index:
    """Cached lists of the run folders under data/ and of the experiment configs under configs/
    (rescanned every `ttl` seconds or on demand). Only paths of these lists, or folders above them,
    are ever read; notes are only written for experiments."""

    def __init__(self, project: Project, ttl: float = 30.0):
        self.project, self.ttl = project, ttl
        self.data, self.configs, self.notes = project.data.resolve(), project.configs.resolve(), project.notes.resolve()
        self._runs: list[str] = []
        self._experiments: dict[str, Path] = {}
        self._time = -1e9
        self._is_exp: dict[str, bool] = {}
        self._images: dict[str, list[str]] = {}   # run -> images (until the next rescan)
        settings = project.settings.get("ui", {})
        self.headline: list[str] = list(settings.get("headline", DEFAULT_HEADLINE))

    # --- scanning ---------------------------------------------------------
    def _scan_runs(self) -> list[str]:
        """Run folders (with a config.yaml) under data/, relative; does not descend into them."""
        runs = []
        for d, subdirs, files in os.walk(self.data):
            if "config.yaml" in files:
                runs.append(Path(d).relative_to(self.data).as_posix())
                subdirs.clear()
            else:
                subdirs[:] = [s for s in subdirs if not s.startswith(".")]
        return sorted(runs, key=natural_key)

    def _scan_configs(self) -> dict[str, Path]:
        """Experiment configs: <xx>/<cfg> -> file. Blocks (included files: no `train_steps` or no
        `trainer` key) are left out."""
        out = {}
        if not self.configs.is_dir():
            return out
        for f in sorted(self.configs.rglob("*")):
            if f.suffix not in CONFIG_SUFFIXES or any(p.startswith(".") for p in f.relative_to(self.configs).parts):
                continue
            raw = _yaml(f, None)
            if isinstance(raw, dict) and "train_steps" in raw and "trainer" in raw:
                out.setdefault(f.relative_to(self.configs).with_suffix("").as_posix(), f)
        return out

    def refresh(self, force: bool = False):
        if force or time.time() - self._time > self.ttl:
            self._runs, self._experiments, self._time = self._scan_runs(), self._scan_configs(), time.time()
            self._is_exp, self._images = {}, {}

    def runs(self, refresh: bool = False) -> list[str]:
        self.refresh(refresh)
        return [r for r in self._runs if (self.data / r / "config.yaml").exists()]   # deleted since the scan

    def experiments(self, refresh: bool = False) -> dict[str, Path]:
        self.refresh(refresh)
        return self._experiments

    # --- structure --------------------------------------------------------
    def is_experiment(self, rel: str) -> bool:
        """A folder of data/ is an experiment if it has a config, a sweep.yaml, or seed_<N> runs
        directly in it (and no experiment above it)."""
        if not rel:
            return False
        self.refresh()
        if rel not in self._is_exp:
            parts = rel.split("/")
            if rel in self._experiments or (self.data / rel / "sweep.yaml").is_file():
                self._is_exp[rel] = True
            elif any(self.is_experiment("/".join(parts[:i])) for i in range(1, len(parts))):
                self._is_exp[rel] = False
            else:
                self._is_exp[rel] = any(r.startswith(rel + "/") and SEED_DIR.match(r[len(rel) + 1:])
                                        for r in self._runs)
        return self._is_exp[rel]

    def experiment_of(self, rel: str) -> str | None:
        """The experiment containing (or equal to) `rel`."""
        parts = rel.split("/") if rel else []
        for i in range(1, len(parts) + 1):
            if self.is_experiment("/".join(parts[:i])):
                return "/".join(parts[:i])
        return None

    def kind(self, rel: str) -> str:
        if rel in self.runs():
            return "run"
        exp = self.experiment_of(rel)
        return "folder" if exp is None else "experiment" if exp == rel else "combo"

    def children(self, rel: str, refresh: bool = False) -> list[tuple[str, list[str]]]:
        """[(child name, runs under it), ...] of a folder; experiment configs without runs are
        children too (with no runs)."""
        prefix = rel + "/" if rel else ""
        out: dict[str, list[str]] = {}
        for r in self.runs(refresh):
            if r.startswith(prefix):
                out.setdefault(r[len(prefix):].split("/")[0], []).append(r)
        for e in self.experiments():
            if e.startswith(prefix):
                out.setdefault(e[len(prefix):].split("/")[0], [])
        if rel and not out and rel not in self.runs() and rel not in self.experiments():
            raise FileNotFoundError(f"nothing under {rel!r}")
        return sorted(out.items(), key=lambda kv: natural_key(kv[0]))

    def check_path(self, rel: str) -> str:
        """`rel` normalized, refused unless it is a known run / experiment or a folder above one."""
        rel = rel.strip("/")
        if rel and (".." in rel.split("/") or not (rel in self.runs() or rel in self.experiments() or
                                                   any(p.startswith(rel + "/") for p in [*self.runs(), *self.experiments()]))):
            raise FileNotFoundError(f"no experiment or run {rel!r}")
        return rel

    # --- notes ------------------------------------------------------------
    def note_file(self, experiment: str) -> Path:
        return self.notes / f"{experiment}.md"

    def note(self, rel: str) -> dict | None:
        """Note of the experiment of `rel` (None when `rel` is in no experiment)."""
        exp = self.experiment_of(self.check_path(rel))
        if exp is None:
            return None
        f = self.note_file(exp)
        text = f.read_text() if f.is_file() else None
        return {"experiment": exp, "path": f.relative_to(self.project.root.resolve()).as_posix()
                if f.is_relative_to(self.project.root.resolve()) else str(f),
                "exists": text is not None, "text": text or "", "status": note_status(text),
                "modified": f.stat().st_mtime if text is not None else None}

    def save_note(self, rel: str, text: str, modified: float | None = None) -> dict:
        """Write the note of the experiment of `rel` (an empty text deletes it). `modified`: the
        modification time the editor started from; a note changed since then is not overwritten."""
        exp = self.experiment_of(self.check_path(rel))
        if exp is None:
            raise ValueError(f"{rel!r} is not in an experiment: notes belong to experiments")
        f = self.note_file(exp)
        if not f.resolve().is_relative_to(self.notes):
            raise ValueError("note outside the notes folder")
        write_note(f, text, modified)
        return self.note(exp)

    # --- views ------------------------------------------------------------
    def summary(self, runs: list[str]) -> dict:
        status = [run_status(self.data / r) for r in runs]
        last = [last_metrics(self.data / r) for r in runs]
        values = {k: [m[k] for m in last if k in m] for k in self.headline}
        steps = [s["step"] for s in status]
        return {"n_runs": len(runs), **{f"n_{s}": sum(x["state"] == s for x in status)
                                         for s in ("done", "running", "failed", "started")},
                "step_min": min(steps, default=0), "step_max": max(steps, default=0),
                "train_steps": max((s["train_steps"] or 0 for s in status), default=0),
                "last": {k: float(np.mean(v)) for k, v in values.items() if v}}

    def browse(self, rel: str, refresh: bool = False) -> dict:
        self.refresh(refresh)
        rel = self.check_path(rel)
        kind = self.kind(rel)
        out = {"path": rel, "kind": kind, "headline": self.headline, "project": self.project.root.name,
               "note": self.note(rel) if rel else None}
        listing = rel.rsplit("/", 1)[0] if kind == "run" and "/" in rel else "" if kind == "run" else rel
        out["listing"] = listing
        out["entries"] = []
        for name, runs in self.children(listing):
            path = f"{listing}/{name}" if listing else name
            k = self.kind(path)
            note = self.note_file(path) if k == "experiment" else None
            text = note.read_text() if note is not None and note.is_file() else None
            out["entries"].append({"name": name, "path": path, "kind": k, **self.summary(runs),
                                   "has_note": text is not None, "note_status": note_status(text),
                                   **({"run": run_status(self.data / path)} if k == "run" else {})})
        if kind == "run":
            out["run"] = self.run_details(rel)
        exp = self.experiment_of(rel)
        if exp is not None and kind != "run":
            out["experiment"] = self.experiment_details(exp)
        return out

    def images(self, run: str) -> list[str]:
        if run not in self._images:
            self._images[run] = run_images(self.data / run)
        return self._images[run]

    # --- images -----------------------------------------------------------
    def _roots(self) -> list[Path]:
        return [self.project.root.resolve(), self.data, self.notes, self.project.board.resolve(),
                self.project.plots.resolve()]

    def project_file(self, rel: str) -> Path:
        """An image of the project (path relative to its root), for /project/<path>: only images,
        only inside the project root or its data / notes / board folders (which can be links)."""
        f = (self.project.root / rel).resolve()
        if f.suffix.lower() not in IMAGE_SUFFIXES or not f.is_file() or ".." in Path(rel).parts:
            raise FileNotFoundError(rel)
        if not any(f.is_relative_to(r) for r in self._roots()):
            raise FileNotFoundError(rel)
        return f

    def data_ref(self, run_rel: str) -> dict:
        """Ways to point at a file of data/: `path` relative to the project root (for notes, when
        data/ is inside the project), and `url` (always works in the page)."""
        root, data = self.project.root, self.project.data
        path = (data / run_rel).relative_to(root).as_posix() if data.is_relative_to(root) else None
        return {"path": path, "url": "/files/" + run_rel}

    def experiment_list(self) -> list[str]:
        """Experiments: configs and data folders."""
        exps = set(self.experiments())
        for r in self.runs():
            e = self.experiment_of(r)
            if e is not None:
                exps.add(e)
        return sorted(exps, key=natural_key)

    def image_list(self, q: str = "", limit: int = 200) -> dict:
        """Images of the run folders (for the image picker), filtered by the words of q."""
        words, out, total = q.lower().split(), [], 0
        for r in self.runs():
            for f in self.images(r):
                rel = f"{r}/{f}"
                if all(w in rel.lower() for w in words):
                    total += 1
                    if len(out) < limit:
                        out.append({"run": r, "name": f, **self.data_ref(rel)})
        return {"total": total, "images": out}

    def save_asset(self, name: str, content: bytes) -> dict:
        """An image pasted or dropped into a note: <board>/assets/<name>-<hex>.<ext>."""
        import secrets
        suffix = Path(name).suffix.lower() or ".png"
        if suffix not in IMAGE_SUFFIXES:
            raise ValueError(f"not an image: {name!r} (accepted: {sorted(IMAGE_SUFFIXES)})")
        if not content or len(content) > MAX_UPLOAD:
            raise ValueError(f"empty or larger than {MAX_UPLOAD >> 20} MB")
        stem = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")[:40] or "image"
        folder = self.project.board / "assets"
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / f"{stem}-{secrets.token_hex(3)}{suffix}"
        tmp = f.with_name(f".{f.name}.tmp")
        tmp.write_bytes(content)
        tmp.replace(f)
        root = self.project.root
        return {"path": f.relative_to(root).as_posix() if f.is_relative_to(root) else None,
                "url": "/project/" + (f.relative_to(root).as_posix() if f.is_relative_to(root) else "")}

    def plot(self, rel: str, key: str, title: str | None = None, width: int = 640, height: int = 320,
             theme: str = "dark", log: bool = False, logx: bool = False) -> str:
        from .plot import plot_svg
        data = self.curves(rel, key)
        if key not in data["keys"] and data["keys"]:   # unknown metric: say so in the plot
            data = {**data, "series": [], "key": f"{key} (not logged)"}
        return plot_svg(data, rel if title is None else title, width, height, theme, log, logx)

    # --- the plot tool: several sources, seeds grouped ------------------------------------
    def plot_groups(self, sources: list[str]) -> list[tuple[str, list[str]]]:
        """[(series name, runs)] of experiments / conditions / runs / folders: one series per
        condition (its seeds together); names are prefixed by the source when there are several."""
        groups: list[tuple[str, list[str]]] = []
        srcs = list(dict.fromkeys(s.strip("/") for s in sources if s.strip("/")))
        if not srcs:
            raise ValueError("no data: add an experiment, a condition or a run")
        expanded: list[str] = []
        for src in srcs:
            rel = self.check_path(src)
            if self.kind(rel) == "folder":   # a folder of experiments: each of them
                exps = sorted({e for r in self.runs() if r.startswith(rel + "/") and (e := self.experiment_of(r))},
                              key=natural_key)
                expanded += exps
            else:
                expanded.append(rel)
        multi = len(expanded) > 1
        for rel in expanded:
            kind = self.kind(rel)
            if kind == "run":
                parts = [(None, [rel])]
            elif kind == "combo":
                parts = [(None, [r for r in self.runs() if r.startswith(rel + "/")])]
            else:   # an experiment: one series per condition, or all its seeds together
                kids = [(n, r) for n, r in self.children(rel) if r]
                if all(SEED_DIR.match(n) for n, _ in kids):
                    parts = [(None, [r for _, rs in kids for r in rs])]
                else:
                    parts = kids
            for name, runs in parts:
                label = rel if name is None else f"{rel} · {name}" if multi else name
                groups.append((label, sorted(runs, key=natural_key)))
        return groups

    def plot_info(self, sources: list[str], key: str = "") -> dict:
        """Metrics and series (names, number of runs) of a plot."""
        groups = self.plot_groups(sources)
        data = curves(self.data, groups, key)
        exps = sorted({e for _, runs in groups for r in runs if (e := self.experiment_of(r))}, key=natural_key)
        return {"keys": data["keys"], "series": [{"name": name, "n_runs": len(runs)} for name, runs in groups],
                "experiments": exps}

    def plot_multi(self, sources: list[str], keys: list[str] | str, hide: list[str] = (), title: str | None = None,
                   width: int = 720, height: int = 380, theme: str = "dark", log: bool = False,
                   logx: bool = False, smooth: float = 0.0, xmin: float | None = None, xmax: float | None = None,
                   ymin: float | None = None, ymax: float | None = None) -> str:
        """Curves of one or several metrics of the conditions of `sources` (seeds grouped). Colours:
        the conditions; with several metrics and several conditions, the metrics are line styles (with
        one condition, colours)."""
        from .plot import plot_svg, smooth_series
        keys = [keys] if isinstance(keys, str) else list(dict.fromkeys(k for k in keys if k))
        groups, hidden = self.plot_groups(sources), set(hide)
        shown = [(ci, g) for ci, g in enumerate(groups) if g[0] not in hidden and g[1]]
        if title is None:
            title = ", ".join(dict.fromkeys(s.strip("/") for s in sources))
        per_key = [(k, curves(self.data, [g for _, g in shown], k)) for k in keys]
        logged = [(k, d) for k, d in per_key if k in d["keys"]]
        missing = [k for k, _ in per_key if (k, _) not in logged]
        label = ", ".join(keys) + (f" ({', '.join(missing)} not logged)" if missing and logged else "")
        by_metric = len(logged) > 1 and len(shown) <= 1   # one condition: a colour per metric
        series = []
        for ki, (k, d) in enumerate(logged):
            for (ci, _), x in zip(shown, d["series"]):
                series.append({**x, "grid": d["grid"], "ci": ki if by_metric else ci, "dash": 0 if by_metric else ki,
                               "name": x["name"] if len(logged) == 1 else f"{x['name']} · {k}"})
        legend = None
        if len(logged) > 1:
            legend = [{"label": k, "ci": ki, "dash": 0} for ki, (k, _) in enumerate(logged)] if by_metric else \
                [{"label": g[0] + (f" (n={len(g[1])})" if len(g[1]) > 1 else ""), "ci": ci, "dash": 0} for ci, g in shown] + \
                [{"label": k, "ci": -1, "dash": ki} for ki, (k, _) in enumerate(logged)]
        data = {"key": label if logged else f"{', '.join(keys)} (not logged)", "grid": [], "series": series,
                **({"legend": legend} if legend is not None else {})}
        data = smooth_series(data, min(0.999, max(0.0, float(smooth or 0))))
        return plot_svg(data, title, width, height, theme, log, logx, xmin, xmax, ymin, ymax)

    def save_plot(self, name: str, svg: str, spec: dict, overwrite: bool = False) -> dict:
        """<plots>/<name>.svg, with the plot's spec in a comment (to open it again)."""
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")[:80]
        if not stem:
            raise ValueError("give the plot a name")
        f = self.project.plots / f"{stem}.svg"
        if f.exists() and not overwrite:
            raise ConflictError(f"{f.name} exists")
        meta = json.dumps(spec, sort_keys=True).replace("--", "-\\u002d")
        f.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(f, svg.replace(">", f"><!-- realax-plot {meta} -->", 1))
        rel = os.path.relpath(f.resolve(), self.project.root.resolve()).replace(os.sep, "/")
        return {"name": stem, "path": rel, "url": f"/project/{rel}"}

    def plots(self) -> list[dict]:
        """The saved plots, newest first, with their spec when they have one."""
        d = self.project.plots
        out = []
        for f in sorted(d.glob("*.svg") if d.is_dir() else [], key=lambda f: -f.stat().st_mtime):
            try:
                head = f.read_text(errors="replace")[:20000]
            except OSError:
                continue
            m = re.search(r"<!-- realax-plot (.*?) -->", head)
            try:
                spec = json.loads(m.group(1)) if m else None
            except ValueError:
                spec = None
            rel = os.path.relpath(f.resolve(), self.project.root.resolve()).replace(os.sep, "/")
            out.append({"name": f.stem, "path": rel, "url": f"/project/{rel}", "spec": spec,
                        "modified": f.stat().st_mtime})
        return out

    def gallery(self, rel: str, metric: str = "", image: str = "", sort: str = "name", q: str = "",
                page: int = 0, per_page: int = PER_PAGE[0]) -> dict:
        """Cards of the runs under a folder, one page of them: label (path below `rel`), status,
        last value of `metric` and the run's file `image` (default: the most common image name).
        sort: name | desc | asc (by the metric; runs without it last). q: words the label contains."""
        rel = self.check_path(rel)
        if not rel:
            raise ValueError("pick an experiment folder")
        prefix = rel + "/"
        runs = [r for r in self.runs() if r.startswith(prefix)]
        labels = {r: card_label(r[len(prefix):]) for r in runs}
        words = q.lower().split()
        runs = [r for r in runs if all(w in " / ".join(labels[r]).lower() for w in words)]
        last = {r: last_metrics(self.data / r) for r in runs}
        metrics = sorted({k for m in last.values() for k in m if k != "step"}, key=natural_key)
        if metric not in metrics:
            metric = next((k for k in self.headline if k in metrics), metrics[0] if metrics else "")
        counts: dict[str, int] = {}
        for r in runs:
            for f in self.images(r):
                counts[f] = counts.get(f, 0) + 1
        images = sorted(counts, key=lambda f: (-counts[f], natural_key(f)))
        if image not in counts:
            image = images[0] if images else ""
        if sort in ("desc", "asc"):
            sign = -1 if sort == "desc" else 1
            runs.sort(key=lambda r: (metric not in last[r], sign * last[r].get(metric, 0.)))
        per_page = per_page if per_page in PER_PAGE else PER_PAGE[0]
        pages = max(1, -(-len(runs) // per_page))
        page = min(max(0, page), pages - 1)
        cards = []
        for r in runs[page * per_page:(page + 1) * per_page]:
            status = run_status(self.data / r)
            cards.append({"path": r, "label": labels[r], "state": status["state"], "step": status["step"],
                          "train_steps": status["train_steps"], "value": last[r].get(metric),
                          "image": f"{r}/{image}" if image in self.images(r) else None})
        return {"path": rel, "total": len(runs), "page": page, "pages": pages, "per_page": per_page,
                "metric": metric, "metrics": metrics, "image": image,
                "images": [{"name": f, "n": counts[f]} for f in images], "sort": sort, "cards": cards}

    def run_details(self, rel: str) -> dict:
        d = self.data / rel
        config = _yaml(d / "config.yaml", {}) or {}
        git = _yaml(d / "git.yaml", []) or []
        ckpts = checkpoints(d)
        return {"path": rel, **run_status(d), "seed": config.get("seed"),
                "params": (config.get("sweep") or {}).get("params") or {},
                "slurm": config.get("slurm"), "config": (d / "config.yaml").read_text(),
                "git": git if isinstance(git, list) else [],
                "diffs": [f"{rel}/{f.name}" for f in sorted(d.glob("git*.diff"))],
                "checkpoints": ckpts, "last": last_metrics(d), "final": _yaml(d / "final.yaml", {}) or {},
                "images": [f"{rel}/{f}" for f in self.images(rel)]}

    def experiment_details(self, exp: str) -> dict:
        """Source config and grid of runs (sweep combo x seed) of an experiment."""
        config_file = self.experiments().get(exp)
        sweep = _yaml(self.data / exp / "sweep.yaml", None)
        combos = [{"index": c.get("index"), "name": c.get("name"), "params": c.get("params") or {}}
                  for c in sweep] if isinstance(sweep, list) else []
        runs = [r for r in self.runs() if r.startswith(exp + "/")]
        cells, seeds = {}, set()
        for r in runs:
            sub = r[len(exp) + 1:].split("/")
            m = SEED_DIR.match(sub[-1])
            if m is None:
                continue
            combo = "/".join(sub[:-1]) or None
            seeds.add(int(m.group(1)))
            cells[(combo, int(m.group(1)))] = r
        names = [c["name"] for c in combos] or [None]
        for combo, _ in cells:   # runs of combos that are no longer in the sweep
            if combo not in names:
                names.append(combo)
                combos.append({"index": None, "name": combo, "params": {}})
        if not combos:
            combos = [{"index": 0, "name": None, "params": {}}]
        n = sum(c["index"] is not None for c in combos)
        rows = []
        for c in combos:
            row = {**c, "cells": {}}
            for s in sorted(seeds):
                r = cells.get((c["name"], s))
                if r is not None:
                    row["cells"][s] = {"path": r, **run_status(self.data / r)}
            rows.append(row)
        config_rel = None
        if config_file is not None:
            config_rel = config_file.relative_to(self.project.root.resolve()).as_posix() \
                if config_file.is_relative_to(self.project.root.resolve()) else str(config_file)
        return {"name": exp, "config_path": config_rel,
                "config": config_file.read_text() if config_file is not None else None,
                "n_combos": n, "seeds": sorted(seeds), "rows": rows}

    def curves(self, rel: str, key: str) -> dict:
        """One series per child (a combo, or the runs of a folder), or the run itself. Not for the
        data root (unrelated experiments)."""
        rel = self.check_path(rel)
        if not rel:
            raise ValueError("pick an experiment folder")
        if rel in self.runs():
            return curves(self.data, [(rel.rsplit("/", 1)[-1], [rel])], key)
        # an experiment: one series per combo (or per run without sweep); a combo: one per run
        return curves(self.data, [(name, runs) for name, runs in self.children(rel) if runs], key)


class ConflictError(Exception):
    pass


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def make_app(project: Project):
    from fastapi import Body, FastAPI, Query, Request
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    from .board import Board

    app = FastAPI(title="realax")
    index = Index(project)
    board = Board(index)

    @app.middleware("http")
    async def no_stale_ui(request, call_next):
        """Browsers must revalidate the page files (they change with realax)."""
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    if project.data.is_dir():
        app.mount("/files", StaticFiles(directory=project.data), name="files")   # figures, diffs

    def respond(fn, *args):
        try:
            return JSONResponse(fn(*args))
        except ConflictError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        except (ValueError, FileNotFoundError) as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        except Exception as e:   # a truncated file...
            traceback.print_exc()
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    @app.get("/")
    def page():
        return HTMLResponse((STATIC / "index.html").read_text())

    @app.get("/api/browse")
    def browse(path: str = "", refresh: bool = False):
        return respond(index.browse, path, refresh)

    @app.get("/api/curves")
    def get_curves(path: str, key: str = "best_fitness"):
        return respond(index.curves, path, key)

    @app.get("/api/gallery")
    def get_gallery(path: str, metric: str = "", image: str = "", sort: str = "name", q: str = "",
                    page: int = 0, per_page: int = PER_PAGE[0]):
        return respond(index.gallery, path, metric, image, sort, q, page, per_page)

    @app.get("/api/board")
    def get_board(refresh: bool = False):
        return respond(board.get, refresh)

    @app.get("/api/link")
    def get_link(path: str):
        return respond(board.link, path)

    @app.post("/api/board/links")
    def post_links(id: str, body: dict = Body(...)):
        return respond(board.add_links, id, body.get("links") or [])

    @app.put("/api/board/layout")
    def put_layout(body: dict = Body(...)):
        return respond(board.save_layout, body)

    @app.post("/api/board/note")
    def post_board_note(body: dict = Body(...)):
        return respond(board.create_note, body)

    @app.put("/api/board/note")
    def put_board_note(id: str, body: dict = Body(...)):
        return respond(board.save_note, id, str(body.get("text", "")), body.get("modified"))

    @app.delete("/api/board/note")
    def delete_board_note(id: str):
        return respond(board.delete_note, id)

    @app.get("/project/{path:path}")
    def project_file(path: str):
        """Images of the project, for notes (relative paths in their markdown)."""
        try:
            return FileResponse(index.project_file(path))
        except FileNotFoundError:
            return JSONResponse({"error": f"no image {path!r}"}, status_code=404)

    @app.get("/api/experiments")
    def experiments():
        return respond(index.experiment_list)

    @app.get("/api/images")
    def images(q: str = "", limit: int = 200):
        return respond(index.image_list, q, max(1, min(limit, 1000)))

    @app.post("/api/board/asset")
    async def upload(request: Request, name: str = "image.png"):
        return respond(index.save_asset, name, await request.body())

    @app.get("/api/plot.svg")
    def plot(key: list[str] = Query(default=[]), path: str | None = None, src: list[str] = Query(default=[]),
             hide: list[str] = Query(default=[]), title: str | None = None, width: int = 640, height: int = 320,
             theme: str = "dark", log: bool = False, logx: bool = False, smooth: float = 0.0,
             xmin: float | None = None, xmax: float | None = None, ymin: float | None = None, ymax: float | None = None):
        """A live plot: `path` (one folder, a series per child: the first version), or `src` (the
        plot tool: several sources, seeds grouped, `key` repeated for several metrics, `hide`
        conditions by name, `smooth`, axis limits)."""
        try:
            if src:
                svg = index.plot_multi(src, key, hide, title, width, height, theme, log, logx, smooth, xmin, xmax, ymin, ymax)
            else:
                svg = index.plot(path or "", key[0] if key else "", title, width, height, theme, log, logx)
        except (ValueError, FileNotFoundError) as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "no-cache"})

    @app.get("/api/plot/info")
    def plot_info(src: list[str] = Query(default=[]), key: str = ""):
        return respond(index.plot_info, src, key)

    @app.get("/api/plots")
    def plots():
        return respond(index.plots)

    @app.post("/api/plot/save")
    def plot_save(name: str, key: list[str] = Query(default=[]), src: list[str] = Query(default=[]),
                  hide: list[str] = Query(default=[]), title: str | None = None, width: int = 720, height: int = 380,
                  theme: str = "light", log: bool = False, logx: bool = False, smooth: float = 0.0,
                  xmin: float | None = None, xmax: float | None = None, ymin: float | None = None,
                  ymax: float | None = None, overwrite: bool = False):
        """Saves a plot in the project's plots folder (a file: the data as it is now)."""
        def save():
            svg = index.plot_multi(src, key, hide, title, width, height, theme, log, logx, smooth, xmin, xmax, ymin, ymax)
            spec = {"src": src, "key": key, "hide": hide, "title": title, "width": width, "height": height,
                    "log": log, "logx": logx, "smooth": smooth, "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax}
            return index.save_plot(name, svg, spec, overwrite)
        return respond(save)

    @app.get("/api/note")
    def get_note(path: str):
        return respond(index.note, path)

    @app.put("/api/note")
    def put_note(path: str, body: dict = Body(...)):
        return respond(index.save_note, path, str(body.get("text", "")), body.get("modified"))

    return app


def serve(project: Project, host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True):
    try:
        import uvicorn
        app = make_app(project)
    except ImportError as e:
        raise SystemExit(f"realax ui needs the ui extra (pip install 'realax[ui]', or uv sync --extra ui): {e}")
    url = f"http://{host}:{port}"
    print(f"[realax ui] project {project.root} -> {url}  (ctrl-c to stop)", flush=True)
    if open_browser:
        import threading, webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
