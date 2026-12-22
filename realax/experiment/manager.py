"""Run folders on plain files: config, provenance, metrics, checkpoints.

Run folder layout (one seed of one sweep combo):
    <data>/<experiment>/[<combo>/]seed_<N>/
        config.yaml          resolved config (plain values; everything is rebuilt from it)
        git.yaml, git.diff   project commit, branch, dirty flag, realax version, start time (one
                             record per (re)start); uncommitted changes of the project vs HEAD
        metrics.jsonl        one JSON object per logged step: {"step": ..., "time": ..., "<metric>": ...}
        evals.jsonl          one JSON object per evaluation and step (`evals` of the config):
                             {"step": ..., "time": ..., "eval": <name>, "<name>/<metric>": ...}
        final.yaml           end-of-training scripts (`final`): {<name>: {state: done | failed,
                             step, updated_at, metrics?, error?}}; they may also write files here
        ckpts/step-<S>.eqx   full train state after S steps (last `keep_last` kept)
        status.yaml          {state: running | done | failed, step, train_steps, updated_at, error?}

`step` = number of training steps done; `time` = seconds since the (re)start of the run.
Read runs back with realax.experiment.load_run.
"""
import json, re, subprocess, traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

from .config import dump_config

_STEP_RE = re.compile(r"step-(\d+)\.eqx$")


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def _git(*args: str, cwd: Path) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              errors="replace", check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None


def git_info(folder: Path) -> tuple[dict[str, Any], str | None]:
    """(info dict, diff vs HEAD including untracked text files, or None) of the repository of folder."""
    commit = _git("rev-parse", "HEAD", cwd=folder)
    if commit is None:
        return {"commit": None}, None
    top = Path((_git("rev-parse", "--show-toplevel", cwd=folder) or str(folder)).strip())
    untracked = [f for f in (_git("ls-files", "-z", "--others", "--exclude-standard", cwd=top) or "").split("\0") if f]
    diff = _git("diff", "HEAD", "--irreversible-delete", cwd=top) or ""  # no content for deleted files
    # `git diff HEAD` ignores untracked files: append them as new-file diffs (text files < 1 MB).
    for f in untracked:
        if not (top / f).is_file() or (top / f).stat().st_size > 1_000_000:
            continue
        # --no-index exits with 1 when files differ, so no check=True here.
        out = subprocess.run(["git", "diff", "--no-index", "--", "/dev/null", f], cwd=top,
                             capture_output=True, text=True, errors="replace").stdout
        if "Binary files" not in out:
            diff += out
    return {"commit": commit.strip(),
            "branch": (_git("rev-parse", "--abbrev-ref", "HEAD", cwd=top) or "").strip(),
            "dirty": bool(diff),
            "untracked": untracked}, diff or None


def realax_info() -> dict[str, Any]:
    """Version of realax, and its commit when it is used from a git checkout (editable install)."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        v = version("realax")
    except PackageNotFoundError:
        v = None
    here = Path(__file__).resolve().parent
    commit = _git("rev-parse", "HEAD", cwd=here)
    dirty = bool(_git("status", "--porcelain", "--", str(here.parent), cwd=here)) if commit else None
    return {"version": v, "commit": commit.strip() if commit else None, "dirty": dirty}


# ---------------------------------------------------------------------------
# Pytree files
# ---------------------------------------------------------------------------

def _is_key(x: Any) -> bool:
    return hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jax.dtypes.prng_key)


def unwrap_keys(tree: Any) -> Any:
    """Typed PRNG keys -> raw key data (serialisable)."""
    return jax.tree.map(lambda x: jr.key_data(x) if _is_key(x) else x, tree)


def save_tree(path: Path, tree: Any):
    tmp = path.with_name(path.name + ".tmp")   # atomic: a killed job never leaves a truncated file
    with open(tmp, "wb") as f:
        eqx.tree_serialise_leaves(f, unwrap_keys(tree))
    tmp.replace(path)


def load_tree(path: Path, like: Any) -> Any:
    """Load a pytree saved by `save_tree`; `like` has its structure (ShapeDtypeStruct leaves ok)."""
    with open(path, "rb") as f:
        data = eqx.tree_deserialise_leaves(f, jax.eval_shape(unwrap_keys, like))
    return jax.tree.map(lambda l, x: jr.wrap_key_data(x) if _is_key(l) else x, like, data)


def saved_steps(folder: Path) -> list[int]:
    """Sorted steps of the checkpoints of a ckpts/ folder."""
    return sorted(int(m.group(1)) for m in (_STEP_RE.search(p.name) for p in folder.glob("step-*.eqx")) if m)


def read_metrics(run_dir: str | Path, fname: str = "metrics.jsonl") -> list[dict[str, Any]]:
    path = Path(run_dir) / fname
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:   # last line of a running or killed job
            pass
    return rows


def read_evals(run_dir: str | Path) -> list[dict[str, Any]]:
    return read_metrics(run_dir, "evals.jsonl")


def read_final(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "final.yaml"
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def write_text(path: Path, text: str):
    """Atomic write (readers never see a partial file)."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def json_row(row: dict[str, Any]) -> str:
    return json.dumps({k: _json_value(v) for k, v in row.items()}) + "\n"


def read_status(run_dir: str | Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "status.yaml"
    return yaml.safe_load(path.read_text()) if path.exists() else None


def _json_value(v: Any) -> Any:
    v = np.asarray(v)
    if v.ndim == 0 and v.dtype.kind == "f" and not np.isfinite(v):
        return None if np.isnan(v) else (float("inf") if v > 0 else float("-inf"))
    return v.tolist()


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class RunManager:
    # ---
    def __init__(self, run_dir: str | Path, config: dict[str, Any], project_root: Path | None = None,
                 keep_last: int | None = 1, record_git: bool = True):
        """
        run_dir:      created if needed; an existing one is reused (metrics are appended).
        config:       resolved plain-value config, written to config.yaml.
        project_root: repository whose git state is recorded.
        keep_last:    number of most recent checkpoints kept (None = all).
        record_git:   write git.yaml / git.diff (off for smoke tests).
        """
        self.dir = Path(run_dir)
        self.ckpt_dir = self.dir / "ckpts"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.config = config
        self._write_text("config.yaml", dump_config(config))
        if record_git:
            self._record_git(project_root or Path.cwd())
        self._files = {f: open(self.dir / f, "a") for f in ("metrics.jsonl", "evals.jsonl")}
    # ---
    def _write_text(self, fname: str, text: str):
        write_text(self.dir / fname, text)
    # ---
    def _record_git(self, project_root: Path):
        info, diff = git_info(project_root)
        info["realax"] = realax_info()
        info["started_at"] = datetime.now().isoformat(timespec="seconds")
        git_file = self.dir / "git.yaml"   # one record per (re)start
        history = (yaml.safe_load(git_file.read_text()) or []) if git_file.exists() else []
        self._write_text("git.yaml", yaml.safe_dump(history + [info], sort_keys=False))
        if diff:
            (self.dir / f"git{f'.{len(history)}' if history else ''}.diff").write_text(diff)
    # ---
    @property
    def checkpoints(self) -> list[int]:
        return saved_steps(self.ckpt_dir)
    # ---
    def set_status(self, state: str, step: int, **extra):
        status = {"state": state, "step": step, "train_steps": self.config["train_steps"],
                  "updated_at": datetime.now().isoformat(timespec="seconds"), **extra}
        self._write_text("status.yaml", yaml.safe_dump(status, sort_keys=False))
    # ---
    def log(self, rows: list[dict[str, Any]], fname: str = "metrics.jsonl"):
        """Rows {"step": ..., **metrics} (values: numbers or arrays)."""
        f = self._files[fname]
        for row in rows:
            f.write(json_row(row))
        f.flush()
    # ---
    def log_evals(self, rows: list[dict[str, Any]]):
        """Rows {"step": ..., "eval": name, "<name>/<metric>": ...}."""
        self.log(rows, "evals.jsonl")
    # ---
    def truncate(self, step: int):
        """Drop the metrics and evaluations logged after `step` (they are about to be redone)."""
        for fname, f in self._files.items():
            f.close()
            kept = [json.dumps(r) + "\n" for r in read_metrics(self.dir, fname) if r["step"] <= step]
            (self.dir / fname).write_text("".join(kept))
            self._files[fname] = open(self.dir / fname, "a")
    # ---
    def save_checkpoint(self, step: int, state: Any):
        save_tree(self.ckpt_dir / f"step-{step}.eqx", state)
        if self.keep_last is not None:
            for s in self.checkpoints[:-self.keep_last]:
                (self.ckpt_dir / f"step-{s}.eqx").unlink()
    # ---
    def load_checkpoint(self, step: int, like: Any) -> Any:
        return load_tree(self.ckpt_dir / f"step-{step}.eqx", like)
    # ---
    def fail(self, step: int, exc: BaseException):
        self.set_status("failed", step, error="".join(traceback.format_exception_only(exc)).strip())
    # ---
    def close(self):
        for f in self._files.values():
            f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
