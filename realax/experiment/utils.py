"""Experiment utilities (`realax utils ...`).

    realax utils ids <config> [--seeds 0-4] [--where key=value ...] [--set a.b=v ...]

`ids`: the (sweep combo x seed) task ids of a config, with the status of each run, and the commands
launching the selected ones. Task id = seed * n_combos + combo (what `realax run --task-id` and the
SLURM array of `realax submit` use). No JAX import: instant, also on a login node.
"""
import shlex
from pathlib import Path
from typing import Any

from .config import is_include, parse_seeds
from .sweep import combo_seed_to_task

STATUS_MARKS = {"done": "✓", "running": "…", "failed": "✗"}


def _run_state(run_dir: Path) -> str | None:
    """state of a run folder: done / running / failed, or None if it was never started."""
    import yaml
    path = run_dir / "status.yaml"
    if path.exists():
        return (yaml.safe_load(path.read_text()) or {}).get("state")
    return "running" if (run_dir / "config.yaml").exists() else None


def _parse_where(where: list[str]) -> list[tuple[str, Any]]:
    import yaml
    from .config import _Loader
    out = []
    for w in where:
        key, eq, value = w.partition("=")
        if not eq:
            raise ValueError(f"--where must look like 'key=value' (key: a swept entry, e.g. "
                             f"trainer.popsize or popsize), got {w!r}.")
        out.append((key, yaml.load(value, Loader=_Loader)))
    return out


def _matches(params: dict[str, Any], key: str, value: Any) -> bool:
    """`key` is a swept entry (dotted path, or its last part when unique); an included file matches
    by its path or by its file name without extension."""
    keys = [k for k in params if k == key or k.endswith("." + key)]
    if not keys:
        raise ValueError(f"--where {key}: not a swept entry (swept: {sorted(params)}).")
    if len(keys) > 1:
        raise ValueError(f"--where {key}: ambiguous, use one of {keys}.")
    v = params[keys[0]]
    if v == value:
        return True
    if is_include(v) and isinstance(value, str):
        return value in (Path(v).stem, v.rsplit(".", 1)[0])
    return False


def compress(ids: list[int]) -> str:
    """[0,1,2,5,7,8] -> '0-2,5,7-8'."""
    out, start = [], None
    for i, x in enumerate(ids):
        if start is None:
            start = x
        if i + 1 == len(ids) or ids[i + 1] != x + 1:
            out.append(f"{start}-{x}" if x != start else str(x))
            start = None
    return ",".join(out)


def ids(config_path: str | Path, seeds: Any = "0", where: list[str] = (), overrides: list[str] = ()) -> str:
    """Text of `realax utils ids`: table of task ids (combo x seed) with run statuses, the selected
    ids and the commands to launch them."""
    from .runner import plan
    p = plan(config_path, seeds=0, overrides=overrides, check=False)
    seeds = parse_seeds(seeds)
    n = len(p.combos)
    conditions = _parse_where(list(where))
    chosen = [c for c, (_, _, params) in enumerate(p.combos)
              if all(_matches(params, k, v) for k, v in conditions)] if conditions else list(range(n))

    rows = [["combo", "name", *[f"seed {s}" for s in seeds]]]
    for c in chosen:
        name = p.combos[c][0] or "(no sweep)"
        cells = []
        for s in seeds:
            state = _run_state(p.run_dir(c, s))
            cells.append(f"{combo_seed_to_task(c, s, n)}{' ' + STATUS_MARKS.get(state, '?') if state else ''}")
        rows.append([str(c), name, *cells])
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    fmt = lambda r: "  ".join(x.ljust(w) for x, w in zip(r, widths)).rstrip()
    lines = [fmt(rows[0]), fmt(["-" * w for w in widths]), *map(fmt, rows[1:])]

    if p.combos[0][0] is not None:
        lines += ["", "swept values:"]
        lines += [f"  {c}: {p.combos[c][2]}" for c in chosen]
    task_ids = sorted(combo_seed_to_task(c, s, n) for c in chosen for s in seeds)
    lines += ["", f"{n} combo(s); {len(chosen)} selected x {len(seeds)} seed(s) = {len(task_ids)} run(s); "
              f"task id = seed * {n} + combo",
              f"status: {', '.join(f'{m} {k}' for k, m in STATUS_MARKS.items())}, none: not started",
              f"task ids: {compress(task_ids) or '(none)'}"]
    if chosen:
        rel = p.config_path
        if rel.is_relative_to(Path.cwd()):
            rel = rel.relative_to(Path.cwd())
        sets = (" --set " + " ".join(shlex.quote(o) for o in overrides)) if overrides else ""
        seed_spec, combo_spec = compress(seeds), compress(chosen)
        lines += ["", "launch:",
                  f"  realax run {shlex.quote(str(rel))} --combo {combo_spec} --seeds {seed_spec}{sets}",
                  f"  realax submit {shlex.quote(str(rel))} --combos {combo_spec} --seeds {seed_spec}{sets}"]
        if len(task_ids) == 1:
            lines.append(f"  realax run {shlex.quote(str(rel))} --task-id {task_ids[0]}{sets}")
    return "\n".join(lines)
