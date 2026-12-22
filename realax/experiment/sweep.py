"""Grid sweeps declared in the config.

A `sweep_on` section mirrors the config structure; its leaves are the values to sweep:

    sweep_on:
      trainer:
        popsize: [32, 64]
        init_std: range(0.01, 0.1, 4)      # linspace(start, stop, number of values)

A leaf is a list, "range(start, stop, n)" or "random(min, max, n)" (uniform draws; always the same
for a given config). The sweep is the Cartesian product of all leaves, last key varying fastest.
Each combo is the base config with those entries replaced (and `sweep_on` removed).

Combos can be dropped with `sweep_exclude`, a list of partial assignments of swept entries (same
nested structure, plain values); a combo is dropped if it matches every entry of one of them:

    sweep_exclude:
      - trainer: {popsize: 32, init_std: 0.01}

Task ids (e.g. SLURM array ids) map to (combo, seed) with the combo varying fastest:
    combo = task_id % n_combos,  seed = task_id // n_combos
"""
import copy, itertools, re
from typing import Any

import numpy as np

SWEEP_KEY = "sweep_on"
EXCLUDE_KEY = "sweep_exclude"
_EXPR_RE = re.compile(r"^\s*(range|random)\s*\(([^,()]+),([^,()]+),([^,()]+)\)\s*$")


def _flatten(d: dict[str, Any], prefix: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Any]]:
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out += _flatten(v, prefix + (k,))
        else:
            out.append((prefix + (k,), v))
    return out


def _parse_values(v: Any, axis: int) -> Any:
    """Expand "range(...)" / "random(...)" into a list of plain numbers; other values unchanged."""
    m = _EXPR_RE.match(v) if isinstance(v, str) else None
    if m is None:
        return v
    kind, (a, b, n) = m.group(1), (s.strip() for s in m.groups()[1:])
    lo, hi, n = float(a), float(b), int(n)
    if kind == "random":   # one independent, reproducible stream per axis
        return [float(f"{x:.6g}") for x in np.random.default_rng([0, axis]).uniform(lo, hi, n)]
    values = [float(f"{x:.6g}") for x in np.linspace(lo, hi, n)]
    integer = all(re.fullmatch(r"[-+]?\d+", s) for s in (a, b)) and all(x.is_integer() for x in values)
    return [int(x) for x in values] if integer else values


def sweep_axes(config: dict[str, Any]) -> list[tuple[tuple[str, ...], list[Any]]]:
    """[(path, values), ...] declared in `sweep_on` (empty if no sweep)."""
    axes = [(p, _parse_values(v, i)) for i, (p, v) in enumerate(_flatten(config.get(SWEEP_KEY) or {}))]
    for path, values in axes:
        if not isinstance(values, list) or not values:
            raise ValueError(f"{SWEEP_KEY}.{'.'.join(path)} must be a non-empty list, range(...) or "
                             f"random(...), got {values!r}.")
    return axes


_INCLUDE_SUFFIXES = (".yml", ".yaml")   # config includes (realax.experiment.config)


def _fmt(v: Any, full_paths: bool = False) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (list, tuple)):
        return "x".join(_fmt(x, full_paths) for x in v)
    if isinstance(v, str) and v.endswith(_INCLUDE_SUFFIXES):   # included file: its name, or its path
        v = v.rsplit(".", 1)[0]
        v = v.lstrip("./") if full_paths else v.rsplit("/", 1)[-1]
    return str(v).replace("/", "-")


def combo_name(params: dict[tuple[str, ...], Any], full_paths: bool = False) -> str:
    """Folder name of a combo, e.g. 'lr=0.002_hidden_channels=8'. Uses the leaf key when it is
    unique among the swept keys, the full dotted path otherwise. Included files are named by their
    file name without extension (their path with full_paths)."""
    leaves = [p[-1] for p in params]
    parts = []
    for path, v in params.items():
        key = path[-1] if leaves.count(path[-1]) == 1 else ".".join(path)
        parts.append(f"{key}={_fmt(v, full_paths)}")
    return "_".join(parts)


def expand(config: dict[str, Any]) -> list[tuple[str | None, dict[str, Any], dict[str, Any]]]:
    """List of (combo name or None, resolved config, swept params as {dotted.path: value}).
    Without a sweep, returns a single entry with name None."""
    axes = sweep_axes(config)
    base = {k: v for k, v in config.items() if k not in (SWEEP_KEY, EXCLUDE_KEY)}
    if not axes:
        if config.get(EXCLUDE_KEY):
            raise ValueError(f"`{EXCLUDE_KEY}` given without `{SWEEP_KEY}`.")
        return [(None, copy.deepcopy(base), {})]
    swept = {path for path, _ in axes}
    excludes = []
    for rule in config.get(EXCLUDE_KEY) or []:
        flat = dict(_flatten(rule)) if isinstance(rule, dict) else {}
        if not flat or not set(flat) <= swept:
            raise ValueError(f"Each `{EXCLUDE_KEY}` entry must assign swept entries only, got {rule!r} "
                             f"(swept: {sorted('.'.join(p) for p in swept)}).")
        excludes.append(flat)

    combos = []
    for values in itertools.product(*(vals for _, vals in axes)):
        assignment = {path: v for (path, _), v in zip(axes, values)}
        if any(all(assignment[p] == v for p, v in rule.items()) for rule in excludes):
            continue
        cfg = copy.deepcopy(base)
        params = {}
        for (path, _), v in zip(axes, values):
            d = cfg
            for p in path[:-1]:
                d = d.setdefault(p, {})
            d[path[-1]] = copy.deepcopy(v)
            params[path] = v
        combos.append((params, cfg))

    if not combos:
        raise ValueError(f"`{EXCLUDE_KEY}` removes every combo of the sweep.")
    names = [combo_name(params) for params, _ in combos]
    if len(set(names)) != len(names):   # e.g. two included files with the same name: use their paths
        names = [combo_name(params, full_paths=True) for params, _ in combos]
    if len(set(names)) != len(names):
        raise ValueError(f"Sweep produces duplicate combo names: {names}")
    return [(name, cfg, {".".join(p): v for p, v in params.items()}) for name, (params, cfg) in zip(names, combos)]


def task_to_combo_seed(task_id: int, n_combos: int) -> tuple[int, int]:
    return task_id % n_combos, task_id // n_combos


def combo_seed_to_task(combo: int, seed: int, n_combos: int) -> int:
    return seed * n_combos + combo
