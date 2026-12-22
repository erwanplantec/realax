"""Experiment configs: loading, overrides, validation, seeds.

One config file = one experiment (every sweep combo x every seed). Top-level keys:

    train_steps: 1000
    policy:  {which: mlp, ...}        # POLICIES: the parameters to optimize
    task:    {which: brax, ...}       # TASKS: built with the policy's model_factory
    trainer: {which: es, ...}         # TRAINERS: es, qd, grad (+ project ones)
    metrics: {which: ..., ...}        # optional METRICS: extra logged metrics
    logging: {every: 1, chunk_size: 100}
    checkpoints: {every: 1000, keep_last: 1}
    sweep_on: ...                     # optional, see realax.experiment.sweep
    sweep_exclude: ...

Plus the sections of project registries and the project's `extra_keys`. `seed`, `sweep` and
`slurm` are written by the runner into the config.yaml of each run.

No JAX import here.
"""
import copy, re
from pathlib import Path
from typing import Any

import yaml

from .registry import top_level_registries
from .sweep import EXCLUDE_KEY, SWEEP_KEY


class _Loader(yaml.SafeLoader):
    pass

# PyYAML follows YAML 1.1, where `2e-3` (no dot) is a *string*. Resolve such numbers as floats.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                   |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                   |\.[0-9_]+(?:[eE][-+][0-9]+)?
                   |[-+]?\.(?:inf|Inf|INF)
                   |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."))

REQUIRED_KEYS = {"train_steps", "policy", "task", "trainer"}
OPTIONAL_KEYS = {"logging", "checkpoints", SWEEP_KEY, EXCLUDE_KEY}
RESOLVED_KEYS = {"seed", "sweep", "slurm"}   # only in the config.yaml of a run

# keep_last: number of most recent checkpoints kept (null = all)
DEFAULTS = {
    "logging": {"every": 1, "chunk_size": 100},
    "checkpoints": {"every": 1000, "keep_last": 1},
}


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        config = yaml.load(f, Loader=_Loader)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: a config must be a mapping, got {type(config).__name__}.")
    return config


def dump_config(config: dict[str, Any]) -> str:
    return yaml.safe_dump(config, sort_keys=False)   # fails loudly on non-plain values


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `section.key=value` overrides (value parsed as YAML), returning a new config."""
    config = copy.deepcopy(config)
    for o in overrides:
        path, eq, value = o.partition("=")
        if not eq:
            raise ValueError(f"Override must look like 'a.b=value', got '{o}'.")
        *parents, leaf = path.split(".")
        d = config
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.load(value, Loader=_Loader)
    return config


def section(config: dict[str, Any], name: str) -> dict[str, Any]:
    """`logging` / `checkpoints` section completed with its defaults."""
    defaults = DEFAULTS[name]
    given = config.get(name) or {}
    if set(given) - set(defaults):
        raise ValueError(f"Unknown keys in config section `{name}`: {sorted(set(given) - set(defaults))} "
                         f"(known: {sorted(defaults)}).")
    out = {**defaults, **given}
    for k in ("every", "chunk_size"):
        if k in out and (type(out[k]) is not int or out[k] < 1):
            raise ValueError(f"`{name}.{k}` must be a positive integer, got {out[k]!r}.")
    if name == "checkpoints" and out["keep_last"] is not None and (type(out["keep_last"]) is not int or out["keep_last"] < 1):
        raise ValueError(f"`checkpoints.keep_last` must be a positive integer or null, got {out['keep_last']!r}.")
    return out


def check_config(config: dict[str, Any], extra_keys: set[str] = frozenset()):
    """Fail early on typos: an unknown key would otherwise be silently ignored. Registries must be
    filled (project components imported) to check the `which` of their sections."""
    registries = top_level_registries()
    allowed = REQUIRED_KEYS | OPTIONAL_KEYS | RESOLVED_KEYS | set(registries) | set(extra_keys)
    missing = REQUIRED_KEYS - set(config)
    unknown = set(config) - allowed
    if missing or unknown:
        raise ValueError(f"Config: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}.")
    if type(config["train_steps"]) is not int or config["train_steps"] < 1:
        raise ValueError(f"`train_steps` must be a positive integer, got {config['train_steps']!r}.")
    for name in DEFAULTS:
        section(config, name)
    for name, registry in registries.items():
        sec = config.get(name)
        if sec is None:
            continue
        if not isinstance(sec, dict) or "which" not in sec:
            raise ValueError(f"Config section `{name}` must be a mapping with a `which` key, got {sec!r}.")
        registry.get(sec["which"])   # raises with the available names


def parse_seeds(spec: Any) -> list[int]:
    """"0-4", "0,3,7-9", 3 or [0, 1] -> sorted list of seeds."""
    if isinstance(spec, list):
        return sorted(set(int(s) for s in spec))
    seeds = set()
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        seeds.update(range(int(a), int(b or a) + 1))
    return sorted(seeds)
