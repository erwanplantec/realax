"""Experiment configs: loading, overrides, validation, seeds.

One config file = one experiment (every sweep combo x every seed). Top-level keys:

    train_steps: 1000
    policy:  {which: mlp, ...}        # POLICIES: the parameters to optimize
    task:    {which: brax, ...}       # TASKS: built with the policy's model_factory
    trainer: {which: es, ...}         # TRAINERS: es, qd, grad (+ project ones)
    metrics: {which: ..., ...}        # optional METRICS: extra logged metrics
    logging: {every: 1, chunk_size: 100}
    checkpoints: {every: 1000, keep_last: 1}
    interventions: [{which: ..., ...}]   # optional INTERVENTIONS, applied after every step
    evals: [{which: ..., every: 100, name: ..., jit: true, ...}]   # optional EVALS (periodic)
    final: [{which: ..., name: ..., ...}]                          # optional FINALS (end of training)
    sweep_on: ...                     # optional, see realax.experiment.sweep
    sweep_exclude: ...

Plus the sections of project registries and the project's `extra_keys`. `seed`, `sweep` and
`slurm` are written by the runner into the config.yaml of each run.

Includes: any string value ending in .yml / .yaml is replaced by the content of that file
(recursively), anywhere in the config, also in `sweep_on` values, so whole blocks can be swept:

    policy: blocks/policies/mlp_small.yml
    sweep_on:
      policy: [blocks/policies/mlp_small.yml, blocks/policies/mlp_large.yml]

Paths are relative to the project's configs folder, or to the including file when they start with
./ or ../. The config.yaml of a run holds the resolved config: editing an included file changes the
config of the runs that use it (resuming them is refused).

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
OPTIONAL_KEYS = {"logging", "checkpoints", "interventions", "evals", "final", SWEEP_KEY, EXCLUDE_KEY}
# read by the runner between chunks / after training: changing them does not change the training
EVAL_KEYS = ("evals", "final")
RESOLVED_KEYS = {"seed", "sweep", "slurm"}   # only in the config.yaml of a run

# keep_last: number of most recent checkpoints kept (null = all)
DEFAULTS = {
    "logging": {"every": 1, "chunk_size": 100},
    "checkpoints": {"every": 1000, "keep_last": 1},
}


INCLUDE_SUFFIXES = (".yml", ".yaml")


def _load_yaml(path: str | Path) -> Any:
    with open(path) as f:
        return yaml.load(f, Loader=_Loader)


def load_config(path: str | Path) -> dict[str, Any]:
    config = _load_yaml(path)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: a config must be a mapping, got {type(config).__name__}.")
    return config


def is_include(value: Any) -> bool:
    return isinstance(value, str) and value.endswith(INCLUDE_SUFFIXES)


def resolve_includes(obj: Any, configs_dir: Path, here: Path, skip: tuple[str, ...] = (),
                     _stack: tuple[Path, ...] = ()) -> Any:
    """Replace every include (string ending in .yml / .yaml) by the content of its file, recursively.
    `here`: folder of the file obj comes from (for ./ and ../ paths). `skip`: top-level keys left
    untouched (sweep_on / sweep_exclude, resolved after the sweep is expanded)."""
    if is_include(obj):
        base = here if obj.startswith(("./", "../")) else configs_dir
        path = (base / obj).resolve()
        if not path.is_file():
            raise ValueError(f"Included config file {obj!r} not found ({path}). Paths are relative to "
                             f"{configs_dir}, or to the including file when they start with ./ or ../.")
        if path in _stack:
            raise ValueError(f"Circular include: {' -> '.join(str(p) for p in (*_stack, path))}.")
        return resolve_includes(_load_yaml(path), configs_dir, path.parent, (), (*_stack, path))
    if isinstance(obj, dict):
        return {k: v if k in skip else resolve_includes(v, configs_dir, here, (), _stack) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_includes(v, configs_dir, here, (), _stack) for v in obj]
    return obj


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
    ivs = config.get("interventions")
    if ivs is not None:
        from .registry import INTERVENTIONS
        if not isinstance(ivs, list) or not all(isinstance(iv, dict) and "which" in iv for iv in ivs):
            raise ValueError(f"`interventions` must be a list of mappings with a `which` key, got {ivs!r}.")
        for iv in ivs:
            INTERVENTIONS.get(iv["which"])
    evaluation_sections(config, check=True)


def evaluation_sections(config: dict[str, Any], check: bool = False) -> tuple[list[dict], list[dict]]:
    """The `evals` and `final` lists of a config, normalized: dicts with `name` (default: `which`),
    `which`, `kwargs` (passed to the builder) and, for evals, `every` (default: checkpoints.every)
    and `jit` (default true). Names are unique across both lists (they prefix the logged metrics).
    check: also check that the `which` are registered."""
    from .registry import EVALS, FINALS
    every_default = section(config, "checkpoints")["every"]
    out, names = ([], []), set()
    for key, registry, own, lst in (("evals", EVALS, ("name", "every", "jit"), out[0]),
                                    ("final", FINALS, ("name",), out[1])):
        items = config.get(key)
        if items is None:
            continue
        if not isinstance(items, list) or not all(isinstance(it, dict) and "which" in it for it in items):
            raise ValueError(f"`{key}` must be a list of mappings with a `which` key, got {items!r}.")
        for it in items:
            name = it.get("name", it["which"])
            if not isinstance(name, str) or not name or "/" in name:
                raise ValueError(f"`{key}`: name must be a non-empty string without '/', got {name!r}.")
            if name in names:
                raise ValueError(f"`{key}`: name {name!r} is used twice (evals and final items need unique "
                                 f"names: give them `name:`).")
            names.add(name)
            if check:
                registry.get(it["which"])
            sec = {"name": name, "which": it["which"],
                   "kwargs": {k: v for k, v in it.items() if k not in ("which", *own)}}
            if key == "evals":
                sec["every"], sec["jit"] = it.get("every", every_default), it.get("jit", True)
                if type(sec["every"]) is not int or sec["every"] < 1:
                    raise ValueError(f"`evals` {name!r}: every must be a positive integer, got {sec['every']!r}.")
                if not isinstance(sec["jit"], bool):
                    raise ValueError(f"`evals` {name!r}: jit must be true or false, got {sec['jit']!r}.")
            lst.append(sec)
    return out


def parse_seeds(spec: Any) -> list[int]:
    """"0-4", "0,3,7-9", 3 or [0, 1] -> sorted list of seeds."""
    if isinstance(spec, list):
        return sorted(set(int(s) for s in spec))
    seeds = set()
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        seeds.update(range(int(a), int(b or a) + 1))
    return sorted(seeds)
