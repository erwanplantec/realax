"""Local experiment management: YAML configs, sweeps, seeds, run folders, resuming, SLURM.

    import realax.experiment as rxe

    @rxe.TASKS.register("sphere")
    def sphere(model_factory, dims=2): ...

    rxe.run_experiment("configs/es/sphere.yml", seeds="0-4")
    run = rxe.load_run("data/es/sphere/seed_0")

Command line: `realax run <config>`, `realax eval <config>`, `realax submit <config>`, `realax utils ids <config>`
(see realax.experiment.cli). Modules that import JAX (components, manager, runs) are loaded on
first use; the registries are filled with the built-in components when they are first accessed
from here.
"""
import importlib

from .registry import REGISTRIES, Registry
from .config import apply_overrides, check_config, load_config, parse_seeds, resolve_includes
from .sweep import expand
from .project import Project, find_project
from .runner import ConfigChanged, plan, run_experiment, run_one, smoke_test

_LAZY = {
    # registries: through components, so that the built-in components are registered
    "POLICIES": "components", "TASKS": "components", "TRAINERS": "components",
    "METRICS": "components", "EMITTERS": "components", "INTERVENTIONS": "components",
    "EVALS": "components", "FINALS": "components",
    "Components": "components", "Experiment": "components", "build": "components",
    "evaluate_run": "evaluation", "evaluate_experiment": "evaluation",
    "RunManager": "manager", "load_tree": "manager", "save_tree": "manager", "read_metrics": "manager",
    "read_evals": "manager", "read_final": "manager",
    "Run": "runs", "find_runs": "runs", "load_run": "runs",
}


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'realax.experiment' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
