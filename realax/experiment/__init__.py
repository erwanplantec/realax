"""Local experiment management: YAML configs, sweeps, seeds, run folders, resuming, SLURM.

    import realax.experiment as rxe

    @rxe.TASKS.register("sphere")
    def sphere(model_factory, dims=2): ...

    rxe.run_experiment("configs/es/sphere.yml", seeds="0-4")
    run = rxe.load_run("data/es/sphere/seed_0")

Command line: `realax run <config>`, `realax submit <config>` (see realax.experiment.cli).
"""
from .registry import EMITTERS, METRICS, POLICIES, REGISTRIES, TASKS, TRAINERS, Registry
from .config import apply_overrides, check_config, load_config, parse_seeds
from .sweep import expand
from .project import Project, find_project
from . import components as _components   # registers the built-in components
from .components import Components, Experiment, build
from .manager import RunManager, load_tree, read_metrics, save_tree
from .runner import ConfigChanged, plan, run_experiment, run_one, smoke_test
from .runs import Run, find_runs, load_run
