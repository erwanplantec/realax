"""Reading runs back.

    from realax.experiment import load_run, find_runs
    run = load_run("data/<xx>/<cfg>/seed_0")
    run.metrics              # DataFrame (needs pandas), run.read_metrics(): list of dicts
    run.evals                # evals.jsonl as a DataFrame (one row per evaluation and step)
    run.final                # final.yaml: {script name: {state, step, metrics?, error?}}
    run.checkpoints          # steps available
    run.load_checkpoint()    # last train state (numpy leaves)
    run.solution()           # trainer.get_solution of the last checkpoint (ES)
"""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from .config import load_config
from .manager import load_tree, read_evals, read_final, read_metrics, read_status, saved_steps, unwrap_keys
from .project import Project, find_project


@dataclass
class Run:
    """A run folder (.../seed_<N>)."""
    dir: Path
    config: dict[str, Any]
    project: Project
    # ---
    @cached_property
    def experiment(self):
        """The experiment rebuilt from config.yaml (the project's components are imported)."""
        from .components import build
        self.project.import_components()
        return build(self.config, self.project.extra_keys)
    # ---
    @property
    def trainer(self):
        return self.experiment.trainer
    # ---
    @property
    def status(self) -> dict[str, Any] | None:
        return read_status(self.dir)
    # ---
    def read_metrics(self) -> list[dict[str, Any]]:
        return read_metrics(self.dir)
    # ---
    @property
    def metrics(self):
        """metrics.jsonl as a DataFrame."""
        import pandas as pd
        return pd.DataFrame(self.read_metrics())
    # ---
    def read_evals(self) -> list[dict[str, Any]]:
        return read_evals(self.dir)
    # ---
    @property
    def evals(self):
        """evals.jsonl as a DataFrame (columns `<name>/<metric>`; one row per evaluation and step)."""
        import pandas as pd
        return pd.DataFrame(self.read_evals())
    # ---
    @property
    def final(self) -> dict[str, Any]:
        """final.yaml: results of the end-of-training scripts."""
        return read_final(self.dir)
    # ---
    @property
    def checkpoints(self) -> list[int]:
        return saved_steps(self.dir / "ckpts")
    # ---
    def load_checkpoint(self, step: int | None = None, numpy: bool = True) -> Any:
        """Train state after `step` steps (default: the last checkpoint)."""
        import jax
        import numpy as np
        if not self.checkpoints:
            raise FileNotFoundError(f"No checkpoint in {self.dir / 'ckpts'}.")
        step = self.checkpoints[-1] if step is None else step
        state = load_tree(self.dir / "ckpts" / f"step-{step}.eqx", self.experiment.state_like)
        return jax.tree.map(np.asarray, unwrap_keys(state)) if numpy else state
    # ---
    def solution(self, step: int | None = None) -> Any:
        """trainer.get_solution(state) of a checkpoint (trainers that define it, e.g. ES)."""
        return self.trainer.get_solution(self.load_checkpoint(step, numpy=False))


def load_run(run_dir: str | Path) -> Run:
    run_dir = Path(run_dir).resolve()
    return Run(run_dir, load_config(run_dir / "config.yaml"), find_project(run_dir))


def find_runs(folder: str | Path) -> list[Path]:
    """All run folders under an experiment, a combo, or a run folder, sorted by (combo, seed)."""
    folder = Path(folder)
    if (folder / "config.yaml").exists():
        return [folder]
    runs = [p.parent for p in folder.glob("**/seed_*/config.yaml")]
    return sorted(runs, key=lambda p: (str(p.parent), int(p.name.removeprefix("seed_"))))
