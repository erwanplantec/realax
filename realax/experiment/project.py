"""The project an experiment belongs to: folders and settings from its pyproject.toml.

A project is the nearest ancestor folder (of a config or run folder) whose pyproject.toml has a
[tool.realax] table. All settings are optional:

    [tool.realax]
    imports = ["mypkg.components"]   # modules registering the project's components (TASKS...)
    configs = "configs"              # configs/<xx>/<cfg>.yml -> data/<xx>/<cfg>/
    data = "data"
    notes = "notes/experiments"      # notes/experiments/<xx>/<cfg>.md
    board = "notes/board"            # notes board of `realax ui`: board.json + extra notes <id>.md
    plots = "plots"                  # plots saved by the plot tool of `realax ui` (svg)
    logs = "logs"                    # SLURM logs and generated sbatch scripts
    extra_keys = []                  # extra top-level config keys read by the components

    [tool.realax.ui]                 # see realax.ui (`realax ui`)
    headline = ["best_fitness", "coverage"]   # metrics shown in the tables / above the curves
    [tool.realax.slurm]              # see realax.experiment.slurm
    options = {gpus = 1, cpus-per-task = 8, mem = "32G", time = "04:00:00"}
    setup = ["uv sync --locked"]
    command = "uv run --locked realax"

No JAX import here.
"""
import importlib, sys, tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_KEYS = {"imports", "configs", "data", "notes", "board", "plots", "logs", "extra_keys", "slurm", "ui"}


@dataclass
class Project:
    root: Path
    settings: dict[str, Any] = field(default_factory=dict)
    # ---
    def _dir(self, name: str, default: str) -> Path:
        return self.root / self.settings.get(name, default)
    # ---
    @property
    def configs(self) -> Path:
        return self._dir("configs", "configs")
    # ---
    @property
    def data(self) -> Path:
        return self._dir("data", "data")
    # ---
    @property
    def notes(self) -> Path:
        return self._dir("notes", "notes/experiments")
    # ---
    @property
    def board(self) -> Path:
        return self._dir("board", "notes/board")
    # ---
    @property
    def plots(self) -> Path:
        return self._dir("plots", "plots")
    # ---
    @property
    def logs(self) -> Path:
        return self._dir("logs", "logs")
    # ---
    @property
    def imports(self) -> list[str]:
        return list(self.settings.get("imports", []))
    # ---
    @property
    def extra_keys(self) -> set[str]:
        return set(self.settings.get("extra_keys", []))
    # ---
    @property
    def slurm(self) -> dict[str, Any]:
        return dict(self.settings.get("slurm", {}))
    # ---
    def experiment_name(self, config_path: str | Path) -> Path:
        """configs/<xx>/<cfg>.yml -> <xx>/<cfg> (a config outside configs/: <cfg>)."""
        path = Path(config_path).resolve()
        configs = self.configs.resolve()
        rel = path.relative_to(configs) if path.is_relative_to(configs) else Path(path.name)
        return rel.with_suffix("")
    # ---
    def data_dir(self, config_path: str | Path) -> Path:
        """configs/<xx>/<cfg>.yml -> data/<xx>/<cfg>"""
        return self.data / self.experiment_name(config_path)
    # ---
    def note_path(self, config_path: str | Path) -> Path:
        return self.notes / self.experiment_name(config_path).with_suffix(".md")
    # ---
    def import_components(self, extra: list[str] = ()):
        """Import the modules registering the project's components (project root on sys.path)."""
        root = str(self.root.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        for module in [*self.imports, *extra]:
            importlib.import_module(module)


def _read_settings(pyproject: Path) -> dict[str, Any] | None:
    with open(pyproject, "rb") as f:
        settings = tomllib.load(f).get("tool", {}).get("realax")
    if settings is not None and set(settings) - PROJECT_KEYS:
        raise ValueError(f"{pyproject}: unknown [tool.realax] keys {sorted(set(settings) - PROJECT_KEYS)} "
                         f"(known: {sorted(PROJECT_KEYS)}).")
    return settings


def find_project(start: str | Path | None = None) -> Project:
    """Project of `start` (a file or folder, default: the current folder): nearest ancestor with
    a pyproject.toml holding [tool.realax]; otherwise `start` itself (when it is a folder, else the
    current folder) with default settings."""
    start = Path(start or Path.cwd()).resolve()
    for folder in [start, *start.parents] if start.is_dir() else start.parents:
        pyproject = folder / "pyproject.toml"
        if pyproject.is_file():
            settings = _read_settings(pyproject)
            if settings is not None:
                return Project(folder, settings)
    return Project(start if start.is_dir() else Path.cwd().resolve(), {})
