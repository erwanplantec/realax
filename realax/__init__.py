"""realax: wrappers for evolutionary / gradient optimization in JAX (realax.training), tasks
(realax.tasks), models (realax.models) and local experiment management (realax.experiment).

Submodules are imported on first use (`rx.EvosaxTrainer`, `rx.tasks`...), so that light entry
points (`realax utils ids`) do not import JAX and the optional backends.
"""
import importlib

_SUBMODULES = ("training", "tasks", "models", "experiment")
_STAR_SOURCES = ("training", "tasks", "models")   # rx.<name> looks names up there, in this order


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    for sub in _STAR_SOURCES:
        module = importlib.import_module(f".{sub}", __name__)
        public = getattr(module, "__all__", None)
        if hasattr(module, name) and (public is None or name in public) and not name.startswith("_"):
            value = getattr(module, name)
            globals()[name] = value
            return value
    raise AttributeError(f"module 'realax' has no attribute {name!r}")


def __dir__():
    names = set(globals()) | set(_SUBMODULES)
    for sub in _STAR_SOURCES:
        module = importlib.import_module(f".{sub}", __name__)
        names |= set(getattr(module, "__all__", [n for n in dir(module) if not n.startswith("_")]))
    return sorted(names)
