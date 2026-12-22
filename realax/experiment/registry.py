"""String-keyed registries of components, selected in configs by a `which` key.

A config section {which: name, **kwargs} builds REGISTRY[name](*args, **kwargs). The name of a
registry is the config key of its section (`task:` -> TASKS): a project registry, e.g.
`NOISES = Registry("noise")`, makes `noise:` a valid config key.

    import realax.experiment as rxe

    @rxe.TASKS.register("rastrigin")
    def make_rastrigin(model_factory, dims=2):
        ...

A registry created with `top_level=False` is for sections nested in other ones (e.g. the
`emitter` of a qd trainer): its name is not a valid top-level key.

A builder declaring a `config` parameter also receives the whole resolved config (to read
project sections). Builders can build nested sections themselves with `REGISTRY.build(section)`.

No JAX import here.
"""
import inspect
from typing import Any, Callable

REGISTRIES: dict[str, "Registry"] = {}


class Registry:
    # ---
    def __init__(self, name: str, top_level: bool = True):
        if name in REGISTRIES:
            raise ValueError(f"A registry named {name!r} already exists.")
        self.name = name
        self.top_level = top_level
        self._items: dict[str, Callable] = {}
        REGISTRIES[name] = self
    # ---
    def register(self, name: str | None = None, obj: Callable | None = None):
        """Decorator `@R.register("name")` (name defaults to the function / class name), or
        direct call `R.register("name", obj)`."""
        def deco(fn: Callable) -> Callable:
            key = name or fn.__name__
            if key in self._items and self._items[key] is not fn:
                raise ValueError(f"{self.name} {key!r} is already registered ({self._items[key]}).")
            self._items[key] = fn
            return fn
        return deco if obj is None else deco(obj)
    # ---
    def __contains__(self, key: str) -> bool:
        return key in self._items
    # ---
    def __iter__(self):
        return iter(self._items)
    # ---
    def keys(self) -> list[str]:
        return sorted(self._items)
    # ---
    def get(self, which: str) -> Callable:
        if which not in self._items:
            raise ValueError(f"Unknown {self.name} {which!r}, available: {self.keys()}.")
        return self._items[which]
    # ---
    def build(self, section: dict[str, Any], *args, config: dict[str, Any] | None = None, **extra) -> Any:
        """Build {which: name, **kwargs} as self[name](*args, **kwargs, **extra)."""
        if not isinstance(section, dict) or "which" not in section:
            raise ValueError(f"Config section `{self.name}` must be a mapping with a `which` key, got {section!r}.")
        fn = self.get(section["which"])
        kwargs = {k: v for k, v in section.items() if k != "which"}
        clash = set(kwargs) & set(extra)
        if clash:
            raise ValueError(f"`{self.name}` keys {sorted(clash)} are set by realax, remove them from the config.")
        if config is not None and _accepts(fn, "config"):
            extra["config"] = config
        try:
            return fn(*args, **kwargs, **extra)
        except TypeError as e:
            raise TypeError(f"Building {self.name} {section['which']!r} ({fn}): {e}") from e
    # ---
    def __repr__(self) -> str:
        return f"Registry({self.name!r}, {self.keys()})"


# Built-in registries (filled by realax.experiment.components)
POLICIES = Registry("policy")
TASKS = Registry("task")
TRAINERS = Registry("trainer")
METRICS = Registry("metrics")
EMITTERS = Registry("emitter", top_level=False)
INTERVENTIONS = Registry("intervention", top_level=False)   # items of the `interventions` list
EVALS = Registry("eval", top_level=False)     # items of the `evals` list: periodic evaluations
FINALS = Registry("final", top_level=False)   # items of the `final` list: end-of-training scripts


def top_level_registries() -> dict[str, Registry]:
    return {name: r for name, r in REGISTRIES.items() if r.top_level}


def _accepts(fn: Callable, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params
