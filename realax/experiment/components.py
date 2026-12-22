"""Building an experiment from a resolved config, and the built-in components.

Build order (fixed):
1. policy  = POLICIES[which](**kwargs, key=jr.key(0))   an equinox module (or any pytree); its
   array leaves are the parameters to optimize (`params_like`, also the initial ES mean), the
   rest is static: model_factory(params) rebuilds the policy.
2. task    = TASKS[which](model_factory, **kwargs)      task(params, key, data) -> (fitness, info)
   (qd: (fitness, descriptors, info); grad: (loss, info)).
3. trainer = TRAINERS[which](components, train_steps=..., **kwargs)   a realax BaseTrainer;
   with an `interventions` list in the config, each item builds
   INTERVENTIONS[which](components, **kwargs) (a realax Intervention), passed as
   `interventions=[...]` to the trainer builder.
4. metrics = METRICS[which](**kwargs)                    optional fn(state, step_data) -> dict,
   added to the trainer's default metrics.
5. on first use (Experiment.evals / .finals), each item of the `evals` / `final` lists:
   EVALS[which](experiment, **kwargs) -> fn(state, key) -> dict of metrics, run every `every`
   steps by the runner; FINALS[which](experiment, **kwargs) -> fn(state, key, run_dir) -> dict
   or None, run once training is done (see realax.experiment.evaluation).

Built-in components:
    policies: array (a plain array), mlp (realax.models.MLPPolicy)
    tasks:    brax, gymnax, kheperax (`qd: true` for the QD version) (when their dependencies are
              installed)
    trainers: es (EvosaxTrainer), qd (QDTrainer), grad (OptaxTrainer)
    emitters (qd trainer, `emitter:` section): mixing (qdax MixingEmitter: isoline variation and
              optional gaussian mutation)
"""
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from .config import check_config, evaluation_sections
from .registry import EMITTERS, EVALS, FINALS, INTERVENTIONS, METRICS, POLICIES, TASKS, TRAINERS


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

@dataclass
class Components:
    """What trainer builders receive."""
    config: dict[str, Any]
    policy: Any                         # policy built with key 0
    params_like: Any                    # its array leaves
    model_factory: Callable[[Any], Any] # params -> policy
    init_params: Callable[[jax.Array], Any]  # key -> params of a freshly initialized policy
    task: Callable


@dataclass
class Eval:
    """A periodic evaluation: fn(bare state, key) -> dict, at steps multiple of `every` and at the
    last step."""
    name: str
    every: int
    fn: Callable
    jit: bool = True


@dataclass
class Final:
    """An end-of-training script: fn(bare state, key, run_dir) -> dict or None."""
    name: str
    fn: Callable


@dataclass
class Experiment:
    config: dict[str, Any]
    components: Components
    trainer: Any
    # ---
    @cached_property
    def state_like(self) -> Any:
        """Structure, shapes and dtypes of the train state (nothing is computed)."""
        return jax.eval_shape(self.trainer.init_state, jr.key(0))
    # ---
    @cached_property
    def evals(self) -> list[Eval]:
        """The `evals` of the config, built (jitted unless `jit: false`)."""
        out = []
        for sec in evaluation_sections(self.config)[0]:
            fn = EVALS.build({"which": sec["which"], **sec["kwargs"]}, self, config=self.config)
            out.append(Eval(sec["name"], sec["every"], jax.jit(fn) if sec["jit"] else fn, sec["jit"]))
        return out
    # ---
    @cached_property
    def finals(self) -> list[Final]:
        """The `final` scripts of the config, built."""
        return [Final(sec["name"], FINALS.build({"which": sec["which"], **sec["kwargs"]}, self, config=self.config))
                for sec in evaluation_sections(self.config)[1]]


def build(config: dict[str, Any], extra_keys: set[str] = frozenset()) -> Experiment:
    """Build the experiment of a resolved config (no `sweep_on`). The project's components must be
    imported (Project.import_components) for its registries to be filled."""
    check_config(config, extra_keys)

    policy_cfg = config["policy"]
    policy = POLICIES.build(policy_cfg, key=jr.key(0), config=config)
    params_like, statics = eqx.partition(policy, eqx.is_array)
    model_factory = lambda params: eqx.combine(params, statics)
    init_params = lambda key: eqx.filter(POLICIES.build(policy_cfg, key=key, config=config), eqx.is_array)

    task = TASKS.build(config["task"], model_factory, config=config)
    components = Components(config, policy, params_like, model_factory, init_params, task)

    metrics_fn = METRICS.build(config["metrics"], config=config) if config.get("metrics") else None
    extra = {}
    if config.get("interventions"):   # only then: project trainers need not accept the argument
        extra["interventions"] = [INTERVENTIONS.build(iv, components, config=config)
                                  for iv in config["interventions"]]
    trainer = TRAINERS.build(config["trainer"], components, train_steps=config["train_steps"],
                             metrics_fn=metrics_fn, config=config, **extra)
    return Experiment(config, components, trainer)


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

@POLICIES.register("array")
def array_policy(shape: int | list[int], init: str = "zeros", scale: float = 1.0, value: float = 0.0, *,
                 key: jax.Array) -> jax.Array:
    """A plain array of parameters. init: zeros, constant (value), normal (scale * N(0, 1)),
    uniform (U(-scale, scale))."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if init == "zeros":
        return jnp.zeros(shape)
    if init == "constant":
        return jnp.full(shape, float(value))
    if init == "normal":
        return scale * jr.normal(key, shape)
    if init == "uniform":
        return jr.uniform(key, shape, minval=-scale, maxval=scale)
    raise ValueError(f"policy array: unknown init {init!r} (zeros, constant, normal, uniform).")


@POLICIES.register("mlp")
def mlp_policy(in_size: int | None = None, out_size: int | None = None, env: str | None = None, *,
               key: jax.Array, **kwargs):
    """realax.models.MLPPolicy; in_size / out_size / discrete default to those of `env`
    (realax.tasks.ENV_SPACES)."""
    from ..models import MLPPolicy
    if env is not None:
        from ..tasks import ENV_SPACES
        if env not in ENV_SPACES:
            raise ValueError(f"policy mlp: no dimensions known for env {env!r}, give in_size / out_size.")
        obs, act, discrete = ENV_SPACES[env]
        in_size, out_size = in_size or obs, out_size or act
        kwargs.setdefault("discrete", discrete)
    if in_size is None or out_size is None:
        raise ValueError("policy mlp: give in_size and out_size, or env.")
    return MLPPolicy(in_size, out_size, key=key, **kwargs)


# ---------------------------------------------------------------------------
# Tasks (env wrappers, only if their dependencies are installed)
# ---------------------------------------------------------------------------

try:
    from ..tasks._brax import BraxTask

    @TASKS.register("brax")
    def brax_task(model_factory, env: str, max_steps: int = 1000, backend: str = "positional",
                  env_kwargs: dict | None = None):
        return BraxTask(env, max_steps, model_factory, backend=backend, env_kwargs=env_kwargs or {})
except ImportError:
    pass

try:
    from ..tasks._gymnax import GymnaxTask

    @TASKS.register("gymnax")
    def gymnax_task(model_factory, env: str, max_steps: int | None = None):
        return GymnaxTask(env, model_factory, max_steps=max_steps)
except ImportError:
    pass

try:
    from ..tasks._kheperax import KheperaxTask

    @TASKS.register("kheperax")
    def kheperax_task(model_factory, maze: str = "standard", has_target: bool = False, max_steps: int = 250,
                      config_kwargs: dict | None = None, robot_kwargs: dict | None = None, qd: bool = False):
        """qd: QD version, descriptors = final position (for the qd trainer)."""
        task = KheperaxTask(maze, has_target, max_steps, model_factory,
                            config_kwargs=config_kwargs, robot_kwargs=robot_kwargs)
        return task.qd() if qd else task
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Trainers
# ---------------------------------------------------------------------------

@TRAINERS.register("es")
def es_trainer(c: Components, *, train_steps: int, strategy: str, popsize: int, **kwargs):
    """EvosaxTrainer; kwargs: maximize, es_kws, eval_reps, init_std, n_devices..."""
    from ..training.evo.es import EvosaxTrainer
    return EvosaxTrainer(train_steps, strategy, c.task, c.params_like, popsize=popsize, **kwargs)


@TRAINERS.register("qd")
def qd_trainer(c: Components, *, train_steps: int, emitter: dict, grid_shape: list[int] | None = None, **kwargs):
    """QDTrainer; `emitter` is an EMITTERS section; kwargs: grid_shape, bd_minval, bd_maxval,
    maximize, eval_reps, init_std, qd_offset, n_devices..."""
    from ..training.qd import QDTrainer
    grid_shape = None if grid_shape is None else tuple(grid_shape)
    return QDTrainer(EMITTERS.build(emitter), c.task, train_steps, c.params_like, grid_shape=grid_shape, **kwargs)


@TRAINERS.register("grad")
def grad_trainer(c: Components, *, train_steps: int, optimizer: str = "adam", **kwargs):
    """OptaxTrainer minimizing the task (a loss); parameters are initialized by the policy (with the
    run's key); kwargs: learning_rate, opt_kws."""
    from ..training.grad import OptaxTrainer
    kwargs.setdefault("progress_bar", False)
    return OptaxTrainer(train_steps, optimizer, c.init_params, c.task, **kwargs)


# ---------------------------------------------------------------------------
# Emitters
# ---------------------------------------------------------------------------

@EMITTERS.register("mixing")
def mixing_emitter(batch_size: int, iso_sigma: float = 0.05, line_sigma: float = 0.1,
                   variation_percentage: float = 1.0, mutation_sigma: float = 0.0):
    """qdax MixingEmitter: isoline variation (iso_sigma, line_sigma) for variation_percentage of
    the batch, gaussian mutation (mutation_sigma) for the rest."""
    from qdax.core.emitters.mutation_operators import isoline_variation
    from qdax.core.emitters.standard_emitters import MixingEmitter

    def mutation(x, key):
        return jax.tree.map(lambda l: l + mutation_sigma * jr.normal(key, l.shape), x)

    return MixingEmitter(mutation_fn=mutation,
                         variation_fn=partial(isoline_variation, iso_sigma=iso_sigma, line_sigma=line_sigma),
                         variation_percentage=variation_percentage, batch_size=batch_size)
