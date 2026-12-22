# Realax
Set of wrappers and utilities for evolutionary optimization / gradient optimization in JAX, and local experiment management (YAML configs, sweeps, seeds, run folders, resuming, SLURM).

# Install

Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```
cd realax
uv sync                 # core: jax, equinox, optax, evosax
uv sync --all-extras    # + rl (brax, gymnax), qd (qdax, kheperax)
uv run pytest tests     # tests
```

jax is pinned to 0.11.2 (CUDA 12 on Linux, Metal through `jax-graft` on Apple silicon; `JAX_PLATFORMS=cpu` to use the CPU). realax uses evosax >= 0.3 and qdax >= 0.5.


# Training

realax implements few wrappers allowing to optimize your models w.r.t to some tasks (i.e fitness/loss function) in a few lines while taking advantage of JAX acceleration.  

## ES

realax implements wrappers around evosax managing training loops and data collection in an optimized way (scanned loops...). realax also supports multi device parrellization, you jjst have to pass the number of device the trainer should use and that's it (user should make sure the population size is actially divisible by the number of devices).

```python
import realax as rx
import jax.random as jr
import jax.numpy as jnp

# 1. define your fitness function
def rastrigin(x, key=None, data=None):
	x = jnp.clip(x, -5.12, 5.12)
	n = x.shape[0]
	A = 10.
	y = A*n + jnp.sum(jnp.square(x) - A*jnp.cos(2*jnp.pi*x))
	return y, dict()

# 2. Set your model parameters structure
dims = 2
prms = jnp.zeros((dims,))

# 3. Instantiate your trainer
trainer = rx.EvosaxTrainer(
	train_steps=32, # number of training steps
	strategy="CMA_ES", # name of an evosax algorithm (see evosax.algorithms.algorithms) or an algorithm following evosax API
	task=rastrigin,
	params_like=prms,  # initial parameters: initial mean (distribution-based) or center of the initial population (population-based)
	maximize=False, # fitness is maximized by default
	popsize=32,  # es population size
	eval_reps=1, # number of evaluation per indiviual (results are averages to get the individual fitness)
	n_devices=1. # number of devices to parallelize training over
)

# 3. Run es and colect data
final_es_state, data = trainer.init_and_train(jr.key(1))

# training loop can also be unrolled with fori_loop instead of scan allowing to save lot of memory
final_es_state = trainer.init_and_train_(jr.key(1)) # use fori_loop instead of scan
```
EvosaxTrainer can use any evosax strategy by either passing the name of the strategy or an actual instance of it as the `strategy` argument. It can also manage any strategy following the evosax API. Options of a strategy given by name (e.g `fitness_shaping_fn`, `optimizer`) are passed with `es_kws`. `trainer.get_solution(state)` returns the current solution as a pytree (mean of distribution-based algorithms, best solution of population-based ones).

A third loop, `init_and_train__`, runs a python for loop over generations; for ES, `trainer.train__(state, key, jit_eval=False, vmap_eval=False)` allows non jittable / non vmappable tasks.

realax also provide a shorthand function to evolve parameters

```python
evolved_prms, final_es_state, data = rx.evolve(
	prms, 
	rastrigin,
	jr.key(1),
	popsize=32,
	strategy="CMA_ES",
	maximize=False,
)
```

## Grad

API for gradient optimization is very similar to the ES one

```python
import realax as rx
import jax.numpy as jnp
import jax.random as jr

# 1. define your fitness function
def rastrigin(x, key=None, data=None):
	x = jnp.clip(x, -5.12, 5.12)
	n = x.shape[0]
	A = 10.
	y = A*n + jnp.sum(jnp.square(x) - A*jnp.cos(2*jnp.pi*x))
	return y, dict()

# 2. Set your model constructor
initializer = lambda key:  jr.normal(key, (2,))

# 3. Instamtiate trainer
trainer = rx.OptaxTrainer(
	epochs=64,
	optimizer="adamw",
	initializer=initializer,
	loss_fn=rastrigin,
	learning_rate=1e-3
)

# 4. Optimize params
final_state, data = trainer.init_and_train(jr.key(2)) #type:ignore

losses = data["metrics"]["loss"]
```

As with ES, any optimizer supported by optax can be passed to the trainer as a string but it can also manage any optimizer following the optax API by passing an instance of it instead of a string.

and as with ES we have a shorter function allowing to do the same training
```python
params, final_state, data = rx.optimize(
	initializer(jr.key(1)),
	rastrigin,
	jr.key(2),
	optimizer="adamw"
)
```

## Interventions

Every trainer accepts `interventions=[...]`: subclasses of `rx.Intervention`, applied in order after each training step (in every loop, inside the jitted ones):

```python
class ResetMean(rx.Intervention):
	every: int = eqx.field(static=True)

	def initialize(self, key, train_state):          # intervention state (default: None)
		return jnp.zeros((), jnp.int32)

	def __call__(self, train_state, count, key):      # -> (train_state, intervention_state)
		mean = jnp.where(count % self.every == self.every - 1, 0., train_state.mean)
		return train_state.replace(mean=mean), count + 1

es = rx.EvosaxTrainer(..., interventions=[ResetMean(every=100)])
state = es.init_and_train_(key)        # IntervenedState(train_state, intervention_states)
```

With interventions, the loops carry an `rx.IntervenedState`: start them from `trainer.init_state(key)` (`init_and_train*` do), not `trainer.initialize(key)`. Metrics and `get_solution` receive the bare train state (`rx.unwrap(state)`). In experiment configs, `interventions:` is a list of sections of the `rxe.INTERVENTIONS` registry (builders receive the components, like trainers).

# Tasks

Tasks follow the base classes of `realax.tasks` (trainers accept any callable with the same signature, the base classes add shared routines and make the contract explicit):

| class | signature |
|---|---|
| `Task` | `task(params, key, data=None) -> (fitness, info)`; `task.evaluate(params, key, reps=5)`, `task.evaluate_population(pop, key)` |
| `QDTask` | `task(params, key, data=None) -> (fitness, descriptors, info)`, with `descriptor_dim / _min / _max` (used by `QDTrainer` as default grid bounds) |
| `EnvTask` | a `Task` rolling out `model_factory(params)` (a `realax.models.Policy`) in an environment for at most `max_steps` steps |

```python
class Sphere(rx.Task):
	def __call__(self, params, key, data=None):
		return jnp.sum(params ** 2), {}
```

`EnvTask` implements the rollout once (one `lax.scan`; env and policy states frozen at the end of the episode); an environment only adapts `env_reset(key, data) -> (obs, env_state)` and `env_step(key, env_state, action, data) -> (obs, env_state, reward, done)`, and can override `fitness(rollout)` (default: sum of rewards) and `info(rollout)` (default: episode length). Per-step data is only kept when asked, with `record_fn(transition)` (e.g. `record_fn=lambda t: t.obs`), so evaluating populations does not store whole trajectories. `task.rollout(params, key)` returns the `Rollout` (final states, total reward, length, trajectory).

Wrappers: `BraxTask`, `GymnaxTask` (`data`, if given, replaces the env params) and `KheperaxTask` (`info["descriptors"]` = final position; `task.qd()` is its `QDTask` version). Environments are given by name or as instances following the brax / gymnax APIs. `MultiTask` sums several tasks, `AsQDTask(task, descriptor_dim, ...)` turns a task with descriptors in its info into a `QDTask`, `MetaEvoTask` evolves with an inner ES.

# Models

`realax.models` holds model implementations (equinox modules: only their array leaves are optimized, tasks rebuild them with `model_factory(params)`):

| | |
|---|---|
| `Policy` | interface of the policies rolled out by `EnvTask`: `policy(obs, state, key) -> (action, state)`, `policy.initialize(key) -> state` (None if stateless) |
| `MLPPolicy` | stateless MLP policy (`discrete=True`: argmax action) |

# Experiments

`realax.experiment` runs experiments defined by YAML configs and keeps everything in plain files (no external service). One config = one experiment = every sweep combo × every seed. See `examples/project` for a complete project.

A project declares its settings in its `pyproject.toml`, and registers its components in registries that configs select with `which:`:

```toml
[tool.realax]
imports = ["components"]   # modules registering the project's components
```

```python
# components.py
import realax.experiment as rxe

@rxe.TASKS.register("rastrigin")
def rastrigin(model_factory):
    def task(params, key, data=None):
        x = model_factory(params)
        return 10. * x.shape[0] + jnp.sum(x**2 - 10. * jnp.cos(2 * jnp.pi * x)), {}
    return task
```

```yaml
# configs/es/rastrigin.yml
train_steps: 500
policy:  {which: array, shape: [10], init: constant, value: 3.0}   # parameters to optimize
task:    {which: rastrigin}                                        # built with the policy's model_factory
trainer: {which: es, strategy: CMA_ES, popsize: 64, maximize: false}
checkpoints: {every: 100, keep_last: 1}
sweep_on:
  trainer:
    strategy: [CMA_ES, SNES]
```

```
uv run realax run configs/es/rastrigin.yml --seeds 0-4     # all combos x seeds; resumes / skips finished runs
uv run realax run configs/es/rastrigin.yml --list          # combos
uv run realax utils ids configs/es/rastrigin.yml --seeds 0-4 --where trainer=snes   # task ids, statuses, launch commands
uv run realax run configs/es/rastrigin.yml --combo 1,2 --seeds 0-4                 # only some combos
uv run realax run configs/es/rastrigin.yml --smoke         # 2 steps of every combo, nothing written
uv run realax submit configs/es/rastrigin.yml --seeds 0-4  # SLURM job array (settings in [tool.realax.slurm])
```

Blocks of config can live in their own files: any string ending in `.yml` / `.yaml` is replaced by the content of that file (paths relative to `configs/`, or to the including file with `./` and `../`; includes can include). This allows sweeping over whole blocks:

```yaml
policy: blocks/policies/vector10.yml
sweep_on:
  trainer: [blocks/trainers/cma_es.yml, blocks/trainers/snes.yml]   # combos trainer=cma_es, trainer=snes
```

`--set` overrides reach into included blocks (`--set policy.value=1.5`). The `config.yaml` of each run holds the resolved config, so editing a block changes the config of the runs using it (resuming them is refused).

Runs are written to `data/es/rastrigin/<combo>/seed_<N>/`: `config.yaml` (resolved config), `git.yaml` and `git.diff` (provenance), `metrics.jsonl` (the trainer's metrics, one row per step), `ckpts/step-<S>.eqx` and `status.yaml`. Training runs in jitted chunks; metrics and checkpoints are written between chunks. Read runs back with

```python
run = rxe.load_run("data/es/rastrigin/strategy=CMA_ES/seed_0")
run.metrics             # DataFrame
run.load_checkpoint()   # last train state
run.solution()          # evolved parameters
```

Built-in components: policies `array`, `mlp`; tasks `brax`, `gymnax`, `kheperax`; trainers `es`, `qd`, `grad`; qd emitter `mixing`. Project registries (`rxe.Registry("intervention")`) add their own config sections.

# TODO:
- utilities for easily using non-jittable functions (uncompiled training/env loops, callback utilities)
- Jumanji wrapper
- RL trainers (`realax.training.rl`: PPO, DDPG) are not ported to the current library versions yet


