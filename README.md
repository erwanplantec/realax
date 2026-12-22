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

# Tasks

realax provides some wrappers for rl environments for them to be used with realax trainers. So far we have wrappers for gymnax environments with `GymnaxTask` and brax envs with `BraxTask`.
An example optimizing an mlp in a brax environment is given in `examples/es_brax.py`. As for trainers, envs to be used can be specified with a string corresponding to one of brax/gymnax envs. However, an instance of an environment can also be passed so one can easily use custom environments following one of brax or gymnax apis.
Policies to be optimized on these tasks implement `__call__(obs, policy_state, key) -> (action, policy_state)` and `initialize(key) -> policy_state`, like `realax.MLPPolicy`.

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
uv run realax run configs/es/rastrigin.yml --smoke         # 2 steps of every combo, nothing written
uv run realax submit configs/es/rastrigin.yml --seeds 0-4  # SLURM job array (settings in [tool.realax.slurm])
```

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
- Fix the data collection issues for brax tasks
- RL trainers (`realax.training.rl`: PPO, DDPG) are not ported to the current library versions yet


