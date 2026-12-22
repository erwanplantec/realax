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

# Web interface

```bash
uv sync --all-extras      # includes ui (`uv sync --extra ui` alone uninstalls the other extras); or pip install 'realax[ui]'
cd my_project && realax ui            # opens http://127.0.0.1:8000
```

`realax ui` serves a page for the project of the current folder (or `--project DIR`; `--port`, `--host`, `--no-browser`):

- **Browse** the data folders and the experiment configs (including those not started yet), with the progress of their runs (done, running, failed), filter (`/`) and sort by the headline metrics. Arrow keys move through the list.
- **Experiments** show their runs as a grid of sweep combos × seeds (click a cell to open the run; hover it for its task id and `realax run ... --task-id` command), the command launching them, their source config and their note.
- **Run cards**: below the curves, every folder shows its runs as cards, a page at a time (20, 50 or 100 per page; `[` `]` to turn pages). A card shows the run's condition and seed (`trainer=snes / seed 0`), its progress, the last value of a chosen metric (cards can be sorted by it) and a chosen image from the run folder (any `*.png`, `*.jpg`, `*.gif`, `*.svg`, `*.webp` in it or two folders down, e.g. `final.png` or `media/curve.svg`; the most common one by default). The list filter also filters the cards.
- **Theme**: ☀ / ☾ in the header switches between the dark and the light theme (remembered; the system's by default). Plots follow it.
- **Curves** of any logged metric (with optional log scales on x and y): one series per combo (mean and min–max band over seeds) or per run, with smoothing; unfinished runs are reloaded every 30 s.
- **Runs** show their status (and error), last metrics, checkpoints, figures (the images of the run folder), git provenance (with links to the diffs) and resolved config.
- **Notes**: each experiment has a markdown note, `notes/experiments/<xx>/<cfg>.md` (mirroring its config), rendered on the page and edited in place (`n`, ⌘/ctrl-S to save, Esc to cancel). A `**Status:** ...` line shows up in the tables. A note changed on disk since it was opened is not overwritten.

- **Notes board** (`Board` button, or `b`): all the notes on a canvas, as cards you can move and link.
  - Every experiment note is a card (`◆`, with the progress of its runs and a link to the experiment). Experiments without a note can be put on the board too (`+ Experiment…`).
  - **Extra notes**, not tied to an experiment (ideas, literature, plans), are added with `+ Note`, `n` or a double-click on the canvas. They are stored as `notes/board/<id>.md`.
  - Drag a card to move it. Drag its `●` handle onto another card to link them (links are undirected), and double-click a link to label it. `Del` removes the selected link or extra note.
  - Double-click a card (or `Enter`) to edit its note in the side panel, with a live preview. Experiment cards have a blue border. Extra notes take a colour picked in the header (when the card is selected) or in the editor, or else follow their `**Status:**` line (planned, running, done, failed...).
  - **Groups (sub-boards)**: shift-click several cards, then `▣ Group` (or `g`). A group is a note of its own (title, text, colour) shown in one of two ways, switched from its header, its card or its editor:
    - **open**: a dashed frame around its notes, which stay visible on the board. Drag the frame's header to move them all; drop a card in a frame to add it to the group, drag it out to remove it.
    - **collapsed**: a stacked card with the group's title and text. Double-click it to open the group's own board (the path at the top, or `esc`, goes back up). Links to notes inside it end at its card.

    Groups nest. `Ungroup` (in the group's editor) moves its notes up one level; deleting a group keeps its notes.
  - **Note links**: a markdown link to another note's file, relative to the note, e.g. `[warmup](../experiments/warmup.md)` or `[idea](idea-1a2b.md)` (the `Link…` button of the editors writes it for you). Clicking it opens that note, here or on the experiment page. Each such link is drawn on the board as a dashed line (it follows the text; remove the link from the text to remove it), and an experiment referred to joins the board.
  - **Text size**: `A−` / `A+` in the header for all the cards (kept in the browser), and per card in its editor (saved with the board); the two multiply.
  - Drag the bottom-right corner of a card to resize it (double-click the corner: automatic height).
  - **Image cards** (`+ Image`, or drop / paste an image on the board): a run figure, an uploaded image, or a saved plot (live plots come from the Plot tool).
  - Scroll to pan, pinch or `ctrl`+scroll to zoom, `f` to fit all the cards. Positions and links are kept in `notes/board/board.json` (folder: `[tool.realax] board`).

- **Images in notes**: standard markdown, `![caption](path)`, with paths relative to the note file (as in VS Code or GitHub), e.g. `![](../../data/es/rastrigin/trainer=snes/seed_0/final.png)`. The `Image…` button of the note editors inserts them for you: a figure of a run (searchable), a plot saved by the Plot tool, or an upload. Images pasted or dropped into a note are saved in `notes/board/assets/`.
- **Plot tool** (`Plot` in the headers, or `p`): plots of one or several experiments, conditions or runs, for one or several metrics. The seeds of a condition are always grouped (mean, min–max band); untick conditions to leave them out. Colours are the conditions; with several metrics, each metric has its own line style (or its own colour when there is one condition). Options: title, smoothing, log x / log y, axis limits (x and y from / to; empty: from the data), size. Then:
  - **Add to board**: a card with the plot, *live* (redrawn from the metrics each time it is shown), linked to the experiments its data come from (put on the board if they were not) and placed next to them. On the board, `Edit plot` in the card's editor reopens it in the tool (`Update card` writes it back).
  - **Copy markdown**: the same live plot, to paste in any note.
  - **Save to project**: an SVG file in the project's `plots/` folder (`[tool.realax] plots`), the data as it is now, light or dark. Saved plots are listed in the tool (to edit them again, or put them on the board) and in the `Image…` picker of the notes.
- **Live plots** are urls: `/api/plot.svg?src=<path>&src=<path>&key=<metric>&key=<metric>` (`&hide=<condition>`, `&xmin=` `&xmax=` `&ymin=` `&ymax=`, `&smooth=0.8`, `&log=1`, `&logx=1`, `&title=`, `&width=`, `&height=`, `&theme=light` optional; the page sets the theme itself). They only render inside `realax ui`. The first form, `?path=<folder>&key=<metric>` (one series per child of the folder), still works.

It writes nothing but notes, the board and uploaded images, and imports no JAX, so it starts instantly, also on a cluster's login node (`ssh -L 8000:localhost:8000 <host>`). The metrics shown first are set by `[tool.realax.ui] headline = ["best_fitness", ...]`.

# TODO:
- utilities for easily using non-jittable functions (uncompiled training/env loops, callback utilities)
- Jumanji wrapper
- RL trainers (`realax.training.rl`: PPO, DDPG) are not ported to the current library versions yet


