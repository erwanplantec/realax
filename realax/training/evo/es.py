"""Wrapper around evosax (>=0.3) evolutionary algorithms.

Conventions (shared with QDTrainer):
- task(params, key, data) -> (fitness, info); params has the structure of params_like.
- fitness is maximized by default (maximize=True); evosax itself always minimizes, so
  the trainer negates fitness before `tell` when maximizing. data["fitness"] is always the
  raw task output; evosax state fields (best_fitness...) are in evosax's (minimized) sign.
"""
from ..base import BaseTrainer
from ..interventions import Intervention, unwrap
from ..utils import average_over_reps, make_population_eval

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.flatten_util import ravel_pytree
from evosax.algorithms import algorithms as ALGORITHMS
from evosax.algorithms.base import EvolutionaryAlgorithm
from evosax.algorithms.population_based.base import PopulationBasedAlgorithm
from typing import Any, Callable, Dict, Optional, Sequence, Union, Tuple
from jaxtyping import Float, PyTree

type TrainState = PyTree
type Params = PyTree
type Data = PyTree
type RandomKey = jax.Array
type Task = Callable[[Params, RandomKey, Data], Tuple[Float, Data]]


def create_strategy(name: str, popsize: int, solution: Params, **kwargs) -> EvolutionaryAlgorithm:
	"""Instantiate the evosax algorithm `name` (e.g "CMA_ES", "Open_ES", "SimpleGA")."""
	if name not in ALGORITHMS:
		raise ValueError(f"unknown evosax algorithm {name!r}, available: {sorted(ALGORITHMS)}")
	return ALGORITHMS[name](population_size=popsize, solution=solution, **kwargs)


class EvosaxTrainer(BaseTrainer):
	#-------------------------------------------------------------------
	strategy: EvolutionaryAlgorithm
	es_params: Any
	params_like: Params
	task: Task
	maximize: bool
	init_std: float
	n_devices: int
	#-------------------------------------------------------------------

	def __init__(
		self,
		train_steps: int,
		strategy: Union[EvolutionaryAlgorithm, str],
		task: Task,
		params_like: Params,
		popsize: Optional[int]=None,
		maximize: bool=True,
		es_kws: Optional[Dict[str, Any]]=None,
		es_params: Optional[Any]=None,
		eval_reps: int=1,
		init_std: float=0.1,
		progress_bar: Optional[bool]=False,
		n_devices: int=1,
		metrics_fn: Optional[Callable]=None,
		interventions: Sequence[Intervention]=()):
		"""
		Args:
		    train_steps (int): number of training steps (generations)
		    strategy (Union[EvolutionaryAlgorithm, str]): name of an evosax algorithm (key of
		    	evosax.algorithms.algorithms) or an algorithm following the evosax API
		    task (Task): fitness function task(params, key, data) -> (fitness, info)
		    params_like (Params): parameters pytree. Its value is the initial mean of
		    	distribution-based algorithms and the center of the initial population of
		    	population-based ones
		    popsize (Optional[int]): population size (required if strategy is a string)
		    maximize (bool): if fitness is maximized (default) or minimized
		    es_kws (Optional[Dict[str, Any]]): kwargs for the algorithm if strategy is a string
		    	(e.g fitness_shaping_fn, optimizer, std_schedule)
		    es_params (Optional[Any]): algorithm params (default: strategy.default_params)
		    eval_reps (int): number of evaluations per individual, fitness is averaged
		    init_std (float): std of the gaussian noise around params_like of the initial
		    	population (population-based algorithms only)
		    progress_bar (Optional[bool]): if a progress bar is displayed during training
		    n_devices (int): number of devices to split the population over (popsize must
		    	be divisible by n_devices)
		    interventions (Sequence[Intervention]): applied after each step (see BaseTrainer)
		    metrics_fn (Optional[Callable]): extra metrics fn(state, step_data) -> dict
		"""
		super().__init__(train_steps=train_steps, progress_bar=progress_bar, metrics_fn=metrics_fn,
						 interventions=interventions)

		self.params_like = params_like
		if isinstance(strategy, str):
			assert popsize is not None, "popsize must be given when strategy is a string"
			self.strategy = create_strategy(strategy, popsize, params_like, **(es_kws or {}))
		else:
			self.strategy = strategy

		self.es_params = self.strategy.default_params if es_params is None else es_params
		self.task = average_over_reps(task, eval_reps)
		self.maximize = maximize
		self.init_std = init_std
		self.n_devices = n_devices
		self._eval = make_population_eval(self.task, n_devices)

	#-------------------------------------------------------------------

	@property
	def is_population_based(self) -> bool:
		return isinstance(self.strategy, PopulationBasedAlgorithm)

	#-------------------------------------------------------------------

	def _to_evosax(self, fitness: jax.Array) -> jax.Array:
		"""Fitness in evosax convention (minimized)."""
		return -fitness if self.maximize else fitness

	#-------------------------------------------------------------------

	def train_step(self, state: TrainState, key: jax.Array, data: Optional[Data]=None) -> Tuple[TrainState, Data]:
		ask_key, eval_key, tell_key = jr.split(key, 3)
		x, state = self.strategy.ask(ask_key, state, self.es_params)
		fitness, eval_data = self.eval(x, eval_key, data)
		state, _ = self.strategy.tell(tell_key, x, self._to_evosax(fitness), state, self.es_params)
		return state, {"fitness": fitness, "eval_data": eval_data}

	#-------------------------------------------------------------------

	def default_metrics(self, state: TrainState, step_data: Data) -> Dict[str, jax.Array]:
		"""Statistics of the raw fitness of the generation, and best fitness so far (raw sign)."""
		f = step_data["fitness"]
		best = -state.best_fitness if self.maximize else state.best_fitness
		return {"fitness_mean": f.mean(), "fitness_max": f.max(), "fitness_min": f.min(),
				"fitness_std": f.std(), "best_fitness": best}

	#-------------------------------------------------------------------

	def eval(self, x: Params, key: jax.Array, data: Optional[Data]=None) -> Tuple[jax.Array, Data]:
		"""Evaluates a population x (pytree with leading population axis)."""
		return self._eval(x, key, data)

	#-------------------------------------------------------------------

	def eval_single(self, x: Params, key: jax.Array, data: Optional[Data]=None):
		return self.task(x, key, data)

	#-------------------------------------------------------------------

	def initial_population(self, key: jax.Array) -> Params:
		"""params_like + init_std * N(0, I), shape (popsize, ...)."""
		flat, unravel = ravel_pytree(self.params_like)
		noise = jr.normal(key, (self.strategy.population_size, flat.shape[0])) * self.init_std
		return jax.vmap(unravel)(flat[None] + noise)

	#-------------------------------------------------------------------

	def initialize(self, key: jax.Array, **kwargs) -> TrainState:
		"""
		Initializes the algorithm state. Population-based algorithms are initialized from an
		evaluated initial population (see initial_population). kwargs replace state fields.
		"""
		if self.is_population_based:
			pop_key, eval_key, init_key = jr.split(key, 3)
			population = self.initial_population(pop_key)
			fitness, _ = self.eval(population, eval_key, None)
			state = self.strategy.init(init_key, population, self._to_evosax(fitness), self.es_params)
		else:
			state = self.strategy.init(key, self.params_like, self.es_params)
		return state.replace(**kwargs)

	#-------------------------------------------------------------------

	def get_solution(self, state: TrainState) -> Params:
		"""Current solution as a params pytree: the mean of distribution-based algorithms,
		the best solution found for population-based ones."""
		state = unwrap(state)
		if self.is_population_based:
			return self.strategy.get_best_solution(state)
		return self.strategy.get_mean(state)

	#-------------------------------------------------------------------

	def train__(self, state: TrainState, key: jax.Array, data: Optional[Data] = None,
		jit_eval: bool=True, vmap_eval: bool=True, jit_ask: bool=True, jit_tell: bool=True) -> TrainState:
		"""
		Python loop over generations, each of ask / eval / tell optionally jitted, and eval
		optionally not vmapped (a python loop over individuals): allows non jittable or non
		vmappable tasks.
		"""
		if vmap_eval:
			eval_fn = lambda x, k, d: self.eval(x, k, d)[0]
		else:
			def eval_fn(xs, key, data=None):
				popsize = jax.tree.leaves(xs)[0].shape[0]
				keys = jr.split(key, popsize)
				fs = [self.eval_single(jax.tree.map(lambda l: l[i], xs), keys[i], data)[0]
					  for i in range(popsize)]
				return jnp.stack(fs)

		self._check_state(state)
		eval_fn = jax.jit(eval_fn) if jit_eval else eval_fn
		intervene = jax.jit(self._intervene)
		ask_fn = jax.jit(self.strategy.ask) if jit_ask else self.strategy.ask
		tell_fn = jax.jit(self.strategy.tell) if jit_tell else self.strategy.tell

		steps = range(self.train_steps)
		if self.progress_bar:
			from tqdm import tqdm
			steps = tqdm(steps)
		for i in steps:
			# same keys as train_step: same results as the other loops
			step_key = jr.fold_in(key, i)
			ask_key, eval_key, tell_key = jr.split(step_key, 3)
			es_state = unwrap(state)
			x, es_state = ask_fn(ask_key, es_state, self.es_params)
			fitness = eval_fn(x, eval_key, data)
			es_state, _ = tell_fn(tell_key, x, self._to_evosax(fitness), es_state, self.es_params)
			state = intervene(state.replace(train_state=es_state), step_key) if self.interventions else es_state

		return state



def evolve(
	prms: Params,
	fitness_fn: Callable,
	key: jax.Array,
	popsize: int=64,
	strategy: Union[EvolutionaryAlgorithm, str]="Open_ES",
	steps: int=1024,
	use_scan: bool=True,
	**kwargs)->Tuple[Params,TrainState,Data]|Tuple[Params,TrainState]:
	"""handy function to quickly evolve some parameters wrt a fitness function

	Args:
	    prms (Params): initial parameters (see EvosaxTrainer params_like)
	    fitness_fn (Callable): fitness function
	    key (jax.Array): rng key
	    popsize (int, optional): population size
	    strategy (Union[EvolutionaryAlgorithm, str], optional): evosax algorithm to use
	    steps (int, optional): number of training steps
	    use_scan (bool, optional): wether training loop is done with as scan or fori_loop
	    **kwargs: optional keyword args to be passed to EvosaxTrainer (e.g maximize, eval_reps)

	Returns:
	    (evolved params, final state, data) if use_scan else (evolved params, final state)
	"""
	es = EvosaxTrainer(steps, strategy, fitness_fn, params_like=prms, popsize=popsize, **kwargs)
	if use_scan:
		state, data = es.init_and_train(key)
		return es.get_solution(state), state, data
	else:
		state = es.init_and_train_(key)
		return es.get_solution(state), state
