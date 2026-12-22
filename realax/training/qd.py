"""MAP-Elites style training with qdax (>=0.5) emitters and repertoires.

Same conventions as EvosaxTrainer, except that the task also returns descriptors:
task(params, key, data) -> (fitness, descriptors, info). Fitness is maximized by default
(qdax maximizes). Genotypes are stored flat in the repertoire (as needed by CMA emitters)
and unraveled to the structure of params_like before evaluation.
"""
from typing import Callable, Sequence, Tuple, Optional

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.flatten_util import ravel_pytree
from jaxtyping import Float, PyTree

from .base import BaseTrainer, TrainState
from .interventions import Intervention, unwrap
from .utils import average_over_reps, make_population_eval

from qdax.core.emitters.emitter import Emitter, EmitterState
from qdax.core.emitters.cma_improvement_emitter import CMAImprovementEmitter
from qdax.core.emitters.cma_opt_emitter import CMAOptimizingEmitter
from qdax.core.containers.mapelites_repertoire import MapElitesRepertoire, compute_euclidean_centroids


type Params = PyTree
type Data = PyTree
type RandomKey = jax.Array
type QDTask = Callable[[Params, RandomKey, Optional[Data]], Tuple[Float, Float, Data]]

emitters = {
	"cma_me": CMAImprovementEmitter,
	"cma_me_opt": CMAOptimizingEmitter
}

class QDState(TrainState):
	"""State of QDTrainer (step: number of emission steps done)."""
	repertoire: MapElitesRepertoire
	emitter_state: EmitterState | None


class QDTrainer(BaseTrainer):
	#-------------------------------------------------------------------
	emitter: Emitter
	task : QDTask
	centroids: jax.Array
	params_like: Params
	maximize: bool
	init_std: float
	n_devices: int
	#-------------------------------------------------------------------

	def __init__(
		self,
		emitter: Emitter,
		task: QDTask,
		train_steps: int,
		params_like: Params,
		grid_shape: Optional[tuple[int, ...]]=None,
		bd_minval: Optional[Float]=None,
		bd_maxval: Optional[Float]=None,
		centroids: Optional[jax.Array]=None,
		maximize: bool=True,
		eval_reps: int=1,
		init_std: float=0.1,
		qd_offset: float=0.,
		progress_bar: Optional[bool] = False,
		n_devices: int=1,
		metrics_fn: Optional[Callable]=None,
		interventions: Sequence[Intervention]=()):
		"""
		Args:
		    emitter (Emitter): qdax emitter (its batch_size is the number of offspring per step)
		    task (QDTask): task(params, key, data) -> (fitness, descriptors, info)
		    train_steps (int): number of training steps
		    params_like (Params): parameters pytree, center of the initial population
		    grid_shape (Optional[tuple[int, ...]]): shape of a euclidean grid of centroids
		    	(one of grid_shape or centroids must be given)
		    bd_minval (Float): min descriptor value (grid centroids); default: task.descriptor_min
		    	for a realax QDTask, else -1
		    bd_maxval (Float): max descriptor value (grid centroids); default: task.descriptor_max
		    	for a realax QDTask, else 1
		    centroids (Optional[jax.Array]): centroids of the repertoire
		    maximize (bool): if fitness is maximized (default) or minimized
		    eval_reps (int): evaluations per individual, fitness and descriptors are averaged
		    init_std (float): std of the gaussian noise around params_like of the initial population
		    qd_offset (float): offset subtracted from fitnesses in the qd score (in qdax sign)
		    progress_bar (Optional[bool]): if a progress bar is displayed during training
		    n_devices (int): number of devices to split evaluations over
		    interventions (Sequence[Intervention]): applied after each step (see BaseTrainer)
		    metrics_fn (Optional[Callable]): extra metrics fn(state, step_data) -> dict
		"""
		super().__init__(train_steps, progress_bar, metrics_fn, interventions)
		self.qd_offset = qd_offset

		if grid_shape is None:
			assert centroids is not None, "one of grid_shape or centroids must be given"
			self.centroids = centroids
		else:
			from ..tasks.base import QDTask as _QDTask
			if bd_minval is None:
				bd_minval = task.descriptor_min if isinstance(task, _QDTask) else -1.
			if bd_maxval is None:
				bd_maxval = task.descriptor_max if isinstance(task, _QDTask) else 1.
			self.centroids = compute_euclidean_centroids(grid_shape, bd_minval, bd_maxval)

		self.emitter = emitter
		self.params_like = params_like
		self._flat_params, unravel = ravel_pytree(params_like)
		self.task = average_over_reps(task, eval_reps)
		self.maximize = maximize
		self.init_std = init_std
		self.n_devices = n_devices
		self._eval = make_population_eval(self.task, n_devices, decode=unravel)
		self.unravel = unravel

	#-------------------------------------------------------------------

	def _to_qdax(self, fitness: jax.Array) -> jax.Array:
		"""Fitness in qdax convention (maximized)."""
		return fitness if self.maximize else -fitness

	#-------------------------------------------------------------------

	def train_step(self, state: QDState, key: RandomKey, data: Optional[Data] = None) -> Tuple[QDState, Data]:
		kemit, keval = jr.split(key, 2)
		x, _ = self.emitter.emit(state.repertoire, state.emitter_state, kemit)
		fitness, bd, eval_data = self.eval(x, keval, data)
		f = self._to_qdax(fitness)
		repertoire = state.repertoire.add(x, bd, f, eval_data)
		emitter_state = self.emitter.state_update(
			emitter_state=state.emitter_state,
			repertoire=repertoire,
			genotypes=x,
			fitnesses=f,
			descriptors=bd,
			extra_scores=eval_data,
		)
		state = state.replace(repertoire=repertoire, emitter_state=emitter_state)
		return state, dict(fitness=fitness, bd=bd, eval_data=eval_data)

	#-------------------------------------------------------------------

	def default_metrics(self, state: QDState, step_data: Data) -> dict:
		"""coverage (fraction of filled cells), qd_score (sum of qdax-sign fitness - qd_offset
		over filled cells), best_fitness in the repertoire (raw sign), mean raw fitness of the offspring."""
		fit = state.repertoire.fitnesses.reshape(-1)
		filled = fit > -jnp.inf
		best = jnp.max(jnp.where(filled, fit, -jnp.inf))
		return {"coverage": filled.mean(),
				"qd_score": jnp.sum(jnp.where(filled, fit - self.qd_offset, 0.)),
				"best_fitness": best if self.maximize else -best,
				"fitness_mean": step_data["fitness"].mean()}

	#-------------------------------------------------------------------

	def get_solution(self, state: QDState) -> Params:
		"""The best genotype of the repertoire, unraveled to the structure of params_like."""
		rep = unwrap(state).repertoire
		return self.unravel(rep.genotypes[jnp.argmax(rep.fitnesses.reshape(-1))])

	#-------------------------------------------------------------------

	def initialize(self, key: jax.Array) -> QDState:
		kemit, kpop, keval = jr.split(key, 3)
		noise = jr.normal(kpop, (self.emitter.batch_size, self._flat_params.shape[0])) * self.init_std
		init_genotypes = self._flat_params[None] + noise
		fitness, bd, eval_data = self.eval(init_genotypes, keval, None)
		f = self._to_qdax(fitness)
		repertoire = MapElitesRepertoire.init(init_genotypes, f, bd, self.centroids, extra_scores=eval_data)
		emitter_state = self.emitter.init(kemit, repertoire, init_genotypes, f, bd, eval_data)
		return QDState(repertoire=repertoire, emitter_state=emitter_state)

	#-------------------------------------------------------------------

	def eval(self, x: jax.Array, key: RandomKey, data: Optional[Data]=None):
		"""Evaluates a batch of flat genotypes x."""
		return self._eval(x, key, data)
