"""Base trainer: training loops shared by all trainers.

A trainer implements `initialize(key)` and `train_step(state, key, data)`, and optionally
`metrics(state, step_data)` (scalars logged by experiments). Step i (0-based) always uses the
key `jr.fold_in(key, i)`: every loop (scan, fori_loop, python loop, chunks of an experiment)
follows the same random stream, whatever the chunking. Results agree up to floating point
rounding (XLA compiles a 1000-step scan and ten 100-step chunks into different programs); a
resumed run reuses the same chunk program as an uninterrupted one.
"""
from .utils import progress_bar_scan, progress_bar_fori

import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from flax import struct
from typing import Callable, Dict, Optional, Tuple, Any
from jaxtyping import PyTree

type Data = PyTree[...]
type Metrics = Dict[str, jax.Array]


class TrainState(struct.PyTreeNode, kw_only=True):
	"""Base class of realax train states (flax PyTreeNode: an immutable dataclass and a pytree;
	update with `state.replace(field=value)`).

	`step` is the number of training steps done. BaseTrainer increments it after each train_step,
	so trainers must not. It is keyword-only with a default, so subclasses can declare fields
	without defaults:

	    class QDState(TrainState):
	        repertoire: MapElitesRepertoire
	        emitter_state: EmitterState | None

	    QDState(repertoire=..., emitter_state=...)   # step = 0

	Static (non-array) fields: `name: int = struct.field(pytree_node=False)`.
	States of wrapped libraries (e.g. evosax states, used by EvosaxTrainer) are not TrainStates
	and keep their own counters.
	"""
	step: jax.Array = struct.field(default_factory=lambda: jnp.zeros((), jnp.int32))


class BaseTrainer:

	def __init__(self,
				 train_steps: int,
				 progress_bar: Optional[bool]=False,
				 metrics_fn: Optional[Callable[[TrainState, Data], Metrics]]=None):
		"""
		Args:
		    train_steps (int): number of training steps
		    progress_bar (Optional[bool]): if a progress bar is displayed during training
		    metrics_fn (Optional[Callable]): extra metrics fn(state, step_data) -> dict of
		    	arrays, merged with the trainer's default metrics (see `metrics`)
		"""
		self.train_steps = train_steps
		self.progress_bar = progress_bar
		self.metrics_fn = metrics_fn
		self._chunk_fn = None

	#-------------------------------------------------------------------

	def __call__(self, key: jax.Array):
		return self.init_and_train(key)

	#-------------------------------------------------------------------
	# To implement
	#-------------------------------------------------------------------

	def initialize(self, key: jax.Array)->TrainState:
		raise NotImplementedError

	def train_step(self, state: TrainState, key: jax.Array, data: Optional[Data]=None)->Tuple[TrainState, Any]:
		raise NotImplementedError

	def default_metrics(self, state: TrainState, step_data: Data) -> Metrics:
		"""Small summary of a step (scalars), logged by experiments. Override in trainers."""
		return {}

	#-------------------------------------------------------------------

	def _train_step(self, state: TrainState, key: jax.Array, data: Optional[Data]=None)->Tuple[TrainState, Any]:
		"""train_step + step counter of TrainState states (used by every loop)."""
		state, step_data = self.train_step(state, key, data)
		if isinstance(state, TrainState):
			state = state.replace(step=state.step + 1)
		return state, step_data

	#-------------------------------------------------------------------

	def metrics(self, state: TrainState, step_data: Data) -> Metrics:
		"""default_metrics + metrics_fn (if given)."""
		out = dict(self.default_metrics(state, step_data))
		if self.metrics_fn is not None:
			out.update(self.metrics_fn(state, step_data))
		return out

	#-------------------------------------------------------------------
	# Loops
	#-------------------------------------------------------------------

	def train(self, state: TrainState, key: jax.Array, data: Optional[Data]=None)->Tuple[TrainState, Data]:
		"""
		Training with lax.scan. Returns the final state and the stacked states and step data
		({"states": ..., "metrics": ...}): memory heavy, see train_ for a lighter loop.
		"""
		def _step(s, i):
			s, step_data = self._train_step(s, jr.fold_in(key, i), data)
			return s, {"states": s, "metrics": step_data}

		if self.progress_bar:
			_step = progress_bar_scan(self.train_steps)(_step) #type: ignore

		return jax.lax.scan(_step, state, jnp.arange(self.train_steps))

	#-------------------------------------------------------------------

	def train_(self, state: TrainState, key: jax.Array, data: Optional[Data]=None)->TrainState:
		"""Training with lax.fori_loop: returns the final state only."""
		def _step(i, s):
			s, _ = self._train_step(s, jr.fold_in(key, i), data)
			return s

		if self.progress_bar:
			_step = progress_bar_fori(self.train_steps)(_step) #type: ignore

		return jax.lax.fori_loop(0, self.train_steps, _step, state)

	#-------------------------------------------------------------------

	def train__(self, state: TrainState, key: jax.Array, data: Optional[Data]=None)->TrainState:
		"""
		Training with a python for loop over a jitted train step: lighter compilation, host code
		can run between steps.
		"""
		step_fn = eqx.filter_jit(lambda s, k, d: self._train_step(s, k, d)[0])
		steps = range(self.train_steps)
		if self.progress_bar:
			from tqdm import tqdm
			steps = tqdm(steps)
		for i in steps:
			state = step_fn(state, jr.fold_in(key, i), data)
		return state

	#-------------------------------------------------------------------

	def train_chunk(self, state: TrainState, key: jax.Array, start: int, n: int,
					data: Optional[Data]=None) -> Tuple[TrainState, Metrics]:
		"""
		Steps start, ..., start+n-1 in one jitted lax.scan (compiled once per value of n).
		Returns the new state and the metrics of each step (arrays with leading axis n).
		Used by realax.experiment to run, log and checkpoint in chunks.
		"""
		if self._chunk_fn is None:
			def chunk(state, key, start, n, data):
				def _step(s, i):
					s, step_data = self._train_step(s, jr.fold_in(key, i), data)
					return s, self.metrics(s, step_data)
				return jax.lax.scan(_step, state, start + jnp.arange(n))
			self._chunk_fn = jax.jit(chunk, static_argnums=(3,))
		return self._chunk_fn(state, key, start, n, data)

	#-------------------------------------------------------------------

	def init_and_train(self, key: jax.Array, data: Optional[Data]=None)->Tuple[TrainState, Data]:
		init_key, train_key = jr.split(key)
		return self.train(self.initialize(init_key), train_key, data)

	def init_and_train_(self, key: jax.Array, data: Optional[Data]=None)->TrainState:
		init_key, train_key = jr.split(key)
		return self.train_(self.initialize(init_key), train_key, data)

	def init_and_train__(self, key: jax.Array, data: Optional[Data]=None)->TrainState:
		init_key, train_key = jr.split(key)
		return self.train__(self.initialize(init_key), train_key, data)
