"""Training interventions: functions applied to the train state after each training step.

An intervention subclasses `Intervention` and implements

    initialize(key, train_state) -> intervention_state          (default: None)
    __call__(train_state, intervention_state, key) -> (train_state, intervention_state)

(`step` is an alias of `__call__`). Every trainer accepts `interventions=[...]`: after each
`train_step` (and after the step counter of TrainStates is incremented), the interventions are
applied in order, each receiving the train state returned by the previous one. They run inside
the jitted loops, so they must be jittable.

    class Perturb(rx.Intervention):
        sigma: float
        def __call__(self, state, istate, key):
            mean = state.mean + self.sigma * jr.normal(key, state.mean.shape)
            return state.replace(mean=mean), istate

    trainer = rx.EvosaxTrainer(..., interventions=[Perturb(0.1)])
    state = trainer.init_state(key)      # IntervenedState(train_state, intervention_states)

With interventions, the loops carry an `IntervenedState`; `trainer.initialize` still returns the
bare train state, and `trainer.init_state` the state the loops expect. Metrics and `get_solution`
see the bare train state (`unwrap(state)`).

Interventions are equinox modules: their array fields are pytree leaves, their other fields are
static (eqx.field(static=True) for hashable configuration).
"""
import abc
from typing import Any, Sequence, Tuple

import equinox as eqx
import jax
import jax.random as jr
from flax import struct
from jaxtyping import PyTree

type InterventionState = PyTree

# intervention j at step i uses fold_in(fold_in(step_key, KEY_SALT), j): independent of the keys
# the train step derives from its step key (split / fold_in with small integers)
KEY_SALT = 0x5EED1E


class Intervention(eqx.Module):
	"""Base class of training interventions (see the module docstring)."""

	def initialize(self, key: jax.Array, train_state: Any) -> InterventionState:
		"""Initial intervention state (called once, on the initial train state)."""
		return None

	@abc.abstractmethod
	def __call__(self, train_state: Any, intervention_state: InterventionState,
				 key: jax.Array) -> Tuple[Any, InterventionState]:
		"""Returns the new train state and the new intervention state."""
		raise NotImplementedError

	def step(self, train_state: Any, intervention_state: InterventionState,
			 key: jax.Array) -> Tuple[Any, InterventionState]:
		return self(train_state, intervention_state, key)


class IntervenedState(struct.PyTreeNode):
	"""State carried by the training loops of a trainer with interventions."""
	train_state: Any
	intervention_states: tuple


def unwrap(state: Any) -> Any:
	"""The bare train state of a state (IntervenedState or not)."""
	return state.train_state if isinstance(state, IntervenedState) else state


def init_interventions(interventions: Sequence[Intervention], key: jax.Array, train_state: Any) -> tuple:
	keys = jr.split(key, len(interventions)) if interventions else []
	return tuple(iv.initialize(k, train_state) for iv, k in zip(interventions, keys))


def apply_interventions(interventions: Sequence[Intervention], train_state: Any, states: tuple,
						key: jax.Array) -> Tuple[Any, tuple]:
	key = jr.fold_in(key, KEY_SALT)
	new_states = []
	for j, (iv, s) in enumerate(zip(interventions, states)):
		train_state, s = iv(train_state, s, jr.fold_in(key, j))
		new_states.append(s)
	return train_state, tuple(new_states)
