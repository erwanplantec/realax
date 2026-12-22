"""Base class of the models optimized by realax trainers and rolled out by realax.tasks.EnvTask.

    Policy   policy(obs, state, key) -> (action, state), policy.initialize(key) -> state

Models are equinox modules: only their array leaves are optimized; tasks rebuild a model from its
parameters with model_factory(params) (the eqx.partition / eqx.combine pattern).
"""
import abc
from typing import Tuple

import equinox as eqx
import jax
from jaxtyping import PyTree

type PolicyState = PyTree


class Policy(eqx.Module):
	"""policy(obs, state, key) -> (action, state); initialize(key) -> initial state (None if stateless)."""

	@abc.abstractmethod
	def __call__(self, obs: jax.Array, state: PolicyState, key: jax.Array) -> Tuple[jax.Array, PolicyState]:
		raise NotImplementedError

	def initialize(self, key: jax.Array) -> PolicyState:
		return None
