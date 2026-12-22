"""Policies for the environment tasks (BraxTask, GymnaxTask, KheperaxTask).

Policies subclass realax.tasks.Policy:
    __call__(obs, policy_state, key) -> (action, policy_state)
    initialize(key) -> policy_state
Only their array leaves are optimized: tasks rebuild them with model_factory(params).
"""
from typing import Callable, Optional

import equinox as eqx
import equinox.nn as nn
import jax
import jax.nn as jnn
import jax.numpy as jnp

from .base import Policy

ACTIVATIONS: dict[str, Callable] = {
	"identity": lambda x: x,
	"tanh": jnn.tanh,
	"relu": jnn.relu,
	"sigmoid": jnn.sigmoid,
	"gelu": jnn.gelu,
	"swish": jnn.swish,
}


class MLPPolicy(Policy):
	"""Stateless MLP policy. Discrete action spaces: action = argmax of the outputs."""
	#-------------------------------------------------------------------
	mlp: nn.MLP
	discrete: bool = eqx.field(static=True)
	#-------------------------------------------------------------------
	def __init__(self, in_size: int, out_size: int, width: int=64, depth: int=2,
				 activation: str="tanh", final_activation: Optional[str]=None,
				 discrete: bool=False, *, key: jax.Array):
		"""
		Args:
		    in_size, out_size: observation and action dimensions
		    width, depth: hidden layers
		    activation, final_activation: names in ACTIVATIONS (final default: tanh for
		    	continuous actions, identity for discrete ones)
		    discrete: discrete action space
		"""
		if final_activation is None:
			final_activation = "identity" if discrete else "tanh"
		self.mlp = nn.MLP(in_size, out_size, width, depth, activation=ACTIVATIONS[activation],
						  final_activation=ACTIVATIONS[final_activation], key=key)
		self.discrete = discrete
	#-------------------------------------------------------------------
	def __call__(self, obs, state, key):
		y = self.mlp(obs)
		return (jnp.argmax(y) if self.discrete else y), state
	#-------------------------------------------------------------------
	def initialize(self, key):
		return None
