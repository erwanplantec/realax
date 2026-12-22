"""Brax environments as realax tasks (needs realax[rl])."""
from typing import Callable, Optional, Union

import jax
from brax import envs
from brax.envs import Env

from .base import EnvTask


class BraxTask(EnvTask):
	"""Return (sum of rewards) of a policy in a brax environment.

	task = BraxTask("ant", max_steps=1000, model_factory=lambda p: eqx.combine(p, statics))
	"""
	#-------------------------------------------------------------------
	env: Env
	#-------------------------------------------------------------------
	def __init__(
		self,
		env: Union[str, Env],
		max_steps: int=1000,
		model_factory: Callable=lambda params: params,
		backend: str="positional",
		record_fn: Optional[Callable]=None,
		env_kwargs: Optional[dict]=None):
		"""
		Args:
		    env: name of a brax environment (brax.envs.get_environment) or an env following brax API
		    max_steps: episode length limit
		    model_factory: params -> policy (realax.models.Policy)
		    backend: brax backend when env is a name
		    record_fn: Transition -> data kept for every step (see EnvTask)
		    env_kwargs: kwargs of the environment when env is a name
		"""
		self.env = envs.get_environment(env, backend=backend, **(env_kwargs or {})) if isinstance(env, str) else env
		self.model_factory = model_factory
		self.max_steps = max_steps
		self.record_fn = record_fn
	#-------------------------------------------------------------------
	def env_reset(self, key, data=None):
		state = self.env.reset(key)
		return state.obs, state
	#-------------------------------------------------------------------
	def env_step(self, key, env_state, action, data=None):
		state = self.env.step(env_state, action)
		return state.obs, state, state.reward, state.done > 0.
