"""Gymnax environments as realax tasks (needs realax[rl])."""
from typing import Callable, Optional, Union

import gymnax
from gymnax.environments.environment import Environment
from jaxtyping import PyTree

from .base import EnvTask


class GymnaxTask(EnvTask):
	"""Return (sum of rewards) of a policy in a gymnax environment. `data`, when given to the task,
	replaces the env params (e.g. to evaluate on several env configurations)."""
	#-------------------------------------------------------------------
	env: Environment
	env_params: PyTree
	#-------------------------------------------------------------------
	def __init__(
		self,
		env: Union[str, Environment],
		model_factory: Callable=lambda params: params,
		env_params: Optional[PyTree]=None,
		max_steps: Optional[int]=None,
		record_fn: Optional[Callable]=None):
		"""
		Args:
		    env: name of a gymnax environment (gymnax.make) or an env following gymnax API
		    model_factory: params -> policy (realax.models.Policy)
		    env_params: env params (default: those of gymnax.make or env.default_params)
		    max_steps: episode length limit (default: env_params.max_steps_in_episode)
		    record_fn: Transition -> data kept for every step (see EnvTask)
		"""
		if isinstance(env, str):
			self.env, default_params = gymnax.make(env)
		else:
			self.env, default_params = env, env.default_params
		self.env_params = default_params if env_params is None else env_params
		self.model_factory = model_factory
		self.max_steps = self.env_params.max_steps_in_episode if max_steps is None else max_steps
		self.record_fn = record_fn
	#-------------------------------------------------------------------
	def env_reset(self, key, data=None):
		return self.env.reset(key, self.env_params if data is None else data)
	#-------------------------------------------------------------------
	def env_step(self, key, env_state, action, data=None):
		# raw transition: no auto reset (the final state is the terminal one) and no time limit
		# (max_steps); gymnax >= 1.1: (obs, state, reward, terminated, info)
		obs, state, reward, terminated, _ = self.env.step_env(
			key, env_state, action, self.env_params if data is None else data)
		return obs, state, reward, terminated
