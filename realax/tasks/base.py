"""Base classes of tasks and policies: the signatures every trainer relies on.

    Task       task(params, key, data=None) -> (fitness, info)         ES, grad (fitness = loss)
    QDTask     task(params, key, data=None) -> (fitness, descriptors, info)   QD
    Policy     policy(obs, state, key) -> (action, state), policy.initialize(key) -> state
    EnvTask    a Task rolling out a policy in an environment: subclasses only adapt the env
               (env_reset, env_step); fitness, info and recorded data are overridable hooks.

`params` is any pytree (e.g. the array leaves of a policy: tasks rebuild the model with
`model_factory(params)`), `key` a PRNG key, `data` optional task data passed by the trainer
(None by default), `info` a pytree of extra outputs (stacked by the trainers' loops: keep it small).
Trainers accept any callable with these signatures; subclassing Task adds the shared routines
(`evaluate`, `evaluate_population`) and makes the contract explicit.
"""
import abc
from typing import Any, Callable, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from flax import struct
from jaxtyping import Float, PyTree

type Params = PyTree
type Data = PyTree
type Info = PyTree
type EnvState = PyTree
type PolicyState = PyTree


#-------------------------------------------------------------------
# Tasks
#-------------------------------------------------------------------

class Task(eqx.Module):
	"""task(params, key, data=None) -> (fitness, info)."""

	@abc.abstractmethod
	def __call__(self, params: Params, key: jax.Array, data: Optional[Data]=None) -> Tuple[Float, Info]:
		raise NotImplementedError

	#-------------------------------------------------------------------

	def evaluate(self, params: Params, key: jax.Array, data: Optional[Data]=None, reps: int=1):
		"""Outputs of `reps` evaluations with different keys: scores (fitness, descriptors) averaged,
		info stacked (leading axis reps)."""
		from ..training.utils import average_over_reps
		return average_over_reps(self, reps)(params, key, data)

	#-------------------------------------------------------------------

	def evaluate_population(self, population: Params, key: jax.Array, data: Optional[Data]=None):
		"""Outputs for every member of population (leading axis), each with its own key."""
		from ..training.utils import make_population_eval
		return make_population_eval(self)(population, key, data)


class QDTask(Task):
	"""task(params, key, data=None) -> (fitness, descriptors, info). Subclasses set the descriptor
	space (descriptor_dim, descriptor_min, descriptor_max), used by QDTrainer when its
	bd_minval / bd_maxval are not given."""
	descriptor_dim: int = eqx.field(static=True)
	descriptor_min: Any = eqx.field(static=True)
	descriptor_max: Any = eqx.field(static=True)

	@abc.abstractmethod
	def __call__(self, params: Params, key: jax.Array, data: Optional[Data]=None) -> Tuple[Float, jax.Array, Info]:
		raise NotImplementedError


class AsQDTask(QDTask):
	"""QD view of a Task whose info holds descriptors: (fitness, info) -> (fitness, info[key], info)."""
	task: Task
	key: str = eqx.field(static=True)

	def __init__(self, task: Task, descriptor_dim: int, descriptor_min: Any=-1., descriptor_max: Any=1.,
				 key: str="descriptors"):
		self.task = task
		self.key = key
		self.descriptor_dim = descriptor_dim
		self.descriptor_min = descriptor_min
		self.descriptor_max = descriptor_max

	def __call__(self, params, key, data=None):
		fitness, info = self.task(params, key, data)
		return fitness, info[self.key], info


class MultiTask(Task):
	"""Sum of the fitnesses of several tasks (same params, same key); info holds each task's
	fitness and info."""
	tasks: list

	def __init__(self, tasks: list):
		self.tasks = list(tasks)

	def __call__(self, params, key, data=None):
		total, info = 0., {}
		for i, task in enumerate(self.tasks):
			f, d = task(params, key, data)
			total = total + f
			info[f"tsk_{i}_fitness"] = f
			info[f"tsk_{i}_data"] = d
		return total, info


#-------------------------------------------------------------------
# Policies
#-------------------------------------------------------------------

class Policy(eqx.Module):
	"""policy(obs, state, key) -> (action, state); initialize(key) -> initial state (None if stateless).
	Only its array leaves are optimized: tasks rebuild it with model_factory(params)."""

	@abc.abstractmethod
	def __call__(self, obs: jax.Array, state: PolicyState, key: jax.Array) -> Tuple[jax.Array, PolicyState]:
		raise NotImplementedError

	def initialize(self, key: jax.Array) -> PolicyState:
		return None


#-------------------------------------------------------------------
# Environment tasks
#-------------------------------------------------------------------

class Transition(struct.PyTreeNode):
	"""One step of a rollout, as seen by record_fn."""
	obs: jax.Array            # observation the action was chosen from
	action: jax.Array
	reward: jax.Array
	done: jax.Array           # episode ended at this step
	env_state: EnvState       # state after the step
	policy_state: PolicyState # policy state after the step
	alive: jax.Array          # 1 while the episode runs (this step counts), 0 after its end


class Rollout(struct.PyTreeNode):
	"""Result of EnvTask.rollout. Env and policy states are frozen at the end of the episode."""
	env_state: EnvState       # final state
	policy_state: PolicyState
	total_reward: jax.Array   # sum of the rewards of the episode
	length: jax.Array         # number of steps of the episode
	trajectory: PyTree        # record_fn of every step stacked (max_steps, ...), None without record_fn


class EnvTask(Task):
	"""Rolls out policy = model_factory(params) for at most max_steps steps (one lax.scan) and
	returns (fitness(rollout), info(rollout)).

	Subclasses implement the env adapter:
	    env_reset(key, data) -> (obs, env_state)
	    env_step(key, env_state, action, data) -> (obs, env_state, reward, done)
	and can override fitness (default: total reward) and info (default: episode length, and the
	trajectory when record_fn is given).

	record_fn(transition) -> pytree: what to keep of every step (e.g. lambda t: t.obs); None (default)
	keeps nothing, so that evaluating large populations does not store whole trajectories.
	"""
	model_factory: Callable
	max_steps: int = eqx.field(static=True)
	record_fn: Optional[Callable] = eqx.field(static=True)

	#-------------------------------------------------------------------

	@abc.abstractmethod
	def env_reset(self, key: jax.Array, data: Optional[Data]=None) -> Tuple[jax.Array, EnvState]:
		raise NotImplementedError

	@abc.abstractmethod
	def env_step(self, key: jax.Array, env_state: EnvState, action: jax.Array,
				 data: Optional[Data]=None) -> Tuple[jax.Array, EnvState, jax.Array, jax.Array]:
		raise NotImplementedError

	#-------------------------------------------------------------------

	def fitness(self, rollout: Rollout) -> Float:
		return rollout.total_reward

	def info(self, rollout: Rollout) -> Info:
		info = {"length": rollout.length}
		if rollout.trajectory is not None:
			info["trajectory"] = rollout.trajectory
		return info

	#-------------------------------------------------------------------

	def __call__(self, params: Params, key: jax.Array, data: Optional[Data]=None) -> Tuple[Float, Info]:
		rollout = self.rollout(params, key, data)
		return self.fitness(rollout), self.info(rollout)

	#-------------------------------------------------------------------

	def rollout(self, params: Params, key: jax.Array, data: Optional[Data]=None) -> Rollout:
		policy = self.model_factory(params)
		key_env, key_policy, key_steps = jr.split(key, 3)
		obs, env_state = self.env_reset(key_env, data)
		policy_state = policy.initialize(key_policy)

		def step(carry, key):
			obs, env_state, policy_state, total, length, alive = carry
			key_action, key_env = jr.split(key)
			action, new_policy_state = policy(obs, policy_state, key_action)
			new_obs, new_env_state, reward, done = self.env_step(key_env, env_state, action, data)
			done = jnp.asarray(done, bool)
			total = total + jnp.where(alive, reward, 0.)
			length = length + alive.astype(jnp.int32)
			# freeze everything once the episode is over (some envs auto-reset)
			keep = lambda new, old: jax.tree.map(lambda n, o: jnp.where(alive, n, o), new, old)
			new_obs, new_env_state, new_policy_state = keep((new_obs, new_env_state, new_policy_state),
															(obs, env_state, policy_state))
			record = None
			if self.record_fn is not None:
				record = self.record_fn(Transition(obs, action, reward, done & alive, new_env_state,
												   new_policy_state, alive))
			alive = alive & ~done
			return (new_obs, new_env_state, new_policy_state, total, length, alive), record

		init = (obs, env_state, policy_state, jnp.zeros(()), jnp.zeros((), jnp.int32), jnp.ones((), bool))
		(_, env_state, policy_state, total, length, _), trajectory = jax.lax.scan(
			step, init, jr.split(key_steps, self.max_steps))
		return Rollout(env_state, policy_state, total, length, trajectory)
