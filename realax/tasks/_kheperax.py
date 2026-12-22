from . import _jax_compat  # noqa: F401  (before kheperax)
from kheperax.tasks.config import KheperaxConfig
from kheperax.tasks.main import KheperaxTask as _KheperaxTask
from kheperax.tasks.target import TargetKheperaxTask, TargetKheperaxConfig
from kheperax.tasks.quad import make_quad_config
from kheperax.simu.robot import Robot
from kheperax.simu.maze import Maze
from kheperax.envs.env import Env
from kheperax.envs.maze_maps import register_target_maze

import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from typing import Callable, Optional

from .base import AsQDTask, EnvTask, Rollout


register_target_maze(
	"empty", 
	segments = [],
	target_pos=(0.15, 0.9),
	target_radius=0.05)

class KheperaxTask(EnvTask):
	"""Return of a policy in a kheperax maze; info["descriptors"] = final (x, y) position of the
	robot, in [0, 1]^2. `task.qd()` is the QD version: (fitness, descriptors, info)."""
	#-------------------------------------------------------------------
	env: Env
	#-------------------------------------------------------------------
	def __init__(
		self,
		maze: str="standard",
		has_target: bool=False,
		max_steps: int=250,
		model_factory: Callable=lambda params: params,
		record_fn: Optional[Callable]=None,
		config_kwargs: Optional[dict]=None,
		robot_kwargs: Optional[dict]=None):
		"""
		Args:
		    maze: kheperax maze name; a "-quad" suffix makes the quad version of the maze
		    has_target: target task (reward: distance to the target) instead of the default one
		    max_steps: episode length limit
		    model_factory: params -> policy (realax.models.Policy)
		    record_fn: Transition -> data kept for every step (see EnvTask)
		    config_kwargs: attributes of the kheperax config to replace
		    robot_kwargs: attributes of the default robot to replace (e.g. laser_angles)
		"""
		is_quad = "-quad" in maze
		maze = maze.replace("-quad", "")
		Config = TargetKheperaxConfig if has_target else KheperaxConfig
		Task = TargetKheperaxTask if has_target else _KheperaxTask
		config = Config.get_default_for_map(maze)
		config.robot = Robot.create_default_robot().replace(**(robot_kwargs or {}))
		for k, v in (config_kwargs or {}).items():
			setattr(config, k, v)
		if is_quad:
			config = make_quad_config(config)
		self.env, *_ = Task.create_default_task(config, random_key=jr.key(1))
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
	#-------------------------------------------------------------------
	def info(self, rollout: Rollout):
		posture = rollout.env_state.robot.posture
		return {**super().info(rollout), "descriptors": jnp.array([posture.x, posture.y])}
	#-------------------------------------------------------------------
	def qd(self) -> AsQDTask:
		return AsQDTask(self, descriptor_dim=2, descriptor_min=0., descriptor_max=1.)
