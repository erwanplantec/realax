from typing import Callable, Optional

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.sharding import PartitionSpec as P
from tqdm import tqdm


#-------------------------------------------------------------------
# Progress bars
#-------------------------------------------------------------------

def _progress_callback(num_steps: int, message: Optional[str]=None):
	"""Returns a function to call inside a jitted loop (with the iteration number) that
	advances a tqdm bar on host. The bar is created on the first call and closed after
	num_steps calls, so the same compiled loop can be run several times."""
	bars = {}

	def update(_):
		if "bar" not in bars:
			bars["bar"] = tqdm(total=num_steps, desc=message or "")
		bar = bars["bar"]
		bar.update(1)
		if bar.n >= num_steps:
			bar.close()
			del bars["bar"]

	return lambda i: jax.debug.callback(update, i)


def progress_bar_scan(num_steps: int, message: Optional[str]=None):
	"""Decorator adding a progress bar to the body `f(carry, x)` of a lax.scan of num_steps steps."""
	tick = _progress_callback(num_steps, message)
	def deco(func):
		def wrapper(carry, x):
			tick(x)
			return func(carry, x)
		return wrapper
	return deco


def progress_bar_fori(num_steps: int, message: Optional[str]=None):
	"""Decorator adding a progress bar to the body `f(i, carry)` of a lax.fori_loop of num_steps steps."""
	tick = _progress_callback(num_steps, message)
	def deco(func):
		def wrapper(i, carry):
			tick(i)
			return func(i, carry)
		return wrapper
	return deco


#-------------------------------------------------------------------
# Evaluation of populations (shared by evolutionary trainers)
#-------------------------------------------------------------------

def average_over_reps(task: Callable, eval_reps: int) -> Callable:
	"""Wraps task(params, key, data) -> (*scores, info) so that it is evaluated eval_reps
	times with different keys: scores (fitness, descriptors...) are averaged over the
	repetitions, info is stacked (leading axis eval_reps)."""
	if eval_reps <= 1:
		return task

	def _task(params, key, data=None):
		*scores, info = jax.vmap(task, in_axes=(None, 0, None))(params, jr.split(key, eval_reps), data)
		return *[jnp.mean(s, axis=0) for s in scores], info

	return _task


def make_population_eval(task: Callable, n_devices: int=1, decode: Callable=lambda x: x) -> Callable:
	"""Returns eval(population, key, data) evaluating task(decode(x), key, data) on every
	member of population (a pytree with a leading population axis), each with its own key.
	With n_devices > 1 the population is split over devices with shard_map (its size must be
	divisible by n_devices); data is replicated."""
	# Auto axis: shard_map reshards its (replicated) inputs itself
	mesh = (jax.make_mesh((n_devices,), ("p",), axis_types=(jax.sharding.AxisType.Auto,))
			if n_devices > 1 else None)

	def eval_fn(population, key, data=None):
		popsize = jax.tree.leaves(population)[0].shape[0]
		# data is closed over (not an argument): replicated on all devices, may be None
		batched = jax.vmap(lambda x, k: task(decode(x), k, data))
		if mesh is not None:
			batched = jax.shard_map(batched, mesh=mesh, in_specs=(P("p"), P("p")),
									out_specs=P("p"), check_vma=False)
		return batched(population, jr.split(key, popsize))

	return eval_fn
