"""ES on a brax environment with an MLP policy (needs realax[rl]).
For managed runs (configs, seeds, checkpoints), see examples/project."""
import equinox as eqx
import jax.random as jr

import realax as rx
from realax.tasks import ENV_SPACES

env_name = "reacher"
obs_dims, action_dims, _ = ENV_SPACES[env_name]

policy = rx.MLPPolicy(obs_dims, action_dims, width=32, depth=2, key=jr.key(1))
params, statics = eqx.partition(policy, eqx.is_array)
mdl_factory = lambda prms: eqx.combine(prms, statics)

task = rx.BraxTask(env_name, 500, mdl_factory)

evolved_params, state = rx.evolve( #type:ignore
	params,
	task,
	key=jr.key(2),
	strategy="CMA_ES",
	popsize=32,
	eval_reps=3, # number of evaluations per individual
	steps=256,
	use_scan=False, # avoid stacking the states of every step
	progress_bar=True,
) # the return is maximized (default)
policy = mdl_factory(evolved_params)
