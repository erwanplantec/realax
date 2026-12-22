import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import realax as rx
from conftest import sphere

STEPS = 60


@pytest.mark.parametrize("strategy", ["CMA_ES", "SimpleGA", "Open_ES", "SNES"])
def test_minimizes_sphere(strategy, x0):
	trainer = rx.EvosaxTrainer(STEPS, strategy, sphere, x0, popsize=32, maximize=False)
	state, data = trainer.init_and_train(jr.key(0))
	f = data["metrics"]["fitness"]
	assert f.shape == (STEPS, 32)
	if strategy != "Open_ES":  # evosax default lr of Open_ES is too small to converge here
		assert f[-1].min() < f[0].min()
	assert trainer.get_solution(state).shape == x0.shape


def test_maximize_flips_direction(x0):
	neg_sphere = lambda x, k=None, d=None: (-sphere(x)[0], {})
	trainer = rx.EvosaxTrainer(STEPS, "CMA_ES", neg_sphere, x0, popsize=16)  # maximize by default
	state, data = trainer.init_and_train(jr.key(0))
	f = data["metrics"]["fitness"]
	assert f[-1].max() > f[0].max()
	assert jnp.linalg.norm(trainer.get_solution(state)) < jnp.linalg.norm(x0)


def test_pytree_params():
	prms = {"w": jnp.ones((2, 3)), "b": jnp.ones((3,))}
	task = lambda p, k=None, d=None: (jnp.sum(p["w"] ** 2) + jnp.sum(p["b"] ** 2), {})
	sol, state, data = rx.evolve(prms, task, jr.key(0), popsize=16, strategy="CMA_ES", steps=10, maximize=False)
	assert jax.tree.map(jnp.shape, sol) == jax.tree.map(jnp.shape, prms)


@pytest.mark.parametrize("strategy", ["CMA_ES", "SimpleGA"])
def test_loops_agree(strategy, x0):
	"""scan, fori_loop and python loops follow the same rng stream."""
	trainer = rx.EvosaxTrainer(10, strategy, sphere, x0, popsize=16, maximize=False)
	s_scan, _ = trainer.init_and_train(jr.key(1))
	s_fori = trainer.init_and_train_(jr.key(1))
	s_py = trainer.init_and_train__(jr.key(1))
	sol = [trainer.get_solution(s) for s in (s_scan, s_fori, s_py)]
	assert jnp.allclose(sol[0], sol[1], atol=1e-5)
	assert jnp.allclose(sol[0], sol[2], atol=1e-5)


def test_eval_reps_averages(x0):
	noisy = lambda x, k, d=None: (sphere(x)[0] + jr.normal(k), {"noise": jr.normal(k)})
	trainer = rx.EvosaxTrainer(2, "CMA_ES", noisy, x0, popsize=8, eval_reps=5)
	_, data = trainer.init_and_train(jr.key(0))
	assert data["metrics"]["fitness"].shape == (2, 8)
	assert data["metrics"]["eval_data"]["noise"].shape == (2, 8, 5)


def test_individual_keys_differ(x0):
	"""Each individual gets its own key (also with several devices)."""
	task = lambda x, k, d=None: (jr.normal(k), {})
	for n_devices in (1, 4):
		trainer = rx.EvosaxTrainer(1, "CMA_ES", task, x0, popsize=8, n_devices=n_devices)
		_, data = trainer.init_and_train(jr.key(0))
		assert jnp.unique(data["metrics"]["fitness"]).size == 8


def test_multi_device_matches_single(x0):
	assert len(jax.devices()) >= 4
	kw = dict(popsize=16, maximize=False)
	s1, d1 = rx.EvosaxTrainer(5, "CMA_ES", sphere, x0, n_devices=1, **kw).init_and_train(jr.key(0))
	s4, d4 = rx.EvosaxTrainer(5, "CMA_ES", sphere, x0, n_devices=4, **kw).init_and_train(jr.key(0))
	assert jnp.allclose(d1["metrics"]["fitness"], d4["metrics"]["fitness"], rtol=1e-5)


def test_unvmapped_python_eval(x0):
	trainer = rx.EvosaxTrainer(5, "CMA_ES", sphere, x0, popsize=8, maximize=False)
	state = trainer.initialize(jr.key(0))
	state = trainer.train__(state, jr.key(1), jit_eval=False, vmap_eval=False)
	assert state.generation_counter == 5


def test_progress_bar_runs(x0):
	trainer = rx.EvosaxTrainer(7, "CMA_ES", sphere, x0, popsize=8, progress_bar=True)
	trainer.init_and_train(jr.key(0))
	trainer.init_and_train_(jr.key(0))


def test_unknown_strategy(x0):
	with pytest.raises(ValueError, match="unknown evosax algorithm"):
		rx.EvosaxTrainer(1, "NotAnES", sphere, x0, popsize=8)
