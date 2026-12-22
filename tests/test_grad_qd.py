import functools

import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

import realax as rx
from conftest import sphere


def test_optimize_sphere(x0):
	params, state, data = rx.optimize(x0, sphere, jr.key(0), optimizer="adam", steps=200, learning_rate=0.1)
	assert data["metrics"]["loss"][-1] < data["metrics"]["loss"][0]
	assert state.best_loss <= data["metrics"]["loss"].min() + 1e-6


def test_grad_loops_agree(x0):
	trainer = rx.OptaxTrainer(20, "adam", lambda k: x0, sphere, learning_rate=0.1, progress_bar=False)
	s_scan, _ = trainer.init_and_train(jr.key(0))
	s_py = trainer.init_and_train__(jr.key(0))
	assert jnp.allclose(s_scan.params, s_py.params)


def test_qd_fills_repertoire():
	from qdax.core.emitters.standard_emitters import MixingEmitter
	from qdax.core.emitters.mutation_operators import isoline_variation

	def task(x, key=None, data=None):
		return -jnp.sum(x ** 2), jnp.clip(x[:2], -1., 1.), {}

	emitter = MixingEmitter(
		mutation_fn=lambda x, k: x,
		variation_fn=functools.partial(isoline_variation, iso_sigma=0.2, line_sigma=0.1),
		variation_percentage=1.0, batch_size=32)
	qd = rx.QDTrainer(emitter, task, 20, jnp.zeros((3,)), grid_shape=(8, 8), init_std=0.5)
	state0 = qd.initialize(jr.key(0))
	state, data = qd.train(state0, jr.key(1))
	filled = lambda s: int(jnp.sum(s.repertoire.fitnesses > -jnp.inf))
	assert filled(state) > filled(state0)
	assert data["metrics"]["bd"].shape == (20, 32, 2)
