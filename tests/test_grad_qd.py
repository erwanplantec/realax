import pytest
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
	best = qd.get_solution(state)   # best genotype, unraveled
	assert best.shape == (3,)
	assert float(task(best)[0]) == pytest.approx(float(jnp.max(state.repertoire.fitnesses)), rel=1e-5)


def test_grad_get_solution(x0):
	trainer = rx.OptaxTrainer(5, "adam", lambda k: x0, sphere, learning_rate=0.1, progress_bar=False)
	state = trainer.init_and_train_(jr.key(0))
	assert jnp.array_equal(trainer.get_solution(state), state.params)


def test_train_states_count_steps(x0):
	"""TrainState subclasses: `step` is incremented by BaseTrainer in every loop and chunk."""
	from flax import struct
	assert issubclass(rx.OptaxState, rx.TrainState) and issubclass(rx.QDState, rx.TrainState)
	trainer = rx.OptaxTrainer(7, "adam", lambda k: x0, sphere, learning_rate=0.1, progress_bar=False)
	s0 = trainer.initialize(jr.key(0))
	assert isinstance(s0, struct.PyTreeNode) and int(s0.step) == 0
	assert int(trainer.train(s0, jr.key(1))[0].step) == 7
	assert int(trainer.train_(s0, jr.key(1)).step) == 7
	assert int(trainer.train__(s0, jr.key(1)).step) == 7
	s, metrics = trainer.train_chunk(s0, jr.key(1), 0, 3)
	s, metrics = trainer.train_chunk(s, jr.key(1), 3, 4)
	assert int(s.step) == 7 and metrics["loss"].shape == (4,)
	assert int(rx.OptaxState(x0, None, 0., x0).step) == 0   # subclass fields positional, `step` keyword-only
	with __import__("pytest").raises(TypeError):
		rx.OptaxState(x0, None, 0., x0, 3)
