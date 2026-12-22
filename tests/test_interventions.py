import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import realax as rx


class Count(rx.Intervention):
	"""Counts its calls and records the last step counter / a random number."""
	def initialize(self, key, state):
		return {"calls": jnp.zeros((), jnp.int32), "last_step": jnp.zeros((), jnp.int32),
				"noise": jnp.zeros(())}

	def __call__(self, state, istate, key):
		return state, {"calls": istate["calls"] + 1, "last_step": state.step, "noise": jr.normal(key)}


class Clip(rx.Intervention):
	bound: float = eqx.field(static=True)

	def __call__(self, state, istate, key):
		return state.replace(params=jnp.clip(state.params, -self.bound, self.bound)), istate


def loss(params, key, data=None):
	return jnp.sum((params - 3.) ** 2), {}


def grad_trainer(steps=10, interventions=()):
	return rx.OptaxTrainer(steps, "sgd", lambda k: jnp.zeros(3), loss, learning_rate=0.1,
						   progress_bar=False, interventions=interventions)


def test_base_class_is_abstract():
	with pytest.raises(TypeError):
		rx.Intervention()


def test_interventions_applied_in_order_after_each_step():
	trainer = grad_trainer(10, [Clip(1.0), Count()])
	state = trainer.init_and_train_(jr.key(0))
	assert isinstance(state, rx.IntervenedState)
	np.testing.assert_allclose(state.train_state.params, 1.)    # clipped (the optimum is 3)
	clip_state, count = state.intervention_states
	assert clip_state is None                                     # default initialize
	assert int(count["calls"]) == 10 and int(count["last_step"]) == 10   # after the step counter
	params, _ = rx.optimize(jnp.zeros(3), loss, jr.key(0), "sgd", steps=10, use_scan=False,
							learning_rate=0.1, interventions=[Clip(1.0)], progress_bar=False)
	np.testing.assert_allclose(params, 1.)


def test_all_loops_agree():
	trainer = grad_trainer(12, [Count()])
	key = jr.key(1)
	s_scan, data = trainer.init_and_train(key)
	s_fori = trainer.init_and_train_(key)
	s_loop = trainer.init_and_train__(key)
	init_key, train_key = jr.split(key)
	s_chunk = trainer.init_state(init_key)
	for start in range(0, 12, 4):
		s_chunk, metrics = trainer.train_chunk(s_chunk, train_key, start, 4)
	assert set(metrics) == {"loss", "best_loss"}                  # metrics of the bare state
	for s in (s_fori, s_loop, s_chunk):
		jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5), s_scan, s)
	assert data["states"].intervention_states[0]["calls"].tolist() == list(range(1, 13))
	noise = data["states"].intervention_states[0]["noise"]
	assert jnp.unique(noise).size == 12                           # a new key each step


def test_loops_require_init_state():
	trainer = grad_trainer(3, [Count()])
	with pytest.raises(TypeError, match="init_state"):
		trainer.train_(trainer.initialize(jr.key(0)), jr.key(1))
	assert not isinstance(grad_trainer(3).init_state(jr.key(0)), rx.IntervenedState)


class Calls(rx.Intervention):
	def initialize(self, key, state):
		return jnp.zeros((), jnp.int32)

	def __call__(self, state, calls, key):
		return state, calls + 1


class ResetMean(rx.Intervention):
	def __call__(self, state, istate, key):
		return state.replace(mean=jnp.zeros_like(state.mean)), istate


def test_es_interventions():
	sphere = lambda x, k, d=None: (-jnp.sum((x - 1.) ** 2), {})
	es = rx.EvosaxTrainer(5, "Open_ES", sphere, jnp.full(3, 2.), popsize=8,
						  interventions=[ResetMean(), Calls()])
	for state in (es.init_and_train_(jr.key(0)), es.init_and_train__(jr.key(0)),
				  es.train__(es.init_state(jr.key(0)), jr.key(1), jit_ask=False, vmap_eval=False)):
		np.testing.assert_allclose(es.get_solution(state), 0.)
		assert int(state.intervention_states[1]) == 5
