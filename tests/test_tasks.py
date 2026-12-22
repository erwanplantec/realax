import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import realax as rx
from realax.models import Policy
from realax.tasks import AsQDTask, EnvTask, MultiTask, QDTask, Task


class Sphere(Task):
	def __call__(self, params, key, data=None):
		return jnp.sum(params ** 2) + 0.1 * jr.normal(key), {"x": params}


class CounterEnv(EnvTask):
	"""obs = position; action added to it; reward = position; done when position >= 3."""
	def __init__(self, max_steps=10, record_fn=None):
		self.model_factory = lambda params: ConstantPolicy(params)
		self.max_steps = max_steps
		self.record_fn = record_fn

	def env_reset(self, key, data=None):
		return jnp.zeros(()), jnp.zeros(())

	def env_step(self, key, env_state, action, data=None):
		pos = env_state + action
		return pos, pos, pos, pos >= 3


class ConstantPolicy(Policy):
	step: jax.Array

	def __call__(self, obs, state, key):
		return self.step, state + 1

	def initialize(self, key):
		return jnp.zeros((), jnp.int32)


def test_abstract_classes_cannot_be_instantiated():
	for cls in (Task, QDTask, EnvTask, Policy):
		with pytest.raises(TypeError):
			cls()


def test_task_routines():
	task = Sphere()
	f, info = task(jnp.ones(3), jr.key(0))
	f5, info5 = task.evaluate(jnp.ones(3), jr.key(0), reps=5)
	assert f5.shape == () and info5["x"].shape == (5, 3)
	pop = jnp.arange(12.).reshape(4, 3)
	fs, infos = task.evaluate_population(pop, jr.key(0))
	assert fs.shape == (4,) and infos["x"].shape == (4, 3)
	assert jnp.unique(fs - jnp.sum(pop ** 2, -1)).size == 4   # one key per member


def test_env_rollout_freezes_after_done():
	task = CounterEnv(max_steps=10, record_fn=lambda t: (t.reward, t.alive, t.done))
	rollout = task.rollout(jnp.array(1.), jr.key(0))
	# positions 1, 2, 3 (done at step 3): rewards 1 + 2 + 3
	assert int(rollout.length) == 3 and float(rollout.total_reward) == 6.
	assert float(rollout.env_state) == 3.          # terminal state, frozen (else 10)
	assert int(rollout.policy_state) == 3          # policy states frozen too
	rewards, alive, done = rollout.trajectory
	assert rewards.shape == (10,) and alive.tolist() == [True] * 3 + [False] * 7
	assert done.tolist() == [False, False, True] + [False] * 7
	f, info = task(jnp.array(1.), jr.key(0))
	assert float(f) == 6. and int(info["length"]) == 3 and "trajectory" in info


def test_env_rollout_without_record():
	task = CounterEnv(max_steps=2)
	rollout = task.rollout(jnp.array(1.), jr.key(0))
	assert rollout.trajectory is None and int(rollout.length) == 2   # not done: max_steps
	assert set(task(jnp.array(1.), jr.key(0))[1]) == {"length"}


def test_multitask_and_as_qd():
	f, info = MultiTask([Sphere(), Sphere()])(jnp.ones(2), jr.key(0))
	assert jnp.allclose(f, info["tsk_0_fitness"] + info["tsk_1_fitness"])
	qd = AsQDTask(Sphere(), descriptor_dim=2, key="x", descriptor_min=0., descriptor_max=2.)
	f, d, info = qd(jnp.ones(2), jr.key(0))
	assert jnp.allclose(d, jnp.ones(2)) and isinstance(qd, QDTask)


def test_qd_trainer_uses_task_bounds():
	from qdax.core.emitters.standard_emitters import MixingEmitter
	emitter = MixingEmitter(lambda x, k: x, lambda a, b, k: a, 1.0, 8)
	qd = AsQDTask(Sphere(), descriptor_dim=2, key="x", descriptor_min=0., descriptor_max=2.)
	trainer = rx.QDTrainer(emitter, qd, 1, jnp.zeros(2), grid_shape=(4, 4))
	assert float(trainer.centroids.min()) > 0. and float(trainer.centroids.max()) < 2.


def _mlp_task(Task, env_name, obs, act, discrete, **kw):
	policy = rx.MLPPolicy(obs, act, width=8, depth=1, discrete=discrete, key=jr.key(0))
	assert isinstance(policy, Policy)
	params, statics = eqx.partition(policy, eqx.is_array)
	return Task(env_name, model_factory=lambda p: eqx.combine(p, statics), **kw), params


def test_gymnax_task():
	task, params = _mlp_task(rx.GymnaxTask, "CartPole-v1", 4, 2, True, max_steps=50,
							 record_fn=lambda t: t.obs)
	f, info = jax.jit(task)(params, jr.key(0))
	assert 0 < int(info["length"]) <= 50 and float(f) == float(info["length"])   # reward 1 per step
	assert info["trajectory"].shape == (50, 4)


def test_kheperax_task():
	task, params = _mlp_task(rx.KheperaxTask, "standard", 5, 2, False, max_steps=20)   # default robot: 3 lasers + 2 bumpers
	f, info = jax.jit(task)(params, jr.key(0))
	assert info["descriptors"].shape == (2,)
	qd = task.qd()
	f2, d, _ = jax.jit(qd)(params, jr.key(0))
	assert jnp.allclose(d, info["descriptors"]) and (qd.descriptor_min, qd.descriptor_max) == (0., 1.)


def test_brax_task():
	from realax.tasks import ENV_SPACES
	obs, act, _ = ENV_SPACES["reacher"]
	task, params = _mlp_task(lambda env, model_factory, **kw: rx.BraxTask(env, 5, model_factory, **kw),
							 "reacher", obs, act, False)
	f, info = jax.jit(task)(params, jr.key(0))
	assert int(info["length"]) == 5 and jnp.isfinite(f)
