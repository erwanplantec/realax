"""Evaluations: functions of a train state, run outside the training loops.

An evaluation is any `fn(state, key) -> dict of metrics` (scalars or arrays), where `state` is the
bare train state (`unwrap`ped). Nothing else is imposed: it can roll out `trainer.get_solution(state)`
on a test task, compute statistics of a population, etc. It runs between jitted chunks of training,
so it costs nothing at the steps where it does not run, and may be non-jittable.

    evals = {"test": test_fn}
    state = trainer.init_state(init_key)
    for start in range(0, train_steps, 100):
        state, metrics = trainer.train_chunk(state, train_key, start, 100)
        print(run_evals(evals, state, train_key, start + 100))   # {"test/<metric>": ...}

Keys: evaluation `name` at step `s` uses eval_key(train_key, name, s), independent of the training
stream (adding an evaluation does not change training) and of the other evaluations.
The experiment runner (realax.experiment, `evals:` config list) uses the same keys.
"""
import zlib
from typing import Any, Callable, Mapping

import jax
import jax.random as jr

from .interventions import unwrap

type EvalFn = Callable[[Any, jax.Array], Mapping[str, Any]]

EVAL_SALT = 0xE7A1
FINAL_SALT = 0xF1A1


def name_id(name: str) -> int:
	"""Stable 31-bit id of a name (keys must not depend on the order of the evaluations)."""
	return zlib.crc32(name.encode()) & 0x7FFFFFFF


def eval_key(key: jax.Array, name: str, step: int) -> jax.Array:
	"""Key of evaluation `name` at step `step` (key: the train key of the run)."""
	return jr.fold_in(jr.fold_in(jr.fold_in(key, EVAL_SALT), name_id(name)), step)


def final_key(key: jax.Array, name: str) -> jax.Array:
	"""Key of the end-of-training script `name` (key: the train key of the run)."""
	return jr.fold_in(jr.fold_in(key, FINAL_SALT), name_id(name))


def run_evals(evals: Mapping[str, EvalFn], state: Any, key: jax.Array, step: int) -> dict[str, Any]:
	"""Run every evaluation {name: fn} on the bare state; returns {"<name>/<metric>": value}
	(values fetched to the host)."""
	state, out = unwrap(state), {}
	for name, fn in evals.items():
		metrics = jax.device_get(fn(state, eval_key(key, name, step)))
		if not isinstance(metrics, Mapping):
			raise TypeError(f"Evaluation {name!r} must return a dict of metrics, got {type(metrics).__name__}.")
		out.update({f"{name}/{k}": v for k, v in metrics.items()})
	return out
