"""Components of the example project, selected in configs with `which:`."""
import jax.numpy as jnp
import realax.experiment as rxe


def rastrigin_fn(x):
    x = jnp.clip(x, -5.12, 5.12)
    return 10. * x.shape[0] + jnp.sum(jnp.square(x) - 10. * jnp.cos(2 * jnp.pi * x))


@rxe.TASKS.register("rastrigin")
def rastrigin(model_factory):
    """task(params, key, data) -> (fitness, info): rastrigin of the parameters (minimum 0 at 0)."""
    def task(params, key, data=None):
        return rastrigin_fn(model_factory(params)), {}
    return task


@rxe.TASKS.register("rastrigin_qd")
def rastrigin_qd(model_factory):
    """QD variant: descriptors = the first two coordinates, scaled to [-1, 1]."""
    def task(params, key, data=None):
        x = model_factory(params)
        return rastrigin_fn(x), jnp.clip(x[:2] / 5.12, -1., 1.), {}
    return task
