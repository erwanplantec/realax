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


# --- evaluations (`evals:` / `final:` config lists) -----------------------------------------------

@rxe.EVALS.register("solution")
def solution_eval(exp, noise: float = 0.0, reps: int = 8):
    """Rastrigin of the trainer's solution, also under parameter noise (a robustness test)."""
    import jax
    import jax.random as jr

    def fn(state, key):
        x = exp.components.model_factory(exp.trainer.get_solution(state))
        noisy = jax.vmap(lambda k: rastrigin_fn(x + noise * jr.normal(k, x.shape)))(jr.split(key, reps))
        return {"rastrigin": rastrigin_fn(x), "noisy_rastrigin": noisy.mean(), "norm": jnp.linalg.norm(x)}
    return fn


@rxe.FINALS.register("landscape")
def landscape_plot(exp, n: int = 200):
    """Plot of the rastrigin landscape along the first two coordinates around the final solution
    (landscape.png in the run folder, if matplotlib is installed); returns the final distance to
    the optimum."""
    import numpy as np

    def fn(state, key, run_dir):
        x = np.asarray(exp.components.model_factory(exp.trainer.get_solution(state)))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            plt = None
        if plt is not None:
            g = np.linspace(-5.12, 5.12, n)
            X, Y = np.meshgrid(g, g)
            rest = 10. * (x.shape[0] - 2) + np.sum(x[2:] ** 2 - 10. * np.cos(2 * np.pi * x[2:]))
            Z = 20. + X ** 2 + Y ** 2 - 10. * (np.cos(2 * np.pi * X) + np.cos(2 * np.pi * Y)) + rest
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.contourf(X, Y, Z, levels=30, cmap="viridis")
            ax.plot(x[0], x[1], "r*", ms=12)
            ax.set_title("final solution (x0, x1)")
            fig.savefig(run_dir / "landscape.png", dpi=80, bbox_inches="tight")
            plt.close(fig)
        return {"distance": float(np.linalg.norm(x))}
    return fn
