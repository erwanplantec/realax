import jax.numpy as jnp
import jax.random as jr
import realax as rx
import matplotlib.pyplot as plt

import functools
from qdax.core.emitters.standard_emitters import MixingEmitter
from qdax.core.emitters.mutation_operators import isoline_variation
from qdax.core.containers.mapelites_repertoire import compute_euclidean_centroids

def rastrigin(x, key=None, data=None):
	x = jnp.clip(x, -5.12, 5.12)
	n = x.shape[0]
	A = 10.
	y = A*n + jnp.sum(jnp.square(x) - A*jnp.cos(2*jnp.pi*x))
	return y, x/5.12, dict()


centroids = compute_euclidean_centroids((64,64), minval=-1., maxval=1.)
emitter = MixingEmitter(
	mutation_fn=lambda x, k: x,
	variation_fn=functools.partial(isoline_variation, iso_sigma=0.05, line_sigma=0.1),
	variation_percentage=1.0,
	batch_size=256)

# rastrigin is minimized
qd = rx.QDTrainer(emitter, rastrigin, 512, jnp.zeros((2,)), centroids=centroids, maximize=False, init_std=0.5)

state, data = qd.init_and_train(jr.key(1))

rep = state.repertoire
fit = rep.fitnesses[:, 0] # qdax >= 0.5 fitnesses are (num_centroids, 1)

states = data["states"]
reps = states.repertoire
fits = reps.fitnesses[..., 0] # (steps, num_centroids)
occupied = fits > -jnp.inf
# offset so that all occupied cells count positively
fits_corrected = fits - jnp.min(jnp.where(occupied, fits, jnp.inf))
qd_scores = jnp.where(occupied, fits_corrected, 0).sum(-1)

plt.plot(qd_scores)
plt.show()

auc_qd = qd_scores.mean()
print("AUC QD-score = ", auc_qd)

# (qdax.utils.plotting.plot_2d_map_elites_repertoire fails with numpy 2)
filled = fit > -jnp.inf
plt.scatter(*rep.descriptors[filled].T, c=fit[filled], s=4)
plt.colorbar(label="fitness")
plt.show()
