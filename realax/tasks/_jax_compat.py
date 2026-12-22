"""kheperax 0.2.0 uses jax.tree_map / jax.tree_leaves, which recent jax versions removed. Put them
back where they are missing (imported before kheperax; from EcoEvoDevoNoise's src/jax_compat.py)."""
import jax

for _name in ("tree_map", "tree_leaves"):
    if not hasattr(jax, _name):
        setattr(jax, _name, getattr(jax.tree_util, _name))
