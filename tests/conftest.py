import os

# 4 virtual CPU devices so that multi-device code paths can be tested anywhere.
# Must be set before jax is imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax.numpy as jnp
import pytest


def sphere(x, key=None, data=None):
	"""Minimum 0 at x=0."""
	return jnp.sum(jnp.square(x)), dict()


@pytest.fixture
def x0():
	return jnp.ones((4,)) * 2.
