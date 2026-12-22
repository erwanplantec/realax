"""Model implementations (equinox modules) for realax trainers and tasks.

    Policy      interface of the policies rolled out by realax.tasks.EnvTask
    MLPPolicy   stateless MLP policy
"""
from .base import Policy
from .mlp import ACTIVATIONS, MLPPolicy

__all__ = ["ACTIVATIONS", "MLPPolicy", "Policy"]
