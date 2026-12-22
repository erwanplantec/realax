from .base import AsQDTask, EnvTask, MultiTask, Policy, QDTask, Rollout, Task, Transition

# optional backends: only a missing dependency is ignored
try:
	from ._brax import BraxTask
except ImportError:
	pass
try:
	from ._gymnax import GymnaxTask
except ImportError:
	pass
try:
	from ._kheperax import KheperaxTask
except ImportError:
	pass
from .utils import MultiTaskAggregator
from ._metaevo import MetaEvoTask

def make(env: str, *args, **kwargs):
	"""Make a task given by env name, trying brax, gymnax then kheperax.
	
	Raises:
	    ValueError: if no available backend can create the environment
	"""
	for name in ("BraxTask", "GymnaxTask", "KheperaxTask"):
		Task = globals().get(name)
		if Task is None:
			continue
		try:
			return Task(env, *args, **kwargs)
		except Exception:
			pass
	raise ValueError(f"environment : {env} could not be created")


ENV_SPACES = {
	"CartPole-v1": (4, 2, True),
	"Acrobot-v1": (6, 3, True),
	"MountainCar-v0": (2, 3, True),
	"MountainCarContinuous-v0": (2, 1, False),
	"halfcheetah": (17, 6, False),
	"ant": (27, 8, False),
	"walker2d": (17, 6, False),
	"inverted_pendulum": (4, 1, False),
	'inverted_double_pendulum': (8, 1, False),
	"hopper": (11, 3, False),
	"Pendulum-v1": (3, 1, False),
	"PointRobot-misc": (6, 2, False),
	"MetaMaze-misc": (15, 4, True),
	"Reacher-misc": (8, 2, False),
	"reacher": (11, 2, False),
	"FourRooms-misc": (4, 4, True)
}

def get_env_dimensions(env: str):
	if env.startswith("Synthetic-"):
		env = env.replace("Synthetic-", "")
	dims = ENV_SPACES.get(env, None)
	if dims is None:
		env = make(env).env
		#TODO
		raise NotImplementedError(f"no dimensions given for {env}")
	return dims
from . import policies
from .policies import MLPPolicy
