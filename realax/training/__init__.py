from warnings import warn
from .evo import *
from .grad import OptaxTrainer, optimize
try:
	from .rl import *
except ImportError as e:
	warn(f"rl module cannot be imported (install realax[rl]): {e}")
try:
	from .qd import QDTrainer
except ImportError as e:
	warn(f"qd module cannot be imported (install realax[qd]): {e}")
