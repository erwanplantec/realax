"""Summary

Attributes:
    Data (TYPE): Description
    Params (TYPE): Description
"""
from .base import BaseTrainer, TrainState
from .interventions import Intervention, unwrap

import jax
import jax.numpy as jnp
import optax
from typing import Callable, Optional, Sequence, Union, Tuple
from jaxtyping import Float, PyTree

type Params = PyTree[...]
type Data = PyTree[...]

class OptaxState(TrainState):
	"""State of OptaxTrainer (step: number of optimizer updates done)."""
	params: Params
	opt_state: optax.OptState
	best_loss: Float
	best_params: Params

class OptaxTrainer(BaseTrainer):
	
	"""
	Attributes:
	    initializer (TYPE): Description
	    loss_fn (TYPE): Description
	    optimizer (TYPE): Description
	"""
	#-------------------------------------------------------------------
	optimizer: optax.GradientTransformation
	loss_fn: Callable[[Params, jax.Array], Tuple[Float, Data]]
	initializer: Callable[[jax.Array], Params]
	#-------------------------------------------------------------------

	def __init__(
		self, 
		epochs: int,
		optimizer: Union[optax.GradientTransformation, str],
		initializer: Callable[[jax.Array], Params],
		loss_fn: Callable[[Params, jax.Array], Float], 
		learning_rate: Optional[float]=0.01,
		opt_kws: Optional[dict]={},
	    progress_bar: Optional[bool]=True,
	    metrics_fn: Optional[Callable]=None,
	    interventions: Sequence[Intervention]=()):
		"""Summary
		
		Args:
		    epochs (int): Description
		    optimizer (Union[optax.GradientTransformation, str]): Description
		    initializer (Callable[[jax.Array], Params]): Description
		    loss_fn (Callable[[Params, jax.Array], Float]): Description
		    learning_rate (Optional[float], optional): Description
		    opt_kws (Optional[dict], optional): Description
		    interventions (Sequence[Intervention]): applied after each step (see BaseTrainer)
		    metrics_fn (Optional[Callable], optional): extra metrics fn(state, step_data) -> dict
		    progress_bar (Optional[bool], optional): Description
		"""
		super().__init__(epochs, progress_bar=progress_bar, metrics_fn=metrics_fn,
						 interventions=interventions)
		
		if isinstance(optimizer, str):
			OPT = getattr(optax, optimizer)
			self.optimizer = OPT(learning_rate=learning_rate, **opt_kws)
		else:
			self.optimizer = optimizer

		self.loss_fn = loss_fn
		self.initializer = initializer

	#-------------------------------------------------------------------

	def train_params(self, params: Params, key: jax.Array)->Tuple[OptaxState, Data]:
		"""Summary
		
		Args:
		    params (Params): Description
		    key (jax.Array): Description
		
		Returns:
		    Tuple[OptaxState, Data]: Description
		"""
		state = OptaxState(params=params, opt_state=self.optimizer.init(params),
						   best_params=params, best_loss=jnp.inf)
		return self.train(state, key) # type: ignore

	#-------------------------------------------------------------------

	def train_step(self, state: OptaxState, key: jax.Array, data: Optional[PyTree]=None) -> Tuple[OptaxState, Data]:
		"""Summary
		
		Args:
		    state (OptaxState): Description
		    key (jax.Array): Description
		    data (Optional[PyTree], optional): Description
		
		Returns:
		    Tuple[OptaxState, Data]: Description
		"""
		[loss, eval_data], grads = jax.value_and_grad(self.loss_fn, has_aux=True)(state.params, key)
		updates, opt_state = self.optimizer.update(grads, state.opt_state, state.params)
		params = optax.apply_updates(state.params, updates)
		is_best = loss<state.best_loss
		bl = jnp.where(is_best, loss, state.best_loss)
		bp = jax.tree.map(lambda p, bp: jnp.where(is_best, p, bp), state.params, state.best_params)
		return (state.replace(params=params, opt_state=opt_state, best_params=bp, best_loss=bl),
				{"loss": loss, "eval_data": eval_data})

	#-------------------------------------------------------------------

	def default_metrics(self, state: OptaxState, step_data: Data) -> dict:
		return {"loss": step_data["loss"], "best_loss": state.best_loss}

	def get_solution(self, state: OptaxState) -> Params:
		"""The current parameters (best_params holds the best ones seen in training)."""
		return unwrap(state).params

	#-------------------------------------------------------------------

	def initialize(self, key: jax.Array) -> OptaxState:
		"""Summary
		
		Args:
		    key (jax.Array): Description
		
		Returns:
		    OptaxState: Description
		"""
		init_params = self.initializer(key)
		opt_state = self.optimizer.init(init_params)
		return OptaxState(params=init_params, opt_state=opt_state,
						  best_params=init_params, best_loss=jnp.inf)


def optimize(
	prms: Params, 
	loss_fn: Callable, 
	key: jax.Array, 
	optimizer: str="adamw", 
	steps: int=1024,
	learning_rate: float=1e-3,
	use_scan=True,
	**kwargs):

	opt = OptaxTrainer(steps, optimizer, initializer=lambda _:prms, loss_fn=loss_fn, 
		learning_rate=learning_rate, **kwargs)

	if use_scan:
		state, data = opt.init_and_train(key)
		return unwrap(state).params, state, data
	else:
		state = opt.init_and_train_(key)
		return unwrap(state).params, state
 