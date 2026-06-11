"""System identification task for the optogenetic toggle switch (opto_toggle_switch).

The circuit runs with unknown kinetic parameters θ* (k_tx, k_tl, k_on, k_off, ...)
stored in SysIdTaskParams. The agent drives two light inputs U = [u_A, u_B] ∈ [0,1]²
and observes the GFP reporter copy number (driven like gene A). Between episodes the
cell resets to a bistable initial state (B-high by default), but θ* is fixed — it is
a property of the circuit, not the cell.

Reward is zero; the inference algorithm is the agent, and its objective (information
gain or posterior entropy) is computed outside the environment. Protein and promoter
states are latent: only the single GFP channel is observable.
"""

from typing import Any, NamedTuple

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from myriad.core.spaces import Box
from myriad.core.types import PRNGKey
from myriad.envs.environment import Environment
from myriad.utils import filter_kwargs

from ..physics import (
    PhysicsConfig,
    PhysicsParams,
    PhysicsParamsPrior,
    initial_physics,
    step_physics,
)


class SysIdTaskState(NamedTuple):
    """State for the opto_toggle_switch system identification task.

    Attributes:
        physics: Underlying stochastic physics state (13 species + time)
        t: Timestep counter within the current episode (0 to max_steps)
        U: Previous light input [u_A, u_B] — used by step_physics for
            pending-reaction invalidation when the action changes.
    """

    physics: Any
    t: Array
    U: Array


@struct.dataclass
class SysIdTaskConfig:
    """Static configuration for the opto_toggle_switch SysID task."""

    physics: PhysicsConfig = struct.field(default_factory=PhysicsConfig)
    max_steps: int = 288  # 288 × 5 min = 24 h
    # Maps the fully-activated reporter steady state (k_tx_gfp/d_gfp = 2/0.02 ≈ 100,
    # measured ~104) to a normalized observation of ≈ 1.0.
    GFP_obs_normalizer: float = 100.0
    init_state: str = "B_high"  # "B_high" or "A_high"


@struct.dataclass
class SysIdTaskParams:
    """Dynamic parameters for the SysID task — the unknown circuit parameters θ*.

    Vmappable: pass different SysIdTaskParams per-env to simulate a population of
    cells each with its own kinetic parameters.
    """

    physics: PhysicsParams = struct.field(default_factory=PhysicsParams)


@struct.dataclass
class SysIdTaskParamsPrior:
    """Prior distribution over SysID task parameters."""

    physics: PhysicsParamsPrior = struct.field(default_factory=PhysicsParamsPrior)

    def sample(self, key: PRNGKey) -> SysIdTaskParams:
        return SysIdTaskParams(physics=self.physics.sample(key))


class SysIdObs(NamedTuple):
    """Observation for the opto_toggle_switch SysID task.

    Only the GFP reporter copy number is observable (single fluorescence channel
    reporting gene-A activity).

    Attributes:
        GFP_normalized: GFP count divided by GFP_obs_normalizer
    """

    GFP_normalized: Array

    def to_array(self) -> Array:
        return jnp.array([self.GFP_normalized])

    @classmethod
    def from_array(cls, arr: Array) -> "SysIdObs":
        chex.assert_shape(arr, (1,))
        return cls(GFP_normalized=arr[0])  # type: ignore


def get_obs(state: SysIdTaskState, config: SysIdTaskConfig) -> SysIdObs:
    return SysIdObs(GFP_normalized=state.physics.GFP / config.GFP_obs_normalizer)


def _reset(
    key: PRNGKey,
    params: SysIdTaskParams,
    config: SysIdTaskConfig,
) -> tuple[SysIdObs, SysIdTaskState]:
    """Reset to the bistable initial cell state. θ* is unchanged — it lives in params."""
    del params, key  # init is deterministic; signature kept for protocol
    state = SysIdTaskState(
        physics=initial_physics(config.init_state),
        t=jnp.array(0),
        U=jnp.zeros(2, dtype=jnp.float32),
    )
    return get_obs(state, config), state


def _step(
    key: PRNGKey,
    state: SysIdTaskState,
    action: Array,
    params: SysIdTaskParams,
    config: SysIdTaskConfig,
) -> tuple[SysIdObs, SysIdTaskState, Array, Array, dict[str, Any]]:
    """Step the circuit forward one interval using θ* from params.

    Args:
        key: RNG key for Gillespie simulation
        state: Current task state
        action: Two light intensities [u_A, u_B] ∈ [0, 1]
        params: Task parameters carrying θ*
        config: Static task configuration

    Returns:
        obs, next_state, reward (always 0.0), done, info
    """
    interval_start = state.t * config.physics.timestep_minutes
    next_physics = step_physics(
        key,
        state.physics,
        action,
        params.physics,
        config.physics,
        previous_action=state.U,
        interval_start=interval_start,
    )
    t_next = state.t + 1
    done = (t_next >= config.max_steps).astype(jnp.float32)
    next_state = SysIdTaskState(physics=next_physics, t=t_next, U=action)
    obs = get_obs(next_state, config)
    # Protein "units" (monomer + 2*dimer) are useful sanity signals for logging.
    info = {
        "GFP": next_physics.GFP,
        "A": next_physics.A + 2.0 * next_physics.A2,
        "B": next_physics.B + 2.0 * next_physics.B2,
        "U": action,
    }
    return obs, next_state, jnp.array(0.0), done, info


step = jax.jit(_step, static_argnames=["config"])
reset = jax.jit(_reset, static_argnames=["config"])


def get_obs_shape(config: SysIdTaskConfig) -> tuple[int, ...]:
    del config
    return (1,)


def get_action_space(config: SysIdTaskConfig) -> Box:
    """Two continuous light intensities [u_A, u_B] ∈ [0, 1]²."""
    del config
    return Box(low=0.0, high=1.0, shape=(2,), dtype=jnp.float32)


def make_env(
    config: SysIdTaskConfig | None = None,
    params: SysIdTaskParams | None = None,
    params_prior: SysIdTaskParamsPrior | None = None,
    **kwargs,
) -> Environment[SysIdTaskState, SysIdTaskConfig, SysIdTaskParams, SysIdObs]:
    """Create an opto_toggle_switch system identification environment.

    Args:
        config: Static task config. If None, built from kwargs.
        params: Task params carrying θ*. If None, uses PhysicsParams defaults.
        params_prior: Optional prior for domain randomization. If set,
            ``env.sample_params_fn`` will sample distinct θ* per parallel env.
            Can also be triggered via flat kwargs (e.g. ``k_tx_scale=0.3``).
        **kwargs: Forwarded to SysIdTaskConfig / PhysicsConfig / PhysicsParams /
            PhysicsParamsPrior via filter_kwargs.

    Returns:
        Environment instance for the SysID task.

    Example:
        >>> env = make_env()
        >>> env = make_env(k_tx_scale=0.3, k_on_scale=0.2)
        >>> env = make_env(init_state="A_high")
    """
    if config is None:
        sysid_kwargs = {k: v for k, v in filter_kwargs(kwargs, SysIdTaskConfig).items() if k != "physics"}
        config = SysIdTaskConfig(
            physics=PhysicsConfig(**filter_kwargs(kwargs, PhysicsConfig)),
            **sysid_kwargs,
        )

    if params is None:
        params = SysIdTaskParams(physics=PhysicsParams(**filter_kwargs(kwargs, PhysicsParams)))

    if params_prior is None:
        prior_kwargs = filter_kwargs(kwargs, PhysicsParamsPrior)
        if prior_kwargs:
            params_prior = SysIdTaskParamsPrior(physics=PhysicsParamsPrior(**prior_kwargs))

    sample_fn = params_prior.sample if params_prior is not None else None

    return Environment(
        step=step,
        reset=reset,
        get_action_space=get_action_space,
        get_obs_shape=get_obs_shape,
        params=params,
        config=config,
        sample_params_fn=sample_fn,
    )
