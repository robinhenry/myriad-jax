"""Pure stateless physics for the optogenetic toggle switch (opto_toggle_switch).

Two genes, A and B, mutually repress each other. Each protein homodimerizes, and
the dimer is the active repressor. Each promoter has two explicit operator-binding
states, so repression is modeled as an occupancy chain:

    free promoter -> one dimer bound -> two dimers bound

Transcription occurs only from the free promoter state. Two light inputs,
``u_A`` and ``u_B`` in [0, 1], modulate the active transcription rate of the
corresponding gene via ``f = leak + (1 - leak) * u``.

This is a discrete, mass-action, SSA-friendly system: repression is NOT collapsed
into Hill functions — the two operator-site occupancy states are kept explicit.

System Description:
    Light Inputs (u_A, u_B) → genes A, B (mutual repression via dimer occupancy)
    Optional GFP reporter driven like gene A.

    13 species:
        gA0, gA1, gA2 — promoter A free / 1-bound / 2-bound
        mA, A, A2      — mRNA A, protein A monomer, protein A dimer
        gB0, gB1, gB2 — promoter B free / 1-bound / 2-bound
        mB, B, B2      — mRNA B, protein B monomer, protein B dimer
        GFP            — reporter (transcribed from free promoter A)

    24 reactions (see ``compute_propensities`` for the full table).

Reference:
    Optogenetic toggle switch with two operator sites per promoter (occupancy-count
    representation). Factor-2 multiplicities on first-binding / doubly-bound-unbinding
    reactions arise because a free promoter has two equivalent sites and a doubly
    bound promoter has two equivalent ways to lose one dimer.
"""

import math
from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp
from crn_jax.gillespie import simulate_interval
from crn_jax.kinetics import sample_lognormal
from flax import struct
from jax import Array

from myriad.core.types import PRNGKey

# Number of reaction channels (with GFP reporter).
NUM_REACTIONS = 24

# Field order for to_array() / from_array() — the 13 species after ``time``.
_SPECIES_FIELDS = (
    "gA0",
    "gA1",
    "gA2",
    "mA",
    "A",
    "A2",
    "gB0",
    "gB1",
    "gB2",
    "mB",
    "B",
    "B2",
    "GFP",
)


class PhysicsState(NamedTuple):
    """Pure physical state of the optogenetic toggle switch.

    All species are integer-valued copy numbers stored as floats (so propensities
    like ``k_dim * A * (A - 1) / 2`` stay differentiable-friendly and vmappable).

    Attributes:
        time: Current simulation time (minutes)
        gA0, gA1, gA2: Promoter A occupancy states (free / 1 dimer / 2 dimers bound)
        mA, A, A2: mRNA A, protein A monomer, protein A dimer
        gB0, gB1, gB2: Promoter B occupancy states (free / 1 dimer / 2 dimers bound)
        mB, B, B2: mRNA B, protein B monomer, protein B dimer
        GFP: Reporter protein (transcribed from free promoter A)
        next_reaction_time: Scheduled time of next reaction (minutes). Set to inf
            when no reaction is pending (sample fresh). Preserved across RL step
            boundaries for physical accuracy.
    """

    time: Array
    gA0: Array
    gA1: Array
    gA2: Array
    mA: Array
    A: Array
    A2: Array
    gB0: Array
    gB1: Array
    gB2: Array
    mB: Array
    B: Array
    B2: Array
    GFP: Array
    next_reaction_time: Array

    def to_array(self) -> Array:
        """Convert to flat array for NN-based agents.

        Note: next_reaction_time is excluded as it's internal bookkeeping.

        Returns:
            Array of shape (14,) with [time, gA0, gA1, gA2, mA, A, A2,
            gB0, gB1, gB2, mB, B, B2, GFP]
        """
        return jnp.stack([self.time] + [getattr(self, f) for f in _SPECIES_FIELDS])

    @classmethod
    def from_array(cls, arr: Array) -> "PhysicsState":
        """Create state from flat array.

        Args:
            arr: Array of shape (14,) with [time, <13 species>]

        Returns:
            PhysicsState instance (next_reaction_time defaults to inf)
        """
        chex.assert_shape(arr, (14,))
        species = {f: arr[i + 1] for i, f in enumerate(_SPECIES_FIELDS)}
        return cls(time=arr[0], next_reaction_time=jnp.array(jnp.inf), **species)  # type: ignore

    @classmethod
    def create(
        cls,
        time: Array,
        gA0: Array,
        gA1: Array,
        gA2: Array,
        mA: Array,
        A: Array,
        A2: Array,
        gB0: Array,
        gB1: Array,
        gB2: Array,
        mB: Array,
        B: Array,
        B2: Array,
        GFP: Array,
        next_reaction_time: Array | None = None,
    ) -> "PhysicsState":
        """Factory method to create PhysicsState with default next_reaction_time."""
        if next_reaction_time is None:
            next_reaction_time = jnp.array(jnp.inf)
        return cls(
            time=time,
            gA0=gA0,
            gA1=gA1,
            gA2=gA2,
            mA=mA,
            A=A,
            A2=A2,
            gB0=gB0,
            gB1=gB1,
            gB2=gB2,
            mB=mB,
            B=B,
            B2=B2,
            GFP=GFP,
            next_reaction_time=next_reaction_time,
        )


def initial_physics(init_state: str = "B_high") -> PhysicsState:
    """Build the initial bistable physics state.

    Single-copy genes (promoter conservation C = 1 for each gene).

    Args:
        init_state: "B_high" (default) starts with gene B dominant — promoter A
            fully repressed (gA2=1), B expressed (mB=5, B=80, B2=120). "A_high"
            is the symmetric swap.

    Returns:
        PhysicsState at time 0 with next_reaction_time = inf.
    """
    z = jnp.array(0.0)
    if init_state == "B_high":
        return PhysicsState.create(
            time=jnp.array(0.0),
            gA0=z,
            gA1=z,
            gA2=jnp.array(1.0),
            mA=z,
            A=z,
            A2=z,
            gB0=jnp.array(1.0),
            gB1=z,
            gB2=z,
            mB=jnp.array(5.0),
            B=jnp.array(80.0),
            B2=jnp.array(120.0),
            GFP=z,
        )
    if init_state == "A_high":
        return PhysicsState.create(
            time=jnp.array(0.0),
            gA0=jnp.array(1.0),
            gA1=z,
            gA2=z,
            mA=jnp.array(5.0),
            A=jnp.array(80.0),
            A2=jnp.array(120.0),
            gB0=z,
            gB1=z,
            gB2=jnp.array(1.0),
            mB=z,
            B=z,
            B2=z,
            GFP=z,
        )
    raise ValueError(f"Unknown init_state {init_state!r}; expected 'B_high' or 'A_high'")


@struct.dataclass
class PhysicsConfig:
    """Static structural constants for the toggle switch.

    Compile-time constants passed as static_argnames to jit. Kinetic parameters
    belong in PhysicsParams because they vary between cells and are the targets of
    system identification.
    """

    timestep_minutes: float = 5.0  # Physical timestep (minutes)
    max_gillespie_steps: int = 10_000  # Safety cap on reactions per interval


@struct.dataclass
class PhysicsParams:
    """Dynamic kinetic parameters — vmappable over parameter space.

    Defaults from the toggle-switch spec. All rates are per-minute.
    """

    k_tx: float | Array = 2.0  # Transcription max
    k_tl: float | Array = 5.0  # Translation
    k_tx_gfp: float | Array = 2.0  # Reporter transcription
    d_m: float | Array = 0.4  # mRNA degradation
    d_p: float | Array = 0.03  # Monomer degradation
    d_dim: float | Array = 0.0  # Dimer degradation
    d_gfp: float | Array = 0.02  # Reporter degradation
    k_dim: float | Array = 0.02  # Dimerization
    k_undim: float | Array = 1.0  # Dimer dissociation
    k_on: float | Array = 0.1  # Operator binding, per (dimer * min)
    k_off: float | Array = 0.05  # Operator unbinding
    leak: float | Array = 0.05  # Basal transcription fraction


@struct.dataclass
class PhysicsParamsPrior:
    """Log-normal prior over kinetic parameters.

    Each parameter p is sampled as p ~ exp(Normal(loc, scale)). With scale=0 the
    distribution collapses to a point mass at exp(loc), so the default (all scales
    zero) is fully deterministic and backward compatible.

    Note: d_dim defaults to 0.0 (log undefined), so it is treated as a fixed
    constant rather than a log-normal variate — there is no d_dim loc/scale.
    """

    k_tx_loc: float | Array = math.log(2.0)
    k_tx_scale: float | Array = 0.0
    k_tl_loc: float | Array = math.log(5.0)
    k_tl_scale: float | Array = 0.0
    k_tx_gfp_loc: float | Array = math.log(2.0)
    k_tx_gfp_scale: float | Array = 0.0
    d_m_loc: float | Array = math.log(0.4)
    d_m_scale: float | Array = 0.0
    d_p_loc: float | Array = math.log(0.03)
    d_p_scale: float | Array = 0.0
    d_gfp_loc: float | Array = math.log(0.02)
    d_gfp_scale: float | Array = 0.0
    k_dim_loc: float | Array = math.log(0.02)
    k_dim_scale: float | Array = 0.0
    k_undim_loc: float | Array = math.log(1.0)
    k_undim_scale: float | Array = 0.0
    k_on_loc: float | Array = math.log(0.1)
    k_on_scale: float | Array = 0.0
    k_off_loc: float | Array = math.log(0.05)
    k_off_scale: float | Array = 0.0
    # d_dim is fixed (not log-normal — default 0.0 has no log).
    d_dim: float | Array = 0.0

    def sample(self, key: PRNGKey) -> PhysicsParams:
        keys = jax.random.split(key, 11)
        return PhysicsParams(
            k_tx=sample_lognormal(keys[0], self.k_tx_loc, self.k_tx_scale),
            k_tl=sample_lognormal(keys[1], self.k_tl_loc, self.k_tl_scale),
            k_tx_gfp=sample_lognormal(keys[2], self.k_tx_gfp_loc, self.k_tx_gfp_scale),
            d_m=sample_lognormal(keys[3], self.d_m_loc, self.d_m_scale),
            d_p=sample_lognormal(keys[4], self.d_p_loc, self.d_p_scale),
            d_gfp=sample_lognormal(keys[5], self.d_gfp_loc, self.d_gfp_scale),
            k_dim=sample_lognormal(keys[6], self.k_dim_loc, self.k_dim_scale),
            k_undim=sample_lognormal(keys[7], self.k_undim_loc, self.k_undim_scale),
            k_on=sample_lognormal(keys[8], self.k_on_loc, self.k_on_scale),
            k_off=sample_lognormal(keys[9], self.k_off_loc, self.k_off_scale),
            d_dim=self.d_dim,
        )


def compute_propensities(
    state: PhysicsState,
    action: Array,
    params: PhysicsParams,
) -> Array:
    """Compute reaction propensities for all 24 reactions.

    Args:
        state: Current physical state
        action: Two light intensities [u_A, u_B], each in [0, 1]
        params: Kinetic parameters — vmappable

    Returns:
        Array of shape (24,) with non-negative propensities in the fixed index
        order documented below.

    Index | reaction                | propensity
    ------+-------------------------+--------------------------
    0     | gA0 -> gA0 + mA         | k_tx * f_A * gA0
    1     | mA  -> mA + A           | k_tl * mA
    2     | mA  -> 0                | d_m * mA
    3     | A   -> 0                | d_p * A
    4     | A + A -> A2             | k_dim * A * (A - 1) / 2
    5     | A2  -> A + A            | k_undim * A2
    6     | A2  -> 0                | d_dim * A2
    7     | gB0 + A2 -> gB1         | 2 * k_on * gB0 * A2
    8     | gB1 + A2 -> gB2         | k_on * gB1 * A2
    9     | gB1 -> gB0 + A2         | k_off * gB1
    10    | gB2 -> gB1 + A2         | 2 * k_off * gB2
    11    | gB0 -> gB0 + mB         | k_tx * f_B * gB0
    12    | mB  -> mB + B           | k_tl * mB
    13    | mB  -> 0                | d_m * mB
    14    | B   -> 0                | d_p * B
    15    | B + B -> B2             | k_dim * B * (B - 1) / 2
    16    | B2  -> B + B            | k_undim * B2
    17    | B2  -> 0                | d_dim * B2
    18    | gA0 + B2 -> gA1         | 2 * k_on * gA0 * B2
    19    | gA1 + B2 -> gA2         | k_on * gA1 * B2
    20    | gA1 -> gA0 + B2         | k_off * gA1
    21    | gA2 -> gA1 + B2         | 2 * k_off * gA2
    22    | gA0 -> gA0 + GFP        | k_tx_gfp * f_A * gA0
    23    | GFP -> 0                | d_gfp * GFP
    """
    u_A = action[0]
    u_B = action[1]
    f_A = params.leak + (1.0 - params.leak) * u_A
    f_B = params.leak + (1.0 - params.leak) * u_B

    s = state
    return jnp.array(
        [
            params.k_tx * f_A * s.gA0,  # 0
            params.k_tl * s.mA,  # 1
            params.d_m * s.mA,  # 2
            params.d_p * s.A,  # 3
            params.k_dim * s.A * (s.A - 1.0) / 2.0,  # 4
            params.k_undim * s.A2,  # 5
            params.d_dim * s.A2,  # 6
            2.0 * params.k_on * s.gB0 * s.A2,  # 7
            params.k_on * s.gB1 * s.A2,  # 8
            params.k_off * s.gB1,  # 9
            2.0 * params.k_off * s.gB2,  # 10
            params.k_tx * f_B * s.gB0,  # 11
            params.k_tl * s.mB,  # 12
            params.d_m * s.mB,  # 13
            params.d_p * s.B,  # 14
            params.k_dim * s.B * (s.B - 1.0) / 2.0,  # 15
            params.k_undim * s.B2,  # 16
            params.d_dim * s.B2,  # 17
            2.0 * params.k_on * s.gA0 * s.B2,  # 18
            params.k_on * s.gA1 * s.B2,  # 19
            params.k_off * s.gA1,  # 20
            2.0 * params.k_off * s.gA2,  # 21
            params.k_tx_gfp * f_A * s.gA0,  # 22
            params.d_gfp * s.GFP,  # 23
        ]
    )


def apply_reaction(state: PhysicsState, reaction_idx: Array) -> PhysicsState:
    """Apply a single reaction to update the state.

    Uses jax.lax.switch for JAX-compatible control flow. Every species decrement
    is floored at 0. Operator binding/unbinding moves a promoter between occupancy
    states AND consumes/releases a repressor dimer in the same reaction.

    Args:
        state: Current physical state
        reaction_idx: Index of reaction to apply (0-23, see compute_propensities)

    Returns:
        Updated physical state after reaction
    """

    def dec(x: Array) -> Array:
        return jnp.maximum(x - 1.0, 0.0)

    def r0(s):  # gA0 -> gA0 + mA
        return s._replace(mA=s.mA + 1.0)

    def r1(s):  # mA -> mA + A
        return s._replace(A=s.A + 1.0)

    def r2(s):  # mA -> 0
        return s._replace(mA=dec(s.mA))

    def r3(s):  # A -> 0
        return s._replace(A=dec(s.A))

    def r4(s):  # A + A -> A2
        return s._replace(A=jnp.maximum(s.A - 2.0, 0.0), A2=s.A2 + 1.0)

    def r5(s):  # A2 -> A + A
        return s._replace(A2=dec(s.A2), A=s.A + 2.0)

    def r6(s):  # A2 -> 0
        return s._replace(A2=dec(s.A2))

    def r7(s):  # gB0 + A2 -> gB1
        return s._replace(gB0=dec(s.gB0), gB1=s.gB1 + 1.0, A2=dec(s.A2))

    def r8(s):  # gB1 + A2 -> gB2
        return s._replace(gB1=dec(s.gB1), gB2=s.gB2 + 1.0, A2=dec(s.A2))

    def r9(s):  # gB1 -> gB0 + A2
        return s._replace(gB1=dec(s.gB1), gB0=s.gB0 + 1.0, A2=s.A2 + 1.0)

    def r10(s):  # gB2 -> gB1 + A2
        return s._replace(gB2=dec(s.gB2), gB1=s.gB1 + 1.0, A2=s.A2 + 1.0)

    def r11(s):  # gB0 -> gB0 + mB
        return s._replace(mB=s.mB + 1.0)

    def r12(s):  # mB -> mB + B
        return s._replace(B=s.B + 1.0)

    def r13(s):  # mB -> 0
        return s._replace(mB=dec(s.mB))

    def r14(s):  # B -> 0
        return s._replace(B=dec(s.B))

    def r15(s):  # B + B -> B2
        return s._replace(B=jnp.maximum(s.B - 2.0, 0.0), B2=s.B2 + 1.0)

    def r16(s):  # B2 -> B + B
        return s._replace(B2=dec(s.B2), B=s.B + 2.0)

    def r17(s):  # B2 -> 0
        return s._replace(B2=dec(s.B2))

    def r18(s):  # gA0 + B2 -> gA1
        return s._replace(gA0=dec(s.gA0), gA1=s.gA1 + 1.0, B2=dec(s.B2))

    def r19(s):  # gA1 + B2 -> gA2
        return s._replace(gA1=dec(s.gA1), gA2=s.gA2 + 1.0, B2=dec(s.B2))

    def r20(s):  # gA1 -> gA0 + B2
        return s._replace(gA1=dec(s.gA1), gA0=s.gA0 + 1.0, B2=s.B2 + 1.0)

    def r21(s):  # gA2 -> gA1 + B2
        return s._replace(gA2=dec(s.gA2), gA1=s.gA1 + 1.0, B2=s.B2 + 1.0)

    def r22(s):  # gA0 -> gA0 + GFP
        return s._replace(GFP=s.GFP + 1.0)

    def r23(s):  # GFP -> 0
        return s._replace(GFP=dec(s.GFP))

    branches = [
        r0,
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        r7,
        r8,
        r9,
        r10,
        r11,
        r12,
        r13,
        r14,
        r15,
        r16,
        r17,
        r18,
        r19,
        r20,
        r21,
        r22,
        r23,
    ]
    return jax.lax.switch(reaction_idx, branches, state)


def step_physics(
    key: PRNGKey,
    state: PhysicsState,
    action: Array,
    params: PhysicsParams,
    config: PhysicsConfig,
    previous_action: Array,
    interval_start: Array,
) -> PhysicsState:
    """Pure physics step using the Gillespie SSA.

    Runs Gillespie simulation from current time until the end of the current
    interval (``interval_start + timestep_minutes``).

    Args:
        key: RNG key for stochastic simulation
        state: Current physical state
        action: Two light intensities [u_A, u_B] in [0, 1]
        params: Dynamic parameters
        config: Static physics constants
        previous_action: Action from previous timestep. If different from action,
            the pending reaction time is invalidated (propensities changed).
        interval_start: Start time of current interval (``t * timestep_minutes``).

    Returns:
        Next physical state after simulating until interval end
    """

    def propensities(s: PhysicsState, u: Array) -> Array:
        return compute_propensities(s, u, params)

    return simulate_interval(
        key=key,
        state=state,
        input=action,
        timestep=config.timestep_minutes,
        max_steps=config.max_gillespie_steps,
        compute_propensities_fn=propensities,
        apply_reaction_fn=apply_reaction,
        previous_input=previous_action,
        interval_start=interval_start,
    )
