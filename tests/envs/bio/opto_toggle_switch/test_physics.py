"""Tests for opto_toggle_switch physics dynamics.

Covers propensities, reaction application, promoter conservation, the leak floor,
Gillespie stability, and JIT/vmap compatibility.
"""

import jax
import jax.numpy as jnp
import pytest

from myriad.envs.bio.opto_toggle_switch.physics import (
    NUM_REACTIONS,
    PhysicsConfig,
    PhysicsParams,
    PhysicsState,
    apply_reaction,
    compute_propensities,
    initial_physics,
    step_physics,
)


@pytest.fixture
def config():
    return PhysicsConfig()


@pytest.fixture
def params():
    return PhysicsParams()


def _mixed_state() -> PhysicsState:
    """A state with every species non-zero so all reactions have positive rate."""
    return PhysicsState.create(
        time=jnp.array(0.0),
        gA0=jnp.array(1.0),
        gA1=jnp.array(1.0),
        gA2=jnp.array(1.0),
        mA=jnp.array(4.0),
        A=jnp.array(20.0),
        A2=jnp.array(15.0),
        gB0=jnp.array(1.0),
        gB1=jnp.array(1.0),
        gB2=jnp.array(1.0),
        mB=jnp.array(4.0),
        B=jnp.array(20.0),
        B2=jnp.array(15.0),
        GFP=jnp.array(10.0),
    )


def test_physics_config_defaults(config: PhysicsConfig):
    assert config.timestep_minutes > 0
    assert config.max_gillespie_steps > 0


def test_physics_params_defaults(params: PhysicsParams):
    for name in ("k_tx", "k_tl", "k_tx_gfp", "d_m", "d_p", "d_gfp", "k_dim", "k_undim", "k_on", "k_off", "leak"):
        assert float(getattr(params, name)) > 0, name
    assert float(params.d_dim) == 0.0
    assert 0.0 < float(params.leak) < 1.0


def test_propensities_shape_and_non_negative(params: PhysicsParams):
    state = _mixed_state()
    for u_A in (0.0, 0.5, 1.0):
        for u_B in (0.0, 0.5, 1.0):
            action = jnp.array([u_A, u_B], dtype=jnp.float32)
            p = compute_propensities(state, action, params)
            assert p.shape == (NUM_REACTIONS,)
            assert jnp.all(p >= 0), f"negative propensity at u=({u_A},{u_B}): {p}"


def test_leak_floor_keeps_transcription_positive(params: PhysicsParams):
    """At u=0 the free promoter still transcribes at rate k_tx * leak (> 0)."""
    state = _mixed_state()
    p = compute_propensities(state, jnp.array([0.0, 0.0], dtype=jnp.float32), params)
    # reaction 0 (gA0 -> mA) and 11 (gB0 -> mB)
    assert float(p[0]) == pytest.approx(float(params.k_tx * params.leak * state.gA0))
    assert float(p[0]) > 0.0
    assert float(p[11]) > 0.0
    # reaction 22 (GFP transcription) also leak-floored
    assert float(p[22]) == pytest.approx(float(params.k_tx_gfp * params.leak * state.gA0))


def test_light_increases_transcription(params: PhysicsParams):
    state = _mixed_state()
    p_dark = compute_propensities(state, jnp.array([0.0, 0.0], dtype=jnp.float32), params)
    p_lit = compute_propensities(state, jnp.array([1.0, 1.0], dtype=jnp.float32), params)
    assert p_lit[0] > p_dark[0]  # gene A transcription
    assert p_lit[11] > p_dark[11]  # gene B transcription
    assert p_lit[22] > p_dark[22]  # GFP transcription


def test_dimerization_propensity_combinatorial(params: PhysicsParams):
    """r_dim = k_dim * A * (A-1) / 2."""
    state = _mixed_state()._replace(A=jnp.array(10.0))
    p = compute_propensities(state, jnp.array([0.5, 0.5], dtype=jnp.float32), params)
    assert float(p[4]) == pytest.approx(float(params.k_dim) * 10.0 * 9.0 / 2.0)


# For each reaction, the single-copy promoter occupancy its reactants require.
# Reactions absent from these maps don't touch promoters, so any valid occupancy works.
_GENE_A_OCCUPANCY = {18: "gA0", 19: "gA1", 20: "gA1", 21: "gA2"}
_GENE_B_OCCUPANCY = {7: "gB0", 8: "gB1", 9: "gB1", 10: "gB2"}


def test_promoter_conservation_each_reaction():
    """Every reaction preserves gA0+gA1+gA2 == 1 and gB0+gB1+gB2 == 1.

    Each reaction is applied from a state where its promoter reactant is actually
    present (occupancy = 1) — applying a binding reaction with the reactant absent
    is non-physical (zero propensity in the SSA) and the count floor would mask it.
    """
    for idx in range(NUM_REACTIONS):
        # Start each gene from a valid single-copy occupancy, overriding to the
        # state this reaction consumes from. Dimers present so binding can fire.
        gA_occ = _GENE_A_OCCUPANCY.get(idx, "gA0")
        gB_occ = _GENE_B_OCCUPANCY.get(idx, "gB0")
        promoters = {k: jnp.array(0.0) for k in ("gA0", "gA1", "gA2", "gB0", "gB1", "gB2")}
        promoters[gA_occ] = jnp.array(1.0)
        promoters[gB_occ] = jnp.array(1.0)
        state = _mixed_state()._replace(A2=jnp.array(5.0), B2=jnp.array(5.0), **promoters)

        out = apply_reaction(state, jnp.array(idx))
        gA = float(out.gA0 + out.gA1 + out.gA2)
        gB = float(out.gB0 + out.gB1 + out.gB2)
        assert gA == pytest.approx(1.0), f"gene-A promoter not conserved by reaction {idx}: {gA}"
        assert gB == pytest.approx(1.0), f"gene-B promoter not conserved by reaction {idx}: {gB}"


def test_binding_moves_promoter_and_dimer_together():
    """Reaction 7 (gB0 + A2 -> gB1): consumes a free B promoter and an A2 dimer."""
    state = _mixed_state()._replace(gB0=jnp.array(1.0), gB1=jnp.array(0.0), A2=jnp.array(5.0))
    out = apply_reaction(state, jnp.array(7))
    assert float(out.gB0) == 0.0
    assert float(out.gB1) == 1.0
    assert float(out.A2) == 4.0


def test_unbinding_releases_dimer():
    """Reaction 21 (gA2 -> gA1 + B2): doubly-bound A promoter releases a B2 dimer."""
    state = _mixed_state()._replace(gA2=jnp.array(1.0), gA1=jnp.array(0.0), B2=jnp.array(5.0))
    out = apply_reaction(state, jnp.array(21))
    assert float(out.gA2) == 0.0
    assert float(out.gA1) == 1.0
    assert float(out.B2) == 6.0


def test_dimerization_reaction_effects():
    state = _mixed_state()._replace(A=jnp.array(10.0), A2=jnp.array(3.0))
    out = apply_reaction(state, jnp.array(4))  # A + A -> A2
    assert float(out.A) == 8.0
    assert float(out.A2) == 4.0


def test_decrements_floor_at_zero():
    state = _mixed_state()._replace(mA=jnp.array(0.0), GFP=jnp.array(0.0))
    assert float(apply_reaction(state, jnp.array(2)).mA) >= 0.0  # mA decay
    assert float(apply_reaction(state, jnp.array(23)).GFP) >= 0.0  # GFP decay


def test_initial_physics_b_high():
    s = initial_physics("B_high")
    assert float(s.gA2) == 1.0 and float(s.gA0) == 0.0 and float(s.gA1) == 0.0
    assert float(s.gB0) == 1.0 and float(s.gB1) == 0.0 and float(s.gB2) == 0.0
    assert float(s.B) == 80.0 and float(s.B2) == 120.0 and float(s.mB) == 5.0
    assert float(s.A) == 0.0 and float(s.A2) == 0.0 and float(s.GFP) == 0.0


def test_initial_physics_a_high_is_swap():
    s = initial_physics("A_high")
    assert float(s.gA0) == 1.0 and float(s.gB2) == 1.0
    assert float(s.A) == 80.0 and float(s.A2) == 120.0 and float(s.mA) == 5.0
    assert float(s.B) == 0.0 and float(s.B2) == 0.0


def test_initial_physics_rejects_unknown():
    with pytest.raises(ValueError):
        initial_physics("nonsense")


def test_step_physics_advances_time(params: PhysicsParams, config: PhysicsConfig):
    key = jax.random.PRNGKey(0)
    state = initial_physics("B_high")
    action = jnp.array([0.0, 1.0], dtype=jnp.float32)
    prev = jnp.zeros(2, dtype=jnp.float32)
    out = step_physics(key, state, action, params, config, prev, jnp.array(0.0))
    assert float(out.time) == pytest.approx(config.timestep_minutes)


def test_step_physics_conserves_promoters(params: PhysicsParams, config: PhysicsConfig):
    key = jax.random.PRNGKey(1)
    state = initial_physics("B_high")
    action = jnp.array([1.0, 0.0], dtype=jnp.float32)
    for t in range(20):
        key, sub = jax.random.split(key)
        state = step_physics(sub, state, action, params, config, action, jnp.array(t * config.timestep_minutes))
        gA = float(state.gA0 + state.gA1 + state.gA2)
        gB = float(state.gB0 + state.gB1 + state.gB2)
        assert gA == pytest.approx(1.0), f"gene-A promoter drift at t={t}: {gA}"
        assert gB == pytest.approx(1.0), f"gene-B promoter drift at t={t}: {gB}"


def test_step_physics_finite_and_non_negative(params: PhysicsParams, config: PhysicsConfig):
    key = jax.random.PRNGKey(2)
    state = initial_physics("B_high")
    prev = jnp.zeros(2, dtype=jnp.float32)
    for t in range(30):
        key, k_a, k_s = jax.random.split(key, 3)
        action = jax.random.uniform(k_a, (2,), minval=0.0, maxval=1.0, dtype=jnp.float32)
        state = step_physics(k_s, state, action, params, config, prev, jnp.array(t * config.timestep_minutes))
        prev = action
        for f in ("mA", "A", "A2", "mB", "B", "B2", "GFP"):
            v = float(getattr(state, f))
            assert v >= 0.0 and jnp.isfinite(v), f"{f} bad at t={t}: {v}"


def test_step_physics_light_on_grows_gfp(params: PhysicsParams, config: PhysicsConfig):
    """From A-high (promoter A free), light u_A drives the GFP reporter up from 0.

    The reporter only transcribes from the free promoter gA0, so this is the
    positive control for the GFP machinery: from the B-high state promoter A is
    repressed and GFP cannot rise (the toggle holds its memory), so we start from
    the A-high state where gA0 = 1.
    """
    key = jax.random.PRNGKey(3)
    state = initial_physics("A_high")
    action = jnp.array([1.0, 0.0], dtype=jnp.float32)
    for t in range(20):
        key, sub = jax.random.split(key)
        state = step_physics(sub, state, action, params, config, action, jnp.array(t * config.timestep_minutes))
    assert float(state.GFP) > 0.0


def test_step_physics_jit(params: PhysicsParams, config: PhysicsConfig):
    key = jax.random.PRNGKey(0)
    state = initial_physics("B_high")
    action = jnp.array([0.7, 0.2], dtype=jnp.float32)
    jitted = jax.jit(step_physics, static_argnames=["config"])
    out = jitted(key, state, action, params, config, action, jnp.array(0.0))
    assert jnp.isfinite(out.GFP)


def test_step_physics_vmap(params: PhysicsParams, config: PhysicsConfig):
    batch = 4
    base = initial_physics("B_high")
    states = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (batch,) + x.shape), base)
    keys = jax.random.split(jax.random.PRNGKey(0), batch)
    actions = jnp.stack([jnp.array([a, 1.0 - a]) for a in jnp.linspace(0.0, 1.0, batch)]).astype(jnp.float32)
    prev = jnp.zeros((batch, 2), dtype=jnp.float32)
    starts = jnp.zeros(batch)
    vmap_step = jax.vmap(step_physics, in_axes=(0, 0, 0, None, None, 0, 0))
    out = vmap_step(keys, states, actions, params, config, prev, starts)
    assert out.GFP.shape == (batch,)
    assert jnp.all(jnp.isfinite(out.GFP))


def test_state_to_array_roundtrip():
    state = _mixed_state()._replace(time=jnp.array(7.0))
    arr = state.to_array()
    assert arr.shape == (14,)
    restored = PhysicsState.from_array(arr)
    for f in ("time", "gA0", "gA1", "gA2", "mA", "A", "A2", "gB0", "gB1", "gB2", "mB", "B", "B2", "GFP"):
        assert float(getattr(restored, f)) == float(getattr(state, f)), f
