"""Tests for the opto_toggle_switch log-normal parameter prior."""

import jax
import jax.numpy as jnp

from myriad.envs.bio.opto_toggle_switch.physics import PhysicsParams, PhysicsParamsPrior

_LOGNORMAL_PARAMS = ("k_tx", "k_tl", "k_tx_gfp", "d_m", "d_p", "d_gfp", "k_dim", "k_undim", "k_on", "k_off")


def test_default_prior_is_deterministic_at_param_defaults():
    """All scales 0 -> point mass at the PhysicsParams defaults (lognormal(loc, 0) = exp(loc))."""
    sampled = PhysicsParamsPrior().sample(jax.random.PRNGKey(0))
    defaults = PhysicsParams()
    for name in _LOGNORMAL_PARAMS:
        assert jnp.allclose(getattr(sampled, name), getattr(defaults, name)), name
    assert float(sampled.d_dim) == float(defaults.d_dim)


def test_default_prior_independent_of_seed():
    s0 = PhysicsParamsPrior().sample(jax.random.PRNGKey(0))
    s1 = PhysicsParamsPrior().sample(jax.random.PRNGKey(99))
    for name in _LOGNORMAL_PARAMS:
        assert float(getattr(s0, name)) == float(getattr(s1, name)), name


def test_nonzero_scale_produces_variation():
    prior = PhysicsParamsPrior(k_tx_scale=0.5, k_on_scale=0.5)
    s1 = prior.sample(jax.random.PRNGKey(0))
    s2 = prior.sample(jax.random.PRNGKey(1))
    assert float(s1.k_tx) != float(s2.k_tx)
    assert float(s1.k_on) != float(s2.k_on)
    # A zero-scale parameter stays fixed across seeds.
    assert float(s1.k_off) == float(s2.k_off)


def test_samples_are_positive():
    prior = PhysicsParamsPrior(k_tx_scale=0.8, k_tl_scale=0.8, k_on_scale=0.8, k_off_scale=0.8)
    for seed in range(20):
        s = prior.sample(jax.random.PRNGKey(seed))
        for name in ("k_tx", "k_tl", "k_on", "k_off"):
            assert float(getattr(s, name)) > 0.0
