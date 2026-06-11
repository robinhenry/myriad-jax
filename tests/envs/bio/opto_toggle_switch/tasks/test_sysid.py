"""Tests for the opto_toggle_switch system identification task."""

import jax
import jax.numpy as jnp
import pytest

from myriad.core.spaces import Box
from myriad.envs.bio.opto_toggle_switch.tasks.sysid import (
    SysIdTaskConfig,
    SysIdTaskParams,
    get_action_space,
    get_obs_shape,
    make_env,
    reset,
    step,
)


@pytest.fixture
def config():
    return SysIdTaskConfig()


@pytest.fixture
def params():
    return SysIdTaskParams()


def test_obs_shape(config):
    assert get_obs_shape(config) == (1,)


def test_action_space_is_two_dim_box(config):
    space = get_action_space(config)
    assert isinstance(space, Box)
    assert space.shape == (2,)
    assert float(space.low.min()) == 0.0
    assert float(space.high.max()) == 1.0


def test_reset_obs_and_init_state(config, params):
    obs, state = reset(jax.random.PRNGKey(0), params, config)
    assert obs.to_array().shape == (1,)
    # B-high init: GFP starts at 0 -> normalized obs is 0.
    assert float(obs.GFP_normalized) == 0.0
    assert float(state.physics.gA2) == 1.0
    assert float(state.physics.gB0) == 1.0
    assert float(state.physics.B) == 80.0
    assert float(state.physics.B2) == 120.0
    assert state.U.shape == (2,)
    assert int(state.t) == 0


def test_step_reward_is_zero_and_obs_finite(config, params):
    obs, state = reset(jax.random.PRNGKey(0), params, config)
    action = jnp.array([1.0, 0.0], dtype=jnp.float32)
    obs2, state2, reward, done, info = step(jax.random.PRNGKey(1), state, action, params, config)
    assert float(reward) == 0.0
    assert jnp.isfinite(obs2.GFP_normalized)
    assert int(state2.t) == 1
    assert float(done) == 0.0
    assert set(info) == {"GFP", "A", "B", "U"}


def test_done_at_max_steps(params):
    config = SysIdTaskConfig(max_steps=3)
    _, state = reset(jax.random.PRNGKey(0), params, config)
    action = jnp.array([0.5, 0.5], dtype=jnp.float32)
    dones = []
    key = jax.random.PRNGKey(0)
    for _ in range(3):
        key, sub = jax.random.split(key)
        _, state, _, done, _ = step(sub, state, action, params, config)
        dones.append(float(done))
    assert dones == [0.0, 0.0, 1.0]


def test_make_env_runs(config):
    env = make_env()
    obs, state = env.reset(jax.random.PRNGKey(0), env.params, env.config)
    action = jnp.array([1.0, 0.0], dtype=jnp.float32)
    obs2, state2, reward, done, info = env.step(jax.random.PRNGKey(1), state, action, env.params, env.config)
    assert obs2.to_array().shape == (1,)
    assert float(reward) == 0.0


def test_make_env_domain_randomization_sample_fn():
    env = make_env(k_tx_scale=0.3, k_on_scale=0.2)
    assert env.sample_params_fn is not None
    p1 = env.sample_params_fn(jax.random.PRNGKey(0))
    p2 = env.sample_params_fn(jax.random.PRNGKey(1))
    assert float(p1.physics.k_tx) != float(p2.physics.k_tx)


def test_make_env_a_high_init():
    env = make_env(init_state="A_high")
    _, state = env.reset(jax.random.PRNGKey(0), env.params, env.config)
    assert float(state.physics.gA0) == 1.0
    assert float(state.physics.A) == 80.0


def test_step_vmap_population(config):
    batch = 4
    base_params = SysIdTaskParams()
    keys = jax.random.split(jax.random.PRNGKey(0), batch)

    def reset_one(k):
        return reset(k, base_params, config)

    obs, states = jax.vmap(reset_one)(keys)
    actions = jnp.stack([jnp.array([a, 1.0 - a]) for a in jnp.linspace(0.0, 1.0, batch)]).astype(jnp.float32)

    def step_one(k, s, a):
        return step(k, s, a, base_params, config)

    step_keys = jax.random.split(jax.random.PRNGKey(1), batch)
    obs2, states2, rewards, dones, info = jax.vmap(step_one)(step_keys, states, actions)
    assert obs2.GFP_normalized.shape == (batch,)
    assert jnp.all(rewards == 0.0)


@pytest.mark.slow
def test_reporter_tracks_active_state(params):
    """The GFP reporter reads gene-A activity.

    From the A-high state (promoter A free) with u_A on, GFP climbs to its
    activated level. From the B-high state (promoter A repressed) GFP stays near
    0 — the toggle holds its memory and the latent state is what GFP reports.
    """
    cfg_a = SysIdTaskConfig(init_state="A_high")
    cfg_b = SysIdTaskConfig(init_state="B_high")

    def final_gfp(config, action, seed):
        key = jax.random.PRNGKey(seed)
        _, state = reset(key, params, config)
        gfp = 0.0
        for _ in range(80):
            key, sub = jax.random.split(key)
            _, state, _, _, info = step(sub, state, jnp.array(action, dtype=jnp.float32), params, config)
            gfp = float(info["GFP"])
        return gfp

    gfp_active = final_gfp(cfg_a, [1.0, 0.0], 0)
    gfp_latent = final_gfp(cfg_b, [0.0, 1.0], 1)
    assert gfp_active > 20.0, f"expected GFP to report the active A-high state, got {gfp_active}"
    assert gfp_latent < gfp_active
