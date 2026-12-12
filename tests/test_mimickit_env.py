"""MimicKit's environments behind rl_games' vec env interface (rl_games/envs/mimickit_env.py).

Needs a MimicKit checkout with its data (MIMICKIT_ROOT) and the simulator it runs on (Newton), so these run
in the MimicKit environment, not in the main one:

  MIMICKIT_ROOT=/path/to/MimicKit LD_LIBRARY_PATH=/usr/lib/wsl/lib python -m pytest tests/test_mimickit_env.py
"""

import os

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not os.environ.get('MIMICKIT_ROOT'), reason='needs MIMICKIT_ROOT (a MimicKit checkout)')
pytest.importorskip('newton')

NUM_ENVS = 16
ENV_CONFIG = {'env_config': 'data/envs/amp_steering_humanoid_env.yaml',
              'engine_config': 'data/engines/newton_engine.yaml', 'device': 'cuda:0'}


@pytest.fixture(scope='module')
def built():
    from rl_games.common import vecenv
    cwd = os.getcwd()
    env = vecenv.create_vec_env('mimickit', NUM_ENVS, **ENV_CONFIG)
    return env, cwd


@pytest.fixture
def vec(built):
    return built[0]


def _random_actions(vec, scale=1.0):
    act_dim = vec.get_env_info()['action_space'].shape[0]
    return (torch.rand(NUM_ENVS, act_dim, device=vec.device) * 2 - 1) * scale


def test_building_leaves_the_working_directory_alone(built):
    assert os.getcwd() == built[1]


def test_spaces_and_shapes(vec):
    info = vec.get_env_info()
    obs_dim, act_dim, disc_dim = (info[k].shape[0] for k in ('observation_space', 'action_space', 'disc_obs_space'))
    assert info['agents'] == 1
    assert np.all(info['action_space'].low == -1.0) and np.all(info['action_space'].high == 1.0)
    obs = vec.reset()
    assert obs.shape == (NUM_ENVS, obs_dim) and torch.isfinite(obs).all()
    demo = vec.fetch_disc_obs_demo(7)
    assert demo.shape == (7, disc_dim) and torch.isfinite(demo).all()
    assert act_dim == vec.env.get_action_space().shape[0]


def test_actions_are_scaled_to_the_joint_targets(vec):
    # MimicKit's agents send `normalised * half_range + centre` of the env's action bounds: so must we
    space = vec.env.get_action_space()
    sent = []
    original = vec.env.step
    vec.env.step = lambda action: (sent.append(action.clone()), original(action))[1]
    try:
        vec.reset()
        vec.step(torch.ones(NUM_ENVS, space.shape[0], device=vec.device))
        vec.step(torch.zeros(NUM_ENVS, space.shape[0], device=vec.device))
        vec.step(torch.full((NUM_ENVS, space.shape[0]), 3.0, device=vec.device))
    finally:
        vec.env.step = original
    high, low = (torch.as_tensor(x, device=vec.device) for x in (space.high, space.low))
    torch.testing.assert_close(sent[0][0], high)
    torch.testing.assert_close(sent[1][0], 0.5 * (high + low))
    torch.testing.assert_close(sent[2][0], 0.5 * (high + low) + 3.0 * 0.5 * (high - low))     # not clamped


def test_step_contract(vec):
    info = vec.get_env_info()
    disc_dim = info['disc_obs_space'].shape[0]
    vec.reset()
    previous = None
    for _ in range(40):
        obs, rewards, dones, infos = vec.step(_random_actions(vec, 0.3))
        disc_obs = infos['disc_obs']
        assert obs.shape == (NUM_ENVS, info['observation_space'].shape[0]) and torch.isfinite(obs).all()
        assert rewards.shape == (NUM_ENVS,) and dones.shape == (NUM_ENVS,)
        assert disc_obs.shape == (NUM_ENVS, disc_dim) and torch.isfinite(disc_obs).all()
        assert set(dones.unique().tolist()) <= {0, 1}
        assert not (infos['time_outs'].bool() & ~dones.bool()).any()
        if previous is not None:
            kept, copy = previous
            assert kept is not disc_obs and torch.equal(kept, copy)     # a step does not rewrite earlier rows
        previous = (disc_obs, disc_obs.clone())


def test_done_rows_are_reset_and_long_episodes_time_out(vec):
    vec.reset()
    fell, timed_out = 0, 0
    episode_steps = int(round(vec.env._episode_length / vec.env._engine.get_timestep()))
    for _ in range(episode_steps + 5):
        obs, rewards, dones, infos = vec.step(_random_actions(vec, 0.05))
        done = dones.bool()
        time = vec.env.get_env_time()
        assert (time[done] == 0).all()              # the returned state of a finished env is a fresh episode
        assert (time[~done] > 0).all()
        fell += int((done & ~infos['time_outs'].bool()).sum())
        timed_out += int(infos['time_outs'].sum())
        assert torch.isfinite(obs).all()
    assert fell > 0                                 # near-zero actions do not hold a humanoid up
    assert fell + timed_out >= NUM_ENVS


def test_agent_windows_start_inside_the_reference_data(vec):
    # an episode starts from a reference frame with its history filled from the clip, so right after a reset
    # the agent's windows must look like reference windows; a mismatch in units or layout would show here
    vec.reset()
    _, _, _, infos = vec.step(_random_actions(vec, 0.0))
    agent = infos['disc_obs']
    demo = vec.fetch_disc_obs_demo(4096)
    low, high = demo.min(dim=0).values, demo.max(dim=0).values
    slack = 0.2 * (high - low) + 1e-3
    inside = (agent >= low - slack) & (agent <= high + slack)
    assert inside.float().mean() > 0.97


def test_disc_obs_of_a_finished_env_is_the_window_before_its_reset(vec):
    # the reset refills the history from the reference clip: handing that out would label reference windows
    # as the agent's
    captured = []
    original = vec.env.step

    def spy(action):
        out = original(action)
        captured.append(out[3]['disc_obs'].clone())
        return out

    vec.env.step = spy
    finished = 0
    try:
        vec.reset()
        for _ in range(60):
            _, _, dones, infos = vec.step(_random_actions(vec, 0.05))
            assert torch.equal(infos['disc_obs'], captured[-1])
            finished += int(dones.sum())
    finally:
        vec.env.step = original
    assert finished > 0


def test_the_time_limit_is_reported_as_a_time_out(vec):
    dt = vec.env._engine.get_timestep()
    episode_length = vec.env._episode_length
    vec.env._episode_length = 3.5 * dt
    try:
        vec.reset()
        timed_out = torch.zeros(NUM_ENVS, dtype=torch.bool, device=vec.device)
        for _ in range(6):
            _, _, dones, infos = vec.step(_random_actions(vec, 0.0))
            assert not (infos['time_outs'].bool() & ~dones.bool()).any()
            timed_out |= infos['time_outs'].bool()
    finally:
        vec.env._episode_length = episode_length
    assert timed_out.float().mean() > 0.8               # a few may fall first; the rest reach the limit
