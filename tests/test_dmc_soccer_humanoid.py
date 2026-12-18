"""CMU humanoids in the soccer sim, on the CPU physics backend."""

import os

import pytest
import torch

pytest.importorskip('h5py')
pytest.importorskip('dm_control')

from rl_games.envs import dmc_soccer_motion as motion_module                                    # noqa: E402
from rl_games.envs.dmc_soccer_humanoid_sim import (ACTION_DIM, CONTROL_TIMESTEP, HumanoidSoccerSim,              # noqa: E402
                                                   build_humanoid_models, obs_layout)

pytestmark = pytest.mark.skipif(not os.path.exists(motion_module.default_path()), reason='needs the CMU 2019 mocap file')

MOTION = {'subjects': ('009',)}


@pytest.fixture(scope='module')
def sim():
    return HumanoidSoccerSim(2, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3)


def _zero(sim):
    return torch.zeros(sim.num_matches, sim.players, ACTION_DIM, dtype=sim.dtype)


def test_model_and_sizes(sim):
    assert CONTROL_TIMESTEP == 0.03 and ACTION_DIM == 56
    assert sim.mj_model.nu == 112 and sim.players == 2
    obs = sim.reset()
    layout = obs_layout(1)
    for key, width in layout:
        assert obs[key].shape == (2, 2, width), key
    assert sum(width for _, width in layout) == 265
    assert all(torch.isfinite(obs[key]).all() for key, _ in layout)


def test_reference_frame_in_the_sim_reproduces_the_library_frame(sim):
    sim.reset()
    assert torch.allclose(sim.amp_frame(), sim.motion.frames[sim.spawn_frame], atol=1e-6)
    heading = motion_module.heading_of(sim.qpos[:, sim.layout.q_slice[:, 3:7]])
    assert heading.std() > 0.3                                 # placed facing different ways


def test_fall_is_seen_and_only_that_player_is_replaced(sim):
    sim.reset()
    lay = sim.layout
    sim.qpos[0, lay.q_slice[1, 2]] = 0.3                       # match 0, player 1: the root 30 cm above the ground
    sim.step(_zero(sim))
    assert sim.fallen.tolist() == [[False, True], [False, False]]
    before = sim.qpos.clone()
    sim.respawn(sim.fallen)
    assert torch.equal(sim.qpos[1], before[1])
    assert torch.equal(sim.qpos[0, lay.q_slice[0]], before[0, lay.q_slice[0]])
    assert torch.equal(sim.qpos[0, lay.ball_q:lay.ball_q + 7], before[0, lay.ball_q:lay.ball_q + 7])
    assert sim.root_position()[0, 1, 2] > 0.7 and sim.head_height()[0, 1] > 1.1
    assert sim.player_steps.tolist() == [[1, 0], [1, 1]]
    assert torch.allclose(sim.amp_frame()[0, 1], sim.motion.frames[sim.spawn_frame[0, 1]], atol=1e-6)


def test_time_limit_is_per_player(sim):
    sim.reset()
    limit, sim.max_steps = sim.max_steps, 3
    try:
        for _ in range(2):
            sim.step(_zero(sim))
        assert not sim.timed_out.any()
        sim.respawn(torch.tensor([[True, False], [False, False]]))
        sim.step(_zero(sim))
        assert sim.timed_out.tolist() == [[False, True], [True, True]] and not sim.fallen.any()
    finally:
        sim.max_steps = limit


def test_goal_replaces_the_ball_and_names_the_side(sim):
    sim.reset()
    lay = sim.layout
    box = torch.as_tensor(sim.mj_model.site_pos[lay.goal_sites[1].numpy()], dtype=sim.dtype)       # the away goal
    sim.qpos[0, lay.ball_q:lay.ball_q + 3] = box.mean(dim=0)
    sim.qvel[0, lay.ball_d:lay.ball_d + 6] = 0.0
    sim.step(_zero(sim))
    assert sim.scored.tolist() == [[False, True], [False, False]]
    players = sim.qpos[:, lay.q_slice].clone()
    other_ball = sim.qpos[1, lay.ball_q:lay.ball_q + 7].clone()
    sim.respawn(torch.zeros(2, 2, dtype=torch.bool))
    ball = sim.ball_position()[0]
    field = sim.bank_field[sim.pitch[0]]
    assert (ball[:2].abs() < field[:2]).all() and sim.qvel[0, lay.ball_d:lay.ball_d + 6].abs().max() == 0
    assert abs(float(ball[2]) - lay.ball_radius - 0.02) < 1e-9            # just above the grass
    assert torch.equal(sim.qpos[:, lay.q_slice], players)
    assert torch.equal(sim.qpos[1, lay.ball_q:lay.ball_q + 7], other_ball)


def test_actions_reach_the_actuators(sim):
    sim.reset()
    actions = torch.rand(2, 2, ACTION_DIM, dtype=sim.dtype, generator=torch.Generator().manual_seed(0)) * 2 - 1
    sim.step(actions)
    assert torch.equal(sim.ctrl, actions.reshape(2, 112))
    assert torch.equal(sim.observe()['prev_action'], actions)


def test_outside_observations_share_the_sensor_frame(sim):
    # the model's soccer sensors measure in the root body's inertial frame; the landmarks are put in the same
    import mujoco
    import numpy as np
    obs = sim.reset()
    lay, model = sim.layout, sim.mj_model
    for m in range(2):
        data = sim.physics.datas[m]
        ball_body = model.geom_bodyid[lay.ball_geom]
        for p in range(2):
            body = int(lay.root_body[p])
            origin, frame = data.xipos[body], data.ximat[body].reshape(3, 3)
            assert np.allclose(obs['ball_ego_position'][m, p].numpy(), (data.xipos[ball_body] - origin) @ frame, atol=1e-9)
            goal = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'away_goal/mid' if p == 0 else 'home_goal/mid')
            assert np.allclose(obs['opponent_goal_mid'][m, p].numpy(), (model.site_pos[goal] - origin) @ frame, atol=1e-9)
            other = int(lay.root_body[1 - p])
            assert np.allclose(obs['opponent_0_ego_position'][m, p].numpy(), (data.xipos[other] - origin) @ frame, atol=1e-9)


def test_own_appendages_are_in_the_root_frame(sim):
    obs = sim.reset()
    lay = sim.layout
    root, frame = sim.xpos[:, lay.root_body], sim.xmat[:, lay.root_body]
    appendage = torch.einsum('mpki,mpij->mpkj', sim.xpos[:, lay.appendage_body] - root[:, :, None], frame)
    assert torch.allclose(obs['appendages_pos'], appendage.reshape(2, 2, 15), atol=1e-9)
    assert torch.allclose(obs['appendages_pos'], sim.motion.appendages[sim.spawn_frame], atol=1e-6)
    assert torch.allclose(obs['body_height'][..., 0], sim.motion.root_pos[sim.spawn_frame][..., 2], atol=1e-9)


def test_the_pitch_walls_keep_a_player_in(sim):
    # dm_control's pitch has four wall planes 1.2 m beyond the field lines that the walkers collide with
    sim.reset()
    lay = sim.layout
    edge = sim.pitch_sizes[sim.pitch[1], 0]
    sim.qpos[1, lay.q_slice[0, 0]] = edge + 0.5
    for _ in range(5):
        sim.step(_zero(sim))
    assert sim.root_position()[1, 0, 0] < edge + 0.1


def test_non_finite_match_is_replaced_and_counted(sim):
    sim.reset()
    lay = sim.layout
    count = sim.diverged
    untouched = sim.spawn_frame[0].clone()
    sim.qpos[1, lay.q_slice[0, 20]] = float('nan')
    sim.step(_zero(sim))
    assert sim.broken.tolist() == [False, True] and sim.diverged == count + 1
    assert torch.isfinite(sim.qpos).all() and torch.isfinite(sim.qvel).all()
    assert torch.allclose(sim.amp_frame()[1], sim.motion.frames[sim.spawn_frame[1]], atol=1e-6)
    assert torch.equal(sim.spawn_frame[0], untouched)
    assert all(torch.isfinite(v).all() for v in sim.observe().values())


# --- the vecenv ------------------------------------------------------------------------------------------------

from rl_games.envs.dmc_soccer_humanoid import HumanoidSoccer            # noqa: E402

FRAME = 140
HEIGHT_AT = 112                    # body_height in the policy input: after joints_pos and joints_vel


def _ball_beside(sim, match, player, offset):
    lay = sim.layout
    sim.qpos[match, lay.ball_q:lay.ball_q + 2] = sim.qpos[match, lay.q_slice[player, :2]] + torch.tensor([offset, 0.0], dtype=sim.dtype)
    sim.qvel[match, lay.ball_d:lay.ball_d + 6] = 0.0
    sim.physics.refresh()


def test_a_reached_ball_is_put_far_from_the_players():
    sim = HumanoidSoccerSim(2, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3, ball_reach_radius=1.0)
    lay = sim.layout
    _ball_beside(sim, 0, 1, 0.7)                     # within reach of the away player of match 0
    _ball_beside(sim, 1, 0, 1.6)                     # out of reach in match 1
    sim.step(_zero(sim))
    assert sim.reached.tolist() == [True, False]
    players = sim.qpos[:, lay.q_slice].clone()
    other_ball = sim.qpos[1, lay.ball_q:lay.ball_q + 7].clone()
    sim.respawn(torch.zeros(2, 2, dtype=torch.bool))
    roots = sim.root_position()[0, :, :2]
    ball = sim.ball_position()[0]
    assert ((ball[:2] - roots).norm(dim=-1) >= 4.0).all()        # a new run for both
    assert (ball[:2].abs() < sim.bank_field[sim.pitch[0], :2]).all() and abs(float(ball[2]) - lay.ball_radius - 0.02) < 1e-9
    assert torch.equal(sim.qpos[:, lay.q_slice], players) and torch.equal(sim.qpos[1, lay.ball_q:lay.ball_q + 7], other_ball)
    sim.step(_zero(sim))
    assert sim.reached.tolist() == [False, False]


def test_without_a_reach_radius_the_ball_stays(sim):
    sim.reset()
    _ball_beside(sim, 0, 0, 0.7)
    sim.step(_zero(sim))
    assert sim.reached.tolist() == [False, False]
    before = sim.ball_position()[0].clone()
    sim.respawn(torch.zeros(2, 2, dtype=torch.bool))
    assert torch.equal(sim.ball_position()[0], before)


@pytest.fixture(scope='module')
def env():
    return HumanoidSoccer('humanoid', 4, physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu')


def _still(env):
    return torch.zeros(env.num_actors, ACTION_DIM)


def test_env_info_and_shapes(env):
    info = env.get_env_info()
    assert info['observation_space'].shape == (265,) and info['action_space'].shape == (56,)
    assert info['disc_obs_space'].shape == (1400,) and info['autoreset_mode'] == 'same_step'
    assert info['agents'] == 1 and info['value_size'] == 1 and env.get_number_of_agents() == 1
    obs = env.reset()
    assert obs.shape == (4, 265) and obs.dtype == torch.float32
    obs, reward, dones, infos = env.step(_still(env))
    assert obs.shape == (4, 265) and reward.shape == (4,) and dones.shape == (4,)
    assert infos['disc_obs'].shape == (4, 1400) and infos['disc_obs'].dtype == torch.float32
    assert infos['time_outs'].shape == (4,) and torch.isfinite(infos['disc_obs']).all()


def test_disc_obs_ends_before_the_reset_and_obs_after_then_history_is_the_reference(env):
    env.reset()
    sim, lib = env.sim, env.motion
    old = sim.spawn_frame[0, 1].clone()
    sim.qpos[0, sim.layout.q_slice[1, 2]] = 0.3                # match 0, player 1 is row 1
    obs, _, dones, infos = env.step(_still(env))
    assert dones.tolist() == [0, 1, 0, 0] and infos['time_outs'].tolist() == [0, 0, 0, 0]
    window = infos['disc_obs'][1].reshape(10, FRAME)
    assert window[-1, 0] < 0.55                                # the state that fell...
    assert torch.allclose(window[:-1], lib.windows(old[None], 10).reshape(10, FRAME)[1:].float(), atol=1e-6)
    assert obs[1, HEIGHT_AT] > 0.7                             # ...and the observation of the player put back
    new = sim.spawn_frame[0, 1].clone()
    _, _, dones, infos = env.step(_still(env))
    assert dones[1] == 0
    window = infos['disc_obs'][1].reshape(10, FRAME)
    assert torch.allclose(window[:-1], lib.windows(new[None], 10).reshape(10, FRAME)[1:].float(), atol=1e-6)
    assert torch.allclose(window[-1], sim.amp_frame()[0, 1].float(), atol=1e-6)


def test_time_limit_is_a_time_out(env):
    env.reset()
    limit, env.sim.max_steps = env.sim.max_steps, 2
    try:
        _, _, dones, infos = env.step(_still(env))
        assert dones.sum() == 0
        _, _, dones, infos = env.step(_still(env))
        assert dones.tolist() == [1, 1, 1, 1] and infos['time_outs'].tolist() == [1, 1, 1, 1]
        assert env.sim.player_steps.sum() == 0
    finally:
        env.sim.max_steps = limit


def test_reward_is_capped_speed_to_the_ball(env):
    env.reset()
    sim = env.sim
    to_ball = sim.ball_position()[0, :2] - sim.root_position()[0, 0, :2]
    unit = to_ball / to_ball.norm()
    velocity = sim.layout.d_slice[0, :2]
    for speed, expected in ((2.0, 0.5), (6.0, 1.0), (-3.0, 0.0)):
        sim.qvel[0, velocity] = speed * unit
        assert abs(float(env.task_reward()[0, 0]) - expected) < 1e-6


def test_fetch_disc_obs_demo(env):
    demo = env.fetch_disc_obs_demo(64)
    assert demo.shape == (64, 1400) and demo.dtype == torch.float32 and torch.isfinite(demo).all()
    heights = demo.reshape(64, 10, FRAME)[..., 0]
    assert (heights > 0.7).all() and (heights < 1.1).all()


def test_a_broken_match_sends_finite_rows_and_a_time_out(env):
    env.reset()
    sim = env.sim
    sim.qpos[1, sim.layout.q_slice[0, 20]] = float('nan')
    obs, reward, dones, infos = env.step(_still(env))
    assert dones.tolist() == [0, 0, 1, 1] and infos['time_outs'].tolist() == [0, 0, 1, 1]
    assert torch.isfinite(obs).all() and torch.isfinite(infos['disc_obs']).all() and reward[2:].abs().sum() == 0


def test_stats_count_falls_and_steps(env):
    env.reset()
    env.pop_stats()
    env.sim.qpos[0, env.sim.layout.q_slice[1, 2]] = 0.3
    env.step(_still(env))
    env.step(_still(env))
    stats = env.pop_stats()
    assert stats['agent_steps'] == 8 and stats['falls'] == 1
    assert 0 <= stats['far_fraction'] <= 1
    assert env.pop_stats()['agent_steps'] == 0


def test_stats_count_the_balls_reached():
    env = HumanoidSoccer('humanoid', 4, physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu', ball_reach_radius=1.0)
    env.reset()
    env.pop_stats()
    _ball_beside(env.sim, 1, 0, 0.5)
    env.step(_still(env))
    env.step(_still(env))
    stats = env.pop_stats()
    assert stats['balls_reached'] == 1 and abs(stats['balls_reached_per_minute'] - 1 / (8 * CONTROL_TIMESTEP / 60)) < 1e-9


def test_unknown_setting_raises():
    with pytest.raises(ValueError, match='ball_radius'):
        HumanoidSoccer('humanoid', 4, physics='mujoco', pitch_grid=1, motion=MOTION, ball_radius=1.0)
    with pytest.raises(ValueError, match='divisible'):
        HumanoidSoccer('humanoid', 3, physics='mujoco', pitch_grid=1, motion=MOTION)


def test_amp_agent_trains_two_epochs(tmp_path):
    from rl_games.torch_runner import Runner
    params = {
        'seed': 3,
        'algo': {'name': 'amp_continuous'},
        'model': {'name': 'continuous_a2c_logstd'},
        'network': {'name': 'actor_critic', 'separate': True,
                    'space': {'continuous': {'mu_activation': 'None', 'sigma_activation': 'None',
                                             'mu_init': {'name': 'default'},
                                             'sigma_init': {'name': 'const_initializer', 'val': -2.996}, 'fixed_sigma': True}},
                    'mlp': {'units': [64, 64], 'activation': 'relu', 'initializer': {'name': 'default'}}},
        'config': {'name': 'humanoid_smoke', 'env_name': 'dmc_soccer_warp', 'device': 'cpu', 'device_name': 'cpu',
                   'env_config': {'walker_type': 'humanoid', 'physics': 'mujoco', 'pitch_grid': 1, 'motion': MOTION,
                                  'device': 'cpu'},
                   'num_actors': 4, 'horizon_length': 8, 'minibatch_size': 32, 'mini_epochs': 1, 'max_epochs': 2,
                   'reward_shaper': {'scale_value': 1.0}, 'normalize_input': True, 'normalize_value': True,
                   'normalize_advantage': True, 'value_bootstrap': True, 'gamma': 0.99, 'tau': 0.95, 'e_clip': 0.2,
                   'learning_rate': 5e-5, 'lr_schedule': None, 'entropy_coef': 0.0, 'critic_coef': 5, 'clip_value': False,
                   'truncate_grads': False, 'grad_norm': 1.0, 'bounds_loss_coef': 10, 'clip_actions': False, 'ppo': True,
                   'train_dir': str(tmp_path), 'print_stats': False,
                   'amp': {'disc_units': [64, 32], 'disc_minibatch_size': 32, 'disc_buffer_size': 256, 'freeze_sigma': True}}}
    runner = Runner()
    runner.load({'params': params})
    agent = runner.algo_factory.create(runner.algo_name, base_name='humanoid_smoke', params=runner.params)
    assert type(agent.vec_env).__name__ == 'HumanoidSoccer'
    agent.init_tensors()
    agent.obs = agent.env_reset()
    for _ in range(2):
        agent.train_epoch()
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in agent.disc_stats.values())
    assert agent.mb_disc_obs.shape == (8, 4, 1400)
    agent.writer.close()


# --- the tools -------------------------------------------------------------------------------------------------

def test_measure_counts_falls_and_speed(env):
    from rl_games.envs.dmc_soccer_humanoid_tools import measure
    limit, env.sim.max_steps = env.sim.max_steps, 100
    try:
        result = measure(env, lambda obs, deterministic: torch.zeros(obs.shape[0], ACTION_DIM), seconds=3.0)
    finally:
        env.sim.max_steps = limit
    assert result['agent_steps'] == 4 * 100
    assert result['falls'] >= 4 and result['seconds_between_falls'] < 2.0       # limp humanoids drop within a second
    assert result['speed_to_ball_far'] < 2.5 and 0 <= result['far_fraction'] <= 1
    assert 'style_reward' not in result                                         # no discriminator was given
    judged = measure(env, lambda obs, deterministic: torch.zeros(obs.shape[0], ACTION_DIM), seconds=0.3,
                     judge=lambda rows: rows[:, 0] * 0 + 0.25)
    assert abs(judged['style_reward'] - 0.25) < 1e-6


# --- action centre ---------------------------------------------------------------------------------------------

def test_pose_to_ctrl_inverts_the_servo_targets(sim):
    model, lib = sim.mj_model, sim.motion
    joints = lib.joints[37]
    ctrl = sim.pose_to_ctrl(joints)
    first_hinge = int(model.actuator_trnid[:56, 0].min())
    for a in range(56):
        joint = int(model.actuator_trnid[a, 0])
        low, high = model.jnt_range[joint]
        # dm_control's position servo: force = kp * (mid + half * ctrl - q), written as gain * ctrl + bias0 + bias1 * q
        kp = -model.actuator_biasprm[a, 1]
        target = (model.actuator_gainprm[a, 0] * float(ctrl[a]) + model.actuator_biasprm[a, 0]) / kp
        assert abs(target - float(joints[joint - first_hinge])) < 1e-6
        assert abs(float(ctrl[a]) - (float(joints[joint - first_hinge]) - 0.5 * (low + high)) / (0.5 * (high - low))) < 1e-6


def test_action_centre_is_the_mean_reference_pose():
    centred = HumanoidSoccer('humanoid', 2, physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu',
                             action_center='mean_pose')
    centre = centred.sim.pose_to_ctrl(centred.motion.joints.mean(dim=0))
    assert centre.abs().max() <= 1.0 and centre.abs().mean() > 0.1
    centred.step(torch.zeros(2, ACTION_DIM))
    assert torch.allclose(centred.sim.ctrl.reshape(2, 56), centre.expand(2, 56))
    centred.step(torch.full((2, ACTION_DIM), 0.25))
    assert torch.allclose(centred.sim.ctrl.reshape(2, 56), (centre + 0.25).clamp(-1, 1).expand(2, 56))
    with pytest.raises(ValueError, match='action_center'):
        HumanoidSoccer('humanoid', 2, physics='mujoco', pitch_grid=1, motion=MOTION, action_center='standing')


def test_default_action_centre_is_the_middle_of_the_range(env):
    env.reset()
    env.step(torch.full((4, ACTION_DIM), 0.5))
    assert torch.allclose(env.sim.ctrl, torch.full((2, 112), 0.5, dtype=env.sim.dtype))


# --- found by the review -----------------------------------------------------------------------------------------

PREV_ACTION = slice(137, 193)


def test_disc_obs_of_an_ended_episode_survives_the_re_placement_in_single_precision(env):
    """The history is float32 on both backends, where a careless `.float()` is a view of it."""
    env.reset()
    assert env.history.dtype == torch.float32
    sim = env.sim
    sim.qpos[0, sim.layout.q_slice[1, 2]] = 0.3
    limit, sim.max_steps = sim.max_steps, 1
    try:
        _, _, dones, infos = env.step(_still(env))
    finally:
        sim.max_steps = limit
    assert dones.tolist() == [1, 1, 1, 1] and infos['time_outs'].tolist() == [1, 0, 1, 1]
    windows = infos['disc_obs'].reshape(4, 10, FRAME)
    assert windows[1, -1, 0] < 0.55                                             # the fall itself
    spawn = env.motion.windows(sim.spawn_frame.reshape(-1), 10).reshape(4, 10, FRAME).float()
    assert not torch.isclose(windows[:, -1], spawn[:, -1], atol=1e-6).all(dim=-1).any()   # nobody's new reference frame
    assert torch.allclose(env.history.reshape(4, 10, FRAME), spawn, atol=1e-6)
    env.history.zero_()
    assert windows.abs().sum() > 0                                              # and not the env's own storage


def test_step_pays_the_capped_speed_and_counts_it(env, monkeypatch):
    env.reset()
    env.pop_stats()
    speed = torch.tensor([[2.0, -1.0], [8.0, 3.0]], dtype=env.sim.dtype)
    distance = torch.tensor([[5.0, 1.0], [4.0, 3.5]], dtype=env.sim.dtype)
    monkeypatch.setattr(env, '_speed_to_ball', lambda: (speed, distance))
    _, reward, dones, _ = env.step(_still(env))
    assert dones.sum() == 0 and reward.tolist() == [0.5, 0.0, 1.0, 0.75]
    stats = env.pop_stats()
    assert stats['far_fraction'] == 0.75 and abs(stats['speed_to_ball_far'] - 13.0 / 3) < 1e-9
    assert abs(stats['task_reward'] - 0.5625) < 1e-9


def test_prev_action_is_the_policy_output_and_zero_at_a_spawn():
    centred = HumanoidSoccer('humanoid', 2, physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu',
                             action_center='mean_pose')
    obs = centred.reset()
    assert obs[:, PREV_ACTION].abs().max() == 0
    obs, _, _, _ = centred.step(torch.full((2, ACTION_DIM), 0.1))
    applied = (centred.action_center + 0.1).clamp(-1, 1)
    assert torch.allclose(obs[:, PREV_ACTION], (applied - centred.action_center).float().expand(2, 56), atol=1e-6)
    assert obs[:, PREV_ACTION].max() > 0.09
    centred.sim.qpos[0, centred.sim.layout.q_slice[1, 2]] = 0.3
    obs, _, dones, _ = centred.step(torch.full((2, ACTION_DIM), 0.1))
    assert dones.tolist() == [0, 1]
    assert obs[1, PREV_ACTION].abs().max() == 0 and obs[0, PREV_ACTION].max() > 0.09


def test_players_and_balls_are_placed_out_of_reach_of_each_other():
    sim = HumanoidSoccerSim(64, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3, ball_reach_radius=1.0)
    everyone = torch.ones(64, 2, dtype=torch.bool)

    def gap():
        return (sim.ball_position()[:, None, :2] - sim.root_position()[..., :2]).norm(dim=-1).min()

    assert gap() >= 1.5
    for _ in range(3):
        sim.respawn(everyone)
        assert gap() >= 1.5
    sim.scored[:, 0] = True                              # a goal: the ball comes back clear of the players too
    sim.respawn(~everyone)
    assert gap() >= 1.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_gpu_match_with_a_non_finite_state_is_restarted():
    pytest.importorskip('mujoco_warp')
    import warp
    if not warp.is_cuda_available():            # on WSL2 Warp needs LD_LIBRARY_PATH=/usr/lib/wsl/lib
        pytest.skip('Warp sees no CUDA device')
    sim = HumanoidSoccerSim(4, motion=MOTION, physics='warp', pitch_grid=1, seed=3, device='cuda:0')
    zero = torch.zeros(4, 2, ACTION_DIM, dtype=sim.dtype, device=sim.device)
    sim.step(zero)
    sim.qpos[2, sim.layout.q_slice[0, 10]] = float('nan')
    sim.step(zero)
    assert sim.broken.tolist() == [False, False, True, False] and sim.diverged == 1
    for _ in range(100):
        sim.step(zero)
        sim.respawn(sim.fallen | sim.timed_out)
        assert all(torch.isfinite(value).all() for value in sim.observe().values())
        assert torch.isfinite(sim.amp_frame()).all()
    assert sim.diverged == 1


def test_stats_have_the_speed_over_the_ground(env):
    env.reset()
    env.pop_stats()
    _, _, dones, _ = env.step(_still(env))
    assert dones.sum() == 0                                   # so the sim still holds the state the step produced
    expected = env.sim.root_velocity()[..., :2].norm(dim=-1).mean()
    assert abs(env.pop_stats()['ground_speed'] - float(expected)) < 1e-9 and float(expected) > 0.5


# --- impratio: a planted foot without the noslip pass -------------------------------------------------------------

def test_impratio_reaches_every_model():
    models, _ = build_humanoid_models(team_size=1, pitch_grid=2, impratio=10)
    assert len(models) == 4 and all(model.opt.impratio == 10.0 for model in models)
    models, _ = build_humanoid_models(team_size=1, pitch_grid=2)
    assert len(models) == 4 and all(model.opt.impratio == 1.0 for model in models)        # the model's own


def test_impratio_setting_reaches_the_physics(sim, env):
    stepped = lambda game: [model.opt.impratio for model in game.physics.models]         # the models MujocoPhysics steps
    assert stepped(sim) == [1.0] and stepped(env.sim) == [1.0]                            # not given: untouched
    held = HumanoidSoccerSim(2, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3, impratio=10)
    assert stepped(held) == [10.0]
    held.step(_zero(held))
    assert torch.isfinite(held.qpos).all()
    held_env = HumanoidSoccer('humanoid', 4, physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu', impratio=10)
    assert stepped(held_env.sim) == [10.0]


def test_impratio_must_be_positive():
    for bad in (0, -2.0):
        with pytest.raises(ValueError, match='impratio: above 0'):
            build_humanoid_models(team_size=1, pitch_grid=1, impratio=bad)
    with pytest.raises(ValueError, match='impratio: above 0'):
        HumanoidSoccer('humanoid', 4, physics='mujoco', pitch_grid=1, motion=MOTION, impratio=0)


def _foot_slide(impratio, pull=0.4, settle=1.5, lead=1.0, measure=1.5):
    """How fast the feet of a standing humanoid slide under a forward pull of `pull` x its weight, half on each
    foot: (mm/s along the pull at the foot contacts, each contact weighted by the load it carries; the load on
    the feet as a share of the weight). Foot against pitch has friction 1.0, so a pull below 1.0 should be held.

    Raw MuJoCo on the env's model with the noslip pass off and the solver's tolerance 0: the CPU set-up whose
    sliding speeds match MuJoCo Warp's. The humanoid stands on its position servos (every target the joint's
    zero angle); nothing balances it, so its trunk is kept from turning by a huge rotational inertia."""
    import mujoco
    import numpy as np
    from dm_control.locomotion.soccer import RGBA_BLUE, Humanoid
    model = build_humanoid_models(team_size=1, pitch_grid=1, impratio=impratio)[0][0]
    model.opt.noslip_iterations, model.opt.tolerance = 0, 0.0
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC                 # rows of a contact: normal, tangent 1, tangent 2
    obj = mujoco.mjtObj
    body = lambda name: mujoco.mj_name2id(model, obj.mjOBJ_BODY, name)
    pose = Humanoid(name='probe', marker_rgba=RGBA_BLUE, walker_id=0, visual=Humanoid.Visual.JERSEY, initializer=None).upright_pose
    quat = np.asarray(pose.xquat, dtype=np.float64)
    qpos = model.qpos0.copy()
    for player, x in (('home0/', -3.0), ('away0/', 3.0)):                   # the free root joint carries the walker's name
        q = int(model.jnt_qposadr[mujoco.mj_name2id(model, obj.mjOBJ_JOINT, player)])
        qpos[q:q + 3], qpos[q + 3:q + 7] = (x, 0.0, pose.xpos[2]), quat / np.linalg.norm(quat)
        model.body_inertia[body(player + 'root')] = 1.0e8
    ball = int(model.jnt_qposadr[mujoco.mj_name2id(model, obj.mjOBJ_JOINT, 'soccer_ball/')])
    qpos[ball:ball + 3] = (0.0, 5.0, 0.2)                                   # out of the way
    joint = model.actuator_trnid[:, 0]
    mid, half = 0.5 * (model.jnt_range[joint, 0] + model.jnt_range[joint, 1]), 0.5 * (model.jnt_range[joint, 1] - model.jnt_range[joint, 0])
    data = mujoco.MjData(model)
    data.qpos[:], data.ctrl[:] = qpos, np.clip(-mid / half, -1.0, 1.0)      # the servo's target is `mid + half * ctrl`
    feet = [body(f'home0/{side}foot') for side in 'lr']
    weight = float(model.body_subtreemass[body('home0/')] * -model.opt.gravity[2])
    names = {f'home0/{side}{part}' for side in 'lr' for part in ('foot', 'toes')}
    soles = {g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name in names}
    steps = lambda seconds: int(round(seconds / model.opt.timestep))
    for _ in range(steps(settle)):
        mujoco.mj_step(model, data)
    data.xfrc_applied[feet, 0] = pull * weight / len(feet)
    for _ in range(steps(lead)):
        mujoco.mj_step(model, data)
    load, along, force = 0.0, 0.0, np.zeros(6)
    for _ in range(steps(measure)):
        mujoco.mj_step(model, data)
        for c in range(data.ncon):
            contact = data.contact[c]
            if (contact.geom1 in soles or contact.geom2 in soles) and contact.efc_address >= 0 and contact.dim >= 3:
                mujoco.mj_contactForce(model, data, c, force)
                tangent = data.efc_vel[contact.efc_address + 1:contact.efc_address + 3]       # the foot's speed over the ground, contact frame
                sign = 1.0 if contact.geom2 in soles else -1.0
                load += force[0]
                along += force[0] * sign * (tangent[0] * contact.frame[3] + tangent[1] * contact.frame[6])    # its x part
    return along / load * 1000, load / steps(measure) / weight


def test_higher_impratio_holds_a_pulled_foot():
    slide, load = _foot_slide(impratio=1)
    assert slide > 8.0 and 0.95 < load < 1.05                 # measured: 15.3 mm/s
    slide, load = _foot_slide(impratio=100)
    assert abs(slide) < 3.0 and 0.95 < load < 1.05            # measured: 0.18 mm/s


# --- the ball's bounce ---------------------------------------------------------------------------------------------
# dm_control's regulation ball has contact damping ratio 0.4: it gives back about a sixth of a 2 m drop.
# ball_damp_ratio sets the ratio and defaults to 0.3, a ball that gives back about a quarter of it. From 0.4 up the contact
# keeps dm_control's time constant of 0.02 s. MuJoCo's contact stiffness goes with 1 / (time constant x ratio)^2, so
# below 0.4 the time constant grows as the ratio falls (0.008 / ratio): the ball keeps the regulation ball's
# hardness and loses only damping. With the time constant left at 0.02 s a ball at 0.1 gains height on every bounce.

def _ball_model(**options):
    """(the env's model on one pitch size, its ball geom)"""
    import mujoco
    model = build_humanoid_models(team_size=1, pitch_grid=1, **options)[0][0]
    return model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'soccer_ball/geom')


def _regulation_ball():
    """dm_control's regulation ball compiled by itself, as it comes: (model, its geom)"""
    import mujoco
    from dm_control.locomotion.soccer import regulation_soccer_ball
    root = regulation_soccer_ball().mjcf_model
    model = mujoco.MjModel.from_xml_string(root.to_xml_string(), root.get_assets())
    assert model.ngeom == 1
    return model, 0


def _bounce_tops(sim, height=2.0, steps=400):
    """The ball of match 0 let go with its underside `height` above the ground, the players in two far corners of the
    field: the tops of its underside after each landing, in order (the ball's body origin is its lowest point)."""
    sim.reset()
    lay, q = sim.layout, sim.qpos
    half = sim.bank_field[sim.pitch[0], :2]
    for player in range(sim.players):
        side = -1.0 if player % 2 else 1.0
        q[0, lay.q_slice[player, 0]], q[0, lay.q_slice[player, 1]] = side * 0.7 * half[0], 0.7 * half[1]
    q[0, lay.ball_q:lay.ball_q + 3] = torch.stack([0.0 * half[0], -0.5 * half[1], torch.as_tensor(height, dtype=q.dtype, device=q.device)])
    sim.qvel[0, lay.ball_d:lay.ball_d + 6] = 0.0
    sim.physics.refresh()
    zero = torch.zeros(sim.num_matches, sim.players, ACTION_DIM, dtype=sim.dtype, device=sim.device)
    z = [height]
    for _ in range(steps):
        sim.step(zero)
        assert not bool(sim.broken[0])
        z.append(float(sim.qpos[0, lay.ball_q + 2]))
    landed = next(i for i in range(len(z) - 1) if z[i + 1] > z[i])
    return [z[i] for i in range(landed + 1, len(z) - 1) if z[i - 1] < z[i] >= z[i + 1] and z[i] > 0.05]


def test_the_ball_is_lively_by_default():
    model, ball = _ball_model()
    assert model.geom_solref[ball].tolist() == pytest.approx([0.008 / 0.3, 0.3])
    assert model.geom_priority[ball] == 1, "the ball's contact settings are the ones used in every contact it has"
    assert model.geom_size[ball, 0] == pytest.approx(0.117) and model.body_mass[model.geom_bodyid[ball]] == pytest.approx(0.45)


def test_ball_damp_ratio_0_4_is_dm_controls_regulation_ball():
    import numpy as np
    model, ball = _ball_model(ball_damp_ratio=0.4)
    alone, geom = _regulation_ball()
    assert alone.geom_solref[geom].tolist() == pytest.approx([0.02, 0.4])                  # dm_control's own
    for name in ('geom_solref', 'geom_solimp', 'geom_friction', 'geom_size', 'geom_priority', 'geom_condim'):
        assert np.array_equal(getattr(model, name)[ball], getattr(alone, name)[geom]), name
    assert model.body_mass[model.geom_bodyid[ball]] == pytest.approx(0.45)


def test_ball_damp_ratio_changes_the_ball_contact_and_nothing_else():
    import numpy as np
    dull, ball = _ball_model(ball_damp_ratio=0.4)
    lively, same = _ball_model(ball_damp_ratio=0.1)
    assert ball == same and dull.ngeom == lively.ngeom
    others = np.arange(dull.ngeom) != ball
    assert np.array_equal(dull.geom_solref[others], lively.geom_solref[others])
    assert not np.array_equal(dull.geom_solref[ball], lively.geom_solref[ball])
    for name in ('geom_solimp', 'geom_friction', 'geom_priority', 'geom_condim', 'geom_size', 'geom_pos', 'body_mass',
                 'body_inertia', 'qpos0', 'jnt_range', 'actuator_gainprm', 'actuator_biasprm'):
        assert np.array_equal(getattr(dull, name), getattr(lively, name)), name
    assert dull.opt.timestep == lively.opt.timestep and dull.opt.impratio == lively.opt.impratio


@pytest.mark.parametrize('ratio', [0.4, 0.5, 1.0])
def test_from_0_4_up_the_ball_contact_keeps_dm_controls_time_constant(ratio):
    model, ball = _ball_model(ball_damp_ratio=ratio)
    assert model.geom_solref[ball].tolist() == pytest.approx([0.02, ratio])


@pytest.mark.parametrize('ratio', [0.3, 0.2, 0.1, 0.05, 0.02])
def test_below_0_4_the_ball_keeps_its_hardness_and_loses_only_damping(ratio):
    model, ball = _ball_model(ball_damp_ratio=ratio)
    time_const, damp_ratio = model.geom_solref[ball].tolist()
    assert damp_ratio == pytest.approx(ratio)
    assert time_const * damp_ratio == pytest.approx(0.02 * 0.4), 'the stiffness of the regulation ball'


@pytest.mark.parametrize('ratio', [0.0, -0.5, 0.01, float('nan')])
def test_a_ball_damp_ratio_below_the_tested_range_is_refused(ratio):
    with pytest.raises(ValueError, match='ball_damp_ratio'):
        build_humanoid_models(team_size=1, pitch_grid=1, ball_damp_ratio=ratio)
    with pytest.raises(ValueError, match='ball_damp_ratio'):
        HumanoidSoccer('humanoid', 4, physics='mujoco', pitch_grid=1, motion=MOTION, ball_damp_ratio=ratio)


def test_the_lively_ball_comes_back_up_and_never_gains_height(sim):
    assert sim.ball_damp_ratio == 0.3                               # the default
    tops = _bounce_tops(sim)
    assert 0.36 < tops[0] < 0.56, tops                              # measured: 0.46 m of a 2 m drop
    assert len(tops) >= 2 and all(later < earlier for earlier, later in zip(tops, tops[1:])), tops


def test_the_regulation_ball_setting_bounces_much_less():
    dull = HumanoidSoccerSim(2, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3, ball_damp_ratio=0.4)
    tops = _bounce_tops(dull)
    assert 0.2 < tops[0] < 0.45, tops                               # measured: 0.33 m of a 2 m drop


def test_the_env_passes_ball_damp_ratio_to_the_sim(env):
    solref = lambda game: [model.geom_solref[game.layout.ball_geom].tolist() for model in game.physics.models]   # the models stepped
    assert solref(env.sim) == [pytest.approx([0.008 / 0.3, 0.3])]                           # not given: the default
    dull = HumanoidSoccer('humanoid', 4, physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu', ball_damp_ratio=0.4)
    assert solref(dull.sim) == [pytest.approx([0.02, 0.4])] and dull.sim.ball_damp_ratio == 0.4


@pytest.mark.parametrize('config', ['humanoid_soccer_run_amp.yaml', 'humanoid_soccer_getup_amp.yaml'])
def test_the_humanoid_configs_name_the_ball_and_the_impratio(config):
    import yaml
    path = os.path.join(os.path.dirname(__file__), '..', 'rl_games', 'configs', 'dm_control', config)
    with open(path) as stream:
        env_config = yaml.safe_load(stream)['params']['config']['env_config']
    assert env_config['ball_damp_ratio'] == 0.3
    assert env_config['impratio'] == 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_gpu_lively_ball_bounces_as_on_the_cpu():
    pytest.importorskip('mujoco_warp')
    import warp
    if not warp.is_cuda_available():            # on WSL2 Warp needs LD_LIBRARY_PATH=/usr/lib/wsl/lib
        pytest.skip('Warp sees no CUDA device')
    tops = _bounce_tops(HumanoidSoccerSim(2, motion=MOTION, physics='warp', pitch_grid=1, seed=3, device='cuda:0'))
    assert 0.36 < tops[0] < 0.56, tops
    assert len(tops) >= 2 and all(later < earlier for earlier, later in zip(tops, tops[1:])), tops
