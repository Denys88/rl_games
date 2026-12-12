"""dm_control BoxHead soccer on the GPU (rl_games/envs/dmc_soccer_warp*.py).

The game's rules are tested on the CPU backend (MuJoCo itself), which needs no GPU; the MuJoCo Warp backend is
tested against it when CUDA and mujoco_warp are there.
"""

import math

import numpy as np
import pytest
import torch

mujoco = pytest.importorskip('mujoco')
pytest.importorskip('dm_control.locomotion.soccer')

from rl_games.envs import dmc_soccer_warp_sim as S  # noqa: E402
from rl_games.envs.dmc_soccer_selfplay import obs_keys  # noqa: E402

GAME = dict(pitch_scale=0.6, enable_field_box=True, player_margin=2.5, terminate_on_goal=False, pitch_grid=2)


def cpu_sim(matches=3, **kwargs):
    return S.SoccerWarpSim(matches, physics='mujoco', **{**GAME, **kwargs})


def has_warp():
    try:
        import mujoco_warp  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


needs_warp = pytest.mark.skipif(not has_warp(), reason='needs CUDA and mujoco_warp')


def place_ball(sim, row, xyz):
    q, lay = sim.qpos, sim.layout
    q[row, lay.ball_q:lay.ball_q + 3] = torch.as_tensor(xyz, dtype=q.dtype)
    sim.qvel[row, lay.ball_d:lay.ball_d + 6] = 0.0
    sim.physics.refresh()


def zero_actions(sim):
    return torch.zeros(sim.num_matches, sim.players, 3)


# --- the model -------------------------------------------------------------------------------------------------


def test_the_models_of_the_bank_differ_only_in_the_pitch():
    models, sizes = S.build_models(2, 0.6, True, 2.5, 2)
    assert len(models) == 4 and sizes.shape == (4, 2)
    assert sizes.min(0).tolist() == pytest.approx([0.6 * 36, 0.6 * 27]) and sizes.max(0).tolist() == pytest.approx([0.6 * 44, 0.6 * 33])
    a, b = models[0], models[3]
    assert (a.nq, a.nv, a.nu, a.ngeom, a.nsensor) == (b.nq, b.nv, b.nu, b.ngeom, b.nsensor)
    for name in ('geom_type', 'geom_bodyid', 'geom_contype', 'geom_conaffinity', 'body_parentid', 'jnt_type', 'sensor_adr'):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    moving = a.body_weldid != 0                         # the ball and the walkers are the same on every pitch
    assert np.array_equal(a.body_mass[moving], b.body_mass[moving])
    assert not np.array_equal(a.geom_pos, b.geom_pos)


def test_the_margin_walls_stand_beyond_the_field_lines_and_leave_the_goal_mouths_open():
    size, goal, margin = (24.0, 18.0), (32 / 12, 5.94, 32 / 12), 2.5
    walls = S.margin_walls(size, goal, margin)
    assert len(walls) == 10
    field = (size[0] - 2 * goal[0], size[1] - 2 * goal[0])
    for (x, y, z), (hx, hy, hz) in walls:
        inside_x, inside_y = abs(x) - hx < field[0] + margin - 1e-9, abs(y) - hy < field[1] + margin - 1e-9
        assert not (inside_x and inside_y) or abs(y) - hy >= goal[1] - 1e-9, 'a wall reaches into the playing area'
        # nothing covers the mouth: no wall crosses y = 0 at the goal line
        assert not (abs(y) - hy < 0 < abs(y) + hy and hx < 2 and abs(x) < size[0])


def test_the_margin_adds_ten_boxes_to_the_model():
    with_walls, _ = S.build_models(2, 0.6, True, 2.5, 1)
    without, _ = S.build_models(2, 0.6, True, -1.0, 1)
    assert with_walls[0].ngeom == without[0].ngeom + 10


# --- the game on the CPU backend -------------------------------------------------------------------------------


def test_reset_gives_every_key_the_policy_reads():
    sim = cpu_sim()
    obs = sim.reset()
    for key in obs_keys(4) + ('stats_vel_ball_to_goal', 'stats_closest_vel_to_ball'):
        assert key in obs and obs[key].shape[:2] == (3, 4) and torch.isfinite(obs[key]).all(), key
    assert sum(obs[k].shape[-1] for k in obs_keys(4)) == 111       # 113 with the adapter's two slot flags


def test_a_spawn_keeps_the_players_and_the_ball_apart():
    sim = cpu_sim(matches=64)
    sim.reset()
    lay = sim.layout
    xy = sim.qpos[:, lay.root_q[:, :2]]                              # (M, P, 2)
    ball = sim.qpos[:, lay.ball_q:lay.ball_q + 2]
    gap = torch.cdist(xy, xy) + torch.eye(4) * 1e3
    assert gap.min() > S.PLAYER_CLEARANCE and (xy - ball[:, None]).norm(dim=-1).min() > S.BALL_CLEARANCE
    half = sim.bank_kickoff[sim.pitch]
    assert (xy.abs() <= half[:, None] + 1e-9).all() and (ball.abs() <= half + 1e-9).all()
    assert len(set(sim.pitch.tolist())) > 1, 'matches draw different pitches'


def test_a_step_is_five_substeps_of_mujoco_in_envpools_order():
    sim = cpu_sim(matches=2)
    sim.reset()
    actions = torch.rand(2, 4, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
    before_q, before_v = sim.qpos.clone().numpy(), sim.qvel.clone().numpy()
    obs, reward, terminated, truncated = sim.step(actions)
    for w in range(2):
        model = sim.mj_models[int(sim.pitch[w])]
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:] = before_q[w], before_v[w]
        mujoco.mj_step1(model, data)
        data.ctrl[:] = actions[w].reshape(-1).numpy()
        for _ in range(5):
            mujoco.mj_step2(model, data)
            mujoco.mj_step1(model, data)
        assert np.allclose(sim.qpos[w].numpy(), data.qpos, atol=1e-9) and np.allclose(sim.qvel[w].numpy(), data.qvel, atol=1e-9)
        # observations are the model's sensors and frames
        slots = sim.layout.sensors['ball_ego_position'][0].numpy()
        assert np.allclose(obs['ball_ego_position'][w, 0].numpy(), data.sensordata[slots], atol=1e-9)
        root = int(sim.layout.root_body[2])
        assert np.allclose(obs['body_height'][w, 2].numpy(), data.xpos[root, 2:], atol=1e-9)
        assert np.allclose(obs['world_zaxis'][w, 2].numpy(), data.xmat[root].reshape(3, 3)[2], atol=1e-9)
    assert not reward.any() and not terminated.any() and not truncated.any()
    assert torch.equal(obs['prev_action'], actions.to(obs['prev_action'].dtype))


def test_the_arena_observations_are_mirrored_for_the_away_team():
    sim = cpu_sim(matches=1)
    obs = sim.reset()
    # both teams see their own goal behind them at the same distance when they stand mirrored; here only the
    # geometry is checked: the distance to the own and to the other goal add up along the pitch
    sites = sim.bank_arena[sim.pitch[0]]
    origin = sim.xpos[0, sim.layout.root_body]
    for p in range(4):
        own, other = (1, 5) if p < 2 else (5, 1)
        assert obs['team_goal_mid'][0, p].norm().item() == pytest.approx((sites[own] - origin[p]).norm().item(), abs=1e-9)
        assert obs['opponent_goal_mid'][0, p].norm().item() == pytest.approx((sites[other] - origin[p]).norm().item(), abs=1e-9)


@pytest.mark.parametrize('goal, home_reward', [(1, 1.0), (0, -1.0)])
def test_a_ball_in_a_goal_scores_and_play_goes_on(goal, home_reward):
    sim = cpu_sim(matches=2)
    sim.reset()
    lower, upper = sim.physics._goal_lower[int(sim.pitch[0]), goal], sim.physics._goal_upper[int(sim.pitch[0]), goal]
    centre = (lower + upper) / 2
    place_ball(sim, 0, [centre[0], centre[1], 0.5])
    obs, reward, terminated, truncated = sim.step(zero_actions(sim))
    assert reward[0].tolist() == [home_reward, home_reward, -home_reward, -home_reward] and not reward[1].any()
    assert not terminated.any() and not truncated.any()
    # the returned observation already shows the respawn: the ball is back inside the spawn range
    half = sim.bank_kickoff[sim.pitch[0]]
    assert (sim.qpos[0, sim.layout.ball_q:sim.layout.ball_q + 2].abs() <= half + 1e-9).all()
    _, reward, _, _ = sim.step(zero_actions(sim))
    assert not reward.any(), 'one goal is paid once'


def test_a_goal_ends_the_episode_when_asked_and_the_next_step_is_the_reset():
    sim = cpu_sim(matches=2, terminate_on_goal=True)
    sim.reset()
    lower, upper = sim.physics._goal_lower[int(sim.pitch[0]), 1], sim.physics._goal_upper[int(sim.pitch[0]), 1]
    centre = (lower + upper) / 2
    place_ball(sim, 0, [centre[0], centre[1], 0.5])
    _, reward, terminated, truncated = sim.step(zero_actions(sim))
    assert terminated.tolist() == [True, False] and not truncated.any() and reward[0, 0] == 1
    # the terminal observation still shows the ball in the goal
    assert lower[0] < float(sim.geom_xpos[0, sim.layout.ball_geom, 0]) < upper[0]
    steps_other = int(sim.steps[1])
    _, reward, terminated, truncated = sim.step(torch.ones(2, 4, 3))
    assert not reward[0].any() and not terminated.any() and not truncated.any()
    assert int(sim.steps[0]) == 0 and int(sim.steps[1]) == steps_other + 1
    assert not sim.prev_action[0].any() and sim.prev_action[1].all(), 'the reset step ignores its action'
    assert not sim.qvel[0].any()


def test_the_step_cap_truncates_and_the_time_limit_bounds_it():
    sim = cpu_sim(matches=1, max_episode_steps=3)
    sim.reset()
    flags = [bool(sim.step(zero_actions(sim))[3][0]) for _ in range(5)]
    assert flags == [False, False, True, False, False]          # the step after the cap is the reset
    assert cpu_sim(matches=1, max_episode_steps=10_000, time_limit=45.0).max_steps == 1800


def test_a_kickoff_puts_the_ball_on_the_spot_and_the_teams_in_their_halves_facing_it():
    sim = cpu_sim(matches=16, kickoff_prob=1.0)
    obs = sim.reset()
    lay = sim.layout
    assert sim.kickoff_spawn.all()
    assert sim.qpos[:, lay.ball_q:lay.ball_q + 2].abs().max() == 0
    x = sim.qpos[:, lay.root_q[:, 0]]
    half = sim.bank_kickoff[sim.pitch][:, :1]
    assert (x[:, :2] <= -0.25 * half + 1e-9).all() and (x[:, 2:] >= 0.25 * half - 1e-9).all()
    # the centre spot lies halfway between the goals: straight ahead of every player
    spot = (obs['team_goal_mid'][..., :2] + obs['opponent_goal_mid'][..., :2]) / 2
    assert torch.atan2(spot[..., 1], spot[..., 0]).abs().max() < 1e-6
    sim.step(zero_actions(sim))
    assert not sim.kickoff_spawn.any(), 'the flag describes the last spawn only'


def test_the_kickoff_ball_radius_spreads_the_ball_around_the_spot():
    sim = cpu_sim(matches=64, kickoff_prob=1.0, kickoff_ball_radius=1.0)
    sim.reset()
    distance = sim.qpos[:, sim.layout.ball_q:sim.layout.ball_q + 2].norm(dim=1)
    assert distance.max() <= 1.0 and distance.min() > 0 and distance.std() > 0.1


def test_a_ball_off_the_field_is_thrown_in_without_the_field_box():
    sim = cpu_sim(matches=2, enable_field_box=False)
    sim.reset()
    field = sim.bank_field[sim.pitch[0]]
    out = [0.5 * float(field[0]), float(field[1]) + 0.8, 0.0]            # beyond the side line, on the ground
    place_ball(sim, 0, out)
    sim.step(zero_actions(sim))
    assert sim.off_court.tolist() == [1, 0]
    sim.step(zero_actions(sim))
    ball = sim.geom_xpos[0, sim.layout.ball_geom]
    assert 0.6 * out[0] < float(ball[0]) < 0.95 * out[0] and float(ball[1]) < float(field[1])
    assert sim.off_court.tolist() == [0, 0]


def test_the_field_box_keeps_the_detector_off():
    sim = cpu_sim(matches=1)
    sim.reset()
    sim.off_court[:] = 1
    sim.step(zero_actions(sim))
    assert sim.off_court.tolist() == [0]


def test_a_respawn_keeps_the_limbs_speed_and_a_reset_clears_it():
    """envpool's respawn after a goal zeroes the root joints only; a new episode starts from rest."""
    sim = cpu_sim(matches=1, max_episode_steps=4)
    sim.reset()
    for _ in range(2):
        sim.step(torch.ones(1, 4, 3))
    limb = sim.layout.limb_d
    assert sim.qvel[0, limb].abs().max() > 0
    lower, upper = sim.physics._goal_lower[int(sim.pitch[0]), 1], sim.physics._goal_upper[int(sim.pitch[0]), 1]
    place_ball(sim, 0, [(lower[0] + upper[0]) / 2, 0.0, 0.5])
    _, reward, _, _ = sim.step(torch.ones(1, 4, 3))
    assert reward[0, 0] == 1 and sim.qvel[0, limb].abs().max() > 0 and not sim.qvel[0, sim.layout.root_d].any()
    sim.step(torch.ones(1, 4, 3))                    # the cap
    sim.step(torch.ones(1, 4, 3))                    # the reset
    assert int(sim.steps[0]) == 0 and not sim.qvel[0].any()


def test_three_a_side_builds_and_steps():
    sim = cpu_sim(matches=2, team_size=3)
    obs = sim.reset()
    assert obs['teammate_1_ego_position'].shape == (2, 6, 3) and obs['opponent_2_ego_orientation'].shape == (2, 6, 9)
    obs, reward, _, _ = sim.step(torch.zeros(2, 6, 3))
    assert all(torch.isfinite(v).all() for v in obs.values())


# --- the vecenv ------------------------------------------------------------------------------------------------


def make_env(num_actors=8, **kwargs):
    from rl_games.envs.dmc_soccer_warp import SoccerWarp
    return SoccerWarp('test', num_actors, physics='mujoco', **{**GAME, **kwargs})


def test_the_vecenv_is_registered_and_speaks_the_selfplay_layout():
    from rl_games.common import env_configurations, vecenv
    assert env_configurations.configurations['dmc_soccer_warp']['vecenv_type'] == 'DMC_SOCCER_WARP'
    env = vecenv.create_vec_env('dmc_soccer_warp', 8, physics='mujoco', opponent='league', max_episode_steps=5, **GAME)
    info = env.get_env_info()
    assert info['autoreset_mode'] == 'next_step' and info['observation_space'].shape == (113,) and info['action_space'].shape == (3,)
    obs = env.reset()
    assert obs.shape == (8, 113) and obs.dtype == torch.float32
    # the last two inputs are the within-team slot
    assert obs[:, -2:].tolist() == [[1.0, 0.0], [0.0, 1.0]] * 4
    for _ in range(7):
        obs, reward, dones, infos = env.step(torch.zeros(8, 3))
    assert obs.shape == (8, 113) and reward.shape == (8,) and dones.shape == (8,) and infos['time_outs'].dtype == torch.bool
    assert np.asarray(infos['scores']).shape == (8,) and np.asarray(infos['vs_snapshot'], dtype=bool).shape == (8,)


def test_the_reward_is_the_selfplay_formula():
    env = make_env(num_actors=4, opponent='random', goal_w_concede=7.0)
    env.reset()
    m, p = env.num_matches, env.players
    obs = {'stats_vel_ball_to_goal': torch.tensor([[[2.0], [2.0], [-2.0], [-2.0]], [[-1.0], [-1.0], [1.0], [1.0]]]),
           'stats_closest_vel_to_ball': torch.tensor([[[3.0], [0.0], [0.0], [4.0]], [[0.0], [-1.0], [0.0], [0.0]]])}
    goal = torch.tensor([[1.0, 1.0, -1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]])
    reward = env._shaped_reward(obs, goal)
    assert reward.shape == (m, env.controlled)
    # scoring pays 150, the ball's progress 0.5 per m/s (one-sided), the team's closest player 0.25 per m/s
    # to both of its players, each step costs 0.05, conceding costs goal_w_concede
    assert reward[0].tolist() == pytest.approx([150 + 0.5 * 2 + 0.25 * 3 - 0.05] * 2)
    assert reward[1].tolist() == pytest.approx([-7.0 + 0.25 * -1 - 0.05] * 2)


def test_self_play_controls_all_four_players():
    env = make_env(num_actors=8, opponent='self')
    obs = env.reset()
    assert env.controlled == 4 and env.num_matches == 2 and obs.shape == (8, 113)
    obs, reward, dones, infos = env.step(torch.zeros(8, 3))
    assert reward.shape == (8,) and obs[:, -2:].tolist() == [[1.0, 0.0], [0.0, 1.0]] * 4


def test_the_league_plays_its_scripted_and_random_teams_on_the_device():
    from rl_games.envs import dmc_soccer_warp as W
    league = W.TorchOpponentLeague(8, 'cpu', seed=1, act_dim=3, obs_dim=113)
    side = {'ball_ego_position': torch.tensor([3.0, 0.0, 0.0]).expand(8, 2, 3), 'team_goal_mid': torch.tensor([-9.0, 0.0, 1.0]).expand(8, 2, 3)}
    actions = league.actions(side, torch.zeros(8, 2, 113))
    assert actions.shape == (8, 2, 3) and actions.abs().max() <= 1
    types = league.types
    assert not actions[types.index('zero')].any()
    # the ball is straight ahead and far: the chaser drives forward (roll -1), does not steer, does not kick
    assert actions[types.index('chaser')].tolist() == [[-1.0, 0.0, 0.0]] * 2
    assert actions[types.index('chaser_weak')].tolist() == [[-0.5, 0.0, 0.0]] * 2
    assert actions[types.index('random_weak')].abs().max() <= 0.3 and actions[types.index('random')].abs().max() > 0
    assert not league.snapshot_matches().any()


def test_the_scripted_teams_match_the_numpy_ones():
    from rl_games.envs import dmc_soccer_opponents as cpu
    from rl_games.envs import dmc_soccer_warp as W
    g = torch.Generator().manual_seed(0)
    side = {'ball_ego_position': torch.randn(5, 2, 3, generator=g) * 3, 'team_goal_mid': torch.randn(5, 2, 3, generator=g) * 8}
    numpy_side = {k: v.numpy() for k, v in side.items()}
    assert np.allclose(W.chaser(side).numpy(), cpu.chaser(numpy_side), atol=1e-6)
    assert np.allclose(W.chaser(side, strength=0.5).numpy(), cpu.chaser(numpy_side, strength=0.5), atol=1e-6)
    assert np.allclose(W.keeper(side).numpy(), cpu.keeper(numpy_side), atol=1e-6)


def test_a_snapshot_plays_the_same_actions_as_the_numpy_league(tmp_path):
    from rl_games.envs import dmc_soccer_opponents as cpu
    from rl_games.envs import dmc_soccer_warp as W
    g = torch.Generator().manual_seed(0)
    r = lambda *shape: torch.randn(*shape, generator=g)
    model = {'running_mean_std.running_mean': r(113), 'running_mean_std.running_var': r(113).abs() + 0.5,
             'a2c_network.actor_mlp.0.weight': r(16, 113) * 0.1, 'a2c_network.actor_mlp.0.bias': r(16) * 0.1,
             'a2c_network.actor_mlp.2.weight': r(8, 16) * 0.3, 'a2c_network.actor_mlp.2.bias': r(8) * 0.1,
             'a2c_network.mu.weight': r(3, 8), 'a2c_network.mu.bias': r(3) * 0.1}
    path = str(tmp_path / 'snapshot.pth')
    torch.save({'model': model}, path)
    obs = r(6, 113)
    assert np.allclose(W.TorchFrozenPolicy(path, 'cpu').act(obs).numpy(), cpu.FrozenPolicy(path).act(obs.numpy()), atol=1e-6)
    league = W.TorchOpponentLeague(8, 'cpu', act_dim=3, obs_dim=113, ckpt_dir=str(tmp_path), refresh_every=1)
    side = {'ball_ego_position': torch.zeros(8, 2, 3), 'team_goal_mid': torch.zeros(8, 2, 3)}
    league.actions(side, torch.zeros(8, 2, 113))
    assert isinstance(league._latest, W.TorchFrozenPolicy) and league.snapshot_matches().sum() == 2


def test_the_env_state_round_trips():
    env = make_env(num_actors=8, opponent='league')
    env.reset()
    for _ in range(3):
        env.step(torch.zeros(8, 3))
    state = env.get_env_state()
    first = env.step(torch.zeros(8, 3))[0].clone()
    other = make_env(num_actors=8, opponent='league')
    other.reset()
    other.set_env_state(state)
    assert other._anneal_step == 3
    assert torch.equal(other.sim.rng.get_state(), state['game_rng'])
    other.set_env_state({'anneal_step': 5, 'away_rng': ('MT19937', None)})       # an envpool checkpoint's numpy state
    assert other._anneal_step == 5 and first.shape == (8, 113)


# --- the GPU backend against the CPU one -----------------------------------------------------------------------


@needs_warp
def test_warp_follows_mujoco_without_noslip_for_a_step():
    cpu = cpu_sim(matches=8, noslip_iterations=0, seed=3)
    gpu = S.SoccerWarpSim(8, physics='warp', seed=3, **GAME)
    cpu.reset()
    gpu.reset()
    g = torch.Generator().manual_seed(1)
    for _ in range(3):                                   # leave the rest pose first
        cpu.step(torch.rand(8, 4, 3, generator=g) * 2 - 1)
    # the same state and the same pitch in both
    index = cpu.pitch.to(gpu.device)
    gpu.pitch[:] = index
    gpu.physics.set_pitch(torch.arange(8, device=gpu.device), index)
    gpu.qpos[:], gpu.qvel[:] = cpu.qpos.to(gpu.device, torch.float32), cpu.qvel.to(gpu.device, torch.float32)
    gpu.warmstart[:] = cpu.warmstart.to(gpu.device, torch.float32)
    gpu.physics.refresh()
    actions = torch.rand(8, 4, 3, generator=g) * 2 - 1
    cpu_obs, _, _, _ = cpu.step(actions)
    gpu_obs, _, _, _ = gpu.step(actions.to(gpu.device))
    assert (gpu.qpos.cpu() - cpu.qpos).abs().max() < 1e-3 and (gpu.qvel.cpu() - cpu.qvel).abs().max() < 2e-2
    for key in ('ball_ego_position', 'teammate_0_ego_position', 'opponent_1_ego_orientation', 'team_goal_mid',
                'field_front_left', 'sensors_velocimeter', 'stats_closest_vel_to_ball'):
        assert (gpu_obs[key].cpu() - cpu_obs[key]).abs().max() < 2e-2, key


@needs_warp
def test_warp_moves_the_walls_and_goals_with_each_matchs_pitch():
    """MuJoCo Warp places geoms welded to the world once, when its data is made: the pitch writes them."""
    gpu = S.SoccerWarpSim(16, physics='warp', seed=5, **GAME)
    gpu.reset()
    gpu.step(torch.zeros(16, 4, 3, device=gpu.device))
    assert len(set(gpu.pitch.tolist())) > 1
    model = gpu.mj_model
    static = np.flatnonzero(model.body_weldid[model.geom_bodyid] == 0)
    for w in range(16):
        own = gpu.mj_models[int(gpu.pitch[w])].geom_pos[static]
        assert np.allclose(gpu.geom_xpos[w, static].cpu().numpy(), own, atol=1e-5)


@needs_warp
def test_warp_scores_and_respawns_like_the_cpu_game():
    gpu = S.SoccerWarpSim(4, physics='warp', seed=2, **GAME)
    gpu.reset()
    lay = gpu.layout
    lower, upper = gpu.physics._bank_lower[gpu.pitch[2], 1], gpu.physics._bank_upper[gpu.pitch[2], 1]
    centre = (lower + upper) / 2
    gpu.qpos[2, lay.ball_q:lay.ball_q + 3] = torch.tensor([centre[0], centre[1], 0.5], device=gpu.device)
    gpu.physics.refresh()
    _, reward, terminated, truncated = gpu.step(torch.zeros(4, 4, 3, device=gpu.device))
    assert reward[2].tolist() == [1.0, 1.0, -1.0, -1.0] and int(reward.abs().sum()) == 4
    assert not terminated.any() and not truncated.any()
    assert (gpu.qpos[2, lay.ball_q:lay.ball_q + 2].abs() <= gpu.bank_kickoff[gpu.pitch[2]] + 1e-5).all()
    assert math.isfinite(float(gpu.qpos.sum()))


@needs_warp
def test_non_finite_physics_ends_the_match_and_the_next_episode_is_clean():
    """MuJoCo resets a state with a NaN by itself; MuJoCo Warp does not, so the game cuts the match short."""
    gpu = S.SoccerWarpSim(4, physics='warp', seed=2, **GAME)
    gpu.reset()
    zero = torch.zeros(4, 4, 3, device=gpu.device)
    gpu.step(zero)
    gpu.qpos[1, gpu.layout.ball_q] = float('nan')
    _, _, _, truncated = gpu.step(zero)
    assert truncated.tolist() == [False, True, False, False] and gpu.diverged == 1
    for _ in range(3):
        obs, reward, _, truncated = gpu.step(zero)
        assert torch.isfinite(gpu.qpos).all() and torch.isfinite(gpu.qvel).all() and not truncated.any()
        assert all(torch.isfinite(v).all() for v in obs.values())
    assert gpu.diverged == 1


@needs_warp
@pytest.mark.parametrize('field, value', [('qvel', float('nan')), ('qvel', float('inf')), ('qvel', 1e6)])
def test_a_velocity_that_is_not_finite_or_absurd_ends_the_match(field, value):
    """A blow-up shows in the velocities before the positions: finite but absurd first, then not finite."""
    gpu = S.SoccerWarpSim(4, physics='warp', seed=2, **GAME)
    gpu.reset()
    zero = torch.zeros(4, 4, 3, device=gpu.device)
    gpu.step(zero)
    getattr(gpu, field)[2, gpu.layout.ball_d] = value
    _, reward, _, truncated = gpu.step(zero)
    assert truncated.tolist() == [False, False, True, False] and gpu.diverged == 1
    assert gpu.broken.tolist() == [False, False, True, False]
    assert (reward[2] == 0).all()
    gpu.step(zero)
    assert not gpu.broken.any()


@needs_warp
@pytest.mark.parametrize('field, value', [('qpos', float('nan')), ('qvel', float('nan')), ('qvel', 1e6)])
def test_the_vecenv_pays_nothing_for_a_match_whose_physics_broke(field, value):
    """The dense reward is read off velocity sensors: in a match that blew up they are NaN or of any size."""
    from rl_games.envs.dmc_soccer_warp import SoccerWarp
    env = SoccerWarp('test', 8, physics='warp', opponent='random', **GAME)             # 4 matches, 2 learners each
    env.reset()
    env.step(torch.zeros(8, 3))
    lay = env.sim.layout
    getattr(env.sim, field)[1, lay.ball_q if field == 'qpos' else lay.ball_d] = value
    obs, reward, dones, infos = env.step(torch.zeros(8, 3))
    reward, dones = torch.as_tensor(reward).reshape(4, 2), torch.as_tensor(dones).reshape(4, 2)
    assert torch.isfinite(reward).all()
    assert (reward[1] == 0).all() and dones[1].all() and not dones[[0, 2, 3]].any()
    assert torch.as_tensor(infos['time_outs']).reshape(4, 2)[1].all()
    assert (reward[[0, 2, 3]].abs() < 10).all()


@pytest.mark.parametrize('central_state, views', [('team', 2), ('full', 4), ('kind', 1)])
def test_the_central_state_is_built_as_in_the_selfplay_env(central_state, views):
    env = make_env(num_actors=4, opponent='league', central_state=central_state, max_episode_steps=10)
    out = env.reset()
    kinds = 8
    assert env.get_env_info()['state_space'].shape == (views * 113 + kinds + 1,)
    assert out['obs'].shape == (4, 113) and out['states'].shape == (4, views * 113 + kinds + 1)
    assert torch.equal(out['states'][:, :113], out['obs']), 'the own observation comes first'
    if views >= 2:                                   # then the teammate's
        assert torch.equal(out['states'][0, 113:226], out['obs'][1]) and torch.equal(out['states'][1, 113:226], out['obs'][0])
    if views == 4:                                   # then the opponents', in their slot order
        assert torch.equal(out['states'][0, 226:452], env._flat_away[0].reshape(-1))
    # the opponent's kind (match 0 plays the league's first type, match 1 its second) and the clock
    assert out['states'][0, -9:-1].tolist() == [1.0] + [0.0] * 7 and out['states'][2, -9:-1].tolist() == [0.0, 1.0] + [0.0] * 6
    assert out['states'][:, -1].tolist() == [0.0] * 4
    out, _, _, _ = env.step(torch.zeros(4, 3))
    assert out['states'][:, -1].tolist() == pytest.approx([0.1] * 4)


def test_the_ball_potential_pays_the_change_of_distance_to_the_goal():
    env = make_env(num_actors=4, opponent='random', ball_potential_w=2.0, potential_gamma=1.0, vel_ball_w=0.0,
                   vel_player_w=0.0, time_w=0.0)
    env.reset()
    distance = lambda: (env._obs['ball_ego_position'] - env._obs['opponent_goal_mid']).norm(dim=-1)[:, :2].float()
    before = distance()
    _, reward, _, _ = env.step(torch.zeros(4, 3))
    expected = 2.0 * (before - distance())
    assert expected.abs().max() > 1e-4, 'the ball moved'
    assert reward.tolist() == pytest.approx(expected.reshape(-1).tolist(), abs=1e-5)


def test_health_is_clean_on_the_cpu_backend():
    sim = cpu_sim(matches=2)
    sim.reset()
    sim.step(zero_actions(sim))
    assert sim.health() == {'diverged': 0}


@needs_warp
def test_health_reports_dropped_contacts_and_clears_the_flags():
    """With room for one contact per match the collision buffers overflow at once; with the default room
    nothing does."""
    tight = S.SoccerWarpSim(8, physics='warp', seed=2, nconmax=1, **GAME)
    tight.reset()
    zero = torch.zeros(8, 4, 3, device=tight.device)
    for _ in range(20):
        tight.step(zero)
    report = tight.health()
    assert report.get('broadphase', 0) + report.get('narrowphase', 0) > 0, report
    assert not tight.physics.overflow.any(), 'the report clears the flags'
    roomy = S.SoccerWarpSim(8, physics='warp', seed=2, **GAME)
    roomy.reset()
    roomy.health()
    for _ in range(20):
        roomy.step(zero)
    report = roomy.health()
    assert not {'nefc', 'njmax_nnz', 'broadphase', 'narrowphase'} & set(report), report
    used, room = roomy.physics.contacts()
    assert 0 < used < room


@needs_warp
def test_a_new_episode_restarts_the_physics_clock():
    gpu = S.SoccerWarpSim(2, physics='warp', seed=2, max_episode_steps=3, **GAME)
    gpu.reset()
    zero = torch.zeros(2, 4, 3, device=gpu.device)
    for _ in range(3):
        gpu.step(zero)
    assert float(gpu.physics.time.min()) > 0.07
    gpu.step(zero)                                   # the reset step
    assert float(gpu.physics.time.max()) < 0.03, 'only the wasted step of the reset has run'


def test_the_vecenv_prints_a_health_warning_only_when_something_is_wrong(capsys):
    env = make_env(num_actors=4, opponent='random')
    env.reset()
    env.health_every = 2
    for _ in range(4):
        env.step(torch.zeros(4, 3))
    assert 'physics at step' not in capsys.readouterr().out
    env.sim.diverged = 3
    for _ in range(2):
        env.step(torch.zeros(4, 3))
    assert "physics at step 6: {'diverged': 3}" in capsys.readouterr().out
    for _ in range(2):
        env.step(torch.zeros(4, 3))
    assert 'physics at step' not in capsys.readouterr().out, 'the same total is not reported twice'
