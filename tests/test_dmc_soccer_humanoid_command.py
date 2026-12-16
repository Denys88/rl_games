"""The command-following body: the command, its observation, the steering reward, the sampler and the
measures, on the CPU physics backend."""

import math
import os

import pytest
import torch

pytest.importorskip('h5py')
pytest.importorskip('dm_control')

from rl_games.envs import dmc_soccer_motion as motion_module                                    # noqa: E402
from rl_games.envs.dmc_soccer_humanoid import HumanoidSoccer                                    # noqa: E402
from rl_games.envs.dmc_soccer_humanoid_sim import ACTION_DIM                                    # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(motion_module.default_path()), reason='needs the CMU 2019 mocap file')

MOTION = {'subjects': ('009',)}
BODY = 193                          # the player's own body in the observation
CMD = 10                            # the command: its target point as a ball sensor would see it (3 + 3 + 3) and the speed


def make_env(num_actors=4, **kwargs):
    return HumanoidSoccer('humanoid', num_actors, **{**dict(physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu'), **kwargs})


def heading_vector(env):
    heading = motion_module.heading_of_mat(env.sim.xmat[:, env.sim.layout.root_body])
    return torch.stack([heading.cos(), heading.sin()], dim=-1)


# --- the command and its observation -------------------------------------------------------------------------

def test_command_observation_has_the_body_and_the_command():
    env = make_env(command=True)
    obs = env.reset()
    assert obs.shape == (4, BODY + CMD) and torch.isfinite(obs).all()
    assert env.observation_space.shape == (BODY + CMD,)
    plain = make_env()
    assert torch.equal(obs[:, :BODY], plain.reset()[:, :BODY]), 'the commands are drawn from a generator of their own'


def test_command_target_reads_as_a_ball_at_that_point():
    env = make_env(command={'external': True})
    sim, lay = env.sim, env.sim.layout
    direction = torch.tensor([[[0.6, 0.8], [-1.0, 0.0]], [[0.0, 1.0], [0.8, -0.6]]], dtype=sim.dtype)
    env.set_commands(direction, torch.full((2, 2), 1.5))
    for player in range(2):
        sim.qpos[:, lay.ball_q:lay.ball_q + 2] = sim.root_position()[:, player, :2] + 5.0 * direction[:, player]
        sim.qpos[:, lay.ball_q + 2] = 0.0               # at rest on the ground
        sim.physics.refresh()
        want = sim.observe()['ball_ego_position'][:, player].float()
        got = env.observe().reshape(2, 2, BODY + CMD)[:, player]
        assert torch.allclose(got[:, BODY:BODY + 3], want, atol=1e-5)
        assert torch.allclose(got[:, BODY + CMD - 1], torch.full((2,), 1.5))


def test_the_target_moves_in_the_players_frame_as_a_ball_at_rest_there():
    env = make_env(command={'external': True})
    sim, lay = env.sim, env.sim.layout
    direction = torch.tensor([[[0.6, 0.8], [-1.0, 0.0]], [[0.0, 1.0], [0.8, -0.6]]], dtype=sim.dtype)
    env.set_commands(direction, torch.full((2, 2), 1.5))
    generator = torch.Generator().manual_seed(2)
    sim.qvel[:, lay.d_slice[:, :6]] = 2.0 * torch.randn(2, 2, 6, generator=generator, dtype=sim.dtype)    # the roots move and turn
    for player in range(2):
        sim.qpos[:, lay.ball_q:lay.ball_q + 2] = sim.root_position()[:, player, :2] + 5.0 * direction[:, player]
        sim.qpos[:, lay.ball_q + 2] = 0.0
        sim.qvel[:, lay.ball_d:lay.ball_d + 6] = 0.0
        sim.physics.refresh()
        seen = sim.observe()
        got = env.observe().reshape(2, 2, BODY + CMD)[:, player]
        assert seen['ball_ego_linear_velocity'][:, player].abs().max() > 1.0
        assert torch.allclose(got[:, BODY + 3:BODY + 6], seen['ball_ego_linear_velocity'][:, player].float(), atol=1e-4)
        assert torch.allclose(got[:, BODY + 6:BODY + 9], seen['ball_ego_angular_velocity'][:, player].float(), atol=1e-4)


def test_set_commands_in_the_heading_frame():
    env = make_env(command={'external': True})
    ahead = heading_vector(env)
    front = torch.zeros(2, 2, 2)
    front[..., 0] = 1.0
    env.set_commands(front, torch.full((2, 2), 2.5), frame='heading')
    assert torch.allclose(env.cmd_dir, ahead, atol=1e-6)
    assert torch.equal(env.cmd_speed, torch.full((2, 2), 2.5, dtype=env.cmd_speed.dtype))
    left = torch.zeros(2, 2, 2)
    left[..., 1] = 3.0                                  # any length: it is a direction
    env.set_commands(left, torch.zeros(2, 2), frame='heading')
    assert torch.allclose(env.cmd_dir, torch.stack([-ahead[..., 1], ahead[..., 0]], dim=-1), atol=1e-6)
    kept = env.cmd_dir.clone()
    env.set_commands(torch.zeros(2, 2, 2), torch.ones(2, 2))
    assert torch.equal(env.cmd_dir, kept), 'no direction given: the old one stays'
    assert torch.equal(env.cmd_speed, torch.ones(2, 2, dtype=env.cmd_speed.dtype))
    with pytest.raises(ValueError, match="frame: 'world' or 'heading'"):
        env.set_commands(front, torch.ones(2, 2), frame='body')


def test_unknown_command_setting_is_refused():
    with pytest.raises(ValueError, match='unknown command settings'):
        make_env(command={'speeds': [1.0, 2.0]})
    with pytest.raises(ValueError, match='command: True or a mapping'):
        make_env(command='yes')


def test_without_command_nothing_changes():
    env = make_env()
    assert env.reset().shape == (4, 265) and env.command is None
    with pytest.raises(ValueError, match='set_commands needs command'):
        env.set_commands(torch.zeros(2, 2, 2), torch.zeros(2, 2))


# --- the steering reward -------------------------------------------------------------------------------------

def steer_env(**kwargs):
    return make_env(**{**dict(command={'external': True}, reward={'steering': 1.0, 'speed_to_ball': 0.0}), **kwargs})


def set_velocity(env, velocity):
    sim = env.sim
    sim.qvel[:, sim.layout.d_slice[:, :2]] = velocity.to(sim.dtype)
    sim.physics.refresh()


def left_of(ahead):
    return torch.stack([-ahead[..., 1], ahead[..., 0]], dim=-1)


@pytest.mark.parametrize('command_sign, speed, along, sideways, want', [
    (1.0, 2.0, 2.0, 0.0, 1.0),                                      # on the command, facing it
    (-1.0, 2.0, 2.0, 0.0, 0.7),                                     # on the command, facing away
    (1.0, 2.0, -1.0, 0.0, 0.3),                                     # moving against it: only the facing is paid
    (1.0, 2.0, 1.0, 0.0, 0.7 * math.exp(-0.5) + 0.3),               # 1 m/s too slow
    (1.0, 2.0, 2.0, 1.0, 0.7 * math.exp(-0.5) + 0.3),               # 1 m/s of drift sideways
    (1.0, 0.0, 0.0, 0.0, 1.0),                                      # told to stand, standing, facing the direction
    (1.0, 0.0, -0.5, 0.0, 0.7 * math.exp(-0.125) + 0.3),            # told to stand, drifting back: not "against"
])
def test_steering_reward(command_sign, speed, along, sideways, want):
    env = steer_env()
    ahead = heading_vector(env)
    direction = command_sign * ahead
    env.set_commands(direction, torch.full((2, 2), speed))
    set_velocity(env, along * direction + sideways * left_of(direction))
    assert torch.allclose(env.steering_reward(), torch.full((2, 2), want, dtype=env.sim.dtype), atol=1e-5)


@pytest.mark.parametrize('speed', [0.0, 0.5])
def test_a_player_on_the_ground_earns_no_steering_reward(speed):
    env = steer_env(fall_init_prob=1.0, recovery_steps=50, fall_bank_size=8)
    assert env.sim.down().all()
    env.set_commands(heading_vector(env), torch.full((2, 2), speed))    # a slow or zero command, nearly met by lying still
    set_velocity(env, torch.zeros(2, 2, 2))
    assert torch.equal(env.steering_reward(), torch.zeros(2, 2, dtype=env.sim.dtype))


def test_steering_needs_a_command():
    with pytest.raises(ValueError, match='reward.steering needs command'):
        make_env(reward={'steering': 1.0})


def test_the_step_pays_steering_and_head_height():
    env = steer_env(reward={'steering': 0.5, 'speed_to_ball': 0.0, 'head_height': 1.0})
    env.set_commands(heading_vector(env), torch.full((2, 2), 2.0))
    _, reward, dones, _ = env.step(torch.zeros(4, ACTION_DIM))
    assert not dones.any()
    lifted = ((env.sim.head_height() - 0.1) / 1.0).clamp(0.0, 1.0)
    want = 0.5 * env.steering_reward() + lifted
    assert torch.allclose(reward.reshape(2, 2), want.float(), atol=1e-5) and (env.steering_reward() > 0.3).all()
    assert torch.allclose(env.task_reward().float(), want.float(), atol=1e-5)


def test_the_statistics_report_how_the_command_is_followed():
    env = steer_env()
    env.pop_stats()
    ahead = heading_vector(env)
    env.set_commands(ahead, torch.tensor([[2.0, 0.0], [3.0, 0.0]]))
    total, miss = 0.0, 0.0
    for _ in range(3):
        env.step(torch.zeros(4, ACTION_DIM))
        total += float(env.steering_reward().sum())
        along = (env.sim.root_velocity()[..., :2] * env.cmd_dir).sum(-1)
        miss += float((env.cmd_speed - along).abs()[:, 0].sum())    # the players told to move
    stats = env.pop_stats()
    assert stats['steering_reward'] == pytest.approx(total / 12, abs=1e-5)
    assert stats['speed_error'] == pytest.approx(miss / 6, abs=1e-5)
    assert math.isnan(make_env().pop_stats()['speed_error']) and make_env().pop_stats()['steering_reward'] == 0.0


# --- the sampler ---------------------------------------------------------------------------------------------

def unit(vector):
    return vector / vector.norm(dim=-1, keepdim=True)


def test_the_sampler_draws_the_mix_the_speeds_and_the_hold_times():
    env = make_env(command=True)
    everyone = torch.ones(2, 2, dtype=torch.bool)
    kinds, speeds, lefts = [], [], []
    for _ in range(1000):
        env._draw_commands(everyone)
        kinds.append(env.cmd_kind.clone())
        speeds.append(env.cmd_speed.clone())
        lefts.append(env.cmd_left.clone())
    kinds, speeds, lefts = torch.stack(kinds).flatten(), torch.stack(speeds).flatten(), torch.stack(lefts).flatten()
    for kind, share in enumerate((0.4, 0.3, 0.15, 0.15)):               # held, ball, player, jitter
        assert abs(float((kinds == kind).float().mean()) - share) < 0.04
    assert abs(float((speeds == 0).float().mean()) - 0.15) < 0.03
    moving = speeds[speeds > 0]
    assert moving.min() >= 0.5 and moving.max() <= 4.0 and moving.max() > 3.5 and moving.min() < 1.0
    assert lefts.min() >= 33 and lefts.max() <= 167 and lefts.min() < 45 and lefts.max() > 155
    assert torch.allclose(env.cmd_dir.norm(dim=-1), torch.ones(2, 2, dtype=env.sim.dtype), atol=1e-6)


def test_a_ball_command_points_at_the_ball_after_every_step():
    env = make_env(command={'mix': {'ball': 1.0}})
    for _ in range(4):
        env.step(torch.zeros(4, ACTION_DIM))
        to_ball = env.sim.ball_position()[:, None, :2] - env.sim.root_position()[..., :2]
        assert torch.allclose(env.cmd_dir, unit(to_ball), atol=1e-5)


def test_a_player_command_points_at_another_player():
    env = make_env(num_actors=8, team_size=2, command={'mix': {'player': 1.0}})
    own = torch.arange(4)[None].expand(2, 4)
    for _ in range(30):
        env._draw_commands(torch.ones(2, 4, dtype=torch.bool))
        assert (env.cmd_other != own).all() and (env.cmd_other >= 0).all() and (env.cmd_other < 4).all()
    assert len(env.cmd_other.unique()) == 4
    env.step(torch.zeros(8, ACTION_DIM))
    roots = env.sim.root_position()[..., :2]
    aimed = torch.gather(roots, 1, env.cmd_other[..., None].expand(-1, -1, 2))
    assert torch.allclose(env.cmd_dir, unit(aimed - roots), atol=1e-5)


def test_a_jitter_command_changes_every_few_steps():
    env = make_env(command={'mix': {'jitter': 1.0}, 'hold_seconds': [100.0, 100.0], 'jitter_steps': 2, 'stop_prob': 0.0})
    changed, paced, steady = [], [], torch.ones(2, 2, dtype=torch.bool)
    for _ in range(5):                                      # zero actions: the players are down soon after
        before, pace = env.cmd_dir.clone(), env.cmd_speed.clone()
        _, _, dones, _ = env.step(torch.zeros(4, ACTION_DIM))
        steady &= ~dones.reshape(2, 2).bool()               # a player put back gets a new command at once
        changed.append((env.cmd_dir != before).any(dim=-1))
        paced.append(env.cmd_speed != pace)
    assert steady.any()
    for player in steady.nonzero().tolist():
        pattern = [bool(step[player[0], player[1]]) for step in changed]
        assert pattern == [False, True, False, True, False]
        assert [bool(step[player[0], player[1]]) for step in paced] == pattern, 'the speed is drawn anew with the direction'


def test_a_held_command_stays_until_its_time_is_up():
    env = make_env(command={'mix': {'held': 1.0}, 'hold_seconds': [0.15, 0.15]})         # 5 steps
    assert (env.cmd_left == 5).all()
    first = env.cmd_dir.clone()
    for step in range(1, 5):
        env.step(torch.zeros(4, ACTION_DIM))
        assert torch.equal(env.cmd_dir, first) and (env.cmd_left == 5 - step).all()
    env.step(torch.zeros(4, ACTION_DIM))
    assert (env.cmd_left == 5).all() and (env.cmd_dir != first).any(dim=-1).all()


def test_a_ball_under_the_player_leaves_the_direction_whole():
    env = make_env(command={'mix': {'ball': 1.0}})
    sim, lay = env.sim, env.sim.layout
    before = env.cmd_dir.clone()
    sim.qpos[:, lay.ball_q:lay.ball_q + 2] = sim.root_position()[:, 0, :2]
    sim.physics.refresh()
    env._aim_commands()
    assert torch.isfinite(env.cmd_dir).all() and torch.allclose(env.cmd_dir.norm(dim=-1), torch.ones(2, 2, dtype=sim.dtype), atol=1e-6)
    assert torch.equal(env.cmd_dir[:, 0], before[:, 0]), 'no direction to take: the old one stays'


def test_a_player_put_back_gets_a_new_command():
    env = make_env(command={'mix': {'held': 1.0}, 'hold_seconds': [5.0, 5.0]})
    sim, lay = env.sim, env.sim.layout
    sim.qpos[0, lay.q_slice[0, 2]] = 0.3                        # the first player of the first match: on the ground
    sim.physics.refresh()
    _, _, dones, _ = env.step(torch.zeros(4, ACTION_DIM))
    assert dones.reshape(2, 2).tolist() == [[1, 0], [0, 0]]
    assert env.cmd_left.tolist() == [[167, 166], [166, 166]]


def test_external_commands_are_left_alone():
    env = make_env(command={'external': True})
    direction = unit(torch.tensor([[[0.6, 0.8], [-1.0, 0.0]], [[0.0, 1.0], [0.8, -0.6]]], dtype=env.sim.dtype))
    env.set_commands(direction, torch.full((2, 2), 1.5))
    for _ in range(30):
        env.step(torch.zeros(4, ACTION_DIM))
    assert torch.equal(env.cmd_dir, direction) and (env.cmd_speed == 1.5).all()


def test_a_restarted_match_has_fresh_commands_and_a_finite_observation():
    env = make_env(command={'mix': {'held': 0.5, 'ball': 0.5}, 'hold_seconds': [5.0, 5.0]})
    env.sim.qvel[0, 0] = float('nan')
    obs, reward, dones, _ = env.step(torch.zeros(4, ACTION_DIM))
    assert env.sim.diverged == 1 and dones.reshape(2, 2)[0].all()
    assert torch.isfinite(obs).all() and torch.isfinite(reward).all() and torch.isfinite(env.cmd_dir).all()
    assert env.cmd_left.tolist() == [[167, 167], [166, 166]]


# --- carrying a ball-chasing policy over ---------------------------------------------------------------------

def fake_checkpoint(path, inputs=265, hidden=16):
    """A checkpoint with the names and shapes rl_games gives a humanoid soccer policy, small and random."""
    generator = torch.Generator().manual_seed(0)
    r = lambda *shape: torch.randn(*shape, generator=generator)
    model = {'value_mean_std.running_mean': r(1), 'value_mean_std.running_var': r(1).abs(), 'value_mean_std.count': torch.tensor(5e9),
             'running_mean_std.running_mean': r(inputs), 'running_mean_std.running_var': r(inputs).abs() + 0.1,
             'running_mean_std.count': torch.tensor(5e9), 'a2c_network.sigma': r(56)}
    for net in ('actor_mlp', 'critic_mlp'):
        model[f'a2c_network.{net}.0.weight'], model[f'a2c_network.{net}.0.bias'] = r(hidden, inputs), r(hidden)
    model['a2c_network.mu.weight'], model['a2c_network.mu.bias'] = r(56, hidden), r(56)
    moments = lambda tensor: {'step': torch.tensor(9.0), 'exp_avg': r(*tensor.shape), 'exp_avg_sq': r(*tensor.shape).abs()}
    optimizer = {'state': {i + 1: moments(model[name]) for i, name in enumerate(
        ('a2c_network.actor_mlp.0.weight', 'a2c_network.actor_mlp.0.bias', 'a2c_network.critic_mlp.0.weight', 'a2c_network.mu.weight'))},
                 'param_groups': [{'lr': 5e-5, 'params': [0, 1, 2, 3, 4]}]}
    state = {'model': model, 'optimizer': optimizer, 'frame': 3_000_000_000, 'epoch': 12000, 'last_mean_rewards': 542.0,
             'env_state': {'recovery_assist': 0.5, 'assist_step': 10},
             'amp': {'disc': {'layers.0.weight': r(4, 1400)}, 'disc_obs_norm': {'running_mean': r(1400), 'count': torch.tensor(5e9)}}}
    torch.save(state, path)
    return state


def first_layer(model, net, obs):
    mean, var = model['running_mean_std.running_mean'], model['running_mean_std.running_var']
    normal = ((obs - mean) / torch.sqrt(var + 1e-5)).clamp(-5.0, 5.0)
    return normal @ model[f'a2c_network.{net}.0.weight'].T + model[f'a2c_network.{net}.0.bias']


def test_to_command_keeps_the_policy_of_a_ball_at_the_target(tmp_path):
    from rl_games.envs.dmc_soccer_humanoid_tools import to_command
    old = fake_checkpoint(tmp_path / 'old.pth')['model']
    report = to_command(str(tmp_path / 'old.pth'), str(tmp_path / 'new.pth'), count=1000)
    assert report['inputs'] == BODY + CMD and report['new_columns'] == 1
    state = torch.load(tmp_path / 'new.pth', weights_only=False)
    new = state['model']
    assert new['running_mean_std.running_mean'].shape == (BODY + CMD,) and new['a2c_network.critic_mlp.0.weight'].shape == (16, BODY + CMD)
    obs = old['running_mean_std.running_mean'].repeat(8, 1)             # what the command policy no longer sees: at its mean
    obs[:, :BODY + CMD - 1] = 3.0 * torch.randn(8, BODY + CMD - 1, generator=torch.Generator().manual_seed(1))     # the body, then the ball
    for speed in (0.0, 3.3):
        seen = torch.cat([obs[:, :BODY + CMD - 1], torch.full((8, 1), speed)], dim=1)
        for net in ('actor_mlp', 'critic_mlp'):
            assert torch.allclose(first_layer(new, net, seen), first_layer(old, net, obs), rtol=1e-4, atol=1e-3)
    assert float(new['running_mean_std.running_mean'][-1]) == 2.0 and float(new['running_mean_std.running_var'][-1]) == 1.5
    assert torch.equal(new['a2c_network.mu.weight'], old['a2c_network.mu.weight'])


def test_to_command_resets_what_belongs_to_the_old_run(tmp_path):
    from rl_games.envs.dmc_soccer_humanoid_tools import to_command
    old = fake_checkpoint(tmp_path / 'old.pth')
    to_command(str(tmp_path / 'old.pth'), str(tmp_path / 'new.pth'), count=1000)
    state = torch.load(tmp_path / 'new.pth', weights_only=False)
    assert state['frame'] == 0 and state['epoch'] == 0 and state['env_state'] is None and state['last_mean_rewards'] < -1e8
    for name in ('running_mean_std.count', 'value_mean_std.count'):
        assert float(state['model'][name]) == 1000.0
    assert float(state['amp']['disc_obs_norm']['count']) == 1000.0
    assert torch.equal(state['amp']['disc']['layers.0.weight'], old['amp']['disc']['layers.0.weight'])
    moments, before = state['optimizer']['state'], old['optimizer']['state']
    for index in (1, 3):                                                # the two first layers
        for key in ('exp_avg', 'exp_avg_sq'):
            assert moments[index][key].shape == (16, BODY + CMD)
            assert torch.equal(moments[index][key][:, :BODY + CMD - 1], before[index][key][:, :BODY + CMD - 1])
            assert (moments[index][key][:, -1] == 0).all()
    assert torch.equal(moments[2]['exp_avg'], before[2]['exp_avg']) and torch.equal(moments[4]['exp_avg'], before[4]['exp_avg'])


def test_to_command_refuses_what_is_not_a_humanoid_soccer_policy(tmp_path):
    from rl_games.envs.dmc_soccer_humanoid_tools import to_command
    fake_checkpoint(tmp_path / 'other.pth', inputs=100)
    with pytest.raises(ValueError, match='265 inputs'):
        to_command(str(tmp_path / 'other.pth'), str(tmp_path / 'new.pth'))
    assert not (tmp_path / 'new.pth').exists()
    fake_checkpoint(tmp_path / 'old.pth')
    with pytest.raises(ValueError, match='same file'):
        to_command(str(tmp_path / 'old.pth'), str(tmp_path / 'old.pth'))


# --- solid players, and the measures -------------------------------------------------------------------------

def test_solid_players_are_placed_a_lying_body_apart():
    from rl_games.envs.dmc_soccer_humanoid_sim import HumanoidSoccerSim
    sim = HumanoidSoccerSim(32, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3, disable_walker_contacts=False)
    nearest = []
    for _ in range(12):
        sim.reset()
        roots = sim.root_position()[..., :2]
        nearest.append(float((roots[:, 0] - roots[:, 1]).norm(dim=-1).min()))
    assert min(nearest) >= 2.0


def test_two_a_side_with_solid_players_steps():
    env = make_env(num_actors=8, team_size=2, disable_walker_contacts=False, command=True)
    obs = env.reset()
    for _ in range(5):
        obs, reward, _, _ = env.step(torch.zeros(8, ACTION_DIM))
        assert obs.shape == (8, BODY + CMD) and torch.isfinite(obs).all() and torch.isfinite(reward).all()


def follow_env(**kwargs):
    return make_env(**{**dict(command={'external': True}, recovery_episode_prob=1.0, recovery_steps=100000, episode_seconds=1000.0), **kwargs})


def test_measure_follow_scores_a_perfect_follower(monkeypatch):
    from rl_games.envs.dmc_soccer_humanoid_tools import measure_follow
    env = follow_env()
    sim = env.sim
    still = lambda obs, deterministic: torch.zeros(4, ACTION_DIM)

    def commanded():                                    # the velocity a perfect follower would have
        velocity = torch.zeros(2, 2, 3, dtype=sim.dtype)
        velocity[..., :2] = env.cmd_speed[..., None] * env.cmd_dir
        return velocity

    monkeypatch.setattr(sim, 'root_velocity', commanded)
    monkeypatch.setattr(sim, 'head_height', lambda: torch.full((2, 2), 1.5, dtype=sim.dtype))
    result = measure_follow(env, still, speeds=(1.0, 3.0))
    assert result['speed_1'] == pytest.approx(1.0, abs=1e-6) and result['speed_3'] == pytest.approx(3.0, abs=1e-6)
    assert result['within_20deg_1'] == 1.0 and result['within_20deg_3'] == 1.0 and result['counted_3'] == 1.0
    assert result['stop_speed'] == pytest.approx(0.0, abs=1e-6) and result['stop_standing'] == 1.0


def test_measure_follow_scores_a_body_that_collapses():
    from rl_games.envs.dmc_soccer_humanoid_tools import measure_follow
    result = measure_follow(follow_env(), lambda obs, deterministic: torch.zeros(4, ACTION_DIM), speeds=(3.0,))
    assert abs(result['speed_3']) < 0.5 and result['within_20deg_3'] < 1.0 and result['stop_standing'] == 0.0
    assert set(result) == {'speed_3', 'within_20deg_3', 'counted_3', 'stop_speed', 'stop_standing', 'stop_counted'}


def test_measure_follow_needs_external_commands():
    from rl_games.envs.dmc_soccer_humanoid_tools import measure_follow
    with pytest.raises(ValueError, match='external'):
        measure_follow(make_env(command=True), None)


def test_at_ball_commands_keep_the_other_settings():
    from rl_games.envs.dmc_soccer_humanoid_tools import AT_BALL, command_with
    assert command_with({'env_config': {'command': {'target_distance': 4.0, 'stop_prob': 0.5}}}, **AT_BALL) == {
        'target_distance': 4.0, 'mix': {'ball': 1.0}, 'speed': [3.0, 3.0], 'stop_prob': 0.0}
    assert command_with({'env_config': {'command': True}}, external=True) == {'external': True}
    with pytest.raises(ValueError, match='has no command'):
        command_with({'env_config': {}}, **AT_BALL)


def test_the_get_up_measure_runs_on_a_command_env():
    from rl_games.envs.dmc_soccer_humanoid_tools import measure_getup
    env = make_env(command=True, fall_init_prob=1.0, recovery_steps=400, episode_seconds=12.0, fall_bank_size=8)
    result = measure_getup(env, lambda obs, deterministic: torch.zeros(4, ACTION_DIM), seconds=1.0, stand_from=0.5)
    assert result['standing'] == 0.0


def test_the_command_config_builds_the_body_it_describes():
    import yaml
    path = os.path.join(os.path.dirname(__file__), '..', 'rl_games', 'configs', 'dm_control', 'humanoid_soccer_command_amp.yaml')
    with open(path) as stream:
        config = yaml.safe_load(stream)['params']['config']
    env = HumanoidSoccer('humanoid', 4, **{**config['env_config'], 'physics': 'mujoco', 'device': 'cpu', 'pitch_grid': 1,
                                           'report': False, 'fall_bank_size': 8, 'njmax': None, 'nconmax': None})
    assert env.reset().shape == (4, BODY + CMD) and env.sim.walker_contacts and env.sim.ball_reach_radius == 0
    assert env.reward_config['steering'] == 1.0 and env.reward_config['speed_to_ball'] == 0.0 and not env.command['external']
    assert len(env.motion.names) == 115 and len(env.demo_motion.names) == 7


# --- found when the get-up policy was carried over ------------------------------------------------------------

def _collide(model, a, b):
    """MuJoCo's rule for whether two geoms can touch."""
    return bool((model.geom_contype[a] & model.geom_conaffinity[b]) or (model.geom_contype[b] & model.geom_conaffinity[a]))


def test_players_can_be_solid_to_each_other_and_not_to_themselves():
    import mujoco
    from rl_games.envs.dmc_soccer_humanoid_sim import HumanoidSoccerSim
    sim = HumanoidSoccerSim(1, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3, team_size=2, disable_walker_contacts=False,
                            self_contacts=False)
    model, lay = sim.mj_model, sim.layout
    owner = model.body_rootid[model.geom_bodyid]                        # the top body each geom hangs from
    roots = [int(model.body_rootid[int(body)]) for body in lay.root_body]
    limbs = [[g for g in range(model.ngeom) if owner[g] == root and (model.geom_contype[g] or model.geom_conaffinity[g])] for root in roots]
    assert all(len(geoms) > 10 for geoms in limbs)
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ground') if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ground') >= 0 else None
    for p, geoms in enumerate(limbs):
        assert not any(_collide(model, a, b) for a in geoms for b in geoms), 'a body does not touch itself'
        assert all(_collide(model, a, lay.ball_geom) for a in geoms), 'it touches the ball'
        for q, others in enumerate(limbs):
            if q != p:
                assert all(_collide(model, a, b) for a in geoms for b in others), 'and every other player'
    planes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE and model.geom_contype[g]]
    assert planes and all(_collide(model, limbs[0][0], g) for g in planes[:1]), 'and the ground'
    # and so in the physics: one player put where another stands is held off by it
    sim.qpos[0, lay.q_slice[1, :2]] = sim.qpos[0, lay.q_slice[0, :2]] + 0.2
    sim.physics.refresh()
    data = sim.physics.datas[0]
    pairs = {(int(owner[c.geom1]), int(owner[c.geom2])) for c in data.contact[:data.ncon]}
    assert (roots[0], roots[1]) in pairs or (roots[1], roots[0]) in pairs
    assert not any(a == b and a in roots for a, b in pairs)


def test_with_self_contacts_a_body_touches_itself_as_in_dm_control():
    from rl_games.envs.dmc_soccer_humanoid_sim import HumanoidSoccerSim
    sim = HumanoidSoccerSim(1, motion=MOTION, physics='mujoco', pitch_grid=1, seed=3, disable_walker_contacts=False)
    model = sim.mj_model
    owner = model.body_rootid[model.geom_bodyid]
    root = int(model.body_rootid[int(sim.layout.root_body[0])])
    geoms = [g for g in range(model.ngeom) if owner[g] == root and model.geom_contype[g]]
    assert any(_collide(model, a, b) for a in geoms for b in geoms if a != b)
    with pytest.raises(ValueError, match='self_contacts: False needs the players solid'):
        HumanoidSoccerSim(1, motion=MOTION, physics='mujoco', pitch_grid=1, self_contacts=False)


def test_the_action_centre_can_come_from_other_clips_than_the_starts():
    fast = {'subjects': ('009', '016'), 'min_mean_speed': 2.0}
    wide = {'subjects': ('009', '016'), 'min_mean_speed': 0.7}
    runner = make_env(motion=fast, action_center='mean_pose')
    walker = make_env(motion=wide, action_center='mean_pose')
    kept = make_env(motion=wide, action_center='mean_pose', action_center_motion=fast)
    assert len(walker.motion.names) > len(runner.motion.names) == len(kept.motion.names) - (len(walker.motion.names) - len(runner.motion.names))
    assert not torch.allclose(walker.action_center, runner.action_center, atol=1e-3)
    assert torch.equal(kept.action_center, runner.action_center)
    with pytest.raises(ValueError, match='action_center_motion needs action_center: mean_pose'):
        make_env(action_center_motion=fast)


# --- from the review ------------------------------------------------------------------------------------------

def test_a_step_is_paid_by_the_command_it_was_taken_under():
    env = make_env(command={'mix': {'held': 1.0}, 'hold_seconds': [0.03, 0.03], 'stop_prob': 0.0},        # a new command every step
                   reward={'steering': 1.0, 'speed_to_ball': 0.0})
    direction, speed = env.cmd_dir.clone(), env.cmd_speed.clone()
    _, reward, dones, _ = env.step(torch.zeros(4, ACTION_DIM))
    assert not dones.any() and (env.cmd_dir != direction).any(dim=-1).all()
    new = env.steering_reward()
    env.cmd_dir, env.cmd_speed = direction, speed
    old = env.steering_reward()
    assert not torch.allclose(old, new, atol=1e-3)
    assert torch.allclose(reward.reshape(2, 2), old.float(), atol=1e-5)
    stats = env.pop_stats()
    assert stats['steering_reward'] * stats['agent_steps'] == pytest.approx(float(old.sum()), abs=1e-4)


def test_measure_follow_leaves_out_a_player_that_leaves_the_field(monkeypatch):
    from rl_games.envs.dmc_soccer_humanoid_tools import measure_follow
    env = follow_env()
    sim = env.sim
    real_position = sim.root_position

    def commanded():                                    # everyone follows, but the first player of the first match stands
        velocity = torch.zeros(2, 2, 3, dtype=sim.dtype)
        velocity[..., :2] = env.cmd_speed[..., None] * env.cmd_dir
        velocity[0, 0] = 0.0
        return velocity

    def position():                                     # ... beyond the lines
        where = real_position().clone()
        where[0, 0, 0] = 1000.0
        return where

    monkeypatch.setattr(sim, 'root_velocity', commanded)
    monkeypatch.setattr(sim, 'root_position', position)
    monkeypatch.setattr(sim, 'head_height', lambda: torch.full((2, 2), 1.5, dtype=sim.dtype))
    result = measure_follow(env, lambda obs, deterministic: torch.zeros(4, ACTION_DIM), speeds=(3.0,))
    assert result['counted_3'] == 0.75 and result['speed_3'] == pytest.approx(3.0, abs=1e-6) and result['within_20deg_3'] == 1.0


def test_follow_measures_on_a_pitch_nobody_runs_out_of(monkeypatch):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    seen = {}
    monkeypatch.setattr(tools, '_params', lambda path: {'config': {'env_config': {'command': True, 'pitch_scale': 1.0}}})
    monkeypatch.setattr(tools, 'make_env', lambda params, players, **kwargs: seen.update(kwargs))
    monkeypatch.setattr(tools, 'load_player', lambda *a: None)
    monkeypatch.setattr(tools, 'measure_follow', lambda *a, **k: {})
    tools.follow('config.yaml', 'checkpoint.pth')
    assert seen['pitch_scale'] == 3.0 and seen['command'] == {'external': True} and seen['fall_init_prob'] == 0.0


def test_a_measure_reports_what_the_physics_dropped():
    from rl_games.envs.dmc_soccer_humanoid_tools import measure
    env = make_env(command=True)
    result = measure(env, lambda obs, deterministic: torch.zeros(4, ACTION_DIM), 0.09)
    assert result['matches_restarted'] == 0 and result['matches_overflowed'] == 0
    env.sim.physics.overflow_flags = {'nefc': 1, 'broadphase': 2}     # the CPU physics never overflows: stand in for the GPU's flags
    env.sim.physics.overflow[0] = 1
    assert measure(env, lambda obs, deterministic: torch.zeros(4, ACTION_DIM), 0.0)['matches_overflowed'] == 1


def test_another_team_size_on_the_command_line_scales_the_room_of_a_match(monkeypatch):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    seen = {}
    monkeypatch.setattr(tools, '_params', lambda path: {'config': {'env_config': {'command': True, 'team_size': 1, 'njmax': 500, 'nconmax': 96}}})
    monkeypatch.setattr(tools, 'evaluate', lambda *args, **kwargs: seen.update(kwargs) or {})
    tools.main(['evaluate', '--config', 'c.yaml', '--checkpoint', 'k.pth', '--team-size', '2', '--at-ball', '--standing-starts'])
    assert seen['team_size'] == 2 and seen['njmax'] == 1000 and seen['nconmax'] == 192
    assert seen['command']['mix'] == {'ball': 1.0} and seen['fall_init_prob'] == 0.0 and seen['demo_init_prob'] == 0.0


# --- from the mid-run measures: walls nobody sees, and both players at the ball -------------------------------

def test_a_command_that_heads_for_a_wall_is_drawn_anew():
    env = make_env(command={'mix': {'held': 1.0}, 'hold_seconds': [5.0, 5.0], 'wall_margin': 1.0})
    sim, lay = env.sim, env.sim.layout
    half = sim.bank_field[sim.pitch][:, :2]
    sim.qpos[0, lay.q_slice[0, 0]] = half[0, 0] - 0.5                  # half a metre inside the line, the wall 1.7 m ahead
    sim.qpos[0, lay.q_slice[0, 1]] = 0.0
    sim.qpos[1, lay.q_slice[1, 1]] = -(half[1, 1] - 0.5)
    sim.physics.refresh()
    env.cmd_dir[0, 0] = torch.tensor([1.0, 0.0], dtype=sim.dtype)       # out over the line
    env.cmd_dir[1, 1] = torch.tensor([0.0, 1.0], dtype=sim.dtype)       # near a line too, but heading back in
    kept = env.cmd_dir[1, 1].clone()
    env.step(torch.zeros(4, ACTION_DIM))
    assert env.cmd_left[0, 0] == 167 and env.cmd_dir[0, 0, 0] < 0, 'turned back into the pitch, with a fresh hold time'
    assert env.cmd_left[1, 1] == 166 and torch.equal(env.cmd_dir[1, 1], kept)


def test_without_a_wall_margin_the_command_stands():
    env = make_env(command={'mix': {'held': 1.0}, 'hold_seconds': [5.0, 5.0]})
    sim, lay = env.sim, env.sim.layout
    sim.qpos[0, lay.q_slice[0, 0]] = sim.bank_field[sim.pitch][0, 0] - 0.5
    sim.physics.refresh()
    env.cmd_dir[0, 0] = torch.tensor([1.0, 0.0], dtype=sim.dtype)
    env.step(torch.zeros(4, ACTION_DIM))
    assert env.cmd_left[0, 0] == 166 and env.cmd_dir[0, 0, 0] == 1.0


def test_a_ball_command_can_take_the_whole_match_along():
    env = make_env(num_actors=32, team_size=2, command={'mix': {'ball': 0.3, 'held': 0.7}, 'ball_together': 1.0})
    env._draw_commands(torch.ones(8, 4, dtype=torch.bool))
    ball = env.cmd_kind == 1
    assert ball.any() and (~ball).any()
    assert (ball.all(dim=1) | ~ball.any(dim=1)).all(), 'one for the ball, all for the ball'
    together = ball.all(dim=1)
    assert (env.cmd_left[together] == env.cmd_left[together][:, :1]).all(), 'and for as long'
    # a later draw of one player's takes along those whose commands were not up
    env.cmd_kind[:] = 0
    env.cmd_left[:] = 50
    one = torch.zeros(8, 4, dtype=torch.bool)
    one[:, 0] = True
    env._draw_commands(one)
    drew_ball = env.cmd_kind[:, 0] == 1
    assert drew_ball.any() and (env.cmd_kind[drew_ball] == 1).all() and (env.cmd_kind[~drew_ball][:, 1:] == 0).all()
    assert (env.cmd_left[~drew_ball][:, 1:] == 50).all()


def test_by_default_each_player_draws_for_itself():
    env = make_env(num_actors=32, team_size=2, command={'mix': {'ball': 0.3, 'held': 0.7}})
    env._draw_commands(torch.ones(8, 4, dtype=torch.bool))
    ball = env.cmd_kind == 1
    assert (ball.any(dim=1) & ~ball.all(dim=1)).any()
    for bad in ({'ball_together': 1.5}, {'wall_margin': -1.0}):
        with pytest.raises(ValueError, match='command'):
            make_env(command=bad)


def test_a_video_of_another_team_size_has_that_many_players(monkeypatch):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    seen = {}

    def stop(params, players, **kwargs):
        seen.update(players=players, **kwargs)
        raise RuntimeError('far enough')

    monkeypatch.setattr(tools, '_params', lambda path: {'config': {'env_config': {'command': True, 'team_size': 1}}})
    monkeypatch.setattr(tools, 'make_env', stop)
    with pytest.raises(RuntimeError, match='far enough'):
        tools.video('c.yaml', 'k.pth', 'out.mp4', team_size=2)
    assert seen['players'] == 4 and seen['team_size'] == 2
    assert seen['episode_seconds'] > 20.0, 'nobody times out, and is placed anew, on the last frame'


# --- nobody put back: what the game will be like ---------------------------------------------------------------

def _recorded(monkeypatch, name):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    seen = {}
    env_config = {'command': True, 'team_size': 1, 'njmax': 500, 'nconmax': 96}
    monkeypatch.setattr(tools, '_params', lambda path: {'config': {'env_config': dict(env_config)}})
    monkeypatch.setattr(tools, 'command_with', lambda config, **changes: changes)
    monkeypatch.setattr(tools, name, lambda *args, **kwargs: seen.update(args=args, **kwargs) or {})
    return tools, seen


def test_left_alone_takes_the_flags_of_evaluate(monkeypatch):
    tools, seen = _recorded(monkeypatch, 'left_alone')
    tools.main(['left_alone', '--config', 'c.yaml', '--checkpoint', 'k.pth', '--at-ball', '--team-size', '2'])
    assert seen['team_size'] == 2 and seen['njmax'] == 1000 and seen['nconmax'] == 192
    assert seen['command'] == tools.AT_BALL


def test_a_video_can_leave_the_fallen_where_they_lie(monkeypatch):
    tools, seen = _recorded(monkeypatch, 'video')
    tools.main(['video', '--config', 'c.yaml', '--checkpoint', 'k.pth', '--left-alone', '--seconds', '30'])
    assert seen['recovery_episode_prob'] == 1.0 and seen['recovery_steps'] >= 1100 and seen['fall_init_prob'] == 0.0
    seen.clear()
    tools.main(['video', '--config', 'c.yaml', '--checkpoint', 'k.pth'])
    assert 'recovery_episode_prob' not in seen, 'as in training unless asked'
