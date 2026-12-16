"""G1 soccer on mjlab as an rl_games environment for `amp_continuous`."""
import os
import subprocess
import sys

import pytest
import torch
import yaml


def test_main_venv_import():
    """rl_games must import where mjlab is missing or old: nothing of mjlab is imported at module level."""
    code = ("import sys; sys.modules['mjlab'] = None; "
            "import rl_games.common.env_configurations as e, rl_games.common.vecenv as v; "
            "assert 'mjlab_soccer' in e.configurations and 'MJLAB_SOCCER' in v.vecenv_config")
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))
    assert done.returncode == 0, done.stderr[-600:]


mjlab = pytest.importorskip('mjlab')
from importlib.metadata import version
if tuple(int(v) for v in version('mjlab').split('.')[:2]) < (1, 6):
    pytest.skip('the G1 soccer task needs mjlab 1.6 or newer', allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip('the G1 soccer game runs on the GPU', allow_module_level=True)

from rl_games.envs import mjlab_soccer_vecenv as ve
from rl_games.envs.mjlab_soccer import env_cfg as ec
from rl_games.envs.mjlab_soccer import game as gm
from rl_games.envs.mjlab_soccer import motion as mo

if not os.path.isdir(mo.DEFAULT_DIRECTORY):
    pytest.skip(f'no LAFAN1 G1 clips in {mo.DEFAULT_DIRECTORY}', allow_module_level=True)

QUIET = dict(randomize=False, noise=False, pushes=False, report=0, seed=3)
CONFIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'rl_games/configs/mjlab/g1_soccer_controller_amp.yaml')


@pytest.fixture(scope='module')
def solo():
    return ve.MjlabSoccerVecEnv('mjlab_soccer', 8, team_size=0, **QUIET)


@pytest.fixture(scope='module')
def four():
    return ve.MjlabSoccerVecEnv('mjlab_soccer', 32, team_size=2, episode_seconds=0.2, **QUIET)


def test_shapes_and_spaces(solo, four):
    for env, players in ((solo, 1), (four, 4)):
        actors, width = env.num_actors, ec.PROPRIO_DIM + gm.game_dim(players)
        obs = env.reset()
        assert obs['obs'].shape == (actors, width) and obs['states'].shape == (actors, width + gm.PRIVILEGED_DIM)
        info = env.get_env_info()
        assert info['observation_space'].shape == (width,) and info['state_space'].shape == (width + gm.PRIVILEGED_DIM,)
        assert info['action_space'].shape == (mo.JOINTS,) and info['action_space'].high.max() == 1.0
        assert info['disc_obs_space'].shape == (10 * mo.AMP_FRAME_DIM,) and info['autoreset_mode'] == 'same_step'
        obs, reward, dones, infos = env.step(torch.zeros(actors, mo.JOINTS, device='cuda'))
        assert reward.shape == (actors,) and dones.shape == (actors,) and infos['disc_obs'].shape == (actors, 860)
        assert torch.isfinite(obs['obs']).all() and torch.isfinite(infos['disc_obs']).all()
    with pytest.raises(ValueError, match='num_actors'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 30, team_size=2, **QUIET)


def test_players_of_a_scene_are_neighbouring_actors(four):
    obs = four.reset()
    game = four.game.observe()                                      # (N, P, G)
    assert torch.equal(obs['obs'][:, ec.PROPRIO_DIM:], game.reshape(four.num_actors, -1))
    assert torch.equal(obs['obs'][:4, ec.PROPRIO_DIM:ec.PROPRIO_DIM + 3], game[0, :, :3]), 'actors 0 to 3 are scene 0'


def test_disc_obs_is_the_last_ten_frames(solo):
    solo.reset()
    for _ in range(12):
        _, _, dones, infos = solo.step(torch.zeros(8, mo.JOINTS, device='cuda'))
    assert not dones.any()
    frames = solo.game.amp_frames().reshape(8, -1)
    assert torch.equal(infos['disc_obs'][:, -mo.AMP_FRAME_DIM:], frames)
    older = infos['disc_obs'][:, :-mo.AMP_FRAME_DIM]
    _, _, _, infos = solo.step(torch.zeros(8, mo.JOINTS, device='cuda'))
    assert torch.equal(infos['disc_obs'][:, :-2 * mo.AMP_FRAME_DIM], older[:, mo.AMP_FRAME_DIM:]), 'the window moves by one frame'


def test_a_new_match_never_sees_the_old_one(four):
    four.reset()
    four.env.episode_length_buf[:] = 0
    seen = []
    for _ in range(12):                                             # matches of 0.2 s: 10 steps
        before = four.history.clone()
        _, _, dones, infos = four.step(torch.zeros(32, mo.JOINTS, device='cuda'))
        seen.append(bool(dones.any()))
        if dones.any():
            assert dones.all() and (infos['time_outs'] == 1).all(), 'every reset is a time-out: the value bootstraps'
            assert torch.equal(infos['disc_obs'], before.reshape(32, -1)), 'the step that ends a match shows its last full window'
            window = four.history.reshape(32, 10, mo.AMP_FRAME_DIM)
            assert torch.equal(window[:, -1], four.game.amp_frames().reshape(32, -1))
            started = four.game.spawn_index.reshape(32)
            on_clip = started >= 0
            assert torch.equal(window[on_clip, 0], four.motion.frames[started[on_clip] - 9]), 'a clip start has the clip behind it'
            assert torch.equal(window[~on_clip, 0], window[~on_clip, -1]), 'any other start has only itself'
    assert seen.count(True) == 1


def test_demo_windows_come_from_both_sets(solo):
    demo = solo.fetch_disc_obs_demo(1000)
    assert demo.shape == (1000, 860) and torch.isfinite(demo).all()
    low = (demo[:, -mo.AMP_FRAME_DIM] < gm.DOWN_HEIGHT).float().mean()        # the root height of the last frame
    assert 0.05 < low < 0.3, '30% of the windows are from the get-up clips, which lie down 40% of the time'


def test_assist_fades():
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, assist={'start': 0.5, 'steps': 10}, **QUIET)
    env.reset()
    assert env.assist_strength() == 0.5
    for _ in range(5):
        env.step(torch.zeros(4, mo.JOINTS, device='cuda'))
    assert env.assist_strength() == pytest.approx(0.25)
    for _ in range(8):
        env.step(torch.zeros(4, mo.JOINTS, device='cuda'))
    assert env.assist_strength() == 0.0


def test_actions_are_clamped_and_reach_what_the_clips_show(solo):
    from mjlab.asset_zoo.robots import G1_ACTION_SCALE
    from mjlab.utils.lab_api.string import resolve_matching_names_values
    solo.reset()
    solo.step(torch.full((8, mo.JOINTS), 7.0, device='cuda'))
    assert torch.equal(solo.game.actions(), torch.ones(8, 1, mo.JOINTS, device='cuda')), 'the policy acts in [-1, 1]'
    entity = solo.game.players[0]
    term = solo.env.action_manager.get_term(solo.names[0])
    reach = (term.scale + torch.zeros(8, mo.JOINTS, device='cuda'))[0]             # what an action of 1 is, in rad
    assert torch.allclose(term._processed_actions[0], entity.data.default_joint_pos[0] + reach, atol=1e-5)
    names = list(entity.joint_names)
    _, _, torque_reach = resolve_matching_names_values(G1_ACTION_SCALE, names)
    assert (reach >= 4 * torch.tensor(torque_reach, device='cuda') - 0.02).all(), 'full torque from the standing pose'
    for set_name in ('locomotion', 'get_up'):
        frames = solo.motion.joint_pos[solo.motion.set_of == solo.motion.set_names.index(set_name)]
        inside = ((frames - entity.data.default_joint_pos[0]).abs() <= reach / 1.1).all(dim=-1).float().mean()
        assert inside > 0.995, f'{set_name}: {inside:.3f} of the clip frames are poses the policy can ask for'


def test_env_state_carries_the_assist_across_a_resume():
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, assist={'start': 0.5, 'steps': 10}, **QUIET)
    env.reset()
    for _ in range(5):
        env.step(torch.zeros(4, mo.JOINTS, device='cuda'))
    state = env.get_env_state()
    assert state == {'steps': 5}
    env._steps = 0
    assert env.assist_strength() == 0.5
    env.set_env_state(state)
    assert env.assist_strength() == pytest.approx(0.25)
    env.set_env_state(None)
    assert env.assist_strength() == pytest.approx(0.25), 'a checkpoint without env state changes nothing'


def test_stats_count_falls_and_report(solo, capsys):
    solo.reset()
    solo.pop_stats()
    for _ in range(150):
        solo.step(torch.zeros(8, mo.JOINTS, device='cuda'))
    stats = solo.pop_stats()
    assert stats['player_steps'] == 8 * 150 and stats['falls'] >= 1 and 0.0 < stats['upright_fraction'] < 1.0
    folded = {'concede', 'ball_to_own_goal'}        # a conceded goal is in the term `goal`, the ball's way home in `ball_to_goal`
    assert set(stats['terms']) == set(gm.REWARD_DEFAULTS) - {'scale', 'face_ball', 'floor_grace', 'per_player'} - folded
    assert -6.0 < stats['speed_forward'] < 6.0 and 'forward' in solo.report_line(stats)
    upright_seconds = stats['upright_fraction'] * stats['player_steps'] * solo.step_dt
    assert stats['upright_seconds_per_fall'] == pytest.approx(upright_seconds / stats['falls'])
    assert stats['upright_seconds_per_fall'] < stats['seconds_between_falls'], 'time on the floor is not time between falls'
    assert stats['balls_out'] == 0
    assert 'upright between falls' in solo.report_line(stats)


def test_fall_events_follow_a_height_trace():
    """A fall is a pelvis going under 0.45 m; a get-up is a pelvis that was down coming above 0.6 m."""
    heights = [0.76, 0.5, 0.4, 0.3, 0.5, 0.65, 0.76, 0.4]
    prev = was = torch.zeros(1, dtype=torch.bool)
    live = torch.ones(1, dtype=torch.bool)
    falls, get_ups = [], []
    for height in heights:
        fell, got_up, prev, was = ve.fall_events(torch.tensor([height]), prev, was, live, 0.45, 0.6)
        falls.append(bool(fell)), get_ups.append(bool(got_up))
    assert falls == [False, False, True, False, False, False, False, True]
    assert get_ups == [False, False, False, False, False, True, False, False]
    # a scene that started anew counts nothing; its player is down or not as it was placed
    fell, got_up, prev, was = ve.fall_events(torch.tensor([0.3]), torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool), ~live, 0.45, 0.6)
    assert not fell and not got_up and prev and was
    fell, got_up, prev, was = ve.fall_events(torch.tensor([0.7]), prev, was, live, 0.45, 0.6)
    assert not fell and got_up


def test_unknown_setting_raises():
    with pytest.raises(ValueError, match='unknown'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, recovery_episode_prob=0.2)


@pytest.mark.parametrize('team_size', [0, 2])
def test_config_builds_and_trains_two_epochs(tmp_path, team_size):
    from rl_games.torch_runner import Runner
    with open(CONFIG) as handle:
        config = yaml.safe_load(handle)
    cfg = config['params']['config']
    if team_size:
        cfg['env_config']['team_size'] = team_size          # rl_games trains on four G1s a scene too (the next stage)
    else:
        assert cfg['env_config']['team_size'] == 0
    assert cfg['env_name'] == 'mjlab_soccer' and cfg['gamma'] == 0.995
    assert cfg['amp']['task_reward_weight'] == 1.0 and cfg['amp']['disc_reward_weight'] == 0.3
    assert cfg['env_config']['reward']['face_ball'] == 1.0 and cfg['env_config']['reward']['face'] == 0.5
    assert cfg['env_config']['spawn'] == {'lying': 0.3, 'get_up': 0.2, 'ball_ahead': 0.8}
    assert cfg['amp']['restore_warmup_epochs'] == 60
    assert cfg['env_config']['motion'] == {'min_forward_speed': {'locomotion': 0.3}, 'min_upright_speed': {'get_up': 0.3}}
    assert cfg['env_config']['reward']['upright'] == 1.5
    assert cfg['central_value_config']['network']['central_value'], 'the critic sees the privileged state'
    cfg['central_value_config']['minibatch_size'] = 512
    cfg.update(num_actors=64, minibatch_size=512, max_epochs=2, max_frames=10 ** 9, train_dir=str(tmp_path), games_to_track=16, save_frequency=1)
    cfg['amp'].update(disc_minibatch_size=256, disc_buffer_size=4096, disc_replay_samples=64)
    cfg['env_config'].update(report=0)
    runner = Runner()
    runner.load(config)
    runner.reset()
    runner.run({'train': True, 'play': False})
    saved = [name for _, _, files in os.walk(tmp_path) for name in files if name.endswith('.pth')]
    assert saved, 'a checkpoint was written'


# --- the league: the away team is played inside the env ---------------------------------------------------------

def constant_checkpoint(path, width, value):
    """An actor checkpoint that plays `value` at every joint whatever it sees."""
    model = {'running_mean_std.running_mean': torch.zeros(width), 'running_mean_std.running_var': torch.ones(width),
             'a2c_network.actor_mlp.0.weight': torch.zeros(4, width), 'a2c_network.actor_mlp.0.bias': torch.zeros(4),
             'a2c_network.mu.weight': torch.zeros(mo.JOINTS, 4), 'a2c_network.mu.bias': torch.full((mo.JOINTS,), value)}
    torch.save({'model': model}, path)
    return str(path)


@pytest.fixture(scope='module')
def league_env(tmp_path_factory):
    start = constant_checkpoint(tmp_path_factory.mktemp('league') / 'start.pth', ec.PROPRIO_DIM + gm.game_dim(1), 0.25)
    return ve.MjlabSoccerVecEnv('mjlab_soccer', 6, team_size=2, opponent='league', league={'start': start, 'types': ['start']}, **QUIET)


def test_league_env_shows_only_the_home_team(league_env):
    env = league_env
    width = ec.PROPRIO_DIM + gm.game_dim(4)
    obs = env.reset()
    assert env.num_envs == 3 and env.num_actors == 6
    assert obs['obs'].shape == (6, width) and obs['states'].shape == (6, width + gm.PRIVILEGED_DIM)
    assert torch.equal(obs['obs'][:, ec.PROPRIO_DIM:], env.game.observe()[:, :2].reshape(6, -1))
    obs, reward, dones, infos = env.step(torch.zeros(6, mo.JOINTS, device='cuda'))
    assert reward.shape == (6,) and dones.shape == (6,) and infos['disc_obs'].shape == (6, 860)
    last_frames = infos['disc_obs'].reshape(3, 2, 10, mo.AMP_FRAME_DIM)[:, :, -1]
    assert torch.equal(last_frames, env.game.amp_frames()[:, :2]), 'the windows are the home players\''


def test_league_env_moves_the_away_team_with_the_league(league_env):
    env = league_env
    env.reset()
    env.step(torch.full((6, mo.JOINTS), -0.5, device='cuda'))
    raw = env.game.actions()                                        # (3, 4, 29): home_0, home_1, away_0, away_1
    assert torch.allclose(raw[:, :2], torch.tensor(-0.5, device='cuda')) and torch.allclose(raw[:, 2:], torch.tensor(0.25, device='cuda'))


def test_league_stats_count_the_home_team_and_the_goal_share(league_env):
    env = league_env
    env.reset()
    env.pop_stats()
    for _ in range(10):
        env.step(torch.zeros(6, mo.JOINTS, device='cuda'))
    stats = env.pop_stats()
    assert stats['player_steps'] == 6 * 10 and stats['goal_share'] != stats['goal_share'], 'no goals: no share'
    env.step(torch.zeros(6, mo.JOINTS, device='cuda'))
    row = torch.zeros_like(env._stats)
    row[0], row[4], row[5] = 6000.0, 3.0, 1.0                       # 6,000 home-player steps: one scene-minute; 3 goals for, 1 against
    env._stats = row
    stats = env.pop_stats()
    assert stats['goal_share'] == 0.75 and stats['goals_per_minute'] == pytest.approx(3.0)
    assert 'goal share 75%' in env.report_line(stats)


def test_league_settings_are_checked(tmp_path, solo):
    start = constant_checkpoint(tmp_path / 'start.pth', 479, 0.0)
    with pytest.raises(ValueError, match='two teams'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, opponent='league', league={'start': start}, **QUIET)
    with pytest.raises(ValueError, match='opponent'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=2, opponent='smart', **QUIET)
    with pytest.raises(ValueError, match='num_actors'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 5, team_size=2, opponent='league', league={'start': start}, **QUIET)
    with pytest.raises(ValueError, match='league'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=2, opponent='league', league={'start': start, 'pool': 3}, **QUIET)
    assert 'goal share' not in solo.report_line({**solo.pop_stats(), 'player_steps': 0}) and solo.controlled == 1


def test_reward_schedule_moves_the_weights_and_the_game_is_paid_with_them():
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, reward={'goal': 150.0, 'to_ball': 1.0, 'time': 0.05},
                               reward_schedule={'start': 10, 'steps': 4, 'to': {'goal': 600.0, 'to_ball': 0.25, 'time': 0.5}}, **QUIET)
    env.reset()
    weights = env.reward_weights()
    assert (weights['goal'], weights['to_ball'], weights['time']) == (150.0, 1.0, 0.05), 'before `start` the config holds'
    env.set_env_state({'steps': 12})                    # a continued run: half way
    weights = env.reward_weights()
    assert weights['goal'] == pytest.approx(375.0) and weights['to_ball'] == pytest.approx(0.625)
    assert weights['upright'] == gm.REWARD_DEFAULTS['upright'], 'a term the schedule does not name keeps its weight'
    env.set_env_state({'steps': 500})                   # long past the end
    env.pop_stats()
    env.step(torch.zeros(4, mo.JOINTS, device='cuda'))
    assert env.game.reward_w['goal'] == 600.0 and env.game.reward_w['to_ball'] == 0.25
    stats = env.pop_stats()
    assert stats['terms']['time'] == pytest.approx(-0.1 * 0.5), 'the step was paid with the scheduled weight'
    assert 'weights now: goal 600, to_ball 0.25, time 0.5' in env.report_line(stats)


def test_reward_schedule_is_checked():
    make = lambda **schedule: ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, reward_schedule=schedule, **QUIET)
    with pytest.raises(ValueError, match='reward_schedule'):
        make(start=0, steps=10, to={'goal': 600.0}, until=5)
    with pytest.raises(ValueError, match='goals'):
        make(start=0, steps=10, to={'goals': 600.0})
    with pytest.raises(ValueError, match='steps'):
        make(start=0, steps=0, to={'goal': 600.0})


def test_latent_env_shows_each_player_a_unit_latent_and_reports_the_one_acted_under():
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, game_obs=False, latent={'dim': 8, 'seconds': [0.04, 0.1]},
                               episode_seconds=0.3, **QUIET)
    assert env.obs_dim == ec.PROPRIO_DIM + 8 and env.state_dim == env.obs_dim + gm.PRIVILEGED_DIM, 'own sensors and the latent; no game'
    info = env.get_env_info()
    assert info['latent_dim'] == 8 and info['observation_space'].shape == (ec.PROPRIO_DIM + 8,)
    obs = env.reset()
    torch.testing.assert_close(obs['obs'][:, -8:].norm(dim=-1), torch.ones(4, device='cuda'))
    assert torch.equal(obs['states'][:, :env.obs_dim], obs['obs']), 'the critic sees the latent too'
    held, lengths, at_restart = torch.zeros(4, dtype=torch.long), [], 0
    for _ in range(60):
        shown = obs['obs'][:, -8:].clone()
        obs, _, dones, infos = env.step(torch.zeros(4, mo.JOINTS, device='cuda'))
        assert torch.equal(infos['latents'], shown), 'the latent the action was chosen under'
        changed = (obs['obs'][:, -8:] != shown).any(dim=-1).cpu()
        held += 1
        at_restart += int((changed & dones.bool().cpu()).sum())
        assert changed[dones.bool().cpu()].all(), 'a new match starts with a new latent'
        lengths += [int(n) for n, new, done in zip(held, changed, dones.bool().cpu()) if new and not done]
        held[changed] = 0
    assert at_restart > 0 and len(lengths) > 20
    assert min(lengths) >= 1 and max(lengths) <= 5 and len(set(lengths)) > 1, 'a latent is kept 0.04 to 0.1 s (2 to 5 steps), less if a match ended'
    torch.testing.assert_close(obs['obs'][:, -8:].norm(dim=-1), torch.ones(4, device='cuda'))


def test_an_env_without_a_latent_reports_none(solo):
    assert 'latent_dim' not in solo.get_env_info()
    solo.reset()
    assert 'latents' not in solo.step(torch.zeros(8, mo.JOINTS, device='cuda'))[3]


def test_latent_settings_are_checked():
    make = lambda **latent: ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, latent=latent, **QUIET)
    with pytest.raises(ValueError, match='latent'):
        make(dim=8, second=[0.0, 5.0])
    with pytest.raises(ValueError, match='dim'):
        make(dim=0)
    with pytest.raises(ValueError, match='seconds'):
        make(dim=8, seconds=[5.0, 1.0])


def test_ase_config_builds_and_trains_two_epochs(tmp_path):
    from rl_games.torch_runner import Runner
    with open(os.path.join(os.path.dirname(CONFIG), 'g1_skills_ase.yaml')) as handle:
        config = yaml.safe_load(handle)
    cfg = config['params']['config']
    env = cfg['env_config']
    assert config['params']['algo']['name'] == 'ase_continuous' and cfg['env_name'] == 'mjlab_soccer'
    assert env['team_size'] == 0 and env['game_obs'] is False and env['latent'] == {'dim': 64, 'seconds': [0.0, 5.0]}
    assert env['wall_margin'] == 100.0, 'a robot that sees no pitch walks blind: the walls are out of its way'
    game_terms = ('goal', 'concede', 'ball_to_goal', 'to_ball', 'time', 'face', 'face_ball')
    assert all(env['reward'][term] == 0.0 for term in game_terms), 'the skills know no game'
    assert env['reward']['upright'] == 1.5 and env['reward']['action_rate'] == 2.0 and env['reward']['joint_limit'] == 1.0
    assert env['spawn'] == {'lying': 0.3, 'get_up': 0.2} and env['motion'] == {'min_forward_speed': {'locomotion': 0.3}, 'min_upright_speed': {'get_up': 0.3}}
    assert cfg['amp']['disc_reward_weight'] == 0.3 and cfg['ase']['enc_reward_weight'] == 0.3 and cfg['ase']['diversity_weight'] == 0.01
    cfg['central_value_config']['minibatch_size'] = 512
    cfg.update(num_actors=64, minibatch_size=512, max_epochs=2, max_frames=10 ** 9, train_dir=str(tmp_path), games_to_track=16, save_frequency=1)
    cfg['amp'].update(disc_minibatch_size=256, disc_buffer_size=4096, disc_replay_samples=64)
    cfg['ase'].update(enc_minibatch_size=256)
    env.update(report=0)
    runner = Runner()
    runner.load(config)
    runner.reset()
    runner.run({'train': True, 'play': False})
    saved = [os.path.join(folder, name) for folder, _, files in os.walk(tmp_path) for name in files if name.endswith('.pth')]
    assert saved, 'a checkpoint was written'
    state = torch.load(saved[0], map_location='cpu', weights_only=False)
    assert state['model']['a2c_network.actor_mlp.0.weight'].shape[1] == ec.PROPRIO_DIM + 64, 'own sensors and the latent'
    assert set(state['ase']) == {'enc', 'enc_optimizer'} and state['ase']['enc']['out.weight'].shape == (64, 1024)


def test_the_ase_path_trains_from_skills_through_drills_to_2v2(tmp_path):
    """The three runs of the ASE path, each for an epoch or two: skills with no game; drills on them with the network
    `skills_actor` (a head that names the skill on top of the skills run's actor); 2v2 from the widened drills
    checkpoint against the league, by schedule to the reward the AMP team ended on."""
    from rl_games.envs import mjlab_soccer_tools as tools
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    from rl_games.torch_runner import Runner
    folder = os.path.dirname(CONFIG)

    def small(config, train_dir, epochs, checkpoint=None):
        cfg = config['params']['config']
        cfg['central_value_config']['minibatch_size'] = 512
        cfg.update(num_actors=64, minibatch_size=512, max_epochs=epochs, max_frames=10 ** 9, train_dir=str(train_dir), games_to_track=16,
                   save_frequency=1)
        cfg['amp'].update(disc_minibatch_size=256, disc_buffer_size=4096, disc_replay_samples=64)
        cfg['env_config'].update(report=0)
        runner = Runner()
        runner.load(config)
        runner.reset()
        runner.run({'train': True, 'play': False, 'checkpoint': checkpoint})
        saved = [os.path.join(d, name) for d, _, files in os.walk(train_dir) for name in files if name.endswith('.pth')]
        return max(saved, key=os.path.getmtime)

    def read(name):
        with open(os.path.join(folder, name)) as handle:
            return yaml.safe_load(handle)

    skills_config, amp_drills = read('g1_skills_ase.yaml'), read('g1_soccer_controller_amp.yaml')
    skills_config['params']['config']['ase'].update(enc_minibatch_size=256)
    skills = small(skills_config, tmp_path / 'skills', 1)
    ase = torch.load(skills, map_location='cpu', weights_only=False)['model']

    # --- drills on the skills: the AMP controller's drills, another network
    drills = read('g1_soccer_controller_ase.yaml')
    params = drills['params']
    cfg, env, net = params['config'], params['config']['env_config'], params['network']
    assert params['algo']['name'] == 'amp_continuous' and net['name'] == 'skills_actor'
    assert net['mlp'] == skills_config['params']['network']['mlp'], "the skills' actor, or the checkpoint does not load"
    assert net['skills'] == {'checkpoint': 'runs/g1_skills_ase/nn/g1_skills_ase.pth', 'proprio_dim': ec.PROPRIO_DIM, 'latent_dim': 64,
                             'high_units': [1024, 512]}
    assert cfg['normalize_input'] is False, 'the network normalises its two inputs itself'
    assert env['team_size'] == 0 and 'assist' not in env and 'latent' not in env, 'the skills get up by themselves: no helping pull'
    assert env['reward'] == amp_drills['params']['config']['env_config']['reward'], 'the drills the AMP controller was trained on'
    assert cfg['amp']['controller_lr_scale'] == 0.1 and cfg['amp']['controller_hold_epochs'] == 100 and 'controller_inputs' not in cfg['amp']
    assert cfg['central_value_config']['network']['central_value']
    net['skills']['checkpoint'] = skills
    cfg['amp']['controller_hold_epochs'] = 1
    controller = small(drills, tmp_path / 'drills', 2)
    state = torch.load(controller, map_location='cpu', weights_only=False)['model']
    solo = ec.PROPRIO_DIM + gm.game_dim(1)
    assert state['a2c_network.high_mlp.0.weight'].shape == (1024, solo) and state['a2c_network.high_out.weight'].shape == (64, 512)
    assert torch.equal(state['a2c_network.low_mean'].cpu(), ase['running_mean_std.running_mean'].float().cpu())
    assert not torch.equal(state['a2c_network.actor_mlp.0.weight'].cpu(), ase['a2c_network.actor_mlp.0.weight'].cpu()), \
        'the skills are trained on after the hold'

    # --- 2v2 from the widened drills checkpoint
    wide = str(tmp_path / 'wide.pth')
    width = ec.PROPRIO_DIM + gm.game_dim(4)
    assert tools.widen(controller, wide) == width
    two = read('g1_soccer_2v2_ase.yaml')
    params = two['params']
    cfg, env = params['config'], params['config']['env_config']
    assert params['network'] == read('g1_soccer_controller_ase.yaml')['params']['network'], 'the same network, or the controller does not load'
    assert cfg['normalize_input'] is False
    assert env['team_size'] == 2 and env['opponent'] == 'league' and 'latent' not in env and 'assist' not in env
    assert env['league']['types'] == ['latest', 'latest', 'latest', 'start'] and env['league']['start'] == 'runs/g1_controller_ase_wide.pth'
    reward, to = env['reward'], env['reward_schedule']['to']
    drill = amp_drills['params']['config']['env_config']['reward']
    assert {**reward, 'concede': 0.0, 'floor': 0.0, 'floor_grace': 2.0} == {**drill, 'floor': 0.0, 'floor_grace': 2.0}, 'the drills\' reward at first'
    assert reward['concede'] == reward['goal'] and reward['floor_grace'] == 3.0 and reward.get('per_player', 0.0) == 0.0
    assert to == {'goal': 1500.0, 'concede': 1500.0, 'to_ball': 0.25, 'upright': 0.0, 'floor': 1.5}, 'what the AMP team ended on'
    assert reward['scale'] * to['goal'] == 150.0
    assert cfg['amp']['controller_lr_scale'] == 0.1 and cfg['amp'].get('controller_hold_epochs', 0) == 0 and 'controller_inputs' not in cfg['amp']
    assert cfg['amp']['restore_warmup_epochs'] == 50

    params['network']['skills']['checkpoint'] = skills
    cfg['amp']['restore_warmup_epochs'] = 0
    env['league'].update(start=wide, ckpt_dir=str(tmp_path / 'two' / cfg['full_experiment_name'] / 'nn'), refresh=20)
    trained = small(two, tmp_path / 'two', 2, checkpoint=wide)
    assert os.path.dirname(trained) == env['league']['ckpt_dir'], 'the run saves where its league looks'
    state = torch.load(trained, map_location='cpu', weights_only=False)['model']
    assert state['a2c_network.high_mlp.0.weight'].shape == (1024, width)
    assert state['a2c_network.actor_mlp.0.weight'].shape == ase['a2c_network.actor_mlp.0.weight'].shape

    scene = tools.make_env(params, 8, seed=2)       # the film and measuring tools play it as the league does
    obs = scene.reset()['obs']
    played = tools.load_player(params, trained, scene)(obs, True).clamp(-1.0, 1.0)
    actor = FrozenActor(trained, scene.device)
    assert actor.width == width and torch.allclose(actor.act(obs), played, atol=1e-4)


def test_wall_margin_moves_the_players_walls():
    import mujoco
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, wall_margin=60.0, **QUIET)
    model = env.env.sim.mj_model
    wall = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'wall_pos_x')
    assert model.geom_pos[wall, 0] == pytest.approx(7.0 + 60.0 + 0.1)
    assert torch.isfinite(env.reset()['obs']).all()


def test_foot_friction_sets_the_range_the_feet_draw_their_grip_from():
    """Denys, 14 Dec: the robots look as if on ice. With mjlab's range (0.3 to 1.2) a robot can draw feet that
    slide; `foot_friction` gives the range, and without it nothing changes for the runs there are."""
    import mujoco

    def grip(**settings):
        env = ve.MjlabSoccerVecEnv('mjlab_soccer', 64, team_size=0, **{**QUIET, 'randomize': True, **settings})
        model = env.env.sim.mj_model
        feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'home_0/{name}') for name in ec.FOOT_GEOMS]
        assert min(feet) >= 0
        return torch.as_tensor(env.env.sim.model.geom_friction)[:, feet, 0]

    high = grip(foot_friction=[0.9, 1.1])
    assert high.shape == (64, 14) and 0.9 <= float(high.min()) and float(high.max()) <= 1.1
    assert float(high.max() - high.min()) > 0.05, 'still drawn, a robot each'
    usual = grip()
    assert 0.3 <= float(usual.min()) < 0.6 and 0.9 < float(usual.max()) <= 1.2
    with pytest.raises(ValueError, match='foot_friction'):
        grip(foot_friction=[1.2, 0.8])


def test_impratio_hardens_the_feet_s_friction():
    """MuJoCo Warp has no noslip pass, so a planted foot creeps under a sideways load (Viktor's PR 458 on the dm_control
    humanoid). `impratio` makes friction stiffer than the normal force; MuJoCo means it for elliptic cones, so the
    setting switches the cone too. Without it the model is mjlab's own: pyramidal cones, impratio 1."""
    import mujoco

    def options(**settings):
        env = ve.MjlabSoccerVecEnv('mjlab_soccer', 16, team_size=0, **{**QUIET, **settings})
        obs = env.reset()['obs']
        for _ in range(5):
            obs = env.step(torch.zeros(16, env.action_space.shape[0], device=obs.device))[0]['obs']
        assert torch.isfinite(obs).all()
        return env.env.sim.mj_model.opt

    hard = options(impratio=20)
    assert hard.impratio == 20.0 and hard.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    usual = options()
    assert usual.impratio == 1.0 and usual.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    with pytest.raises(ValueError, match='impratio'):
        options(impratio=0)


def test_skills_setting_makes_the_policy_act_in_the_skills_space(tmp_path):
    """A head that learns from noise on the joints gets its gradient through the skills network, which in a match
    was a random walk (14 Dec, runs g1a7 to g1a14). With `skills` the env plays a frozen skills_actor checkpoint's
    skills itself and the policy's action is the skill vector: its exploration and its gradient are in that space."""
    from rl_games.envs.mjlab_soccer import league as lg
    from tests.test_mjlab_soccer_league import checkpoint, skills_checkpoint
    plain = ve.MjlabSoccerVecEnv('mjlab_soccer', 8, team_size=0, **QUIET)
    width, joints, latent = plain.obs_dim, plain.action_space.shape[0], 16
    skills_checkpoint(tmp_path / 's.pth', width, ec.PROPRIO_DIM, latent, seed=3)
    actor = lg.FrozenActor(str(tmp_path / 's.pth'), plain.device)
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 8, team_size=0, **{**QUIET, 'skills': str(tmp_path / 's.pth')})
    assert env.action_space.shape == (latent,) and env.get_env_info()['action_space'].shape == (latent,)
    obs = env.reset()['obs']
    for scale in (1.0, 2.5):                                    # the env makes it a unit vector
        expected = actor.act(obs)
        obs = env.step(scale * actor.skill(obs))[0]['obs']
        assert torch.allclose(env.game.prev_action.reshape(8, joints), expected, atol=1e-5)
    assert torch.isfinite(obs).all()
    checkpoint(tmp_path / 'plain.pth', width, seed=1)
    with pytest.raises(ValueError, match='skills'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 8, team_size=0, **{**QUIET, 'skills': str(tmp_path / 'plain.pth')})


# --- a population: several learners on one simulator -------------------------------------------------------------

def test_a_step_reports_the_goals_of_every_scene(four):
    four.reset()
    _, _, _, infos = four.step(torch.zeros(four.num_actors, four.joints, device=four.device))
    assert infos['goals'].shape == (four.num_envs, 2), 'by the home team, by the away team'


def test_a_population_of_four_learners_trains_two_epochs_on_one_simulator(tmp_path):
    from rl_games.envs import mjlab_soccer_tools as tools
    with open(CONFIG) as handle:
        config = yaml.safe_load(handle)
    cfg = config['params']['config']
    cfg['env_config'].update(team_size=2, report=8, episode_seconds=0.3)
    cfg['central_value_config']['minibatch_size'] = 256
    cfg.update(num_actors=16, minibatch_size=256, max_epochs=2, max_frames=10 ** 9, train_dir=str(tmp_path), games_to_track=16, save_frequency=1)
    cfg['amp'].update(disc_minibatch_size=256, disc_buffer_size=4096, disc_replay_samples=64)
    paths = []
    for seed, name in enumerate('abcd'):
        cfg.update(name=f'pop_{name}', full_experiment_name=f'pop_{name}')
        config['params']['seed'] = 20 + seed
        paths.append(str(tmp_path / f'{name}.yaml'))
        with open(paths[-1], 'w') as handle:
            yaml.safe_dump(config, handle)
    result = tools.population(paths)
    assert result['learners'] == ['pop_a', 'pop_b', 'pop_c', 'pop_d'] and result['scenes'] == 16
    assert result['simulator_steps'] == 2 * cfg['horizon_length'], 'one step of the simulator a step of the four learners'
    for name in 'abcd':
        saved = [file for _, _, files in os.walk(tmp_path / f'pop_{name}') for file in files if file.endswith('.pth')]
        assert saved, f'learner {name} wrote a checkpoint'
    states = [torch.load(next(os.path.join(folder, file) for folder, _, files in os.walk(tmp_path / f'pop_{name}') for file in files
                              if file.endswith('.pth')), map_location='cpu', weights_only=False)['model'] for name in 'ab']
    key = next(k for k in states[0] if k.endswith('mu.weight'))
    assert not torch.equal(states[0][key], states[1][key]), 'the learners are different networks'


def test_a_population_stops_when_a_learner_fails(tmp_path):
    from rl_games.envs import mjlab_soccer_tools as tools
    with open(CONFIG) as handle:
        config = yaml.safe_load(handle)
    cfg = config['params']['config']
    cfg['env_config'].update(team_size=2, report=0)
    cfg.update(num_actors=16, minibatch_size=256, max_epochs=1, train_dir=str(tmp_path))
    paths = []
    for name in 'abcd':
        cfg.update(name=f'pop_{name}', full_experiment_name=f'pop_{name}')
        paths.append(str(tmp_path / f'{name}.yaml'))
        with open(paths[-1], 'w') as handle:
            yaml.safe_dump(config, handle)
    with pytest.raises(RuntimeError, match='pop_'):
        tools.population(paths, checkpoint=str(tmp_path / 'no_such_checkpoint.pth'))
