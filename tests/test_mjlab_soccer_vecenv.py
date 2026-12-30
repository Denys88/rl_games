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
from tests.test_mjlab_soccer_tools import _small_run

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


def test_a_restart_after_a_goal_is_a_fresh_start_but_no_end():
    """`spawn.after_goal`: the actors are not done, the motion windows start anew (nothing of the play before the goal
    is in them), and being placed is neither a fall nor a get-up."""
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 64, team_size=2, spawn={'own_half': 0.9, 'after_goal': True}, compiled=True, **QUIET)
    act = torch.zeros(64, mo.JOINTS, device='cuda')
    env.reset()
    env.env.episode_length_buf[:] = 0
    for _ in range(60):                          # long enough for some of them to fall
        env.step(act)
    down = env.game.down()
    assert 5 < down.sum() < 60
    env.pop_stats()
    middle = torch.tensor([[env.game.pitch[0] / 2 + 0.3, 0.0, 0.12]], device='cuda').expand(16, 3)
    env.game.set_ball(None, middle, torch.zeros(16, 3, device='cuda'))
    env.game.refresh()
    _, _, dones, infos = env.step(act)
    assert infos['goals'][:, 0].sum() == 16 and not dones.any()
    down = env.game.down()
    env.pop_stats()
    _, _, dones, infos = env.step(act)
    assert not infos['goals'].any() and not dones.any()
    assert (env.game.down() == down).all()
    windows = env.history[down]
    assert torch.allclose(windows, windows[:, -1:].expand_as(windows), atol=1e-5), 'placed on the floor: the start repeated'
    jump = (env.history[:, :, 1:] - env.history[:, :, :-1]).abs()[..., 13:13 + mo.JOINTS].amax()
    assert jump < 0.6, 'no window joins two places'
    stats = env.pop_stats()
    assert stats['falls'] == 0 and stats['get_ups'] == 0


def test_demo_windows_come_from_both_sets(solo):
    demo = solo.fetch_disc_obs_demo(1000)
    assert demo.shape == (1000, 860) and torch.isfinite(demo).all()
    low = (demo[:, -mo.AMP_FRAME_DIM] < gm.DOWN_HEIGHT).float().mean()        # the root height of the last frame
    assert 0.05 < low < 0.3, '30% of the windows are from the get-up clips, which lie down 40% of the time'


def test_demo_windows_of_jumps():
    """`demo_jump`: that share of the reference windows comes from the motion set `jump` (Denys, 24 Dec: "encourage
    jumping"; the walking and running clips never leave the ground by more than a stride)."""
    sets = {'locomotion': ['walk1_subject1'], 'get_up': ['fallAndGetUp1_subject1'], 'jump': ['jumps1_subject1']}
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, motion={'sets': sets}, demo_share=0.2, demo_jump=0.5, **QUIET)
    drawn = []
    kept = env.motion.sample_states
    env.motion.sample_states = lambda n, *args, **kwargs: drawn.append(kept(n, *args, **kwargs)) or drawn[-1]
    demo = env.fetch_disc_obs_demo(1000)
    assert demo.shape == (1000, 860) and torch.isfinite(demo).all()
    sets_of = env.motion.set_of[torch.cat(drawn)]
    assert [int((sets_of == k).sum()) for k in range(3)] == [300, 200, 500]
    with pytest.raises(ValueError, match='demo_jump'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, demo_jump=0.2, **QUIET)
    with pytest.raises(ValueError, match='demo_jump'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, motion={'sets': sets}, demo_share=0.6, demo_jump=0.5, **QUIET)


def test_players_that_do_not_see_each_other():
    """`see_others: false` (the goalkeeper's drill against an attacker, 24 Dec): what the policy, the critic and the league's
    actors read is what a player alone reads, so that the keeper plays in any team size."""
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 16, team_size=1, see_others=False, two_footed=True, **QUIET)
    width = ec.PROPRIO_DIM + gm.game_dim(1)
    obs = env.reset()
    assert obs['obs'].shape == (16, width) and obs['states'].shape == (16, width + gm.PRIVILEGED_DIM)
    assert env.get_env_info()['observation_space'].shape == (width,) and env.get_env_info()['state_space'].shape == (width + gm.PRIVILEGED_DIM,)
    env.both_feet.flip[:] = False
    env.both_feet.choose = lambda seen: None
    obs = env._observations(env.env.observation_manager.compute())
    full, private = env.game.observe().reshape(16, -1), env.game.privileged().reshape(16, -1)
    assert torch.allclose(obs['obs'][:, ec.PROPRIO_DIM:], full[:, :14], atol=1e-5)
    assert torch.allclose(obs['states'][:, width:], private, atol=1e-5)
    env.step(torch.zeros(16, mo.JOINTS, device='cuda'))


def test_a_game_with_goalkeepers_names_their_seats_for_a_population():
    """`spawn.goalie: both`: the first player of each team keeps goal, so a population deals those seats to learners of their own."""
    from rl_games.envs.mjlab_soccer.population import Population
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 24, team_size=3, spawn={'goalie': 'both'}, **QUIET)
    assert env.keepers == (0, 3)
    dealt = Population(env, 6, seed=3).slot
    assert (dealt[:, :2].sort(dim=1).values == torch.tensor([0, 3], device='cuda')).all()
    env.game.goalie = (0,)                          # the drill for one goalkeeper: nobody else's seat is fixed
    assert env.keepers == ()


def test_idle_defenders_do_not_move():
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 32, team_size=2, spawn={'defenders': [1]}, **QUIET)
    env.reset()
    env.step(torch.full((32, mo.JOINTS), 0.3, device='cuda'))
    moved = env.game.actions().abs().amax(dim=-1) > 0
    assert torch.equal(moved, ~env.game.idle) and moved.sum(dim=1).eq(3).all()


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
    folded = {'concede', 'pass_goal', 'ball_to_own_goal'}  # a conceded goal and the passes before one are in the term `goal`, the ball's way home in `ball_to_goal`
    assert set(stats['terms']) == set(gm.REWARD_DEFAULTS) - {'scale', 'face_ball', 'floor_grace', 'per_player', 'all_chase', 'cover_min', 'shot_speed'} - folded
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
    assert _small_run(config, tmp_path, 2, num_actors=64)[1], 'a checkpoint was written'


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


def test_league_env_books_the_goals_to_the_opponent_that_played(league_env, monkeypatch, capsys):
    env = league_env
    env.reset()
    real = env.game.step

    def with_goals(*args):
        groups, out = real(*args)
        out['goals'] = torch.tensor([[1, 0], [1, 0], [0, 1]], device='cuda', dtype=out['goals'].dtype)
        return groups, out

    monkeypatch.setattr(env.game, 'step', with_goals)
    monkeypatch.setattr(env, 'report', 1)
    env.step(torch.zeros(6, mo.JOINTS, device='cuda'))
    assert list(env.league.scores().values()) == [(2, 1)]
    assert 'league, our share of the goals against: start 67% of 3' in capsys.readouterr().out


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
    cfg['ase'].update(enc_minibatch_size=256)
    state = torch.load(_small_run(config, tmp_path, 2, num_actors=64)[1], map_location='cpu', weights_only=False)
    assert state['model']['a2c_network.actor_mlp.0.weight'].shape[1] == ec.PROPRIO_DIM + 64, 'own sensors and the latent'
    assert set(state['ase']) == {'enc', 'enc_optimizer'} and state['ase']['enc']['out.weight'].shape == (64, 1024)


def test_the_ase_path_trains_from_skills_through_drills_to_2v2(tmp_path):
    """The three runs of the ASE path, each for an epoch or two: skills with no game; drills on them with the network
    `skills_actor` (a head that names the skill on top of the skills run's actor); 2v2 from the widened drills
    checkpoint against the league, by schedule to the reward the AMP team ended on."""
    from rl_games.envs import mjlab_soccer_tools as tools
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    folder = os.path.dirname(CONFIG)

    small = lambda config, train_dir, epochs, checkpoint=None: _small_run(config, train_dir, epochs, checkpoint, num_actors=64)[1]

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
    setting switches the cone too. Denys, 17 Dec: "Ok I think we can use then just 10" for all future runs. With
    `impratio: 1` the model is mjlab's own, pyramidal cones at 1, as every run before that day."""
    import mujoco

    def options(**settings):
        env = ve.MjlabSoccerVecEnv('mjlab_soccer', 16, team_size=0, **{**QUIET, **settings})
        obs = env.reset()['obs']
        for _ in range(5):
            obs = env.step(torch.zeros(16, env.action_space.shape[0], device=obs.device))[0]['obs']
        assert torch.isfinite(obs).all()
        return env.env.sim.mj_model.opt

    assert ec.IMPRATIO == 10.0
    usual = options()
    assert usual.impratio == 10.0 and usual.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    harder = options(impratio=20)
    assert harder.impratio == 20.0 and harder.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    old = options(impratio=1)
    assert old.impratio == 1.0 and old.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    with pytest.raises(ValueError, match='impratio'):
        options(impratio=0)


def test_pitch_setting_reaches_the_game():
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=2, pitch=[16, 11], **QUIET)
    assert env.game.pitch == (16.0, 11.0)
    assert torch.isfinite(env.reset()['obs']).all()
    with pytest.raises(ValueError, match='pitch'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=2, pitch=[4, 4], **QUIET)


def test_ball_bounce_reaches_the_simulator():
    """The scene test drops the ball in MuJoCo on the CPU; the game runs on MuJoCo Warp. The same drop there: the
    default ball comes back about half a metre from 2 m, `ball_bounce: 1.0` (every run before 17 Dec) not at all."""
    from rl_games.envs.mjlab_soccer import scene as sc

    def back(**settings):
        env = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, **{**QUIET, **settings})
        obs = env.reset()['obs']
        start = torch.tensor([[-4.0, 3.0, 2.0 + sc.BALL_RADIUS]], device=obs.device).expand(4, 3)
        env.game.set_ball(None, start, torch.zeros(4, 3, device=obs.device))
        low, high = torch.full((4,), 9.0, device=obs.device), torch.zeros(4, device=obs.device)
        for _ in range(150):                                    # 3 s
            env.step(torch.zeros(4, env.action_space.shape[0], device=obs.device))
            under = env.game.ball.data.root_link_pos_w[:, 2] - sc.BALL_RADIUS
            fresh = under < low
            low = torch.where(fresh, under, low)
            high = torch.where(fresh, under, torch.maximum(high, under))
        return high

    usual, dead = back(), back(ball_bounce=1.0)
    assert (usual > 0.35).all() and (usual < 0.85).all(), usual
    assert (dead < 0.06).all(), dead
    with pytest.raises(ValueError, match='ball_bounce'):
        back(ball_bounce=0.1)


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


def test_a_two_footed_player_acts_in_the_skills_space(tmp_path):
    """The policy and the skills under it see the same world, mirrored for the players that play as their mirror image, and
    the joints they give are mirrored back: the skill vector itself needs no mirror. So a policy trained on the joints
    with `two_footed` goes on in the skills' space as the same player."""
    from rl_games.envs.mjlab_soccer import league as lg
    from tests.test_mjlab_soccer_league import skills_checkpoint
    more = {**QUIET, 'two_footed': True, 'skills': str(tmp_path / 's.pth')}
    skills_checkpoint(tmp_path / 's.pth', ec.PROPRIO_DIM + gm.game_dim(2), ec.PROPRIO_DIM, 16, seed=3)
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 32, team_size=1, **more)
    actor, obs = lg.FrozenActor(str(tmp_path / 's.pth'), env.device), env.reset()['obs']
    for _ in range(2):
        flip = env.both_feet.flip.clone()
        assert flip.any() and not flip.all()
        expected = env.both_feet.moved(actor.act(obs).reshape(16, 2, mo.JOINTS))
        obs = env.step(actor.skill(obs))[0]['obs']
        assert torch.allclose(env.game.prev_action.reshape(16, 2, mo.JOINTS), expected, atol=1e-5)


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


def test_two_learners_train_as_whole_teams_on_one_simulator(tmp_path):
    """Two configs for a game of four players: each learner has a team (two actors a scene), at either end."""
    from rl_games.envs import mjlab_soccer_tools as tools
    with open(CONFIG) as handle:
        config = yaml.safe_load(handle)
    cfg = config['params']['config']
    cfg['env_config'].update(team_size=2, report=8, episode_seconds=0.3)
    cfg['central_value_config']['minibatch_size'] = 256
    cfg.update(num_actors=32, minibatch_size=256, max_epochs=2, max_frames=10 ** 9, train_dir=str(tmp_path), games_to_track=16, save_frequency=1)
    cfg['amp'].update(disc_minibatch_size=256, disc_buffer_size=4096, disc_replay_samples=64)
    paths = []
    for seed, name in enumerate('ab'):
        cfg.update(name=f'team_{name}', full_experiment_name=f'team_{name}')
        config['params']['seed'] = 20 + seed
        paths.append(str(tmp_path / f'{name}.yaml'))
        with open(paths[-1], 'w') as handle:
            yaml.safe_dump(config, handle)
    result = tools.population(paths)
    assert result['learners'] == ['team_a', 'team_b'] and result['scenes'] == 16
    assert result['simulator_steps'] == 2 * cfg['horizon_length']
    for name in 'ab':
        saved = [file for _, _, files in os.walk(tmp_path / f'team_{name}') for file in files if file.endswith('.pth')]
        assert saved, f'learner {name} wrote a checkpoint'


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


def test_a_population_continues_every_learner_from_its_own_checkpoint(tmp_path, monkeypatch):
    import threading
    from rl_games.envs import mjlab_soccer_tools as tools
    from rl_games.torch_runner import Runner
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
    with pytest.raises(ValueError, match='one checkpoint'):
        tools.population(paths, checkpoint=['a.pth', 'b.pth'])
    started = {}
    monkeypatch.setattr(Runner, 'run', lambda self, args: started.update({threading.current_thread().name: args['checkpoint']}))
    tools.population(paths, checkpoint=['a.pth', 'b.pth', 'c.pth', 'd.pth'])
    assert started == {'pop_a': 'a.pth', 'pop_b': 'b.pth', 'pop_c': 'c.pth', 'pop_d': 'd.pth'}
    started.clear()
    tools.population(paths, checkpoint='start.pth')
    assert set(started.values()) == {'start.pth'} and len(started) == 4, 'one checkpoint is the start of every learner'


def test_the_compiled_setting_compiles_the_game_but_not_a_reward_whose_weights_move():
    """`compiled: True` has the game's small-op code fused (see `SoccerGame.compile`). With a reward schedule the
    weights change every step, and they are compiled in as constants, so the reward code stays plain then."""
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 8, team_size=2, compiled=True, **QUIET)
    assert env.game.compiled == ('observe', 'privileged', 'amp_frames', 'after_step')
    obs = env.reset()
    for _ in range(3):
        obs, reward, _, _ = env.step(torch.zeros(8, env.joints, device=env.device))
    assert torch.isfinite(obs['obs']).all() and torch.isfinite(reward).all()
    assert ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, **QUIET).game.compiled == (), 'off unless asked for'
    scheduled = ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, compiled=True,
                                     reward_schedule={'start': 10, 'steps': 4, 'to': {'goal': 600.0}}, **QUIET)
    assert scheduled.game.compiled == ('observe', 'privileged', 'amp_frames')


def test_the_compiled_statistics_count_what_the_plain_ones_count():
    """With `compiled: True` the per-step statistics (falls, get-ups, speeds, the sums of the reward's terms) are
    fused too. From the same counters and the same step they must add what the plain code adds."""
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 32, team_size=2, episode_seconds=0.3, compiled=True, **QUIET)
    plain = type(env)._count.__get__(env)
    assert env._count != plain
    env.reset()
    env.pop_stats()
    counted = []
    count = env._count
    env._count = lambda out: counted.append(out)                 # the step's own count is taken here instead
    generator = torch.Generator(device=env.device).manual_seed(11)
    for step in range(20):
        env.step(2.0 * torch.rand(32, env.joints, generator=generator, device=env.device) - 1.0)
        out = counted.pop()
        before = (env._prev_down.clone(), env._was_down.clone(), None if env._stats is None else env._stats.clone())
        count(out)
        got = (env._prev_down.clone(), env._was_down.clone(), env._stats.clone())
        env._prev_down, env._was_down, env._stats = before[0].clone(), before[1].clone(), None if before[2] is None else before[2].clone()
        plain(out)
        assert torch.equal(got[0], env._prev_down) and torch.equal(got[1], env._was_down)
        assert torch.allclose(got[2], env._stats, rtol=1e-6, atol=1e-6), (step, (got[2] - env._stats).abs().max())
    stats = env.pop_stats()
    assert stats['player_steps'] == 20 * 32 and stats['scenes_restarted'] > 0 and stats['falls'] > 0


def test_the_solvers_iteration_limit_is_not_reported_but_dropped_rows_are():
    """Ten Newton iterations are our setting, not a mistake; MuJoCo Warp 4 prints a line for every world that
    reaches them. Rows or contacts that do not fit are still reported."""
    from mujoco_warp._src import types
    if not hasattr(types, 'OverflowType') or not hasattr(types.OverflowType, 'ITERATIONS'):
        pytest.skip('this MuJoCo Warp does not report the limit')
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 8, team_size=2, **QUIET)
    told, kind = int(env.env.sim.wp_model.opt.warn_overflow), types.OverflowType
    assert not told & (kind.ITERATIONS | kind.LS_ITERATIONS)
    assert told & kind.NEFC and told & kind.NARROWPHASE and told & kind.BADQACC


def test_the_hold_controls_setting_writes_the_controls_once_an_env_step():
    """`hold_controls: True`: see `SoccerGame.hold_controls`. Off unless asked for."""
    counts = {}
    for held in (False, True):
        env = ve.MjlabSoccerVecEnv('mjlab_soccer', 8, team_size=2, hold_controls=held, **QUIET)
        scene, written = env.env.scene, [0]
        entity_write = type(env.game.players[0]).write_data_to_sim

        def counted(self, *scenes, written=written, **named):  # mjlab from 1.6.2 on names the scenes that a reset writes
            written[0] += 1
            entity_write(self, *scenes, **named)

        env.reset()
        type(env.game.players[0]).write_data_to_sim = counted
        try:
            for _ in range(3):
                obs, reward, _, _ = env.step(torch.zeros(8, env.joints, device=env.device))
        finally:
            type(env.game.players[0]).write_data_to_sim = entity_write
        assert torch.isfinite(obs['obs']).all() and torch.isfinite(reward).all()
        counts[held] = written[0]
        entities = len(scene.entities)           # mjlab writes every entity of the scene: the players, the ball, the field
    decimation = 4
    assert counts[True] == 3 * entities and counts[False] == 3 * entities * decimation, counts


def test_the_fast_physics_setting_steps_the_same_game_on_our_solver():
    """`fast_physics: True` (needs the package `triphys` on the path): the constraint problem of every physics step
    is solved by our per-robot solver in place of MuJoCo Warp's, the robots' unused sensors are off and the refresh
    before the observations works out positions and velocities only. The game is the same: from the same start the
    same actions lead to the same observations, to what two solvers' rounding leaves."""
    pytest.importorskip('triphys')
    import warp as wp
    seen = {}
    for name, fast in (('plain', False), ('again', False), ('ours', True)):
        env = ve.MjlabSoccerVecEnv('mjlab_soccer', 32, team_size=2, fast_physics=fast, **QUIET)
        assert (env.solver is not None) == fast
        obs = env.reset()
        generator = torch.Generator(device=env.device).manual_seed(21)
        for _ in range(5):
            obs, reward, _, _ = env.step(0.3 * (2.0 * torch.rand(32, env.joints, generator=generator, device=env.device) - 1.0))
        seen[name] = torch.cat([obs['states'], reward[:, None]], dim=-1)
        if fast:
            assert int(wp.to_torch(env.solver.passes).sum()) > 0, 'our solve ran'

    def apart(a, b):                             # the mean gap, and the share of the numbers more than 5% apart
        gap = (a - b).abs() / (1.0 + a.abs())
        return float(gap.mean()), float((gap > 5e-2).float().mean())

    # MuJoCo Warp's own solve does not repeat to the bit, and a contact made a step earlier or later changes a
    # joint's speed: so the measure is against what two plain runs differ by
    (own_mean, own_far), (mean, far) = apart(seen['plain'], seen['again']), apart(seen['plain'], seen['ours'])
    assert torch.isfinite(seen['ours']).all()
    assert mean < max(3.0 * own_mean, 1e-3) and far < max(3.0 * own_far, 3e-3), (mean, far, own_mean, own_far)
    print('APART plain-again', own_mean, own_far, 'plain-ours', mean, far)


def test_fast_physics_refresh_keeps_mujoco_warps_solver_and_changes_no_number():
    """`fast_physics: refresh` is the part that is not the solver: sensors off and the light refresh, on MuJoCo
    Warp's own solve (for one robot a scene, where our solver is the slower one). The game's numbers are then the
    plain env's to what MuJoCo Warp itself repeats to."""
    pytest.importorskip('triphys')
    seen = {}
    for mode in (False, 'refresh'):
        env = ve.MjlabSoccerVecEnv('mjlab_soccer', 32, team_size=0, fast_physics=mode, **QUIET)
        assert env.solver is None
        obs = env.reset()
        generator = torch.Generator(device=env.device).manual_seed(22)
        for _ in range(8):
            obs, reward, _, _ = env.step(0.3 * (2.0 * torch.rand(32, env.joints, generator=generator, device=env.device) - 1.0))
        seen[mode] = torch.cat([obs['states'], reward[:, None]], dim=-1)
    gap = (seen[False] - seen['refresh']).abs() / (1.0 + seen[False].abs())
    assert gap.mean() < 1e-4 and (gap > 5e-2).float().mean() < 1e-3, (float(gap.mean()), float(gap.max()))
    with pytest.raises(ValueError, match='fast_physics'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, fast_physics='quick', **QUIET)


def test_three_against_three_builds_and_plays():
    """`team_size: 3`: six G1s a scene. A player sees its two team mates first, then the three opponents."""
    from rl_games.envs.mjlab_soccer import symmetry as sym
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 24, team_size=3, pitch=[20.0, 14.0], **QUIET)
    game = env.game
    assert env.players == 6 and env.num_envs == 4 and game.names == ('home_0', 'home_1', 'home_2', 'away_0', 'away_1', 'away_2')
    assert env.obs_dim == 465 + 14 + 7 * 5
    others = torch.stack(game._others(), dim=1).tolist()             # (P, 5): who each player's slots show
    assert others[0] == [1, 2, 3, 4, 5] and others[2] == [0, 1, 3, 4, 5] and others[4] == [5, 3, 0, 1, 2]
    obs = env.reset()
    for _ in range(4):
        obs, reward, _, infos = env.step(torch.zeros(24, env.joints, device=env.device))
    assert obs['obs'].shape == (24, env.obs_dim) and torch.isfinite(obs['obs']).all() and torch.isfinite(reward).all()
    place = game.root_position()
    assert (place[..., 0].abs() < 10.0).all() and (place[..., 1].abs() < 7.0).all(), 'everybody starts on the pitch'
    gap = (place[:, :, None, :2] - place[:, None, :, :2]).norm(dim=-1) + 10.0 * torch.eye(6, device=env.device)
    assert gap.min() > 0.5, 'nobody starts inside another player'
    maps = sym.three_v_three()
    assert maps == sym.maps(3) and len(maps['obs_perm']) == env.obs_dim


def test_ball_info_goes_through_the_env_the_widening_and_the_mirror(tmp_path):
    """The setting `ball_info` (see `game.observe`): the env's observation, the widening of a solo checkpoint and the
    mirror maps all count its numbers; the mirror leaves them as they are (distances, speeds along a line, a cosine,
    a team: none has a left or a right)."""
    from rl_games.envs import mjlab_soccer_tools as tools
    from rl_games.envs.mjlab_soccer import symmetry as sym
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 12, team_size=3, pitch=[20.0, 14.0], ball_info=True, **QUIET)
    width = ec.PROPRIO_DIM + gm.game_dim(6, ball_info=True)
    assert env.obs_dim == width == 465 + 14 + 5 * 7 + 5 * 3 + 1 and env.game.ball_info
    obs = env.reset()
    assert obs['obs'].shape == (12, width) and obs['states'].shape == (12, width + gm.PRIVILEGED_DIM)
    maps, plain = sym.maps(3, ball_info=True), sym.maps(3)
    assert maps == sym.three_v_three_ball_info() and len(maps['obs_perm']) == width
    assert maps['obs_perm'][:len(plain['obs_perm'])] == plain['obs_perm'] and maps['obs_perm'][-16:] == list(range(width - 16, width))
    assert maps['obs_sign'][-16:] == [1.0] * 16 and maps['act_perm'] == plain['act_perm']
    solo = constant_checkpoint(tmp_path / 'solo.pth', ec.PROPRIO_DIM + gm.game_dim(1), 0.25)
    assert tools.widen(solo, str(tmp_path / 'wide.pth'), players=6, ball_info=True) == width


def test_the_past_goes_through_the_env_the_mirror_and_the_seats(tmp_path):
    """`past` adds its numbers behind everything else: what a body without it reads is where it was, the critic's state is as
    without it, the mirror turns it as it turns what is seen now, and `Seats` plays bodies with and without it together."""
    from rl_games.envs import mjlab_soccer_tools as tools
    from rl_games.envs.mjlab_soccer import symmetry as sym
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    from rl_games.envs.mjlab_soccer.seats import Seats
    more = dict(team_size=3, pitch=[20.0, 14.0], ball_info=True, pass_info=True, role_info=True)
    base = ec.PROPRIO_DIM + gm.game_dim(6, True, True, True)
    plain, maps = sym.maps(3, ball_info=True, pass_info=True, role_info=True), sym.maps(3, ball_info=True, pass_info=True, role_info=True, past=2)
    assert len(maps['obs_perm']) == base + 82 and maps['obs_perm'] == plain['obs_perm'] + list(range(base, base + 82))
    now = plain['obs_sign'][465:471] + plain['obs_sign'][479:514]
    assert maps['obs_sign'] == plain['obs_sign'] + now + now
    solo, old = constant_checkpoint(tmp_path / 'solo.pth', ec.PROPRIO_DIM + gm.game_dim(1), 0.25), str(tmp_path / 'old.pth')
    assert tools.widen(solo, old, players=6, ball_info=True, pass_info=True, role_info=True) == base
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 12, past=[10, 20], opponent='league', two_footed=True, league={'start': old}, **more, **QUIET)
    assert env.obs_dim == base + 82 and env.state_dim == base + gm.PRIVILEGED_DIM
    obs = env.reset()
    for k in range(25):
        assert torch.allclose(obs['obs'][:, :base], obs['states'][:, :base]) and torch.isfinite(obs['obs']).all()
        seen = obs['obs'][:, 465:471]
        if k == 0:
            assert torch.allclose(obs['obs'][:, base:base + 6], seen, atol=1e-4), 'no past at the start'
        obs = env.step(torch.zeros(12, 29, device=env.device))[0]
    full = str(tmp_path / 'full.pth')
    constant_checkpoint(full, base + 82, 0.5)
    both = Seats(FrozenActor(full, env.device), 4, 3, base + 82, env.device, keeper=FrozenActor(solo, env.device), two_footed=True, past=2)
    other = Seats(FrozenActor(old, env.device), 4, 3, base + 82, env.device, two_footed=True, past=2)
    assert [len(feet.obs_perm) for feet in both.feet] == [479, base + 82] and len(other.feet[0].obs_perm) == base
    assert both.act(torch.randn(24, base + 82, device=env.device)).shape == other.act(torch.randn(24, base + 82, device=env.device)).shape == (24, 29)


def test_role_info_tells_every_player_its_seat(tmp_path):
    """`role_info` (Denys, 25 Dec: "one conditioned net"): the last numbers of the observation say which seat of its team a
    player has (the first is the goalkeeper with `spawn.goalie`), the same for both teams; the widening, the mirror, the
    league and `Seats` count them, and a body without them reads what comes before."""
    from rl_games.envs import mjlab_soccer_tools as tools
    from rl_games.envs.mjlab_soccer import symmetry as sym
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    from rl_games.envs.mjlab_soccer.seats import Seats
    more = dict(team_size=3, pitch=[20.0, 14.0], ball_info=True, pass_info=True, two_footed=True)
    plain = ec.PROPRIO_DIM + gm.game_dim(6, True, True)
    assert gm.game_dim(1, True, True, True) == gm.game_dim(1) and gm.game_dim(6, True, True, True) == gm.game_dim(6, True, True) + 3
    maps = sym.maps(3, ball_info=True, pass_info=True, role_info=True)
    assert maps['obs_perm'][-3:] == [plain, plain + 1, plain + 2] and maps['obs_sign'][-3:] == [1.0] * 3
    solo = constant_checkpoint(tmp_path / 'solo.pth', ec.PROPRIO_DIM + gm.game_dim(1), 0.25)
    wide, old = str(tmp_path / 'wide.pth'), str(tmp_path / 'old.pth')
    assert tools.widen(solo, wide, players=6, ball_info=True, pass_info=True, role_info=True) == plain + 3
    assert tools.widen(solo, old, players=6, ball_info=True, pass_info=True) == plain
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 12, role_info=True, opponent='league', league={'start': old}, **more, **QUIET)
    seats = torch.eye(3, device=env.device)
    assert env.obs_dim == plain + 3
    obs = env.reset()
    for _ in range(3):
        assert torch.equal(obs['obs'].reshape(4, 3, -1)[..., -3:], seats.expand(4, 3, 3))
        assert torch.equal(obs['states'].reshape(4, 3, -1)[..., plain:plain + 3], seats.expand(4, 3, 3))
        assert torch.equal(env._away_obs[..., -3:], seats.expand(4, 3, 3))
        obs = env.step(torch.zeros(12, 29, device=env.device))[0]
    both = Seats(FrozenActor(wide, env.device), 4, 3, plain + 3, env.device, two_footed=True)
    assert len(both.feet[0].obs_perm) == plain + 3
    pair = Seats(FrozenActor(old, env.device), 4, 3, plain + 3, env.device, keeper=FrozenActor(old, env.device), two_footed=True)
    seen = torch.randn(4, 6, plain + 3, device=env.device)
    other = seen.clone()
    other[..., -3:] = 9.0
    assert pair.act(seen.reshape(24, -1)).shape == (24, 29) and torch.equal(pair.act(seen.reshape(24, -1)), pair.act(other.reshape(24, -1)))
