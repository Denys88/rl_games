"""Measures, videos and the speed test of G1 soccer."""
import math
import os

import pytest
import torch
import yaml

mjlab = pytest.importorskip('mjlab')
from importlib.metadata import version
if tuple(int(v) for v in version('mjlab').split('.')[:2]) < (1, 6):
    pytest.skip('the G1 soccer task needs mjlab 1.6 or newer', allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip('the G1 soccer game runs on the GPU', allow_module_level=True)

from rl_games.envs import mjlab_soccer_tools as tools
from rl_games.envs.mjlab_soccer import game as gm
from rl_games.envs.mjlab_soccer import motion as mo

if not os.path.isdir(mo.DEFAULT_DIRECTORY):
    pytest.skip(f'no LAFAN1 G1 clips in {mo.DEFAULT_DIRECTORY}', allow_module_level=True)

CONFIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'rl_games/configs/mjlab/g1_soccer_controller_amp.yaml')


def still(obs, deterministic=True):
    return torch.zeros(obs.shape[0], mo.JOINTS, device=obs.device)


@pytest.fixture(scope='module')
def params():
    return tools._params(CONFIG)


@pytest.fixture(scope='module')
def env(params):
    return tools.make_env(params, 8, seed=2)


def test_measure_plays_the_seconds_from_a_fresh_clock():
    class Stub:
        step_dt, popped, steps = 0.02, 0, 0
        def __init__(self):
            self.env = type('E', (), {'episode_length_buf': torch.full((3,), 77)})()
        def reset(self):
            return {'obs': torch.zeros(3, 5)}
        def step(self, actions):
            assert actions.shape == (3, 2)
            self.steps += 1
            return {'obs': torch.zeros(3, 5)}, None, None, {}
        def pop_stats(self):
            self.popped += 1
            return {'player_steps': 3 * self.steps}
    stub = Stub()
    seen = []
    result = tools.measure(stub, lambda obs, deterministic: torch.zeros(3, 2), 1.0, on_step=seen.append)
    assert stub.steps == 50 and stub.popped == 2 and result == {'player_steps': 150} and seen == list(range(50))
    assert (stub.env.episode_length_buf == 0).all(), 'no match ends inside a measure'


def test_a_measure_is_without_the_trainings_help(params, env):
    assert params['config']['env_config']['assist']['start'] > 0 and params['config']['env_config']['spawn']['lying'] > 0
    assert env.assist_strength() == 0.0 and env.game.spawn_share == {} and env.report == 0
    env.reset()
    assert not env.game.down().any(), 'every player starts on its feet'


def test_getup_starts_everyone_lying_and_reports_who_stands(params):
    env = tools.make_env(params, 8, seed=2, spawn={'lying': 1.0})
    result = tools.measure_getup(env, still, seconds=2.0, stand_from=1.0)
    assert result['started_down'] == 1.0
    assert result['standing'] == 0.0 and result['median_seconds_to_stand'] == float('inf'), 'a robot that does nothing stays down'


def test_reach_puts_the_ball_five_metres_away(params, env):
    placed = {}
    result = tools.measure_reach(env, still, distance=5.0, seconds=1.0, settle=0.2,
                                 on_placed=lambda: placed.update(gap=(env.game.ball_position()[:, None, :2] - env.game.root_position()[..., :2]).norm(dim=-1),
                                                                 ball=env.game.ball_position().clone()))
    assert torch.allclose(placed['gap'], torch.full_like(placed['gap'], 5.0), atol=1e-3)
    assert (placed['ball'][:, 0].abs() <= env.game.spawn_half[0] + 1e-3).all() and (placed['ball'][:, 1].abs() <= env.game.spawn_half[1] + 1e-3).all()
    assert result['reached'] == 0.0 and 0.0 <= result['speed'] < 1.0


def test_film_is_h264(params, tmp_path):
    env = tools.make_env(params, 1, seed=2)
    out = str(tmp_path / 'clip.mp4')
    tools.film(env, still, out, seconds=1.0, width=320, height=240)
    data = open(out, 'rb').read()
    assert len(data) > 5000 and b'avc1' in data and b'mp4v' not in data


def test_film_renders_without_shadows(params, tmp_path, monkeypatch):
    """MuJoCo's shadow map covers a few metres round the camera's target: the walls' shadows are cut off at its
    edge and the cut moves with the camera, so the floor flickered with dark patches (Denys, 13 Dec)."""
    from mjlab.viewer import offscreen_renderer
    seen = []

    class Watched(offscreen_renderer.OffscreenRenderer):
        def __init__(self, *args, cfg, **kwargs):
            seen.append(cfg)
            super().__init__(*args, cfg=cfg, **kwargs)

    monkeypatch.setattr(offscreen_renderer, 'OffscreenRenderer', Watched)
    for camera in ('follow', 'pitch', 'ball'):
        tools.film(tools.make_env(params, 1, seed=2), still, str(tmp_path / f'{camera}.mp4'), seconds=0.1, width=160, height=90, camera=camera)
    assert seen[2].entity_name == 'ball', 'the third camera follows the ball'
    assert len(seen) == 3 and not any(cfg.enable_shadows for cfg in seen) and all(cfg.enable_reflections for cfg in seen)


def test_a_match_is_filmed_whole_with_its_goals_on_the_board(params, tmp_path):
    """The broadcast film (Denys, 17 Dec): better looks, and after a goal the play runs on before the new ball."""
    from rl_games.envs.mjlab_soccer import scene as sc
    env = tools.make_env(params, 4, seed=2, team_size=2, broadcast=True, episode_seconds=5.0)
    env.game.goal_pause = 0.2
    steps = []

    def policy(obs, deterministic=True):        # nobody moves; at the tenth step the ball is put into the away team's goal
        steps.append(1)
        if len(steps) == 10:
            n = env.game.num_envs
            env.game.set_ball(None, torch.tensor([sc.PITCH[0] / 2 + 0.3, 0.0, sc.BALL_RADIUS], device=env.device).expand(n, 3),
                              torch.zeros(n, 3, device=env.device))
        return still(obs)

    out = str(tmp_path / 'match.mp4')
    told = tools.film_match(env, policy, out, seconds=1.0, names=('HOME', 'AWAY'), caption='a test', width=640, height=360)
    assert told['score'] == [1, 0] and len(told['goals']) == 1
    when, by_home = told['goals'][0]
    assert by_home and when == pytest.approx(0.2, abs=0.021), 'the goal of the tenth step, by the home team'
    assert told['goals_conceded'] == 0 and told['player_steps'] == 4 * 50, 'and the measure of what was played'
    data = open(out, 'rb').read()
    assert len(data) > 20000 and b'avc1' in data
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(out)
    meta = next(reader)
    reader.close()
    assert tuple(meta['size']) == (640, 360) and meta['fps'] == pytest.approx(50.0) and meta['duration'] == pytest.approx(1.0, abs=0.05)


def test_a_film_drawn_by_several_processes_has_every_frame_in_order(params, tmp_path):
    """MuJoCo draws on the CPU here, a quarter of a second a frame: a film is cut into parts that are drawn at once."""
    import imageio_ffmpeg
    import numpy as np
    env = tools.make_env(params, 4, seed=2, team_size=2, broadcast=True, episode_seconds=5.0)
    out = str(tmp_path / 'match.mp4')
    tools.film_match(env, still, out, seconds=2.0, width=320, height=180, workers=2)
    assert not [name for name in os.listdir(tmp_path) if name != 'match.mp4'], 'the parts are cleared away'
    reader = imageio_ffmpeg.read_frames(out)
    meta = next(reader)
    frames = [np.frombuffer(frame, dtype=np.uint8).reshape(180, 320, 3) for frame in reader]
    assert len(frames) == 100 and meta['duration'] == pytest.approx(2.0, abs=0.05)
    playhead = [int(np.argmax(frame[172:175].astype(int).sum(axis=(0, 2)))) for frame in frames]      # the brightest column of the time line
    assert all(abs(x - (10 + 300 * (k + 1) / 100)) <= 3 for k, x in enumerate(playhead)), 'frame k shows the clock of step k: in order through the join'


def test_a_match_is_kept_without_being_drawn_and_drawn_later(params, tmp_path):
    """Playing a match takes a minute and drawing it many: several are played, one is chosen and drawn, and the
    same match can be drawn again by another renderer."""
    import imageio_ffmpeg
    import mujoco
    import numpy as np
    env = tools.make_env(params, 4, seed=2, team_size=2, broadcast=True, episode_seconds=5.0)
    kept = str(tmp_path / 'kept')
    told = tools.film_match(env, still, None, seconds=0.5, names=('HOME', 'AWAY'), caption='kept', keep=kept)
    assert told['score'] == [0, 0] and sorted(os.listdir(tmp_path)) == ['kept.mjb', 'kept.npz'], 'played and kept, not drawn'
    model = mujoco.MjModel.from_binary_path(kept + '.mjb')
    match = np.load(kept + '.npz')
    assert match['qpos'].shape == (25, model.nq) and match['aim'].shape == (25, 3) and match['score'].shape == (25, 2)
    assert match['clock'].tolist() == pytest.approx([0.02 * (k + 1) for k in range(25)]) and match['goals'].shape == (0, 2)
    assert match['names'].tolist() == ['HOME', 'AWAY'] and float(match['seconds']) == 0.5 and int(match['fps']) == 50
    assert not np.allclose(match['qpos'][0], match['qpos'][-1]), 'the positions of every step'
    out = str(tmp_path / 'later.mp4')
    assert tools.draw_match(kept, out, width=320, height=180) == 25
    reader = imageio_ffmpeg.read_frames(out)
    meta = next(reader)
    reader.close()
    assert tuple(meta['size']) == (320, 180) and meta['duration'] == pytest.approx(0.5, abs=0.05)


def test_sides_gives_the_home_players_to_one_network_and_the_away_players_to_the_other():
    home = lambda obs, deterministic: obs[:, :1] * 0 + 1.0
    away = lambda obs, deterministic: obs[:, :1] * 0 - 1.0
    both = tools.sides(home, away, 2)
    obs = torch.zeros(8, 3)                     # two scenes of four players: home, home, away, away
    assert both(obs, True).flatten().tolist() == [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]


def test_speed_counts_robot_steps():
    result = tools.speed(team_size=2, scenes=4, steps=20)
    assert result['robots'] == 16 and result['robot_steps_per_second'] > 0 and result['scene_steps_per_second'] * 4 == pytest.approx(result['robot_steps_per_second'])


def test_evaluate_and_cli_from_a_checkpoint(tmp_path, capsys):
    with open(CONFIG) as handle:
        config = yaml.safe_load(handle)
    path, checkpoint = _small_run(config, tmp_path, 1, num_actors=64)
    result = tools.evaluate(path, checkpoint, players=8, seconds=1.0)
    assert result['player_steps'] == 8 * 50 and result['scenes_restarted'] == 0
    tools.main(['getup', '--config', path, '--checkpoint', checkpoint, '--players', '8', '--seconds', '1', '--stand-from', '0.5'])
    assert 'standing' in capsys.readouterr().out


# --- widening the controller's checkpoint to the 2v2 observation ------------------------------------------------

def solo_checkpoint(path, width=479, hidden=8, seed=0):
    """A file shaped like a checkpoint of the solo run: actor, in-model critic, central critic, both optimisers."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=g)
    net = lambda w, prefix: {f'{prefix}running_mean_std.running_mean': rand(w).double(), f'{prefix}running_mean_std.running_var': (rand(w).abs() + 0.5).double(),
                             f'{prefix}a2c_network.actor_mlp.0.weight': rand(hidden, w), f'{prefix}a2c_network.actor_mlp.0.bias': rand(hidden)}
    model = {**net(width, ''), 'a2c_network.critic_mlp.0.weight': rand(hidden, width), 'a2c_network.mu.weight': rand(29, hidden) * 0.005,
             'a2c_network.mu.bias': rand(29) * 0.2, 'value_mean_std.running_mean': rand(1).double()}
    adam = lambda w: {'state': {0: {'step': torch.tensor(5.0), 'exp_avg': rand(hidden, w), 'exp_avg_sq': rand(hidden, w).abs()},
                                1: {'step': torch.tensor(5.0), 'exp_avg': rand(hidden), 'exp_avg_sq': rand(hidden).abs()}},
                      'param_groups': [{'lr': 5e-5, 'params': [0, 1]}]}
    ckpt = {'model': model, 'optimizer': adam(width), 'assymetric_vf_nets': net(width + 4, 'model.'), 'assymetric_vf_optimizer': adam(width + 4),
            'epoch': 9200, 'frame': 2_411_724_800, 'last_mean_rewards': 642.8, 'amp': {'disc': {'layers.0.weight': rand(4, 860)}},
            'env_state': {'steps': 294400}}
    torch.save(ckpt, path)
    return ckpt


def test_widened_controller_plays_as_before(tmp_path):
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    solo_checkpoint(tmp_path / 'solo.pth')
    assert tools.widen(str(tmp_path / 'solo.pth'), str(tmp_path / 'wide.pth')) == 500
    solo, wide = FrozenActor(str(tmp_path / 'solo.pth'), 'cpu'), FrozenActor(str(tmp_path / 'wide.pth'), 'cpu')
    obs = torch.randn(16, 500) * 2
    played = solo.act(obs[:, :479])
    assert (played.abs() < 1.0).float().mean() > 0.5 and played.std() > 0.05, 'most of the draw is off the clamp'
    assert wide.width == 500 and torch.allclose(wide.act(obs), played, atol=1e-5)      # the sums run over more columns


def test_a_widened_controller_on_skills_plays_as_before(tmp_path):
    """A solo controller of the network `skills_actor`: the head reads the solo observation and gets the new
    inputs; the skills read the robot's own sensors and a skill and stay as they are."""
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    g = torch.Generator().manual_seed(3)
    rand = lambda *shape: torch.randn(*shape, generator=g)
    ckpt = solo_checkpoint(tmp_path / 'plain.pth')
    low = 465 + 64
    model = {'a2c_network.high_norm.running_mean': rand(479).double(), 'a2c_network.high_norm.running_var': (rand(479).abs() + 0.5).double(),
             'a2c_network.high_norm.count': torch.tensor(1000), 'a2c_network.high_mlp.0.weight': rand(12, 479) * 0.3,
             'a2c_network.high_mlp.0.bias': rand(12) * 0.1, 'a2c_network.high_out.weight': rand(64, 12), 'a2c_network.high_out.bias': rand(64) * 0.1,
             'a2c_network.low_mean': rand(low), 'a2c_network.low_var': rand(low).abs() + 0.5,
             'a2c_network.actor_mlp.0.weight': rand(8, low) * 0.1, 'a2c_network.actor_mlp.0.bias': rand(8) * 0.1,
             'a2c_network.mu.weight': rand(29, 8) * 0.05, 'a2c_network.mu.bias': rand(29) * 0.2}
    ckpt['model'] = model
    torch.save(ckpt, tmp_path / 'solo.pth')
    assert tools.widen(str(tmp_path / 'solo.pth'), str(tmp_path / 'wide.pth')) == 500
    wide_state = torch.load(tmp_path / 'wide.pth', weights_only=False)['model']
    assert wide_state['a2c_network.high_mlp.0.weight'].shape == (12, 500) and wide_state['a2c_network.high_norm.running_var'].shape == (500,)
    assert torch.equal(wide_state['a2c_network.high_norm.running_var'][479:], torch.ones(21, dtype=torch.float64))
    assert wide_state['a2c_network.actor_mlp.0.weight'].shape == (8, low) and wide_state['a2c_network.low_mean'].shape == (low,)
    solo, wide = FrozenActor(str(tmp_path / 'solo.pth'), 'cpu'), FrozenActor(str(tmp_path / 'wide.pth'), 'cpu')
    obs = torch.randn(16, 500) * 2
    played = solo.act(obs[:, :479])
    assert played.std() > 0.02
    assert wide.width == 500 and torch.allclose(wide.act(obs), played, atol=1e-5)


def test_widen_puts_the_new_columns_before_the_critics_private_numbers(tmp_path):
    before = solo_checkpoint(tmp_path / 'solo.pth')
    tools.widen(str(tmp_path / 'solo.pth'), str(tmp_path / 'wide.pth'), players=4)
    after = torch.load(tmp_path / 'wide.pth', weights_only=False)
    for part, width, prefix in (('model', 479, ''), ('assymetric_vf_nets', 483, 'model.')):
        for key in ('a2c_network.actor_mlp.0.weight', 'running_mean_std.running_mean', 'running_mean_std.running_var'):
            old, new = before[part][prefix + key], after[part][prefix + key]
            assert new.shape[-1] == width + 21 and new.dtype == old.dtype, key
            assert torch.equal(new[..., :479], old[..., :479]) and torch.equal(new[..., 500:], old[..., 479:]), key
            assert (new[..., 479:500] == (1.0 if key.endswith('running_var') else 0.0)).all(), key
    assert after['model']['a2c_network.critic_mlp.0.weight'].shape == (8, 500)
    assert torch.equal(after['model']['a2c_network.mu.weight'], before['model']['a2c_network.mu.weight'])
    for part, width in (('optimizer', 479), ('assymetric_vf_optimizer', 483)):
        for key in ('exp_avg', 'exp_avg_sq'):
            old, new = before[part]['state'][0][key], after[part]['state'][0][key]
            assert new.shape == (8, width + 21) and (new[:, 479:500] == 0).all() and torch.equal(new[:, 500:], old[:, 479:])
        assert torch.equal(after[part]['state'][1]['exp_avg'], before[part]['state'][1]['exp_avg'])
    assert after['epoch'] == 0 and after['frame'] == 0 and after['last_mean_rewards'] == -float('inf')
    assert torch.equal(after['amp']['disc']['layers.0.weight'], before['amp']['disc']['layers.0.weight'])


def test_widen_starts_the_envs_step_count_anew(tmp_path):
    """The 2v2 run's `reward_schedule` counts env steps from the run's own start, not from the controller's."""
    before = solo_checkpoint(tmp_path / 'solo.pth')
    assert before['env_state'] == {'steps': 294400}
    tools.widen(str(tmp_path / 'solo.pth'), str(tmp_path / 'wide.pth'))
    after = torch.load(tmp_path / 'wide.pth', weights_only=False)
    assert after['env_state'] == {'steps': 0} and after['epoch'] == 0 and after['frame'] == 0


def test_widen_refuses_a_checkpoint_that_is_not_solo(tmp_path):
    solo_checkpoint(tmp_path / 'solo.pth')
    tools.widen(str(tmp_path / 'solo.pth'), str(tmp_path / 'wide.pth'))
    with pytest.raises(ValueError, match='479'):
        tools.widen(str(tmp_path / 'wide.pth'), str(tmp_path / 'wider.pth'))
    assert not (tmp_path / 'wider.pth').exists()
    with pytest.raises(ValueError, match='players'):
        tools.widen(str(tmp_path / 'solo.pth'), str(tmp_path / 'wider.pth'), players=1)


# --- the 2v2 run: from the solo controller, against a league ----------------------------------------------------

CONFIG_2V2 = os.path.join(os.path.dirname(CONFIG), 'g1_soccer_2v2_amp.yaml')


def _small_run(config, train_dir, epochs, checkpoint=None, num_actors=None):
    """Train `config` (shrunk, with `num_actors` if given) for `epochs`; returns its yaml path and its newest checkpoint."""
    from rl_games.torch_runner import Runner
    cfg = config['params']['config']
    cfg.update(minibatch_size=512, max_epochs=epochs, max_frames=10 ** 9, train_dir=str(train_dir), games_to_track=16, save_frequency=1)
    if num_actors is not None:
        cfg['num_actors'] = num_actors
    cfg['central_value_config']['minibatch_size'] = 512
    cfg['amp'].update(disc_minibatch_size=256, disc_buffer_size=4096, disc_replay_samples=64)
    cfg['env_config'].update(report=0)
    os.makedirs(train_dir, exist_ok=True)
    path = os.path.join(train_dir, 'small.yaml')
    with open(path, 'w') as handle:
        yaml.safe_dump(config, handle)
    runner = Runner()
    runner.load(config)
    runner.reset()
    runner.run({'train': True, 'play': False, 'checkpoint': checkpoint})
    saved = [os.path.join(d, name) for d, _, files in os.walk(train_dir) for name in files if name.endswith('.pth')]
    return path, max(saved, key=os.path.getmtime)


def test_2v2_run_starts_from_a_widened_controller_and_is_measured_against_it(tmp_path):
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    with open(CONFIG) as handle:
        solo = yaml.safe_load(handle)
    solo['params']['config']['num_actors'] = 64
    solo_yaml, controller = _small_run(solo, tmp_path / 'solo', 1)

    params = tools._params(solo_yaml)                       # the league's actor is the trained policy's mean action
    env = tools.make_env(params, 8, seed=2)
    obs = env.reset()['obs']
    played = tools.load_player(params, controller, env)(obs, True).clamp(-1.0, 1.0)
    assert torch.allclose(FrozenActor(controller, env.device).act(obs), played, atol=1e-4)
    del env

    wide = str(tmp_path / 'wide.pth')
    assert tools.widen(controller, wide) == 500
    with open(CONFIG_2V2) as handle:
        two = yaml.safe_load(handle)
    cfg = two['params']['config']
    settings, amp = cfg['env_config'], cfg['amp']
    assert settings['team_size'] == 2 and settings['opponent'] == 'league' and 'assist' not in settings
    assert settings['league']['types'] == ['latest', 'latest', 'old', 'start']
    assert settings['league']['ckpt_dir'] == f"runs/{cfg['full_experiment_name']}/nn"
    assert settings['reward'] == solo['params']['config']['env_config']['reward'], 'the reward the controller was trained on'
    assert settings['reward']['upright'] == 1.5 and settings['reward']['face_ball'] == 1.0
    assert amp['controller_lr_scale'] == 0.1 and amp['controller_inputs'] == 479 and amp['restore_warmup_epochs'] == 200
    assert solo['params']['network'] == two['params']['network'], 'the same network, or the controller does not load'
    cfg['num_actors'] = 32
    amp['restore_warmup_epochs'] = 0
    settings['league'].update(start=wide, ckpt_dir=str(tmp_path / 'two' / cfg['full_experiment_name'] / 'nn'), refresh=20)
    two_yaml, trained = _small_run(two, tmp_path / 'two', 2, checkpoint=wide)
    assert os.path.dirname(trained) == settings['league']['ckpt_dir'], 'the run saves where its league looks'
    state = torch.load(trained, weights_only=False)
    assert state['model']['running_mean_std.running_mean'].shape == (500,) and state['epoch'] == 2

    result = tools.versus(two_yaml, trained, controller, players=8, seconds=1.0)
    assert result['player_steps'] == 8 * 50 and 'goal_share' in result
    mixed = tools.versus(two_yaml, trained, controller, players=8, seconds=1.0, mate=wide)       # a team of two networks
    assert mixed['player_steps'] == 8 * 50 and 'goal_share' in mixed


def test_a_team_of_two_networks_gives_every_scene_s_second_player_to_the_mate():
    policy = lambda obs, deterministic: obs * 0 + 1.0
    mate = lambda obs, deterministic: obs[:, :2] * 0 + (5.0 if deterministic else 7.0) + obs[:, :1]
    obs = torch.arange(6.0)[:, None].expand(6, 2).clone()
    actions = tools.team_of(policy, mate)(obs, True)
    assert torch.equal(actions[0::2], torch.ones(3, 2)), "the first player of a scene is the policy's"
    assert torch.equal(actions[1::2], 5.0 + torch.tensor([1.0, 3.0, 5.0])[:, None].expand(3, 2)), 'the second sees its own rows'



def test_sides_reads_which_way_round_the_ball_a_player_goes():
    """`tools.sides_of`: three signed readings of a player's left-right habit, each positive to its left
    (counter-clockwise from above): how fast it goes round the ball when near it, on which side of it the ball is
    when it is at its feet, and which way it turns when the ball is behind it. A policy that is its own mirror image
    reads as often positive as negative."""
    from rl_games.envs import mjlab_soccer_tools as tools
    ball = torch.zeros(6, 3)
    #                    round the ball     ball at its feet       ball behind it        far away       straight at it     lying
    pos = torch.tensor([[0.9, 0.0, 0.75], [0.6, 0.0, 0.75], [2.0, 0.0, 0.75], [8.0, 0.0, 0.75], [1.5, 0.0, 0.75], [2.0, 0.0, 0.2]])
    vel = torch.tensor([[0.0, 1.2, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    heading = torch.tensor([math.pi / 2, math.pi / 2, 0.0, math.pi, math.pi, 0.0])
    yaw_rate = torch.tensor([0.0, 0.0, -1.0, 2.0, 0.0, 1.0])
    got = tools.sides_of(pos, vel, heading, yaw_rate, ball)
    assert set(got) == {'round', 'feet', 'turn'}
    assert got['round'].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'counter-clockwise at 1.2 m/s, 0.9 m from the ball'
    assert got['feet'].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 'the ball is to the left of players 0 and 1, within a metre'
    assert got['turn'].tolist() == [0.0, 0.0, -1.0, 0.0, 0.0, 0.0], 'the ball is behind player 2, who turns right; player 5 is down'
    mirrored = tools.sides_of(pos * torch.tensor([1.0, -1.0, 1.0]), vel * torch.tensor([1.0, -1.0, 1.0]), -heading, -yaw_rate, ball)
    assert all(torch.equal(mirrored[key], -got[key]) for key in got)
    told = tools.side_shares({'round': torch.tensor([3.0, 1.0]), 'feet': torch.tensor([0.0, 0.0]), 'turn': torch.tensor([5.0, 5.0])})
    assert told == {'round_left': 0.75, 'feet_left': None, 'turn_left': 0.5, 'round_steps': 4, 'feet_steps': 0, 'turn_steps': 10}


def test_with_roles_shows_only_the_nearest_of_a_team_the_ball():
    """`tools.with_roles(policy, env)`: a rule on top of a policy that goes for the ball. Of every team the player
    nearest the ball sees what it sees; the second sees, in the ball's place, a spot 3.5 m goal-side of the ball and
    2.5 m towards the middle of the pitch (at rest), and the third a spot halfway between the ball and the goal the
    team defends. A player within 1.5 m of the real ball sees the real ball, whatever its turn."""
    from rl_games.envs import mjlab_soccer_vecenv as ve
    from rl_games.envs.dmc_soccer_motion import yaw_quat
    from rl_games.envs.mjlab_soccer import env_cfg as ec
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 12, team_size=3, pitch=[20.0, 14.0], ball_info=True, randomize=False, noise=False,
                               pushes=False, report=0, seed=3)
    game, device = env.game, env.device
    env.reset()
    env.env.episode_length_buf[:] = 0
    game.side[:, :3], game.side[:, 3:] = 1.0, -1.0                    # home defends the goal at x = -10
    #         home: nearest, second, third        away: third, within 1.5 m (second by distance), nearest
    where = [(1.0, 2.0), (-2.0, 2.0), (-5.0, -3.0), (8.0, 2.0), (3.0, 2.8), (2.6, 2.0)]
    yaws = [0.0, 0.5, -1.0, 3.0, 2.0, 3.14]
    for player, entity in enumerate(game.players):
        pos = torch.tensor([*where[player], gm.STAND_HEIGHT], device=device).expand(2, 3)
        game.set_player(player, None, pos, yaw_quat(torch.full((2,), yaws[player], device=device)), entity.data.default_joint_pos,
                        torch.zeros(2, 6, device=device), torch.zeros(2, mo.JOINTS, device=device))
    game.set_ball(None, torch.tensor([2.0, 2.0, 0.11], device=device).expand(2, 3), torch.zeros(2, 3, device=device))
    obs = env.step(torch.zeros(12, mo.JOINTS, device=device))[0]['obs']
    seen = []

    def policy(shown, deterministic):
        seen.append((shown.clone(), deterministic))
        return torch.zeros(len(shown), mo.JOINTS, device=device)

    assert tools.with_roles(policy, env)(obs, True).shape == (12, mo.JOINTS) and seen[0][1] is True
    shown, was = seen[0][0].reshape(2, 6, -1), obs.reshape(2, 6, -1)
    at = ec.PROPRIO_DIM                                                # the ball: x, y in the player's frame, height, velocity
    for player in (0, 4, 5):
        assert torch.equal(shown[:, player], was[:, player]), f'player {player} sees the ball'
    pos, heading, ball = game.root_position()[..., :2], game.heading, game.ball_position()[:, :2]   # player 4 is 1.28 m from the ball
    spots = {1: ball + torch.tensor([-3.5, -2.5], device=device),       # goal-side (-x for home), and from y = 2 towards the middle
             2: (ball + torch.tensor([-10.0, 0.0], device=device)) / 2,
             3: (ball + torch.tensor([10.0, 0.0], device=device)) / 2}
    for player, spot in spots.items():
        line = spot - pos[:, player]
        c, s = heading[:, player].cos(), heading[:, player].sin()
        want = torch.stack([c * line[:, 0] + s * line[:, 1], -s * line[:, 0] + c * line[:, 1]], dim=-1)
        assert torch.allclose(shown[:, player, at:at + 2], want, atol=1e-4), (player, shown[0, player, at:at + 2], want[0])
        assert torch.equal(shown[:, player, at + 2], was[:, player, at + 2]) and (shown[:, player, at + 3:at + 6] == 0).all()
        rest = torch.cat([shown[:, player, :at], shown[:, player, at + 6:]], dim=-1)
        assert torch.equal(rest, torch.cat([was[:, player, :at], was[:, player, at + 6:]], dim=-1)), 'nothing else is touched'
