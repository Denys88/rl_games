"""Measures, videos and the speed test of G1 soccer."""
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
    assert (placed['ball'][:, 0].abs() <= gm.SPAWN_HALF[0] + 1e-3).all() and (placed['ball'][:, 1].abs() <= gm.SPAWN_HALF[1] + 1e-3).all()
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


def test_speed_counts_robot_steps():
    result = tools.speed(team_size=2, scenes=4, steps=20)
    assert result['robots'] == 16 and result['robot_steps_per_second'] > 0 and result['scene_steps_per_second'] * 4 == pytest.approx(result['robot_steps_per_second'])


def test_evaluate_and_cli_from_a_checkpoint(tmp_path, capsys):
    from rl_games.torch_runner import Runner
    with open(CONFIG) as handle:
        config = yaml.safe_load(handle)
    cfg = config['params']['config']
    cfg.update(num_actors=64, minibatch_size=512, max_epochs=1, max_frames=10 ** 9, train_dir=str(tmp_path), games_to_track=16, save_frequency=1)
    cfg['central_value_config']['minibatch_size'] = 512
    cfg['amp'].update(disc_minibatch_size=256, disc_buffer_size=4096, disc_replay_samples=64)
    cfg['env_config'].update(report=0)
    path = str(tmp_path / 'small.yaml')
    with open(path, 'w') as handle:
        yaml.safe_dump(config, handle)
    runner = Runner()
    runner.load(config)
    runner.reset()
    runner.run({'train': True, 'play': False})
    checkpoint = [os.path.join(d, name) for d, _, files in os.walk(tmp_path) for name in files if name.endswith('.pth')][0]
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


def _small_run(config, train_dir, epochs, checkpoint=None):
    """Train `config` (shrunk) for `epochs`; returns its yaml path and its newest checkpoint."""
    from rl_games.torch_runner import Runner
    cfg = config['params']['config']
    cfg.update(minibatch_size=512, max_epochs=epochs, max_frames=10 ** 9, train_dir=str(train_dir), games_to_track=16, save_frequency=1)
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
