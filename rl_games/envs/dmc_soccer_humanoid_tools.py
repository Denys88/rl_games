"""Measure and film a humanoid soccer policy.

    python -m rl_games.envs.dmc_soccer_humanoid_tools evaluate --config CONFIG.yaml --checkpoint CKPT.pth
    python -m rl_games.envs.dmc_soccer_humanoid_tools video --config CONFIG.yaml --checkpoint CKPT.pth --out run.mp4

    python -m rl_games.envs.dmc_soccer_humanoid_tools getup --config CONFIG.yaml --checkpoint CKPT.pth
    python -m rl_games.envs.dmc_soccer_humanoid_tools left_alone --config CONFIG.yaml --checkpoint CKPT.pth
    python -m rl_games.envs.dmc_soccer_humanoid_tools loosen --checkpoint CKPT.pth --out LOOSE.pth

`evaluate` plays on the config's physics (the GPU) and prints, over all players: the seconds between falls,
the mean speed towards the ball while the ball is more than 3 m away, how often it is, the mean task reward
and the mean style reward as the checkpoint's own discriminator scores it. Episodes are as long as the
evaluation, so only a fall ends one. `video` plays one match on the CPU physics and follows the first player;
with `--fallen-start` both players start on the ground.

`getup` starts every player on the ground and prints the share that stands from 8 s to 10 s. `left_alone`
plays the config's task with nobody put back after a fall and prints, besides `evaluate`'s numbers, the share
of steps players were not down and how many are down at the end. `loosen` writes a copy of a checkpoint whose
normalisers follow new data quickly (`--out`, `--count`), for continuing a run into a task with new states.
"""

import argparse

import torch
import yaml

from rl_games.envs.dmc_soccer_humanoid import STANDING_HEAD, HumanoidSoccer
from rl_games.envs.dmc_soccer_humanoid_sim import CONTROL_TIMESTEP


def _params(config_path):
    with open(config_path) as stream:
        return yaml.safe_load(stream)['params']


def make_env(params, players, **overrides):
    env_config = {**params['config'].get('env_config', {}), 'report': False, 'recovery_assist': 0.0, **overrides}
    if not env_config['recovery_assist']:               # a measure is of the policy by itself, without the training's help
        env_config.pop('recovery_assist_steps', None)
        env_config.pop('recovery_assist_adapt', None)
    return HumanoidSoccer('humanoid_tools', players, **env_config)


def load_player(params, checkpoint, env):
    """The checkpoint's policy as `policy(obs, deterministic) -> actions`, on the env's device."""
    from copy import deepcopy
    from rl_games.torch_runner import Runner
    params = deepcopy(params)
    params['config'].update(env_info=env.get_env_info(), num_actors=env.num_actors,
                            device=str(env.device), device_name=str(env.device))
    params['config'].setdefault('player', {})['device_name'] = str(env.device)
    runner = Runner()
    runner.load({'params': params})
    player = runner.create_player()
    player.restore(checkpoint)
    player.has_batch_dimension = True
    return lambda obs, deterministic: player.get_action(obs, is_deterministic=deterministic)


def load_judge(params, checkpoint, env):
    """The checkpoint's discriminator as `judge(disc_obs) -> style reward`, or None if it has none."""
    from rl_games.algos_torch import amp
    from rl_games.algos_torch.amp_continuous import AMP_DEFAULTS
    from rl_games.algos_torch.running_mean_std import RunningMeanStd
    state = torch.load(checkpoint, map_location=env.device, weights_only=False).get('amp')
    if state is None:
        return None
    config = {**AMP_DEFAULTS, **params['config'].get('amp', {})}
    disc = amp.Discriminator(env.disc_obs_dim, tuple(config['disc_units'])).to(env.device)
    disc.load_state_dict(state['disc'])
    norm = RunningMeanStd((env.disc_obs_dim,)).to(env.device)
    norm.load_state_dict(state['disc_obs_norm'])
    norm.eval()
    return lambda rows: amp.disc_reward(disc(norm(rows)), config['disc_reward_scale']).squeeze(-1)


@torch.no_grad()
def measure(env, policy, seconds, deterministic=True, judge=None, on_step=None):
    """Play `seconds` on `env` and return its statistics (see `HumanoidSoccer.pop_stats`), with the mean
    `style_reward` when a `judge` is given."""
    steps = int(round(seconds / CONTROL_TIMESTEP))
    obs = env.reset()
    env.pop_stats()
    style = 0.0
    for step in range(steps):
        obs, _, _, infos = env.step(policy(obs, deterministic))
        if judge is not None:
            style += float(judge(infos['disc_obs']).mean())
        if on_step is not None:
            on_step(step)
    result = env.pop_stats()
    if judge is not None:
        result['style_reward'] = style / steps
    return result


def measure_getup(env, policy, deterministic=True, seconds=10.0, stand_from=8.0):
    """Play `seconds` on `env`, where every player starts on the ground and nobody is put back, and return
    `standing`: the share of players whose head is above 1 m at every step from `stand_from` on, and
    `median_seconds_to_stand`: when those players first had it there (nan if nobody stands)."""
    steps, first = int(round(seconds / CONTROL_TIMESTEP)), int(round(stand_from / CONTROL_TIMESTEP))
    obs = env.reset()
    standing = torch.ones(env.num_matches, env.players, dtype=torch.bool, device=env.device)
    stood_at = torch.full((env.num_matches, env.players), -1, dtype=torch.long, device=env.device)
    for step in range(1, steps + 1):
        obs, _, dones, _ = env.step(policy(obs, deterministic))
        if torch.as_tensor(dones).any():
            raise ValueError('measure_getup: a player was reset; the env needs recovery_steps and episode_seconds '
                             f'beyond {seconds} s')
        up = env.sim.head_height() > STANDING_HEAD
        stood_at = torch.where(up & (stood_at < 0), torch.full_like(stood_at, step), stood_at)
        if step >= first:
            standing &= up
    times = stood_at[standing].double() * CONTROL_TIMESTEP
    return {'standing': float(standing.double().mean()),
            'median_seconds_to_stand': float(times.median()) if times.numel() else float('nan')}


def getup(config_path, checkpoint, players=2048, seed=5, deterministic=True, **overrides):
    """`measure_getup` on the config's env with every player starting on the ground."""
    params = _params(config_path)
    env = make_env(params, players, seed=seed, **{**overrides, 'fall_init_prob': 1.0, 'demo_init_prob': 0.0, 'recovery_episode_prob': 0.0,
                                                  'recovery_steps': 400, 'episode_seconds': 12.0})
    return measure_getup(env, load_player(params, checkpoint, env), deterministic)


def left_alone(config_path, checkpoint, players=2048, seconds=60.0, seed=5, deterministic=True, **overrides):
    """`evaluate` with nobody put back after a fall, and `down_at_end`: the players down after the last step."""
    params = _params(config_path)
    steps = int(round(seconds / CONTROL_TIMESTEP))
    env = make_env(params, players, seed=seed, **{**overrides, 'fall_init_prob': 0.0, 'demo_init_prob': 0.0, 'recovery_episode_prob': 1.0,
                                                  'recovery_steps': steps + 100, 'episode_seconds': seconds + 3.0})
    result = measure(env, load_player(params, checkpoint, env), seconds, deterministic, load_judge(params, checkpoint, env))
    result['down_at_end'] = int(env.sim.down().sum())
    return result


def loosen_normalizers(checkpoint, out, count=20_000_000):
    """Write a copy of `checkpoint` to `out` whose running normalisers (observations, value, discriminator
    observations) keep their means and variances but count as only `count` samples, so that they follow new
    data within about that many samples. A run continued into a task with states it has never seen needs it:
    after billions of samples the statistics hardly move, and inputs far outside them are clipped at 5
    standard deviations. Returns the names of the counts it changed."""
    import os
    if os.path.abspath(checkpoint) == os.path.abspath(out):
        raise ValueError('loosen_normalizers: out is the same file as the checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    changed = []
    for name, value in state['model'].items():
        if name.endswith('mean_std.count'):
            state['model'][name] = torch.full_like(value, count)
            changed.append(name)
    norm = (state.get('amp') or {}).get('disc_obs_norm')
    if norm is not None and 'count' in norm:
        norm['count'] = torch.full_like(norm['count'], count)
        changed.append('amp.disc_obs_norm.count')
    torch.save(state, out)
    return changed


def evaluate(config_path, checkpoint, players=2048, seconds=60.0, seed=5, deterministic=True, **overrides):
    params = _params(config_path)
    env = make_env(params, players, seed=seed, episode_seconds=seconds, **overrides)
    return measure(env, load_player(params, checkpoint, env), seconds, deterministic, load_judge(params, checkpoint, env))


def video(config_path, checkpoint, out, seconds=20.0, seed=1, width=960, height=540, deterministic=True, **overrides):
    """One match on the CPU physics, the camera following the first player, written to `out` at real-time speed."""
    import cv2
    import mujoco
    params = _params(config_path)
    env = make_env(params, 2 * int(params['config'].get('env_config', {}).get('team_size', 1)), seed=seed,
                   **{'pitch_grid': 1, **overrides, 'physics': 'mujoco', 'device': 'cpu', 'episode_seconds': seconds})
    sim = env.sim
    model = sim.mj_models[int(sim.pitch[0])]
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    renderer = mujoco.Renderer(model, height, width)
    camera = mujoco.MjvCamera()
    camera.type, camera.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, int(sim.layout.root_body[0])
    camera.distance, camera.elevation, camera.azimuth = 6.0, -12.0, 120.0
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), 1.0 / CONTROL_TIMESTEP, (width, height))

    def frame(step):
        renderer.update_scene(sim.physics.datas[0], camera)
        writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))

    result = measure(env, load_player(params, checkpoint, env), seconds, deterministic, on_step=frame)
    writer.release()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('command', choices=('evaluate', 'video', 'getup', 'left_alone', 'loosen'))
    parser.add_argument('--config')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--players', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=5)
    parser.add_argument('--sampled', action='store_true', help='sample actions instead of taking the mean')
    parser.add_argument('--out', default='humanoid_soccer.mp4')
    parser.add_argument('--fallen-start', action='store_true', help='video: both players start on the ground')
    parser.add_argument('--count', type=int, default=20_000_000, help='loosen: the samples the normalisers count as')
    args = parser.parse_args(argv)
    if args.command == 'loosen':
        changed = loosen_normalizers(args.checkpoint, args.out, args.count)
        print(f'saved {args.out}: {", ".join(changed)} set to {args.count}')
        return changed
    if not args.config:
        parser.error(f'{args.command} needs --config')
    if args.command == 'evaluate':
        result = evaluate(args.config, args.checkpoint, args.players, args.seconds or 60.0, args.seed, not args.sampled)
    elif args.command == 'getup':
        result = getup(args.config, args.checkpoint, args.players, args.seed, not args.sampled)
    elif args.command == 'left_alone':
        result = left_alone(args.config, args.checkpoint, args.players, args.seconds or 60.0, args.seed, not args.sampled)
    else:
        fallen = {'fall_init_prob': 1.0, 'demo_init_prob': 0.0, 'recovery_steps': 100000} if args.fallen_start else {}
        result = video(args.config, args.checkpoint, args.out, args.seconds or 20.0, args.seed, deterministic=not args.sampled,
                       **fallen)
        print(f'saved {args.out}')
    print(', '.join(f'{key} {value:.3f}' if isinstance(value, float) else f'{key} {value}' for key, value in result.items()))
    return result


if __name__ == '__main__':
    main()
