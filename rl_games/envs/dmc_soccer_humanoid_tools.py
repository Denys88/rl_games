"""Measure and film a humanoid soccer policy.

    python -m rl_games.envs.dmc_soccer_humanoid_tools evaluate --config CONFIG.yaml --checkpoint CKPT.pth
    python -m rl_games.envs.dmc_soccer_humanoid_tools video --config CONFIG.yaml --checkpoint CKPT.pth --out run.mp4

    python -m rl_games.envs.dmc_soccer_humanoid_tools getup --config CONFIG.yaml --checkpoint CKPT.pth
    python -m rl_games.envs.dmc_soccer_humanoid_tools left_alone --config CONFIG.yaml --checkpoint CKPT.pth
    python -m rl_games.envs.dmc_soccer_humanoid_tools loosen --checkpoint CKPT.pth --out LOOSE.pth
    python -m rl_games.envs.dmc_soccer_humanoid_tools to_command --checkpoint CKPT.pth --out COMMAND.pth

`evaluate` plays on the config's physics (the GPU) and prints, over all players: the seconds between falls,
the mean speed towards the ball while the ball is more than 3 m away, how often it is, the mean task reward
and the mean style reward as the checkpoint's own discriminator scores it. Episodes are as long as the
evaluation, so only a fall ends one. `video` plays one match on the CPU physics and follows the first player;
with `--fallen-start` both players start on the ground.

`follow` is for a command-following body (a config with `command`): it prints how the players keep a commanded
speed and direction and how they stop (see `measure_follow`). `--at-ball` makes every command of `evaluate` and
`video` "at the ball at 3 m/s". `to_command` writes a copy of a ball-chasing checkpoint for such a body.

`getup` starts every player on the ground and prints the share that stands from 8 s to 10 s. `left_alone`
plays the config's task with nobody put back after a fall and prints, besides `evaluate`'s numbers, the share
of steps players were not down and how many are down at the end. `loosen` writes a copy of a checkpoint whose
normalisers follow new data quickly (`--out`, `--count`), for continuing a run into a task with new states.
"""

import argparse
import math

import torch
import yaml

from rl_games.envs.dmc_soccer_humanoid import STANDING_HEAD, HumanoidSoccer
from rl_games.envs.dmc_soccer_humanoid_sim import CONTROL_TIMESTEP, SPAWN_FRACTION

AT_BALL = {'mix': {'ball': 1.0}, 'speed': [3.0, 3.0], 'stop_prob': 0.0}     # every command: at the ball at 3 m/s


def _params(config_path):
    with open(config_path) as stream:
        return yaml.safe_load(stream)['params']


def command_with(config, **changes):
    """The `command` setting of a config's `config` section with `changes` laid over it."""
    command = config.get('env_config', {}).get('command')
    if not command:
        raise ValueError('the config has no command: it is not a command-following body')
    return {**({} if command is True else dict(command)), **changes}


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
    `style_reward` when a `judge` is given, and what the physics did wrong meanwhile: `matches_restarted` (after
    a non-finite state) and `matches_overflowed` (matches that ran out of contact or constraint room, the largest
    count over the kinds of overflow: raise nconmax or njmax)."""
    steps = int(round(seconds / CONTROL_TIMESTEP))
    obs = env.reset()
    env.pop_stats()
    restarted = env.sim.health(clear=False)['diverged']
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
    health = env.sim.health()
    result['matches_restarted'] = health.pop('diverged') - restarted
    result['matches_overflowed'] = max(health.values(), default=0)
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


@torch.no_grad()
def measure_follow(env, policy, speeds=(1.0, 2.0, 3.0, 4.0), deterministic=True, lead=1.5, seconds=4.0, settle=2.0):
    """How a body follows commands, on an env with external commands where nobody is put back. For each speed:
    a fresh start, `lead` seconds at 2 m/s towards a random spot of the pitch, then a new direction (towards
    another random spot) at the speed for `seconds`. Returns per speed `speed_<s>`: the mean speed along the
    commanded direction from `settle` seconds after the change on, `within_20deg_<s>`: the share of players
    moving within 20 degrees of it at `settle` seconds, and `counted_<s>`: the share of players that stayed
    inside the field lines, who alone are counted. A last pass at speed 0 gives `stop_speed` (the mean speed
    over the ground from `settle` on), `stop_standing` (the share with the head above 1 m all that time) and
    `stop_counted`."""
    if env.command is None or not env.command['external']:
        raise ValueError('measure_follow sets the commands itself: the env needs command with external: True')
    sim, m, p = env.sim, env.num_matches, env.players
    steps = lambda time: int(round(time / CONTROL_TIMESTEP))

    def to_a_spot():
        half = SPAWN_FRACTION * sim.bank_field[sim.pitch][:, None, :2]
        return env._cmd_uniform(m, p, 2, low=-1.0, high=1.0) * half - sim.root_position()[..., :2]

    result = {}
    for speed in tuple(speeds) + (0.0,):
        env.reset()
        env.set_commands(to_a_spot(), torch.full((m, p), 2.0))
        obs = env.observe()
        for _ in range(steps(lead)):
            obs = env.step(policy(obs, deterministic))[0]
        env.set_commands(to_a_spot(), torch.full((m, p), float(speed)))
        obs = env.observe()
        inside = torch.ones(m, p, dtype=torch.bool, device=env.device)
        standing = inside.clone()
        along, ground = torch.zeros(m, p, dtype=torch.float64, device=env.device), torch.zeros(m, p, dtype=torch.float64, device=env.device)
        on_course, counted_steps = None, 0
        for step in range(1, steps(seconds) + 1):
            obs = env.step(policy(obs, deterministic))[0]
            velocity = sim.root_velocity()[..., :2]
            inside &= (sim.root_position()[..., :2].abs() <= sim.bank_field[sim.pitch][:, None, :2]).all(dim=-1)
            pace = (velocity * env.cmd_dir).sum(dim=-1)
            if step == steps(settle):
                on_course = pace > math.cos(math.radians(20.0)) * velocity.norm(dim=-1).clamp_min(0.1)
            if step >= steps(settle):
                along += pace.double()
                ground += velocity.norm(dim=-1).double()
                standing &= sim.head_height() > STANDING_HEAD
                counted_steps += 1
        share = float(inside.double().mean())
        mean = lambda values: float(values[inside].double().mean()) if inside.any() else float('nan')
        if speed > 0:
            result[f'speed_{speed:g}'] = mean(along / counted_steps)
            result[f'within_20deg_{speed:g}'] = mean(on_course)
            result[f'counted_{speed:g}'] = share
        else:
            result.update(stop_speed=mean(ground / counted_steps), stop_standing=mean(standing), stop_counted=share)
    return result


def follow(config_path, checkpoint, players=2048, seed=5, deterministic=True, **overrides):
    """`measure_follow` on the config's env: its players start on their feet and nobody is put back. The pitch
    is three times the config's (the body sees none of it): on the 1v1 pitch a run of 4 s at 4 m/s seldom
    fits, and counting only those who stay inside would leave out the players who follow best."""
    params = _params(config_path)
    env = make_env(params, players, seed=seed, **{'pitch_scale': 3.0, **overrides, 'command': command_with(params['config'], external=True),
                                                  'fall_init_prob': 0.0, 'demo_init_prob': 0.0, 'recovery_episode_prob': 1.0,
                                                  'recovery_steps': 100000, 'episode_seconds': 1000.0})
    return measure_follow(env, load_player(params, checkpoint, env), deterministic=deterministic)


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
    changed = _set_counts(state, count)
    torch.save(state, out)
    return changed


def _set_counts(state, count):
    changed = []
    for name, value in state['model'].items():
        if name.endswith('mean_std.count'):
            state['model'][name] = torch.full_like(value, count)
            changed.append(name)
    norm = (state.get('amp') or {}).get('disc_obs_norm')
    if norm is not None and 'count' in norm:
        norm['count'] = torch.full_like(norm['count'], count)
        changed.append('amp.disc_obs_norm.count')
    return changed


COMMAND_SPEED_MEAN, COMMAND_SPEED_VAR = 2.0, 1.5       # the new input's normaliser until the data sets it


def to_command(checkpoint, out, count=20_000_000):
    """Write to `out` a copy of a 1v1 humanoid soccer checkpoint (265 inputs) for the command-following body
    (`command_obs_layout`, 203 inputs). The first layers and the observation normaliser keep the columns of the
    player's own body and of the ball's sensors, which become the command's target point: the policy then runs
    at that point as it ran at a ball at rest. What it no longer sees (the pitch, the opponent)
    counts as its mean, and the commanded speed is a new input with no weight yet. Adam's moments are rewritten
    alike, the frame and epoch counts start at 0, and the normalisers are loosened as by `loosen_normalizers`.
    Returns `inputs`, `new_columns` and the `counts` changed."""
    import os
    from rl_games.envs.dmc_soccer_humanoid import command_obs_layout
    from rl_games.envs.dmc_soccer_humanoid_sim import obs_layout
    if os.path.abspath(checkpoint) == os.path.abspath(out):
        raise ValueError('to_command: out is the same file as the checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = state['model']
    start, at = {}, 0
    for key, width in obs_layout(1):
        start[key], at = at, at + width
    mean = model.get('running_mean_std.running_mean')
    if mean is None or mean.numel() != at or 'a2c_network.actor_mlp.0.weight' not in model:
        raise ValueError(f'to_command: {checkpoint} is not a 1v1 humanoid soccer policy with {at} inputs and an MLP actor')
    source = {'command_target': 'ball_ego_position', 'command_target_velocity': 'ball_ego_linear_velocity',
              'command_target_spin': 'ball_ego_angular_velocity'}
    columns = []
    for key, width in command_obs_layout():
        first = start.get(source.get(key, key))
        columns += [-1] * width if first is None else list(range(first, first + width))
    index = torch.tensor(columns)
    new, take = index < 0, index.clamp_min(0)

    def pick(tensor, fill):
        picked = tensor[..., take].clone()
        picked[..., new] = fill
        return picked

    model['running_mean_std.running_mean'] = pick(mean, COMMAND_SPEED_MEAN)
    model['running_mean_std.running_var'] = pick(model['running_mean_std.running_var'], COMMAND_SPEED_VAR)
    for name in list(model):
        if name.endswith('_mlp.0.weight') and model[name].shape[1] == at:
            model[name] = pick(model[name], 0.0)
    for moments in (state.get('optimizer') or {}).get('state', {}).values():
        for key in ('exp_avg', 'exp_avg_sq'):
            value = moments.get(key)
            if torch.is_tensor(value) and value.ndim == 2 and value.shape[1] == at:
                moments[key] = pick(value, 0.0)
    state.update(frame=0, epoch=0, env_state=None, last_mean_rewards=-1e9)
    counts = _set_counts(state, count)
    torch.save(state, out)
    return {'inputs': len(columns), 'new_columns': int(new.sum()), 'counts': counts}


def evaluate(config_path, checkpoint, players=2048, seconds=60.0, seed=5, deterministic=True, **overrides):
    params = _params(config_path)
    env = make_env(params, players, seed=seed, episode_seconds=seconds, **overrides)
    return measure(env, load_player(params, checkpoint, env), seconds, deterministic, load_judge(params, checkpoint, env))


def video(config_path, checkpoint, out, seconds=20.0, seed=1, width=960, height=540, deterministic=True, **overrides):
    """One match on the CPU physics, the camera following the first player, written to `out` at real-time speed."""
    import cv2
    import mujoco
    params = _params(config_path)
    team_size = overrides.get('team_size', params['config'].get('env_config', {}).get('team_size', 1))
    env = make_env(params, 2 * int(team_size), seed=seed,
                   **{'pitch_grid': 1, **overrides, 'physics': 'mujoco', 'device': 'cpu', 'episode_seconds': seconds + 1.0})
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
    parser.add_argument('command', choices=('evaluate', 'video', 'getup', 'left_alone', 'follow', 'loosen', 'to_command'))
    parser.add_argument('--config')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--players', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=5)
    parser.add_argument('--sampled', action='store_true', help='sample actions instead of taking the mean')
    parser.add_argument('--out', default='humanoid_soccer.mp4')
    parser.add_argument('--fallen-start', action='store_true', help='video: both players start on the ground')
    parser.add_argument('--left-alone', action='store_true', help='video: nobody is put back after a fall, as in a game')
    parser.add_argument('--at-ball', action='store_true', help='evaluate, left_alone, video: every command is at the ball at 3 m/s')
    parser.add_argument('--team-size', type=int, help='evaluate, follow, getup: players a side, instead of the config\'s')
    parser.add_argument('--standing-starts', action='store_true', help='evaluate: every episode starts on its feet')
    parser.add_argument('--count', type=int, default=20_000_000, help='loosen: the samples the normalisers count as')
    args = parser.parse_args(argv)
    if args.command == 'loosen':
        changed = loosen_normalizers(args.checkpoint, args.out, args.count)
        print(f'saved {args.out}: {", ".join(changed)} set to {args.count}')
        return changed
    if args.command == 'to_command':
        report = to_command(args.checkpoint, args.out, args.count)
        print(f"saved {args.out}: {report['inputs']} inputs, {report['new_columns']} of them new; {', '.join(report['counts'])} set to {args.count}")
        return report
    if not args.config:
        parser.error(f'{args.command} needs --config')
    extra = {}
    if args.team_size:                  # the contact and constraint room is per match: it grows with the players
        env_config = _params(args.config)['config'].get('env_config', {})
        grow = args.team_size / int(env_config.get('team_size', 1))
        extra = {'team_size': args.team_size, **{key: int(round(env_config[key] * grow)) for key in ('njmax', 'nconmax') if env_config.get(key)}}
    if args.standing_starts:
        extra.update(fall_init_prob=0.0, demo_init_prob=0.0)
    if args.at_ball:
        extra['command'] = command_with(_params(args.config)['config'], **AT_BALL)
    if args.command == 'evaluate':
        result = evaluate(args.config, args.checkpoint, args.players, args.seconds or 60.0, args.seed, not args.sampled, **extra)
    elif args.command == 'getup':
        result = getup(args.config, args.checkpoint, args.players, args.seed, not args.sampled, **extra)
    elif args.command == 'follow':
        result = follow(args.config, args.checkpoint, args.players, args.seed, not args.sampled, **extra)
    elif args.command == 'left_alone':
        result = left_alone(args.config, args.checkpoint, args.players, args.seconds or 60.0, args.seed, not args.sampled, **extra)
    else:
        fallen = {'fall_init_prob': 1.0, 'demo_init_prob': 0.0, 'recovery_steps': 100000} if args.fallen_start else {}
        if args.left_alone:
            fallen = {'fall_init_prob': 0.0, 'demo_init_prob': 0.0, **fallen, 'recovery_episode_prob': 1.0, 'recovery_steps': 100000}
        result = video(args.config, args.checkpoint, args.out, args.seconds or 20.0, args.seed, deterministic=not args.sampled,
                       **fallen, **extra)
        print(f'saved {args.out}')
    print(', '.join(f'{key} {value:.3f}' if isinstance(value, float) else f'{key} {value}' for key, value in result.items()))
    return result


if __name__ == '__main__':
    main()
