"""Measures, videos and the speed test of G1 soccer on mjlab (see docs/MJLAB_G1_SOCCER.md).

    python -m rl_games.envs.mjlab_soccer_tools evaluate --config CONFIG --checkpoint CKPT [--players 2048 --seconds 60]
    python -m rl_games.envs.mjlab_soccer_tools getup    --config CONFIG --checkpoint CKPT
    python -m rl_games.envs.mjlab_soccer_tools reach    --config CONFIG --checkpoint CKPT
    python -m rl_games.envs.mjlab_soccer_tools video    --config CONFIG --checkpoint CKPT --out OUT.mp4 [--seconds 20]
    python -m rl_games.envs.mjlab_soccer_tools broadcast --config CONFIG --checkpoint HOME.pth [--away AWAY.pth] [--out OUT.mp4] [--keep MATCH] [--seconds 100 --names BLUE RED]
    python -m rl_games.envs.mjlab_soccer_tools draw     --match MATCH --out OUT.mp4
    python -m rl_games.envs.mjlab_soccer_tools speed    --team-size 2 --scenes 2048
    python -m rl_games.envs.mjlab_soccer_tools widen    --checkpoint SOLO.pth --out WIDE.pth [--players 4]
    python -m rl_games.envs.mjlab_soccer_tools versus   --config CONFIG --checkpoint CKPT --opponent OTHER.pth [--mate CKPT2]
    python -m rl_games.envs.mjlab_soccer_tools population --configs A.yaml B.yaml C.yaml D.yaml [--checkpoint START.pth | A.pth B.pth C.pth D.pth]

`--players` counts the players the policy plays (in a league config the home team's; the away team comes on top).

Every measure is of the policy by itself: no helping pull, nobody put back after a fall, no match ending
inside the measure. The robot keeps the training's randomisation, sensor noise and shoves.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import yaml

from rl_games.algos_torch.torch_ext import _strip_compile_prefix
from rl_games.envs.mjlab_soccer import env_cfg as ec
from rl_games.envs.mjlab_soccer_vecenv import MjlabSoccerVecEnv


def _params(config_path):
    with open(config_path) as stream:
        return yaml.safe_load(stream)['params']


def _env(name, players, **settings):
    from rl_games.envs.mjlab_soccer.orders import make
    return make(name, players, **settings)


def make_env(params, players, **overrides):
    """The config's env for a measure: every player starts on a walking or running frame unless `spawn` says
    otherwise, there is no helping pull, and no report lines."""
    env_config = {**params['config'].get('env_config', {}), 'report': 0, 'assist': None, 'spawn': {}, **overrides}
    return _env('g1_soccer_tools', players, **env_config)


def load_player(params, checkpoint, env):
    """The checkpoint's policy as `policy(obs, deterministic) -> actions`, on the env's device."""
    from copy import deepcopy
    from rl_games.torch_runner import Runner
    params = deepcopy(params)
    params['config'].update(env_info=env.get_env_info(), num_actors=env.num_actors, device=str(env.device), device_name=str(env.device))
    params['config'].setdefault('player', {})['device_name'] = str(env.device)
    runner = Runner()
    runner.load({'params': params})
    player = runner.create_player()
    player.restore(checkpoint)
    player.has_batch_dimension = True
    return lambda obs, deterministic: player.get_action(obs, is_deterministic=deterministic)


def _start(env):
    obs = env.reset()
    env.env.episode_length_buf[:] = 0           # the env spreads the matches' clocks for training; a measure starts them together
    return obs


@torch.no_grad()
def measure(env, policy, seconds, deterministic=True, on_step=None):
    """Play `seconds` and return the env's statistics (`MjlabSoccerVecEnv.pop_stats`). The env's matches must be
    longer than `seconds`."""
    obs = _start(env)
    env.pop_stats()
    for step in range(int(round(seconds / env.step_dt))):
        obs = env.step(policy(obs['obs'], deterministic))[0]
        if on_step is not None:
            on_step(step)
    return env.pop_stats()


@torch.no_grad()
def measure_getup(env, policy, seconds=10.0, stand_from=8.0, deterministic=True):
    """Play `seconds` from the env's starts (make it with `spawn={'lying': 1.0}`). `standing`: the share of
    players whose pelvis is above the standing height on every step after `stand_from`;
    `median_seconds_to_stand`: to the first step above it (inf if fewer than half ever stand)."""
    from rl_games.envs.mjlab_soccer.game import UP_HEIGHT
    obs = _start(env)
    started_down = float(env.game.down()[:, :env.controlled].float().mean())
    first_up = torch.full((env.num_actors,), math.inf, device=env.device)
    standing = torch.ones(env.num_actors, dtype=torch.bool, device=env.device)
    for step in range(int(round(seconds / env.step_dt))):
        obs = env.step(policy(obs['obs'], deterministic))[0]
        now = (step + 1) * env.step_dt
        up = env.game.root_position()[:, :env.controlled, 2].reshape(-1) > UP_HEIGHT
        first_up = torch.where(up & first_up.isinf(), torch.full_like(first_up, now), first_up)
        if now > stand_from:
            standing &= up
    return {'players': env.num_actors, 'started_down': started_down, 'standing': float(standing.float().mean()),
            'stood_once': float(first_up.isfinite().float().mean()), 'median_seconds_to_stand': float(first_up.median())}


@torch.no_grad()
def measure_reach(env, policy, distance=5.0, seconds=10.0, settle=2.0, reach=0.5, deterministic=True, on_placed=None):
    """One player a scene. After `settle` seconds of play the ball is put `distance` from the player, at rest,
    inside the pitch. `reached`: the share of players that come within `reach` of it in `seconds`; `speed`: the
    mean over ALL players of the speed of the approach, (distance - reach) over the time taken, and for a
    player that does not arrive what it closed of the distance over `seconds`."""
    from rl_games.envs.mjlab_soccer.env_cfg import PROPRIO_DIM
    from rl_games.envs.mjlab_soccer.scene import BALL_RADIUS
    if env.players != 1:
        raise ValueError(f'the reach measure is for one player a scene (team_size 0); this env has {env.players}')
    game, n = env.game, env.num_envs
    obs = _start(env)
    for _ in range(int(round(settle / env.step_dt))):
        obs = env.step(policy(obs['obs'], deterministic))[0]
    player = game.root_position()[:, 0, :2]
    half = torch.tensor(game.spawn_half, device=env.device)
    towards_centre = torch.where(player[:, :1] > 0, -1.0, 1.0) * torch.tensor([distance, 0.0], device=env.device)
    spot, open_ = player + towards_centre, torch.ones(n, dtype=torch.bool, device=env.device)
    for _ in range(20):                         # a random direction that keeps the ball on the pitch
        angle = 2 * math.pi * torch.rand(n, generator=env.rng, device=env.device)
        tried = player + distance * torch.stack([angle.cos(), angle.sin()], dim=-1)
        fits = open_ & (tried.abs() <= half).all(dim=-1)
        spot, open_ = torch.where(fits[:, None], tried, spot), open_ & ~fits
    game.set_ball(None, torch.cat([spot, torch.full((n, 1), BALL_RADIUS, device=env.device)], dim=-1), torch.zeros(n, 3, device=env.device))
    game.refresh()
    obs['obs'][:, PROPRIO_DIM:] = game.observe().reshape(env.num_actors, -1)
    if on_placed is not None:
        on_placed()
    taken = torch.full((n,), math.inf, device=env.device)
    for step in range(int(round(seconds / env.step_dt))):
        obs = env.step(policy(obs['obs'], deterministic))[0]
        gap = (game.ball_position()[:, :2] - game.root_position()[:, 0, :2]).norm(dim=-1)
        taken = torch.where((gap < reach) & taken.isinf(), torch.full_like(taken, (step + 1) * env.step_dt), taken)
    arrived = taken.isfinite()
    speed = torch.where(arrived, (distance - reach) / taken, (distance - gap).clamp_min(0.0) / seconds)
    return {'players': n, 'reached': float(arrived.float().mean()), 'speed': float(speed.mean()),
            'median_seconds_to_reach': float(taken.median())}


def film(env, policy, out, seconds=20.0, width=960, height=540, camera='follow', deterministic=True):
    """Play `seconds` of the env's first scene into `out` (H.264, real-time speed). `camera`: 'follow' the
    first player or the 'ball' (from above the side line), or the whole 'pitch'. Returns the measure of what was played. Without shadows: MuJoCo's shadow
    map covers a few metres round the camera's target, the walls' shadows are cut off at its edge, and the floor
    flickers with dark patches as the camera moves."""
    import imageio_ffmpeg
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from mjlab.viewer.viewer_config import ViewerConfig
    if camera == 'follow':
        view = ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_ROOT, entity_name=env.names[0], distance=5.0, elevation=-15.0,
                            azimuth=120.0, width=width, height=height, max_extra_envs=0, enable_shadows=False)
    elif camera == 'ball':
        view = ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_ROOT, entity_name='ball', distance=9.0, elevation=-30.0,
                            azimuth=90.0, width=width, height=height, max_extra_envs=0, enable_shadows=False)
    elif camera == 'pitch':
        view = ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, lookat=(0.0, 0.0, 0.0), distance=17.0, elevation=-50.0,
                            azimuth=90.0, width=width, height=height, max_extra_envs=0, enable_shadows=False)
    else:
        raise ValueError(f"camera: 'follow', 'ball' or 'pitch'; got {camera!r}")
    sim = env.env.sim
    renderer = OffscreenRenderer(model=sim.mj_model, cfg=view, scene=env.env.scene, sim_model=sim.model, expanded_fields=sim.expanded_fields)
    renderer.initialize()
    writer = imageio_ffmpeg.write_frames(out, (width, height), fps=int(round(1.0 / env.step_dt)), codec='libx264', pix_fmt_in='rgb24',
                                         pix_fmt_out='yuv420p', macro_block_size=2, output_params=['-crf', '20', '-movflags', '+faststart'])
    writer.send(None)

    def frame(step):
        renderer.update(sim.data)
        writer.send(np.ascontiguousarray(renderer.render()))

    try:
        return measure(env, policy, seconds, deterministic, on_step=frame)
    finally:
        writer.close()
        renderer.close()


@torch.no_grad()
def film_match(env, policy, out, seconds=100.0, names=('BLUE', 'RED'), caption='', width=1920, height=1080, deterministic=True, workers=1,
               keep=None):
    """Play `seconds` of the first scene of an env made with `broadcast` and draw it into `out` as a broadcast
    (`mjlab_soccer.broadcast`: H.264, real-time speed): the camera follows the ball, the score and every goal are on
    the picture. The match is played first and drawn after, by `workers` processes. `keep`: a path without ending;
    the match is kept there (`.mjb` the model as it is drawn, `.npz` every step's positions, camera aim, score and
    clock) for `draw_match` or another renderer. `out` None: played and kept, not drawn. Returns the measure of what
    was played, with `score` [home, away] and `goals` [(second, by the home team), ...]."""
    import os
    import tempfile
    from rl_games.envs.mjlab_soccer import broadcast as bc
    from rl_games.envs.mjlab_soccer.orders import OrdersEnv
    sim, game = env.env.sim, env.game
    ordered = isinstance(env, OrdersEnv)                    # its step is several of the simulator's: every one is a picture
    step_dt = env.inner.step_dt if ordered else env.step_dt
    studio = bc.Studio(sim.mj_model, width, height, sim_model=sim.model, expanded_fields=sim.expanded_fields)
    director = bc.Director(step_dt, game.pitch)
    score, goals, banner, frames = [0, 0], [], None, []

    def picture(infos):
        nonlocal banner
        now = (len(frames) + 1) * step_dt
        for side in (0, 1):
            if infos['goals'][0, side]:
                score[side] += 1
                goals.append((now, side == 0))
                banner = (side == 0, now)
        showing = None if banner is None or now - banner[1] > bc.BANNER_SECONDS else (banner[0], (bc.BANNER_SECONDS - (now - banner[1])) / 0.4)
        frames.append((studio.read(sim.data), director.aim(game.ball_position()[0, :2].tolist()), tuple(score), now, len(goals), showing))

    obs = _start(env)
    env.pop_stats()
    if ordered:
        env.on_step = picture
    try:
        for _ in range(int(round(seconds / env.step_dt))):
            obs, _, _, infos = env.step(policy(obs['obs'], deterministic))
            if not ordered:
                picture(infos)
    finally:
        if ordered:
            env.on_step = None
    told = {**env.pop_stats(), 'score': score, 'goals': goals}
    fps = int(round(1.0 / step_dt))
    handle, model_path = tempfile.mkstemp(suffix='.mjb')
    os.close(handle)
    try:
        if keep is not None:
            studio.save(keep + '.mjb')
            bc.save_match(keep + '.npz', frames, goals, names, seconds, caption, fps, pitch=game.pitch)
        if out is not None:
            studio.save(model_path)
            bc.render(frames, goals, model_path, out, (width, height), bc.inset_size(width), fps, names, seconds, caption, workers=workers, pitch=game.pitch)
    finally:
        os.remove(model_path)
        studio.close()
    return told


def draw_match(kept, out, width=1920, height=1080, workers=1):
    """Draw a match that `film_match` kept at `kept` (a path without ending) into `out`. Returns the number of frames."""
    from rl_games.envs.mjlab_soccer import broadcast as bc
    frames, goals, names, seconds, caption, fps = bc.load_match(kept + '.npz')
    return bc.render(frames, goals, kept + '.mjb', out, (width, height), bc.inset_size(width), fps, names, seconds, caption, workers=workers,
                     pitch=bc.match_pitch(kept + '.npz'))


def evaluate(config_path, checkpoint, players=2048, seconds=60.0, seed=5, deterministic=True, **overrides):
    """Play in the config's task: falls, time upright, get-ups, goals."""
    params = _params(config_path)
    env = make_env(params, players, **{'seed': seed, 'episode_seconds': seconds + 1.0, **overrides})
    return measure(env, load_player(params, checkpoint, env), seconds, deterministic)


def team_of(policy, mate):
    """A home team of two networks: the first player of every scene is `policy`'s, the second `mate`'s."""
    def both(obs, deterministic):
        actions = policy(obs, deterministic).clone()
        actions[1::2] = mate(obs[1::2], deterministic)
        return actions
    return both


def sides(home, away, team_size):
    """Two teams in every scene, each its own network: the scene's first `team_size` players are `home`'s."""
    def both(obs, deterministic):
        rows = obs.reshape(-1, 2 * team_size, obs.shape[-1])
        acts = [policy(rows[:, part].reshape(-1, obs.shape[-1]), deterministic).reshape(rows.shape[0], team_size, -1)
                for policy, part in ((home, slice(0, team_size)), (away, slice(team_size, None)))]
        return torch.cat(acts, dim=1).reshape(obs.shape[0], -1)
    return both


def with_roles(policy, env, near=1.5, back=3.5, inside=2.5):
    """A rule on top of a policy that goes for the ball: of every team only the player nearest the ball is shown it.
    The second is shown, in the ball's place and at rest, a spot `back` goal-side of the ball and `inside` towards
    the middle of the pitch, and a third a spot halfway between the ball and the goal the team defends. A player
    within `near` of the ball is shown the ball, whatever its turn."""
    game, at = env.game, ec.PROPRIO_DIM

    def play(obs, deterministic):
        n, p, t = game.num_envs, game.num_players, game.per_team
        pos, heading, ball = game.root_position()[..., :2], game.heading, game.ball_position()[:, None, :2]
        distance = (ball - pos).norm(dim=-1)
        turn = distance.reshape(n, p // t, t).argsort(dim=-1).argsort(dim=-1).reshape(n, p)
        back_x = -game.side * back
        support = ball + torch.stack([back_x, (-ball[..., 1].sign() * inside).expand(n, p)], dim=-1)
        home = torch.stack([-game.side * game.pitch[0] / 2, torch.zeros_like(game.side)], dim=-1)
        line = torch.where((turn == 1)[..., None], support, (ball + home) / 2) - pos
        c, s = heading.cos(), heading.sin()
        place = torch.stack([c * line[..., 0] + s * line[..., 1], -s * line[..., 0] + c * line[..., 1]], dim=-1)
        ruled = ((turn > 0) & (distance >= near))[..., None]
        shown = obs.reshape(n, p, -1).clone()
        shown[..., at:at + 2] = torch.where(ruled, place, shown[..., at:at + 2])
        shown[..., at + 3:at + 6] = torch.where(ruled, torch.zeros_like(place[..., :1]), shown[..., at + 3:at + 6])
        return policy(shown.reshape(obs.shape), deterministic)
    return play


def broadcast(config_path, checkpoint, out, away=None, seconds=100.0, seed=1, names=('BLUE', 'RED'), caption='', goal_pause=0.8,
              width=1920, height=1080, deterministic=True, workers=12, keep=None, **overrides):
    """One whole match of the config's task filmed as a broadcast: the checkpoint's team at home (blue) against the
    team of the checkpoint `away` (red; the checkpoint's own without). After a goal the play runs on for `goal_pause`
    seconds, the ball in the net, before the new ball comes."""
    params = _params(config_path)
    team_size = int({**params['config'].get('env_config', {}), **overrides}.get('team_size', 0))
    if team_size < 1:
        raise ValueError(f'a match is between teams; team_size is {team_size}')
    env = make_env(params, 2 * team_size, **{'seed': seed, 'episode_seconds': seconds + 1.0, **overrides, 'opponent': 'self', 'broadcast': True})
    env.game.goal_pause = float(goal_pause)
    home = load_player(params, checkpoint, env)
    policy = home if away is None else sides(home, load_player(params, away, env), team_size)
    return film_match(env, policy, out, seconds, names, caption, width, height, deterministic, workers, keep)


def versus(config_path, checkpoint, opponent, players=1024, seconds=60.0, seed=5, deterministic=True, mate=None, **overrides):
    """The checkpoint's team at home against the team of the checkpoint `opponent` (it may be the solo
    controller's) in every scene: `goal_share` is the home team's share of the goals. With `mate` the home team
    is the checkpoint beside the checkpoint `mate` (two learners of a population)."""
    params = _params(config_path)
    env = make_env(params, players, **{'seed': seed, 'episode_seconds': seconds + 1.0, 'opponent': 'league',
                                       'league': {'types': ['start'], 'start': opponent}, **overrides})
    if mate is not None and env.team_size != 2:
        raise ValueError(f'mate: a team of two networks is a team of two players; team_size is {env.team_size}')
    policy = load_player(params, checkpoint, env)
    return measure(env, team_of(policy, load_player(params, mate, env)) if mate is not None else policy, seconds, deterministic)


def getup(config_path, checkpoint, players=2048, seconds=10.0, stand_from=8.0, seed=5, deterministic=True, **overrides):
    """Every player starts lying on the floor."""
    params = _params(config_path)
    env = make_env(params, players, **{'seed': seed, 'episode_seconds': seconds + 1.0, 'spawn': {'lying': 1.0}, **overrides})
    return measure_getup(env, load_player(params, checkpoint, env), seconds, stand_from, deterministic)


def sides_of(pos, vel, heading, yaw_rate, ball, near=2.5, feet=1.0, behind=2.0, moving=0.3, turning=0.3, standing=0.5):
    """Three signed readings (+1, -1 or 0 a player) of a left-right habit, each +1 to the player's left
    (counter-clockwise from above). `round`: within `near` of the ball it moves across its line to the ball faster
    than `moving`; `feet`: within `feet` the ball is on that side of it (by 5 cm or more); `turn`: the ball is more than
    `behind` rad off its heading and it turns faster than `turning`. A player whose pelvis is under `standing` reads 0.
    `pos`, `vel`, `ball`: (..., 3) in the world; `heading`, `yaw_rate`: (...)."""
    line = (ball - pos)[..., :2]
    distance = line.norm(dim=-1).clamp_min(1e-6)
    up = pos[..., 2] > standing
    across = (line[..., 1] * vel[..., 0] - line[..., 0] * vel[..., 1]) / distance      # of its place seen from the ball
    c, s = heading.cos(), heading.sin()
    ahead, left = c * line[..., 0] + s * line[..., 1], -s * line[..., 0] + c * line[..., 1]
    signed = lambda value, least, where: torch.where(where & (value.abs() > least), value.sign(), torch.zeros_like(value))
    return {'round': signed(across, moving, up & (distance < near)), 'feet': signed(left, 0.05, up & (distance < feet)),
            'turn': signed(yaw_rate, turning, up & (torch.atan2(left, ahead).abs() > behind))}


def side_shares(counts):
    """From (to the left, to the right) counts of each reading: the share to the left (None without a step) and the steps."""
    told = {}
    for key, (left, right) in counts.items():
        steps = int(left) + int(right)
        told[f'{key}_left'] = float(left) / steps if steps else None
    return {**told, **{f'{key}_steps': int(left) + int(right) for key, (left, right) in counts.items()}}


@torch.no_grad()
def side_bias(config_path, checkpoint, players=2048, seconds=30.0, seed=5, deterministic=True, **overrides):
    """Which way round does the solo controller go? Plays `seconds` and returns `side_shares` of `sides_of` over all
    the players and steps: 0.5 is a player with no habit."""
    params = _params(config_path)
    env = make_env(params, players, **{'seed': seed, 'episode_seconds': seconds + 10.0, 'team_size': 0, **overrides})
    policy, game = load_player(params, checkpoint, env), env.game
    counts = None
    obs = _start(env)
    for _ in range(int(round(seconds / env.step_dt))):
        obs = env.step(policy(obs['obs'], deterministic))[0]
        read = sides_of(game.root_position(), game.root_velocity(), game.heading, game.root_angular_velocity()[..., 2], game.ball_position()[:, None])
        now = {key: torch.stack([(value > 0).sum(), (value < 0).sum()]) for key, value in read.items()}
        counts = now if counts is None else {key: counts[key] + now[key] for key in now}
    return side_shares({key: value.tolist() for key, value in counts.items()})


def reach(config_path, checkpoint, players=2048, distance=5.0, seconds=10.0, seed=5, deterministic=True, **overrides):
    """The ball is put `distance` away: how fast does the player get to it?"""
    params = _params(config_path)
    env = make_env(params, players, **{'seed': seed, 'episode_seconds': seconds + 10.0, 'team_size': 0, **overrides})
    return measure_reach(env, load_player(params, checkpoint, env), distance, seconds, deterministic=deterministic)


def video(config_path, checkpoint, out, seconds=20.0, seed=1, width=960, height=540, camera='follow', deterministic=True, **overrides):
    """One scene of the config's task filmed into `out`."""
    from rl_games.envs.mjlab_soccer.scene import player_names
    params = _params(config_path)
    settings = {**params['config'].get('env_config', {}), **overrides}
    team_size = int(settings.get('team_size', 0))
    actors = team_size if settings.get('opponent', 'self') == 'league' else len(player_names(team_size))      # one scene
    env = make_env(params, actors, **{'seed': seed, 'episode_seconds': seconds + 1.0, **overrides})
    return film(env, load_player(params, checkpoint, env), out, seconds, width, height, camera, deterministic)


@torch.no_grad()
def speed(team_size=0, scenes=4096, steps=200, warm=20, device='cuda:0'):
    """Robot steps a second of the physics and the game with every robot driven by random actions."""
    import warp as wp
    from rl_games.envs.mjlab_soccer.scene import player_names
    robots = scenes * len(player_names(team_size))
    env = MjlabSoccerVecEnv('g1_soccer_speed', robots, team_size=team_size, report=0, device=device)
    env.reset()
    rng = torch.Generator(device=env.device).manual_seed(0)

    def play(count):
        for _ in range(count):
            env.step(0.6 * torch.rand(robots, env.joints, generator=rng, device=env.device) - 0.3)
        wp.synchronize()
        torch.cuda.synchronize()

    play(warm)
    start = time.perf_counter()
    play(steps)
    elapsed = time.perf_counter() - start
    return {'team_size': team_size, 'scenes': scenes, 'robots': robots, 'robot_steps_per_second': robots * steps / elapsed,
            'scene_steps_per_second': scenes * steps / elapsed}


def population(config_paths, checkpoint=None, in_turn=True):
    """Trains the learners of these configs on one simulator, dealt onto the players of every scene
    (rl_games.envs.mjlab_soccer.population): a config a player, or fewer configs that share the players evenly
    (two configs: a whole team each). Every learner starts from `checkpoint` if there is one; a list gives
    every learner its own (to continue a population). Returns when the first learner has finished; raises if one
    failed."""
    import threading
    import traceback
    from rl_games.envs.mjlab_soccer import population as pp
    from rl_games.torch_runner import Runner
    configs = [_params(path) for path in config_paths]
    starts = list(checkpoint) if isinstance(checkpoint, (list, tuple)) else [checkpoint] * len(configs)
    if len(starts) == 1:
        starts = starts * len(configs)
    if len(starts) != len(configs):
        raise ValueError(f'{len(starts)} checkpoints for {len(configs)} learners: give one checkpoint for all, or one a learner')
    env_config, scenes, names = pp.settings(configs)
    env = _env('g1_soccer_population', scenes * pp.players_of(env_config), **{'seed': int(configs[0].get('seed') or 0), **env_config})
    shared = pp.Population(env, len(configs), seed=int(configs[0].get('seed') or 0), names=names, report=env.report, in_turn=in_turn)
    failed, turn = {}, threading.Lock()         # the learners' updates take turns: together they fill the GPU

    def learn(k):
        try:
            runner = Runner()
            runner.load({'params': configs[k]})
            create = runner.algo_factory.create
            runner.algo_factory.create = lambda *args, **kwargs: pp.learner(create(*args, **kwargs), configs[k]['config'], turn)
            view = shared.view(k)                   # after `load`, which copies the config: the learner's env is this view
            runner.params['config'].update(vec_env=view, env_info=view.get_env_info())
            runner.reset()
            runner.run({'train': True, 'play': False, 'checkpoint': starts[k]})
            shared.stop(f'{names[k]} finished')
        except BaseException as error:              # the others wait for this learner's actions: tell them
            if not shared.stopped:
                failed[names[k]] = error
                traceback.print_exc()
            shared.stop(f'{names[k]} failed: {error!r}')

    threads = [threading.Thread(target=learn, args=(k,), name=names[k], daemon=True) for k in range(len(configs))]
    for k, thread in enumerate(threads):            # built one after another; they train side by side
        thread.start()
        while not shared.wait_ready(k, timeout=1.0) and thread.is_alive():
            pass
    shared.serve()
    for thread in threads:
        thread.join(timeout=600)
    if failed:
        raise RuntimeError('the population stopped: ' + '; '.join(f'{name} failed: {error!r}' for name, error in failed.items()))
    return {'learners': names, 'scenes': scenes, 'simulator_steps': shared.steps, 'stopped': shared.stopped}


def widen(checkpoint, out, players=4, ball_info=False, pass_info=False, role_info=False):
    """The solo controller's checkpoint as one of a game of `players`: the policy and the critics get the inputs
    for the other players (7 numbers each, and with `ball_info`, `pass_info` and `role_info` those env settings' numbers, after the solo observation
    and before the critic's private numbers)
    with weights of zero, so the widened policy plays exactly as the controller whatever the others do. The
    input normalisation starts those inputs at mean 0 and variance 1, the optimisers' moments at zero; the
    epoch and frame counters and the env's step count (what `reward_schedule` and `assist` go by) start anew; the
    discriminator is untouched. Of a `skills_actor` checkpoint the head
    gets the inputs; the skills, which read the robot's own sensors and a skill, stay as they are. Returns the new
    observation width."""
    from rl_games.envs.mjlab_soccer.env_cfg import PROPRIO_DIM
    from rl_games.envs.mjlab_soccer.game import PRIVILEGED_DIM, game_dim
    solo = PROPRIO_DIM + game_dim(1)
    if players < 2:
        raise ValueError(f'players counts everyone on the pitch, 2 or more; got {players}')
    added = game_dim(players, ball_info, pass_info, role_info) - game_dim(1)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = _strip_compile_prefix(state['model'])
    reads = 'a2c_network.high_norm.running_mean' if 'a2c_network.high_norm.running_mean' in model else 'running_mean_std.running_mean'
    width = int(model[reads].shape[0])          # skills_actor: what its head reads; the skills' own input is not the observation
    if width != solo:
        raise ValueError(f'{checkpoint} reads {width} observation numbers; the solo controller reads {solo}')

    def wide(value, was, key=''):
        if isinstance(value, dict):
            return {k: wide(v, was, str(k)) for k, v in value.items()}
        if torch.is_tensor(value) and value.dim() >= 1 and value.shape[-1] == was:
            new = torch.full((*value.shape[:-1], added), 1.0 if key.endswith('running_var') else 0.0, dtype=value.dtype)
            return torch.cat([value[..., :solo], new, value[..., solo:]], dim=-1)
        return value

    for part, was in (('model', solo), ('optimizer', solo), ('assymetric_vf_nets', solo + PRIVILEGED_DIM),
                      ('assymetric_vf_optimizer', solo + PRIVILEGED_DIM)):
        if part in state:
            state[part] = wide(state[part], was)
    state.update(epoch=0, frame=0, last_mean_rewards=-float('inf'))
    if 'env_state' in state:
        state['env_state'] = {**state['env_state'], 'steps': 0}     # the new run's reward_schedule counts from its own start
    torch.save(state, out)
    return solo + added


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)

    def command(name, checkpoint=True):
        sub = commands.add_parser(name)
        if checkpoint:
            sub.add_argument('--config', required=True)
            sub.add_argument('--checkpoint', required=True)
            sub.add_argument('--seed', type=int, default=5)
            sub.add_argument('--stochastic', action='store_true', help='sample actions instead of taking the mean')
            sub.add_argument('--team-size', type=int, default=None)
        return sub

    sub = command('evaluate')
    sub.add_argument('--players', type=int, default=2048)
    sub.add_argument('--seconds', type=float, default=60.0)
    sub = command('getup')
    sub.add_argument('--players', type=int, default=2048)
    sub.add_argument('--seconds', type=float, default=10.0)
    sub.add_argument('--stand-from', type=float, default=8.0)
    sub = command('reach')
    sub.add_argument('--players', type=int, default=2048)
    sub.add_argument('--seconds', type=float, default=10.0)
    sub.add_argument('--distance', type=float, default=5.0)
    sub = command('versus')
    sub.add_argument('--opponent', required=True, help='the checkpoint that plays the away team')
    sub.add_argument('--mate', default=None, help="the checkpoint of the home team's second player (default: the first's)")
    sub.add_argument('--players', type=int, default=1024)
    sub.add_argument('--seconds', type=float, default=60.0)
    sub = command('video')
    sub.add_argument('--out', required=True)
    sub.add_argument('--seconds', type=float, default=20.0)
    sub.add_argument('--camera', default='follow', choices=('follow', 'ball', 'pitch'))
    sub.add_argument('--lying', action='store_true', help='every player starts lying on the floor')
    sub = command('broadcast')
    sub.add_argument('--away', default=None, help="the checkpoint of the away team (red); default: the home team's")
    sub.add_argument('--out', default=None, help='the film; without it the match is played and kept, not drawn')
    sub.add_argument('--keep', default=None, help='keep the match here (a path without ending) to draw it later or elsewhere')
    sub.add_argument('--seconds', type=float, default=100.0)
    sub.add_argument('--names', nargs=2, default=('BLUE', 'RED'), help='the teams on the scoreboard: home, away')
    sub.add_argument('--caption', default='')
    sub.add_argument('--goal-pause', type=float, default=0.8, help='seconds the play runs on after a goal before the new ball')
    sub.add_argument('--size', nargs=2, type=int, default=(1920, 1080))
    sub.add_argument('--workers', type=int, default=12, help='processes that draw the film')
    sub = command('draw', checkpoint=False)
    sub.add_argument('--match', required=True, help='a match kept by broadcast --keep')
    sub.add_argument('--out', required=True)
    sub.add_argument('--size', nargs=2, type=int, default=(1920, 1080))
    sub.add_argument('--workers', type=int, default=12)
    sub = command('widen', checkpoint=False)
    sub.add_argument('--checkpoint', required=True)
    sub.add_argument('--out', required=True)
    sub.add_argument('--players', type=int, default=4)
    sub = command('population', checkpoint=False)
    sub.add_argument('--configs', nargs='+', required=True, help="a config a learner: one for every player of a scene")
    sub.add_argument('--checkpoint', nargs='+', default=None, help='every learner starts from it; or one a learner, in the order of the configs')
    sub.add_argument('--side-by-side', action='store_true', help='the learners work between two steps all at once, not in turn (slower)')
    sub = command('speed', checkpoint=False)
    sub.add_argument('--team-size', type=int, default=0)
    sub.add_argument('--scenes', type=int, default=4096)
    sub.add_argument('--steps', type=int, default=200)
    args = parser.parse_args(argv)

    if args.command == 'population':
        result = population(args.configs, args.checkpoint, not args.side_by_side)
    elif args.command == 'draw':
        result = {'frames': draw_match(args.match, args.out, args.size[0], args.size[1], args.workers)}
    elif args.command == 'speed':
        result = speed(args.team_size, args.scenes, args.steps)
    elif args.command == 'widen':
        result = {'observation_width': widen(args.checkpoint, args.out, args.players)}
    else:
        extra = {} if args.team_size is None else {'team_size': args.team_size}
        common = dict(seed=args.seed, deterministic=not args.stochastic, **extra)
        if args.command == 'evaluate':
            result = evaluate(args.config, args.checkpoint, args.players, args.seconds, **common)
        elif args.command == 'versus':
            result = versus(args.config, args.checkpoint, args.opponent, args.players, args.seconds, mate=args.mate, **common)
        elif args.command == 'getup':
            result = getup(args.config, args.checkpoint, args.players, args.seconds, args.stand_from, **common)
        elif args.command == 'broadcast':
            result = broadcast(args.config, args.checkpoint, args.out, args.away, args.seconds, names=tuple(args.names), caption=args.caption,
                               goal_pause=args.goal_pause, width=args.size[0], height=args.size[1], workers=args.workers, keep=args.keep, **common)
        elif args.command == 'reach':
            result = reach(args.config, args.checkpoint, args.players, args.distance, args.seconds, **common)
        else:
            if args.lying:
                common['spawn'] = {'lying': 1.0}
            result = video(args.config, args.checkpoint, args.out, args.seconds, camera=args.camera, **common)
    print(json.dumps(result, indent=1, default=float))
    return result


if __name__ == '__main__':
    main()
