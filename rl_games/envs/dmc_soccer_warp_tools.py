"""Tools for dm_control soccer on the GPU: play matches between two teams, render a match to mp4.

    python -m rl_games.envs.dmc_soccer_warp_tools play HOME AWAY [--matches 256] [--seconds 60] [--seed 21]
    python -m rl_games.envs.dmc_soccer_warp_tools video HOME AWAY --out match.mp4 [--seconds 30] [--seed 1]
    python -m rl_games.envs.dmc_soccer_warp_tools soak [--matches 4096] [--steps 20000] [--checkpoint CKPT]

HOME and AWAY are a checkpoint (.pth) or one of chaser, keeper, zero, random, smart (the scripted team of
dmc_soccer_scripted.py; smart:FILE.json plays it with the parameters in FILE). The game options are those of the
env: --pitch-scale, --field-box, --player-margin, --kickoff-prob, --kickoff-ball-radius, --team-size, and
--physics warp|mujoco with --noslip for the CPU reference (see docs/DMC_SOCCER_WARP.md).

`play` runs every match for the full time, a goal respawning the players and the ball, with half the matches
on each side. `video` plays one match on the CPU backend, where MuJoCo's own renderer is at hand. `soak`
runs the physics for a long time under rough play and reports anything unphysical: non-finite states,
dropped contacts, bodies outside the pitch or under the ground, absurd speeds.
"""

import argparse
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_games.envs.dmc_soccer_scripted import SmartTeam  # noqa: E402
from rl_games.envs.dmc_soccer_warp import SoccerWarp, TorchFrozenPolicy, chaser, keeper  # noqa: E402
from rl_games.envs.dmc_soccer_warp_sim import CONTROL_TIMESTEP  # noqa: E402

SCRIPTED = ('chaser', 'keeper', 'zero', 'random', 'smart')


def controller(spec, device, seed=0):
    """A team: (flat (M, T, obs_dim), side {key: (M, T, d)}, the team's observations) -> actions (M, T, 3)."""
    if spec == 'smart' or spec.startswith('smart:'):
        params = json.load(open(spec[6:])) if spec.startswith('smart:') else None
        teams = {}                                  # one per team size met, each with its own memory

        def smart(flat, side):
            size = flat.shape[1]
            if size not in teams:
                teams[size] = SmartTeam(size, params)
            return teams[size].act(side)
        return smart
    if spec.endswith('.pth'):
        net = TorchFrozenPolicy(spec, device)
        return lambda flat, side: net.act(flat.reshape(-1, flat.shape[-1])).reshape(*flat.shape[:2], 3)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    teams = {'chaser': lambda flat, side: chaser(side), 'keeper': lambda flat, side: keeper(side),
             'zero': lambda flat, side: torch.zeros(*flat.shape[:2], 3, device=device),
             'random': lambda flat, side: torch.rand(*flat.shape[:2], 3, generator=generator, device=device) * 2 - 1}
    if spec not in teams:
        raise ValueError(f'a team is a checkpoint (.pth) or one of {SCRIPTED}, got {spec!r}')
    return teams[spec]


def make_env(matches, seconds, seed, team_size=2, **game):
    """A self-play env whose reward is 1 for a goal scored and nothing else."""
    steps = round(seconds / CONTROL_TIMESTEP)
    return SoccerWarp('tools', matches * 2 * team_size, team_size=team_size, opponent='self', max_episode_steps=steps,
                      time_limit=seconds + 1.0, terminate_on_goal=False, seed=seed, goal_w_score=1.0, vel_ball_w=0.0,
                      vel_player_w=0.0, time_w=0.0, **game), steps


def run_matches(env, steps, home, away, on_step=None):
    """Play `steps` steps from a reset. Returns goals (M, 2): home, away."""
    m, t = env.num_matches, env.team_size
    obs = env.reset().reshape(m, 2 * t, -1)
    goals = torch.zeros(m, 2, device=env.device)
    for step in range(steps):
        side = lambda lo: {k: v[:, lo:lo + t] for k, v in env._obs.items()}
        actions = torch.cat([home(obs[:, :t], side(0)), away(obs[:, t:], side(t))], dim=1).float()
        obs, reward, _, _ = env.step(actions.reshape(-1, 3))
        obs, reward = obs.reshape(m, 2 * t, -1), reward.reshape(m, 2 * t)
        goals[:, 0] += reward[:, 0]
        goals[:, 1] += reward[:, t]
        if on_step is not None:
            on_step(step)
    return goals


def play(home, away, matches=256, seconds=60.0, seed=21, **game):
    """`matches` matches between the teams `home` and `away`, half of them with the sides swapped.
    Returns goals for and against the first team, matches won, drawn and lost by it, and the minutes played."""
    goals_for = goals_against = 0.0
    result = np.zeros(3, dtype=int)
    for swapped in (False, True):
        count = matches // 2 + (matches % 2 if not swapped else 0)
        if count == 0:
            continue
        env, steps = make_env(count, seconds, seed * 1000 + swapped, **game)
        first, second = (away, home) if swapped else (home, away)
        goals = run_matches(env, steps, controller(first, env.device, seed + 1), controller(second, env.device, seed + 2)).cpu().numpy()
        ours, theirs = (goals[:, 1], goals[:, 0]) if swapped else (goals[:, 0], goals[:, 1])
        goals_for, goals_against = goals_for + ours.sum(), goals_against + theirs.sum()
        result += [(ours > theirs).sum(), (ours == theirs).sum(), (ours < theirs).sum()]
        del env
    return {'goals_for': int(goals_for), 'goals_against': int(goals_against), 'won': int(result[0]), 'drawn': int(result[1]),
            'lost': int(result[2]), 'minutes': matches * seconds / 60.0}


def video(home, away, out, seconds=30.0, seed=1, width=960, height=720, **game):
    """One match on the CPU backend, seen from above the half-way line, written to `out` at real-time speed."""
    import cv2
    import mujoco
    game = {**game, 'physics': 'mujoco'}
    env, steps = make_env(1, seconds, seed, **game)
    sim = env.sim
    camera = mujoco.MjvCamera()
    camera.lookat[:], camera.elevation, camera.azimuth = (0, 0, 0), -50, 90
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), 1.0 / CONTROL_TIMESTEP, (width, height))
    renderers = {}

    def frame(step):
        pitch = int(sim.pitch[0])                 # the match's own model: the pitch is part of it
        if pitch not in renderers:
            model = sim.mj_models[pitch]
            model.vis.global_.offwidth, model.vis.global_.offheight = width, height
            renderers[pitch] = mujoco.Renderer(model, height, width)
        camera.distance = 1.9 * float(sim.pitch_sizes[pitch, 0])
        renderers[pitch].update_scene(sim.physics.datas[0], camera)
        writer.write(cv2.cvtColor(renderers[pitch].render(), cv2.COLOR_RGB2BGR))

    goals = run_matches(env, steps, controller(home, env.device, seed + 1), controller(away, env.device, seed + 2), on_step=frame)
    writer.release()
    return [int(g) for g in goals[0]]


def soak(matches=4096, steps=20000, seed=0, checkpoint=None, report_every=2000, log=print, **game):
    """`steps` control steps of `matches` matches in 45 s episodes, a quarter of them under each of: uniform
    random actions; full-scale actions of random sign; all players chasing the ball (pile-ups against the
    walls); and `checkpoint` on both sides (chasers against keepers without one). Returns the totals:
    `diverged` (matches cut short by a non-finite state), the overflow counts of SoccerWarpSim.health summed
    over the reports, `escaped_players` / `escaped_ball` (player-steps and ball-steps more than 1 m outside
    the pitch's outer walls or below the ground), the extremes seen, and the contact buffer's peak use."""
    env, _ = make_env(matches, 45.0, seed, **game)
    sim, lay, device = env.sim, env.sim.layout, env.device
    m, t, p = env.num_matches, env.team_size, env.players
    q = m // 4
    policy = controller(checkpoint, device) if checkpoint else None
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) + 99)
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=device) * 2 - 1
    obs = env.reset().reshape(m, p, -1)
    total = {'diverged': 0, 'escaped_players': 0, 'escaped_ball': 0, 'max_ball_speed': 0.0, 'max_player_speed': 0.0,
             'min_player_height': float('inf'), 'max_player_height': 0.0, 'max_ball_height': 0.0, 'peak_contacts': 0.0}
    goals, started = torch.zeros((), device=device), time.time()
    for step in range(1, steps + 1):
        ball_side = dict(env._obs)
        part = lambda lo, hi, a, b: {k: v[lo:hi, a:b] for k, v in ball_side.items()}
        if policy is not None:
            last = policy(obs[3 * q:], part(3 * q, m, 0, p))
        else:
            last = torch.cat([chaser(part(3 * q, m, 0, t)), keeper(part(3 * q, m, t, p))], dim=1)
        actions = torch.cat([rand(q, p, 3), torch.sign(rand(q, p, 3)), chaser(part(2 * q, 3 * q, 0, p)), last.float()], dim=0)
        obs, reward, _, _ = env.step(actions.reshape(-1, 3))
        obs = obs.reshape(m, p, -1)
        goals += reward.sum() / t
        size = sim.pitch_sizes[sim.pitch]                                    # (M, 2) the outer walls
        xy, height = sim.qpos[:, lay.root_q[:, :2]], sim.xpos[:, lay.root_body, 2]
        ball = sim.geom_xpos[:, lay.ball_geom]
        finite = torch.isfinite(sim.qpos).all(dim=1)
        out = ((xy.abs() > size[:, None] + 1.0).any(-1) | (height < 0.0)) & finite[:, None]
        ball_out = ((ball[:, :2].abs() > size + 1.0).any(-1) | (ball[:, 2] < -0.5)) & finite
        total['escaped_players'] += int(out.sum())
        total['escaped_ball'] += int(ball_out.sum())
        speed = torch.nan_to_num(sim.qvel[:, lay.root_d[:, :2]].norm(dim=-1))
        ball_speed = torch.nan_to_num(sim.qvel[:, lay.ball_d:lay.ball_d + 3].norm(dim=-1))
        ok = torch.nan_to_num(height, nan=1.0)
        for key, value, pick in (('max_ball_speed', ball_speed.max(), max), ('max_player_speed', speed.max(), max),
                                 ('min_player_height', ok.min(), min), ('max_player_height', ok.max(), max),
                                 ('max_ball_height', torch.nan_to_num(ball[:, 2]).max(), max)):
            total[key] = pick(total[key], float(value))
        if step % report_every == 0 or step == steps:
            health = sim.health()
            total['diverged'] = health.pop('diverged')
            for key, value in health.items():
                total[key] = total.get(key, 0) + value
            used, room = sim.physics.contacts()
            if room:
                total['peak_contacts'] = max(total['peak_contacts'], used / room)
            rate = m * step / (time.time() - started)
            log(f'step {step}: {m * step / 1e6:.1f}M match steps at {rate / 1e3:.0f}k/s; goals {int(goals)}; ' + ', '.join(
                f'{k} {v:.3g}' if isinstance(v, float) else f'{k} {v}' for k, v in total.items()))
    total['match_steps'], total['goals'] = m * steps, int(goals)
    return total


def _game_options(parser, teams=True):
    if teams:
        parser.add_argument('home')
        parser.add_argument('away')
    parser.add_argument('--seconds', type=float, default=60.0)
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--team-size', type=int, default=2)
    parser.add_argument('--pitch-scale', type=float, default=1.0)
    parser.add_argument('--field-box', action='store_true')
    parser.add_argument('--player-margin', type=float, default=-1.0)
    parser.add_argument('--kickoff-prob', type=float, default=0.0)
    parser.add_argument('--kickoff-ball-radius', type=float, default=0.0)
    parser.add_argument('--physics', default='warp', choices=('warp', 'mujoco'))
    parser.add_argument('--noslip', type=int, default=None, help='noslip iterations of the CPU reference (the model asks for 5)')
    parser.add_argument('--threads', type=int, default=8, help='threads of the CPU reference')
    parser.add_argument('--device', default='cuda:0')


def _game(args):
    game = dict(team_size=args.team_size, pitch_scale=args.pitch_scale, enable_field_box=args.field_box,
                player_margin=args.player_margin, kickoff_prob=args.kickoff_prob, kickoff_ball_radius=args.kickoff_ball_radius,
                physics=args.physics, device=args.device)
    if args.physics == 'mujoco':
        game.update(threads=args.threads, noslip_iterations=args.noslip)
    return game


def main(argv=None):
    parser = argparse.ArgumentParser(prog='dmc_soccer_warp_tools')
    commands = parser.add_subparsers(dest='command', required=True)
    play_parser = commands.add_parser('play')
    _game_options(play_parser)
    play_parser.add_argument('--matches', type=int, default=256)
    video_parser = commands.add_parser('video')
    _game_options(video_parser)
    video_parser.add_argument('--out', default='match.mp4')
    video_parser.add_argument('--width', type=int, default=960)
    video_parser.add_argument('--height', type=int, default=720)
    video_parser.set_defaults(seconds=30.0, seed=1)
    soak_parser = commands.add_parser('soak')
    _game_options(soak_parser, teams=False)
    soak_parser.add_argument('--matches', type=int, default=4096)
    soak_parser.add_argument('--steps', type=int, default=20000)
    soak_parser.add_argument('--checkpoint', default=None)
    soak_parser.add_argument('--report-every', type=int, default=2000)
    args = parser.parse_args(argv)
    started = time.time()
    if args.command == 'play':
        r = play(args.home, args.away, matches=args.matches, seconds=args.seconds, seed=args.seed, **_game(args))
        total = max(r['goals_for'] + r['goals_against'], 1)
        print(f"{os.path.basename(args.home)} against {os.path.basename(args.away)}: {args.matches} matches of {args.seconds:.0f} s, "
              f"physics {args.physics}; goals {r['goals_for']} : {r['goals_against']} "
              f"({r['goals_for'] / r['minutes']:.2f} : {r['goals_against'] / r['minutes']:.2f} per minute), "
              f"share {100.0 * r['goals_for'] / total:.1f}%; won {r['won']}, drawn {r['drawn']}, lost {r['lost']}; "
              f"{time.time() - started:.0f} s")
    elif args.command == 'soak':
        total = soak(matches=args.matches, steps=args.steps, seed=args.seed, checkpoint=args.checkpoint,
                     report_every=args.report_every, log=lambda line: print(line, flush=True), **_game(args))
        bad = {k: v for k, v in total.items() if k in ('diverged', 'escaped_players', 'escaped_ball', 'nefc', 'njmax_nnz',
                                                       'broadphase', 'narrowphase') and v}
        print(f"soak: {total['match_steps'] / 1e6:.1f}M match steps ({total['match_steps'] * CONTROL_TIMESTEP / 86400:.1f} days of play), "
              f"{time.time() - started:.0f} s: " + (f'PROBLEMS {bad}' if bad else 'nothing diverged, escaped or overflowed'))
    else:
        goals = video(args.home, args.away, args.out, seconds=args.seconds, seed=args.seed, width=args.width, height=args.height,
                      **{k: v for k, v in _game(args).items() if k not in ('physics', 'device')})
        print(f'{args.out}: {args.seconds:.0f} s, goals {goals[0]} : {goals[1]}; {time.time() - started:.0f} s')


if __name__ == '__main__':
    main()
