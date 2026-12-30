"""Orders: a policy that says where to run and where to kick, over a body that is trained already.

The drills controller runs to the ball it sees and kicks it at the goal it sees, and it does both as well when what it
sees is not so: shown a pitch turned about the ball it kicks where that pitch's goal lies (8 degrees off, median, of
strikes over 5 m/s). So the policy's action is three numbers in [-1, 1] that change what the frozen body is shown:

    run x, y   the ball is shown this far from where it is, in shares of `reach` times the player's distance to it, x towards
               the goal the player attacks. A share, so that the exploration noise is metres for a player far from the
               ball and centimetres for one at it: 0.4 m of noise at the ball took three goals in four out of the game
    kick       the pitch is shown turned about that ball by this much (times 180 degrees, counter-clockwise)

Nothing ordered (zeros) is the body as it is: every player runs at the ball and kicks at the goal. The body reads its own
sensors and the ball anew every env step; an order stands for `steps` of them, so the policy's step is that much longer
and its reward is the sum over them. Nothing else is decided here: no roles, no rules for when to pass.

With `lasting: T` (seconds; 0 without) the order that stands is the last one faded by f = exp(-dt / T) plus the action times
sqrt(1 - f^2). Noise on the action is then noise of the same size on the order, but it lasts about T seconds, long enough
for a player to get somewhere else and for the reward to show what that was worth; noise drawn anew at every order mostly
cancels itself. The policy is shown the order that stands as well, so nothing is hidden from it.

With `beyond: D` (metres; 0 without) an order counts only while its player is further than D from the ball; nearer, the body
plays as it was trained to. Noise on the orders costs most there: 0.05 on the run and the kick of each team's nearest
player took four goals in ten out of the game. With `kick_anywhere` that holds for the run alone: where to kick is decided at
the ball (a pass is one number there).

With `two_footed` the body plays as its mirror image by the side of the goal it is SHOWN (`symmetry.BothFeet`), so an ordered
kick finds its good foot too. What the policy sees and orders is not mirrored. For a body trained with the env's `two_footed`.

With `keeper: CHECKPOINT` the first player of each team, its goalkeeper, is played by that body and the others by `body`
(`seats.Seats`); the orders reach both alike.

The policy reads the game (`game.observe`: ball, goals, every other player) and its player's own velocity and height, not
the joints. As an env's settings:

    env_config:
      orders: {body: CHECKPOINT.pth, steps: 10, reach: 2.0, lasting: 0.0, beyond: 0.0, kick_anywhere: false, two_footed: false, keeper: null}      # and the settings of `mjlab_soccer`
"""
import math

import numpy as np
import torch
from gymnasium import spaces

from rl_games.common.ivecenv import IVecEnv
from rl_games.envs.mjlab_soccer.env_cfg import PROPRIO_DIM as PROPRIO
from rl_games.envs.mjlab_soccer.seats import Seats

SETTINGS = ('body', 'steps', 'reach', 'lasting', 'beyond', 'kick_anywhere', 'two_footed', 'keeper')
ORDER_DIM = 3


def _turn(c, s, v):
    """`v` (n, 2) turned counter-clockwise by the angle with this cosine and sine (n,)."""
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], dim=-1)


def shown(obs, order, half, reach):
    """What the body is shown under `order` (n, 3): `obs` (own sensors, then `game.observe`) with the ball and the pitch
    moved as the module's docstring says. `half`: half the pitch's length and width."""
    out, at = obs.clone(), PROPRIO
    c, s = obs[:, at + 12], obs[:, at + 13]                                 # the player's heading on the pitch it attacks along +x
    place, ball = obs[:, at + 10:at + 12] * half, obs[:, at:at + 2] + _turn(c, -s, order[:, :2] * reach * obs[:, at:at + 2].norm(dim=-1, keepdim=True))
    angle = order[:, 2] * math.pi
    ca, sa = angle.cos(), angle.sin()
    out[:, at:at + 2] = ball
    for goal in (6, 8):                                                     # the goal it defends, the goal it attacks
        out[:, at + goal:at + goal + 2] = ball + _turn(ca, sa, obs[:, at + goal:at + goal + 2] - ball)
    to_ball = _turn(c, s, ball)                                             # on the pitch
    out[:, at + 10:at + 12] = (place + to_ball - _turn(ca, -sa, to_ball)) / half
    out[:, at + 12:at + 14] = _turn(ca, -sa, obs[:, at + 12:at + 14])
    return out


def mirror(team_size, ball_info=False, pass_info=False):
    """`symmetry_loss` maps for the observation and action of `OrdersEnv`."""
    from rl_games.envs.mjlab_soccer import symmetry
    maps = symmetry.maps(team_size, ball_info=ball_info, pass_info=pass_info)
    perm = [index - PROPRIO for index in maps['obs_perm'][PROPRIO:]]
    sign = maps['obs_sign'][PROPRIO:] + [1.0, -1.0, 1.0, 1.0]               # its own velocity, its height
    return {'obs_perm': perm + list(range(len(perm), len(perm) + 4)), 'obs_sign': sign, 'act_perm': [0, 1, 2], 'act_sign': [1.0, -1.0, -1.0]}


def three_v_three_ball_info():
    return mirror(3, ball_info=True)


def three_v_three_pass_info():
    return mirror(3, ball_info=True, pass_info=True)


def three_v_three_lasting():
    """With `lasting`: the order that stands is at the end of the observation."""
    maps = three_v_three_ball_info()
    n = len(maps['obs_perm'])
    return {**maps, 'obs_perm': maps['obs_perm'] + [n + k for k in maps['act_perm']], 'obs_sign': maps['obs_sign'] + maps['act_sign']}


class OrdersEnv(IVecEnv):
    """`MjlabSoccerVecEnv` played through frozen bodies: `body`, and `keeper` for the first player of each team, have
    `act(obs)` and `width`, how much of the observation they read (`league.FrozenActor`)."""

    def __init__(self, env, body, steps=10, reach=2.0, lasting=0.0, beyond=0.0, kick_anywhere=False, two_footed=False, keeper=None):
        if int(steps) < 1 or not float(reach) > 0.0 or not float(lasting) >= 0.0 or not float(beyond) >= 0.0:
            raise ValueError(f'orders: steps is 1 or more, reach more than 0, lasting and beyond 0 or more; got {steps!r}, {reach!r}, {lasting!r}, {beyond!r}')
        self.inner, self.steps, self.reach, self.beyond = env, int(steps), float(reach), float(beyond)
        self.half = torch.tensor(env.game.pitch, device=env.device, dtype=torch.float32) / 2
        self.step_dt, self.report = env.step_dt * self.steps, env.report // self.steps
        self.fade = math.exp(-self.step_dt / float(lasting)) if float(lasting) > 0.0 else 0.0
        self.standing = torch.zeros(self.num_actors, ORDER_DIM, device=self.half.device)       # the order that stands, with `lasting`
        self.kick_anywhere = bool(kick_anywhere)
        self.on_step = None                     # called with the simulator's infos after every env step of an order (a film)
        self._seen = env.reset()
        self.keepers = (0, env.team_size) if keeper is not None else ()         # the goalkeepers' seats (`population.Population`)
        self.body = Seats(body, env.num_envs, env.team_size, self._seen['obs'].shape[1], self.half.device, keeper=keeper, two_footed=two_footed)
        width = self._observation()['obs'].shape[1]
        self.observation_space = spaces.Box(-np.inf, np.inf, (width,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ORDER_DIM,), dtype=np.float32)

    def __getattr__(self, name):                # num_envs, players, team_size, game, pop_stats, ...: the simulator's
        if name == 'inner':
            raise AttributeError(name)
        return getattr(self.inner, name)

    def get_env_info(self):
        info = {key: value for key, value in self.inner.get_env_info().items() if key not in ('state_space', 'disc_obs_space')}
        return {**info, 'observation_space': self.observation_space, 'action_space': self.action_space}

    def get_env_state(self):
        return self.inner.get_env_state()

    def set_env_state(self, env_state):
        self.inner.set_env_state(env_state)

    def _observation(self):
        game = self._seen['states'][:, PROPRIO:]                            # the game, then what `game.privileged` adds
        return {'obs': torch.cat([game, self.standing], dim=-1) if self.fade else game.clone()}

    def reset(self):
        self._seen = self.inner.reset()
        self.body.decide_anew(torch.ones(self.num_envs, self.players, dtype=torch.bool, device=self.half.device))
        self.standing.zero_()
        return self._observation()

    @torch.no_grad()
    def step(self, orders):
        """A match that ends under the order is paid up to its end; its players play the rest of the order's steps, in the
        new match, without one. So do those that a goal places anew (`spawn.after_goal`), but their match is paid on."""
        orders = torch.as_tensor(orders, device=self.half.device, dtype=torch.float32).reshape(self.num_actors, ORDER_DIM).clamp(-1.0, 1.0)
        if self.fade:
            orders = (self.fade * self.standing + math.sqrt(1.0 - self.fade ** 2) * orders).clamp(-1.0, 1.0)
        reward, ended, outs, goals = 0.0, None, None, 0
        anew = getattr(self.inner.game, 'after_goal', False)
        for _ in range(self.steps):
            seen = self._seen['obs']
            counts = orders
            if self.beyond:
                far = (seen[:, PROPRIO:PROPRIO + 2].norm(dim=-1, keepdim=True) > self.beyond).to(orders.dtype)
                counts = orders * (torch.cat([far, far, torch.ones_like(far)], dim=-1) if self.kick_anywhere else far)
            self._seen, paid, dones, infos = self.inner.step(self.body.act(shown(seen, counts, self.half, self.reach)))
            if self.on_step is not None:
                self.on_step(infos)
            live = torch.ones_like(paid) if ended is None else (~ended).to(paid.dtype)
            reward = reward + paid * live
            goals = goals + infos['goals'] * live.reshape(self.num_envs, -1)[:, :1].to(infos['goals'].dtype)
            outs = infos['time_outs'].bool() if outs is None else outs | (infos['time_outs'].bool() & (live > 0))
            ended = dones.bool() if ended is None else ended | dones.bool()
            over = dones.bool()
            if anew:
                over = over | infos['goals'].bool().any(dim=1).repeat_interleave(self.num_actors // self.num_envs)
            orders = orders * ~over[:, None]
            self.body.decide_anew(over.reshape(self.num_envs, -1))
        self.standing = orders
        return self._observation(), reward, ended, {'time_outs': outs.to(torch.uint8), 'goals': goals}


def make(config_name, num_actors, orders=None, **settings):
    """The env of these settings: `MjlabSoccerVecEnv`, under `OrdersEnv` when they have `orders`."""
    if orders is not None:
        orders = dict(orders)
        if set(orders) - set(SETTINGS):
            raise ValueError(f'unknown orders settings {sorted(set(orders) - set(SETTINGS))}; known: {sorted(SETTINGS)}')
        if not orders.get('body'):
            raise ValueError('orders needs body: the checkpoint that plays under them')
    from rl_games.envs.mjlab_soccer_vecenv import MjlabSoccerVecEnv
    env = MjlabSoccerVecEnv(config_name, num_actors, **settings)
    if orders is None:
        return env
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    bodies = {part: FrozenActor(str(orders.pop(part)), env.device) for part in ('body', 'keeper') if orders.get(part)}
    return OrdersEnv(env, **{**orders, **bodies})
