"""Seats: every player of a match played by the frozen body of its seat.

The first player of each team is its goalkeeper when there is a `keeper` body; the others are played by the `field` body. A
body is an actor with `act(obs)` and `width` (`league.FrozenActor`), and its width says what it reads of a player's
observation (`game.observe` behind the robot's own sensors):

    itself, the ball and the goals     a body from the drills for one robot
    everybody                          a body trained in this very game, with or without `role_info`
    three others                       a body trained two against two with `ball_info` and `pass_info`: it is shown its field mate
                                       (without a goalkeeper: the mate nearer the ball) and the two opponents nearest the ball

With `two_footed` each plays as its mirror image by the side of its goal (`symmetry.BothFeet`), as the drilled bodies were trained.
"""
import torch

from rl_games.envs.mjlab_soccer.env_cfg import PROPRIO_DIM
from rl_games.envs.mjlab_soccer.game import game_dim

SOLO = PROPRIO_DIM + game_dim(1)
TWO = PROPRIO_DIM + game_dim(4, True, True)


def as_two(obs, team_size, keeper):
    """(N, P, TWO): the observations (N, P, all of `ball_info` and `pass_info`) as of a game of two against two."""
    n, p = obs.shape[:2]
    others, mates = 2 * team_size - 1, team_size - 1
    each = obs[..., SOLO:SOLO + 7 * others].reshape(n, p, others, 7)
    about = obs[..., SOLO + 7 * others:SOLO + 10 * others].reshape(n, p, others, 3)     # first of it: how much further from the ball than I
    far = about[..., 0].clone()
    if keeper:                                                      # a player's slot k is the mate k + 1 seats on
        seat = torch.arange(p, device=obs.device) % team_size
        for slot in range(mates):
            far[:, :, slot] = torch.where((seat + slot + 1) % team_size == 0, torch.inf, far[:, :, slot])
    mate = far[..., :mates].argmin(dim=-1, keepdim=True)
    foes = mates + far[..., mates:].argsort(dim=-1)[..., :2]
    pick = torch.cat([mate, foes], dim=-1)[..., None]
    return torch.cat([obs[..., :SOLO], each.gather(2, pick.expand(n, p, 3, 7)).flatten(2), about.gather(2, pick.expand(n, p, 3, 3)).flatten(2),
                      obs[..., SOLO + 10 * others:SOLO + 10 * others + 3]], dim=-1)


class Seats:
    def __init__(self, field, scenes, team_size, width, device, keeper=None, two_footed=False, past=0):
        """`width`: of a player's observation, with the env's `past` of that many moments. `keeper` None: the field body plays every seat."""
        self.scenes, self.players, self.team_size, self.width, self.keeper = scenes, 2 * team_size, team_size, width, keeper is not None
        first = [0, team_size] if self.keeper else []
        self.parts = [(body, torch.tensor(seats, device=device)) for body, seats in
                      ((keeper, first), (field, [k for k in range(self.players) if k not in first])) if seats]
        full = PROPRIO_DIM + game_dim(self.players, True, True)
        before = game_dim(self.players, past=past) - game_dim(self.players)
        now = width - before                                       # `past` comes last and `role_info` before it: a body without them reads what is before
        roles = team_size if now == full + team_size else 0
        everybody = (width, now, now - roles)
        self.feet = []
        for body, seats in self.parts:
            if body.width == TWO != width and now - roles != full:
                raise ValueError('a body trained two against two needs the env settings ball_info and pass_info')
            if body.width not in (SOLO, TWO, *everybody):
                raise ValueError(f'a body reads itself alone ({SOLO} numbers), three others ({TWO}) or everybody ({width}), not {body.width} numbers')
            if two_footed:
                from rl_games.envs.mjlab_soccer.symmetry import BothFeet
                size = 0 if body.width == SOLO else 2 if body.width == TWO else team_size
                then = past if past and body.width == width else 0
                told = roles if roles and body.width in (width, now) else 0
                extra = body.width - PROPRIO_DIM - game_dim(max(1, 2 * size), past=then) - told
                pairs = 3 * (2 * size - 1) + 1                      # what `ball_info` adds
                self.feet.append(BothFeet(scenes, len(seats), size, extra >= pairs > 0, device, pass_info=size > 0 and extra in (2, pairs + 2), role_info=told > 0, past=then))

    def decide_anew(self, who):
        """The players `who` (N, P) were placed anew."""
        for feet, (_, seats) in zip(self.feet, self.parts):
            feet.decide_anew(who[:, seats])

    @torch.no_grad()
    def act(self, obs):
        """`obs` (N * P, width) -> what every player does (N * P, joints)."""
        obs = obs.reshape(self.scenes, self.players, -1)
        two = as_two(obs, self.team_size, self.keeper) if any(body.width == TWO != self.width for body, _ in self.parts) else None
        out = None
        for k, (body, seats) in enumerate(self.parts):
            seen = (two if body.width == TWO != self.width else obs[..., :body.width])[:, seats]
            if self.feet:
                self.feet[k].choose(seen)
                seen = self.feet[k].shown(seen)
            moves = body.act(seen.reshape(-1, body.width)).reshape(self.scenes, len(seats), -1)
            if self.feet:
                moves = self.feet[k].moved(moves)
            if out is None:
                out = torch.zeros(self.scenes, self.players, moves.shape[-1], dtype=moves.dtype, device=moves.device)
            out[:, seats] = moves
        return out.reshape(self.scenes * self.players, -1)
