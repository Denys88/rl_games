"""The left-right mirror of a G1 soccer player's observation and action, for `symmetry_loss` (rl_games' mirror loss:
the policy's mean on the mirrored observation is pulled to the mirror of its mean on the observation).

The mirror is the reflection in the vertical plane through the player's heading. The world is its own mirror image
(pitch, goals and ball are symmetric about the line between the goals), so a mirrored observation is as likely as
the observation, and a policy that turns to one side only is not the best one for either.

    symmetry_loss:
      coef: 0.5
      maps: rl_games.envs.mjlab_soccer.symmetry:solo          # team_size 0; `two_v_two`, `three_v_three` for teams

A config with a latent in the observation (the ASE skills run) has no mirror here: what the mirror of a skill
vector is, is not known.
"""
import functools

import torch

from rl_games.envs.mjlab_soccer.env_cfg import HISTORY, PROPRIO_DIM

_LEG = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
_ARM = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
JOINT_NAMES = (tuple(f'{side}_{joint}_joint' for side in ('left', 'right') for joint in _LEG)
               + ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')
               + tuple(f'{side}_{joint}_joint' for side in ('left', 'right') for joint in _ARM))
# In the player's frame (x ahead, y to its left, z up):
_VECTOR = (1.0, -1.0, 1.0)              # a place, a velocity, gravity
_TURN = (-1.0, 1.0, -1.0)               # an angular velocity
_ON_THE_FLOOR = (1.0, -1.0)             # the x and y of a vector; the cos and sin of an angle


def joint_maps(names=JOINT_NAMES):
    """(perm, sign): the mirrored joints are `q[perm] * sign`. Left and right swap; a joint that turns about the
    robot's x (roll) or z (yaw) changes sign, one about y (pitch, knee, elbow) does not."""
    swap = {'left': 'right', 'right': 'left'}
    other = [f'{swap[name.split("_")[0]]}_{name.split("_", 1)[1]}' if name.split('_')[0] in swap else name for name in names]
    return [names.index(name) for name in other], [-1.0 if '_roll_' in name or '_yaw_' in name else 1.0 for name in names]


def maps(team_size=0, history=HISTORY, ball_info=False, pass_info=False, role_info=False, past=0):
    """`obs_perm`, `obs_sign`, `act_perm`, `act_sign` (lists) for the observation of `mjlab_soccer` with this
    `team_size` and no latent: the robot's own sensors (`env_cfg`: gyro, gravity, joint angles, joint speeds, last
    action, each `history` steps), then the game (`game.observe`; `ball_info`, `pass_info` and `role_info` as
    the env's settings)."""
    joint_perm, joint_sign = joint_maps()
    same = lambda sign: (list(range(len(sign))), list(sign))
    perm, sign = [], []

    def add(part, times=1):
        part_perm, part_sign = part
        for _ in range(times):
            start = len(perm)
            perm.extend(start + index for index in part_perm)
            sign.extend(part_sign)

    for term in (same(_TURN), same(_VECTOR), (joint_perm, joint_sign), (joint_perm, joint_sign), (joint_perm, joint_sign)):
        add(term, history)
    # the ball's place (x, y, height) and velocity, the goal it defends, the goal it attacks, its place on the pitch,
    # its heading on the pitch
    add(same(_ON_THE_FLOOR + (1.0,) + _ON_THE_FLOOR + (1.0,) + 4 * _ON_THE_FLOOR))
    # every other player: where it is, its velocity, its heading against the player's, whether it is down
    add(same(3 * _ON_THE_FLOOR + (1.0,)), max(1, 2 * team_size) - 1)
    if ball_info and team_size:              # distances, speeds along a line, a cosine, a team: none has a left or a right
        add(same((1.0,) * (3 * (2 * team_size - 1) + 1)))
    if pass_info and team_size:
        add(same((1.0,) * 2))
    if role_info and team_size:              # the player's seat
        add(same((1.0,) * team_size))
    add(same(_ON_THE_FLOOR + (1.0,) + _ON_THE_FLOOR + (1.0,) + (3 * _ON_THE_FLOOR + (1.0,)) * (2 * team_size - 1)), past)      # the ball and the others then
    return {'obs_perm': perm, 'obs_sign': sign, 'act_perm': joint_perm, 'act_sign': joint_sign}


solo = functools.partial(maps, 0)
two_v_two = functools.partial(maps, 2)
three_v_three = functools.partial(maps, 3)
three_v_three_ball_info = functools.partial(maps, 3, ball_info=True)

SIDE_FAR = 2.0                  # m: a two-footed player chooses its side while the ball is farther than this
SIDE_SLACK = 0.15               # rad: and changes it once the goal is clearly to the other side


class BothFeet:
    """A policy with one good foot, played with both (the env's setting `two_footed`): a player whose goal lies to the
    right of its way to the ball is shown the mirror image of its world and moves the mirror image of the action, so
    the policy always finds the goal to its left. The play is symmetric by construction, whatever the policy; a mirror
    loss only pulls towards that, and the mean of a kick with the left and one with the right foot is no kick.
    Measured on a drills body that had the ball on its right 87% of the time: 50%, with as many goals and falls."""

    def __init__(self, scenes, players, team_size, ball_info, device, pass_info=False, role_info=False, past=0):
        table = maps(team_size, ball_info=ball_info, pass_info=pass_info, role_info=role_info, past=past)
        put = lambda key, dtype: torch.tensor(table[key], device=device, dtype=dtype)
        self.obs_perm, self.act_perm = put('obs_perm', torch.long), put('act_perm', torch.long)
        self.obs_sign, self.act_sign = put('obs_sign', torch.float32), put('act_sign', torch.float32)
        self.extra_sign = torch.tensor(_VECTOR + (1.0,), device=device)               # `game.privileged`: a velocity, a height
        self.flip = torch.zeros(scenes, players, dtype=torch.bool, device=device)     # who plays as its mirror image now
        self._anew = torch.ones_like(self.flip)

    def decide_anew(self, who):
        """The players `who` (N, P) were placed anew: they choose at the next `choose`, wherever the ball is."""
        self._anew |= who

    def choose(self, obs):
        """`obs` (N, P, D) as the players see it, not mirrored."""
        ball = obs[..., PROPRIO_DIM:PROPRIO_DIM + 2]
        way = obs[..., PROPRIO_DIM + 8:PROPRIO_DIM + 10] - ball                       # from the ball to the goal it attacks
        left = torch.atan2(ball[..., 0] * way[..., 1] - ball[..., 1] * way[..., 0], (ball * way).sum(dim=-1))
        clearly = torch.where(self.flip, left < SIDE_SLACK, left < -SIDE_SLACK)
        self.flip = torch.where(self._anew, left < 0, torch.where(ball.norm(dim=-1) > SIDE_FAR, clearly, self.flip))
        self._anew = torch.zeros_like(self._anew)

    def shown(self, obs):
        """(N, P, D), D the observation's width or that of the critic's state: mirrored for the players that are."""
        n = len(self.obs_perm)
        mirrored = obs[..., self.obs_perm] * self.obs_sign
        if obs.shape[-1] > n:
            mirrored = torch.cat([mirrored, obs[..., n:] * self.extra_sign], dim=-1)
        return torch.where(self.flip[..., None], mirrored, obs)

    def moved(self, actions):
        """(N, P, joints) what the players do when the policy says `actions`."""
        return torch.where(self.flip[..., None], actions[..., self.act_perm] * self.act_sign, actions)
