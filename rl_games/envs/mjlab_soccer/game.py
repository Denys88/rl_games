"""The game of G1 soccer on top of mjlab's environment: spawning, what a player sees of the game, the reward
of every player, goals, and the frames the AMP discriminator sees.

mjlab's managers pay one reward a scene; here every player has its own. The x axis runs from the home goal
(-x) to the away goal (+x); a player's `side` is +1 if it attacks +x. Everything a player sees of the game is
in its own heading frame, with the pitch turned for players that attack -x, so one policy plays both sides.

Game observation of a player (`game_dim(P)` numbers):
  ball position (x, y in its frame; z above the floor) 3, ball velocity 3, its own goal 2, the opponents'
  goal 2, its place on the pitch (x and y over the half sizes, cos and sin of its heading) 4, and for every
  other player, team mates first: position 2, velocity 2, heading (cos, sin) 2, down 1.
With `ball_info` (`game_dim(P, ball_info=True)`), after all of that: for every other player in the same order how
  much farther from the ball it is than the player itself (m), how fast it closes on the ball (m/s) and the cosine
  between its heading and its line to the ball, 3; then which team last had the ball (1 the player's, -1 the other,
  0 nobody since the ball was put down), 1. A player alone has none of these.
With `pass_info`, after that: whether the player itself was the last at the ball, and how many passes its team has made
  since it won the ball, over PASS_MOST, 2.
With `role_info`, last of all: the player's seat in its team as a one-hot, one number a seat (the first seat is the
  goalkeeper's with `spawn.goalie`), so that one policy can play every role.

With `past`, a list of how many env steps ago, behind all of that for each of them: the ball (6 numbers) and every other
player (7, in the order of now) as they were then, seen from where the player is now.

The other players come in the order of their seats, counted on from the player's own. With `near_first` they come by what
they are: the field mates, the one nearer the ball before the other, then the own goalkeeper; then the opponents' goalkeeper
and their field players, the nearer first.

Nobody is ever put back after a fall. A scene starts anew on its time-out or when its physics is not finite
(mjlab resets it inside `env.step`; the `spawn` event of `env_cfg` calls `SoccerGame.spawn`). After a goal
only the ball is placed anew.
"""

import math

import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse

from rl_games.envs.dmc_soccer_motion import quat_mul, quat_to_mat, yaw_quat
from rl_games.envs.mjlab_soccer import motion as mo
from rl_games.envs.mjlab_soccer.env_cfg import player_tables, soccer_env_cfg
from rl_games.envs.mjlab_soccer.scene import BALL_OUT, BALL_RADIUS, GOAL, GOAL_DEPTH, PITCH, checked_pitch, player_names

STAND_HEIGHT = 0.76                 # the pelvis of a G1 standing with its knees bent (mjlab's default pose)
DOWN_HEIGHT = 0.45                  # a pelvis below this is a player that is down
TOUCH_RANGE = 0.6                   # a ball this close to a pelvis (on the floor plan) is at that player's feet
FEET_HEIGHT = 0.6                   # a pelvis at or above this is a player on its feet (the lowest of the locomotion clips)
UP_HEIGHT = 0.6                     # and above this one that stands
PLAYER_CLEARANCE = 2.0              # m between players when they are placed
BALL_CLEARANCE = 1.0                # m between a placed ball and every player
SPAWN_EDGE = 1.0                # m: players and the ball are placed this far inside the lines, or further
ROLL_SPEED = (2.0, 6.0)               # m/s of a ball that rolls when it is placed (`rolling`)
SHOT_SPEED, SHOT_RANGE = (5.0, 10.0), (5.0, 10.0)   # m/s, and m from the goal, of the shot a `keeper` start faces
LOFT_TIME, LOFT_HEIGHT = (0.8, 1.0), (0.25, 1.05)    # s in the air (at most 14 m/s over the ground), and m above the floor at the goal line, of a `lofted` one
LOFT_SPEED = 14.0
PASS_MATE = (4.0, 8.0)                # m from the ball to the mates of the player at it in a `passer` start
DUEL_REACH, DUEL_CLEAR = (1.0, 2.5), 4.0      # m from the ball of a `duel` start: the two players at it; everybody else
GOALIE_CLEAR = 5.0                  # m between the ball and a guarded goal in a `goalie` start
AHEAD_SPREAD = 0.35             # rad: how far off the player's heading the ball of a `ball_ahead` start may be
PRIVILEGED_DIM = 4                  # for the critic only: the pelvis' linear velocity in its frame, its height
REWARD_DEFAULTS = {'scale': 0.1, 'goal': 150.0, 'concede': 0.0, 'ball_to_goal': 0.5, 'to_ball': 0.25, 'time': 0.05,
                   'upright': 1.0, 'action_rate': 2.0, 'joint_limit': 1.0,
                   # 1: speed towards the ball counts only as far as the player faces the ball (times the cosine of the
                   # ball's bearing, nothing beyond 90 degrees), towards it and away alike; 0: whichever way it faces.
                   # Not a term of its own.
                   'face_ball': 0.0,
                   # paid a step to the team's player closest to the ball for facing it: (1 + cos of the ball's
                   # bearing) / 2, times how upright it is. With `face_ball` alone a player with its back to the
                   # ball gains nothing by turning, and a step in any direction costs on average.
                   'face': 0.0,
                   # a step off its feet (pelvis under FEET_HEIGHT) costs a player `floor`, but only once it has been
                   # off them for `floor_grace` seconds on end: a fall followed by a prompt get-up is free, lying
                   # about, sitting or kneeling is not. `upright` pays every step on its feet instead, so there
                   # each fall costs, and a player in a crowd learns to be careful before it learns to win the ball.
                   'floor': 0.0, 'floor_grace': 2.0,
                   # who is paid `to_ball` and `ball_to_goal`. 0: the whole team (to_ball for its closest player's
                   # speed, ball_to_goal whoever moved the ball). 1: the player: to_ball the team's closest player
                   # alone, for its own speed, and ball_to_goal the player that last had the ball at its feet
                   # (within TOUCH_RANGE), if it is rolling at the goal that player attacks. In between: a blend.
                   # Not a term of its own.
                   'per_player': 0.0,
                   # 1: what `per_player` pays of `to_ball` goes to every player for its own speed, not to the team's
                   # closest alone, who else would learn to stand and watch: the drills' pay for a crowd that shares
                   # one ball. Without `per_player` it does nothing. Not a term of its own.
                   'all_chase': 0.0,
                   # what a metre a second of the ball at the goal a team DEFENDS costs each of its players, inside
                   # the term `ball_to_goal` (capped as the pay is; the whole team, whatever `per_player`). With
                   # `ball_to_goal` alone a ball rolling home costs nothing until it is in: winning it back or
                   # standing in its way earns nothing, and the two teams collect the pay in turn. With the same
                   # weight as `ball_to_goal` what one team is paid the other pays.
                   'ball_to_own_goal': 0.0,
                   # paid a step for the team's player farthest from the ball, by how near it stands to the point
                   # halfway between the ball and the goal the team defends: all of it there, nothing COVER_RANGE
                   # away, times how upright it is. To the whole team, or under `per_player` to that player alone;
                   # a team of one is paid nothing. Nothing else pays the second player for not joining the chase,
                   # and with the drills controller on both sides that place alone wins 54.5% of the goals.
                   'cover': 0.0,
                   # m: the place `cover` pays for is at least this far from the ball towards the goal the team
                   # defends, and never behind that goal (a ball closer to the goal than this puts the place in
                   # its mouth). 0: halfway, which is 2-4 m from a ball in midfield. Not a term of its own.
                   'cover_min': 0.0,
                   # what a metre a second of the ball's speed at the attacked goal ABOVE `shot_speed` pays a step, to
                   # whom `ball_to_goal` pays. `ball_to_goal` pays a metre the same whether the ball is pushed there
                   # or struck, and a player running through the ball collects it without risking its balance; a
                   # ball that leaves at V and slows down evenly earns this in proportion to (V - shot_speed) squared.
                   # `shot_speed` (m/s, faster than a G1 runs) is not a term of its own.
                   'shot': 0.0, 'shot_speed': 4.0,
                   # paid a step for a jump at a ball in the air: a metre of the LOWER foot above JUMP_FOOT (JUMP_CAP
                   # at most) for a player on its feet (pelvis at FEET_HEIGHT or above), while the ball is above JUMP_BALL and within JUMP_RANGE.
                   'jump': 0.0,
                   # what a goal pays the team on top for each pass before it, PASS_MOST at most. A pass: the ball goes
                   # PASS_LENGTH or more from one player to a team mate (TOUCH_RANGE) that was as far from it when it left,
                   # with no opponent at it between.
                   'pass_goal': 0.0,
                   # what such a pass pays the team at once, the first PASS_MOST of a move only: kicking to and fro pays no more.
                   'pass': 0.0,
                   # what a step within CROWD of the ball costs a player while a mate on its feet is nearer to it: all of it at
                   # the ball, nothing at CROWD. To that player alone, so that it is the one who learns to stay away.
                   'crowd': 0.0,
                   # a team's first player is its goalkeeper: what a metre beyond GUARD from the middle of the goal it defends
                   # costs it a step, GUARD_CAP metres at most. Nobody else pays.
                   'guard': 0.0}
GUARD, GUARD_CAP = 3.0, 5.0         # m
CROWD = 4.0                         # m
PASS_LENGTH, PASS_MOST = 3.0, 2     # m; passes
JUMP_FOOT, JUMP_CAP = 0.12, 0.5     # m: an ankle is 0.04 above the floor in a stand; no jump pays for more than this
JUMP_BALL, JUMP_RANGE = 0.4, 3.0    # m: a ball that flies, and how near it must be
COVER_RANGE = 3.0               # m: how far from its place the covering player is still paid (`cover`)
JOINT_LIMIT_CAP = 3.0           # rad: a player's joints are charged at most this far past their limits, all together (play: 0.04)
BALL_SPEED_CAP, PLAYER_SPEED_CAP = 15.0, 6.0        # m/s: no speed pays more than these (physics that blows up stays finite)
SPAWN_KINDS = ('lying', 'get_up')   # the rest start on a frame of a locomotion clip
BANK_SECONDS = 3.0


def game_dim(players, ball_info=False, pass_info=False, role_info=False, past=0):
    return (14 + 7 * (players - 1) + ((3 * (players - 1) + 1) if ball_info and players > 1 else 0) + (2 if pass_info and players > 1 else 0)
            + (players // 2 if role_info else 0) + past * (6 + 7 * (players - 1)))


def do_not_report_iteration_limits(sim):
    """MuJoCo Warp 4 prints a line for every world whose solve reaches the option's iterations. Ours are few on
    purpose (`env_cfg`), so those two reports go; rows or contacts that do not fit are still reported."""
    from mujoco_warp._src import types
    kind = getattr(types, 'OverflowType', None)
    if kind is None or not hasattr(kind, 'ITERATIONS'):
        return
    sim.wp_model.opt.warn_overflow = int(sim.wp_model.opt.warn_overflow) & ~int(kind.ITERATIONS | kind.LS_ITERATIONS)
    sim.create_graph()                          # what a step reports is part of its captured graph


def build(num_envs, team_size, motion, device='cuda', reward=None, spawn=None, seed=0, ball_info=False, pass_info=False, role_info=False, near_first=False,
          past=(), **cfg_kwargs):
    """The mjlab environment and its game. `cfg_kwargs` go to `soccer_env_cfg`."""
    cfg = soccer_env_cfg(num_envs, team_size, **cfg_kwargs)
    cfg.seed = int(seed)
    env = ManagerBasedRlEnv(cfg, device=device)
    do_not_report_iteration_limits(env.sim)
    return env, SoccerGame(env, motion, team_size, reward, spawn, seed, pitch=cfg_kwargs.get('pitch'), ball_info=ball_info,
                           pass_info=pass_info, role_info=role_info, near_first=near_first, past=past)


class SoccerGame:
    def __init__(self, env, motion, team_size, reward=None, spawn=None, seed=0, bank_size=1024, pitch=None, ball_info=False, pass_info=False, role_info=False,
                 near_first=False, past=()):
        unknown = set(reward or {}) - set(REWARD_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown reward terms {sorted(unknown)}; known: {sorted(REWARD_DEFAULTS)}')
        self.env, self.motion, self.team_size = env, motion, team_size
        self.pitch = checked_pitch(PITCH if pitch is None else pitch)            # (length, width) between the lines, as the scene's
        self.spawn_half = (self.pitch[0] / 2 - SPAWN_EDGE, self.pitch[1] / 2 - SPAWN_EDGE)
        self.names = player_names(team_size)
        self.players = [env.scene[name] for name in self.names]
        self.ball = env.scene['ball']
        self.num_envs, self.num_players, self.device = env.num_envs, len(self.names), env.device
        self.per_team = max(team_size, 1)
        self.ball_info, self.pass_info, self.role_info = bool(ball_info), bool(pass_info), bool(role_info)
        self.near_first = bool(near_first)
        self.past = tuple(int(steps) for steps in (past or ()))
        if any(steps < 1 for steps in self.past) or (self.past and team_size < 1):
            raise ValueError(f'past is a list of how many env steps ago, each 1 or more, in a game with other players; got {past}')
        self.reward_w = {**REWARD_DEFAULTS, **(reward or {})}
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed) + 4241)
        n, p = self.num_envs, self.num_players
        body_names = list(self.players[0].body_names)
        self.key_bodies = [body_names.index(name) for name in mo.KEY_BODIES]
        self.torso_body = body_names.index('torso_link')
        # one gather reads every player's state: an env step is mostly the cost of launching small operations, and
        # reading player by player launches four times as many
        tables = player_tables(env, self.names)
        self._sim, self._root, self._joint_q, self._joint_v = tables.sim, tables.root, tables.joint_q, tables.joint_v
        self._key = torch.stack([torch.as_tensor(player.indexing.body_ids, dtype=torch.long, device=self.device)[self.key_bodies]
                                 for player in self.players])                    # (P, 5) bodies
        model = env.sim.mj_model
        self.weight = 9.81 * float(sum(model.body_mass[i] for i in range(model.nbody) if model.body(i).name.startswith(self.names[0] + '/')))
        home = torch.tensor([1.0 if name.startswith('home') else -1.0 for name in self.names], device=self.device)
        self.side = home.expand(n, p).clone()
        self.heading = torch.zeros(n, p, device=self.device)
        self.spawn_index = torch.full((n, p), -1, dtype=torch.long, device=self.device)     # the clip frame a player started on
        self.prev_action = torch.zeros(n, p, mo.JOINTS, device=self.device)
        self.idle = torch.zeros(n, p, dtype=torch.bool, device=self.device)                # away players a drill does without (`defenders`)
        self.off_feet_steps = torch.zeros(n, p, dtype=torch.long, device=self.device)
        self.last_touch = torch.full((n,), -1, dtype=torch.long, device=self.device)       # the player that last had the ball
        self.passes = torch.zeros(n, dtype=torch.long, device=self.device)                 # its team's since it won the ball, PASS_MOST at most
        self._touch_xy = torch.zeros(n, 2, device=self.device)                             # where the ball was then
        self._touch_far = torch.zeros(n, p, device=self.device)                            # and how far from it everybody
        self.goal_pause = 0.0                   # s: after a goal the ball lies in the net this long before the new one comes (videos)
        self._pause = torch.zeros(n, dtype=torch.long, device=self.device)                 # steps of that left, a scene each
        # `past`: how the ball (place, velocity) and the players (x, y, their velocity, heading, down) were, newest first
        self._track = [torch.zeros(max(self.past, default=0) + 1, n, *shape, device=self.device) for shape in ((6,), (p, 6))]
        self._fresh, self._fresh_ball = (torch.ones(n, dtype=torch.bool, device=self.device) for _ in range(2))
        self._anew = torch.zeros(n, dtype=torch.bool, device=self.device)                  # `after_goal`: to be placed anew in the next step
        self._respawned = torch.zeros(n, dtype=torch.bool, device=self.device)             # placed anew in this one
        self.spawn_history = 1                  # a clip start has this many frames of its piece behind it (the AMP window)
        self._ball_pos = torch.zeros(n, 3, device=self.device)
        self._ball_vel = torch.zeros(n, 3, device=self.device)
        self._ball_written = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._assisting = False
        self.compiled = ()
        self.bank = None
        self._spawn_share = {}
        self.fallen, self._fallen_file = None, None
        self.spawn_share = spawn or {}
        env.soccer_game = self
        self.bank = self._fallen_bank(bank_size)

    # --- settings ----------------------------------------------------------------------------------------------

    COMPILABLE = ('observe', 'privileged', 'amp_frames', 'after_step')

    def compile(self, on=True, after_step=True):
        """Have `torch.compile` fuse the small operations of the game's reading and reward code: an env step is
        mostly the cost of launching them (measured at 1,536 scenes: `observe` 1.60 -> 0.09 ms, `after_step` 2.27 ->
        0.30). The results are the plain code's to float32 rounding. The reward weights are compiled in as
        constants: one that changes means a new compilation (seconds), and torch gives up after a few, so leave
        `after_step` plain when the weights move every step (a reward schedule). `on=False` puts the plain code back."""
        for name in self.COMPILABLE:
            vars(self).pop(name, None)           # the plain method again
        self.compiled = tuple(name for name in self.COMPILABLE if on and (after_step or name != 'after_step'))
        for name in self.compiled:
            setattr(self, name, torch.compile(getattr(self, name)))

    @property
    def spawn_share(self):
        return self._spawn_share

    @spawn_share.setter
    def spawn_share(self, share):
        share = dict(share)
        ahead = float(share.pop('ball_ahead', 0.0))
        if not 0.0 <= ahead <= 1.0:
            raise ValueError(f'spawn: ball_ahead is a share from 0 to 1; got {ahead!r}')
        own_half, after_goal = float(share.pop('own_half', 0.0)), share.pop('after_goal', False)
        if not 0.0 <= own_half <= 1.0:
            raise ValueError(f'spawn: own_half is a share from 0 to 1; got {own_half!r}')
        if not isinstance(after_goal, bool):
            raise ValueError(f'spawn: after_goal is true or false; got {after_goal!r}')
        rolling, keeper, lofted = (float(share.pop(name, 0.0)) for name in ('rolling', 'keeper', 'lofted'))
        if not 0.0 <= lofted <= 1.0:
            raise ValueError(f'spawn: lofted is a share from 0 to 1; got {lofted!r}')
        if not 0.0 <= rolling <= 1.0:
            raise ValueError(f'spawn: rolling is a share from 0 to 1; got {rolling!r}')
        if not 0.0 <= keeper <= 1.0 or (keeper > 0 and self.team_size > 0):
            raise ValueError(f'spawn: keeper is a share from 0 to 1, for a player alone (team_size 0); got {keeper!r}')
        defenders = share.pop('defenders', None)
        if defenders is not None and (not len(defenders) or self.team_size < 1 or any(k not in range(self.team_size + 1) for k in defenders)):
            raise ValueError(f'spawn: defenders is a list of how many of the away team play, each 0 to {self.team_size}; got {defenders!r}')
        passer = float(share.pop('passer', 0.0))
        if not 0.0 <= passer <= 1.0 or (passer > 0 and self.team_size < 2):
            raise ValueError(f'spawn: passer is a share from 0 to 1, for a team of two or more; got {passer!r}')
        self.passer = passer             # of the starts: one of the home team at the ball, its mates PASS_MATE from it
        duel = float(share.pop('duel', 0.0))
        if not 0.0 <= duel <= 1.0 or (duel > 0 and (self.team_size < 1 or passer > 0)):
            raise ValueError(f'spawn: duel is a share from 0 to 1, for teams and not beside passer; got {duel!r}')
        self.duel = duel                 # of the starts: one field player of each team at the ball, the rest away from it
        fallen, fallen_share = share.pop('fallen', None), float(share.pop('fallen_share', 0.0))
        if not 0.0 <= fallen_share <= 1.0 or (fallen_share > 0 and not fallen):
            raise ValueError(f'spawn: fallen_share is a share from 0 to 1, with the file `fallen` it draws from; got {fallen_share!r}, {fallen!r}')
        goalie = share.pop('goalie', None)
        if goalie not in (None, 'home', 'both') or (goalie and self.team_size < 1):
            raise ValueError(f'spawn: goalie is home or both, for teams; got {goalie!r}')
        self.goalie = {None: (), 'home': (0,), 'both': (0, self.team_size)}[goalie]      # the players that start in the goal they defend
        self.defenders = None if defenders is None else torch.tensor([int(k) for k in defenders], device=self.device)     # a start draws one of them
        self.rolling = rolling           # of the placed balls: rolling at ROLL_SPEED, half of them at a player
        self.keeper = keeper             # of the starts: a shot on the goal the player defends, the player in front of it
        self.lofted = lofted             # of the `keeper` shots: through the air, the rest along the floor
        self.own_half = own_half         # of the starts: every player in the half of the goal it defends, the ball anywhere
        self.after_goal = after_goal     # a goal places everybody anew by the same rules, not only the ball
        self.ball_ahead = ahead          # of the starts on a walking frame: the player faces the ball within AHEAD_SPREAD
        if set(share) - set(SPAWN_KINDS) or any(not 0.0 <= v <= 1.0 for v in share.values()) or sum(share.values()) > 1.0 + 1e-9:
            raise ValueError(f'spawn: shares of {SPAWN_KINDS} that sum to at most 1; got {share!r}')
        if fallen != self._fallen_file:
            kept = torch.load(fallen, map_location=self.device, weights_only=True) if fallen else None
            self.fallen = None if kept is None else {key: kept[key].float() for key in ('height', 'quat', 'joint_pos')}
            self._fallen_file = fallen
        self.fallen_share = fallen_share        # of the lying starts: a pose of that file, the rest from the env's own bank
        self._spawn_share = share

    def hold_controls(self):
        """Write the motors' controls to the simulation on the first physics step of an env step only. mjlab writes
        them before every physics step, four times an env step; with MuJoCo's own position motors and no delay the
        control is the target, which changes once an env step, so the other three writes repeat it (measured at
        1,536 scenes: 2.0 ms an env step for the four). Raises for motors whose control depends on the state or on
        the physics step. Returns a function that puts mjlab's way back."""
        for player in self.players:
            if player._custom_actuators or player._builtin_group._delayed_groups or player._fused_actuator_group._groups:
                raise NotImplementedError('hold_controls: motors with a delay or a control law of their own need every physics step')
        manager, scene, decimation = self.env.action_manager, self.env.scene, self.env.cfg.decimation
        process, apply, write = manager.process_action, manager.apply_action, scene.write_data_to_sim
        substep = [0]                            # within an env step: 1 .. decimation; 0 outside one

        def process_action(action):
            substep[0] = 0
            return process(action)

        def apply_action():
            substep[0] += 1
            if substep[0] == 1:
                apply()

        def write_data_to_sim(*scenes, **named):  # mjlab from 1.6.2 on names the scenes that a reset writes
            if substep[0] <= 1:                  # the first physics step, or a write outside the steps (after a reset)
                write(*scenes, **named)
            if substep[0] >= decimation:
                substep[0] = 0

        manager.process_action, manager.apply_action, scene.write_data_to_sim = process_action, apply_action, write_data_to_sim

        def release():
            manager.process_action, manager.apply_action, scene.write_data_to_sim = process, apply, write

        return release

    # --- reading -----------------------------------------------------------------------------------------------

    def _stack(self, read):
        return torch.stack([read(player.data) for player in self.players], dim=1)

    def root_position(self):
        return self._sim.xpos[:, self._root]                                         # (N, P, 3)

    def root_quat(self):
        return self._sim.xquat[:, self._root]                                        # (N, P, 4) w, x, y, z

    def root_velocity(self):
        """(N, P, 3) of the pelvis' own origin, in the world (mjlab's `compute_velocity_from_cvel`: MuJoCo keeps a
        body's velocity at its tree's centre of mass)."""
        cvel = self._sim.cvel[:, self._root]
        offset = self._sim.subtree_com[:, self._root] - self._sim.xpos[:, self._root]
        return cvel[..., 3:6] - torch.cross(cvel[..., 0:3], offset, dim=-1)

    def root_angular_velocity(self):
        return self._sim.cvel[:, self._root, 0:3]

    def joint_position(self):
        return self._sim.qpos[:, self._joint_q]                                      # (N, P, 29)

    def joint_velocity(self):
        return self._sim.qvel[:, self._joint_v]

    def ball_position(self):
        """(N, 3). A ball placed since the physics last ran is where it was placed."""
        return torch.where(self._ball_written[:, None], self._ball_pos, self.ball.data.root_link_pos_w)

    def ball_velocity(self):
        return torch.where(self._ball_written[:, None], self._ball_vel, self.ball.data.root_link_lin_vel_w)

    def down(self):
        return self.root_position()[..., 2] < DOWN_HEIGHT                            # (N, P)

    def _headings(self):
        """(N, P) every player's heading (`motion.heading_vector`: steady through a fall and on the floor); in the
        rare pose where that vector is shorter than 0.1 the player keeps the heading it last had."""
        vector = mo.heading_vector(quat_to_mat(self.root_quat()))
        clear = (vector ** 2).sum(dim=-1) > 0.01
        self.heading = torch.where(clear, torch.atan2(vector[..., 1], vector[..., 0]), self.heading)
        return self.heading

    def observe(self):
        """(N, P, game_dim(P, self.ball_info, self.pass_info, self.role_info)); see the module docstring."""
        n, p = self.num_envs, self.num_players
        pos, vel, heading = self.root_position(), self.root_velocity(), self._headings()
        c, s = heading.cos(), heading.sin()

        def turned(v):                                                               # world xy -> the player's frame
            return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], dim=-1)

        ball, ball_vel = self.ball_position()[:, None], self.ball_velocity()[:, None].expand(n, p, 3)
        goal = torch.stack([self.side * self.pitch[0] / 2, torch.zeros_like(self.side)], dim=-1)          # the one it attacks
        half = torch.tensor([self.pitch[0] / 2, self.pitch[1] / 2], device=self.device)
        own = heading + (self.side < 0) * math.pi                                    # the pitch turned for the -x side
        parts = [turned(ball[..., :2] - pos[..., :2]), ball[..., 2:].expand(n, p, 1), turned(ball_vel[..., :2]), ball_vel[..., 2:],
                 turned(-goal - pos[..., :2]), turned(goal - pos[..., :2]),
                 self.side[..., None] * pos[..., :2] / half, own.cos()[..., None], own.sin()[..., None]]
        if p > 1:
            down = (pos[..., 2] < DOWN_HEIGHT).float()
            slots = self._near_first(pos, ball) if self.near_first else self._others()
            row = torch.arange(n, device=self.device)[:, None] if self.near_first else slice(None)
            for shift in slots:                                                      # (P,) or (N, P): who each player looks at
                rel = heading[row, shift] - heading
                parts += [turned(pos[row, shift, :2] - pos[..., :2]), turned(vel[row, shift, :2]), rel.cos()[..., None], rel.sin()[..., None],
                          down[row, shift][..., None]]
            if self.ball_info:
                to_ball = ball[..., :2] - pos[..., :2]
                distance = to_ball.norm(dim=-1)
                line = to_ball / distance.clamp_min(1e-6)[..., None]
                closing, facing = (vel[..., :2] * line).sum(dim=-1), c * line[..., 0] + s * line[..., 1]
                for shift in slots:
                    parts += [(distance[row, shift] - distance)[..., None], closing[row, shift][..., None], facing[row, shift][..., None]]
                team = torch.arange(p, device=self.device) // self.per_team
                theirs = torch.div(self.last_touch, self.per_team, rounding_mode='floor')[:, None]
                parts += [torch.where(self.last_touch[:, None] < 0, 0.0, torch.where(theirs == team, 1.0, -1.0))[..., None]]
            if self.pass_info:
                me = torch.arange(p, device=self.device)
                ours = (self.last_touch[:, None] >= 0) & (torch.div(self.last_touch, self.per_team, rounding_mode='floor')[:, None] == me // self.per_team)
                parts += [(self.last_touch[:, None] == me).float()[..., None], (ours * self.passes[:, None] / PASS_MOST)[..., None]]
            if self.role_info:
                parts += [torch.eye(self.per_team, device=self.device).repeat(p // self.per_team, 1).expand(n, p, self.per_team)]
            for steps in self.past:                                                  # as they were then, from where the player is now
                ball_was, was = self._track[0][steps][:, None].expand(n, p, 6), self._track[1][steps]
                parts += [turned(ball_was[..., :2] - pos[..., :2]), ball_was[..., 2:3], turned(ball_was[..., 3:5]), ball_was[..., 5:]]
                for shift in slots:
                    one = was[row, shift].expand(n, p, 6)
                    rel = one[..., 4] - heading
                    parts += [turned(one[..., :2] - pos[..., :2]), turned(one[..., 2:4]), rel.cos()[..., None], rel.sin()[..., None], one[..., 5:]]
        return torch.cat(parts, dim=-1)

    def remember(self):
        """Notes the ball and the players as they are now for `past`: once an env step, before `observe`. Players or a ball
        placed anew since the last call have no past: they are taken to have been there always."""
        if self.past:
            pos = self.root_position()
            now = (torch.cat([self.ball_position(), self.ball_velocity()], dim=-1),
                   torch.cat([pos[..., :2], self.root_velocity()[..., :2], self._headings()[..., None], (pos[..., 2:] < DOWN_HEIGHT).float()], dim=-1))
            for k, (seen, anew) in enumerate(zip(now, (self._fresh | self._fresh_ball, self._fresh))):
                track = torch.cat([seen[None], self._track[k][:-1]])
                self._track[k] = torch.where(anew.reshape(1, -1, *[1] * (seen.dim() - 1)), seen[None], track)
        self._fresh[:], self._fresh_ball[:] = False, False

    def _others(self):
        """For each slot of "another player", the index every player reads: team mates first, then opponents
        in their own order."""
        t, p = self.per_team, self.num_players
        me = torch.arange(p, device=self.device)
        team, place = me // t, me % t
        slots = [team * t + (place + k) % t for k in range(1, t)]
        slots += [((team + 1) % 2) * t + k for k in range(t)]
        return slots

    def _near_first(self, pos, ball):
        """The same slots by what the players are (`near_first`), (N, P) each: the field mates, the one nearer the ball
        before the other, then the own goalkeeper; the opponents' goalkeeper, then their field players, the nearer first."""
        t, p = self.per_team, self.num_players
        me = torch.arange(p, device=self.device)
        keeper, theirs = (me % t == 0).float(), (me[:, None] // t != me // t).float()
        far = (ball[..., :2] - pos[..., :2]).norm(dim=-1)[:, None]                   # of the one looked at; the pitch is far below 1e3 m
        rank = far + theirs * (1e4 - 1e3 * keeper) + (1.0 - theirs) * 1e3 * keeper + 1e6 * torch.eye(p, device=self.device)
        return rank.argsort(dim=-1)[..., :p - 1].unbind(dim=-1)

    def amp_frames(self):
        """(N, P, 86) what the discriminator sees of every player now."""
        return mo.amp_frame(self.root_position(), self.root_quat(), self.root_velocity(), self.root_angular_velocity(),
                            self.joint_position(), self.joint_velocity(), self._sim.xpos[:, self._key])

    def privileged(self):
        return torch.cat([quat_apply_inverse(self.root_quat(), self.root_velocity()), self.root_position()[..., 2:3]], dim=-1)

    def actions(self):
        return torch.stack([self.env.action_manager.get_term(name).raw_action for name in self.names], dim=1)

    # --- writing -----------------------------------------------------------------------------------------------

    def set_player(self, player, env_ids, pos, quat, joint_pos, velocity, joint_vel):
        """Put `player` of the scenes `env_ids` (None: all) at `pos` (n, 3) with orientation `quat` (wxyz),
        root velocity `velocity` (n, 6: linear, angular; world) and the joint state."""
        entity = self.players[player]
        entity.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
        entity.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
        entity.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    def set_ball(self, env_ids, pos, velocity):
        ids = slice(None) if env_ids is None else env_ids
        n = len(pos)
        upright = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).expand(n, 4)
        self.ball.write_root_link_pose_to_sim(torch.cat([pos, upright], dim=-1), env_ids=env_ids)
        self.ball.write_root_link_velocity_to_sim(torch.cat([velocity, torch.zeros(n, 3, device=self.device)], dim=-1), env_ids=env_ids)
        self._ball_pos[ids], self._ball_vel[ids], self._ball_written[ids] = pos, velocity, True

    def refresh(self):
        """Bring the positions the simulation derives up to date after states were written by hand."""
        self.env.sim.forward()
        self._ball_written[:] = False

    def _uniform(self, *shape, low=-1.0, high=1.0):
        return low + (high - low) * torch.rand(*shape, generator=self.rng, device=self.device)

    def _free_spot(self, taken, clearance, half, end=None, off=None):
        """(n, 2) a place at least `clearance` from every one of `taken` (n, k, 2): twenty draws, then the last stands.
        `off`: (places (n, 2), distance (n,)) to keep from one more.
        `end` (n,): 1 or -1 for a place in that half of the pitch, 0 for one anywhere."""
        n = taken.shape[0]
        reach = torch.tensor(half, device=self.device)

        def draw():
            xy = self._uniform(n, 2) * reach
            return xy if end is None else torch.stack([torch.where(end == 0, xy[:, 0], end * xy[:, 0].abs()), xy[:, 1]], dim=-1)

        xy = draw()
        for _ in range(20):
            near = ((xy[:, None] - taken).norm(dim=-1) < clearance).any(dim=1) if taken.shape[1] else torch.zeros(n, dtype=torch.bool, device=self.device)
            if off is not None:
                near = near | ((xy - off[0]).norm(dim=-1) < off[1])
            if not near.any():
                break
            xy = torch.where(near[:, None], draw(), xy)
        return xy

    def spawn(self, env_ids, stay_down=None):
        """Place every player and the ball of the scenes `env_ids` (mjlab's reset event). `stay_down` (n, P): these lie
        on the floor and the rest are on their feet, in place of the shares `lying` and `get_up`."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        n = len(ids)
        if n == 0:
            return
        if self.team_size == 0:
            self.side[ids, 0] = torch.where(self._uniform(n) < 0, -1.0, 1.0)
        lying = self._spawn_share.get('lying', 0.0) if self.bank is not None else 0.0
        get_up = self._spawn_share.get('get_up', 0.0)
        taken = torch.zeros(n, 0, 2, device=self.device)
        ball_xy = self._free_spot(taken, 0.0, self.spawn_half) if self.ball_ahead > 0 else None
        own_half = self._uniform(n, low=0.0, high=1.0) < self.own_half if self.own_half > 0 else None
        shot = self._shots(self.side[ids, 0]) if self.keeper > 0 else None
        pair = self._passing_places(n, self.side[ids]) if self.passer > 0 else None
        duel = self._duel_places(n, self.side[ids]) if self.duel > 0 else None
        keep_off = None if duel is None else (duel['ball'], DUEL_CLEAR * duel['on'])
        self.idle[ids] = False
        if self.defenders is not None and self.bank is not None:
            playing = self.defenders[torch.randint(len(self.defenders), (n,), generator=self.rng, device=self.device)]
            self.idle[ids] = torch.arange(self.num_players, device=self.device) - self.team_size >= playing[:, None]
            self.idle[ids, :self.team_size] = False
        for p in range(self.num_players):
            kind = self._uniform(n, low=0.0, high=1.0)
            from_bank, from_get_up = kind < lying, (kind >= lying) & (kind < lying + get_up)
            if stay_down is not None:
                from_bank, from_get_up = stay_down[:, p], torch.zeros_like(from_get_up)
            off = self.idle[ids, p]
            to_pass = None if pair is None or p >= self.team_size else pair['on'] & ~from_bank & ~off
            from_bank, from_get_up = from_bank | off, from_get_up & ~off
            frame = torch.where(from_get_up, self.motion.sample_states(n, self.rng, 'get_up', self.spawn_history),
                                self.motion.sample_states(n, self.rng, 'locomotion', self.spawn_history))
            m = self.motion
            height, quat, joints = m.root_pos[frame, 2], m.root_quat[frame], m.joint_pos[frame]
            lin, ang, joints_vel = m.lin_vel[frame], m.ang_vel[frame], m.joint_vel[frame]
            if self.bank is not None and from_bank.any():
                pick = torch.randint(len(self.bank['height']), (n,), generator=self.rng, device=self.device)
                lies = {key: value[pick] for key, value in self.bank.items()}
                if self.fallen is not None:
                    kept = torch.randint(len(self.fallen['height']), (n,), generator=self.rng, device=self.device)
                    of_file = self._uniform(n, low=0.0, high=1.0) < self.fallen_share
                    lies = {key: torch.where(of_file.reshape(-1, *[1] * (value.dim() - 1)), self.fallen[key][kept], value) for key, value in lies.items()}
                height = torch.where(from_bank, lies['height'], height)
                quat = torch.where(from_bank[:, None], lies['quat'], quat)
                joints = torch.where(from_bank[:, None], lies['joint_pos'], joints)
                still = from_bank[:, None]
                lin, ang, joints_vel = lin.masked_fill(still, 0.0), ang.masked_fill(still, 0.0), joints_vel.masked_fill(still, 0.0)
            yaw = self._uniform(n, low=-math.pi, high=math.pi)
            xy = self._free_spot(taken, PLAYER_CLEARANCE, self.spawn_half, None if own_half is None else own_half * -self.side[ids, p], keep_off)
            if ball_xy is not None:                 # a walking start heads for the ball: carrying the stride on is what pays
                gap = ball_xy - xy
                ahead = ((self._uniform(n, low=0.0, high=1.0) < self.ball_ahead) & ~from_bank & ~from_get_up
                         & (gap.norm(dim=-1) >= BALL_CLEARANCE))
                spread = self._uniform(n, low=-AHEAD_SPREAD, high=AHEAD_SPREAD)
                yaw = torch.where(ahead, torch.atan2(gap[:, 1], gap[:, 0]) + spread, yaw)
            if to_pass is not None:
                line = pair['ball'] - pair['players'][:, p]
                xy = torch.where(pair['on'][:, None], pair['players'][:, p], xy)
                yaw = torch.where(to_pass, torch.atan2(line[:, 1], line[:, 0]) + self._uniform(n, low=-AHEAD_SPREAD, high=AHEAD_SPREAD), yaw)
            if duel is not None:
                fights = duel['on'] & (duel['who'][:, p // self.team_size] == p)
                line = duel['ball'] - duel['players'][:, p // self.team_size]
                xy = torch.where(fights[:, None], duel['players'][:, p // self.team_size], xy)
                yaw = torch.where(fights, torch.atan2(line[:, 1], line[:, 0]) + self._uniform(n, low=-AHEAD_SPREAD, high=AHEAD_SPREAD), yaw)
            if p in self.goalie:
                in_goal = torch.stack([-self.side[ids, p] * (self.pitch[0] / 2 - self._uniform(n, low=0.4, high=1.2)), self._uniform(n, low=-0.8, high=0.8)], dim=-1)
                xy = torch.where(off[:, None], xy, in_goal)
                yaw = torch.where(self.side[ids, p] < 0, math.pi, 0.0) + self._uniform(n, low=-AHEAD_SPREAD, high=AHEAD_SPREAD)
            if shot is not None:
                keeps = (self._uniform(n, low=0.0, high=1.0) < self.keeper) & ~from_bank
                line = shot['ball'] - shot['player']
                xy = torch.where(keeps[:, None], shot['player'], xy)
                yaw = torch.where(keeps, torch.atan2(line[:, 1], line[:, 0]) + self._uniform(n, low=-AHEAD_SPREAD, high=AHEAD_SPREAD), yaw)
            beside = torch.tensor([2.5 * (p - self.team_size) - self.pitch[0] / 4, self.pitch[1] / 2 + 1.3], device=self.device)      # outside the touch line
            xy = torch.where(off[:, None], beside, xy)
            turn = yaw_quat(yaw - mo.heading_of(quat))
            rot = quat_to_mat(turn)
            taken = torch.cat([taken, xy[:, None]], dim=1)
            velocity = torch.cat([(rot @ lin.unsqueeze(-1)).squeeze(-1), (rot @ ang.unsqueeze(-1)).squeeze(-1)], dim=-1)
            self.set_player(p, ids, torch.cat([xy, height[:, None]], dim=-1), quat_mul(turn, quat), joints, velocity, joints_vel)
            self.heading[ids, p] = yaw
            self.spawn_index[ids, p] = torch.where(from_bank, torch.full_like(frame, -1), frame)
        self.prev_action[ids] = 0.0
        self._pause[ids] = 0
        self._anew[ids] = False
        self._fresh[ids] = True
        self._place_ball(ids, taken, ball_xy)
        if pair is not None and pair['on'].any():
            on = pair['on']
            self._roll_ball(ids[on], pair['ball'][on], torch.zeros(int(on.sum()), 3, device=self.device))
        if duel is not None and duel['on'].any():
            on = duel['on']
            self._roll_ball(ids[on], duel['ball'][on], torch.zeros(int(on.sum()), 3, device=self.device))
        if shot is not None and keeps.any():
            self._roll_ball(ids[keeps], shot['ball'][keeps], shot['velocity'][keeps])

    def _open_ball(self, n, side):
        """A resting ball (n, 2) GOALIE_CLEAR or more from every guarded goal, and those goals (n, G, 2)."""
        room = torch.tensor(self.spawn_half, device=self.device) - 1.0
        ball = self._uniform(n, 2) * room
        goals = torch.stack([-side[:, list(self.goalie)] * self.pitch[0] / 2, torch.zeros(n, len(self.goalie), device=self.device)], dim=-1)
        for _ in range(30 if self.goalie else 0):
            bad = ((ball[:, None] - goals).norm(dim=-1) < GOALIE_CLEAR).any(dim=1)
            if not bad.any():
                break
            ball = torch.where(bad[:, None], self._uniform(n, 2) * room, ball)
        return ball, goals

    def _passing_places(self, n, side):
        """Places for `passer` starts: `on` (n,) which scenes, `ball` (n, 2), `players` (n, team, 2): one of the team, any but a
        goalkeeper, up to 2 m from the ball, the rest PASS_MATE from it, all inside the lines, PLAYER_CLEARANCE apart and clear
        of the goalkeepers' places."""
        half = torch.tensor(self.spawn_half, device=self.device)
        ball, goals = self._open_ball(n, side)
        players = torch.zeros(n, self.team_size, 2, device=self.device)
        field = torch.tensor([p for p in range(self.team_size) if p not in self.goalie], device=self.device)
        first = field[torch.randint(len(field), (n,), generator=self.rng, device=self.device)]
        for p in range(self.team_size):
            low, high = torch.where(first == p, BALL_CLEARANCE, PASS_MATE[0]), torch.where(first == p, 2.0, PASS_MATE[1])
            good = torch.zeros(n, dtype=torch.bool, device=self.device)
            for _ in range(60):
                angle, far = self._uniform(n, low=-math.pi, high=math.pi), low + (high - low) * self._uniform(n, low=0.0, high=1.0)
                xy = ball + far[:, None] * torch.stack([angle.cos(), angle.sin()], dim=-1)
                players[:, p] = torch.where(good[:, None], players[:, p], xy)
                good = good | ((xy.abs() <= half).all(dim=1) & ((xy[:, None] - players[:, :p]).norm(dim=-1) >= PLAYER_CLEARANCE).all(dim=1)
                               & ((xy[:, None] - goals).norm(dim=-1) >= PLAYER_CLEARANCE + 1.5).all(dim=1))
                if good.all():
                    break
            players[:, p] = torch.maximum(torch.minimum(players[:, p], half), -half)
        return {'on': self._uniform(n, low=0.0, high=1.0) < self.passer, 'ball': ball, 'players': players}

    def _duel_places(self, n, side):
        """Places for `duel` starts: `on` (n,) which scenes, `ball` (n, 2), `who` (n, 2) the player of each team at it, any
        but a goalkeeper, and `players` (n, 2, 2) their places DUEL_REACH from it, at least 60 degrees apart around it."""
        ball, _ = self._open_ball(n, side)
        team = self.team_size
        field = [[p for p in range(first, first + team) if p not in self.goalie] or [first] for first in (0, team)]
        who = torch.stack([torch.tensor(them, device=self.device)[torch.randint(len(them), (n,), generator=self.rng, device=self.device)] for them in field], dim=1)
        angle = self._uniform(n, low=-math.pi, high=math.pi)
        angle = torch.stack([angle, angle + self._uniform(n, low=math.pi / 3, high=5 * math.pi / 3)], dim=1)
        far = self._uniform(n, 2, low=DUEL_REACH[0], high=DUEL_REACH[1])
        players = ball[:, None] + far[..., None] * torch.stack([angle.cos(), angle.sin()], dim=-1)
        return {'on': self._uniform(n, low=0.0, high=1.0) < self.duel, 'ball': ball, 'who': who, 'players': players}

    def _shots(self, side):
        """A shot for every one of `side` (n,), which way its player attacks: `ball` (n, 2) SHOT_RANGE from the goal it
        defends, `velocity` (n, 3) towards a point inside that goal, along the floor or (`lofted`) through the air, `player` (n, 2) a place up to 1.2 m in front of it."""
        n, line, wide = len(side), -self.pitch[0] / 2, GOAL[0] / 2 - 2 * BALL_RADIUS
        angle, far = self._uniform(n, low=-0.9, high=0.9), self._uniform(n, low=SHOT_RANGE[0], high=SHOT_RANGE[1])
        ball = torch.stack([line + far * angle.cos(), far * angle.sin()], dim=-1)
        ball = torch.stack([ball[:, 0].clamp(-self.spawn_half[0], self.spawn_half[0]), ball[:, 1].clamp(-self.spawn_half[1], self.spawn_half[1])], dim=-1)
        way = torch.stack([torch.full_like(far, line), self._uniform(n, low=-wide, high=wide)], dim=-1) - ball
        length = way.norm(dim=-1, keepdim=True)
        along = self._uniform(n, 1, low=SHOT_SPEED[0], high=SHOT_SPEED[1]) * way / length
        time = torch.maximum(self._uniform(n, 1, low=LOFT_TIME[0], high=LOFT_TIME[1]), length / LOFT_SPEED)
        climb = (self._uniform(n, 1, low=LOFT_HEIGHT[0], high=LOFT_HEIGHT[1]) - BALL_RADIUS) / time + 0.5 * 9.81 * time
        flies = self._uniform(n, 1, low=0.0, high=1.0) < self.lofted
        velocity = torch.cat([torch.where(flies, way / time, along), flies * climb], dim=-1)
        player = torch.stack([line + self._uniform(n, low=0.4, high=1.2), self._uniform(n, low=-0.8, high=0.8)], dim=-1)
        turned = side[:, None]
        return {'ball': ball * turned, 'player': player * turned, 'velocity': torch.cat([velocity[:, :2] * turned, velocity[:, 2:]], dim=-1)}

    def _roll_ball(self, ids, xy, velocity):
        """The ball on the floor at `xy` (n, 2), leaving at `velocity` (n, 3)."""
        on_floor = torch.full((len(ids), 1), BALL_RADIUS, device=self.device)
        self.set_ball(ids, torch.cat([xy, on_floor], dim=-1), velocity)

    def respawn(self):
        """Places the scenes anew that scored in the last step (`after_goal`). An event of the env step (`env_cfg`), after
        its physics and before the one pass that brings the derived positions up to date, so it costs none of its own."""
        self._respawned = self._anew.clone()
        ids = self._anew.nonzero().squeeze(-1)
        if not ids.numel():
            return
        env, down = self.env, self.down()[ids]
        env.sim.reset(ids)
        env.scene.reset(ids)
        self.spawn(ids, stay_down=down)
        self.off_feet_steps[ids] = 0
        env.observation_manager.reset(ids)
        env.action_manager.reset(ids)
        env.scene.write_data_to_sim()

    def _place_ball(self, ids, players_xy, wish=None):
        """A ball at least BALL_CLEARANCE from every player: at `wish` (n, 2) where that is free. At rest, but for the share
        `rolling`."""
        xy = self._free_spot(players_xy, BALL_CLEARANCE, self.spawn_half)
        if self.goalie:                          # not at once in front of a guarded goal
            goals = torch.stack([-self.side[ids][:, list(self.goalie)] * self.pitch[0] / 2, torch.zeros(len(ids), len(self.goalie), device=self.device)], dim=-1)
            fine = lambda at: ((at[:, None] - goals).norm(dim=-1) >= GOALIE_CLEAR).all(dim=1) & ((at[:, None] - players_xy).norm(dim=-1) >= BALL_CLEARANCE).all(dim=1)
            for _ in range(30):
                bad = ~fine(xy)
                if not bad.any():
                    break
                xy = torch.where(bad[:, None], self._uniform(len(ids), 2) * torch.tensor(self.spawn_half, device=self.device), xy)
        if wish is not None:
            free = ((wish[:, None] - players_xy).norm(dim=-1) >= BALL_CLEARANCE).all(dim=1)
            xy = torch.where(free[:, None], wish, xy)
        n = len(ids)
        self.last_touch[ids], self.passes[ids] = -1, 0
        self._fresh_ball[ids] = True
        velocity = torch.zeros(n, 3, device=self.device)
        if self.rolling > 0:
            player = players_xy[torch.arange(n, device=self.device), torch.randint(players_xy.shape[1], (n,), generator=self.rng, device=self.device)]
            angle = self._uniform(n, low=-math.pi, high=math.pi)
            way = torch.where(self._uniform(n, 1) < 0, torch.nn.functional.normalize(player - xy, dim=-1), torch.stack([angle.cos(), angle.sin()], dim=-1))
            rolls = self._uniform(n, 1, low=0.0, high=1.0) < self.rolling
            velocity[:, :2] = rolls * self._uniform(n, 1, low=ROLL_SPEED[0], high=ROLL_SPEED[1]) * way
        self._roll_ball(ids, xy, velocity)

    def _fallen_bank(self, size):
        """States of players lying on the floor: poses of the clips dropped from every orientation while the
        motors hold a random target each, and left for `BANK_SECONDS`. So they lie on fronts, backs and sides with
        their limbs anywhere. Height, orientation with the heading taken out, joint angles."""
        env, n, steps = self.env, self.num_envs, int(round(BANK_SECONDS / self.env.step_dt))
        rounds = min(8, max(1, math.ceil(size / (n * self.num_players))))
        kept = {'height': [], 'quat': [], 'joint_pos': []}
        for _ in range(rounds):
            env.reset()
            for entity in self.players:
                quat = torch.randn(n, 4, generator=self.rng, device=self.device)
                pose = torch.cat([entity.data.root_link_pos_w[:, :2], torch.full((n, 1), 0.9, device=self.device),
                                  quat / quat.norm(dim=-1, keepdim=True)], dim=-1)
                frame = torch.randint(len(self.motion.joint_pos), (n,), generator=self.rng, device=self.device)
                entity.write_root_link_pose_to_sim(pose)
                entity.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=self.device))
                entity.write_joint_state_to_sim(self.motion.joint_pos[frame], torch.zeros(n, mo.JOINTS, device=self.device))
            held = self._uniform(n, self.num_players * mo.JOINTS, low=-0.4, high=0.4)
            for _ in range(steps):
                env.episode_length_buf[:] = 0           # no match ends while the players drop
                env.step(held)
            self._ball_written[:] = False
            for entity in self.players:
                d = entity.data
                lies = ((d.root_link_pos_w[:, 2] < DOWN_HEIGHT) & (d.root_link_lin_vel_w.norm(dim=-1) < 0.5)
                        & (d.joint_vel.abs().amax(dim=-1) < 2.0) & torch.isfinite(d.joint_pos).all(dim=-1))
                quat = d.root_link_quat_w[lies]
                kept['height'].append(d.root_link_pos_w[lies, 2].clone())
                kept['quat'].append(quat_mul(yaw_quat(-mo.heading_of(quat)), quat))
                kept['joint_pos'].append(d.joint_pos[lies].clone())
        bank = {key: torch.cat(parts)[:size] for key, parts in kept.items()}
        if len(bank['height']) == 0:
            raise RuntimeError('no player came to lie on the floor while the bank of fallen states was gathered')
        return bank

    def assist(self, strength):
        """An upward pull on the torso of every player that is down, `strength` times its weight (0 ends it)."""
        if strength <= 0 and not self._assisting:
            return
        down = self.down()
        for p, entity in enumerate(self.players):
            force = torch.zeros(self.num_envs, 1, 3, device=self.device)
            force[:, 0, 2] = down[:, p] * max(strength, 0.0) * self.weight
            entity.write_external_wrench_to_sim(force, torch.zeros_like(force), body_ids=[self.torso_body])
        self._assisting = strength > 0

    # --- stepping ----------------------------------------------------------------------------------------------

    def step(self, actions):
        """`actions` (N, P * 29), the players in order. Returns mjlab's observation groups (one per player) and
        `after_step`'s dict."""
        obs, _, terminated, time_outs, _ = self.env.step(actions)
        self._ball_written[:] = False
        out = self.after_step(restarted=terminated | time_outs, broken=terminated)
        out['respawned'] = self._respawned & ~out['restarted']
        return obs, out

    def after_step(self, restarted=None, broken=None):
        """What the step did to the game: `reward` (N, P), its `terms` (each (N, P)), `goals` (N, 2: by the
        home side, by the away side), `down` (N, P), `restarted`, `broken` and `ball_out` (N,). A goal is a ball
        past the goal line between the goal's sides and under its bar. Scenes that scored get a new ball (`goal_pause`
        seconds later); so do scenes whose ball left the field (over the field box), without reward. A scene that
        started anew this step pays nothing: its state is already the new one."""
        n, p, w = self.num_envs, self.num_players, self.reward_w
        none = torch.zeros(n, dtype=torch.bool, device=self.device)
        restarted, broken = none if restarted is None else restarted, none if broken is None else broken
        live = (~restarted)[:, None].float()
        pos, vel, ball, ball_vel = self.root_position(), self.root_velocity(), self.ball_position(), self.ball_velocity()
        in_field = (ball[:, 0].abs() < self.pitch[0] / 2 + BALL_OUT) & (ball[:, 1].abs() < self.pitch[1] / 2 + BALL_OUT)
        in_a_goal = (ball[:, 0].abs() < self.pitch[0] / 2 + GOAL_DEPTH + BALL_OUT) & (ball[:, 1].abs() < GOAL[0] / 2) & (ball[:, 2] < GOAL[1])
        on_pitch = (in_field | in_a_goal) & (ball[:, 2] > -0.5)                 # false for a ball that is not finite
        ball_out = ~on_pitch & ~restarted                                       # it got over the field box
        in_mouth = on_pitch & (ball[:, 1].abs() < GOAL[0] / 2) & (ball[:, 2] < GOAL[1]) & ~restarted
        in_pos, in_neg = in_mouth & (ball[:, 0] > self.pitch[0] / 2), in_mouth & (ball[:, 0] < -self.pitch[0] / 2)
        waiting = (self._pause > 0) & ~restarted                                # its goal is counted; the ball lies in the net
        in_pos, in_neg, ball_out = in_pos & ~waiting, in_neg & ~waiting, ball_out & ~waiting
        scored = torch.where(self.side > 0, in_pos[:, None], in_neg[:, None])                         # (N, P)
        conceded = torch.where(self.side > 0, in_neg[:, None], in_pos[:, None])
        target = torch.stack([self.side * self.pitch[0] / 2, torch.zeros_like(self.side)], dim=-1) - ball[:, None, :2]
        towards_goal = (ball_vel[:, None, :2] * target / target.norm(dim=-1, keepdim=True).clamp_min(1e-6)).sum(dim=-1)
        towards_goal = towards_goal.clamp(0.0, BALL_SPEED_CAP)
        home = torch.stack([-self.side * self.pitch[0] / 2, torch.zeros_like(self.side)], dim=-1) - ball[:, None, :2]     # the goal it defends
        towards_home = (ball_vel[:, None, :2] * home / home.norm(dim=-1, keepdim=True).clamp_min(1e-6)).sum(dim=-1).clamp(0.0, BALL_SPEED_CAP)
        gap = ball[:, None, :2] - pos[..., :2]
        distance = gap.norm(dim=-1)
        chase = (vel[..., :2] * gap / distance[..., None].clamp_min(1e-6)).sum(dim=-1).clamp(-PLAYER_SPEED_CAP, PLAYER_SPEED_CAP)
        heading = self._headings()
        bearing_cos = (heading.cos() * gap[..., 0] + heading.sin() * gap[..., 1]) / distance.clamp_min(1e-6)
        if w['face_ball'] > 0:                      # backing or crabbing up to the ball earns less: a robot's cameras look forward
            chase = chase * (1.0 - w['face_ball'] * (1.0 - bearing_cos.clamp(0.0, 1.0)))     # both ways: see the test
        limits, joints = self._stack(lambda d: d.soft_joint_pos_limits), self.joint_position()
        past_limit = ((limits[..., 0] - joints).clamp_min(0.0) + (joints - limits[..., 1]).clamp_min(0.0)).sum(dim=-1).clamp_max(JOINT_LIMIT_CAP)
        t = self.per_team
        by_team = lambda x: x.reshape(n, p // t, t)                             # (N, P) -> (N, teams, players of a team)
        of_player = lambda x, who: by_team(x).gather(2, who).expand(n, p // t, t).reshape(n, p)     # a team's player `who`, for all of it
        mark = lambda who: torch.zeros(n, p // t, t, device=self.device).scatter_(2, who, 1.0).reshape(n, p)       # 1 at that player
        closest = by_team(distance).argmin(dim=-1, keepdim=True)
        team_chase, is_closest = of_player(chase, closest), mark(closest)
        farthest = by_team(distance).argmax(dim=-1, keepdim=True)
        is_farthest = mark(farthest)
        place = ball[:, None, :2] + 0.5 * home                                  # halfway from the ball to the goal it defends
        if w['cover_min'] > 0:                      # at least that far goal-side of the ball, at most in the goal
            to_goal = home.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            place = ball[:, None, :2] + home / to_goal * torch.minimum((0.5 * to_goal).clamp_min(w['cover_min']), to_goal)
        covering = (1.0 - (place - pos[..., :2]).norm(dim=-1) / COVER_RANGE).clamp(0.0, 1.0) * (1.0 if t > 1 else 0.0)
        reach, nearest = distance.min(dim=-1)
        touched, before = reach < TOUCH_RANGE, self.last_touch
        ours = touched & (before >= 0) & (torch.div(before, t, rounding_mode='floor') == torch.div(nearest, t, rounding_mode='floor'))
        passed = ours & (nearest != before) & ((ball[:, :2] - self._touch_xy).norm(dim=-1) >= PASS_LENGTH)
        passed = passed & (self._touch_far.gather(1, nearest[:, None])[:, 0] >= PASS_LENGTH)
        paid = (passed & (self.passes < PASS_MOST))[:, None] * (torch.div(nearest, t, rounding_mode='floor')[:, None] == torch.arange(p, device=self.device) // t)
        self.passes = torch.where(touched & ~ours, torch.zeros_like(self.passes), (self.passes + passed).clamp_max(PASS_MOST))
        self._touch_xy = torch.where(touched[:, None], ball[:, :2], self._touch_xy)
        self._touch_far = torch.where(touched[:, None], distance, self._touch_far)
        self.last_touch = torch.where(touched, nearest, before)
        built = self.passes[:, None] * (torch.div(self.last_touch, t, rounding_mode='floor')[:, None] == torch.arange(p, device=self.device) // t)
        had_ball = (self.last_touch[:, None] == torch.arange(p, device=self.device)).float()        # (N, P)
        own = float(w['per_player'])
        upright = ((pos[..., 2] - 0.25) / 0.5).clamp(0, 1)
        covering = covering * upright
        up = by_team(pos[..., 2] >= DOWN_HEIGHT)
        nearer = (by_team(distance)[..., None, :] < by_team(distance)[..., None]) & up[..., None, :]                 # (N, teams, player, mate)
        out = (torch.stack([pos[..., 0] + self.side * self.pitch[0] / 2, pos[..., 1]], dim=-1).norm(dim=-1) - GUARD).clamp(0.0, GUARD_CAP)
        out = out * (torch.arange(p, device=self.device) % t == 0)              # the goalkeepers' metres outside their area
        crowding = ((1.0 - distance / CROWD).clamp_min(0.0) * nearer.any(dim=-1).reshape(n, p))
        feet = (self._sim.xpos[:, self._key[:, :2], 2].amin(dim=-1) - JUMP_FOOT).clamp(0.0, JUMP_CAP)                 # (N, P) the lower one
        jump = feet * ((pos[..., 2] >= FEET_HEIGHT) & (ball[:, None, 2] > JUMP_BALL) & (distance < JUMP_RANGE))
        team_cover = of_player(covering, farthest)
        self.off_feet_steps = torch.where((pos[..., 2] < FEET_HEIGHT) & ~restarted[:, None], self.off_feet_steps + 1,
                                          torch.zeros_like(self.off_feet_steps))
        lying_about = (self.off_feet_steps > int(round(w['floor_grace'] / self.env.step_dt))).float()
        action = self.actions()
        rate = ((action - self.prev_action) ** 2).mean(dim=-1)
        self.prev_action = action.clone()
        scale = w['scale']
        terms = {'goal': scale * ((w['goal'] + w['pass_goal'] * built) * scored.float() - w['concede'] * conceded.float()),
                 'ball_to_goal': scale * (w['ball_to_goal'] * towards_goal * ((1.0 - own) + own * had_ball)
                                          - w['ball_to_own_goal'] * towards_home) * live,
                 'shot': scale * w['shot'] * (towards_goal - w['shot_speed']).clamp_min(0.0) * ((1.0 - own) + own * had_ball) * live,
                 'to_ball': scale * w['to_ball'] * ((1.0 - own) * team_chase + own * chase * (is_closest if w['all_chase'] <= 0 else 1.0)) * live,
                 'time': -scale * w['time'] * live.expand(n, p),
                 'upright': scale * w['upright'] * upright * live,
                 'face': scale * w['face'] * 0.5 * (1.0 + bearing_cos.clamp(-1.0, 1.0)) * upright * is_closest * live,
                 'cover': scale * w['cover'] * ((1.0 - own) * team_cover + own * covering * is_farthest) * live,
                 'pass': scale * w['pass'] * paid * live,
                 'crowd': -scale * w['crowd'] * crowding * live,
                 'guard': -scale * w['guard'] * out * live,
                 'jump': scale * w['jump'] * jump * live,
                 'floor': -scale * w['floor'] * lying_about * live,
                 'action_rate': -scale * w['action_rate'] * rate * live,
                 'joint_limit': -scale * w['joint_limit'] * past_limit * live}
        terms = {name: torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0) for name, value in terms.items()}
        goals = torch.stack([scored[:, 0], conceded[:, 0]], dim=-1)
        pause = int(round(self.goal_pause / self.env.step_dt))
        self._pause = torch.where(in_pos | in_neg, torch.full_like(self._pause, pause), (self._pause - 1).clamp_min(0)) * ~restarted
        again = ((waiting | in_pos | in_neg | ball_out) & (self._pause == 0)).nonzero().squeeze(-1)
        if self.after_goal:                      # a ball that left the field is replaced alone; a goal places everybody
            self._anew[again] = ~ball_out[again]
            again = again[ball_out[again]]
        if again.numel():
            self._place_ball(again, pos[again, :, :2])
        return {'reward': sum(terms.values()), 'terms': terms, 'goals': goals, 'down': pos[..., 2] < DOWN_HEIGHT,
                'restarted': restarted, 'broken': broken, 'ball_out': ball_out}
