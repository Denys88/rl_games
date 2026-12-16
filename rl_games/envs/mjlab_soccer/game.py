"""The game of G1 soccer on top of mjlab's environment: spawning, what a player sees of the game, the reward
of every player, goals, and the frames the AMP discriminator sees.

mjlab's managers pay one reward a scene; here every player has its own. The x axis runs from the home goal
(-x) to the away goal (+x); a player's `side` is +1 if it attacks +x. Everything a player sees of the game is
in its own heading frame, with the pitch turned for players that attack -x, so one policy plays both sides.

Game observation of a player (`game_dim(P)` numbers):
  ball position (x, y in its frame; z above the floor) 3, ball velocity 3, its own goal 2, the opponents'
  goal 2, its place on the pitch (x and y over the half sizes, cos and sin of its heading) 4, and for every
  other player, team mates first: position 2, velocity 2, heading (cos, sin) 2, down 1.

Nobody is ever put back after a fall. A scene starts anew on its time-out or when its physics is not finite
(mjlab resets it inside `env.step`; the `spawn` event of `env_cfg` calls `SoccerGame.spawn`). After a goal
only the ball is placed anew.
"""

import math

import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

from rl_games.envs.dmc_soccer_motion import quat_mul, quat_to_mat, yaw_quat
from rl_games.envs.mjlab_soccer import motion as mo
from rl_games.envs.mjlab_soccer.env_cfg import soccer_env_cfg
from rl_games.envs.mjlab_soccer.scene import BALL_OUT, BALL_RADIUS, GOAL, GOAL_DEPTH, PITCH, player_names

STAND_HEIGHT = 0.76                 # the pelvis of a G1 standing with its knees bent (mjlab's default pose)
DOWN_HEIGHT = 0.45                  # a pelvis below this is a player that is down
TOUCH_RANGE = 0.6                   # a ball this close to a pelvis (on the floor plan) is at that player's feet
FEET_HEIGHT = 0.6                   # a pelvis at or above this is a player on its feet (the lowest of the locomotion clips)
UP_HEIGHT = 0.6                     # and above this one that stands
PLAYER_CLEARANCE = 2.0              # m between players when they are placed
BALL_CLEARANCE = 1.0                # m between a placed ball and every player
SPAWN_HALF = (PITCH[0] / 2 - 1.0, PITCH[1] / 2 - 1.0)       # players and the ball are placed inside this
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
                   'cover': 0.0}
COVER_RANGE = 3.0               # m: how far from its place the covering player is still paid (`cover`)
BALL_SPEED_CAP, PLAYER_SPEED_CAP = 15.0, 6.0        # m/s: no speed pays more than these (physics that blows up stays finite)
SPAWN_KINDS = ('lying', 'get_up')   # the rest start on a frame of a locomotion clip
BANK_SECONDS = 3.0


def game_dim(players):
    return 14 + 7 * (players - 1)


def build(num_envs, team_size, motion, device='cuda', reward=None, spawn=None, seed=0, **cfg_kwargs):
    """The mjlab environment and its game. `cfg_kwargs` go to `soccer_env_cfg`."""
    cfg = soccer_env_cfg(num_envs, team_size, **cfg_kwargs)
    cfg.seed = int(seed)
    env = ManagerBasedRlEnv(cfg, device=device)
    return env, SoccerGame(env, motion, team_size, reward, spawn, seed)


class SoccerGame:
    def __init__(self, env, motion, team_size, reward=None, spawn=None, seed=0, bank_size=1024):
        unknown = set(reward or {}) - set(REWARD_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown reward terms {sorted(unknown)}; known: {sorted(REWARD_DEFAULTS)}')
        self.env, self.motion, self.team_size = env, motion, team_size
        self.names = player_names(team_size)
        self.players = [env.scene[name] for name in self.names]
        self.ball = env.scene['ball']
        self.num_envs, self.num_players, self.device = env.num_envs, len(self.names), env.device
        self.per_team = max(team_size, 1)
        self.reward_w = {**REWARD_DEFAULTS, **(reward or {})}
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed) + 4241)
        n, p = self.num_envs, self.num_players
        body_names = list(self.players[0].body_names)
        self.key_bodies = [body_names.index(name) for name in mo.KEY_BODIES]
        self.torso_body = body_names.index('torso_link')
        model = env.sim.mj_model
        self.weight = 9.81 * float(sum(model.body_mass[i] for i in range(model.nbody) if model.body(i).name.startswith(self.names[0] + '/')))
        home = torch.tensor([1.0 if name.startswith('home') else -1.0 for name in self.names], device=self.device)
        self.side = home.expand(n, p).clone()
        self.heading = torch.zeros(n, p, device=self.device)
        self.spawn_index = torch.full((n, p), -1, dtype=torch.long, device=self.device)     # the clip frame a player started on
        self.prev_action = torch.zeros(n, p, mo.JOINTS, device=self.device)
        self.off_feet_steps = torch.zeros(n, p, dtype=torch.long, device=self.device)
        self.last_touch = torch.full((n,), -1, dtype=torch.long, device=self.device)       # the player that last had the ball
        self.spawn_history = 1                  # a clip start has this many frames of its piece behind it (the AMP window)
        self._ball_pos = torch.zeros(n, 3, device=self.device)
        self._ball_vel = torch.zeros(n, 3, device=self.device)
        self._ball_written = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._assisting = False
        self.bank = None
        self._spawn_share = {}
        self.spawn_share = spawn or {}
        env.soccer_game = self
        self.bank = self._fallen_bank(bank_size)

    # --- settings ----------------------------------------------------------------------------------------------

    @property
    def spawn_share(self):
        return self._spawn_share

    @spawn_share.setter
    def spawn_share(self, share):
        share = dict(share)
        ahead = float(share.pop('ball_ahead', 0.0))
        if not 0.0 <= ahead <= 1.0:
            raise ValueError(f'spawn: ball_ahead is a share from 0 to 1; got {ahead!r}')
        self.ball_ahead = ahead          # of the starts on a walking frame: the player faces the ball within AHEAD_SPREAD
        if set(share) - set(SPAWN_KINDS) or any(not 0.0 <= v <= 1.0 for v in share.values()) or sum(share.values()) > 1.0 + 1e-9:
            raise ValueError(f'spawn: shares of {SPAWN_KINDS} that sum to at most 1; got {share!r}')
        self._spawn_share = share

    # --- reading -----------------------------------------------------------------------------------------------

    def _stack(self, read):
        return torch.stack([read(player.data) for player in self.players], dim=1)

    def root_position(self):
        return self._stack(lambda d: d.root_link_pos_w)                              # (N, P, 3)

    def root_velocity(self):
        return self._stack(lambda d: d.root_link_lin_vel_w)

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
        vector = mo.heading_vector(quat_to_mat(self._stack(lambda d: d.root_link_quat_w)))
        clear = (vector ** 2).sum(dim=-1) > 0.01
        self.heading = torch.where(clear, torch.atan2(vector[..., 1], vector[..., 0]), self.heading)
        return self.heading

    def observe(self):
        """(N, P, game_dim(P)); see the module docstring."""
        n, p = self.num_envs, self.num_players
        pos, vel, heading = self.root_position(), self.root_velocity(), self._headings()
        c, s = heading.cos(), heading.sin()

        def turned(v):                                                               # world xy -> the player's frame
            return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], dim=-1)

        ball, ball_vel = self.ball_position()[:, None], self.ball_velocity()[:, None].expand(n, p, 3)
        goal = torch.stack([self.side * PITCH[0] / 2, torch.zeros_like(self.side)], dim=-1)          # the one it attacks
        half = torch.tensor([PITCH[0] / 2, PITCH[1] / 2], device=self.device)
        own = heading + (self.side < 0) * math.pi                                    # the pitch turned for the -x side
        parts = [turned(ball[..., :2] - pos[..., :2]), ball[..., 2:].expand(n, p, 1), turned(ball_vel[..., :2]), ball_vel[..., 2:],
                 turned(-goal - pos[..., :2]), turned(goal - pos[..., :2]),
                 self.side[..., None] * pos[..., :2] / half, own.cos()[..., None], own.sin()[..., None]]
        if p > 1:
            down = (pos[..., 2] < DOWN_HEIGHT).float()
            for shift in self._others():                                             # (P,) who each player looks at
                rel = heading[:, shift] - heading
                parts += [turned(pos[:, shift, :2] - pos[..., :2]), turned(vel[:, shift, :2]), rel.cos()[..., None], rel.sin()[..., None],
                          down[:, shift, None]]
        return torch.cat(parts, dim=-1)

    def _others(self):
        """For each slot of "another player", the index every player reads: team mates first, then opponents
        in their own order."""
        t, p = self.per_team, self.num_players
        me = torch.arange(p, device=self.device)
        team, place = me // t, me % t
        slots = [team * t + (place + k) % t for k in range(1, t)]
        slots += [((team + 1) % 2) * t + k for k in range(t)]
        return slots

    def amp_frames(self):
        """(N, P, 86) what the discriminator sees of every player now."""
        return self._stack(lambda d: mo.amp_frame(d.root_link_pos_w, d.root_link_quat_w, d.root_link_lin_vel_w, d.root_link_ang_vel_w,
                                                  d.joint_pos, d.joint_vel, d.body_link_pos_w[:, self.key_bodies]))

    def privileged(self):
        return self._stack(lambda d: torch.cat([d.root_link_lin_vel_b, d.root_link_pos_w[:, 2:3]], dim=-1))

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

    def _free_spot(self, taken, clearance, half):
        """(n, 2) a place at least `clearance` from every one of `taken` (n, k, 2): twenty draws, then the last stands."""
        n = taken.shape[0]
        reach = torch.tensor(half, device=self.device)
        xy = self._uniform(n, 2) * reach
        for _ in range(20):
            near = ((xy[:, None] - taken).norm(dim=-1) < clearance).any(dim=1) if taken.shape[1] else torch.zeros(n, dtype=torch.bool, device=self.device)
            if not near.any():
                break
            xy = torch.where(near[:, None], self._uniform(n, 2) * reach, xy)
        return xy

    def spawn(self, env_ids):
        """Place every player and the ball of the scenes `env_ids` (mjlab's reset event)."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        n = len(ids)
        if n == 0:
            return
        if self.team_size == 0:
            self.side[ids, 0] = torch.where(self._uniform(n) < 0, -1.0, 1.0)
        lying = self._spawn_share.get('lying', 0.0) if self.bank is not None else 0.0
        get_up = self._spawn_share.get('get_up', 0.0)
        taken = torch.zeros(n, 0, 2, device=self.device)
        ball_xy = self._free_spot(taken, 0.0, SPAWN_HALF) if self.ball_ahead > 0 else None
        for p in range(self.num_players):
            kind = self._uniform(n, low=0.0, high=1.0)
            from_bank, from_get_up = kind < lying, (kind >= lying) & (kind < lying + get_up)
            frame = torch.where(from_get_up, self.motion.sample_states(n, self.rng, 'get_up', self.spawn_history),
                                self.motion.sample_states(n, self.rng, 'locomotion', self.spawn_history))
            m = self.motion
            height, quat, joints = m.root_pos[frame, 2], m.root_quat[frame], m.joint_pos[frame]
            lin, ang, joints_vel = m.lin_vel[frame], m.ang_vel[frame], m.joint_vel[frame]
            if self.bank is not None and from_bank.any():
                pick = torch.randint(len(self.bank['height']), (n,), generator=self.rng, device=self.device)
                height = torch.where(from_bank, self.bank['height'][pick], height)
                quat = torch.where(from_bank[:, None], self.bank['quat'][pick], quat)
                joints = torch.where(from_bank[:, None], self.bank['joint_pos'][pick], joints)
                still = from_bank[:, None]
                lin, ang, joints_vel = lin.masked_fill(still, 0.0), ang.masked_fill(still, 0.0), joints_vel.masked_fill(still, 0.0)
            yaw = self._uniform(n, low=-math.pi, high=math.pi)
            xy = self._free_spot(taken, PLAYER_CLEARANCE, SPAWN_HALF)
            if ball_xy is not None:                 # a walking start heads for the ball: carrying the stride on is what pays
                gap = ball_xy - xy
                ahead = ((self._uniform(n, low=0.0, high=1.0) < self.ball_ahead) & ~from_bank & ~from_get_up
                         & (gap.norm(dim=-1) >= BALL_CLEARANCE))
                spread = self._uniform(n, low=-AHEAD_SPREAD, high=AHEAD_SPREAD)
                yaw = torch.where(ahead, torch.atan2(gap[:, 1], gap[:, 0]) + spread, yaw)
            turn = yaw_quat(yaw - mo.heading_of(quat))
            rot = quat_to_mat(turn)
            taken = torch.cat([taken, xy[:, None]], dim=1)
            velocity = torch.cat([(rot @ lin.unsqueeze(-1)).squeeze(-1), (rot @ ang.unsqueeze(-1)).squeeze(-1)], dim=-1)
            self.set_player(p, ids, torch.cat([xy, height[:, None]], dim=-1), quat_mul(turn, quat), joints, velocity, joints_vel)
            self.heading[ids, p] = yaw
            self.spawn_index[ids, p] = torch.where(from_bank, torch.full_like(frame, -1), frame)
        self.prev_action[ids] = 0.0
        self._place_ball(ids, taken, ball_xy)

    def _place_ball(self, ids, players_xy, wish=None):
        """A ball at rest at least BALL_CLEARANCE from every player: at `wish` (n, 2) where that is free."""
        xy = self._free_spot(players_xy, BALL_CLEARANCE, SPAWN_HALF)
        if wish is not None:
            free = ((wish[:, None] - players_xy).norm(dim=-1) >= BALL_CLEARANCE).all(dim=1)
            xy = torch.where(free[:, None], wish, xy)
        n = len(ids)
        self.last_touch[ids] = -1
        self.set_ball(ids, torch.cat([xy, torch.full((n, 1), BALL_RADIUS, device=self.device)], dim=-1), torch.zeros(n, 3, device=self.device))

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
        return obs, self.after_step(restarted=terminated | time_outs, broken=terminated)

    def after_step(self, restarted=None, broken=None):
        """What the step did to the game: `reward` (N, P), its `terms` (each (N, P)), `goals` (N, 2: by the
        home side, by the away side), `down` (N, P), `restarted`, `broken` and `ball_out` (N,). A goal is a ball
        past the goal line between the goal's sides and under its bar. Scenes that scored get a new ball; so do
        scenes whose ball left the field (over the field box), without reward. A scene that started anew this step pays
        nothing: its state is already the new one."""
        n, p, w = self.num_envs, self.num_players, self.reward_w
        none = torch.zeros(n, dtype=torch.bool, device=self.device)
        restarted, broken = none if restarted is None else restarted, none if broken is None else broken
        live = (~restarted)[:, None].float()
        pos, vel, ball, ball_vel = self.root_position(), self.root_velocity(), self.ball_position(), self.ball_velocity()
        in_field = (ball[:, 0].abs() < PITCH[0] / 2 + BALL_OUT) & (ball[:, 1].abs() < PITCH[1] / 2 + BALL_OUT)
        in_a_goal = (ball[:, 0].abs() < PITCH[0] / 2 + GOAL_DEPTH + BALL_OUT) & (ball[:, 1].abs() < GOAL[0] / 2) & (ball[:, 2] < GOAL[1])
        on_pitch = (in_field | in_a_goal) & (ball[:, 2] > -0.5)                 # false for a ball that is not finite
        ball_out = ~on_pitch & ~restarted                                       # it got over the field box
        in_mouth = on_pitch & (ball[:, 1].abs() < GOAL[0] / 2) & (ball[:, 2] < GOAL[1]) & ~restarted
        in_pos, in_neg = in_mouth & (ball[:, 0] > PITCH[0] / 2), in_mouth & (ball[:, 0] < -PITCH[0] / 2)
        scored = torch.where(self.side > 0, in_pos[:, None], in_neg[:, None])                         # (N, P)
        conceded = torch.where(self.side > 0, in_neg[:, None], in_pos[:, None])
        target = torch.stack([self.side * PITCH[0] / 2, torch.zeros_like(self.side)], dim=-1) - ball[:, None, :2]
        towards_goal = (ball_vel[:, None, :2] * target / target.norm(dim=-1, keepdim=True).clamp_min(1e-6)).sum(dim=-1)
        towards_goal = towards_goal.clamp(0.0, BALL_SPEED_CAP)
        home = torch.stack([-self.side * PITCH[0] / 2, torch.zeros_like(self.side)], dim=-1) - ball[:, None, :2]     # the goal it defends
        towards_home = (ball_vel[:, None, :2] * home / home.norm(dim=-1, keepdim=True).clamp_min(1e-6)).sum(dim=-1).clamp(0.0, BALL_SPEED_CAP)
        gap = ball[:, None, :2] - pos[..., :2]
        distance = gap.norm(dim=-1)
        chase = (vel[..., :2] * gap / distance[..., None].clamp_min(1e-6)).sum(dim=-1).clamp(-PLAYER_SPEED_CAP, PLAYER_SPEED_CAP)
        heading = self._headings()
        bearing_cos = (heading.cos() * gap[..., 0] + heading.sin() * gap[..., 1]) / distance.clamp_min(1e-6)
        if w['face_ball'] > 0:                      # backing or crabbing up to the ball earns less: a robot's cameras look forward
            chase = chase * (1.0 - w['face_ball'] * (1.0 - bearing_cos.clamp(0.0, 1.0)))     # both ways: see the test
        past_limit = self._stack(lambda d: ((d.soft_joint_pos_limits[..., 0] - d.joint_pos).clamp_min(0.0)
                                            + (d.joint_pos - d.soft_joint_pos_limits[..., 1]).clamp_min(0.0)).sum(dim=-1))
        t = self.per_team
        by_team = lambda x: x.reshape(n, p // t, t)                             # (N, P) -> (N, teams, players of a team)
        of_player = lambda x, who: by_team(x).gather(2, who).expand(n, p // t, t).reshape(n, p)     # a team's player `who`, for all of it
        mark = lambda who: torch.zeros(n, p // t, t, device=self.device).scatter_(2, who, 1.0).reshape(n, p)       # 1 at that player
        closest = by_team(distance).argmin(dim=-1, keepdim=True)
        team_chase, is_closest = of_player(chase, closest), mark(closest)
        farthest = by_team(distance).argmax(dim=-1, keepdim=True)
        is_farthest = mark(farthest)
        place = ball[:, None, :2] + 0.5 * home                                  # halfway from the ball to the goal it defends
        covering = (1.0 - (place - pos[..., :2]).norm(dim=-1) / COVER_RANGE).clamp(0.0, 1.0) * (1.0 if t > 1 else 0.0)
        reach, nearest = distance.min(dim=-1)
        self.last_touch = torch.where(reach < TOUCH_RANGE, nearest, self.last_touch)
        had_ball = (self.last_touch[:, None] == torch.arange(p, device=self.device)).float()        # (N, P)
        own = float(w['per_player'])
        upright = ((pos[..., 2] - 0.25) / 0.5).clamp(0, 1)
        covering = covering * upright
        team_cover = of_player(covering, farthest)
        self.off_feet_steps = torch.where((pos[..., 2] < FEET_HEIGHT) & ~restarted[:, None], self.off_feet_steps + 1,
                                          torch.zeros_like(self.off_feet_steps))
        lying_about = (self.off_feet_steps > int(round(w['floor_grace'] / self.env.step_dt))).float()
        action = self.actions()
        rate = ((action - self.prev_action) ** 2).mean(dim=-1)
        self.prev_action = action.clone()
        scale = w['scale']
        terms = {'goal': scale * (w['goal'] * scored.float() - w['concede'] * conceded.float()),
                 'ball_to_goal': scale * (w['ball_to_goal'] * towards_goal * ((1.0 - own) + own * had_ball)
                                          - w['ball_to_own_goal'] * towards_home) * live,
                 'to_ball': scale * w['to_ball'] * ((1.0 - own) * team_chase + own * chase * is_closest) * live,
                 'time': -scale * w['time'] * live.expand(n, p),
                 'upright': scale * w['upright'] * upright * live,
                 'face': scale * w['face'] * 0.5 * (1.0 + bearing_cos.clamp(-1.0, 1.0)) * upright * is_closest * live,
                 'cover': scale * w['cover'] * ((1.0 - own) * team_cover + own * covering * is_farthest) * live,
                 'floor': -scale * w['floor'] * lying_about * live,
                 'action_rate': -scale * w['action_rate'] * rate * live,
                 'joint_limit': -scale * w['joint_limit'] * past_limit * live}
        terms = {name: torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0) for name, value in terms.items()}
        goals = torch.stack([scored[:, 0], conceded[:, 0]], dim=-1)
        again = (in_pos | in_neg | ball_out).nonzero().squeeze(-1)
        if again.numel():
            self._place_ball(again, pos[again, :, :2])
        return {'reward': sum(terms.values()), 'terms': terms, 'goals': goals, 'down': pos[..., 2] < DOWN_HEIGHT,
                'restarted': restarted, 'broken': broken, 'ball_out': ball_out}
