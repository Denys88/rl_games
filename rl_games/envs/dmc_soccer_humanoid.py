"""The humanoid soccer sim as an rl_games vecenv for `amp_continuous`.

Every player is an independent actor of one shared policy, so `num_actors` is the number of players
(`2 * team_size` a match). A player's episode ends when it falls (terminal) or reaches its time limit (a
time-out); it is put back on a reference frame within the same step (`autoreset_mode: same_step`).

Getting up (off by default, see `HumanoidSoccerSim`): with `fall_init_prob` an episode starts on the ground,
and with `recovery_episode_prob` a player that fell is left where it lies for its next episode. Such a player
has no reference frames behind it: its window is its own state.

What the AMP agent needs:
  * `infos['disc_obs']`: the last `disc_obs_steps` discriminator frames of the player, oldest first, ending at
    the state the step produced, before any re-placement. A player just put back has the reference frames that
    lead to its spawn frame as its history.
  * `fetch_disc_obs_demo(n)`: the same windows cut from the reference clips.

Actions are offsets from a centre: the middle of every joint's range (`action_center: mid_range`, dm_control's
own convention) or the mean pose of the reference clips (`mean_pose`). The sum is clamped to [-1, 1].

The reward is the task's only (the agent adds the style reward): the player's speed towards the ball,
`speed_to_ball * clip(v / speed_cap, 0, 1)`, plus, for getting up, `head_height * clip((h - 0.1) / 1.0, 0, 1)`
with `h` the height of the head: nothing on the ground, the full weight for anyone on their feet.
"""

import numpy as np
import torch
from gym import spaces

from rl_games.common.ivecenv import IVecEnv
from rl_games.envs.dmc_soccer_humanoid_sim import ACTION_DIM, CONTROL_TIMESTEP, SPAWN_FRACTION, HumanoidSoccerSim, obs_layout
from rl_games.envs.dmc_soccer_motion import AMP_FRAME_DIM, MotionLibrary, heading_of_mat

SIM_KEYS = ('team_size', 'pitch_scale', 'pitch_grid', 'disable_walker_contacts', 'episode_seconds', 'fall_head_height',
            'fall_root_height', 'physics', 'noslip_iterations', 'threads', 'nconmax', 'njmax', 'cuda_graph',
            'ball_reach_radius', 'fall_init_prob', 'recovery_episode_prob', 'recovery_steps', 'fall_bank_size', 'recovery_assist',
            'self_contacts')
REWARD_DEFAULTS = {'speed_to_ball': 1.0, 'speed_cap': 4.0, 'head_height': 0.0, 'steering': 0.0}
# MimicKit's steering reward (task_steering_env.compute_steering_reward, amp_steering_humanoid_env.yaml)
STEER_VEL_SCALE, STEER_FOLLOW_W, STEER_FACE_W = 0.5, 0.7, 0.3
HEAD_LOW, HEAD_HIGH = 0.1, 1.1      # the head-height term pays nothing on the ground and in full at a runner's lowest
FAR = 3.0                           # the ball is "far" beyond this many metres: where running is measured
STANDING_HEAD = 1.0                 # a player that was down is back on its feet with its head above this many metres
# the command of the command-following body: who draws it and how (see the module docstring)
COMMAND_KINDS = ('held', 'ball', 'player', 'jitter')
HELD, BALL, PLAYER, JITTER = range(len(COMMAND_KINDS))
COMMAND_DEFAULTS = {'mix': {'held': 0.4, 'ball': 0.3, 'player': 0.15, 'jitter': 0.15}, 'hold_seconds': (1.0, 5.0),
                    'speed': (0.5, 4.0), 'stop_prob': 0.15, 'jitter_steps': 5, 'target_distance': 5.0, 'external': False,
                    # with this probability a player that draws 'ball' takes the whole match along: everyone at the ball
                    'ball_together': 0.0,
                    # a 'held' or 'jitter' command that heads out of the pitch from within this many metres of a line is
                    # drawn anew (None: never): the body cannot see the walls, whoever commands it can
                    'wall_margin': None}
BODY_KEYS = 8                       # the first keys of obs_layout are the player's own body: 193 numbers


def command_obs_layout():
    """The policy input of the command-following body: its own body and the command, nothing of the world. The
    command's target point is seen as the player's own ball sensors would see a ball at rest there: where it is,
    and how it moves and turns in the player's frame, which is the player's own motion seen from inside (a
    ball-chasing policy balances by it)."""
    return obs_layout(1)[:BODY_KEYS] + [('command_target', 3), ('command_target_velocity', 3), ('command_target_spin', 3),
                                        ('command_speed', 1)]


def _command_settings(command):
    if command is None or command is False:
        return None
    if command is True:
        command = {}
    if not isinstance(command, dict):
        raise ValueError(f'command: True or a mapping of its settings, got {command!r}')
    unknown = set(command) - set(COMMAND_DEFAULTS)
    if unknown:
        raise ValueError(f'unknown command settings {sorted(unknown)}; known: {sorted(COMMAND_DEFAULTS)}')
    settings = {**COMMAND_DEFAULTS, **command}
    mix = settings['mix']
    if not isinstance(mix, dict) or set(mix) - set(COMMAND_KINDS) or any(share < 0 for share in mix.values()) or sum(mix.values()) <= 0:
        raise ValueError(f'command mix: shares of {COMMAND_KINDS}, none negative, not all zero; got {mix!r}')
    for key in ('hold_seconds', 'speed'):
        low, high = settings[key]
        if not 0 <= low <= high:
            raise ValueError(f'command {key}: a range [low, high] with 0 <= low <= high, got {settings[key]!r}')
    if not 0.0 <= settings['stop_prob'] <= 1.0 or int(settings['jitter_steps']) < 1 or settings['target_distance'] <= 0:
        raise ValueError(f'command: stop_prob a probability, jitter_steps at least 1, target_distance above 0; got {settings!r}')
    if not 0.0 <= settings['ball_together'] <= 1.0 or (settings['wall_margin'] is not None and settings['wall_margin'] < 0):
        raise ValueError(f'command: ball_together a probability, wall_margin None or at least 0; got {settings!r}')
    return settings


STATS = ('agent_steps', 'falls', 'far_steps', 'far_speed', 'reward', 'balls_reached', 'ground_speed', 'resets_by_fall',
         'down_steps', 'get_ups', 'steering', 'speed_error', 'moving_steps')


class HumanoidSoccer(IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        kwargs = dict(kwargs)
        kwargs.pop('walker_type', None)
        self.window = int(kwargs.pop('disc_obs_steps', 10))
        reward = kwargs.pop('reward', None) or {}
        unknown = set(reward) - set(REWARD_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown reward settings {sorted(unknown)}; known: {sorted(REWARD_DEFAULTS)}')
        self.reward_config = {**REWARD_DEFAULTS, **reward}
        motion = kwargs.pop('motion', None)
        self.command = _command_settings(kwargs.pop('command', None))
        if self.reward_config['steering'] and self.command is None:
            raise ValueError('reward.steering needs command: it pays for following one')
        self.health_every = int(kwargs.pop('health_every', 2000))
        self.report = bool(kwargs.pop('report', False))
        demo_clips, demo_share = kwargs.pop('demo_clips', None), kwargs.pop('demo_share', None)
        demo_init_prob = float(kwargs.pop('demo_init_prob', 0.0))
        self.assist_start = float(kwargs.get('recovery_assist', 0.0))
        self.assist_steps = int(kwargs.pop('recovery_assist_steps', 0))      # env steps to take it away over; 0: it stays
        if self.assist_steps and not self.assist_start:
            raise ValueError('recovery_assist_steps needs recovery_assist: the share of the weight it starts from')
        # or taken away as the players cope: every `every` env steps, down by `step` if at least `upright` of
        # the player steps since the last decision were not down
        self.assist_adapt = kwargs.pop('recovery_assist_adapt', None)
        if self.assist_adapt is not None:
            adapt = self.assist_adapt
            if not self.assist_start:
                raise ValueError('recovery_assist_adapt needs recovery_assist: the share of the weight it starts from')
            if self.assist_steps:
                raise ValueError('recovery_assist_steps and recovery_assist_adapt: one of the two')
            if not isinstance(adapt, dict) or set(adapt) != {'upright', 'step', 'every'}:
                raise ValueError(f'recovery_assist_adapt: a mapping with upright, step, every, got {adapt!r}')
            if not 0.0 < adapt['upright'] < 1.0 or adapt['step'] <= 0 or int(adapt['every']) < 1:
                raise ValueError(f'recovery_assist_adapt: upright between 0 and 1, step above 0, every at least 1, got {adapt!r}')
        if demo_clips is None and demo_share is not None:
            raise ValueError('demo_share needs demo_clips: it is the share of the reference windows taken from them')
        if demo_clips is None and demo_init_prob > 0:
            raise ValueError('demo_init_prob needs demo_clips: it is the share of episodes that start on their frames')
        if demo_clips == 'get_up':
            from dm_control.locomotion.tasks.reference_pose import cmu_subsets
            demo_clips = list(cmu_subsets.GET_UP.ids)
        elif isinstance(demo_clips, str):
            raise ValueError(f"demo_clips: a list of clip names or 'get_up', got {demo_clips!r}")
        self.demo_share = 0.3 if demo_share is None else float(demo_share)
        if not 0.0 < self.demo_share < 1.0:
            raise ValueError(f'demo_share: above 0 and below 1, got {demo_share!r}')
        action_center = kwargs.pop('action_center', 'mid_range')
        if action_center not in ('mid_range', 'mean_pose'):
            raise ValueError(f"action_center: 'mid_range' or 'mean_pose', got {action_center!r}")
        center_motion = kwargs.pop('action_center_motion', None)       # the clips whose mean pose it is, if not the placing clips
        if center_motion is not None and action_center != 'mean_pose':
            raise ValueError('action_center_motion needs action_center: mean_pose')
        device, seed = kwargs.pop('device', 'cuda:0'), kwargs.pop('seed', 0)
        sim_kwargs = {key: kwargs.pop(key) for key in SIM_KEYS if key in kwargs}
        if kwargs:
            raise ValueError(f'unknown humanoid soccer settings {sorted(kwargs)}; known: {sorted(SIM_KEYS)} and '
                             f'device, seed, disc_obs_steps, reward, motion, health_every, report, action_center, '
                             f'demo_clips, demo_share, demo_init_prob, recovery_assist_steps, recovery_assist_adapt, command, action_center_motion')
        players = 2 * int(sim_kwargs.get('team_size', 1))
        if num_actors % players:
            raise ValueError(f'num_actors ({num_actors}) must be divisible by the players of a match ({players})')
        if demo_clips is not None:              # clips the discriminator learns from besides the placing clips
            path = (motion or {}).get('path') if isinstance(motion, dict) else getattr(motion, 'path', None)
            sim_kwargs.update(recovery_motion={'clips': list(demo_clips), 'path': path}, recovery_init_prob=demo_init_prob)
        self.sim = HumanoidSoccerSim(num_actors // players, motion=motion, device=device, seed=seed, **sim_kwargs)
        self.sim.min_history = self.window - 1
        self.motion, self.device = self.sim.motion, self.sim.device
        self.demo_motion = self.sim.recovery_motion
        self.num_actors, self.num_matches, self.players = num_actors, self.sim.num_matches, players
        self._layout = obs_layout(self.sim.team_size) if self.command is None else command_obs_layout()
        # the command of every player: a direction over the ground (a unit vector in the world) and a speed
        self.cmd_dir = torch.zeros(self.num_matches, players, 2, dtype=self.sim.dtype, device=self.device)
        self.cmd_dir[..., 0] = 1.0
        self.cmd_speed = torch.zeros(self.num_matches, players, dtype=self.sim.dtype, device=self.device)
        # the sampler's: where each command comes from (an index into COMMAND_KINDS), the steps until the next
        # draw, the player a 'player' command is aimed at, the steps since a 'jitter' command last changed
        count = lambda: torch.zeros(self.num_matches, players, dtype=torch.long, device=self.device)
        self.cmd_kind, self.cmd_left, self.cmd_other, self.cmd_jitter = count(), count(), count(), count()
        self.cmd_rng = torch.Generator(device=self.device)         # its own: the commands leave the placing as it is
        self.cmd_rng.manual_seed(int(seed) + 7919)
        if self.command is not None:
            mix = torch.tensor([float(self.command['mix'].get(kind, 0.0)) for kind in COMMAND_KINDS], dtype=torch.float64)
            self._mix_edges = (mix / mix.sum()).cumsum(0)[:-1].to(self.device)
            self._hold_steps = tuple(max(1, int(round(seconds / CONTROL_TIMESTEP))) for seconds in self.command['hold_seconds'])
        self.action_center = torch.zeros(ACTION_DIM, dtype=self.sim.dtype, device=self.device)
        if action_center == 'mean_pose':
            clips = self.motion
            if center_motion is not None:       # a policy continued with other placing clips keeps the centre it learned with
                clips = MotionLibrary(**center_motion, device=self.device, dtype=self.sim.dtype)
            self.action_center = self.sim.pose_to_ctrl(clips.joints.mean(dim=0)).clamp(-1.0, 1.0)
        self.sim.rest_action = self.action_center       # the observation's previous action is relative to it
        self.obs_dim = sum(width for _, width in self._layout)
        self.disc_obs_dim = self.window * AMP_FRAME_DIM
        box = lambda dim, bound: spaces.Box(-bound, bound, (dim,), dtype=np.float32)
        self.observation_space, self.action_space = box(self.obs_dim, np.inf), box(ACTION_DIM, 1.0)
        self.disc_obs_space = box(self.disc_obs_dim, np.inf)
        self._stats = torch.zeros(len(STATS), dtype=torch.float64, device=self.device)
        self._steps, self._reported = 0, {}
        self._adapt_down = torch.zeros((), dtype=torch.long, device=self.device)
        self._assist_step = 0               # env steps the assist schedule has run, over all the runs it was continued through
        self.reset()

    # --- the vecenv ----------------------------------------------------------------------------------------

    def _flatten(self, obs):
        flat = torch.cat([obs[key] for key, _ in self._layout], dim=-1).float()
        flat = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0).clamp_(-1e3, 1e3)
        return flat.reshape(self.num_actors, self.obs_dim)

    def observe(self):
        """(num_actors, obs_dim) the policy input of the present state."""
        obs = self.sim.observe()
        if self.command is not None:
            obs.update(self._command_obs())
        return self._flatten(obs)

    def _heading_vector(self):
        """(M, P, 2) where every player faces, over the ground."""
        heading = heading_of_mat(self.sim.xmat[:, self.sim.layout.root_body])
        return torch.stack([heading.cos(), heading.sin()], dim=-1)

    def _command_obs(self):
        """The command as the policy reads it: the point `target_distance` away in the commanded direction, as
        the player's own ball sensors would report a ball at rest there (its place, its velocity and its turning
        in the player's frame), and the speed."""
        sim, lay = self.sim, self.sim.layout
        root, frame = sim.xpos[:, lay.root_body], sim.xmat[:, lay.root_body]
        offset = torch.cat([self.command['target_distance'] * self.cmd_dir, lay.ball_radius - root[..., 2:]], dim=-1)
        ego = torch.einsum('mpi,mpij->mpj', offset, frame)                      # the point from the root, in the root's frame
        moving = sim.qvel[:, lay.d_slice[:, :6]]                                # the root's velocity (world) and turning (its own frame)
        drift = torch.einsum('mpi,mpij->mpj', moving[..., :3], frame) + torch.linalg.cross(moving[..., 3:], ego)
        return {'command_target': (ego - sim._sensor_pos) @ sim._sensor_rot, 'command_target_velocity': -drift @ sim._sensor_rot,
                'command_target_spin': -moving[..., 3:] @ sim._sensor_rot, 'command_speed': self.cmd_speed[..., None]}

    def set_commands(self, direction, speed, frame='world'):
        """Give every player a command: `direction` (M, P, 2) over the ground, of any length (a zero vector keeps
        the player's old direction), in the world or relative to where the player faces (`frame='heading'`: x ahead,
        y to its left), and `speed` (M, P) in m/s."""
        if self.command is None:
            raise ValueError('set_commands needs command: this env has none')
        if frame not in ('world', 'heading'):
            raise ValueError(f"frame: 'world' or 'heading', got {frame!r}")
        shape = (self.num_matches, self.players)
        direction = torch.as_tensor(direction, dtype=self.sim.dtype, device=self.device).reshape(*shape, 2)
        if frame == 'heading':
            ahead = self._heading_vector()
            direction = torch.stack([ahead[..., 0] * direction[..., 0] - ahead[..., 1] * direction[..., 1],
                                     ahead[..., 1] * direction[..., 0] + ahead[..., 0] * direction[..., 1]], dim=-1)
        length = direction.norm(dim=-1, keepdim=True)
        self.cmd_dir = torch.where(length > 1e-6, direction / length.clamp_min(1e-6), self.cmd_dir)
        self.cmd_speed = torch.as_tensor(speed, dtype=self.sim.dtype, device=self.device).reshape(shape).clone()

    # --- the sampler ---------------------------------------------------------------------------------------

    def _cmd_uniform(self, *shape, low=0.0, high=1.0):
        return torch.rand(*shape, generator=self.cmd_rng, dtype=self.sim.dtype, device=self.device) * (high - low) + low

    def _cmd_speeds(self):
        m, p = self.num_matches, self.players
        low, high = self.command['speed']
        stop = self._cmd_uniform(m, p) < self.command['stop_prob']
        return torch.where(stop, torch.zeros(m, p, dtype=self.sim.dtype, device=self.device), self._cmd_uniform(m, p, low=low, high=high))

    def _cmd_compass(self):
        angle = self._cmd_uniform(self.num_matches, self.players, low=-np.pi, high=np.pi)
        return torch.stack([angle.cos(), angle.sin()], dim=-1)

    def _towards(self, point):
        """(M, P, 2) unit vectors from the players to `point` (M, P, 2), and where there is one to take."""
        offset = point - self.sim.root_position()[..., :2]
        length = offset.norm(dim=-1, keepdim=True)
        return offset / length.clamp_min(1e-6), length[..., 0] > 1e-4

    def _draw_commands(self, mask):
        """A new command for the players in `mask` (M, P): where it comes from, how long it lasts, its speed. A
        held direction points at a random spot of the pitch: any way round for the player, and seldom into a
        wall it cannot see."""
        sim, m, p = self.sim, self.num_matches, self.players
        kind = torch.bucketize(self._cmd_uniform(m, p).double(), self._mix_edges, right=True)
        left = torch.randint(self._hold_steps[0], self._hold_steps[1] + 1, (m, p), generator=self.cmd_rng, device=self.device)
        if self.command['ball_together'] > 0:               # everyone of the match goes for the ball, for as long as the one who drew it
            lead = mask & (kind == BALL) & (self._cmd_uniform(m, p) < self.command['ball_together'])
            joined = lead.any(dim=1, keepdim=True).expand(m, p)
            left = torch.where(joined, (left * lead).amax(dim=1, keepdim=True).expand(m, p), left)
            kind = torch.where(joined, torch.ones_like(kind), kind)
            mask = mask | joined
        other = torch.randint(0, max(p - 1, 1), (m, p), generator=self.cmd_rng, device=self.device)
        other = other + (other >= torch.arange(p, device=self.device)[None])           # anyone but the player itself
        spot = (self._cmd_uniform(m, p, 2, low=-1.0, high=1.0) * SPAWN_FRACTION * sim.bank_field[sim.pitch][:, None, :2])
        held, clear = self._towards(spot)
        direction = torch.where((kind == JITTER)[..., None] | ~clear[..., None], self._cmd_compass(), held)
        self.cmd_kind = torch.where(mask, kind, self.cmd_kind)
        self.cmd_left = torch.where(mask, left, self.cmd_left)
        self.cmd_other = torch.where(mask, other, self.cmd_other)
        self.cmd_speed = torch.where(mask, self._cmd_speeds(), self.cmd_speed)
        self.cmd_dir = torch.where(mask[..., None], direction, self.cmd_dir)
        self.cmd_jitter = torch.where(mask, torch.zeros_like(self.cmd_jitter), self.cmd_jitter)
        self._aim_commands()

    def _aim_commands(self):
        """Point the 'ball' and 'player' commands at where their targets are now. A player standing on its target
        keeps its old direction."""
        sim = self.sim
        roots = sim.root_position()[..., :2]
        to_ball, ball_clear = self._towards(sim.ball_position()[:, None, :2].expand_as(roots))
        to_other, other_clear = self._towards(torch.gather(roots, 1, self.cmd_other[..., None].expand(-1, -1, 2)))
        self.cmd_dir = torch.where(((self.cmd_kind == BALL) & ball_clear)[..., None], to_ball, self.cmd_dir)
        self.cmd_dir = torch.where(((self.cmd_kind == PLAYER) & other_clear)[..., None], to_other, self.cmd_dir)

    def _update_commands(self, new):
        """After a step: new commands for the players in `new` (put back or restarted) and for those whose
        command has run out, a new direction and speed for the 'jitter' ones whose turn it is, the others
        aimed anew."""
        if self.command is None or self.command['external']:
            return
        self.cmd_left = self.cmd_left - 1
        self.cmd_jitter = self.cmd_jitter + 1
        draw = new | (self.cmd_left <= 0)
        if self.command['wall_margin'] is not None:
            sim = self.sim
            place = sim.root_position()[..., :2]
            edge = sim.bank_field[sim.pitch][:, None, :2] - self.command['wall_margin']
            leaving = ((place.abs() > edge) & (place * self.cmd_dir > 0)).any(dim=-1)      # near a line and heading over it
            draw = draw | (leaving & ((self.cmd_kind == HELD) | (self.cmd_kind == JITTER)))
        shake = (self.cmd_kind == JITTER) & (self.cmd_jitter >= int(self.command['jitter_steps'])) & ~draw
        if shake.any():
            self.cmd_dir = torch.where(shake[..., None], self._cmd_compass(), self.cmd_dir)
            self.cmd_speed = torch.where(shake, self._cmd_speeds(), self.cmd_speed)
            self.cmd_jitter = torch.where(shake, torch.zeros_like(self.cmd_jitter), self.cmd_jitter)
        if draw.any():
            self._draw_commands(draw)
        else:
            self._aim_commands()

    def _reference_history(self, mask):
        """The history of the players in `mask` (M, P), just placed: the frames that lead to the spawn frame, or
        for a player put on the ground (no clip behind it) its own first frame, repeated."""
        frames, source = self.sim.spawn_frame[mask], self.sim.spawn_source[mask]
        windows = torch.empty(frames.numel(), self.window, AMP_FRAME_DIM, device=self.device)
        for kind, library in ((0, self.motion), (2, self.demo_motion)):
            on_clip = source == kind
            if on_clip.any():
                windows[on_clip] = library.windows(frames[on_clip], self.window).reshape(-1, self.window, AMP_FRAME_DIM).float()
        on_ground = source == 1
        if on_ground.any():
            own = self.sim.amp_frame()[mask][on_ground].float()
            windows[on_ground] = own[:, None].expand(-1, self.window, -1)
        self.history[mask] = windows

    def reset(self):
        self.sim.reset()
        self.history = torch.zeros(self.num_matches, self.players, self.window, AMP_FRAME_DIM, device=self.device)
        self._reference_history(torch.ones(self.num_matches, self.players, dtype=torch.bool, device=self.device))
        self._was_down = torch.zeros(self.num_matches, self.players, dtype=torch.bool, device=self.device)
        self._prev_down = self.sim.down()                   # a start on the ground is not a fall
        if self.command is not None and not self.command['external']:
            self._draw_commands(torch.ones(self.num_matches, self.players, dtype=torch.bool, device=self.device))
        return self.observe()

    def task_reward(self):
        """(M, P) the reward of the players' present state, and nothing else."""
        return self._pay(self._speed_to_ball()[0])

    def steering_reward(self):
        """(M, P) how well the present state follows the present command, in [0, 1]: MimicKit's steering reward.
        `0.7 * exp(-0.5 * |speed * direction - velocity|^2)`, nothing for moving against a direction one is told
        to move in, plus `0.3 * max(0, facing . direction)`. A player that is down earns none of it: lying still
        would otherwise meet a slow or zero command."""
        velocity = self.sim.root_velocity()[..., :2]
        miss = (self.cmd_speed[..., None] * self.cmd_dir - velocity).square().sum(dim=-1)
        follow = torch.exp(-STEER_VEL_SCALE * miss)
        against = (self.cmd_speed > 0) & ((velocity * self.cmd_dir).sum(dim=-1) < 0)
        follow = torch.where(against, torch.zeros_like(follow), follow)
        facing = (self._heading_vector() * self.cmd_dir).sum(dim=-1).clamp_min(0.0)
        return (STEER_FOLLOW_W * follow + STEER_FACE_W * facing) * ~self.sim.down()

    def _pay(self, speed, steering=None):
        reward = (speed / self.reward_config['speed_cap']).clamp(0.0, 1.0) * self.reward_config['speed_to_ball']
        if self.reward_config['steering']:
            reward = reward + self.reward_config['steering'] * (self.steering_reward() if steering is None else steering)
        if self.reward_config['head_height']:
            lifted = ((self.sim.head_height() - HEAD_LOW) / (HEAD_HIGH - HEAD_LOW)).clamp(0.0, 1.0)
            reward = reward + self.reward_config['head_height'] * lifted
        return reward

    def _speed_to_ball(self):
        sim = self.sim
        to_ball = sim.ball_position()[:, None, :2] - sim.root_position()[..., :2]                  # (M, P, 2)
        distance = to_ball.norm(dim=-1)
        speed = (sim.root_velocity()[..., :2] * to_ball).sum(-1) / (distance + 1e-6)
        return speed, distance

    @torch.no_grad()
    def step(self, actions):
        sim, m, p = self.sim, self.num_matches, self.players
        actions = torch.as_tensor(actions, dtype=sim.dtype, device=self.device).reshape(m, p, ACTION_DIM)
        actions = (actions + self.action_center).clamp(-1.0, 1.0)
        sim.step(actions)
        broken = sim.broken[:, None].expand(m, p)
        speed, distance = self._speed_to_ball()
        steering = self.steering_reward() if self.command is not None else torch.zeros_like(speed)
        reward = self._pay(speed, steering)
        reward = torch.where(broken, torch.zeros_like(reward), reward)
        fallen, timed_out = sim.fallen, sim.timed_out
        dones = fallen | timed_out | broken

        self.history = torch.roll(self.history, -1, dims=2)
        self.history[:, :, -1] = sim.amp_frame()
        if sim.broken.any():                    # restarted inside the sim: only the new reference state is finite
            self._reference_history(broken)
        disc_obs = self.history.reshape(self.num_actors, self.disc_obs_dim).clone()     # the re-placement below rewrites the history

        far = (distance > FAR) & ~broken
        down = sim.down() & ~broken
        fell = down & ~self._prev_down                      # every time a player goes down, spared by the rule or not
        got_up = self._was_down & ~down & (sim.head_height() > STANDING_HEAD) & ~broken
        self._was_down = (self._was_down | down) & ~got_up
        placed = (fallen & ~sim.left_lying) | timed_out     # a player left lying starts its next episode where it is
        moving = (self.cmd_speed > 0) & ~down & ~broken     # told to move and on its feet: where the speed is compared
        speed_miss = (self.cmd_speed - (sim.root_velocity()[..., :2] * self.cmd_dir).sum(dim=-1)).abs()
        self._stats += torch.stack([torch.as_tensor(float(self.num_actors), device=self.device), fell.sum(), far.sum(),
                                    (speed * far).sum(), reward.sum(), sim.reached.sum(),
                                    (sim.root_velocity()[..., :2].norm(dim=-1) * ~broken).sum(),
                                    (fallen & ~sim.left_lying).sum(), down.sum(), got_up.sum(), (steering * ~broken).sum(),
                                    (speed_miss * moving).sum(), moving.sum()]).to(self._stats.dtype)
        sim.respawn(placed)
        if placed.any():
            self._reference_history(placed)
        self._was_down[placed | broken] = False
        self._prev_down = torch.where(placed | broken, sim.down(), down)
        self._update_commands(placed | broken)
        self._steps += 1
        self._assist_step += 1
        if self.assist_steps:
            sim.recovery_assist = self.assist_start * max(0.0, 1.0 - self._assist_step / self.assist_steps)
        if self.assist_adapt:
            self._adapt_down += down.sum()
            if self._assist_step % int(self.assist_adapt['every']) == 0:
                upright = 1.0 - float(self._adapt_down) / (int(self.assist_adapt['every']) * down.numel())
                if upright >= self.assist_adapt['upright']:
                    lower = sim.recovery_assist - self.assist_adapt['step']
                    sim.recovery_assist = lower if lower > 1e-9 else 0.0
                self._adapt_down.zero_()
        if self._steps % self.health_every == 0:
            self._check_health()
        infos = {'time_outs': (dones & ~fallen).reshape(self.num_actors).to(torch.uint8), 'disc_obs': disc_obs}
        return self.observe(), reward.reshape(self.num_actors).float(), dones.reshape(self.num_actors).to(torch.uint8), infos

    def fetch_disc_obs_demo(self, n):
        """(n, window * 140) reference windows; with `demo_clips`, the first `demo_share` of them from those clips
        (at least one, and at least one from the placing clips)."""
        if self.demo_motion is None or n < 2:
            return self.motion.sample_windows(n, self.window, self.sim.rng).float()
        extra = min(max(int(round(n * self.demo_share)), 1), n - 1)
        return torch.cat([self.demo_motion.sample_windows(extra, self.window, self.sim.rng),
                          self.motion.sample_windows(n - extra, self.window, self.sim.rng)]).float()

    def pop_stats(self):
        """What happened since the last call: agent steps, falls (every time a player went down, also while the
        fall rule is held off for it), seconds between falls, the mean speed towards the ball while it was more than
        3 m away and the share of steps it was, the mean task reward, the mean speed over the ground, the
        balls reached (`ball_reach_radius`), in all and per player-minute, the players put back after a fall, the
        share of steps players were not down, and the get-ups (a player that was down has its head above 1 m
        again), in all and per player-minute. With a command: the mean steering reward, and the mean difference
        between the commanded speed and the speed along the commanded direction, over the steps of players on
        their feet that were told to move."""
        (steps, falls, far_steps, far_speed, reward, reached, ground, resets, down, get_ups, steering, speed_error,
         moving) = self._stats.tolist()
        self._stats.zero_()
        return {'agent_steps': int(steps), 'falls': int(falls),
                'seconds_between_falls': steps * CONTROL_TIMESTEP / falls if falls else float('inf'),
                'speed_to_ball_far': far_speed / far_steps if far_steps else float('nan'),
                'far_fraction': far_steps / steps if steps else 0.0,
                'task_reward': reward / steps if steps else 0.0,
                'ground_speed': ground / steps if steps else 0.0,
                'balls_reached': int(reached),
                'balls_reached_per_minute': reached / (steps * CONTROL_TIMESTEP / 60.0) if steps else 0.0,
                'resets_by_fall': int(resets),
                'upright_fraction': 1.0 - down / steps if steps else 0.0,
                'get_ups': int(get_ups),
                'get_ups_per_minute': get_ups / (steps * CONTROL_TIMESTEP / 60.0) if steps else 0.0,
                'recovery_assist': self.sim.recovery_assist,
                'steering_reward': steering / steps if steps else 0.0,
                'speed_error': speed_error / moving if moving else float('nan')}

    def _check_health(self):
        """Print what the physics dropped or cut short since the last look; silent while all is well."""
        report = self.sim.health()
        new = {k: v for k, v in report.items() if k not in ('iterations', 'ls_iterations')
               and v != (self._reported.get(k, 0) if k == 'diverged' else 0)}
        if new:
            print(f'WARNING: humanoid soccer physics at step {self._steps}: {new} (diverged: matches restarted after a '
                  f'non-finite state, a running total; the others: matches that overflowed a buffer in the last '
                  f'{self.health_every} steps, see HumanoidSoccerSim.health)')
        self._reported = report
        if self.report:
            s = self.pop_stats()
            print(f"humanoid soccer at step {self._steps}: {s['seconds_between_falls']:.1f} s between falls, "
                  f"{s['speed_to_ball_far']:.2f} m/s to the ball when far ({100 * s['far_fraction']:.0f}% of steps), {s['ground_speed']:.2f} m/s over the ground, "
                  f"task reward {s['task_reward']:.3f}, {s['balls_reached_per_minute']:.2f} balls reached a player-minute"
                  + (f", upright {100 * s['upright_fraction']:.1f}% of steps, {s['get_ups_per_minute']:.2f} get-ups a player-minute"
                     if self.sim.recovery_steps > 0 else '')
                  + (f", assist {100 * s['recovery_assist']:.0f}% of the weight" if self.assist_start else '')
                  + (f", steering reward {s['steering_reward']:.3f}, {s['speed_error']:.2f} m/s off the commanded speed"
                     if self.command is not None else ''))

    def get_env_state(self):
        """What a checkpoint keeps of the env: how far the assist schedule has come (None without one)."""
        if not (self.assist_steps or self.assist_adapt):
            return None
        return {'recovery_assist': float(self.sim.recovery_assist), 'assist_step': int(self._assist_step)}

    def set_env_state(self, env_state):
        """A continued run goes on with the assist where the checkpoint left it, not from the start."""
        if env_state and (self.assist_steps or self.assist_adapt) and 'recovery_assist' in env_state:
            self.sim.recovery_assist = float(env_state['recovery_assist'])
            self._assist_step = int(env_state.get('assist_step', 0))
            self._adapt_down.zero_()

    def get_number_of_agents(self):
        return 1                    # independent actors sharing one policy

    def get_env_info(self):
        return {'observation_space': self.observation_space, 'action_space': self.action_space, 'agents': 1,
                'value_size': 1, 'disc_obs_space': self.disc_obs_space, 'autoreset_mode': 'same_step'}
