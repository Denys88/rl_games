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
from rl_games.envs.dmc_soccer_humanoid_sim import ACTION_DIM, CONTROL_TIMESTEP, HumanoidSoccerSim, obs_layout
from rl_games.envs.dmc_soccer_motion import AMP_FRAME_DIM

SIM_KEYS = ('team_size', 'pitch_scale', 'pitch_grid', 'disable_walker_contacts', 'episode_seconds', 'fall_head_height',
            'fall_root_height', 'physics', 'noslip_iterations', 'threads', 'nconmax', 'njmax', 'cuda_graph',
            'ball_reach_radius', 'fall_init_prob', 'recovery_episode_prob', 'recovery_steps', 'fall_bank_size', 'recovery_assist',
            'impratio', 'ball_damp_ratio')
REWARD_DEFAULTS = {'speed_to_ball': 1.0, 'speed_cap': 4.0, 'head_height': 0.0}
HEAD_LOW, HEAD_HIGH = 0.1, 1.1      # the head-height term pays nothing on the ground and in full at a runner's lowest
FAR = 3.0                           # the ball is "far" beyond this many metres: where running is measured
STANDING_HEAD = 1.0                 # a player that was down is back on its feet with its head above this many metres
STATS = ('agent_steps', 'falls', 'far_steps', 'far_speed', 'reward', 'balls_reached', 'ground_speed', 'resets_by_fall',
         'down_steps', 'get_ups')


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
        device, seed = kwargs.pop('device', 'cuda:0'), kwargs.pop('seed', 0)
        sim_kwargs = {key: kwargs.pop(key) for key in SIM_KEYS if key in kwargs}
        if kwargs:
            raise ValueError(f'unknown humanoid soccer settings {sorted(kwargs)}; known: {sorted(SIM_KEYS)} and '
                             f'device, seed, disc_obs_steps, reward, motion, health_every, report, action_center, '
                             f'demo_clips, demo_share, demo_init_prob, recovery_assist_steps, recovery_assist_adapt')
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
        self._layout = obs_layout(self.sim.team_size)
        self.action_center = torch.zeros(ACTION_DIM, dtype=self.sim.dtype, device=self.device)
        if action_center == 'mean_pose':
            self.action_center = self.sim.pose_to_ctrl(self.motion.joints.mean(dim=0)).clamp(-1.0, 1.0)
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
        obs = self.sim.reset()
        self.history = torch.zeros(self.num_matches, self.players, self.window, AMP_FRAME_DIM, device=self.device)
        self._reference_history(torch.ones(self.num_matches, self.players, dtype=torch.bool, device=self.device))
        self._was_down = torch.zeros(self.num_matches, self.players, dtype=torch.bool, device=self.device)
        self._prev_down = self.sim.down()                   # a start on the ground is not a fall
        return self._flatten(obs)

    def task_reward(self):
        """(M, P) the reward of the players' present state, and nothing else."""
        return self._pay(self._speed_to_ball()[0])

    def _pay(self, speed):
        reward = (speed / self.reward_config['speed_cap']).clamp(0.0, 1.0) * self.reward_config['speed_to_ball']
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
        reward = self._pay(speed)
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
        self._stats += torch.stack([torch.as_tensor(float(self.num_actors), device=self.device), fell.sum(), far.sum(),
                                    (speed * far).sum(), reward.sum(), sim.reached.sum(),
                                    (sim.root_velocity()[..., :2].norm(dim=-1) * ~broken).sum(),
                                    (fallen & ~sim.left_lying).sum(), down.sum(), got_up.sum()]).to(self._stats.dtype)
        sim.respawn(placed)
        if placed.any():
            self._reference_history(placed)
        self._was_down[placed | broken] = False
        self._prev_down = torch.where(placed | broken, sim.down(), down)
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
        return self._flatten(sim.observe()), reward.reshape(self.num_actors).float(), dones.reshape(self.num_actors).to(torch.uint8), infos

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
        again), in all and per player-minute."""
        steps, falls, far_steps, far_speed, reward, reached, ground, resets, down, get_ups = self._stats.tolist()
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
                'recovery_assist': self.sim.recovery_assist}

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
                  + (f", assist {100 * s['recovery_assist']:.0f}% of the weight" if self.assist_start else ''))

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
