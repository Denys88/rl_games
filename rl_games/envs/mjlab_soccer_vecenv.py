"""G1 soccer on mjlab as an rl_games environment for `amp_continuous` (see docs/MJLAB_G1_SOCCER.md).

Every player is an actor of one shared policy: `num_actors` is the number of players, scene after scene, the
players of a scene in `scene.player_names` order. With `opponent: league` only the home team's players are
actors: the away team is played inside the env by frozen checkpoints (`mjlab_soccer.league`), and observations,
rewards, discriminator windows and the statistics are the home players'. A player's observation is its own sensors (mjlab's group,
`env_cfg.PROPRIO_DIM` numbers) followed by what it sees of the game (`game.game_dim`). `states` adds what
only the critic may see. Actions are 29 joint targets in [-1, 1] around the standing pose; what 1 is in rad
is `env_cfg.ACTION_REACH`. With the setting `skills` (a `skills_actor` checkpoint) the action is a skill vector
instead, and the env plays that checkpoint's skills under it.

A scene ends only on its time-out (or when its physics is not finite); nobody is put back after a fall. The
step that ends a match shows the discriminator that match's last full window; the new match's window holds
the clip frames behind its start, or its start repeated.
"""

import numpy as np
import torch
from gymnasium import spaces

from rl_games.common.ivecenv import IVecEnv

SETTINGS = ('team_size', 'episode_seconds', 'disc_obs_steps', 'reward', 'reward_schedule', 'spawn', 'assist', 'motion', 'randomize', 'noise',
            'latent', 'game_obs', 'wall_margin', 'foot_friction', 'impratio', 'ball_bounce', 'ball_rolling_friction', 'pitch', 'skills',
            'pushes', 'seed', 'device', 'report', 'demo_share', 'demo_jump', 'opponent', 'league', 'broadcast', 'compiled', 'hold_controls', 'fast_physics', 'ball_info', 'pass_info', 'role_info', 'near_first', 'past', 'two_footed', 'see_others')
OPPONENTS = ('self', 'league')      # self: every player is an actor of the training policy


def fall_events(height, prev_down, was_down, live, down_height, up_height):
    """One step of the fall count. A fall: a pelvis going under `down_height`. A get-up: a pelvis that has been
    down since it last stood coming above `up_height`. Players of scenes that are not `live` (they started anew
    this step) count nothing and are down or not as they were placed. Returns `(fell, got_up, prev_down, was_down)`."""
    down = height < down_height
    fell = down & ~prev_down & live
    got_up = was_down & (height > up_height) & live
    return fell, got_up, down, torch.where(live, (was_down | down) & ~got_up, down)


class MjlabSoccerVecEnv(IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        unknown = set(kwargs) - set(SETTINGS)
        if unknown:
            raise ValueError(f'unknown mjlab_soccer settings {sorted(unknown)}; known: {sorted(SETTINGS)}')
        import warp as wp
        wp.init()
        from rl_games.envs.mjlab_soccer import game as gm
        from rl_games.envs.mjlab_soccer import motion as mo
        from rl_games.envs.mjlab_soccer.env_cfg import PROPRIO_DIM, proprio
        self._proprio = proprio
        from rl_games.envs.mjlab_soccer.scene import player_names

        self.team_size = int(kwargs.get('team_size', 0))
        self.names = player_names(self.team_size)
        self.players = len(self.names)
        self.opponent = kwargs.get('opponent', 'self')
        if self.opponent not in OPPONENTS:
            raise ValueError(f'opponent is one of {OPPONENTS}; got {self.opponent!r}')
        if self.opponent == 'league' and self.team_size < 1:
            raise ValueError('opponent: league needs two teams (team_size 1 or more)')
        self.controlled = self.team_size if self.opponent == 'league' else self.players      # actors a scene
        if num_actors % self.controlled:
            raise ValueError(f'num_actors counts the players the policy plays: a multiple of {self.controlled} for team_size '
                             f'{self.team_size} and opponent {self.opponent}; got {num_actors}')
        self.num_actors, self.num_envs = int(num_actors), int(num_actors) // self.controlled
        self.device = kwargs.get('device', 'cuda:0')
        self.window = int(kwargs.get('disc_obs_steps', 10))
        self.demo_share, self.demo_jump = float(kwargs.get('demo_share', 0.3)), float(kwargs.get('demo_jump', 0.0))
        if self.demo_jump and (not 0.0 < self.demo_jump <= 1.0 - self.demo_share or 'jump' not in dict(kwargs.get('motion') or {}).get('sets', {})):
            raise ValueError(f'demo_jump is a share of the reference windows that leaves room for demo_share, and needs a set `jump` in motion.sets; got {self.demo_jump!r}')
        self.report = int(kwargs.get('report', 2000))
        assist = dict(kwargs.get('assist') or {})
        if set(assist) - {'start', 'steps'}:
            raise ValueError(f'unknown mjlab_soccer settings in assist: {sorted(set(assist) - {"start", "steps"})}; known: start, steps')
        self._assist_start, self._assist_steps = float(assist.get('start', 0.0)), int(assist.get('steps', 0))
        self._schedule = self._checked_schedule(kwargs.get('reward_schedule'), gm.REWARD_DEFAULTS)
        self.game_obs = bool(kwargs.get('game_obs', True))
        self.latent_dim, self._latent_seconds = self._checked_latent(kwargs.get('latent'))
        seed = int(kwargs.get('seed', 0))
        self.motion = mo.G1Motion(device=self.device, **dict(kwargs.get('motion') or {}))
        self.env, self.game = gm.build(self.num_envs, self.team_size, self.motion, device=self.device, reward=kwargs.get('reward'),
                                       spawn=kwargs.get('spawn'), seed=seed, episode_seconds=float(kwargs.get('episode_seconds', 30.0)),
                                       randomize=bool(kwargs.get('randomize', True)), noise=bool(kwargs.get('noise', True)),
                                       pushes=bool(kwargs.get('pushes', True)), wall_margin=kwargs.get('wall_margin'),
                                       foot_friction=kwargs.get('foot_friction'), impratio=kwargs.get('impratio'), ball_bounce=kwargs.get('ball_bounce'), pitch=kwargs.get('pitch'),
                                       ball_rolling_friction=kwargs.get('ball_rolling_friction'),
                                       broadcast=bool(kwargs.get('broadcast', False)), ball_info=bool(kwargs.get('ball_info', False)),
                                       pass_info=bool(kwargs.get('pass_info', False)), role_info=bool(kwargs.get('role_info', False)),
                                       near_first=bool(kwargs.get('near_first', False)), past=kwargs.get('past') or ())
        self.game.spawn_history = self.window
        self.solver = None
        fast = {True: 'solver', False: None, None: None}.get(kwargs.get('fast_physics', False), kwargs.get('fast_physics'))
        if fast not in (None, 'solver', 'refresh'):
            raise ValueError(f'fast_physics is False, True (or solver: our constraint solver and the light refresh) or refresh '
                             f'(the light refresh on MuJoCo Warp\'s solver); got {fast!r}')
        if fast:
            try:
                from triphys import install
            except ImportError as error:
                raise ImportError('fast_physics needs the package `triphys` on the path (PYTHONPATH=~/triton_physics)') from error
            install.no_sensors(self.env.sim)                    # the game reads no sensor
            if fast == 'solver':                                # our per-robot constraint solver in place of MuJoCo Warp's
                self.solver, _ = install.install(self.env.sim)
            install.light_forward(self.env.sim, contacts=False)  # nor contacts, forces or accelerations
        if kwargs.get('hold_controls', False):  # the motors' controls written once an env step, not before each physics step
            self.game.hold_controls()
        if kwargs.get('compiled', False):       # the game's small-op code fused by torch.compile; not a reward whose weights move
            self.game.compile(after_step=not self._schedule)
            self._count = torch.compile(self._count)
        self._base_weights = dict(self.game.reward_w)
        self.step_dt = float(self.env.step_dt)
        self.frame_dim, self.joints = mo.AMP_FRAME_DIM, mo.JOINTS
        self.see_others = bool(kwargs.get('see_others', True))       # False: every player reads what one alone would
        if not self.see_others and (self.latent_dim or not self.game_obs):
            raise ValueError('see_others: false needs the game in the observation and no latent')
        self._reads = PROPRIO_DIM + gm.game_dim(1) if not self.see_others else None
        told = (self.players, self.game.ball_info, self.game.pass_info, self.game.role_info)
        past = len(self.game.past)
        if past and (self._reads or self.latent_dim or not self.game_obs):
            raise ValueError('past needs the game and the others in the observation and no latent')
        self.obs_dim = self._reads or PROPRIO_DIM + (gm.game_dim(*told, past=past) if self.game_obs else 0) + self.latent_dim
        self._now = self.obs_dim - (gm.game_dim(*told, past=past) - gm.game_dim(*told))      # the critic's state has no `past`: it knows the true speeds
        self.state_dim = self._now + gm.PRIVILEGED_DIM
        self.both_feet = None
        if kwargs.get('two_footed', False):
            from rl_games.envs.mjlab_soccer.symmetry import BothFeet
            if self.latent_dim or not self.game_obs:
                raise ValueError('two_footed needs the game in the observation: no latent, game_obs on')
            self.both_feet = BothFeet(self.num_envs, self.players, self.team_size if self.see_others else 0, self.game.ball_info, self.device, self.game.pass_info, self.game.role_info, past=past)
        self.league, self._away_obs = None, None
        if self.opponent == 'league':
            from rl_games.envs.mjlab_soccer.league import League
            try:
                self.league = League(self.num_envs, self.device, obs_dim=self.obs_dim, seed=seed + 31, **dict(kwargs.get('league') or {}))
            except TypeError as error:
                raise ValueError(f'league settings: {error}') from None
        self._down_height, self._up_height = gm.DOWN_HEIGHT, gm.UP_HEIGHT
        box = lambda n, bound: spaces.Box(-bound, bound, (n,), dtype=np.float32)
        self.observation_space, self.state_space = box(self.obs_dim, np.inf), box(self.state_dim, np.inf)
        self.action_space, self.disc_obs_space = box(self.joints, 1.0), box(self.window * self.frame_dim, np.inf)
        self.skills, self._actor_obs = None, None
        if kwargs.get('skills'):
            # The policy acts in the skills' space: its action is a skill vector, and the env plays the frozen skills
            # of this skills_actor checkpoint under it (made a unit vector) on each actor's own sensors.
            from rl_games.envs.mjlab_soccer.league import FrozenActor
            self.skills = FrozenActor(str(kwargs['skills']), self.device)
            if self.skills.head is None:
                raise ValueError(f"skills: {kwargs['skills']} is not a checkpoint of the network skills_actor")
            if self.latent_dim:
                raise ValueError('skills and latent do not go together: with skills the policy names the skill, with latent the env draws it')
            self.action_space = box(self.skills.latent, 1.0)
        self.rng = torch.Generator(device=self.device).manual_seed(seed + 977)
        n, p = self.num_envs, self.players
        self.history = torch.zeros(n, p, self.window, self.frame_dim, device=self.device)
        self._prev_down = torch.zeros(n, p, dtype=torch.bool, device=self.device)
        self._was_down = torch.zeros(n, p, dtype=torch.bool, device=self.device)
        self._term_names = None
        self._stats = None
        self._steps = 0
        self.latents = torch.zeros(n, p, self.latent_dim, device=self.device)        # ASE: a skill vector a player
        self._latent_left = torch.zeros(n, p, dtype=torch.long, device=self.device)  # steps until its next one

    # --- rl_games ----------------------------------------------------------------------------------------------

    def get_number_of_agents(self):
        return 1                    # independent actors sharing one policy

    @property
    def keepers(self):
        """The goalkeepers' seats (`spawn.goalie: both`): a `Population` gives them learners of their own."""
        return self.game.goalie if len(self.game.goalie) == 2 else ()

    def get_env_info(self):
        return {'observation_space': self.observation_space, 'action_space': self.action_space, 'state_space': self.state_space,
                'agents': 1, 'value_size': 1, 'disc_obs_space': self.disc_obs_space, 'autoreset_mode': 'same_step',
                **({'latent_dim': self.latent_dim} if self.latent_dim else {})}

    def get_env_state(self):
        """What a checkpoint keeps of the env: its step count, which the helping pull's fade and the reward schedule read."""
        return {'steps': int(self._steps)}

    def set_env_state(self, env_state):
        """A continued run goes on with the pull and the reward schedule where the checkpoint left them, not from their start."""
        if env_state and 'steps' in env_state:
            self._steps = int(env_state['steps'])

    @torch.no_grad()
    def reset(self):
        groups, _ = self.env.reset()
        # the matches' clocks are spread, so that they do not all end on the same step
        self.env.episode_length_buf[:] = torch.randint(0, int(self.env.max_episode_length), (self.num_envs,), generator=self.rng,
                                                       device=self.device)
        self._start_history(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        down = self.game.down()
        self._prev_down, self._was_down = down, down.clone()
        self._new_latents(torch.ones_like(self._latent_left, dtype=torch.bool))
        if self.both_feet is not None:
            self.both_feet.decide_anew(torch.ones_like(self.both_feet.flip))
        return self._observations(groups)

    @torch.no_grad()
    def step(self, actions):
        n, p, c = self.num_envs, self.players, self.controlled
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        if self.skills is not None:
            actions = self.skills.act_under(self._actor_obs, actions.reshape(self.num_actors, self.skills.latent))
        actions = actions.reshape(n, c, self.joints)
        if self.league is not None:
            actions = torch.cat([actions, self.league.actions(self._away_obs)], dim=1)
        if self.both_feet is not None:
            actions = self.both_feet.moved(actions)
        if self.game.defenders is not None:
            actions = actions * ~self.game.idle[..., None]
        actions = actions.reshape(n, p * self.joints)
        acted_under = self.latents[:, :c].reshape(self.num_actors, self.latent_dim).clone()
        strength = self.assist_strength()
        self.game.assist(strength)
        if self._schedule:
            self.game.reward_w = self.reward_weights()
        groups, out = self.game.step(actions.clamp(-1.0, 1.0))
        dones = out['restarted'].repeat_interleave(c)
        restarted = out['restarted'] | out['respawned']         # a goal may place everybody anew without an end of the match
        frames = self.game.amp_frames()
        last = self._windows() if restarted.any() else None
        self.history = torch.roll(self.history, -1, dims=2)
        self.history[:, :, -1] = frames
        disc_obs = self._windows()
        if last is not None:                    # the ended match's last full window; the new match starts its own
            anew = restarted.repeat_interleave(c)
            disc_obs[anew] = last[anew]
            self._start_history(restarted, frames)
        if self.both_feet is not None:
            self.both_feet.decide_anew(restarted[:, None])
        self._count(out)
        if self.league is not None:
            self.league.count(out['goals'][:, :2])
        self._steps += 1
        if self.report > 0 and self._steps % self.report == 0:
            print(self.report_line(self.pop_stats()), flush=True)
            if self.league is not None:
                print(self.league.score_line(), flush=True)
        # `goals` is a scene's (by the home team, by the away team), not an actor's: a population counts its learners' with it
        infos = {'time_outs': dones.to(torch.uint8), 'disc_obs': torch.nan_to_num(disc_obs), 'goals': out['goals']}
        if self.latent_dim:
            self._latent_left -= 1
            self._new_latents((self._latent_left <= 0) | restarted[:, None])
            infos['latents'] = acted_under
        return self._observations(groups), out['reward'][:, :c].reshape(self.num_actors), dones, infos

    def fetch_disc_obs_demo(self, n):
        """(n, window * 86) reference windows: `demo_share` of them from the get-up clips, `demo_jump` from the set `jump`."""
        get_up, jump = int(round(n * self.demo_share)), int(round(n * self.demo_jump))
        index = [self.motion.sample_states(n - get_up - jump, self.rng, 'locomotion', history=self.window)]
        if get_up:
            index.append(self.motion.sample_states(get_up, self.rng, 'get_up', history=self.window))
        if jump:
            index.append(self.motion.sample_states(jump, self.rng, 'jump', history=self.window))
        return self.motion.windows_ending(torch.cat(index), self.window)         # one gather: a rollout of windows is large

    # --- inside ------------------------------------------------------------------------------------------------

    @staticmethod
    def _checked_latent(latent):
        """`latent`: (dim, (shortest, longest) seconds a latent is kept). None: no latent, dim 0."""
        if not latent:
            return 0, (0.0, 0.0)
        latent = dict(latent)
        if set(latent) - {'dim', 'seconds'} or 'dim' not in latent:
            raise ValueError(f'latent needs dim and may have seconds ([shortest, longest] a latent is kept); got {sorted(latent)}')
        if int(latent['dim']) < 1:
            raise ValueError(f"latent: dim must be 1 or more, got {latent['dim']}")
        low, high = (float(x) for x in latent.get('seconds', (0.0, 5.0)))
        if not 0 <= low <= high:
            raise ValueError(f"latent: seconds must be [shortest, longest] with 0 <= shortest <= longest, got {latent.get('seconds')}")
        return int(latent['dim']), (low, high)

    def _new_latents(self, mask):
        """A new skill vector (uniform on the unit sphere) and a new time to keep it for the players in `mask` (N, P)."""
        count = int(mask.sum())
        if not self.latent_dim or count == 0:
            return
        draw = torch.randn(count, self.latent_dim, generator=self.rng, device=self.device)
        self.latents[mask] = torch.nn.functional.normalize(draw, dim=-1)
        low, high = self._latent_seconds
        seconds = low + (high - low) * torch.rand(count, generator=self.rng, device=self.device)
        self._latent_left[mask] = (seconds / self.step_dt).round().long().clamp_min(1)

    @staticmethod
    def _checked_schedule(schedule, known):
        """`reward_schedule`: from step `start`, over `steps` steps, the reward weights named in `to` go in a straight
        line from the config's to these. None: no schedule."""
        if not schedule:
            return None
        schedule = dict(schedule)
        if set(schedule) != {'start', 'steps', 'to'}:
            raise ValueError(f'reward_schedule needs start, steps and to, and nothing else; got {sorted(schedule)}')
        unknown = set(schedule['to']) - set(known)
        if unknown:
            raise ValueError(f'reward_schedule: unknown reward terms {sorted(unknown)}; known: {sorted(known)}')
        if int(schedule['steps']) <= 0:
            raise ValueError(f"reward_schedule: steps must be 1 or more, got {schedule['steps']}")
        return {'start': int(schedule['start']), 'steps': int(schedule['steps']), 'to': {k: float(v) for k, v in schedule['to'].items()}}

    def reward_weights(self):
        """The reward weights at this step: the config's, moved along `reward_schedule`."""
        weights = dict(self._base_weights)
        if self._schedule:
            share = min(1.0, max(0.0, (self._steps - self._schedule['start']) / self._schedule['steps']))
            for term, end in self._schedule['to'].items():
                weights[term] += share * (end - weights[term])
        return weights

    def assist_strength(self):
        """The helping pull on fallen players now, in weights of a player: `start`, fading to 0 over `steps`."""
        if self._assist_steps <= 0 or self._assist_start <= 0:
            return 0.0
        return self._assist_start * max(0.0, 1.0 - self._steps / self._assist_steps)

    def _windows(self):
        """(num_actors, window * 86) the discriminator windows of the players the policy plays."""
        return self.history[:, :self.controlled].reshape(self.num_actors, -1).clone()

    def _observations(self, groups):
        c = self.controlled
        self.game.remember()
        proprio = self._proprio(groups, self.players)                                            # (N, P, 465)
        parts = [proprio] + ([self.game.observe()] if self.game_obs else []) + ([self.latents] if self.latent_dim else [])
        obs = torch.nan_to_num(torch.cat(parts, dim=-1))[..., :self._reads]
        states = torch.cat([obs, torch.nan_to_num(self.game.privileged())], dim=-1)
        if self.both_feet is not None:
            self.both_feet.choose(obs)
            obs, states = self.both_feet.shown(obs), self.both_feet.shown(states)
        states = torch.cat([states[..., :self._now], states[..., self.obs_dim:]], dim=-1) if self._now < self.obs_dim else states
        if self.league is not None:
            self._away_obs = obs[:, c:]             # what the league's actors see at the next step
        if self.skills is not None:
            self._actor_obs = obs[:, :c].reshape(self.num_actors, self.obs_dim)     # what the frozen skills read at the next step
        return {'obs': obs[:, :c].reshape(self.num_actors, self.obs_dim), 'states': states[:, :c].reshape(self.num_actors, self.state_dim)}

    def _start_history(self, scenes, frames=None):
        """The discriminator windows of the scenes that just started: the clip frames behind a start on a clip,
        the start itself repeated otherwise. `frames`: every scene's `amp_frames()` now, if the caller has them."""
        frames = (self.game.amp_frames() if frames is None else frames)[scenes]                  # (n, P, 86)
        index = self.game.spawn_index[scenes]
        window = frames[:, :, None].expand(-1, -1, self.window, -1).clone()
        on_clip = index >= 0
        if on_clip.any():
            window[on_clip] = self.motion.windows_ending(index[on_clip], self.window).reshape(-1, self.window, self.frame_dim)
            window[:, :, -1] = frames
        self.history[scenes] = window

    def _count(self, out):
        c = self.controlled                     # the statistics are of the players the policy plays
        live = ~(out['restarted'] | out['respawned'])[:, None]
        down = out['down']
        pos = self.game.root_position()
        fell, got_up, self._prev_down, self._was_down = fall_events(pos[..., 2], self._prev_down, self._was_down,
                                                                    live.expand_as(down), self._down_height, self._up_height)
        fell, got_up, down = fell[:, :c], got_up[:, :c], down[:, :c]
        ball = self.game.ball_position()[:, None, :2] - pos[:, :c, :2]
        speed = self.game.root_velocity()[:, :c, :2]
        to_ball = (speed * ball / ball.norm(dim=-1, keepdim=True).clamp_min(1e-6)).sum(dim=-1)
        heading = self.game._headings()[:, :c]
        forward = heading.cos() * speed[..., 0] + heading.sin() * speed[..., 1]           # negative: it moves backwards
        if self._term_names is None:
            self._term_names = tuple(out['terms'])
        row = torch.stack([torch.as_tensor(float(self.num_actors), device=self.device), fell.sum(), (down & live).sum(), got_up.sum(),
                           out['goals'][:, 0].sum(), out['goals'][:, 1].sum(), out['restarted'].sum(), out['broken'].sum(),
                           out['ball_out'].sum(),
                           (speed.norm(dim=-1) * live).sum(), (to_ball * live).sum(), (forward * live).sum(),
                           *[out['terms'][name][:, :c].sum() for name in self._term_names]]).double()
        self._stats = row if self._stats is None else self._stats + row

    def pop_stats(self):
        """What happened since the last call: falls, time upright, get-ups, goals, the reward's terms."""
        if self._stats is None:
            return {'player_steps': 0}
        row, self._stats = self._stats.tolist(), None
        steps, falls, down, got_up, home, away, restarted, broken, balls_out, speed, to_ball, forward = row[:12]
        minutes = steps * self.step_dt / 60.0
        goals = home + away
        return {'goal_share': home / goals if goals else float('nan'), 'player_steps': int(steps), 'falls': int(falls), 'seconds_between_falls': steps * self.step_dt / falls if falls else float('inf'),
                'upright_seconds_per_fall': (steps - down) * self.step_dt / falls if falls else float('inf'),
                'upright_fraction': 1.0 - down / steps, 'get_ups': int(got_up), 'get_ups_per_minute': got_up / minutes,
                'goals': int(home), 'goals_conceded': int(away), 'goals_per_minute': home / (minutes / self.controlled),
                'scenes_restarted': int(restarted), 'scenes_broken': int(broken), 'balls_out': int(balls_out),
                'speed': speed / steps, 'speed_to_ball': to_ball / steps, 'speed_forward': forward / steps,
                'terms': {name: value / steps for name, value in zip(self._term_names, row[12:])}}

    def report_line(self, stats):
        if not stats.get('player_steps'):
            return 'g1 soccer: no steps yet'
        terms = ', '.join(f'{name} {value:+.4f}' for name, value in stats['terms'].items())
        share = f", goal share {100 * stats['goal_share']:.0f}%" if self.team_size and stats['goal_share'] == stats['goal_share'] else ''
        weights = self.reward_weights()
        now = '; weights now: ' + ', '.join(f'{term} {weights[term]:.4g}' for term in self._schedule['to']) if self._schedule else ''
        return (f"g1 soccer at step {self._steps}: {stats['upright_seconds_per_fall']:.1f} s upright between falls, upright "
                f"{100 * stats['upright_fraction']:.1f}% of steps, {stats['get_ups_per_minute']:.2f} get-ups a player-minute, "
                f"{stats['speed']:.2f} m/s over the ground, {stats['speed_forward']:+.2f} m/s forward, {stats['speed_to_ball']:.2f} m/s to the ball, "
                f"{stats['goals_per_minute']:.2f} goals a scene-minute{share}, {stats['balls_out']} balls out, {stats['scenes_broken']} scenes broken, "
                f"pull {self.assist_strength():.2f}; reward a step: {terms}{now}")
