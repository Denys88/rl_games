"""Self-play vecenv for dm_control BoxHead soccer on the GPU (MuJoCo Warp): `env_name: dmc_soccer_warp`.

The GPU twin of dmc_soccer_selfplay.SoccerSelfPlay. The policy input, the reward, the opponent modes, the
info keys and the next-step autoreset are the same, so a config or a checkpoint moves between the two by
changing `env_name`. The game itself is dmc_soccer_warp_sim.SoccerWarpSim instead of envpool; observations,
rewards and the opponents' actions stay on the device.

env_config keys: those of SoccerSelfPlay (team_size, opponent, league_*, the reward weights,
max_episode_steps, central_state, ball_potential_w, seed) and the game's own (pitch_scale, enable_field_box,
player_margin, kickoff_prob, kickoff_ball_radius, terminate_on_goal, time_limit, keep_aspect_ratio,
disable_walker_contacts), plus
  device: where the matches run (default cuda:0)
  pitch_grid: the pitch sizes per axis an episode draws from (default 8)
  physics: 'warp', or 'mujoco' for the CPU reference with `noslip_iterations` and `threads`

Infos other than `time_outs` are handed over as lazy arrays: they are read on the device only when something
converts them with numpy (the score meter at the end of a game, a PBT objective).
"""

import math

import gymnasium
import numpy as np
import torch

from rl_games.common.ivecenv import IVecEnv
from rl_games.envs.dmc_soccer_opponents import FrozenPolicy, OpponentLeague
from rl_games.envs.dmc_soccer_selfplay import NATIVE_ENV_ID, obs_keys
from rl_games.envs.dmc_soccer_warp_sim import ACTION_DIM, SoccerWarpSim

SIM_KEYS = ('pitch_scale', 'enable_field_box', 'player_margin', 'kickoff_prob', 'kickoff_ball_radius', 'terminate_on_goal',
            'time_limit', 'keep_aspect_ratio', 'disable_walker_contacts', 'pitch_grid', 'physics', 'noslip_iterations',
            'threads', 'nconmax', 'njmax', 'cuda_graph')


class LazyArray:
    """A device tensor that becomes a numpy array only when numpy asks for it."""

    def __init__(self, tensor):
        self.tensor = tensor

    def __array__(self, dtype=None, copy=None):
        array = self.tensor.detach().cpu().numpy()
        return array if dtype is None else array.astype(dtype)

    def __len__(self):
        return len(self.tensor)

    def __getitem__(self, index):
        return np.asarray(self)[index]

    # the player adds the scores up as they come
    def __add__(self, other):
        return np.asarray(self) + other

    __radd__ = __add__

    def __mul__(self, other):
        return np.asarray(self) * other

    __rmul__ = __mul__


def _steer_to(angle):
    # negative: steer > 0 turns the walker clockwise, which grows the bearing (see dmc_soccer_opponents)
    return (-2.0 * angle).clamp(-1, 1)


def chaser(obs_away, strength=1.0):
    """Chase the ball, kick when close. obs_away: {'ball_ego_position': (..., 3)}."""
    bx, by = obs_away['ball_ego_position'][..., 0], obs_away['ball_ego_position'][..., 1]
    angle, distance = torch.atan2(by, bx), torch.sqrt(bx * bx + by * by)
    roll = torch.where(angle.abs() < 0.6, -1.0, 0.0) * strength
    kick = torch.where(distance < 1.0, 1.0, 0.0)
    return torch.stack([roll, _steer_to(angle) * strength, kick], dim=-1)


def keeper(obs_away):
    """Sit between the own goal and the ball; clear when the ball is close."""
    bx, by = obs_away['ball_ego_position'][..., 0], obs_away['ball_ego_position'][..., 1]
    gx, gy = obs_away['team_goal_mid'][..., 0], obs_away['team_goal_mid'][..., 1]
    tx, ty = 0.6 * bx + 0.4 * gx, 0.6 * by + 0.4 * gy            # 60% of the way from the goal to the ball
    angle, distance = torch.atan2(ty, tx), torch.sqrt(tx * tx + ty * ty)
    roll = torch.where((angle.abs() < 0.6) & (distance > 0.5), -1.0, 0.0)
    kick = torch.where(torch.sqrt(bx * bx + by * by) < 1.2, 1.0, 0.0)
    return torch.stack([roll, _steer_to(angle), kick], dim=-1)


class TorchFrozenPolicy(FrozenPolicy):
    """FrozenPolicy with its weights on the env's device, acting on tensors."""

    def __init__(self, checkpoint_path, device):
        super().__init__(checkpoint_path)
        self.device = torch.device(device)
        move = lambda x: x.to(self.device)
        self.mean, self.var, self.mu_w, self.mu_b = move(self.mean), move(self.var), move(self.mu_w), move(self.mu_b)
        self.linears = [(move(w), move(b)) for w, b in self.linears]
        if self.rnn is not None:
            self.rnn.to(self.device)
            if self.layer_norm is not None:
                self.layer_norm = tuple(move(x) for x in self.layer_norm)

    @torch.no_grad()
    def act(self, obs, key=None):
        x = ((obs.float() - self.mean) / torch.sqrt(self.var + 1e-5)).clamp(-5, 5)
        if self.rnn is None:
            out = self._mlp(x)
        else:
            out = x if self.rnn_first else self._mlp(x)
            if self.concat_input:
                out = torch.cat([out, x], dim=1)
            state = self._states.get(key)
            if state is None or state[0].shape[1] != x.shape[0]:
                shape = (self.rnn.num_layers, x.shape[0], self.rnn.hidden_size)
                state = (torch.zeros(shape, device=self.device), torch.zeros(shape, device=self.device))
            out, self._states[key] = self.rnn(out[None], state)
            out = out[0]
            if self.layer_norm is not None:
                out = torch.nn.functional.layer_norm(out, out.shape[-1:], *self.layer_norm)
            if self.concat_output:
                out = torch.cat([out, x], dim=1)
            if self.rnn_first:
                out = self._mlp(out)
        return (out @ self.mu_w.T + self.mu_b).clamp(-1, 1)

    def reset(self, rows=None, key=None):
        state = self._states.get(key)
        if state is None:
            return
        if rows is None or len(rows) != state[0].shape[1]:
            del self._states[key]
            return
        for part in state:
            part[:, rows] = 0


class TorchOpponentLeague(OpponentLeague):
    """OpponentLeague on the env's device: the same opponent types, assignment and snapshot refresh; the
    random opponents draw from a torch generator."""

    def __init__(self, num_matches, device, seed=0, **kwargs):
        super().__init__(num_matches, **kwargs)
        self.device = torch.device(device)
        self.policy_class = lambda path: TorchFrozenPolicy(path, self.device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        assign = torch.as_tensor(self.assign, device=self.device)
        self.rows = [(assign == ti).nonzero().squeeze(1) for ti in range(len(self.types))]
        self._smart = {}                                 # the scripted teams of dmc_soccer_scripted, by type index

    def _net(self, name):
        net = self._latest if name == 'league_latest' else self._old
        return net or self._latest

    def _smart_team(self, key, team_size):
        from rl_games.envs.dmc_soccer_scripted import SmartTeam
        if key not in self._smart:
            self._smart[key] = SmartTeam(team_size)
        return self._smart[key]

    def _random(self, shape, scale):
        return (torch.rand(shape, generator=self.generator, device=self.device) * 2 - 1) * scale

    def episode_ended(self, done):
        for ti, name in enumerate(self.types):
            net = self._net(name) if name in self.LEAGUE_TYPES else None
            state = None if net is None else net._states.get(ti)
            if state is not None:
                ended = done[self.rows[ti]]
                net.reset(ended.repeat_interleave(state[0].shape[1] // len(ended)), key=ti)

    def snapshot_matches(self):
        mask = torch.zeros(len(self.assign), dtype=torch.bool, device=self.device)
        for ti, name in enumerate(self.types):
            if name in self.LEAGUE_TYPES and self._net(name) is not None:
                mask[self.rows[ti]] = True
        return mask

    def actions(self, obs_away, flat_obs_away):
        """obs_away: the away players' observations by key, (M, P_away, d) (the chaser and the keeper read
        'ball_ego_position' and 'team_goal_mid', the smart team the keys of dmc_soccer_scripted.NEEDS);
        flat_obs_away: their policy input, (M, P_away, obs_dim). Returns (M, P_away, act_dim)."""
        self._step += 1
        if (self._step - 1) % self.refresh_every == 0:
            self._refresh_league()
        m, pa = flat_obs_away.shape[:2]
        actions = torch.zeros(m, pa, self.act_dim, device=self.device)
        for ti, name in enumerate(self.types):
            rows = self.rows[ti]
            if rows.numel() == 0 or name == 'zero':
                continue
            shape = (rows.numel(), pa, self.act_dim)
            sub = {k: v[rows] for k, v in obs_away.items()}
            if name == 'random':
                a = self._random(shape, 1.0)
            elif name == 'random_weak':
                a = self._random(shape, 0.3)
            elif name == 'chaser':
                a = chaser(sub)
            elif name == 'chaser_weak':
                a = chaser(sub, strength=0.5)
            elif name == 'keeper':
                a = keeper(sub)
            elif name == 'smart':
                a = self._smart_team(ti, pa).act(sub)
            elif name in self.LEAGUE_TYPES:
                net = self._net(name)
                if net is None:                  # no checkpoint yet: weak random warmup
                    a = self._random(shape, 0.3)
                else:
                    a = net.act(flat_obs_away[rows].reshape(-1, flat_obs_away.shape[-1]), key=ti).reshape(shape)
            else:
                raise ValueError(f'unknown opponent type {name}')
            actions[rows] = a.to(actions.dtype)
        return actions


class SoccerWarp(IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        env_name = kwargs.pop('env_name', NATIVE_ENV_ID)
        if env_name != NATIVE_ENV_ID:
            raise ValueError(f'dmc_soccer_warp plays the BoxHead walker only ({NATIVE_ENV_ID}), got {env_name}')
        kwargs.pop('num_threads', None)          # an envpool option
        team_size = int(kwargs.pop('team_size', 2))
        self.goal_w_score, self.goal_w_concede = kwargs.pop('goal_w_score', 150.0), kwargs.pop('goal_w_concede', 0.0)
        self.vel_ball_w, self.vel_player_w = kwargs.pop('vel_ball_w', 0.5), kwargs.pop('vel_player_w', 0.25)
        self.time_w, self.team_chase = kwargs.pop('time_w', 0.05), kwargs.pop('team_chase', True)
        self.dense_anneal_steps, self.dense_floor = kwargs.pop('dense_anneal_steps', 0), kwargs.pop('dense_floor', 0.15)
        self._anneal_step = 0
        self.ball_potential_w = float(kwargs.pop('ball_potential_w', 0.0))
        self.potential_gamma = float(kwargs.pop('potential_gamma', 0.995))
        seed = kwargs.pop('seed', 0)
        self.max_steps = kwargs.pop('max_episode_steps', 600)
        central_state = kwargs.pop('central_state', False)
        if central_state not in (False, True, 'team', 'full', 'kind'):
            raise ValueError(f'central_state must be false, true, team, full or kind, got {central_state!r}')
        self.central_state = 'team' if central_state is True else central_state
        self.opponent = kwargs.pop('opponent', 'self')
        if self.opponent not in ('self', 'random', 'league'):
            raise ValueError(f'opponent must be self, random or league, got {self.opponent!r}')
        league_types, league_ckpt_dir = kwargs.pop('league_types', None), kwargs.pop('league_ckpt_dir', None)
        league_refresh = kwargs.pop('league_refresh', 500)
        self.team_size, self.players = team_size, 2 * team_size
        self.controlled = self.players if self.opponent == 'self' else team_size
        if num_actors % self.controlled:
            raise ValueError(f'num_actors={num_actors} must be a multiple of the controlled players per match={self.controlled}')
        self.num_matches = num_actors // self.controlled
        device = kwargs.pop('device', 'cuda:0')
        sim_kwargs = {k: kwargs.pop(k) for k in SIM_KEYS if k in kwargs}
        if kwargs:
            raise ValueError(f'dmc_soccer_warp does not know the env_config keys {sorted(kwargs)}')
        self.sim = SoccerWarpSim(self.num_matches, team_size=team_size, device=device, seed=seed,
                                 max_episode_steps=self.max_steps, **sim_kwargs)
        self.device = self.sim.device
        m, p = self.num_matches, self.players
        self._keys = obs_keys(p)
        first = self.sim.observe()
        self.obs_dim = sum(first[k].shape[-1] for k in self._keys) + team_size
        self.act_dim = ACTION_DIM
        slot = torch.arange(team_size, device=self.device).repeat(2)                     # home_i and away_i share a slot
        self._onehot = torch.nn.functional.one_hot(slot, team_size).float()[None].expand(m, p, team_size)
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (self.obs_dim,), dtype=np.float32)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (self.act_dim,), dtype=np.float32)

        zeros = lambda dtype=torch.float32: torch.zeros(m, dtype=dtype, device=self.device)
        self._goals, self._ret_goals, self._net_goals = zeros(), zeros(), zeros()
        self._spell_kickoff, self._new_episode, self._fresh = zeros(torch.bool), zeros(torch.bool), zeros(torch.bool)
        self._kickoff_spells, self._kickoff_net = zeros(), zeros()
        self._elapsed = zeros(torch.long)

        self.league = None
        if self.opponent == 'league':
            self.league = TorchOpponentLeague(m, self.device, seed=seed + 12345, types=league_types, ckpt_dir=league_ckpt_dir,
                                              refresh_every=league_refresh, act_dim=self.act_dim, obs_dim=self.obs_dim,
                                              rng=np.random.RandomState(seed + 12345))
        self._away_rng = torch.Generator(device=self.device)
        self._away_rng.manual_seed(int(seed) + 54321)
        kinds = OpponentLeague.DEFAULT_TYPES
        self._opponent_kind = torch.zeros(m, len(kinds), device=self.device)
        if self.league is not None:
            for match, ti in enumerate(self.league.assign):
                if self.league.types[ti] in kinds:
                    self._opponent_kind[match, kinds.index(self.league.types[ti])] = 1.0
        elif self.opponent == 'random':
            self._opponent_kind[:, kinds.index('random')] = 1.0
        views = {'full': p, 'kind': 1}.get(self.central_state, team_size)
        self.state_dim = views * self.obs_dim + len(kinds) + 1
        self.state_space = gymnasium.spaces.Box(-np.inf, np.inf, (self.state_dim,), dtype=np.float32)
        self.health_every = 2000    # steps between looks at the physics' health; problems are printed
        self._steps, self._reported = 0, {}
        self._obs = None            # the last observation dict, (M, P, d) per key
        self._flat_away = None
        self._phi = None

    # --- observations / rewards ----------------------------------------------------------------------------

    def _flatten(self, obs):
        """The policy input of the controlled rows, (M * controlled, obs_dim), match-major: `obs_keys` in
        order, then the within-team slot; non-finite values zeroed and all clipped to +/-1e3."""
        flat = torch.cat([obs[k] for k in self._keys] + [self._onehot], dim=-1).float()
        flat = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0).clamp_(-1e3, 1e3)
        self._flat_away = flat[:, self.controlled:]
        return flat[:, :self.controlled].reshape(self.num_matches * self.controlled, self.obs_dim)

    def _with_state(self, flat):
        """With `central_state`: {'obs', 'states'}, the states as SoccerSelfPlay._with_state builds them."""
        if not self.central_state:
            return flat
        m, ts, d = self.num_matches, self.team_size, self.obs_dim
        teams = self.controlled // ts
        view = flat.reshape(m, teams, ts, d)
        rows = m * self.controlled
        cols = [torch.roll(view, -shift, dims=2).reshape(rows, d) for shift in range(1 if self.central_state == 'kind' else ts)]
        if self.central_state == 'full':
            other = view.flip(1) if teams == 2 else self._flat_away[:, None]
            cols.append(other.reshape(m, teams, 1, ts * d).expand(m, teams, ts, ts * d).reshape(rows, ts * d))
        clock = (self._elapsed.float() / self.max_steps).repeat_interleave(self.controlled)[:, None]
        kind = self._opponent_kind.repeat_interleave(self.controlled, dim=0)
        return {'obs': flat, 'states': torch.cat(cols + [kind, clock], dim=1)}

    def _shaped_reward(self, obs, goal):
        """goal: (M, P), +1 for the scoring team's players and -1 for the others on a goal."""
        vel_ball = obs['stats_vel_ball_to_goal'][..., 0].clamp_min(0)      # one-sided ball progress
        vel_player = obs['stats_closest_vel_to_ball'][..., 0]
        if self.team_chase:                                                # the closest player's term, shared by its team
            vel_player = vel_player.reshape(-1, 2, self.team_size).sum(-1, keepdim=True).expand(-1, 2, self.team_size).reshape(-1, self.players)
        dense = 1.0
        if self.dense_anneal_steps > 0:
            dense = max(self.dense_floor, 1.0 - self._anneal_step / self.dense_anneal_steps)
        reward = (self.goal_w_score * goal.clamp_min(0) - self.goal_w_concede * (-goal).clamp_min(0)
                  + dense * self.vel_ball_w * vel_ball + dense * self.vel_player_w * vel_player - self.time_w)
        return reward[:, :self.controlled].float()

    def _potential(self, obs):
        distance = (obs['ball_ego_position'] - obs['opponent_goal_mid']).norm(dim=-1)
        return -self.ball_potential_w * torch.nan_to_num(distance, nan=0.0, posinf=0.0).clamp(0.0, 1e3)

    def _potential_reward(self, obs, terminated, done):
        phi_next = self._potential(obs)
        shaping = self.potential_gamma * torch.where(terminated[:, None], 0.0, phi_next) - self._phi
        shaping[self._fresh] = 0.0
        self._phi, self._fresh = phi_next, done.clone()
        return shaping

    # --- IVecEnv -------------------------------------------------------------------------------------------

    @torch.no_grad()
    def reset(self):
        self._obs = self.sim.reset()
        for tensor in (self._goals, self._net_goals, self._kickoff_spells, self._kickoff_net, self._elapsed):
            tensor.zero_()
        self._spell_kickoff = self.sim.kickoff_spawn.clone()
        self._new_episode[:] = False
        if self.ball_potential_w:
            self._phi = self._potential(self._obs)
            self._fresh[:] = False
        return self._with_state(self._flatten(self._obs))

    @torch.no_grad()
    def step(self, actions):
        m, c = self.num_matches, self.controlled
        acts = torch.as_tensor(actions, dtype=torch.float32, device=self.device).reshape(m, c, self.act_dim)
        if c < self.players:
            if self.league is not None:
                side = {k: v[:, c:] for k, v in self._obs.items()}
                away = self.league.actions(side, self._flat_away)
                # the matches that ended on the last step: this action answered their terminal observation
                if self._new_episode.any():
                    self.league.episode_ended(self._new_episode)
            else:
                away = torch.rand(m, self.players - c, self.act_dim, generator=self._away_rng, device=self.device) * 2 - 1
            acts = torch.cat([acts, away], dim=1)
        obs, goal, terminated, truncated = self.sim.step(acts.clamp(-1, 1))
        self._obs = obs
        self._steps += 1
        if self._steps % self.health_every == 0:
            self._check_health()
        self._anneal_step += 1
        done = terminated | truncated
        reward = self._shaped_reward(obs, goal)
        if self.ball_potential_w:
            reward = reward + self._potential_reward(obs, terminated, done)[:, :c].float()
        # the dense terms are velocity sensors: in a match whose physics blew up they are NaN or of any size
        reward = torch.where(self.sim.broken[:, None], 0.0, reward)

        home = goal[:, 0].float()                           # +1 when the home team scores, -1 when it concedes
        self._goals += home.abs() if self.opponent == 'self' else home.clamp_min(0)
        self._ret_goals = self._goals.clone()
        self._net_goals += home
        net_goals = self._net_goals.clone()
        decided = (home != 0) & self._spell_kickoff
        self._kickoff_spells += decided
        self._kickoff_net += home * decided
        kickoff_spells, kickoff_net = self._kickoff_spells.clone(), self._kickoff_net.clone()
        for tensor in (self._goals, self._net_goals, self._kickoff_spells, self._kickoff_net):
            tensor[done] = 0
        # a new spell starts where a goal left the game running and on the first observation of an episode;
        # the game says which of its spawns were kick-offs
        opened = ((home != 0) & ~done) | self._new_episode
        self._spell_kickoff = torch.where(opened, self.sim.kickoff_spawn, self._spell_kickoff)
        self._elapsed = torch.where(self._new_episode, 0, self._elapsed + 1)
        self._new_episode = done.clone()
        vs_snapshot = self.league.snapshot_matches() if self.league is not None else torch.zeros_like(done)

        per_row = lambda x: x.repeat_interleave(c)
        infos = {'time_outs': per_row(truncated), 'scores': LazyArray(per_row(self._ret_goals)),
                 'goal_diff': LazyArray(per_row(net_goals)), 'vs_snapshot': LazyArray(per_row(vs_snapshot)),
                 'kickoff_spells': LazyArray(per_row(kickoff_spells)), 'kickoff_goal_diff': LazyArray(per_row(kickoff_net))}
        return self._with_state(self._flatten(obs)), reward.reshape(m * c), per_row(done), infos

    def _check_health(self):
        """Print what the physics dropped or cut short since the last look; silent while all is well. Solves
        that stop at an iteration limit are common and harmless one at a time, so they are not printed."""
        report = self.sim.health()
        new = {k: v for k, v in report.items() if k not in ('iterations', 'ls_iterations')
               and v != (self._reported.get(k, 0) if k == 'diverged' else 0)}
        if new:
            print(f'WARNING: dmc_soccer_warp physics at step {self._steps}: {new} '
                  f'(diverged: matches cut short by a non-finite state, a running total; the others: matches that '
                  f'overflowed a buffer in the last {self.health_every} steps, see SoccerWarpSim.health)')
        self._reported = report

    def get_number_of_agents(self):
        return 1                    # independent actors sharing one policy

    def get_env_info(self):
        info = {'observation_space': self.observation_space, 'action_space': self.action_space, 'agents': 1,
                'autoreset_mode': 'next_step'}
        if self.central_state:
            info['state_space'] = self.state_space
        return info

    def get_env_state(self):
        state = {'anneal_step': self._anneal_step, 'away_rng': self._away_rng.get_state(), 'game_rng': self.sim.rng.get_state()}
        if self.league is not None:
            state['league_rng'] = self.league.rng.get_state()
            state['league_generator'] = self.league.generator.get_state()
        return state

    def set_env_state(self, env_state):
        if not env_state:
            return
        self._anneal_step = int(env_state.get('anneal_step', self._anneal_step))
        for key, generator in (('away_rng', self._away_rng), ('game_rng', self.sim.rng),
                               ('league_generator', self.league.generator if self.league is not None else None)):
            # a checkpoint of the envpool env carries numpy states under the same names: those are skipped
            if generator is not None and isinstance(env_state.get(key), torch.Tensor):
                generator.set_state(env_state[key])
        if self.league is not None and isinstance(env_state.get('league_rng'), tuple):
            self.league.rng.set_state(env_state['league_rng'])
