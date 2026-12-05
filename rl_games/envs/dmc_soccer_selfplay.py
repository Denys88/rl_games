"""Symmetric self-play vecenv adapter: envpool dm_control soccer -> rl_games.

Targets envpool's NATIVE soccer support (>= 1.2.7): `DmcSoccerBoxhead-v1`,
`DmcSoccerAnt-v1`, `DmcSoccerHumanoid-v1`. No fork is needed any more.

One envpool env is one match of `2 * team_size` players. This adapter exposes
every controlled player as an independent actor sharing ONE policy (symmetric
self-play): observations are egocentric and team-relative (team_goal_*,
opponent_goal_*, teammate_i_*, opponent_i_*), so the same policy plays both
home and away. rl_games sees num_actors = num_matches * controlled players.

Native envpool row contract (verified against envpool 1.2.7 and 1.2.8, see
docs/DMC_SOCCER_SELFPLAY.md):
  * every per-player array -- obs values AND the reward -- is batched over
    `num_envs * 2 * team_size` rows; `terminated`/`truncated` stay per-MATCH,
    one entry per env.
  * the rows come back grouped per env, `2 * team_size` contiguous rows per
    env, home team first; `info["players"]["env_id"]` labels each row and
    `info["env_id"]` labels each match row.
  * BUT the env blocks are returned in thread-completion order, NOT sorted:
    `info["env_id"]` is an arbitrary permutation that changes every step. The
    adapter re-sorts every batch back to env-major order so an rl_games row
    means the same match for the whole run (the trainer's per-row episode
    bookkeeping and RNN states require that). It flattens the features in
    arrival order and moves them as ONE array, plus the few raw keys it still
    reads (`_SHAPING_KEYS`, `_SCRIPTED_KEYS`); sorting the whole obs dict
    costs one scatter per key, about 45 of them.
  * actions, by contrast, are ALWAYS read in sorted env-major order when
    `env_id` is left at None -- envpool fills it with `arange(num_envs)`. So
    actions are written env-major and only the returned batch is permuted.

Reward shaping (the speed lever vs the sparse DeepMind setup):
    r = goal_w_score * max(player_reward, 0)         # scoring, concede unpunished
      + dense(t) * vel_ball_w   * max(vel_ball_to_goal, 0)   # one-sided ball progress
      + dense(t) * vel_player_w * team_chase                  # closest player, shared
      - time_w                                                # finish games
where dense(t) anneals 1 -> dense_floor over dense_anneal_steps env steps so
the goal term dominates once chase/dribble are bootstrapped. The dense terms
come straight from the env's stats observations. See docs/DMC_SOCCER_SELFPLAY.md
for the failure modes each piece of this prevents.

Optional, off by default (`ball_potential_w: 0`): a potential-based ball term
      + potential_gamma * phi(s') - phi(s)
with phi = -ball_potential_w * distance(ball, opponent goal). It telescopes
over an episode, so moving the ball back and forth earns nothing. It is not
annealed. See `_potential_reward`.
"""

import functools

import gymnasium
import numpy as np

from rl_games.common.ivecenv import IVecEnv

# envpool >= 1.2.7 registers soccer natively; boxhead is the 3-action walker
# the shipped config and the scripted opponents are written for.
NATIVE_ENV_ID = "DmcSoccerBoxhead-v1"

# per-player observation keys, in the upstream env's own order (see the
# `arena_keys` list and the walker/ball observables in envpool's soccer.cc).
# `_OTHER_SUFFIXES` is instantiated per teammate and per opponent: upstream
# names them teammate_{i}_* / opponent_{i}_*, so who is a teammate is carried
# by the key layout itself and needs no is_teammate flag.
_WALKER_KEYS = [
    "joints_pos", "joints_vel", "body_height", "end_effectors_pos",
    "world_zaxis", "sensors_velocimeter", "sensors_gyro",
    "sensors_accelerometer", "prev_action",
    "ball_ego_position", "ball_ego_linear_velocity",
    "ball_ego_angular_velocity",
]
_OTHER_SUFFIXES = (
    "ego_position", "ego_linear_velocity", "ego_end_effectors_pos",
    "ego_orientation", "end_effectors_pos",
)
_ARENA_KEYS = [
    "team_goal_back_right", "team_goal_mid", "team_goal_front_left",
    "field_front_left", "opponent_goal_back_left", "opponent_goal_mid",
    "opponent_goal_front_right", "field_back_right",
]

# raw keys the adapter reads besides the flat features: the dense-reward
# inputs, and what the scripted league opponents steer by
_SHAPING_KEYS = ("stats_vel_ball_to_goal", "stats_closest_vel_to_ball")
_SCRIPTED_KEYS = ("ball_ego_position", "team_goal_mid")
_POTENTIAL_KEYS = ("ball_ego_position", "opponent_goal_mid")
# what tells a kick-off from a random spawn: every player faces the centre
# spot, which lies halfway between the two goals
_KICKOFF_KEYS = ("team_goal_mid", "opponent_goal_mid")


@functools.lru_cache(maxsize=None)
def obs_keys(players):
    """Policy-input keys for a `players`-player match, in a fixed order.

    A player sees `team_size - 1` teammates and `team_size` opponents, so the
    key list -- and the flat obs width -- depends on team size.
    """
    team_size = players // 2
    keys = list(_WALKER_KEYS)
    for i in range(team_size - 1):
        keys += [f"teammate_{i}_{s}" for s in _OTHER_SUFFIXES]
    for i in range(team_size):
        keys += [f"opponent_{i}_{s}" for s in _OTHER_SUFFIXES]
    return tuple(keys + _ARENA_KEYS)


@functools.lru_cache(maxsize=None)
def _player_onehot(num_matches, players):
    # within-team player slot: home_i and away_i share an id, so home/away
    # symmetry -- and with it shared-policy self-play -- is preserved while
    # players can specialize into roles
    team_size = players // 2
    slot = np.tile(np.arange(team_size), 2)  # [0..ts-1, 0..ts-1]
    onehot = np.eye(team_size, dtype=np.float32)[slot]
    return np.broadcast_to(onehot[None], (num_matches, players, team_size))


@functools.lru_cache(maxsize=None)
def _slot_index(rows, players):
    # within-match slot of each returned row; env blocks are contiguous and
    # exactly `players` long, so the slot is just the row index modulo players
    return np.arange(rows, dtype=np.intp) % players


def match_order(env_id, num_matches):
    """Match played in every returned block, or None if already env-major.

    envpool hands the match blocks back in completion order; `env_id[b]` is
    the match in block `b`.
    """
    env_id = np.asarray(env_id)
    if env_id.shape[0] != num_matches:
        raise RuntimeError(
            f"envpool returned {env_id.shape[0]} matches, expected "
            f"{num_matches}: the adapter needs sync mode (batch_size == "
            f"num_envs); do not set batch_size/num_threads to make it async")
    if np.array_equal(env_id, np.arange(num_matches, dtype=env_id.dtype)):
        return None  # already env-major: the common single-thread case
    return env_id.astype(np.intp)


def sort_rows(env_id, num_matches, players):
    """Destination row of every returned per-player row, or None if sorted.

    Row `b * players + slot` of block `b` belongs at
    `env_id[b] * players + slot`.
    """
    order = match_order(env_id, num_matches)
    if order is None:
        return None
    rows = num_matches * players
    return np.repeat(order, players) * players + _slot_index(rows, players)


def sort_batch(obs, info, num_matches, players, *arrays):
    """Re-sort one envpool batch into env-major order.

    Returns (obs, *arrays) with per-player rows and per-match entries moved
    back to `env_id` order. An entry of `arrays` is treated as per-player
    when its length is `num_matches * players`, per-match otherwise.
    """
    env_id = np.asarray(info["env_id"])
    dest = sort_rows(env_id, num_matches, players)
    if dest is None:
        return (obs, *arrays)
    rows = num_matches * players
    env_dest = env_id.astype(np.intp)
    obs = {k: _scatter(v, dest) for k, v in obs.items()}
    out = [_scatter(a, dest if len(a) == rows else env_dest) for a in arrays]
    return (obs, *out)


def check_player_layout(info, num_matches, players):
    """Assert every match contributes `players` contiguous rows in env order."""
    players_env = np.asarray(info["players"]["env_id"])
    expected = np.repeat(np.asarray(info["env_id"]), players)
    assert players_env.shape[0] == num_matches * players and np.array_equal(
        players_env, expected), (
        "envpool returned an unexpected player layout: expected "
        f"{players} contiguous rows per match in env_id order, got "
        f"env_id={info['env_id']} players.env_id={players_env}")


def flatten_obs(obs, num_matches, players):
    """envpool dict obs -> (M, P, obs_dim) float32 policy input.

    The leading axis keeps the order of the rows given: env-major for a
    sorted batch (see `sort_batch`), envpool's block order for a raw one,
    which the adapter then moves with `match_order`. Every value is
    (M * P, 1, d) -- the middle axis is envpool's stack dim -- and is
    reshaped to (M, P, d).

    The one feature layout for training and the eval tools: `obs_keys` in
    order plus the within-team one-hot slot, NaN/inf zeroed and values
    clipped to +/-1e3 so diverged physics cannot leak into the obs
    normalizer (the clip is a normalizer guard, not a termination).
    """
    parts = [obs[k].reshape(num_matches, players, -1) for k in obs_keys(players)]
    parts.append(_player_onehot(num_matches, players))
    flat = np.concatenate(
        parts, axis=-1, dtype=np.float32, casting="same_kind")
    np.nan_to_num(flat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(flat, -1e3, 1e3, out=flat)
    return flat


class SoccerSelfPlay(IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        import envpool

        env_name = kwargs.pop("env_name", NATIVE_ENV_ID)
        team_size = int(kwargs.pop("team_size", 2))
        assert team_size >= 1, f"team_size must be >= 1, got {team_size}"
        # Asymmetric goal reward: punishing concedes teaches ball-avoidance
        # ("cowardice") in self-play — the policy can avoid -goal_w by never
        # touching the ball. Reward scoring, don't punish conceding.
        self.goal_w_score = kwargs.pop("goal_w_score", 150.0)
        self.goal_w_concede = kwargs.pop("goal_w_concede", 0.0)
        # Keep dense terms SMALL relative to the goal: scoring terminates the
        # episode, so a large dense stream makes *not finishing* optimal
        # (dribble-farming). goal_w must exceed the discounted dense stream.
        self.vel_ball_w = kwargs.pop("vel_ball_w", 0.5)
        self.vel_player_w = kwargs.pop("vel_player_w", 0.25)
        self.time_w = kwargs.pop("time_w", 0.05)  # per-step cost: finish games
        # team-level chase reward: share the closest player's vel-to-ball with
        # the whole team (one chaser is enough; teammate learns to position)
        self.team_chase = kwargs.pop("team_chase", True)
        # dense-shaping anneal: linearly decay the vel terms to `dense_floor`
        # over `dense_anneal_steps` env steps, so the goal reward grows
        # relatively and the policy shifts from the proxy to actual scoring.
        self.dense_anneal_steps = kwargs.pop("dense_anneal_steps", 0)
        self.dense_floor = kwargs.pop("dense_floor", 0.15)
        self._anneal_step = 0
        # potential-based ball term, reward units per metre of ball-to-goal
        # distance; 0 = off. potential_gamma must equal the trainer's gamma
        # for the term to telescope in the discounted return.
        self.ball_potential_w = float(kwargs.pop("ball_potential_w", 0.0))
        self.potential_gamma = float(kwargs.pop("potential_gamma", 0.995))
        seed = kwargs.pop("seed", 0)
        # episode cap: shorter than the env's own time_limit (45 s = 1800
        # steps at the 0.025 s control timestep) to recycle stale episodes
        max_steps = kwargs.pop("max_episode_steps", 600)
        # central_state: also return an input for a central value network
        # (`central_value_config`), wider than what the policy sees; see
        # `_with_state`. "team" (or True): the row's own and its teammates'
        # observations; "full": also the opponents', so all players' views;
        # "kind": the row's own observation only. All three end with the
        # opponent's kind and the clock, which the policy cannot see
        central_state = kwargs.pop("central_state", False)
        assert central_state in (False, True, "team", "full", "kind"), (
            f"central_state must be false, true, team, full or kind, got "
            f"{central_state!r}")
        self.central_state = "team" if central_state is True else central_state
        self.max_steps = max_steps
        # opponent curriculum: "self" = symmetric self-play (policy controls
        # all players); "random" = policy controls the home team only, away
        # acts randomly; "league" = away controlled by a mix of opponent types
        # (scripted + random + frozen past checkpoints) for robustness.
        self.opponent = kwargs.pop("opponent", "self")
        assert self.opponent in ("self", "random", "league"), (
            f"opponent must be self, random or league, got {self.opponent!r}")
        league_types = kwargs.pop("league_types", None)
        league_ckpt_dir = kwargs.pop("league_ckpt_dir", None)
        league_refresh = kwargs.pop("league_refresh", 500)
        # rl_games' num_actors is the TOTAL policy batch; each match holds
        # `controlled` of them.
        self.team_size = team_size
        self.players = 2 * team_size
        controlled = self.players if self.opponent == "self" else team_size
        assert num_actors % controlled == 0, (
            f"num_actors={num_actors} must be a multiple of "
            f"controlled players per match={controlled}")
        self.controlled = controlled
        self.num_matches = num_actors // controlled

        # everything still in kwargs is an envpool task option
        # (terminate_on_goal, time_limit, enable_field_box,
        # disable_walker_contacts, ...); max_num_players is NOT one of them --
        # envpool derives it as 2 * team_size and ignores any override.
        self.env = envpool.make_gymnasium(
            env_name, num_envs=self.num_matches, seed=seed,
            team_size=team_size, max_episode_steps=max_steps, **kwargs,
        )
        obs_space = self.env.observation_space
        self._keys = obs_keys(self.players)
        missing = [k for k in self._keys if k not in obs_space.spaces]
        assert not missing, (
            f"{env_name} does not expose {missing}: the adapter needs "
            f"envpool >= 1.2.7 native dm_control soccer (per-player obs, "
            f"teammate_i_*/opponent_i_* keys)")

        self.obs_dim = 0
        for k in self._keys:
            # native per-player space is (stack, d); there is no players axis
            self.obs_dim += int(np.prod(obs_space[k].shape))
        self.obs_dim += team_size  # one-hot slot, see flatten_obs
        self.act_dim = self.env.action_space.shape[-1]
        self.rows = self.num_matches * self.players

        self.observation_space = gymnasium.spaces.Box(
            -np.inf, np.inf, (self.obs_dim,), dtype=np.float32)
        self.action_space = gymnasium.spaces.Box(
            -1.0, 1.0, (self.act_dim,), dtype=np.float32)

        # episode goal-diff tracking (home perspective) for reporting
        self._goal_diff = np.zeros(self.num_matches, dtype=np.float32)
        self._ret_goal_diff = np.zeros(self.num_matches, dtype=np.float32)
        # the episode's signed result, home goals minus away goals
        self._net_goals = np.zeros(self.num_matches, dtype=np.float32)
        # a spell is the play from one spawn to the next goal. Whether each
        # match's current spell began with a kick-off, the matches whose next
        # observation opens a new episode, and the episode's kick-off spells
        # that ended in a goal: how many, and their signed sum
        self._spell_kickoff = np.zeros(self.num_matches, dtype=bool)
        self._new_episode = np.zeros(self.num_matches, dtype=bool)
        self._kickoff_spells = np.zeros(self.num_matches, dtype=np.float32)
        self._kickoff_net = np.zeros(self.num_matches, dtype=np.float32)

        self.league = None
        if self.opponent == "league":
            from rl_games.envs.dmc_soccer_opponents import OpponentLeague
            self.league = OpponentLeague(
                self.num_matches, types=league_types,
                ckpt_dir=league_ckpt_dir, refresh_every=league_refresh,
                act_dim=self.act_dim, obs_dim=self.obs_dim,
                rng=np.random.RandomState(seed + 12345))
        self._away_rng = np.random.RandomState(seed + 54321)
        # for the central state: the kind of opponent each match plays, one-hot
        # over the league's vocabulary (a self-play match is none of them), and
        # the steps the episode has run
        from rl_games.envs.dmc_soccer_opponents import OpponentLeague as _League
        kinds = _League.DEFAULT_TYPES
        self._opponent_kind = np.zeros(
            (self.num_matches, len(kinds)), dtype=np.float32)
        if self.league is not None:
            for match, ti in enumerate(self.league.assign):
                name = self.league.types[ti]
                if name in kinds:
                    self._opponent_kind[match, kinds.index(name)] = 1.0
        elif self.opponent == "random":
            self._opponent_kind[:, kinds.index("random")] = 1.0
        self._elapsed = np.zeros(self.num_matches, dtype=np.int64)
        views = {"full": self.players, "kind": 1}.get(
            self.central_state, self.team_size)
        self.state_dim = views * self.obs_dim + len(kinds) + 1
        self.state_space = gymnasium.spaces.Box(
            -np.inf, np.inf, (self.state_dim,), dtype=np.float32)
        self._side_keys = tuple(dict.fromkeys(
            _SHAPING_KEYS + _KICKOFF_KEYS
            + (_SCRIPTED_KEYS if self.league is not None else ())
            + (_POTENTIAL_KEYS if self.ball_potential_w else ())))
        self._side_obs = None  # the last batch's raw side keys, env-major
        self._phi = None  # ball potential of the last observation, (M, P)
        # matches that ended on the last step: their next step is the
        # autoreset step, which opens a new episode and is not a transition
        self._fresh = np.zeros(self.num_matches, dtype=bool)

    # --- observations / rewards ---------------------------------------------

    def _flatten_obs(self, obs, order=None):
        """Flat policy input of the controlled rows, env-major.

        `order` is `match_order` of the batch `obs` came in; None when its
        rows are already env-major.
        """
        flat = _by_match(
            flatten_obs(obs, self.num_matches, self.players), order)
        self._flat_away = flat[:, self.controlled:]  # for league opponents
        # home players come first; only they are controlled outside "self"
        flat = flat[:, :self.controlled]
        return flat.reshape(self.num_matches * self.controlled, self.obs_dim)

    def _side(self, obs, order):
        """The raw keys read besides the flat features, (M, P, d), env-major."""
        return {
            k: _by_match(
                obs[k].reshape(self.num_matches, self.players, -1), order)
            for k in self._side_keys}

    def _is_kickoff(self, side):
        """(M,) bool: the spawn this observation shows is a kick-off: every
        player faces the centre spot (measured to 1e-15 rad), where a random
        spawn turns each one to a uniform heading. The ball does not serve:
        after a goal it is first seen up to 0.7 m off the spot."""
        own, other = (side[k][..., :2] for k in _KICKOFF_KEYS)
        spot = (own + other) / 2  # (M, P, 2), in each player's frame
        bearing = np.arctan2(spot[..., 1], spot[..., 0])
        return (np.abs(bearing) < 1e-6).all(axis=1)

    def _with_state(self, flat):
        """The policy input, or with `central_state` {"obs", "states"}: per row
        the player's own observation, its teammates' (in slot order after its
        own), with "full" the opponents' as well (in their slot order), then
        the opponent's kind and the episode's clock in [0, 1] ("kind": the row's
        own observation and those two only). A value network
        on it knows what the policy has to guess: against a snapshot the same
        position is worth less than against an idle team. The row's own
        observation always comes first, so the critic knows whose value it is
        asked for and what that actor sees."""
        if not self.central_state:
            return flat
        m, ts, d = self.num_matches, self.team_size, self.obs_dim
        teams = self.controlled // ts
        view = flat.reshape(m, teams, ts, d)
        own_only = self.central_state == "kind"
        parts = [np.roll(view, -shift, axis=2)
                 for shift in range(1 if own_only else ts)]
        rows = m * self.controlled
        cols = [p.reshape(rows, d) for p in parts]
        if self.central_state == "full":
            # the other team's observations: controlled rows too in self-play,
            # the league's or the random opponent's inputs otherwise
            other = view[:, ::-1] if teams == 2 else self._flat_away[:, None]
            other = np.broadcast_to(
                other.reshape(m, teams, 1, ts * d), (m, teams, ts, ts * d))
            cols.append(other.reshape(rows, ts * d))
        clock = (self._elapsed / self.max_steps).astype(np.float32)
        states = np.concatenate(
            cols + [np.repeat(self._opponent_kind, self.controlled, axis=0),
                    np.repeat(clock, self.controlled)[:, None]], axis=1)
        return {"obs": flat, "states": states}

    def _away_obs_dict(self, obs):
        ts = self.controlled
        return {
            k: obs[k].reshape(self.num_matches, self.players, -1)[:, ts:]
            for k in ("ball_ego_position", "team_goal_mid")
        }

    def _shaped_reward(self, obs, reward):
        # native envpool returns the per-player reward directly: 0 except on
        # a goal, where it is +1 for the scoring team and -1 for the other
        # (upstream soccer.cc: `rewards[player] = team == scoring_team ? 1 : -1`).
        per_player_reward = reward.reshape(self.num_matches, self.players)
        vel_ball = obs["stats_vel_ball_to_goal"].reshape(
            self.num_matches, self.players)
        # copied: the team-chase broadcast below writes into it, and the
        # reshape is a view of the env's obs dict
        vel_player = obs["stats_closest_vel_to_ball"].reshape(
            self.num_matches, self.players).copy()
        # one-sided ball progress: reward pushing the ball toward the opponent
        # goal, but DON'T punish when the opponent pushes it toward ours —
        # uncontrollable negatives teach avoidance.
        vel_ball = np.maximum(vel_ball, 0)
        if self.team_chase:
            # team-level chase: one player near the ball is enough. Broadcast
            # the closest player's vel-to-ball to the whole team so the other
            # player is free to position instead of also chasing.
            ts = self.team_size
            for lo, hi in ((0, ts), (ts, self.players)):
                team = vel_player[:, lo:hi]
                # closest player holds the only nonzero entry (others are 0);
                # upstream zeroes stats_closest_vel_to_ball for every player
                # that is not its team's nearest to the ball
                shared = team.sum(axis=1, keepdims=True)
                vel_player[:, lo:hi] = shared
        dense = 1.0
        if self.dense_anneal_steps > 0:
            dense = max(self.dense_floor,
                        1.0 - self._anneal_step / self.dense_anneal_steps)
        rew = (self.goal_w_score * np.maximum(per_player_reward, 0)
               - self.goal_w_concede * np.maximum(-per_player_reward, 0)
               + dense * self.vel_ball_w * vel_ball
               + dense * self.vel_player_w * vel_player
               - self.time_w)
        rew = rew[:, :self.controlled]
        batch = self.num_matches * self.controlled
        return rew.reshape(batch).astype(np.float32), per_player_reward

    def _potential(self, side):
        """phi = -w * distance(ball, opponent goal) per player, (M, P).

        Both keys are in the player's own egocentric frame, so the norm of
        their difference is the true distance; its change per step matches
        `stats_vel_ball_to_goal * dt` (checked on envpool 1.2.8).
        """
        dist = np.linalg.norm(
            side["ball_ego_position"] - side["opponent_goal_mid"], axis=-1)
        # same guard as the features: diverged physics must not reach the reward
        dist = np.clip(np.nan_to_num(dist, nan=0.0, posinf=0.0), 0.0, 1e3)
        return -self.ball_potential_w * dist

    def _potential_reward(self, terminated, done):
        """potential_gamma * phi(s') - phi(s) for every player, (M, P).

        phi(s') is 0 when the match TERMINATED (a goal with
        terminate_on_goal): there is no next state. At a time-out it keeps
        its value, because the trainer bootstraps that row from V(s'). With
        terminate_on_goal off a goal re-kicks off inside the episode and the
        jump of the ball is paid like any other move: the scoring team gives
        back what it earned on the way to the goal, so only the goal reward
        remains. The autoreset step pays 0.
        """
        phi_next = self._potential(self._side_obs)
        target = np.where(terminated[:, None], 0.0, phi_next)
        shaping = self.potential_gamma * target - self._phi
        shaping[self._fresh] = 0.0
        self._phi = phi_next
        self._fresh = done.copy()
        return shaping

    # --- IVecEnv -------------------------------------------------------------

    def reset(self):
        obs, info = self.env.reset()
        # validate the block layout once: every env contributes exactly
        # `players` contiguous rows, in `info["env_id"]` order
        check_player_layout(info, self.num_matches, self.players)
        order = match_order(info["env_id"], self.num_matches)
        self._goal_diff[:] = 0
        self._side_obs = self._side(obs, order)
        self._spell_kickoff = self._is_kickoff(self._side_obs)
        self._new_episode[:] = False
        self._net_goals[:] = self._kickoff_spells[:] = self._kickoff_net[:] = 0
        if self.ball_potential_w:
            self._phi = self._potential(self._side_obs)
            self._fresh[:] = False
        self._elapsed[:] = 0
        return self._with_state(self._flatten_obs(obs, order))

    def step(self, actions):
        # actions are written env-major: envpool reads them against
        # arange(num_envs), independent of the order the last batch arrived in
        acts = np.asarray(actions, dtype=np.float64).reshape(
            self.num_matches, self.controlled, self.act_dim)
        if self.controlled < self.players:
            if self.league is not None and self._side_obs is not None:
                away = self.league.actions(
                    self._away_obs_dict(self._side_obs), self._flat_away)
                # matches that ended on the last step: this action answered
                # their terminal observation, and envpool now resets them.
                # Opponents with memory start the new episode without a past.
                if self._new_episode.any():
                    self.league.episode_ended(self._new_episode)
            else:
                away = self._away_rng.uniform(
                    -1, 1,
                    (self.num_matches, self.players - self.controlled,
                     self.act_dim))
            acts = np.concatenate([acts, away], axis=1)
        obs, reward, terminated, truncated, info = self.env.step(
            acts.reshape(self.rows, self.act_dim))
        order = match_order(info["env_id"], self.num_matches)
        flat_obs = self._flatten_obs(obs, order)
        self._side_obs = self._side(obs, order)
        reward = _by_match(
            reward.reshape(self.num_matches, self.players), order)
        terminated = _by_match(terminated, order)
        truncated = _by_match(truncated, order)
        self._anneal_step += 1
        done = terminated | truncated  # (M,)

        rew, per_player_reward = self._shaped_reward(self._side_obs, reward)
        if self.ball_potential_w:
            shaping = self._potential_reward(terminated, done)
            rew += shaping[:, :self.controlled].reshape(-1).astype(np.float32)

        # Progress metric: in self-play the goal-diff averages ~0, so report
        # GOALS per episode — any side for "self", home-only for "random"
        # (where away goals are just noise). per_player_reward[:, 0] is a home
        # player: +1 when home scores, -1 when it concedes.
        if self.opponent == "self":
            self._goal_diff += np.abs(per_player_reward[:, 0])
        else:
            self._goal_diff += np.maximum(per_player_reward[:, 0], 0)
        self._ret_goal_diff[:] = self._goal_diff
        self._goal_diff *= 1 - done
        # `goal_diff` is signed in every mode: against opponents that all
        # policies share it ranks them even when their shaped rewards differ
        self._net_goals += per_player_reward[:, 0]
        net_goals = self._net_goals.copy()
        self._net_goals *= 1 - done
        vs_snapshot = (self.league.snapshot_matches() if self.league is not None
                       else np.zeros(self.num_matches, dtype=bool))
        # goals that end a spell begun with a kick-off, counted apart: their
        # mean result does not depend on how many spawns a game holds or on
        # the share of kick-offs among them (`kickoff_prob`)
        goal = per_player_reward[:, 0]
        decided = (goal != 0) & self._spell_kickoff
        self._kickoff_spells += decided
        self._kickoff_net += goal * decided
        kickoff_spells = self._kickoff_spells.copy()
        kickoff_net = self._kickoff_net.copy()
        self._kickoff_spells *= 1 - done
        self._kickoff_net *= 1 - done
        # a new spell starts where a goal left the game running (this
        # observation already shows the respawn) and on the first observation
        # of a new episode
        opened = ((goal != 0) & ~done) | self._new_episode
        if opened.any():
            self._spell_kickoff[opened] = self._is_kickoff(
                self._side_obs)[opened]
        # the clock restarts with the first observation of a new episode
        self._elapsed = np.where(self._new_episode, 0, self._elapsed + 1)
        self._new_episode = done.copy()

        # rows are match-major, player-minor (row = match * controlled +
        # player), so repeating each match's done per player keeps the
        # trainer's per-row autoreset mask aligned with the obs rows.
        # Termination is per MATCH, not per player: a goal ends the match for
        # everyone, so every row of a match shares its done flag.
        done_p = np.repeat(done, self.controlled)
        info_out = {
            "time_outs": np.repeat(truncated, self.controlled),
            "scores": np.repeat(self._ret_goal_diff, self.controlled),
            "goal_diff": np.repeat(net_goals, self.controlled),
            "vs_snapshot": np.repeat(vs_snapshot, self.controlled),
            "kickoff_spells": np.repeat(kickoff_spells, self.controlled),
            "kickoff_goal_diff": np.repeat(kickoff_net, self.controlled),
        }
        # envpool resets on the NEXT step: the obs returned with done=True is
        # the terminal obs; the following step() ignores its action and
        # returns the new episode's first obs with a zero reward. That row is
        # not a transition -- the trainer drops it via the next_step mask.
        return self._with_state(flat_obs), rew, done_p, info_out

    def get_number_of_agents(self):
        return 1  # independent actors, not rl_games' multi-agent path

    def get_env_info(self):
        info = {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "agents": 1,
            "autoreset_mode": "next_step",  # see step(): reset-step rows are masked
        }
        if self.central_state:
            info["state_space"] = self.state_space
        return info

    def get_env_state(self):
        # resume state: the dense anneal and the opponent RNGs live in this
        # process, not in the model -- without them a resumed run restarts
        # dense(t) at 1.0 (6.7x the floor on the shipped config)
        state = {
            "anneal_step": self._anneal_step,
            "away_rng": self._away_rng.get_state(),
        }
        if self.league is not None:
            state["league_rng"] = self.league.rng.get_state()
        return state

    def set_env_state(self, env_state):
        # older checkpoints carry env_state None or lack keys: keep defaults
        if not env_state:
            return
        self._anneal_step = int(env_state.get("anneal_step", self._anneal_step))
        away_rng = env_state.get("away_rng")
        if away_rng is not None:
            self._away_rng.set_state(away_rng)
        league_rng = env_state.get("league_rng")
        if league_rng is not None and self.league is not None:
            self.league.rng.set_state(league_rng)


def snapshot_goal_difference(infos, done_indices, num_agents, algo):
    """PBT objective (`pbt.objective_fn`): the goal difference of each finished
    game against a frozen snapshot of the population.

    Members of a population that mutates the shaping weights earn rewards on
    different scales, so reward cannot rank them. They do share the snapshot
    pool, so the signed result against it can. Games against the scripted and
    random teams do not count: returned as (values, the done indices that
    count), the form rl_games.common.pbt.objectives.game_score uses.
    """
    values = np.asarray(infos["goal_diff"], dtype=np.float64)
    return values, _snapshot_games(infos, done_indices, num_agents)


def snapshot_kickoff_result(infos, done_indices, num_agents, algo):
    """PBT objective (`pbt.objective_fn`): the mean result of a kick-off in
    each finished game against a snapshot of the population, +1 for a goal
    scored and -1 for one conceded: twice the share of kick-off goals, minus 1.

    The goal difference of a game grows with the number of spawns it holds,
    and random spawns are decided faster than kick-offs. Members that mix the
    two in different proportions (`kickoff_prob`) would be ranked by their mix.
    This rate counts only the spells that began with a kick-off, so it ranks
    them on the same play. A game without a decided kick-off is NaN, which PBT
    leaves out.
    """
    spells = np.asarray(infos["kickoff_spells"], dtype=np.float64)
    net = np.asarray(infos["kickoff_goal_diff"], dtype=np.float64)
    values = np.full(spells.shape, np.nan)
    np.divide(net, spells, out=values, where=spells > 0)
    return values, _snapshot_games(infos, done_indices, num_agents)


def snapshot_balanced_result(infos, done_indices, num_agents, algo):
    """PBT objective (`pbt.objective_fn`): the mean result of a kick-off and
    the mean result of a random spawn (+1 a goal scored, -1 one conceded) in
    each finished game against a snapshot of the population, averaged.

    Both halves are rates, so neither a member's own share of kick-offs
    (`kickoff_prob`) nor the faster pace of random spawns moves the value, and
    play from both kinds of start counts the same. A game that decided only
    one kind is NaN, which PBT leaves out. Needs `opponent: league`, where
    `scores` counts the home goals.
    """
    goals_for = np.asarray(infos["scores"], dtype=np.float64)
    net = np.asarray(infos["goal_diff"], dtype=np.float64)
    kick_spells = np.asarray(infos["kickoff_spells"], dtype=np.float64)
    kick_net = np.asarray(infos["kickoff_goal_diff"], dtype=np.float64)
    spells = 2 * goals_for - net  # goals for plus goals against
    random_spells = spells - kick_spells
    both = (kick_spells > 0) & (random_spells > 0)
    values = np.full(net.shape, np.nan)
    values[both] = 0.5 * (kick_net[both] / kick_spells[both]
                          + (net - kick_net)[both] / random_spells[both])
    return values, _snapshot_games(infos, done_indices, num_agents)


def _snapshot_games(infos, done_indices, num_agents):
    """The done indices of the finished games played against a snapshot."""
    snapshot = np.asarray(infos["vs_snapshot"], dtype=bool)
    done = (done_indices.cpu().numpy() if hasattr(done_indices, "cpu")
            else np.asarray(done_indices)).reshape(-1)
    return done[snapshot[done // max(1, int(num_agents))]]


def _scatter(array, dest):
    out = np.empty_like(array)
    out[dest] = array
    return out


def _by_match(array, order):
    """Move the per-match blocks of `array` (leading axis) to env-major order."""
    return array if order is None else _scatter(array, order)
