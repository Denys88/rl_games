"""dm_control soccer self-play against envpool's native soccer contract.

Most tests run on a stub that reproduces the envpool >= 1.2.7 contract without
the physics: per-player rows (num_envs * 2 * team_size) for obs AND reward,
per-match terminated/truncated, `info["players"]["env_id"]` labelling the
rows, match blocks handed back in a rotating (non-sorted) order, and
next-step autoreset (terminal obs with done=True, the following step ignores
its action and returns the new episode's first obs with a zero reward).

The `real envpool` section at the bottom runs the same contract against the
installed envpool when it has native soccer, and is skipped otherwise.
"""
import os
import sys
import types

import gymnasium
import numpy as np
import pytest
import torch
import yaml

from rl_games.common import env_configurations
from rl_games.envs.dmc_soccer_opponents import OpponentLeague
from rl_games.envs.dmc_soccer_selfplay import (
    NATIVE_ENV_ID, SoccerSelfPlay, check_player_layout, flatten_obs, obs_keys,
    sort_batch, sort_rows)
from rl_games.envs import dmc_soccer_tools as tools

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAML = os.path.join(REPO, "rl_games/configs/dm_control/boxhead_soccer_2v2_selfplay.yaml")

PLAYERS = 4
TEAM = PLAYERS // 2
ACT = 3
# 3-D positions (the scripted opponents read x, y; the ball potential reads
# the distance to the opponent goal); every other key is 1-D
_DIMS = {k: 1 for k in obs_keys(PLAYERS)}
for _k in ("ball_ego_position", "team_goal_mid", "opponent_goal_mid"):
    _DIMS[_k] = 3
_STATS = ("stats_vel_ball_to_goal", "stats_closest_vel_to_ball")


class FakeNativeSoccer:
    """Deterministic stub of the native envpool soccer contract.

    Every per-player key holds 0.5 except joints_pos = match * 10 + player
    (row-order diagnostic) and joints_vel = episode step.
    stats_vel_ball_to_goal is 1 for every player, stats_closest_vel_to_ball
    is 1 for the first player of each team (upstream zeroes it for every
    player that is not its team's nearest to the ball).
    Episodes truncate at max_episode_steps; `goal_at` = {match: episode_step}
    scores a goal there for `scoring_team` (0 = home): reward +1 for that
    team's players, -1 for the other's, terminated=True (terminate_on_goal).
    A tuple of steps scores at each of them; with terminate_on_goal=False the
    game goes on after a goal, as in the continuing game.

    `rotate` shifts the order the match blocks are returned in by one place
    per step, reproducing envpool's thread-completion ordering.

    `per_match` = {key: one value or vector per match} overrides that key for
    every player of the match, to tell the matches apart in keys the adapter
    reads raw (shaping inputs, scripted-opponent inputs). A callable is given
    the per-match episode step and returns those values, for a key that
    changes during the episode.

    `per_player` = {key: callable} overrides that key with a value per player:
    the callable is given the per-match episode step and returns (matches,
    players, d). The team-play rewards read positions that differ by player.
    """

    def __init__(self, num_envs, seed=0, max_episode_steps=600, team_size=2,
                 goal_at=None, rotate=True, scoring_team=0, per_match=None,
                 per_player=None, **kwargs):
        self.num_envs = num_envs
        self.players = 2 * team_size
        self.team_size = team_size
        self.max_steps = max_episode_steps
        self.goal_at = goal_at or {}
        self.scoring_team = scoring_team  # 0 = home scores, 1 = away scores
        self.rotate = rotate
        self.per_match = per_match or {}
        self.per_player = per_player or {}
        self.kwargs = kwargs
        box = gymnasium.spaces.Box
        # native spaces are ONE player's: (stack, d), no players axis
        spaces = {k: box(-np.inf, np.inf, (1, d), np.float64)
                  for k, d in _DIMS.items()}
        for k in _STATS:
            spaces[k] = box(-np.inf, np.inf, (1,), np.float64)
        self.observation_space = gymnasium.spaces.Dict(spaces)
        self.action_space = box(-1.0, 1.0, (ACT,), np.float64)
        self.t = np.zeros(num_envs, dtype=np.int64)
        self.pending_reset = np.zeros(num_envs, dtype=bool)
        self.last_actions = None  # (num_envs, players, ACT), env-major
        self._shift = 0

    # --- row ordering --------------------------------------------------------

    def _env_order(self):
        return np.roll(np.arange(self.num_envs, dtype=np.int32), self._shift)

    def _pack(self, env_order, per_env_player, per_env):
        """env-major arrays -> the batch order envpool would return."""
        rows = np.concatenate([
            np.arange(e * self.players, (e + 1) * self.players)
            for e in env_order]) if self.num_envs else np.zeros(0, int)
        return ({k: v[rows] for k, v in per_env_player.items()},
                [a[env_order] for a in per_env], rows)

    def _obs(self):
        m, p = self.num_envs, self.players
        obs = {k: np.full((m * p, 1, d), 0.5) for k, d in _DIMS.items()}
        obs["joints_pos"] = (np.arange(m)[:, None] * 10
                             + np.arange(p)[None, :]).reshape(m * p, 1, 1).astype(float)
        obs["joints_vel"] = np.repeat(self.t, p).reshape(m * p, 1, 1).astype(float)
        obs["stats_vel_ball_to_goal"] = np.ones((m * p, 1))
        closest = np.zeros((m, p))
        closest[:, 0] = closest[:, self.team_size] = 1.0
        obs["stats_closest_vel_to_ball"] = closest.reshape(m * p, 1)
        for k, values in self.per_match.items():
            if callable(values):
                values = values(self.t)
            v = np.asarray(values, dtype=float).reshape(m, 1, -1)
            obs[k] = np.broadcast_to(v, (m, p, v.shape[-1])).reshape(
                obs[k].shape).copy()
        for k, values in self.per_player.items():
            obs[k] = np.asarray(values(self.t), dtype=float).reshape(
                obs[k].shape)
        return obs

    def _info(self, env_order):
        return {
            "env_id": env_order,
            "players": {"env_id": np.repeat(env_order, self.players)},
            "elapsed_step": self.t[env_order],
        }

    # --- gymnasium API -------------------------------------------------------

    def reset(self):
        self.t[:] = 0
        self.pending_reset[:] = False
        self._shift = 0
        order = self._env_order()
        obs, _, _ = self._pack(order, self._obs(), [])
        return obs, self._info(order)

    def step(self, actions):
        actions = np.asarray(actions)
        assert actions.shape == (self.num_envs * self.players, ACT), actions.shape
        # actions are env-major regardless of the batch order we return
        self.last_actions = actions.reshape(
            self.num_envs, self.players, ACT).copy()
        reward = np.zeros((self.num_envs, self.players), dtype=np.float32)
        term = np.zeros(self.num_envs, dtype=bool)
        trunc = np.zeros(self.num_envs, dtype=bool)
        for e in range(self.num_envs):
            if self.pending_reset[e]:  # reset step: action ignored, reward 0
                self.pending_reset[e] = False
                self.t[e] = 0
                continue
            self.t[e] += 1
            goals = self.goal_at.get(e, ())
            if self.t[e] in (goals if isinstance(goals, tuple) else (goals,)):
                sign = 1.0 if self.scoring_team == 0 else -1.0
                reward[e, :self.team_size] = sign
                reward[e, self.team_size:] = -sign
                term[e] = self.kwargs.get("terminate_on_goal", True)
            trunc[e] = self.t[e] >= self.max_steps
            self.pending_reset[e] = term[e] or trunc[e]
        if self.rotate:
            self._shift = (self._shift + 1) % max(self.num_envs, 1)
        order = self._env_order()
        obs, (rew, te, tr), _ = self._pack(
            order, self._obs(),
            [reward.reshape(-1, self.players), term, trunc])
        return (obs, rew.reshape(-1), te, tr, self._info(order))


@pytest.fixture
def fake_envpool(monkeypatch):
    mod = types.ModuleType("envpool")
    mod.made = []

    def make_gymnasium(env_name, num_envs, **kwargs):
        mod.made.append(env_name)
        return FakeNativeSoccer(num_envs, **kwargs)

    mod.make_gymnasium = make_gymnasium
    monkeypatch.setitem(sys.modules, "envpool", mod)
    return mod


def make_env(**kwargs):
    kwargs.setdefault("num_actors", 4)
    kwargs.setdefault("max_episode_steps", 50)
    return SoccerSelfPlay("dmc_soccer_selfplay", **kwargs)


# --- native row ordering -----------------------------------------------------

def test_sort_rows_is_identity_only_for_a_sorted_batch():
    assert sort_rows(np.array([0, 1, 2]), 3, 2) is None
    # match blocks returned as [2, 0, 1]: block 0 (match 2) lands at rows 4,5
    np.testing.assert_array_equal(
        sort_rows(np.array([2, 0, 1]), 3, 2), [4, 5, 0, 1, 2, 3])


def test_sort_batch_restores_env_major_rows_and_per_match_flags():
    # 3 matches x 2 players, returned as blocks [1, 2, 0]
    info = {"env_id": np.array([1, 2, 0]),
            "players": {"env_id": np.repeat([1, 2, 0], 2)}}
    check_player_layout(info, 3, 2)
    obs = {"k": np.array([10, 11, 20, 21, 0, 1])[:, None, None]}
    reward = np.array([10., 11., 20., 21., 0., 1.])
    term = np.array([False, True, False])  # match 1 no, match 2 yes, match 0 no
    obs, reward, term = sort_batch(obs, info, 3, 2, reward, term)
    np.testing.assert_array_equal(obs["k"].ravel(), [0, 1, 10, 11, 20, 21])
    np.testing.assert_array_equal(reward, [0, 1, 10, 11, 20, 21])
    np.testing.assert_array_equal(term, [False, False, True])  # match 2 done


def test_check_player_layout_rejects_a_non_block_player_batch():
    info = {"env_id": np.array([0, 1]),
            "players": {"env_id": np.array([0, 1, 0, 1])}}  # interleaved
    with pytest.raises(AssertionError, match="contiguous rows per match"):
        check_player_layout(info, 2, 2)


def test_rows_stay_env_major_across_rotating_batches(fake_envpool):
    env = make_env(num_actors=8, opponent="self", rotate=True)
    obs = env.reset()
    assert obs[:, 0].tolist() == [0, 1, 2, 3, 10, 11, 12, 13]
    for _ in range(5):
        obs, _, _, _ = env.step(np.zeros((8, ACT)))
        # unchanged row identity every step, despite the rotating block order
        assert obs[:, 0].tolist() == [0, 1, 2, 3, 10, 11, 12, 13]


def test_actions_are_written_env_major_not_in_batch_order(fake_envpool):
    env = make_env(num_actors=8, opponent="self", rotate=True)
    env.reset()
    for _ in range(4):
        a = np.arange(8 * ACT, dtype=float).reshape(8, ACT)
        env.step(a)
        # the stub records actions env-major; row r of the adapter must be
        # match r // players, player r % players
        np.testing.assert_array_equal(
            env.env.last_actions.reshape(8, ACT), a)


def test_shaping_inputs_stay_with_their_match_across_rotating_batches(
        fake_envpool):
    # the ball stands still in match 0 and moves toward the opponent goal at
    # 2 and 4 m/s in matches 1 and 2
    env = make_env(num_actors=12, opponent="self", rotate=True,
                   per_match={"stats_vel_ball_to_goal": [0.0, 2.0, 4.0]})
    env.reset()
    for _ in range(5):
        _, rew, _, _ = env.step(np.zeros((12, ACT)))
        # chase 0.25 * 1 - time 0.05, plus ball 0.5 * (0, 2, 4)
        np.testing.assert_allclose(
            rew, [0.2] * 4 + [1.2] * 4 + [2.2] * 4, rtol=1e-6)


def test_scripted_opponents_read_their_own_match_across_rotating_batches(
        fake_envpool):
    # the ball is to the left of every player in matches 0 and 2 and to the
    # right in match 1, so the away chasers steer -1, +1, -1 every step
    env = make_env(num_actors=6, opponent="league", league_types=["chaser"],
                   rotate=True, per_match={
                       "ball_ego_position": [[1, 1, 0], [1, -1, 0], [1, 1, 0]]})
    env.reset()
    for _ in range(5):
        env.step(np.zeros((6, ACT)))
        steer = env.env.last_actions[:, TEAM:, 1]
        assert steer.tolist() == [[-1, -1], [1, 1], [-1, -1]]


# --- autoreset contract ----------------------------------------------------

def test_declares_next_step_autoreset_on_the_single_agent_path(fake_envpool):
    info = make_env(num_actors=8, opponent="self").get_env_info()
    assert info["autoreset_mode"] == "next_step"
    assert info["agents"] == 1  # the trainer's multi-agent guard is not hit


def test_done_rows_align_with_player_rows(fake_envpool):
    # 3 matches x 2 controlled home players = 6 rows; match 1 scores at
    # episode step 2. The trainer masks row r on the step AFTER done[r], so
    # done must repeat per player in the same match-major, player-minor order
    # as the obs rows.
    env = make_env(num_actors=6, opponent="random", goal_at={1: 2},
                   max_episode_steps=10)
    obs = env.reset()
    assert obs[:, 0].tolist() == [0, 1, 10, 11, 20, 21]  # (match, player)
    a = np.zeros((6, ACT))
    _, _, done, _ = env.step(a)
    assert not done.any()

    obs, rew, done, info = env.step(a)  # terminal step for match 1
    assert done.tolist() == [False, False, True, True, False, False]
    assert obs[2:4, 1].tolist() == [2, 2]  # terminal obs, not a reset obs
    assert info["scores"][2:4].tolist() == [1, 1]
    # goal 150 + dense (0.5 * 1 ball + 0.25 * 1 shared chase) - 0.05 time
    np.testing.assert_allclose(rew[2:4], 150 + 0.5 + 0.25 - 0.05, rtol=1e-6)
    np.testing.assert_allclose(rew[[0, 1, 4, 5]], 0.5 + 0.25 - 0.05, rtol=1e-6)

    obs, rew, done, info = env.step(a)  # reset step for match 1
    assert not done.any()  # the row the mask (built from the previous done) drops
    assert obs[2:4, 1].tolist() == [0, 0]  # new episode's first obs
    assert obs[[0, 1, 4, 5], 1].tolist() == [3, 3, 3, 3]
    assert info["scores"][2:4].tolist() == [0, 0]


def test_time_outs_stay_with_their_match_across_rotating_batches(fake_envpool):
    # match 1 ends on a goal at step 2 of every episode. At step 5 it scores
    # again while matches 0 and 2 hit the 5-step cap: all three are done, and
    # only the capped ones are time-outs (the rows the trainer bootstraps)
    env = make_env(num_actors=6, opponent="random", goal_at={1: 2},
                   max_episode_steps=5, rotate=True)
    env.reset()
    a = np.zeros((6, ACT))
    for _ in range(4):
        env.step(a)
    _, _, done, info = env.step(a)
    assert done.all()
    assert info["time_outs"].tolist() == [True, True, False, False, True, True]


def test_away_goal_is_a_negative_home_reward_not_a_score(fake_envpool):
    # the away team scoring gives the home rows -1; goal_w_concede is 0 by
    # default, so it must not subtract from the shaped reward, and it must
    # not count toward `scores` when the away team is an opponent
    env = make_env(num_actors=2, opponent="random", goal_at={0: 1},
                   scoring_team=1, max_episode_steps=10)
    env.reset()
    _, rew, done, info = env.step(np.zeros((2, ACT)))
    assert done.tolist() == [True, True]
    np.testing.assert_allclose(rew, 0.5 + 0.25 - 0.05, rtol=1e-6)  # no -150
    assert info["scores"].tolist() == [0, 0]  # conceding is not a home goal


def test_goal_diff_counts_goals_for_and_against(fake_envpool):
    # `scores` reports home goals only; `goal_diff` is the signed result of
    # the episode, the yardstick for ranking policies on equal opponents
    won = make_env(num_actors=2, opponent="random", goal_at={0: 1},
                   scoring_team=0, max_episode_steps=10)
    won.reset()
    _, _, _, info = won.step(np.zeros((2, ACT)))
    assert info["goal_diff"].tolist() == [1, 1]
    assert not info["vs_snapshot"].any()  # a random opponent is no snapshot
    lost = make_env(num_actors=2, opponent="random", goal_at={0: 1},
                    scoring_team=1, max_episode_steps=10)
    lost.reset()
    _, _, done, info = lost.step(np.zeros((2, ACT)))
    assert done.all() and info["goal_diff"].tolist() == [-1, -1]
    _, _, _, info = lost.step(np.zeros((2, ACT)))  # the reset step
    assert info["goal_diff"].tolist() == [0, 0]  # a new episode starts level


def test_vs_snapshot_marks_only_matches_against_a_loaded_snapshot(
        fake_envpool, tmp_path):
    # 2 matches: match 0 plays the idle team, match 1 the newest snapshot
    env = make_env(num_actors=4, opponent="league",
                   league_types=["zero", "league_latest"],
                   league_ckpt_dir=str(tmp_path), league_refresh=1)
    env.reset()
    _, _, _, info = env.step(np.zeros((4, ACT)))
    # no snapshot yet: league_latest plays the weak-random warmup
    assert info["vs_snapshot"].tolist() == [False] * 4
    write_ckpt(str(tmp_path / "snap.pth"), scale=0.1, mtime=1000,
               obs_dim=env.obs_dim)
    _, _, _, info = env.step(np.zeros((4, ACT)))
    assert info["vs_snapshot"].tolist() == [False, False, True, True]


def test_snapshot_goal_difference_counts_only_finished_snapshot_games():
    # the PBT objective: every member plays the same snapshots, so the goal
    # difference against them ranks members whose shaped rewards differ
    from rl_games.envs.dmc_soccer_selfplay import snapshot_goal_difference
    infos = {"goal_diff": np.array([2., 2., -1., -1., 3., 3.]),
             "vs_snapshot": np.array([False, False, True, True, True, True])}
    done = torch.tensor([[0], [1], [2], [3]])  # matches 0 and 1 finished
    values, counted = snapshot_goal_difference(infos, done, 1, None)
    assert np.asarray(values).tolist() == [2, 2, -1, -1, 3, 3]
    assert np.asarray(counted).tolist() == [2, 3]


# goal mids as a player sees them: at a kick-off it faces the centre spot, the
# point halfway between the goals; after a random spawn the spot lies aside
OPPONENT_GOAL = [30.0, 0.0, 0.0]
OWN_GOAL_KICKOFF, OWN_GOAL_RANDOM = [-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]


def test_kickoff_spells_count_only_goals_after_a_kick_off(fake_envpool):
    # both matches score at step 2. Match 0 started from a kick-off, match 1
    # from a random spawn: only match 0's goal is a kick-off result
    env = make_env(num_actors=4, opponent="random", goal_at={0: 2, 1: 2},
                   max_episode_steps=10,
                   per_match={"opponent_goal_mid": [OPPONENT_GOAL] * 2,
                              "team_goal_mid": [OWN_GOAL_KICKOFF,
                                                OWN_GOAL_RANDOM]})
    env.reset()
    a = np.zeros((4, ACT))
    env.step(a)
    _, _, done, info = env.step(a)
    assert done.all()
    assert info["kickoff_spells"].tolist() == [1, 1, 0, 0]
    assert info["kickoff_goal_diff"].tolist() == [1, 1, 0, 0]
    assert info["goal_diff"].tolist() == [1, 1, 1, 1]
    # the next episode counts from zero, and its first spawn is read again
    for _ in range(3):  # the reset step, then steps 1 and 2
        _, _, done, info = env.step(a)
    assert done.all()
    assert info["kickoff_spells"].tolist() == [1, 1, 0, 0]


@pytest.mark.parametrize("scoring_team, sign", [(0, 1), (1, -1)])
def test_kickoff_spells_follow_each_respawn_of_a_continuing_game(
        fake_envpool, scoring_team, sign):
    # one match, goals at steps 2, 4 and 6 of a game that goes on after a
    # goal. The observation of a goal step shows the respawn: a kick-off at
    # the first spawn and after the second goal, a random spawn after the
    # first. So the first and third goals end kick-off spells and the second
    # ends a random-spawn spell.
    def own_goal(t):
        return np.where(np.isin(t, [0, 4])[:, None],
                        OWN_GOAL_KICKOFF, OWN_GOAL_RANDOM)

    env = make_env(num_actors=2, opponent="random", goal_at={0: (2, 4, 6)},
                   scoring_team=scoring_team, terminate_on_goal=False,
                   max_episode_steps=7,
                   per_match={"opponent_goal_mid": [OPPONENT_GOAL],
                              "team_goal_mid": own_goal})
    env.reset()
    a = np.zeros((2, ACT))
    for _ in range(7):
        _, _, done, info = env.step(a)
    assert done.all()
    assert info["goal_diff"].tolist() == [3 * sign] * 2
    assert info["kickoff_spells"].tolist() == [2, 2]
    assert info["kickoff_goal_diff"].tolist() == [2 * sign] * 2


def test_snapshot_kickoff_result_is_the_mean_kick_off_outcome():
    # +1 a goal for, -1 a goal against, averaged over the kick-offs a game
    # decided: it does not grow with the number of spawns in a game, so
    # members that mix kick-offs and random spawns differently stay comparable
    from rl_games.envs.dmc_soccer_selfplay import snapshot_kickoff_result
    infos = {
        "kickoff_goal_diff": np.array([2., 2., -1., -1., 0., 0., 1., 1.]),
        "kickoff_spells": np.array([4., 4., 1., 1., 0., 0., 2., 2.]),
        "vs_snapshot": np.array([False, False, True, True, True, True,
                                 True, True]),
    }
    done = torch.tensor([[0], [1], [2], [3], [4], [5]])
    values, counted = snapshot_kickoff_result(infos, done, 1, None)
    values = np.asarray(values)
    np.testing.assert_allclose(values[[0, 2, 6]], [0.5, -1.0, 0.5])
    assert np.isnan(values[4])  # no kick-off decided: PBT leaves the game out
    assert np.asarray(counted).tolist() == [2, 3, 4, 5]


def test_snapshot_balanced_result_averages_both_kinds_of_start():
    # half the mean result of the kick-offs a game decided, half that of its
    # random spawns: neither a member's share of kick-offs nor the faster
    # pace of random spawns moves it
    from rl_games.envs.dmc_soccer_selfplay import snapshot_balanced_result
    infos = {
        # goals for, and for minus against, per game
        "scores": np.array([3., 3., 1., 1., 2., 2., 0., 0.]),
        "goal_diff": np.array([2., 2., 1., 1., 2., 2., 0., 0.]),
        # of those, the spells that began with a kick-off
        "kickoff_spells": np.array([2., 2., 1., 1., 0., 0., 0., 0.]),
        "kickoff_goal_diff": np.array([0., 0., 1., 1., 0., 0., 0., 0.]),
        "vs_snapshot": np.array([True] * 6 + [False] * 2),
    }
    done = torch.tensor([[0], [1], [2], [3], [4], [5], [6], [7]])
    values, counted = snapshot_balanced_result(infos, done, 1, None)
    values = np.asarray(values)
    # game 0: 4 goals, 3 for and 1 against. Kick-offs: 2 decided, one each
    # way = 0. Random spawns: 2 decided, both for = +1. Average 0.5
    np.testing.assert_allclose(values[:2], 0.5)
    # game 1 decided no random spawn, game 2 no kick-off: left out by PBT
    assert np.isnan(values[2:6]).all()
    assert np.asarray(counted).tolist() == [0, 1, 2, 3, 4, 5]


# --- the critic's own input (central_state) -----------------------------------

def test_central_state_adds_the_teammates_view_the_opponent_and_the_clock(
        fake_envpool):
    # the policy sees one player's observation. With central_state the env
    # also returns a wider input for a central value network: that player's
    # observation, its teammate's, which kind of opponent the match is
    # against, and how far the episode has run
    from rl_games.envs.dmc_soccer_opponents import OpponentLeague
    env = make_env(num_actors=4, opponent="league",
                   league_types=["zero", "chaser"], central_state=True,
                   max_episode_steps=10)
    width = env.obs_dim
    kinds = len(OpponentLeague.DEFAULT_TYPES)
    assert env.get_env_info()["state_space"].shape == (2 * width + kinds + 1,)
    out = env.reset()
    assert set(out) == {"obs", "states"}
    obs, states = out["obs"], out["states"]
    assert obs.shape == (4, width) and states.shape == (4, 2 * width + kinds + 1)
    # rows 0 and 1 are the two players of match 0, rows 2 and 3 of match 1
    np.testing.assert_array_equal(states[:, :width], obs)
    np.testing.assert_array_equal(states[[0, 1, 2, 3], width:2 * width],
                                  obs[[1, 0, 3, 2]])
    kind = states[:, 2 * width:2 * width + kinds]
    zero = OpponentLeague.DEFAULT_TYPES.index("zero")
    chaser = OpponentLeague.DEFAULT_TYPES.index("chaser")
    assert kind.sum(axis=1).tolist() == [1, 1, 1, 1]
    assert kind[:, zero].tolist() == [1, 1, 0, 0]
    assert kind[:, chaser].tolist() == [0, 0, 1, 1]
    assert states[:, -1].tolist() == [0, 0, 0, 0]  # the clock at a reset
    a = np.zeros((4, ACT))
    for t in range(1, 4):
        out, _, _, _ = env.step(a)
        np.testing.assert_allclose(out["states"][:, -1], t / 10)
        np.testing.assert_array_equal(out["states"][:, :width], out["obs"])


def test_central_state_clock_restarts_with_the_episode(fake_envpool):
    # match 0 scores at step 2 and is reset by the following step: its clock
    # starts over with the new episode's first observation
    env = make_env(num_actors=4, opponent="random", goal_at={0: 2},
                   central_state=True, max_episode_steps=10)
    env.reset()
    a = np.zeros((4, ACT))
    clocks = [env.step(a)[0]["states"][:, -1].tolist() for _ in range(4)]
    np.testing.assert_allclose(clocks, [[0.1, 0.1, 0.1, 0.1],
                                        [0.2, 0.2, 0.2, 0.2],
                                        [0.0, 0.0, 0.3, 0.3],
                                        [0.1, 0.1, 0.4, 0.4]])
    # a random opponent is one of the kinds, a self-play match is none
    from rl_games.envs.dmc_soccer_opponents import OpponentLeague
    kinds = len(OpponentLeague.DEFAULT_TYPES)
    kind = env.reset()["states"][:, -1 - kinds:-1]
    assert kind[:, OpponentLeague.DEFAULT_TYPES.index("random")].all()
    both = make_env(num_actors=4, opponent="self", central_state=True)
    assert not both.reset()["states"][:, -1 - kinds:-1].any()


def test_central_state_full_adds_what_both_opponents_see(fake_envpool):
    # "full": the critic's input holds all four players' observations, the
    # row's own first, then its teammate's, then the two opponents', so it
    # knows what every actor on the pitch sees
    from rl_games.envs.dmc_soccer_opponents import OpponentLeague
    env = make_env(num_actors=4, opponent="league",
                   league_types=["zero", "chaser"], central_state="full",
                   max_episode_steps=10)
    width = env.obs_dim
    kinds = len(OpponentLeague.DEFAULT_TYPES)
    assert env.get_env_info()["state_space"].shape == (4 * width + kinds + 1,)
    out = env.reset()
    obs, states = out["obs"], out["states"]
    assert states.shape == (4, 4 * width + kinds + 1)
    np.testing.assert_array_equal(states[:, :width], obs)
    np.testing.assert_array_equal(states[:, width:2 * width], obs[[1, 0, 3, 2]])
    away = env._flat_away  # (matches, 2 away players, width)
    assert not np.array_equal(away[0, 0], obs[0])  # another player's view
    np.testing.assert_array_equal(
        states[:, 2 * width:4 * width],
        np.repeat(away.reshape(2, 2 * width), 2, axis=0))
    kind = states[:, 4 * width:4 * width + kinds]
    assert kind[:, OpponentLeague.DEFAULT_TYPES.index("zero")].tolist() == [1, 1, 0, 0]
    assert states[:, -1].tolist() == [0, 0, 0, 0]
    out, _, _, _ = env.step(np.zeros((4, ACT)))
    np.testing.assert_array_equal(
        out["states"][:, 2 * width:4 * width],
        np.repeat(env._flat_away.reshape(2, 2 * width), 2, axis=0))
    np.testing.assert_allclose(out["states"][:, -1], 0.1)
    # in self-play all four players are rows: each gets the other team's two
    both = make_env(num_actors=8, opponent="self", central_state="full")
    o = both.reset()
    s, ob = o["states"], o["obs"]  # rows 0..3: match 0's home 0, home 1, away 0, away 1
    np.testing.assert_array_equal(s[0, 2 * width:4 * width], np.concatenate([ob[2], ob[3]]))
    np.testing.assert_array_equal(s[1, 2 * width:4 * width], np.concatenate([ob[2], ob[3]]))
    np.testing.assert_array_equal(s[2, 2 * width:4 * width], np.concatenate([ob[0], ob[1]]))
    np.testing.assert_array_equal(s[6, 2 * width:4 * width], np.concatenate([ob[4], ob[5]]))


def test_central_state_kind_adds_only_the_opponent_kind_and_the_clock(fake_envpool):
    # "kind": the smallest wider input, the row's own observation plus what the
    # policy cannot see: which kind of opponent the match is against, and the clock
    from rl_games.envs.dmc_soccer_opponents import OpponentLeague
    env = make_env(num_actors=4, opponent="league",
                   league_types=["zero", "chaser"], central_state="kind",
                   max_episode_steps=10)
    width = env.obs_dim
    kinds = len(OpponentLeague.DEFAULT_TYPES)
    assert env.get_env_info()["state_space"].shape == (width + kinds + 1,)
    out = env.reset()
    obs, states = out["obs"], out["states"]
    assert states.shape == (4, width + kinds + 1)
    np.testing.assert_array_equal(states[:, :width], obs)
    kind = states[:, width:width + kinds]
    assert kind[:, OpponentLeague.DEFAULT_TYPES.index("zero")].tolist() == [1, 1, 0, 0]
    assert kind[:, OpponentLeague.DEFAULT_TYPES.index("chaser")].tolist() == [0, 0, 1, 1]
    out, _, _, _ = env.step(np.zeros((4, ACT)))
    np.testing.assert_array_equal(out["states"][:, :width], out["obs"])
    np.testing.assert_allclose(out["states"][:, -1], 0.1)


def test_central_state_true_is_the_team_state_and_unknown_values_fail(fake_envpool):
    from rl_games.envs.dmc_soccer_opponents import OpponentLeague
    kinds = len(OpponentLeague.DEFAULT_TYPES)
    for value in (True, "team"):
        env = make_env(num_actors=4, opponent="random", central_state=value)
        assert env.reset()["states"].shape == (4, 2 * env.obs_dim + kinds + 1)
    with pytest.raises(AssertionError, match="central_state"):
        make_env(num_actors=4, opponent="random", central_state="everything")


def test_without_central_state_the_observation_is_a_plain_array(fake_envpool):
    env = make_env(num_actors=4, opponent="random")
    assert isinstance(env.reset(), np.ndarray)
    assert isinstance(env.step(np.zeros((4, ACT)))[0], np.ndarray)
    assert "state_space" not in env.get_env_info()


def test_missing_native_keys_point_at_the_envpool_requirement(fake_envpool):
    # a build without the native per-player soccer keys must say so
    real = fake_envpool.make_gymnasium

    def crippled(env_name, num_envs, **kwargs):
        env = real(env_name, num_envs, **kwargs)
        env.observation_space.spaces.pop("opponent_0_ego_position")
        return env
    fake_envpool.make_gymnasium = crippled
    with pytest.raises(AssertionError, match=r"envpool >= 1\.2\.7"):
        make_env(num_actors=8, opponent="self")


def test_unknown_opponent_setting_is_rejected(fake_envpool):
    # "leauge" used to build a random-away env with no league and no message
    with pytest.raises(AssertionError, match="leauge"):
        make_env(num_actors=4, opponent="leauge")


def test_default_env_id_is_the_native_one(fake_envpool):
    make_env(num_actors=8, opponent="self")
    assert fake_envpool.made == [NATIVE_ENV_ID] == ["DmcSoccerBoxhead-v1"]


def test_team_size_drives_players_and_controlled_rows(fake_envpool):
    solo = make_env(num_actors=4, opponent="random", team_size=1)
    assert (solo.players, solo.team_size, solo.controlled, solo.num_matches) == (2, 1, 1, 4)
    duo = make_env(num_actors=4, opponent="random", team_size=2)
    assert (duo.players, duo.team_size, duo.controlled, duo.num_matches) == (4, 2, 2, 2)
    assert solo.obs_dim < duo.obs_dim  # one fewer opponent, no teammate keys


def test_task_options_reach_envpool(fake_envpool):
    env = make_env(num_actors=8, opponent="self", team_size=2,
                   terminate_on_goal=False, time_limit=30.0,
                   enable_field_box=True)
    assert env.env.kwargs["terminate_on_goal"] is False
    assert env.env.kwargs["time_limit"] == 30.0
    assert env.env.kwargs["enable_field_box"] is True
    assert env.env.team_size == 2  # team_size is forwarded, not a task option


# --- feature layout ------------------------------------------------------------

def test_obs_keys_follow_the_upstream_teammate_opponent_layout():
    solo = obs_keys(2)
    assert "teammate_0_ego_position" not in solo  # 1v1: no teammate
    assert "opponent_0_ego_position" in solo and "opponent_1_ego_position" not in solo
    duo = obs_keys(4)
    assert "teammate_0_ego_position" in duo
    assert {"opponent_0_ego_position", "opponent_1_ego_position"} <= set(duo)
    assert duo[-1] == "field_back_right" and duo[0] == "joints_pos"
    assert len(set(duo)) == len(duo)


def test_eval_tools_flatten_is_the_training_flatten(fake_envpool):
    assert tools.flatten_obs is flatten_obs
    env = make_env(num_actors=4, opponent="self")
    obs, info = env.env.reset()
    (obs,) = sort_batch(obs, info, env.num_matches, env.players)
    obs["joints_vel"] = obs["joints_vel"].copy()
    obs["joints_vel"][0, 0, 0] = np.nan
    obs["joints_vel"][1, 0, 0] = 5e3
    obs["joints_vel"][2, 0, 0] = -np.inf
    shared = flatten_obs(obs, env.num_matches, env.players)
    assert shared.shape == (1, PLAYERS, env.obs_dim) and shared.dtype == np.float32
    np.testing.assert_array_equal(env._flatten_obs(obs), shared.reshape(4, -1))
    assert shared[0, :3, 1].tolist() == [0.0, 1e3, 0.0]  # NaN/inf zeroed, clipped
    # within-team one-hot slot: home_i and away_i share an id
    assert shared[0, :, -TEAM:].tolist() == [[1, 0], [0, 1], [1, 0], [0, 1]]


def test_config_player_uses_the_vecenv_registry():
    # no env_creator in the registry entry: BasePlayer's default path
    # (create_env) raises KeyError; player.use_vecenv is what it reads
    assert "env_creator" not in env_configurations.configurations["dmc_soccer_selfplay"]
    with open(YAML) as f:
        cfg = yaml.safe_load(f)["params"]["config"]
    assert cfg["player"]["use_vecenv"] is True


def test_shipped_config_plays_on_the_device_it_trains_on():
    # the trainer reads `device`, the player `device_name` (default cuda): a
    # CPU config without it fails --play on a CPU-only torch build
    with open(YAML) as f:
        cfg = yaml.safe_load(f)["params"]["config"]
    assert cfg.get("device_name", "cuda") == cfg["device"]


def test_shipped_config_names_the_native_env(fake_envpool):
    with open(YAML) as f:
        env_cfg = yaml.safe_load(f)["params"]["config"]["env_config"]
    assert env_cfg["env_name"] == NATIVE_ENV_ID
    assert env_cfg["team_size"] == 2
    assert "players_per_match" not in env_cfg  # the fork's key is gone


# --- ball potential ----------------------------------------------------------

def potential_env(speeds, **kwargs):
    """The opponent goal is 30 m straight ahead of every player and the ball
    starts 10 m ahead, rolling `speeds[match]` m per step toward the goal: the
    ball-to-goal distance is 20 - speed * episode_step. Only the potential
    term pays: w = 2 per metre, gamma = 0.9, every other shaping weight 0."""
    speeds = np.asarray(speeds, dtype=float)

    def ball(t):
        return np.stack([10.0 + speeds * t, 0.0 * t, 0.0 * t], axis=1)

    return make_env(
        num_actors=4 * len(speeds), opponent="self",
        per_match={"ball_ego_position": ball,
                   "opponent_goal_mid": [[30.0, 0.0, 0.0]] * len(speeds)},
        ball_potential_w=2.0, potential_gamma=0.9,
        vel_ball_w=0.0, vel_player_w=0.0, time_w=0.0, **kwargs)


def test_ball_potential_pays_the_discounted_change_in_distance(fake_envpool):
    # phi = -2 * distance. Match 0: 20 -> 19 -> 18 m; match 1 stands at 20 m.
    env = potential_env([1.0, 0.0])
    env.reset()
    a = np.zeros((8, ACT))
    _, rew, _, _ = env.step(a)
    # 0.9 * (-38) + 40 = 5.8 for match 0; 0.9 * (-40) + 40 = 4 for match 1
    np.testing.assert_allclose(rew, [5.8] * 4 + [4.0] * 4, rtol=1e-6)
    _, rew, _, _ = env.step(a)
    # 0.9 * (-36) + 38 = 5.6
    np.testing.assert_allclose(rew, [5.6] * 4 + [4.0] * 4, rtol=1e-6)


def test_ball_potential_is_zero_past_a_goal_that_ends_the_episode(fake_envpool):
    env = potential_env([1.0], goal_at={0: 3})
    env.reset()
    a = np.zeros((4, ACT))
    env.step(a)
    env.step(a)
    _, rew, done, _ = env.step(a)  # the goal, from 18 m: phi(s') = 0
    assert done.all()
    # home scores: 150 + (0.9 * 0 + 36); away: the same 36, no concede penalty
    np.testing.assert_allclose(rew, [186.0, 186.0, 36.0, 36.0], rtol=1e-6)
    # autoreset step: a new kick-off at 20 m, not a move from 17 m (which
    # would pay 0.9 * (-40) + 34 = -2)
    _, rew, _, _ = env.step(a)
    np.testing.assert_array_equal(rew, 0.0)
    _, rew, _, _ = env.step(a)  # first step of the new episode: 20 -> 19 m
    np.testing.assert_allclose(rew, 5.8, rtol=1e-6)


def test_ball_potential_keeps_the_real_distance_at_a_time_out(fake_envpool):
    # the trainer bootstraps a time-out from V(s'), so phi(s') must stay
    env = potential_env([1.0], max_episode_steps=3)
    env.reset()
    a = np.zeros((4, ACT))
    env.step(a)
    env.step(a)
    _, rew, done, info = env.step(a)  # 18 -> 17 m, and the cap
    assert done.all() and info["time_outs"].all()
    np.testing.assert_allclose(rew, 0.9 * -34.0 + 36.0, rtol=1e-6)  # 5.4
    _, rew, _, _ = env.step(a)  # autoreset step
    np.testing.assert_array_equal(rew, 0.0)


# --- resume state ------------------------------------------------------------

@pytest.mark.parametrize("opponent, extra", [
    ("random", {}),
    ("league", {"league_types": ["random", "chaser"]}),
])
def test_env_state_roundtrip_restores_anneal_and_opponent_rngs(
        fake_envpool, opponent, extra):
    kw = dict(num_actors=4, opponent=opponent, seed=3,
              dense_anneal_steps=100, **extra)
    src = make_env(**kw)
    src.reset()
    a = np.zeros((4, ACT))
    for _ in range(7):
        src.step(a)
    state = src.get_env_state()
    assert state["anneal_step"] == 7
    assert ("league_rng" in state) == (opponent == "league")

    dst = make_env(**kw)
    dst.reset()
    dst.set_env_state(state)
    assert dst.get_env_state()["anneal_step"] == 7
    # the next away-team draw is the one src would have made
    src.step(a)
    dst.step(a)
    np.testing.assert_array_equal(src.env.last_actions[:, TEAM:],
                                  dst.env.last_actions[:, TEAM:])
    assert dst.get_env_state()["anneal_step"] == 8


def test_restored_anneal_step_drives_dense_shaping(fake_envpool):
    kw = dict(num_actors=4, opponent="self", dense_anneal_steps=100,
              dense_floor=0.15, vel_ball_w=0.5, vel_player_w=0.25)
    fresh = make_env(**kw)
    fresh.reset()
    resumed = make_env(**kw)
    resumed.reset()
    resumed.set_env_state({"anneal_step": 10 ** 6})  # past the anneal: floor
    a = np.zeros((4, ACT))
    _, r_fresh, _, _ = fresh.step(a)
    _, r_resumed, _, _ = resumed.step(a)
    # fresh: dense = 1 - 1/100 after its first step; resumed: dense_floor
    expected = (0.99 - 0.15) * (0.5 * 1.0 + 0.25 * 1.0)
    np.testing.assert_allclose(r_fresh - r_resumed, expected, rtol=1e-5)


@pytest.mark.parametrize("state", [
    None, {}, {"anneal_step": 5},
    {"anneal_step": 5, "league_rng": np.random.RandomState(1).get_state()},
])
def test_set_env_state_tolerates_older_checkpoints(fake_envpool, state):
    env = make_env(num_actors=4, opponent="random")  # no league to restore
    env.reset()
    env.set_env_state(state)
    assert env.get_env_state()["anneal_step"] == (state or {}).get("anneal_step", 0)


# --- opponent league ---------------------------------------------------------

OBS_DIM = 2


def write_ckpt(path, scale, mtime, obs_dim=OBS_DIM):
    """Minimal rl_games actor checkpoint FrozenPolicy accepts: one hidden
    Linear of 3 units, all weights = scale, pinned to a distinct mtime (same-
    second rewrites are indistinguishable on coarse filesystems)."""
    model = {
        "running_mean_std.running_mean": torch.zeros(obs_dim),
        "running_mean_std.running_var": torch.ones(obs_dim),
        "a2c_network.actor_mlp.0.weight": torch.full((3, obs_dim), scale),
        "a2c_network.actor_mlp.0.bias": torch.zeros(3),
        "a2c_network.mu.weight": torch.full((3, 3), scale),
        "a2c_network.mu.bias": torch.zeros(3),
    }
    torch.save({"model": model}, path)
    os.utime(path, (mtime, mtime))


def write_garbage(path, mtime):
    with open(path, "wb") as f:
        f.write(b"not a checkpoint")
    os.utime(path, (mtime, mtime))


def away_actions(league):
    obs = {"ball_ego_position": np.ones((1, TEAM, 3)),
           "team_goal_mid": np.ones((1, TEAM, 3))}
    return league.actions(obs, np.ones((1, TEAM, OBS_DIM), dtype=np.float32))


def test_scripted_opponents_steer_toward_their_target():
    # steer is NEGATIVE the bearing: envpool's boxhead turns CLOCKWISE for
    # steer > 0, which GROWS a landmark's egocentric bearing. The opposite
    # sign makes the chaser run away from the ball.
    from rl_games.envs.dmc_soccer_opponents import chaser
    left = {"ball_ego_position": np.array([[[1.0, 1.0, 0.0]]])}   # bearing +45
    right = {"ball_ego_position": np.array([[[1.0, -1.0, 0.0]]])}  # bearing -45
    assert chaser(left)[..., 1] < 0 and chaser(right)[..., 1] > 0


def test_scripted_league_types_require_the_boxhead_action_space():
    with pytest.raises(AssertionError, match="3-DoF boxhead"):
        OpponentLeague(1, types=["chaser"], act_dim=8)
    OpponentLeague(1, types=["random", "zero"], act_dim=8)  # fine


def test_league_action_width_follows_act_dim():
    league = OpponentLeague(1, types=["random"], act_dim=8)
    obs = {"ball_ego_position": np.ones((1, 1, 3)),
           "team_goal_mid": np.ones((1, 1, 3))}
    assert league.actions(obs, np.ones((1, 1, OBS_DIM), np.float32)).shape == (1, 1, 8)


def test_league_reloads_best_checkpoint_overwritten_in_place(tmp_path):
    # <name>.pth (the best checkpoint) keeps its path when the trainer
    # overwrites it; the league must follow the new weights
    best = str(tmp_path / "best.pth")
    write_ckpt(best, scale=0.1, mtime=1000)
    league = OpponentLeague(1, types=["league_latest"], ckpt_dir=str(tmp_path),
                            refresh_every=1)
    a_first = away_actions(league)
    write_ckpt(best, scale=0.2, mtime=1010)
    a_second = away_actions(league)
    assert league._latest.mtime == 1010
    assert not np.allclose(a_first, a_second)
    assert np.allclose(away_actions(league), a_second)  # unchanged file: kept


def test_league_load_failure_warns_once_per_path_and_error(tmp_path, capsys):
    bad = str(tmp_path / "bad.pth")
    write_garbage(bad, mtime=1000)
    league = OpponentLeague(1, types=["league_latest"], ckpt_dir=str(tmp_path))
    capsys.readouterr()  # the dir-already-holds-checkpoints warning
    league._refresh_league()
    league._refresh_league()
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "bad.pth" in out
    assert league._latest is None

    other = str(tmp_path / "other.pth")  # a second failing path warns itself
    write_garbage(other, mtime=1010)
    league._refresh_league()
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "other.pth" in out

    write_ckpt(other, scale=0.1, mtime=1020)  # loads: its record clears
    league._refresh_league()
    assert capsys.readouterr().out == ""
    assert league._latest.path == other

    write_garbage(other, mtime=1030)  # the same failure again: reported again
    league._refresh_league()
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "other.pth" in out
    assert league._latest.path == other  # previous weights kept


def test_league_warns_at_construction_without_ckpt_dir(capsys):
    OpponentLeague(2, types=["chaser", "league_old"], ckpt_dir=None)
    assert "league_ckpt_dir" in capsys.readouterr().out
    OpponentLeague(2, types=["chaser", "random"], ckpt_dir=None)
    assert capsys.readouterr().out == ""


def test_league_warns_once_when_ckpt_dir_missing(tmp_path, capsys):
    missing = str(tmp_path / "nope")
    league = OpponentLeague(1, types=["league_latest"], ckpt_dir=missing)
    league._refresh_league()
    league._refresh_league()
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "nope" in out
    # present but empty is the documented warmup before the first save
    OpponentLeague(1, types=["league_latest"],
                   ckpt_dir=str(tmp_path))._refresh_league()
    assert capsys.readouterr().out == ""


def test_league_warns_at_construction_when_ckpt_dir_holds_checkpoints(
        tmp_path, capsys):
    # a fixed league_ckpt_dir carries the previous run's snapshots into a
    # fresh run, which then plays them from its first step
    write_ckpt(str(tmp_path / "older.pth"), scale=0.1, mtime=1000)
    write_ckpt(str(tmp_path / "newest.pth"), scale=0.1, mtime=1010)
    OpponentLeague(1, types=["league_latest"], ckpt_dir=str(tmp_path))
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1
    assert "2 checkpoint" in out and "newest.pth" in out
    # no league type plays them: nothing to warn about
    OpponentLeague(1, types=["chaser"], ckpt_dir=str(tmp_path))
    assert capsys.readouterr().out == ""


def test_league_rejects_a_checkpoint_of_another_obs_width(tmp_path, capsys):
    # a dir shared with a team_size: 1 run holds 70-wide snapshots under a
    # 113-wide 2v2 run; a newer one must not replace a usable opponent
    write_ckpt(str(tmp_path / "ours.pth"), scale=0.1, mtime=1000)
    league = OpponentLeague(1, types=["league_latest"], ckpt_dir=str(tmp_path),
                            refresh_every=1, obs_dim=OBS_DIM)
    a_ours = away_actions(league)
    capsys.readouterr()
    write_ckpt(str(tmp_path / "wider.pth"), scale=0.2, mtime=1010,
               obs_dim=OBS_DIM + 1)
    a_after = away_actions(league)
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "wider.pth" in out
    assert league._latest.path.endswith("ours.pth")
    np.testing.assert_array_equal(a_after, a_ours)


def test_stale_checkpoint_of_another_obs_width_does_not_stop_training(
        fake_envpool, tmp_path):
    # league_ckpt_dir left over from a run with another team_size: its
    # snapshot cannot read this env's observations
    write_ckpt(str(tmp_path / "stale.pth"), scale=0.1, mtime=1000)
    env = make_env(num_actors=2, opponent="league",
                   league_types=["league_latest"],
                   league_ckpt_dir=str(tmp_path))
    assert env.obs_dim != OBS_DIM
    env.reset()
    env.step(np.zeros((2, ACT)))  # FrozenPolicy.act raised a shape error here
    assert env.league._latest is None
    # no usable snapshot: the weak-random warmup plays the away team
    away = env.env.last_actions[:, TEAM:]
    assert 0 < np.abs(away).max() <= 0.3


def test_frozen_policy_plays_the_players_deterministic_action(
        fake_envpool, tmp_path):
    """FrozenPolicy re-implements the actor by hand (normalizer, ELU MLP, mean
    action): on a checkpoint the trainer wrote it must return the action the
    rl_games player returns for the shipped config."""
    from rl_games.envs.dmc_soccer_opponents import FrozenPolicy
    from rl_games.torch_runner import Runner

    with open(YAML) as f:
        cfg = yaml.safe_load(f)
    c = cfg["params"]["config"]
    c.update(num_actors=8, horizon_length=8, minibatch_size=64,
             train_dir=str(tmp_path))
    c["env_config"]["opponent"] = "self"  # no league needed here
    del c["env_config"]["league_ckpt_dir"]
    runner = Runner()
    runner.load(cfg)
    agent = runner.algo_factory.create(
        runner.algo_name, base_name="run", params=runner.params)
    torch.manual_seed(0)
    with torch.no_grad():
        # a fresh model has an identity normalizer and small means: move them
        # so the normalizer, its +/-5 clamp and the action clamp all matter
        rms = agent.model.running_mean_std
        rms.running_mean.copy_(torch.randn_like(rms.running_mean))
        rms.running_var.copy_(torch.rand_like(rms.running_var) + 0.5)
        agent.model.a2c_network.mu.weight.mul_(20.0)
    agent.save(str(tmp_path / "snapshot"))
    ckpt = str(tmp_path / "snapshot.pth")

    player = runner.create_player()
    player.restore(ckpt)
    player.has_batch_dimension = True
    obs = 3.0 * torch.randn(256, rms.running_mean.shape[0])
    expected = player.get_action(obs, is_deterministic=True).cpu().numpy()
    got = FrozenPolicy(ckpt).act(obs.numpy())

    saturated = np.abs(expected) == 1.0
    assert saturated.any() and not saturated.all()  # both clamp branches
    np.testing.assert_allclose(got, expected, atol=1e-5)


@pytest.mark.parametrize("rnn", [
    dict(name="lstm", units=32, layers=1),
    dict(name="lstm", units=32, layers=2, layer_norm=True,
         concat_input=True, concat_output=True),
    dict(name="lstm", units=32, layers=1, before_mlp=True),
], ids=["after_mlp", "two_layers_norm_concat", "before_mlp"])
def test_frozen_policy_plays_an_lstm_players_actions_step_by_step(
        fake_envpool, tmp_path, rnn):
    """A snapshot of a policy with memory (network.rnn) must play what the
    rl_games player plays at every step of a sequence: its hidden state
    carries from step to step, one per row."""
    from rl_games.envs.dmc_soccer_opponents import FrozenPolicy
    from rl_games.torch_runner import Runner

    with open(YAML) as f:
        cfg = yaml.safe_load(f)
    cfg["params"]["network"]["rnn"] = rnn
    c = cfg["params"]["config"]
    c.update(num_actors=8, horizon_length=8, minibatch_size=64, seq_length=8,
             train_dir=str(tmp_path))
    c["env_config"]["opponent"] = "self"
    del c["env_config"]["league_ckpt_dir"]
    runner = Runner()
    runner.load(cfg)
    agent = runner.algo_factory.create(
        runner.algo_name, base_name="run", params=runner.params)
    torch.manual_seed(0)
    with torch.no_grad():
        rms = agent.model.running_mean_std
        rms.running_mean.copy_(torch.randn_like(rms.running_mean))
        rms.running_var.copy_(torch.rand_like(rms.running_var) + 0.5)
        agent.model.a2c_network.mu.weight.mul_(20.0)
    agent.save(str(tmp_path / "snapshot"))
    ckpt = str(tmp_path / "snapshot.pth")

    rows = 6
    player = runner.create_player()
    player.restore(ckpt)
    player.has_batch_dimension = True
    player.batch_size = rows
    player.init_rnn()
    frozen = FrozenPolicy(ckpt)
    width = rms.running_mean.shape[0]
    for step in range(5):
        obs = 3.0 * torch.randn(rows, width)
        expected = player.get_action(obs, is_deterministic=True).cpu().numpy()
        np.testing.assert_allclose(frozen.act(obs.numpy()), expected,
                                   atol=1e-5, err_msg=f"step {step}")
    # the memory is in use: the same observation, another answer than at the
    # start of an episode
    obs = (3.0 * torch.randn(rows, width)).numpy()
    fresh = FrozenPolicy(ckpt).act(obs)
    # rows 0 and 1 start a new episode, the others play on
    frozen.reset(np.array([True, True, False, False, False, False]))
    played = frozen.act(obs)
    np.testing.assert_allclose(played[:2], fresh[:2], atol=1e-6)
    assert np.abs(played[2:] - fresh[2:]).max() > 1e-3


def write_lstm_ckpt(path, mtime, obs_dim=OBS_DIM, hidden=4):
    """A minimal rl_games actor checkpoint with memory: one hidden Linear of 3
    units, then an LSTM of `hidden` units, then the mean head."""
    gen = torch.Generator().manual_seed(1)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    model = {
        "running_mean_std.running_mean": torch.zeros(obs_dim),
        "running_mean_std.running_var": torch.ones(obs_dim),
        "a2c_network.actor_mlp.0.weight": rand(3, obs_dim),
        "a2c_network.actor_mlp.0.bias": torch.zeros(3),
        "a2c_network.rnn.rnn.weight_ih_l0": rand(4 * hidden, 3),
        "a2c_network.rnn.rnn.weight_hh_l0": rand(4 * hidden, hidden),
        "a2c_network.rnn.rnn.bias_ih_l0": torch.zeros(4 * hidden),
        "a2c_network.rnn.rnn.bias_hh_l0": torch.zeros(4 * hidden),
        "a2c_network.mu.weight": rand(3, hidden),
        "a2c_network.mu.bias": torch.zeros(3),
    }
    torch.save({"model": model}, path)
    os.utime(path, (mtime, mtime))


def test_league_snapshots_with_memory_keep_one_past_per_match(tmp_path):
    # two matches play the newest snapshot, two play an older one; with a
    # single snapshot in the pool both groups use the same policy object, and
    # their pasts must not mix
    write_lstm_ckpt(str(tmp_path / "snap.pth"), mtime=1000)
    league = OpponentLeague(4, types=["league_latest", "league_old"],
                            ckpt_dir=str(tmp_path), refresh_every=1,
                            obs_dim=OBS_DIM)
    gen = np.random.RandomState(0)

    def step(flat):
        obs = {"ball_ego_position": np.ones((4, TEAM, 3)),
               "team_goal_mid": np.ones((4, TEAM, 3))}
        return league.actions(obs, flat.astype(np.float32))

    history = [gen.randn(4, TEAM, OBS_DIM) for _ in range(3)]
    for flat in history:
        step(flat)
    probe = gen.randn(4, TEAM, OBS_DIM)
    with_past = step(probe)
    # a league that saw only the probe: what a match without a past plays
    fresh_league = OpponentLeague(4, types=["league_latest", "league_old"],
                                  ckpt_dir=str(tmp_path), refresh_every=1,
                                  obs_dim=OBS_DIM)
    league, kept = fresh_league, league
    no_past = step(probe)
    league = kept
    assert np.abs(with_past - no_past).min(axis=(1, 2)).max() > 1e-4
    # matches 0 (newest) and 1 (older) have the same history only if their
    # observations were the same: here they differ, so do their actions
    same = [gen.randn(1, TEAM, OBS_DIM).repeat(4, axis=0) for _ in range(3)]
    league = OpponentLeague(4, types=["league_latest", "league_old"],
                            ckpt_dir=str(tmp_path), refresh_every=1,
                            obs_dim=OBS_DIM)
    for flat in same:
        out = step(flat)
    # identical histories in all four matches: identical actions, whichever
    # group a match is in
    np.testing.assert_allclose(out, out[:1].repeat(4, axis=0), atol=1e-6)


def test_team_controller_forgets_finished_matches(tmp_path):
    # the evaluation tools' controller: a checkpoint with memory must start
    # each new episode without a past
    path = str(tmp_path / "snap.pth")
    write_lstm_ckpt(path, mtime=1000)
    gen = np.random.RandomState(0)
    team = tools.TeamController("checkpoint", path)
    for _ in range(3):
        team.act(gen.randn(2, TEAM, OBS_DIM), None)
    team.episode_ended(np.array([True, False]))
    probe = gen.randn(2, TEAM, OBS_DIM)
    played = team.act(probe, None)
    fresh = tools.TeamController("checkpoint", path).act(probe, None)
    np.testing.assert_allclose(played[0], fresh[0], atol=1e-6)
    assert np.abs(played[1] - fresh[1]).max() > 1e-4
    # a scripted team has nothing to forget
    tools.TeamController("chaser").episode_ended(np.array([True, False]))


def test_env_ends_the_opponents_episode_after_the_terminal_observation(
        fake_envpool, tmp_path):
    # match 1 ends at step 2. envpool resets it on the NEXT step, whose action
    # still answers the terminal observation. The opponents' memory of that
    # match must be cleared after that action and before the new episode's
    # first observation is acted on.
    env = make_env(num_actors=4, opponent="league",
                   league_types=["league_latest"],
                   league_ckpt_dir=str(tmp_path), goal_at={1: 2},
                   max_episode_steps=10)
    write_ckpt(str(tmp_path / "snap.pth"), scale=0.1, mtime=1000,
               obs_dim=env.obs_dim)
    calls = []
    acted = env.league.actions

    def actions(*args):
        calls.append("act")
        return acted(*args)

    env.league.actions = actions
    env.league.episode_ended = lambda done: calls.append(done.tolist())
    env.reset()
    a = np.zeros((4, ACT))
    env.step(a)
    _, _, done, _ = env.step(a)  # match 1 scores: done
    assert done.tolist() == [False, False, True, True]
    assert calls == ["act", "act"]  # nothing ended before this step
    env.step(a)  # the reset step: act on the terminal observation, then forget
    assert calls == ["act", "act", "act", [False, True]]
    env.step(a)
    assert calls[4:] == ["act"]  # and only once


def test_league_forgets_the_past_of_a_finished_match(tmp_path):
    write_lstm_ckpt(str(tmp_path / "snap.pth"), mtime=1000)

    def make():
        return OpponentLeague(2, types=["league_latest"],
                              ckpt_dir=str(tmp_path), refresh_every=1,
                              obs_dim=OBS_DIM)

    def step(league, flat):
        obs = {"ball_ego_position": np.ones((2, TEAM, 3)),
               "team_goal_mid": np.ones((2, TEAM, 3))}
        return league.actions(obs, flat.astype(np.float32))

    gen = np.random.RandomState(0)
    league = make()
    for _ in range(3):
        step(league, gen.randn(2, TEAM, OBS_DIM))
    league.episode_ended(np.array([True, False]))  # match 0 starts over
    probe = gen.randn(2, TEAM, OBS_DIM)
    played = step(league, probe)
    fresh = step(make(), probe)
    np.testing.assert_allclose(played[0], fresh[0], atol=1e-6)
    assert np.abs(played[1] - fresh[1]).max() > 1e-4


@pytest.mark.parametrize("every, calls, expected", [
    (1, 3, [1, 2, 3]),
    (500, 502, [1, 501]),
])
def test_league_refresh_schedule(monkeypatch, every, calls, expected):
    league = OpponentLeague(1, types=["random"], refresh_every=every)
    seen = []
    monkeypatch.setattr(league, "_refresh_league",
                        lambda: seen.append(league._step))
    for _ in range(calls):
        away_actions(league)
    assert seen == expected


# --- tools -------------------------------------------------------------------

def test_tools_default_run_dir_is_the_shipped_config_checkpoint_dir():
    with open(YAML) as f:
        cfg = yaml.safe_load(f)["params"]["config"]
    assert tools.DEFAULT_RUN_DIR == cfg["env_config"]["league_ckpt_dir"]
    assert tools.DEFAULT_RUN_DIR == f"runs/{cfg['full_experiment_name']}/nn"


def test_pick_checkpoints_raises_on_missing_or_empty_run_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="--run-dir"):
        tools.pick_checkpoints(str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="--run-dir"):
        tools.pick_checkpoints(str(tmp_path))
    for ep in (200, 400, 600, 800):
        (tmp_path / f"last_x_ep_{ep}_rew_1.0.pth").touch()
    names = [n for n, _ in tools.pick_checkpoints(str(tmp_path))]
    assert names == ["ckpt_ep200", "ckpt_ep600", "ckpt_ep800"]


# --- real envpool ------------------------------------------------------------

def _has_native_soccer():
    try:
        import envpool
    except Exception:
        return False
    try:
        return NATIVE_ENV_ID in envpool.list_all_envs()
    except Exception:
        return False


real_envpool = pytest.mark.skipif(
    not _has_native_soccer(),
    reason=f"envpool with native {NATIVE_ENV_ID} is not installed")


def feature_columns(env, key):
    """Columns of observation key `key` in the adapter's flat features."""
    start = 0
    for k in obs_keys(env.players):
        width = int(np.prod(env.env.observation_space[k].shape))
        if k == key:
            return slice(start, start + width)
        start += width
    raise KeyError(key)


@real_envpool
@pytest.mark.parametrize("team_size, opponent, num_actors, matches", [
    (1, "self", 8, 4),
    (1, "random", 4, 4),
    (2, "self", 8, 2),
    (2, "league", 8, 4),
])
def test_real_reset_and_step_shapes(team_size, opponent, num_actors, matches):
    kw = {"league_types": ["zero", "chaser"]} if opponent == "league" else {}
    env = SoccerSelfPlay("dmc_soccer_selfplay", num_actors, team_size=team_size,
                         opponent=opponent, seed=1, max_episode_steps=20,
                         num_threads=2, **kw)
    try:
        assert (env.num_matches, env.players, env.act_dim) == (
            matches, 2 * team_size, 3)
        obs = env.reset()
        assert obs.shape == (num_actors, env.obs_dim) and obs.dtype == np.float32
        assert np.isfinite(obs).all()
        for _ in range(3):
            obs, rew, done, info = env.step(
                np.zeros((num_actors, env.act_dim), np.float32))
            assert obs.shape == (num_actors, env.obs_dim)
            assert rew.shape == (num_actors,) and rew.dtype == np.float32
            assert done.shape == (num_actors,) and done.dtype == bool
            assert info["time_outs"].shape == (num_actors,)
            assert np.isfinite(obs).all() and np.isfinite(rew).all()
    finally:
        del env


@real_envpool
def test_real_batch_is_permuted_and_the_adapter_sorts_it():
    """The permutation this adapter exists to undo must actually occur."""
    import envpool
    env = envpool.make_gymnasium(NATIVE_ENV_ID, num_envs=16, team_size=2,
                                 seed=0, num_threads=4)
    try:
        _, info = env.reset()
        orders = {tuple(np.asarray(info["env_id"]).tolist())}
        for _ in range(30):
            _, _, _, _, info = env.step(np.zeros((16 * 4, 3)))
            orders.add(tuple(np.asarray(info["env_id"]).tolist()))
            # whatever the order, the blocks are contiguous and env-labelled
            check_player_layout(info, 16, 4)
        assert len(orders) > 1, "expected envpool to permute the batch order"
        assert any(o != tuple(range(16)) for o in orders)
    finally:
        del env


@real_envpool
@pytest.mark.parametrize("team_size", [1, 2])
def test_real_home_and_away_actions_are_routed_by_row(team_size):
    """prev_action is a per-player observable: it proves the routing."""
    players = 2 * team_size
    env = SoccerSelfPlay("dmc_soccer_selfplay", 4 * team_size,
                         team_size=team_size, opponent="league",
                         league_types=["zero"], seed=2,
                         max_episode_steps=200, num_threads=2)
    try:
        env.reset()
        n = 4 * team_size
        cols = feature_columns(env, "prev_action")
        for t in range(4):
            a = np.full((n, 3), 0.25 * (t + 1))
            obs, _, _, _ = env.step(a)
            # home rows: the returned features carry the action just sent
            np.testing.assert_allclose(obs[:, cols], a, atol=1e-6)
            # the "zero" league type plays all-zero actions for the away team
            away = env._flat_away[..., cols]
            assert away.shape == (env.num_matches, players - env.controlled, 3)
            np.testing.assert_allclose(away, 0.0, atol=1e-6)
    finally:
        del env


@real_envpool
def test_real_env_state_round_trip_reproduces_the_away_team():
    kw = dict(team_size=2, opponent="league", league_types=["random"],
              seed=5, dense_anneal_steps=100, max_episode_steps=200,
              num_threads=2)
    src = SoccerSelfPlay("dmc_soccer_selfplay", 8, **kw)
    dst = SoccerSelfPlay("dmc_soccer_selfplay", 8, **kw)
    try:
        src.reset()
        dst.reset()
        a = np.zeros((8, 3), np.float32)
        for _ in range(6):
            src.step(a)
        state = src.get_env_state()
        assert state["anneal_step"] == 6
        dst.set_env_state(state)
        src.step(a)
        dst.step(a)
        # the away team is drawn from the restored RNG: identical actions
        cols = feature_columns(src, "prev_action")
        assert np.abs(src._flat_away[..., cols]).max() > 0
        np.testing.assert_allclose(
            src._flat_away[..., cols], dst._flat_away[..., cols], atol=1e-6)
        assert dst.get_env_state()["anneal_step"] == 7
    finally:
        del src, dst


@real_envpool
def test_real_goal_signal_is_a_per_player_plus_minus_one_and_terminates():
    """A scripted striker until the first goal; the signal contract is
    reward = +1 for every player of the scoring team, -1 for the other,
    stats_home_score/stats_away_score the same event per player, and (with
    terminate_on_goal) terminated=True for that MATCH -- never per player."""
    import envpool
    num_envs, team_size = 256, 1
    players = 2 * team_size
    rows = num_envs * players
    env = envpool.make_gymnasium(
        NATIVE_ENV_ID, num_envs=num_envs, team_size=team_size, seed=13,
        terminate_on_goal=True, max_episode_steps=1500, num_threads=8)
    try:
        obs, info = env.reset()
        for _ in range(1500):
            b = obs["ball_ego_position"].reshape(rows, 3)[:, :2]
            g = obs["opponent_goal_mid"].reshape(rows, 3)[:, :2]
            d = g - b
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
            dist = np.linalg.norm(b, axis=1)
            tgt = np.where((dist < 2.5)[:, None], b + 2.0 * d, b - 1.5 * d)
            ang = np.arctan2(tgt[:, 1], tgt[:, 0])
            act = np.stack([np.where(np.abs(ang) < 0.7, -1.0, 0.0),
                            -np.clip(2.0 * ang, -1, 1),
                            (dist < 1.2).astype(float)], axis=-1)
            obs, reward, term, trunc, info = env.step(act)
            if np.any(reward != 0):
                break
        else:
            pytest.skip("no goal scored within the step budget")

        check_player_layout(info, num_envs, players)
        obs, reward, term, trunc = sort_batch(
            obs, info, num_envs, players, reward, term, trunc)
        per_match = reward.reshape(num_envs, players)
        scored = np.nonzero(per_match.any(axis=1))[0]
        assert scored.size >= 1
        for m in scored:
            r = per_match[m]
            # exactly one team gets +1, the other -1
            assert sorted(np.unique(r).tolist()) == [-1.0, 1.0]
            assert abs(r.sum()) < 1e-6 and np.abs(r).sum() == players
            # the stats flags name the same event, per player
            home = obs["stats_home_score"].reshape(num_envs, players)[m]
            away = obs["stats_away_score"].reshape(num_envs, players)[m]
            np.testing.assert_array_equal(home, (r > 0).astype(float))
            np.testing.assert_array_equal(away, (r < 0).astype(float))
            # terminate_on_goal: the MATCH ends, and it is a termination
            assert term[m] and not trunc[m]
        # matches without a goal neither score nor terminate on this step
        quiet = np.setdiff1d(np.arange(num_envs), scored)
        assert not term[quiet].any()
    finally:
        del env
