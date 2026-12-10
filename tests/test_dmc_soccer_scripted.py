"""The scripted soccer team (rl_games/envs/dmc_soccer_scripted.py), on the CPU backend of the GPU soccer env."""

import pytest
import torch

pytest.importorskip('mujoco')
pytest.importorskip('dm_control.locomotion.soccer')

from rl_games.envs import dmc_soccer_scripted as T  # noqa: E402
from rl_games.envs import dmc_soccer_warp_sim as S  # noqa: E402

GAME = dict(pitch_scale=0.6, enable_field_box=True, player_margin=2.5, terminate_on_goal=False, pitch_grid=2,
            max_episode_steps=100000, time_limit=1e6)


def cpu_sim(matches=4, team_size=2, **kwargs):
    return S.SoccerWarpSim(matches, team_size=team_size, physics='mujoco', **{**GAME, **kwargs})


def sides(obs, team_size):
    """The home and the away team's observations."""
    return ({k: v[:, :team_size] for k, v in obs.items()}, {k: v[:, team_size:] for k, v in obs.items()})


def close(a, b, atol=1e-6):
    return torch.allclose(a.double(), b.double(), atol=atol)


def play(sim, home, away, steps):
    """Goals of the home and of the away team, (M,) each; a team is a SmartTeam or None for a team that stands."""
    t = sim.players // 2
    obs = sim.reset()
    goals = torch.zeros(sim.num_matches, 2)
    for _ in range(steps):
        acts = [torch.zeros(sim.num_matches, t, 3) if team is None else team.act(side).to(torch.float32)
                for team, side in zip((home, away), sides(obs, t))]
        obs, reward, _, _ = sim.step(torch.cat(acts, dim=1))
        goals[:, 0] += (reward[:, 0] > 0).float()
        goals[:, 1] += (reward[:, t] > 0).float()
    return goals


def test_the_field_frame_is_the_pitch_seen_from_the_teams_own_goal():
    sim = cpu_sim(matches=6)
    sim.reset()
    generator = torch.Generator().manual_seed(0)
    for _ in range(40):
        obs, *_ = sim.step(torch.rand(6, 4, 3, generator=generator) * 2 - 1)
    lay = sim.layout
    xy = sim.xpos[:, lay.root_body, :2]                                   # (M, P, 2) in the world
    vel = sim.qvel[:, lay.root_d[:, :2]]
    heading = sim.xmat[:, lay.root_body][..., :2, 0]
    ball = sim.geom_xpos[:, lay.ball_geom, :2]
    ball_vel = sim.sensordata[:, lay.ball_velocity][:, :2]
    field = sim.bank_field[sim.pitch]
    for team, sign, mine, theirs in ((sides(obs, 2)[0], 1.0, slice(0, 2), slice(2, 4)), (sides(obs, 2)[1], -1.0, slice(2, 4), slice(0, 2))):
        f = T.Field(team, 2)
        assert close(f.pos, sign * xy[:, mine], atol=1e-3)
        assert close(f.heading, sign * heading[:, mine], atol=1e-3)
        assert close(f.vel, sign * vel[:, mine], atol=2e-2)
        assert close(f.ball, sign * ball, atol=1e-3)
        assert close(f.ball_vel, sign * ball_vel, atol=5e-2)
        assert close(f.opp, sign * xy[:, theirs], atol=1e-3)
        assert close(f.opp_vel, sign * vel[:, theirs], atol=5e-2)
        assert close(f.length, field[:, 0], atol=1e-3) and close(f.width, field[:, 1], atol=1e-3)
        assert close(f.goal_width, sim.bank_goal_width[sim.pitch].abs(), atol=1e-3)


@pytest.mark.parametrize('team_size', [1, 2, 3])
def test_the_actions_are_in_range_for_every_team_size(team_size):
    sim = cpu_sim(matches=3, team_size=team_size)
    obs = sim.reset()
    team = T.SmartTeam(team_size)
    for _ in range(5):
        home, away = sides(obs, team_size)
        action = team.act(home)
        assert action.shape == (3, team_size, 3) and torch.isfinite(action).all() and action.abs().max() <= 1
        obs, *_ = sim.step(torch.cat([action.to(torch.float32), torch.zeros(3, team_size, 3)], dim=1))


def test_a_team_is_one_to_three_players_and_knows_its_parameters():
    for size in (0, 4):
        with pytest.raises(ValueError):
            T.SmartTeam(size)
    with pytest.raises(ValueError, match='unknown parameters'):
        T.SmartTeam(2, {'no_such_parameter': 1.0})
    for name, (default, low, high) in T.PARAMS.items():
        assert low <= default <= high, name


def test_parameters_can_differ_between_matches():
    sim = cpu_sim(matches=4)
    obs = sim.reset()
    home, _ = sides(obs, 2)
    slow, fast = {'turn_speed': 1.0, 'steer_gain': 2.0}, {'turn_speed': 6.0, 'steer_gain': 6.0}
    mixed = {k: torch.tensor([slow[k], fast[k], slow[k], fast[k]]) for k in slow}
    got = T.SmartTeam(2, mixed).act(home)
    assert close(got[0::2], T.SmartTeam(2, slow).act(home)[0::2], atol=1e-6)
    assert close(got[1::2], T.SmartTeam(2, fast).act(home)[1::2], atol=1e-6)


def test_the_striker_is_the_player_who_is_sooner_behind_the_ball():
    sim = cpu_sim(matches=8)
    obs = sim.reset()
    home, _ = sides(obs, 2)
    team = T.SmartTeam(2, {'last_man_cost': 0.0})
    team.act(home)
    f = team.last['field']
    goal = torch.stack([f.length, torch.zeros_like(f.length)], dim=-1)
    to = f.ball[:, None] - f.pos
    behind = (T._unit(to) * T._unit(goal - f.ball)[:, None]).sum(-1)
    cost = to.norm(dim=-1) + team.params['detour'] * (1 - behind)
    clear = (cost[:, 0] - cost[:, 1]).abs() > 1.0
    assert clear.any() and (team.last['striker'] == cost.argmin(dim=1))[clear].all()


def test_a_lone_player_scores_against_a_team_that_stands():
    sim = cpu_sim(matches=6, team_size=1)
    goals = play(sim, T.SmartTeam(1), None, steps=1200)                  # 30 s
    assert goals[:, 1].sum() == 0
    assert goals[:, 0].sum() >= 6 and (goals[:, 0] > 0).sum() >= 5


@pytest.mark.parametrize('team_size', [2, 3])
def test_a_team_scores_from_either_end(team_size):
    sim = cpu_sim(matches=4, team_size=team_size)
    home = play(sim, T.SmartTeam(team_size), None, steps=1000)
    away = play(sim, None, T.SmartTeam(team_size), steps=1000)
    assert home[:, 0].sum() >= 4 and home[:, 1].sum() == 0
    assert away[:, 1].sum() >= 4 and away[:, 0].sum() == 0


def test_the_guard_stays_between_the_ball_and_its_goal():
    sim = cpu_sim(matches=6)
    team = T.SmartTeam(2)
    obs = sim.reset()
    between, steps = 0.0, 0
    for step in range(600):
        home, _ = sides(obs, 2)
        action = team.act(home)
        obs, *_ = sim.step(torch.cat([action.to(torch.float32), torch.zeros(6, 2, 3)], dim=1))
        if step >= 200:
            f, rows = team.last['field'], torch.arange(6)
            guard = 1 - team.last['striker']
            between += float((f.pos[rows, guard, 0] < f.ball[:, 0]).float().mean())
            steps += 1
    assert between / steps > 0.6


def test_the_tools_play_the_smart_team(tmp_path):
    import json
    from rl_games.envs import dmc_soccer_warp_tools as tools
    assert 'smart' in tools.SCRIPTED
    sim = cpu_sim(matches=2)
    obs = sim.reset()
    home, _ = sides(obs, 2)
    flat = torch.zeros(2, 2, 113)
    default = tools.controller('smart', 'cpu')(flat, home)
    assert default.shape == (2, 2, 3) and close(default, T.SmartTeam(2).act(home))
    path = tmp_path / 'params.json'
    path.write_text(json.dumps({'steer_gain': 1.0, 'throttle_gain': 0.3}))
    tuned = tools.controller(f'smart:{path}', 'cpu')(flat, home)
    assert close(tuned, T.SmartTeam(2, {'steer_gain': 1.0, 'throttle_gain': 0.3}).act(home)) and not close(tuned, default)


def test_the_league_has_the_smart_team_as_an_opponent_type():
    from rl_games.envs import dmc_soccer_warp as W
    sim = cpu_sim(matches=4)
    _, away = sides(sim.reset(), 2)
    league = W.TorchOpponentLeague(4, 'cpu', seed=1, act_dim=3, obs_dim=113, types=['smart', 'zero'])
    actions = league.actions(away, torch.zeros(4, 2, 113))
    smart, zero = league.rows[0], league.rows[1]
    assert not actions[zero].any()
    expected = T.SmartTeam(2).act({k: v[smart] for k, v in away.items()})
    assert close(actions[smart], expected) and actions[smart].abs().sum() > 0


def test_a_player_that_pushes_without_moving_drives_the_other_way_for_a_moment():
    from types import SimpleNamespace
    team = T.SmartTeam(2, {'stuck_after': 0.49, 'escape_for': 0.24, 'escape_turn': 0.5})
    # player 0 of the match pushes and stands still; player 1 pushes and moves
    field = SimpleNamespace(pos=torch.zeros(1, 2, 2), vel=torch.tensor([[[0.0, 0.0], [3.0, 0.0]]]))
    roll, steer = torch.tensor([[1.0, 1.0]]), torch.tensor([[0.2, 0.2]])
    rolls, steers = [], []
    for _ in range(80):
        r, s, escaping = team._unjam(field, roll, steer)
        rolls.append(r[0].tolist())
        steers.append(s[0].tolist())
    jammed = [r[0] for r in rolls]
    first = jammed.index(-1.0)
    assert first == 19 and jammed[:first] == [1.0] * first                                # pushes for half a second
    assert jammed[first:first + 10] == [-1.0] * 10 and jammed[first + 10] == 1.0          # then backs out for 0.25 s
    assert steers[first][0] == 0.5 and steers[first + 10][0] == pytest.approx(0.2)
    second = jammed.index(-1.0, first + 10)
    assert steers[second][0] == -0.5                                                      # the next time, to the other side
    assert all(r[1] == 1.0 for r in rolls) and all(s[1] == pytest.approx(0.2) for s in steers)
