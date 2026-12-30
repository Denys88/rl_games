"""Seats: every player of a team played by the body of its seat (rl_games.envs.mjlab_soccer.seats)."""
import pytest
import torch

pytest.importorskip('mjlab')
from rl_games.envs.mjlab_soccer import seats as st
from rl_games.envs.mjlab_soccer.env_cfg import PROPRIO_DIM as P
from rl_games.envs.mjlab_soccer.game import game_dim

FULL, TWO, SOLO = P + game_dim(6, True, True), P + game_dim(4, True, True), P + game_dim(1)


def three_v_three(far):
    """One scene of six players: `far` metres each from the ball. Every number of another player says who it is."""
    obs = torch.zeros(6, FULL)
    for me in range(6):
        team, place = me // 3 * 3, me % 3
        others = [team + (place + k) % 3 for k in (1, 2)] + [3 - team + k for k in range(3)]
        obs[me, :SOLO] = 1000.0 + me
        for slot, other in enumerate(others):
            obs[me, SOLO + 7 * slot:SOLO + 7 * slot + 7] = other
            obs[me, SOLO + 35 + 3 * slot] = far[other] - far[me]
            obs[me, SOLO + 35 + 3 * slot + 1:SOLO + 35 + 3 * slot + 3] = other + 0.5
        obs[me, SOLO + 50:] = torch.tensor([7.0, 8.0, 9.0])                    # whose ball it is, the two of the passes
    return obs


def test_a_field_player_is_shown_its_field_mate_and_the_two_opponents_nearest_the_ball():
    """What a body trained two against two reads, out of three against three; the goalkeeper is not its mate."""
    far = [9.0, 2.0, 5.0, 1.0, 8.0, 3.0]
    out = st.as_two(three_v_three(far)[None], 3, keeper=True)[0]
    assert out.shape == (6, TWO)
    for me, mate, foes in ((1, 2, (3, 5)), (2, 1, (3, 5)), (4, 5, (1, 2)), (5, 4, (1, 2))):
        assert (out[me, :SOLO] == 1000.0 + me).all()
        assert out[me, SOLO:SOLO + 21:7].tolist() == [mate, *foes]
        assert out[me, SOLO + 21:SOLO + 30:3].tolist() == [far[k] - far[me] for k in (mate, *foes)]
        assert out[me, SOLO + 22:SOLO + 31:3].tolist() == [k + 0.5 for k in (mate, *foes)]
        assert out[me, SOLO + 30:].tolist() == [7.0, 8.0, 9.0]


def test_without_a_goalkeeper_the_mate_is_the_one_nearer_the_ball():
    out = st.as_two(three_v_three([9.0, 2.0, 5.0, 1.0, 8.0, 3.0])[None], 3, keeper=False)[0]
    assert out[:, SOLO].tolist() == [1, 2, 1, 5, 3, 3]


class Body:
    """Says who it is and keeps what it was shown."""

    def __init__(self, width, says):
        self.width, self.says = width, says

    def act(self, obs):
        self.obs = obs
        return torch.full((len(obs), 29), self.says)


def test_the_goalkeeper_s_body_plays_the_first_seat_of_each_team():
    keeper, field = Body(SOLO, 0.25), Body(TWO, 0.5)
    seats = st.Seats(field, 2, 3, FULL, 'cpu', keeper=keeper)
    obs = torch.stack([three_v_three([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])] * 2).reshape(12, FULL)
    said = seats.act(obs).reshape(2, 6, 29)
    assert (said[:, [0, 3]] == 0.25).all() and (said[:, [1, 2, 4, 5]] == 0.5).all()
    assert keeper.obs.shape == (4, SOLO) and field.obs.shape == (8, TWO)
    assert keeper.obs[:, 0].tolist() == [1000.0, 1003.0] * 2 and field.obs[:, 0].tolist() == [1001.0, 1002.0, 1004.0, 1005.0] * 2


def test_one_body_plays_every_seat_and_may_read_everybody():
    whole = Body(FULL, 0.5)
    obs = torch.randn(12, FULL)
    st.Seats(whole, 2, 3, FULL, 'cpu').act(obs)
    assert torch.equal(whole.obs, obs)


def test_each_seat_plays_with_both_feet():
    """A player whose goal lies to the right of its way to the ball is shown the mirror image and moves as one."""
    from rl_games.envs.mjlab_soccer.symmetry import maps
    keeper, field = Body(SOLO, 0.25), Body(TWO, 0.5)
    seats = st.Seats(field, 1, 3, FULL, 'cpu', keeper=keeper, two_footed=True)
    obs = torch.randn(6, FULL)
    obs[:, P:P + 2] = torch.tensor([3.0, 0.0])                                 # the ball 3 m ahead
    obs[:, P + 8:P + 10] = torch.tensor([[8.0, 4.0], [8.0, -4.0]] * 3)         # the goal to the left, to the right
    said = seats.act(obs)
    sign = torch.tensor(maps()['act_sign'])
    assert torch.equal(said[0], torch.full((29,), 0.25)) and torch.equal(said[3], 0.25 * sign)
    assert torch.equal(said[2], torch.full((29,), 0.5)) and torch.equal(said[1], 0.5 * sign)
    assert field.obs[0, P + 9] == 4.0 and field.obs[1, P + 9] == 4.0           # all see their goal to the left
    table = maps(2, ball_info=True, pass_info=True)
    plain = st.as_two(obs[None], 3, keeper=True)[0]
    assert torch.allclose(field.obs[0], plain[1][table['obs_perm']] * torch.tensor(table['obs_sign']))


def test_a_body_of_another_game_is_refused():
    with pytest.raises(ValueError, match='numbers'):
        st.Seats(Body(SOLO + 5, 0.5), 2, 3, FULL, 'cpu')
    with pytest.raises(ValueError, match='ball_info'):                         # two against two is cut out of the whole view
        st.Seats(Body(TWO, 0.5), 2, 3, P + game_dim(6), 'cpu')


def test_the_view_of_two_against_two_leaves_the_seat_numbers_out():
    """`role_info` adds three numbers at the end, which a body trained two against two never had."""
    obs = torch.randn(2, 6, FULL)
    told = torch.cat([obs, torch.ones(2, 6, 3)], dim=-1)
    assert torch.equal(st.as_two(told, 3, keeper=True), st.as_two(obs, 3, keeper=True))
