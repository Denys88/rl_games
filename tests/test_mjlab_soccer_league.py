"""The league of frozen checkpoints that plays the away team of G1 soccer (rl_games.envs.mjlab_soccer.league).
Pure torch: no simulator."""
import os
import time

import pytest
import torch

from rl_games.envs.mjlab_soccer import league as lg

ACTIONS = 29


def checkpoint(path, width, seed, hidden=(16, 8)):
    """A file with the keys an rl_games actor checkpoint has."""
    g = torch.Generator().manual_seed(seed)
    model = {'running_mean_std.running_mean': torch.randn(width, generator=g).double(),
             'running_mean_std.running_var': (torch.rand(width, generator=g) + 0.5).double(),
             'running_mean_std.count': torch.tensor(10.0)}
    before = width
    for i, units in enumerate(hidden):
        model[f'a2c_network.actor_mlp.{2 * i}.weight'] = torch.randn(units, before, generator=g) * 0.3
        model[f'a2c_network.actor_mlp.{2 * i}.bias'] = torch.randn(units, generator=g) * 0.1
        before = units
    model['a2c_network.mu.weight'] = torch.randn(ACTIONS, before, generator=g)
    model['a2c_network.mu.bias'] = torch.randn(ACTIONS, generator=g) * 0.1
    torch.save({'model': model}, path)
    return model


def by_hand(model, obs):
    x = ((obs - model['running_mean_std.running_mean'].float()) / (model['running_mean_std.running_var'].float() + 1e-5).sqrt()).clamp(-5, 5)
    for i in (0, 2):
        x = torch.relu(x @ model[f'a2c_network.actor_mlp.{i}.weight'].T + model[f'a2c_network.actor_mlp.{i}.bias'])
    return (x @ model['a2c_network.mu.weight'].T + model['a2c_network.mu.bias']).clamp(-1, 1)


def test_frozen_actor_plays_the_mean_action_of_the_checkpoint(tmp_path):
    model = checkpoint(tmp_path / 'a.pth', 20, seed=1)
    actor = lg.FrozenActor(str(tmp_path / 'a.pth'), 'cpu')
    obs = torch.randn(7, 20) * 3
    assert actor.width == 20
    assert torch.allclose(actor.act(obs), by_hand(model, obs), atol=1e-6)
    assert actor.act(obs).abs().max() <= 1.0 and (actor.act(obs).abs() == 1.0).any()      # the clamp is at work in this draw


def test_frozen_actor_of_a_narrower_checkpoint_reads_the_first_numbers(tmp_path):
    checkpoint(tmp_path / 'a.pth', 20, seed=1)
    actor = lg.FrozenActor(str(tmp_path / 'a.pth'), 'cpu')
    obs = torch.randn(5, 27)
    other = obs.clone()
    other[:, 20:] = 99.0
    assert torch.equal(actor.act(obs), actor.act(other))
    assert torch.equal(actor.act(obs), actor.act(obs[:, :20]))


def test_league_assigns_types_by_scene_and_plays_start_while_there_is_nothing_else(tmp_path):
    start = checkpoint(tmp_path / 'start.pth', 20, seed=1)
    os.makedirs(tmp_path / 'nn')
    league = lg.League(5, 'cpu', str(tmp_path / 'start.pth'), types=('latest', 'old', 'start'), ckpt_dir=str(tmp_path / 'nn'), obs_dim=20)
    obs = torch.randn(5, 2, 20)
    actions = league.actions(obs)
    assert actions.shape == (5, 2, ACTIONS)
    assert torch.allclose(actions, by_hand(start, obs.reshape(10, 20)).reshape(5, 2, ACTIONS), atol=1e-6)
    assert league.kinds() == ['latest', 'old', 'start', 'latest', 'old']


def test_league_refresh_takes_the_newest_checkpoint_for_latest_and_another_for_old(tmp_path):
    start = checkpoint(tmp_path / 'start.pth', 20, seed=1)
    nn = tmp_path / 'nn'
    os.makedirs(nn)
    league = lg.League(3, 'cpu', str(tmp_path / 'start.pth'), types=('latest', 'old', 'start'), ckpt_dir=str(nn), refresh=2, obs_dim=20)
    obs = torch.randn(3, 2, 20)
    league.actions(obs)                                             # call 1: refresh, nothing there
    first = checkpoint(nn / 'ep_1.pth', 20, seed=2)
    os.utime(nn / 'ep_1.pth', (time.time() - 20, time.time() - 20))
    second = checkpoint(nn / 'ep_2.pth', 20, seed=3)
    league.actions(obs)                                             # call 2: no refresh yet
    actions = league.actions(obs)                                   # call 3: refresh
    want = [by_hand(m, obs[i]) for i, m in enumerate((second, first, start))]
    for i in range(3):
        assert torch.allclose(actions[i], want[i], atol=1e-6), i


def test_every_old_entry_of_the_league_meets_an_opponent_of_its_own(tmp_path):
    """`types: [old, old, old]` is a league of three earlier versions at a time, not one that all these scenes share."""
    checkpoint(tmp_path / 'start.pth', 20, seed=1)
    nn = tmp_path / 'nn'
    os.makedirs(nn)
    past = [checkpoint(nn / f'ep_{i}.pth', 20, seed=2 + i) for i in range(6)]
    for i in range(6):
        os.utime(nn / f'ep_{i}.pth', (time.time() - 60 + i, time.time() - 60 + i))
    league = lg.League(6, 'cpu', str(tmp_path / 'start.pth'), types=('old', 'old', 'old'), ckpt_dir=str(nn), refresh=1, obs_dim=20)
    assert league.kinds() == ['old'] * 6
    obs, met = torch.randn(1, 2, 20).expand(6, 2, 20), set()
    for _ in range(12):
        actions = league.actions(obs)
        who = [next(k for k, m in enumerate(past) if torch.allclose(actions[i], by_hand(m, obs[i]), atol=1e-4)) for i in range(6)]
        assert who[:3] == who[3:] and 5 not in who                  # scenes of one entry share; the newest is `latest`, not `old`
        assert len(set(who[:3])) == 3                               # enough versions: three different ones
        met |= set(who)
    assert met == {0, 1, 2, 3, 4}


def pool(tmp_path, versions, **more):
    """A league with `versions` saved checkpoints, the oldest ep_0."""
    checkpoint(tmp_path / 'start.pth', 20, seed=1)
    nn = tmp_path / 'nn'
    os.makedirs(nn)
    for i in range(versions):
        checkpoint(nn / f'ep_{i}.pth', 20, seed=2 + i)
        os.utime(nn / f'ep_{i}.pth', (time.time() - 60 + i, time.time() - 60 + i))
    return lg.League(ckpt_dir=str(nn), start=str(tmp_path / 'start.pth'), device='cpu', obs_dim=20, **more)


def test_league_scores_the_goals_against_every_opponent_apart(tmp_path):
    """Goals are booked to the version that played the scene at that moment, whatever its place in `types`."""
    league = pool(tmp_path, 3, scenes=8, types=('latest', 'old', 'old', 'start'), refresh=1)
    league.actions(torch.randn(8, 2, 20))
    who = [os.path.basename(league.playing(kind).path) for kind in league.rows for _ in league.rows[kind]]
    assert sorted(who) == ['ep_0.pth', 'ep_0.pth', 'ep_1.pth', 'ep_1.pth', 'ep_2.pth', 'ep_2.pth', 'start.pth', 'start.pth']
    goals = torch.zeros(8, 2, dtype=torch.bool)
    goals[[0, 4], 0] = True                                         # latest = ep_2: we score in both its scenes
    goals[[3], 1] = True                                            # the start scores once
    league.count(goals)
    league.count(goals)
    scores = {os.path.basename(path): score for path, score in league.scores().items()}
    assert scores['ep_2.pth'] == (4, 0) and scores['start.pth'] == (0, 2)
    assert scores.get('ep_0.pth', (0, 0)) == (0, 0) == scores.get('ep_1.pth', (0, 0))


def test_league_with_priority_meets_the_versions_it_loses_to_more_often(tmp_path):
    """`priority` p: an older version is drawn with the chance (share of the goals it takes) ** p. The one that takes most of
    the goals comes most, the one that takes few still comes, and one never met counts as an even opponent."""
    league = pool(tmp_path, 5, scenes=1, types=('old',), refresh=1, priority=2.0)
    path = lambda i: str(tmp_path / 'nn' / f'ep_{i}.pth')
    league.book(path(0), 400, 1600)                                 # takes 80% of the goals
    league.book(path(1), 1600, 400)                                 # 20%
    league.book(path(2), 1000, 1000)
    league.keep = 1.0                                               # the scores stay as they are here
    met = [0] * 5
    for _ in range(3000):
        league.refresh_now()
        met[int(os.path.basename(league.nets['old', 0].path)[3])] += 1
    want = [w / (.64 + .04 + .25 + .25) for w in (.64, .04, .25, .25)]          # ep_4 is the newest: `latest`, not `old`
    assert met[4] == 0
    assert all(abs(m / 3000 - w) < 0.04 for m, w in zip(met, want)), (met, want)


def test_league_without_priority_draws_all_versions_alike_whatever_the_scores(tmp_path):
    league = pool(tmp_path, 4, scenes=1, types=('old',), refresh=1)
    league.book(str(tmp_path / 'nn' / 'ep_0.pth'), 0, 5000)
    met = [0] * 4
    for _ in range(1500):
        league.refresh_now()
        met[int(os.path.basename(league.nets['old', 0].path)[3])] += 1
    assert met[3] == 0 and all(abs(m / 1500 - 1 / 3) < 0.06 for m in met[:3]), met


def test_league_with_priority_still_gives_every_old_entry_a_version_of_its_own(tmp_path):
    league = pool(tmp_path, 5, scenes=3, types=('old', 'old', 'old'), refresh=1, priority=4.0)
    league.book(str(tmp_path / 'nn' / 'ep_0.pth'), 0, 5000)
    for _ in range(50):
        league.refresh_now()
        assert len({league.nets['old', k].path for k in range(3)}) == 3


def test_league_forgets_old_goals_as_the_learner_changes(tmp_path):
    """A score is of the learner as it was: every refresh keeps the part `keep` of it."""
    league = pool(tmp_path, 3, scenes=1, types=('old',), refresh=1)
    path = str(tmp_path / 'nn' / 'ep_0.pth')
    league.book(path, 100, 300)
    league.keep = 0.5
    league.refresh_now()
    league.refresh_now()
    assert league.scores()[path] == (25, 75)


def test_league_refuses_a_negative_priority(tmp_path):
    with pytest.raises(ValueError, match='priority'):
        pool(tmp_path, 1, scenes=1, priority=-1.0)


def test_league_keeps_its_opponents_when_a_checkpoint_does_not_load(tmp_path, capsys):
    checkpoint(tmp_path / 'start.pth', 20, seed=1)
    nn = tmp_path / 'nn'
    os.makedirs(nn)
    good = checkpoint(nn / 'ep_1.pth', 20, seed=2)
    os.utime(nn / 'ep_1.pth', (time.time() - 20, time.time() - 20))
    league = lg.League(2, 'cpu', str(tmp_path / 'start.pth'), types=('latest',), ckpt_dir=str(nn), refresh=1, obs_dim=20)
    obs = torch.randn(2, 2, 20)
    assert torch.allclose(league.actions(obs)[0], by_hand(good, obs[0]), atol=1e-6)
    (nn / 'ep_2.pth').write_bytes(b'half a file')                   # a checkpoint that is being written
    for _ in range(3):
        assert torch.allclose(league.actions(obs)[0], by_hand(good, obs[0]), atol=1e-6)
    assert capsys.readouterr().out.count('ep_2.pth') == 1           # said once


def test_league_refuses_what_it_cannot_play(tmp_path):
    checkpoint(tmp_path / 'start.pth', 20, seed=1)
    with pytest.raises(ValueError, match='unknown'):
        lg.League(2, 'cpu', str(tmp_path / 'start.pth'), types=('latest', 'smart'))
    with pytest.raises(ValueError, match='start'):
        lg.League(2, 'cpu', None)
    with pytest.raises(ValueError, match='wider'):
        lg.League(2, 'cpu', str(tmp_path / 'start.pth'), obs_dim=14)


def test_league_deals_its_rival_scenes_to_the_newest_checkpoints_of_other_runs(tmp_path):
    start = checkpoint(tmp_path / 'start.pth', 20, seed=1)
    a, b = tmp_path / 'a', tmp_path / 'b'
    os.makedirs(a)                                                  # run b has not made its directory yet
    league = lg.League(5, 'cpu', str(tmp_path / 'start.pth'), types=('rival', 'rival', 'start'), rivals=[str(a), str(b)],
                       refresh=1, obs_dim=20)
    assert league.kinds() == ['rival', 'rival', 'start', 'rival', 'rival']
    obs = torch.randn(5, 2, 20)
    for i in range(5):                                              # nothing saved anywhere: every scene meets `start`
        assert torch.allclose(league.actions(obs)[i], by_hand(start, obs[i]), atol=1e-6), i
    checkpoint(a / 'ep_1.pth', 20, seed=2)
    os.utime(a / 'ep_1.pth', (time.time() - 20, time.time() - 20))
    newest_a = checkpoint(a / 'ep_2.pth', 20, seed=3)
    actions = league.actions(obs)                                   # the rival scenes in turn: a, b, a, b
    for i, model in enumerate((newest_a, start, start, newest_a, start)):
        assert torch.allclose(actions[i], by_hand(model, obs[i]), atol=1e-6), i
    os.makedirs(b)
    only_b = checkpoint(b / 'ep_1.pth', 20, seed=4)
    actions = league.actions(obs)
    for i, model in enumerate((newest_a, only_b, start, newest_a, only_b)):
        assert torch.allclose(actions[i], by_hand(model, obs[i]), atol=1e-6), i


def test_league_with_fewer_scenes_than_types_plays_the_types_it_has(tmp_path):
    start = checkpoint(tmp_path / 'start.pth', 20, seed=1)
    for types, rivals in ((('latest', 'latest', 'old', 'start'), None), (('rival', 'start'), [str(tmp_path / 'a'), str(tmp_path / 'b')])):
        league = lg.League(1, 'cpu', str(tmp_path / 'start.pth'), types=types, rivals=rivals, obs_dim=20)      # one scene: a film
        obs = torch.randn(1, 2, 20)
        assert torch.allclose(league.actions(obs)[0], by_hand(start, obs[0]), atol=1e-6)


def test_league_wants_rival_runs_for_rival_scenes_and_the_other_way_round(tmp_path):
    checkpoint(tmp_path / 'start.pth', 20, seed=1)
    with pytest.raises(ValueError, match='rivals'):
        lg.League(2, 'cpu', str(tmp_path / 'start.pth'), types=('rival', 'start'))
    with pytest.raises(ValueError, match='rivals'):
        lg.League(2, 'cpu', str(tmp_path / 'start.pth'), types=('latest', 'start'), rivals=[str(tmp_path)])


def skills_checkpoint(path, width, proprio, latent, seed):
    """A file with the keys a checkpoint of the network `skills_actor` has: a head that names a skill from the
    whole observation, and the skills' actor over (own sensors, skill)."""
    g = torch.Generator().manual_seed(seed)
    model = checkpoint(path, proprio + latent, seed)
    for name in ('running_mean', 'running_var', 'count'):
        del model[f'running_mean_std.{name}']                   # this network normalises inside
    model['a2c_network.low_mean'] = torch.randn(proprio + latent, generator=g)
    model['a2c_network.low_var'] = torch.rand(proprio + latent, generator=g) + 0.5
    model['a2c_network.high_norm.running_mean'] = torch.randn(width, generator=g).double()
    model['a2c_network.high_norm.running_var'] = (torch.rand(width, generator=g) + 0.5).double()
    model['a2c_network.high_mlp.0.weight'] = torch.randn(12, width, generator=g) * 0.3
    model['a2c_network.high_mlp.0.bias'] = torch.randn(12, generator=g) * 0.1
    model['a2c_network.high_out.weight'] = torch.randn(latent, 12, generator=g)
    model['a2c_network.high_out.bias'] = torch.randn(latent, generator=g) * 0.1
    torch.save({'model': model}, path)
    return model


def test_frozen_actor_plays_a_checkpoint_of_the_skills_network(tmp_path):
    width, proprio, latent = 20, 9, 4
    model = skills_checkpoint(tmp_path / 's.pth', width, proprio, latent, seed=2)
    actor = lg.FrozenActor(str(tmp_path / 's.pth'), 'cpu')
    obs = torch.randn(7, width + 3) * 2                         # a wider observation: it reads the first numbers
    assert actor.width == width

    take = lambda key: model[f'a2c_network.{key}'].float()
    x = ((obs[:, :width] - take('high_norm.running_mean')) / (take('high_norm.running_var') + 1e-5).sqrt()).clamp(-5, 5)
    x = torch.relu(x @ take('high_mlp.0.weight').T + take('high_mlp.0.bias'))
    z = torch.nn.functional.normalize(x @ take('high_out.weight').T + take('high_out.bias'), dim=-1)
    low = ((torch.cat([obs[:, :proprio], z], dim=-1) - take('low_mean')) / (take('low_var') + 1e-5).sqrt()).clamp(-5, 5)
    for i in (0, 2):
        low = torch.relu(low @ take(f'actor_mlp.{i}.weight').T + take(f'actor_mlp.{i}.bias'))
    expected = (low @ take('mu.weight').T + take('mu.bias')).clamp(-1, 1)
    assert torch.allclose(actor.act(obs), expected, atol=1e-6)


def test_frozen_actor_agrees_with_the_skills_network_itself(tmp_path):
    from tests.test_skills_network import OBS, build, skills_checkpoint as ase_checkpoint
    ase_checkpoint(tmp_path / 'ase.pth')
    net = build(checkpoint=str(tmp_path / 'ase.pth'))
    net.train()
    net({'obs': torch.randn(64, OBS) + 1.0, 'is_train': True})          # the head's normaliser has seen something
    torch.save({'model': {f'a2c_network.{key}': value for key, value in net.state_dict().items()}}, tmp_path / 'run.pth')
    actor = lg.FrozenActor(str(tmp_path / 'run.pth'), 'cpu')
    obs = torch.randn(9, OBS)
    assert torch.allclose(actor.act(obs), net.eval()({'obs': obs})[0].clamp(-1, 1), atol=1e-5)


def test_frozen_skills_can_be_played_under_a_skill_named_from_outside(tmp_path):
    """For a head that acts in the skills' space: the env plays the frozen skills under the skill vector the
    policy names. Under the checkpoint's own skill that is the checkpoint's action; the vector need not be a unit one."""
    width, proprio, latent = 20, 9, 4
    skills_checkpoint(tmp_path / 's.pth', width, proprio, latent, seed=2)
    actor = lg.FrozenActor(str(tmp_path / 's.pth'), 'cpu')
    obs = torch.randn(7, width) * 2
    z = actor.skill(obs)
    assert z.shape == (7, latent) and torch.allclose(z.norm(dim=-1), torch.ones(7), atol=1e-6)
    assert actor.latent == latent
    assert torch.allclose(actor.act_under(obs, z), actor.act(obs), atol=1e-6)
    assert torch.allclose(actor.act_under(obs, 3.0 * z), actor.act(obs), atol=1e-6), 'it is made a unit vector'
    other = actor.act_under(obs, torch.roll(z, 1, dims=-1))
    assert not torch.allclose(other, actor.act(obs), atol=1e-3)
    assert torch.isfinite(actor.act_under(obs, torch.zeros(7, latent))).all()


def test_only_a_skills_checkpoint_has_skills_to_name(tmp_path):
    checkpoint(tmp_path / 'plain.pth', 12, seed=1)
    actor = lg.FrozenActor(str(tmp_path / 'plain.pth'), 'cpu')
    with pytest.raises(ValueError, match='skills_actor'):
        actor.act_under(torch.randn(3, 12), torch.randn(3, 4))


def test_frozen_actor_plays_the_team_network_of_a_skills_checkpoint(tmp_path):
    """A `skills_actor` with `team_units` names its skill with two networks; an opponent from such a checkpoint
    must play both, or the league and the measures play another team than the one that was trained."""
    from tests.test_skills_network import OBS, build, skills_checkpoint as ase_checkpoint
    ase_checkpoint(tmp_path / 'ase.pth')
    net = build(checkpoint=str(tmp_path / 'ase.pth'), team_units=[10, 7])
    net.train()
    net({'obs': torch.randn(64, OBS) + 1.0, 'is_train': True})
    with torch.no_grad():
        net.team_out.weight.normal_(std=0.5)
    torch.save({'model': {f'a2c_network.{key}': value for key, value in net.state_dict().items()}}, tmp_path / 'run.pth')
    actor = lg.FrozenActor(str(tmp_path / 'run.pth'), 'cpu')
    obs = torch.randn(9, OBS)
    assert torch.allclose(actor.skill(obs), net.eval().skill(obs), atol=1e-5)
    assert torch.allclose(actor.act(obs), net({'obs': obs})[0].clamp(-1, 1), atol=1e-5)

    with torch.no_grad():                                           # its other output: added at the skills' last layer
        net.team_last.weight.normal_(std=0.5)
    torch.save({'model': {f'a2c_network.{key}': value for key, value in net.state_dict().items()}}, tmp_path / 'last.pth')
    actor = lg.FrozenActor(str(tmp_path / 'last.pth'), 'cpu')
    played = net({'obs': obs})[0].clamp(-1, 1)
    assert torch.allclose(actor.act(obs), played, atol=1e-5)
    assert not torch.allclose(actor.act_under(obs, actor.skill(obs)), played, atol=1e-3), 'under a skill from outside: the skills alone'


def test_frozen_actor_plays_a_team_network_with_a_norm(tmp_path):
    """`team_norm: rms`: the opponent from such a checkpoint norms the team network's features as the network does."""
    from tests.test_skills_network import OBS, build, skills_checkpoint as ase_checkpoint
    ase_checkpoint(tmp_path / 'ase.pth')
    net = build(checkpoint=str(tmp_path / 'ase.pth'), team_units=[10, 7], team_norm='rms')
    net.train()
    net({'obs': torch.randn(64, OBS) + 1.0, 'is_train': True})
    with torch.no_grad():
        net.team_out.weight.normal_(std=0.5)
        net.team_last.weight.normal_(std=0.5)
        net.team_norm.weight.uniform_(0.5, 2.0)
    torch.save({'model': {f'a2c_network.{key}': value for key, value in net.state_dict().items()}}, tmp_path / 'run.pth')
    actor = lg.FrozenActor(str(tmp_path / 'run.pth'), 'cpu')
    obs = torch.randn(9, OBS)
    assert torch.allclose(actor.skill(obs), net.eval().skill(obs), atol=1e-5)
    assert torch.allclose(actor.act(obs), net({'obs': obs})[0].clamp(-1, 1), atol=1e-5)
    net.team_norm.weight.data.fill_(1.0)                            # and the test sees the norm: without the gain it plays otherwise
    assert not torch.allclose(actor.act(obs), net({'obs': obs})[0].clamp(-1, 1), atol=1e-3)
