"""The network `skills_actor` (rl_games.algos_torch.skills_network): a head that reads the whole observation and
names a skill, on top of an actor trained with ASE that turns the robot's own sensors and that skill into an
action. Pure torch."""
import pytest
import torch

from rl_games.algos_torch import model_builder, network_builder
from rl_games.algos_torch import skills_network as sn

PROPRIO, LATENT, GAME, ACTIONS = 6, 4, 5, 3
OBS = PROPRIO + GAME


def network_params(activation='relu', **skills):
    return {'name': 'skills_actor', 'separate': True,
            'space': {'continuous': {'mu_activation': 'None', 'sigma_activation': 'None',
                                     'mu_init': {'name': 'default'}, 'sigma_init': {'name': 'const_initializer', 'val': -1.0},
                                     'fixed_sigma': True}},
            'mlp': {'units': [16, 8], 'activation': activation, 'initializer': {'name': 'default'}},
            'skills': {'proprio_dim': PROPRIO, 'latent_dim': LATENT, 'high_units': [12], **skills}}


def build(obs=OBS, normalize_input=False, **skills):
    builder = sn.SkillsBuilder()
    builder.load(network_params(**skills))
    return builder.build('a2c', actions_num=ACTIONS, input_shape=(obs,), value_size=1, num_seqs=1, normalize_input=normalize_input)


def skills_checkpoint(path, seed=3, width=PROPRIO + LATENT, units=(16, 8)):
    """What a run of `ase_continuous` saves of its policy: a plain actor over (own sensors, latent)."""
    torch.manual_seed(seed)
    params = network_params()
    params['mlp']['units'] = list(units)
    builder = network_builder.A2CBuilder()
    builder.load({key: value for key, value in params.items() if key != 'skills'})
    net = builder.build('a2c', actions_num=ACTIONS, input_shape=(width,), value_size=1, num_seqs=1)
    for weight in net.parameters():
        torch.nn.init.normal_(weight, std=0.4)
    model = {f'a2c_network.{key}': value.clone() for key, value in net.state_dict().items()}
    model['running_mean_std.running_mean'] = torch.randn(width).double()
    model['running_mean_std.running_var'] = (torch.rand(width) + 0.5).double()
    model['running_mean_std.count'] = torch.tensor(1000)
    torch.save({'model': model}, path)
    return model


def low_by_hand(model, proprio, z):
    """The checkpoint's mean action for these sensors under the skill z."""
    x = torch.cat([proprio, z], dim=-1)
    x = ((x - model['running_mean_std.running_mean'].float()) / (model['running_mean_std.running_var'].float() + 1e-5).sqrt()).clamp(-5, 5)
    for i in (0, 2):
        x = torch.relu(x @ model[f'a2c_network.actor_mlp.{i}.weight'].T + model[f'a2c_network.actor_mlp.{i}.bias'])
    return x @ model['a2c_network.mu.weight'].T + model['a2c_network.mu.bias']


def test_it_is_registered_under_its_name():
    assert isinstance(model_builder.NetworkBuilder().network_factory.create('skills_actor'), sn.SkillsBuilder)


def test_the_action_is_the_skills_checkpoints_under_the_skill_the_head_names(tmp_path):
    model = skills_checkpoint(tmp_path / 'skills.pth')
    net = build(checkpoint=str(tmp_path / 'skills.pth')).eval()
    obs = torch.randn(9, OBS) * 2
    z = net.skill(obs)
    assert z.shape == (9, LATENT) and torch.allclose(z.norm(dim=-1), torch.ones(9), atol=1e-6)      # a unit vector, as in ASE
    assert (z[0] - z[1]).abs().max() > 1e-3                                                         # read off the observation
    mu, sigma, value, states = net({'obs': obs, 'is_train': False})
    assert torch.allclose(mu, low_by_hand(model, obs[:, :PROPRIO], z), atol=1e-5)
    assert torch.equal(net.sigma.data, model['a2c_network.sigma'])
    assert value.shape == (9, 1) and states is None


def test_the_skills_see_the_robots_own_sensors_only(tmp_path):
    skills_checkpoint(tmp_path / 'skills.pth')
    net = build(checkpoint=str(tmp_path / 'skills.pth')).eval()
    obs = torch.randn(5, OBS)
    other = obs.clone()
    other[:, PROPRIO:] += 3.0                       # another game, the same body
    z = net.skill(obs)
    assert torch.allclose(net.act_under(obs, z), net.act_under(other, z), atol=1e-6)
    assert not torch.allclose(net.skill(obs), net.skill(other), atol=1e-3)


def test_both_the_head_and_the_skills_are_trained(tmp_path):
    skills_checkpoint(tmp_path / 'skills.pth')
    net = build(checkpoint=str(tmp_path / 'skills.pth')).train()
    mu = net({'obs': torch.randn(32, OBS), 'is_train': True})[0]
    mu.pow(2).sum().backward()
    grads = {name: weight.grad for name, weight in net.named_parameters()}
    for name in ('high_mlp.0.weight', 'high_out.weight', 'actor_mlp.0.weight', 'mu.weight'):
        assert grads[name] is not None and grads[name].abs().sum() > 0, name


def test_the_value_loss_does_not_train_the_head(tmp_path):
    """The value head reads the skill the head named; its loss must not come back through that skill and teach
    the head to name skills that explain the value (it broke the 2v2 runs on skills, 14 Dec)."""
    skills_checkpoint(tmp_path / 'skills.pth')
    net = build(checkpoint=str(tmp_path / 'skills.pth')).train()
    value = net({'obs': torch.randn(32, OBS), 'is_train': True})[2]
    value.pow(2).sum().backward()
    grads = {name: weight.grad for name, weight in net.named_parameters()}
    for name in ('high_mlp.0.weight', 'high_mlp.0.bias', 'high_out.weight', 'high_out.bias'):
        assert grads[name] is None or grads[name].abs().sum() == 0, name
    for name in ('critic_mlp.0.weight', 'value.weight'):
        assert grads[name] is not None and grads[name].abs().sum() > 0, name


def test_the_heads_normaliser_learns_in_training_only_and_the_skills_never_moves(tmp_path):
    model = skills_checkpoint(tmp_path / 'skills.pth')
    net = build(checkpoint=str(tmp_path / 'skills.pth'))
    obs = torch.randn(64, OBS) + 4.0
    net.eval()
    net({'obs': obs, 'is_train': False})
    assert net.high_norm.count == 1 and torch.equal(net.high_norm.running_mean, torch.zeros(OBS, dtype=net.high_norm.running_mean.dtype))
    net.train()
    net({'obs': obs, 'is_train': True})
    assert net.high_norm.count == 65 and (net.high_norm.running_mean - 4.0).abs().max() < 1.0
    assert torch.equal(net.low_mean, model['running_mean_std.running_mean'].float())
    assert torch.equal(net.low_var, model['running_mean_std.running_var'].float())


def test_hold_norm_keeps_the_heads_normaliser_as_it_was_loaded(tmp_path):
    """A saved head goes on in another game: with `hold_norm` its inputs keep the scale its weights were trained with."""
    skills_checkpoint(tmp_path / 'skills.pth')
    path, obs = str(tmp_path / 'skills.pth'), torch.randn(64, OBS) + 5.0
    first = build(checkpoint=path).train()
    first({'obs': torch.randn(64, OBS)})
    net = build(checkpoint=path, hold_norm=True)
    net.load_state_dict(first.state_dict())
    before = {key: value.clone() for key, value in net.high_norm.state_dict().items()}
    net.train()
    net({'obs': obs})
    net.eval().train()
    net({'obs': obs})
    assert net.training and all(torch.equal(value, before[key]) for key, value in net.high_norm.state_dict().items())
    first({'obs': obs})
    assert not torch.equal(first.high_norm.running_mean, before['running_mean'])        # without it they move


def test_a_saved_network_plays_the_same_without_the_skills_checkpoint(tmp_path):
    skills_checkpoint(tmp_path / 'skills.pth')
    net = build(checkpoint=str(tmp_path / 'skills.pth'))
    net.train()
    net({'obs': torch.randn(64, OBS) + 1.0, 'is_train': True})
    torch.manual_seed(11)
    other = build()                                 # no checkpoint: a network to load a saved run into
    other.load_state_dict(net.state_dict())
    obs = torch.randn(7, OBS)
    assert torch.allclose(net.eval()({'obs': obs})[0], other.eval()({'obs': obs})[0], atol=1e-6)


def test_it_refuses_what_it_cannot_play(tmp_path):
    skills_checkpoint(tmp_path / 'skills.pth')
    path = str(tmp_path / 'skills.pth')
    with pytest.raises(ValueError, match='normalize_input'):          # it normalises its two inputs itself
        build(checkpoint=path, normalize_input=True)
    with pytest.raises(ValueError, match='proprio_dim'):
        build(obs=PROPRIO - 1, checkpoint=path)
    with pytest.raises(ValueError, match='unknown'):
        build(checkpoint=path, speed=3)
    skills_checkpoint(tmp_path / 'wide.pth', width=PROPRIO + LATENT + 2)
    with pytest.raises(ValueError, match='reads 12'):                 # the checkpoint's actor reads 12 numbers, not 6 + 4
        build(checkpoint=str(tmp_path / 'wide.pth'))
    skills_checkpoint(tmp_path / 'deep.pth', units=(16, 16))
    with pytest.raises(ValueError, match='mlp'):                      # another actor than network.mlp describes
        build(checkpoint=str(tmp_path / 'deep.pth'))
    builder = sn.SkillsBuilder()
    params = network_params()
    del params['skills']['latent_dim']
    with pytest.raises(ValueError, match='latent_dim'):
        builder.load(params)


def build_naming_skills(tmp_path, actions_num=LATENT, **skills):
    skills_checkpoint(tmp_path / 'ase.pth')
    builder = sn.SkillsBuilder()
    builder.load(network_params(checkpoint=str(tmp_path / 'ase.pth'), **{'act': 'skill', 'joints': ACTIONS, 'skill_sigma': 0.05, **skills}))
    return builder.build('a2c', actions_num=actions_num, input_shape=(OBS,), value_size=1, num_seqs=1)


def test_with_act_skill_the_action_is_the_skill_vector_and_its_noise_is_in_that_space(tmp_path):
    """A head trained by noise on the joints learns through the skills network's slope, which in a 2v2 match was
    too weak a signal (14 Dec). With `act: skill` the env plays the skills (its `skills` setting) and this
    network's action is the unit skill vector with noise of `skill_sigma` on it."""
    net = build_naming_skills(tmp_path).eval()                 # in training the head's normaliser moves between two calls
    obs = torch.randn(11, OBS)
    mu, logstd, value, _ = net({'obs': obs})
    assert mu.shape == (11, LATENT) and torch.allclose(mu, net.skill(obs))
    assert torch.allclose(logstd, torch.full((11, LATENT), 0.05).log())
    assert value.shape == (11, 1)
    mu.pow(2).sum().backward(retain_graph=True)
    (mu * torch.randn(11, LATENT)).sum().backward()
    assert net.high_out.weight.grad.abs().sum() > 0
    for name, weight in net.named_parameters():
        if name.startswith(('actor_mlp', 'mu.', 'sigma')):
            assert weight.grad is None or weight.grad.abs().sum() == 0, f'{name}: the skills are the env\'s now'


def test_a_network_that_names_skills_loads_a_run_of_the_one_that_moves_joints(tmp_path):
    usual = build(checkpoint=None).eval()
    net = build_naming_skills(tmp_path).eval()
    net.load_state_dict(usual.state_dict())                     # strict: the same weights under the same names
    obs = torch.randn(5, OBS)
    assert torch.allclose(net({'obs': obs})[0], usual.skill(obs))


def test_act_skill_refuses_what_does_not_fit(tmp_path):
    with pytest.raises(ValueError, match='the env plays the skills'):
        build_naming_skills(tmp_path, actions_num=ACTIONS)      # the env is not playing the skills
    with pytest.raises(ValueError, match='needs network.skills.joints'):
        build_naming_skills(tmp_path, joints=None)
    with pytest.raises(ValueError, match='skill_sigma is more than 0'):
        build_naming_skills(tmp_path, skill_sigma=0.0)
    with pytest.raises(ValueError, match='act is joints or skill'):
        build_naming_skills(tmp_path, act='both')


# --- a second network that names skills, beside the head (`team_units`) ------------------------------------------

def test_a_team_network_adds_to_what_the_head_names_and_starts_at_nothing(tmp_path):
    """Denys, 15 Dec: for 2v2 keep the skills and the head as they are and add a network that generates skill
    embeddings too. `team_units`: a second network over the same normalised observation whose output is added to
    the head's before the skill is made a unit vector. Its last layer starts at zero, so the network plays as it
    did; it runs every step, as the head does, and PPO trains it through the skills as it trains the head."""
    skills_checkpoint(tmp_path / 'skills.pth')
    torch.manual_seed(5)
    plain = build(checkpoint=str(tmp_path / 'skills.pth')).eval()
    team = build(checkpoint=str(tmp_path / 'skills.pth'), team_units=[10, 7]).eval()
    assert [m.out_features for m in team.team_mlp if isinstance(m, torch.nn.Linear)] == [10, 7]
    assert team.team_out.weight.shape == (LATENT, 7)
    assert (team.team_out.weight == 0).all() and (team.team_out.bias == 0).all()
    assert team.load_state_dict(plain.state_dict(), strict=False).unexpected_keys == []
    obs = torch.randn(9, OBS)
    assert torch.equal(team({'obs': obs})[0], plain({'obs': obs})[0]), 'it starts as the network without it'

    loss = team({'obs': obs})[0].sum()
    loss.backward()
    assert team.team_out.weight.grad.abs().sum() > 0, 'PPO reaches it through the skills'

    with torch.no_grad():
        team.team_out.weight.normal_(std=0.5)
    x = team.high_norm(obs)
    by_hand = torch.nn.functional.normalize(team.high_out(team.high_mlp(x)) + team.team_out(team.team_mlp(x)), dim=-1)
    assert torch.allclose(team.skill(obs), by_hand, atol=1e-6) and not torch.allclose(team.skill(obs), plain.skill(obs), atol=1e-3)
    assert torch.allclose(team.skill(obs).norm(dim=-1), torch.ones(9), atol=1e-5)
    assert not hasattr(plain, 'team_out'), 'without the setting there is no such network'


def test_the_team_network_also_adds_to_the_skills_last_layer(tmp_path):
    """Denys, 15 Dec: "mlp on top of ase, part of mlp output goes to the embeddings another part to the last layer
    and added to this layer, probably can zero out weights ... and then it goes to the actions". The team network
    has a second output, as wide as the skills' last hidden layer: it is added to what that layer gives, and the
    skills' output layer makes the joint targets of the sum. It starts at zero too. This way the new network can
    ask for a movement no skill vector names."""
    skills_checkpoint(tmp_path / 'skills.pth')
    torch.manual_seed(5)
    plain = build(checkpoint=str(tmp_path / 'skills.pth')).eval()
    team = build(checkpoint=str(tmp_path / 'skills.pth'), team_units=[10, 7]).eval()
    team.load_state_dict(plain.state_dict(), strict=False)
    assert team.team_last.weight.shape == (8, 7), 'as wide as the skills\' last hidden layer (mlp units [16, 8])'
    assert (team.team_last.weight == 0).all() and (team.team_last.bias == 0).all()
    obs = torch.randn(9, OBS)
    team({'obs': obs})[0].sum().backward()
    assert team.team_last.weight.grad.abs().sum() > 0, 'PPO reaches it through the output layer alone'

    with torch.no_grad():
        team.team_last.weight.normal_(std=0.5)
    mu, _, value, _ = team({'obs': obs})
    x = team.high_norm(obs)
    z = team.skill(obs)
    assert torch.allclose(z, plain.skill(obs), atol=1e-6), 'the embedding part is still at zero'
    low = team._low_input(obs, z)
    by_hand = team.mu(team.actor_mlp(low) + team.team_last(team.team_mlp(x)))
    assert torch.allclose(mu, by_hand, atol=1e-6) and not torch.allclose(mu, plain({'obs': obs})[0], atol=1e-3)
    assert torch.allclose(value, plain({'obs': obs})[2], atol=1e-6), 'the value head does not see it'
    assert torch.allclose(team.act_under(obs, z, team.team_last(team.team_mlp(x))), mu, atol=1e-6)
    assert torch.allclose(team.act_under(obs, z), plain({'obs': obs})[0], atol=1e-6), 'the skills alone, as before'

    with pytest.raises(ValueError, match='team_units'):             # the env plays the skills there: nowhere to add it
        build_naming_skills(tmp_path, team_units=[10])


def test_team_norm_puts_an_rms_norm_before_the_team_networks_two_outputs(tmp_path):
    """Denys, 15 Dec: "we might need a layernorm", "or rmsnorm". In the first run with the team network (g1a26) its
    hidden features shrank from rms 0.18 to 0.07 in 100 epochs. `team_norm: rms` makes them rms 1 (times a
    learnable gain that starts at 1) before both outputs read them; nothing of the head or the skills is normed,
    so with the two outputs at zero the network still plays as it did."""
    skills_checkpoint(tmp_path / 'skills.pth')
    torch.manual_seed(5)
    plain = build(checkpoint=str(tmp_path / 'skills.pth')).eval()
    team = build(checkpoint=str(tmp_path / 'skills.pth'), team_units=[10, 7], team_norm='rms').eval()
    team.load_state_dict(plain.state_dict(), strict=False)
    assert team.team_norm.weight.shape == (7,) and (team.team_norm.weight == 1).all()
    obs = torch.randn(9, OBS)
    assert torch.allclose(team({'obs': obs})[0], plain({'obs': obs})[0], atol=1e-6), 'both outputs start at zero'

    with torch.no_grad():
        team.team_out.weight.normal_(std=0.5)
        team.team_last.weight.normal_(std=0.5)
    x = team.high_norm(obs)
    hidden = team.team_mlp(x)
    normed = hidden / hidden.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    z = torch.nn.functional.normalize(team.high_out(team.high_mlp(x)) + team.team_out(normed), dim=-1)
    assert torch.allclose(team.skill(obs), z, atol=1e-5)
    by_hand = team.mu(team.actor_mlp(team._low_input(obs, z)) + team.team_last(normed))
    assert torch.allclose(team({'obs': obs})[0], by_hand, atol=1e-5)
    team({'obs': obs})[0].sum().backward()
    assert team.team_norm.weight.grad.abs().sum() > 0

    with pytest.raises(ValueError, match='team_norm'):
        build(checkpoint=str(tmp_path / 'skills.pth'), team_units=[10, 7], team_norm='batch')
    with pytest.raises(ValueError, match='team_norm'):              # nothing to norm without the team network
        build(checkpoint=str(tmp_path / 'skills.pth'), team_norm='rms')


def test_add_team_puts_the_team_network_into_a_saved_run(tmp_path):
    """A run saved without the team network goes on with one: `add_team` writes the checkpoint with the new
    weights (the last layer zero) and the optimiser knowing the new tensors, and it plays as before."""
    skills_checkpoint(tmp_path / 'skills.pth')
    plain = build(checkpoint=str(tmp_path / 'skills.pth'))
    optimizer = torch.optim.Adam(plain.parameters(), 1e-3)
    plain({'obs': torch.randn(16, OBS)})[0].sum().backward()
    optimizer.step()
    saved = {'model': {f'a2c_network.{key}': value.clone() for key, value in plain.state_dict().items()},
             'optimizer': optimizer.state_dict(), 'epoch': 7}
    torch.save(saved, tmp_path / 'run.pth')

    assert sn.add_team(str(tmp_path / 'run.pth'), str(tmp_path / 'team.pth'), [10, 7], seed=2) == 8      # tensors added
    state = torch.load(tmp_path / 'team.pth', weights_only=False)
    assert state['epoch'] == 7
    model = {key[len('a2c_network.'):]: value for key, value in state['model'].items()}
    team = build(team_units=[10, 7])
    team.load_state_dict(model)                                     # strict: every tensor is there, in its shape
    assert (team.team_out.weight == 0).all() and team.team_mlp[0].weight.abs().sum() > 0
    assert team.team_last.weight.shape == (8, 7) and (team.team_last.weight == 0).all()
    obs = torch.randn(9, OBS)
    assert torch.allclose(team.eval()({'obs': obs})[0], plain.eval()({'obs': obs})[0], atol=1e-6)
    again = torch.optim.Adam(team.parameters(), 1e-3)
    again.load_state_dict(state['optimizer'])                       # the old tensors keep their moments
    team.train()({'obs': torch.randn(16, OBS)})[0].sum().backward()
    again.step()
    assert team.team_out.weight.abs().sum() > 0

    with pytest.raises(ValueError, match='already has a team network'):
        sn.add_team(str(tmp_path / 'team.pth'), str(tmp_path / 'twice.pth'), [10, 7])
    assert sn.add_team(str(tmp_path / 'run.pth'), str(tmp_path / 'normed.pth'), [10, 7], norm='rms') == 9     # and the norm's gain
    normed = build(team_units=[10, 7], team_norm='rms')
    normed.load_state_dict({key[len('a2c_network.'):]: value
                            for key, value in torch.load(tmp_path / 'normed.pth', weights_only=False)['model'].items()})
    assert torch.allclose(normed.eval()({'obs': obs})[0], plain.eval()({'obs': obs})[0], atol=1e-6)
    torch.save({'model': {'a2c_network.actor_mlp.0.weight': torch.zeros(3, 3)}}, tmp_path / 'flat.pth')
    with pytest.raises(ValueError, match='not a checkpoint of the network skills_actor'):
        sn.add_team(str(tmp_path / 'flat.pth'), str(tmp_path / 'no.pth'), [10])


@pytest.mark.parametrize('activation', ['relu', 'elu'])
def test_one_activation_for_the_skills_the_head_and_the_team_network(tmp_path, activation):
    from rl_games.envs.mjlab_soccer.league import FrozenActor
    torch.manual_seed(5)
    net = build(activation=activation, team_units=[10, 7], team_norm='rms').eval()
    for weight in net.parameters():
        torch.nn.init.normal_(weight, std=0.4)
    kinds = {type(m).__name__.lower() for name, m in net.named_modules() if name.startswith(('actor_mlp', 'high_mlp', 'team_mlp'))}
    assert kinds & {'relu', 'elu'} == {activation}
    obs, f, w = torch.randn(9, OBS) * 2, getattr(torch.nn.functional, activation), net.state_dict()

    def through(name, x):
        for i in (0, 2) if name != 'high_mlp' else (0,):
            x = f(x @ w[f'{name}.{i}.weight'].T + w[f'{name}.{i}.bias'])
        return x

    seen = (obs / (1 + 1e-5) ** 0.5).clamp(-5, 5)
    team = through('team_mlp', seen)
    team = team / (team.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt() * w['team_norm.weight']
    z = through('high_mlp', seen) @ w['high_out.weight'].T + w['high_out.bias'] + team @ w['team_out.weight'].T + w['team_out.bias']
    z = torch.nn.functional.normalize(z, dim=-1)
    low = (torch.cat([obs[:, :PROPRIO], z], dim=-1) / (1 + 1e-5) ** 0.5).clamp(-5, 5)
    action = (through('actor_mlp', low) + team @ w['team_last.weight'].T + w['team_last.bias']) @ w['mu.weight'].T + w['mu.bias']
    assert torch.allclose(net({'obs': obs, 'is_train': False})[0], action, atol=1e-5)
    # a frozen opponent is told nothing: the checkpoint says it
    torch.save({'model': {f'a2c_network.{key}': value for key, value in w.items()}}, tmp_path / 'run.pth')
    assert torch.allclose(FrozenActor(str(tmp_path / 'run.pth'), 'cpu').act(obs), action.clamp(-1, 1), atol=1e-5)


def test_a_run_of_one_activation_does_not_load_into_a_network_of_the_other():
    relu, elu = build(), build(activation='elu')
    with pytest.raises(RuntimeError, match='elu'):
        elu.load_state_dict(relu.state_dict())
    with pytest.raises(RuntimeError, match='elu'):
        relu.load_state_dict(elu.state_dict())


def test_it_refuses_an_activation_a_frozen_opponent_could_not_play():
    with pytest.raises(ValueError, match='relu or elu'):
        build(activation='tanh')
