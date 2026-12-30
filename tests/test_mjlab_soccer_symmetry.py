"""G1 soccer on mjlab: the left-right mirror of a player's observation and action (for `symmetry_loss`)."""
import pytest
import torch

mjlab = pytest.importorskip('mjlab')
from importlib.metadata import version
if tuple(int(v) for v in version('mjlab').split('.')[:2]) < (1, 6):
    pytest.skip('the G1 soccer task needs mjlab 1.6 or newer', allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip('the G1 soccer game runs on the GPU', allow_module_level=True)

from rl_games.envs import mjlab_soccer_vecenv as ve
from rl_games.envs.mjlab_soccer import motion as mo
from rl_games.envs.mjlab_soccer import symmetry as sym

import os
if not os.path.isdir(mo.DEFAULT_DIRECTORY):
    pytest.skip(f'no LAFAN1 G1 clips in {mo.DEFAULT_DIRECTORY}', allow_module_level=True)

QUIET = dict(randomize=False, noise=False, pushes=False, report=0, seed=3)
FLIP_Y = torch.tensor([1.0, -1.0, 1.0])
FLIP_TURN = torch.tensor([-1.0, 1.0, -1.0])              # an angular velocity, or the vector part of a quaternion


def mirrored_world(env, generator, half):
    """Scenes `half`.. become the mirror image (in the plane y = 0) of scenes 0..half-1, which get random states in
    the air: every player's place, orientation, velocities and joints, and the ball."""
    game, device = env.game, env.device
    perm, sign = (torch.tensor(v, device=device) for v in sym.joint_maps())
    rand = lambda *shape: 2.0 * torch.rand(*shape, generator=generator, device=device) - 1.0
    flip_y, flip_turn = FLIP_Y.to(device), FLIP_TURN.to(device)
    both = lambda a, mirror: torch.cat([a, mirror(a)])
    for player, entity in enumerate(game.players):
        at = torch.tensor([3.5 * player - 1.75 * (len(game.players) - 1), 0.0], device=device)        # apart: nobody touches
        pos = torch.cat([rand(half, 2) * torch.tensor([0.6, 3.0], device=device) + at, 1.5 + 0.2 * rand(half, 1)], dim=-1)
        quat = torch.nn.functional.normalize(rand(half, 4), dim=-1)
        joints = entity.data.default_joint_pos[:half] + 0.15 * rand(half, mo.JOINTS)       # small: no limb touches the body
        joint_vel = rand(half, mo.JOINTS)
        lin, ang = rand(half, 3), 2.0 * rand(half, 3)
        game.set_player(player, None, both(pos, lambda a: a * flip_y),
                        both(quat, lambda a: torch.cat([a[:, :1], a[:, 1:] * flip_turn], dim=-1)),
                        both(joints, lambda a: a[:, perm] * sign),
                        torch.cat([both(lin, lambda a: a * flip_y), both(ang, lambda a: a * flip_turn)], dim=-1),
                        both(joint_vel, lambda a: a[:, perm] * sign))
    ball = torch.cat([5.0 * rand(half, 2), torch.full((half, 1), 0.11, device=device)], dim=-1)
    game.set_ball(None, both(ball, lambda a: a * flip_y), both(rand(half, 3) * torch.tensor([2.0, 2.0, 0.0], device=device), lambda a: a * flip_y))
    game.side[half:] = game.side[:half]
    game.refresh()


def test_the_joint_mirror_is_the_g1s_own_left_and_right():
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 16, team_size=0, **QUIET)
    entity = env.game.players[0]
    assert tuple(entity.joint_names) == sym.JOINT_NAMES
    perm, sign = sym.joint_maps()
    assert sorted(perm) == list(range(mo.JOINTS)) and [perm[j] for j in perm] == list(range(mo.JOINTS)), 'swapping twice is no swap'
    assert all(sign[j] == sign[perm[j]] for j in range(mo.JOINTS)) and set(sign) == {1.0, -1.0}
    default = entity.data.default_joint_pos[0].cpu()
    assert torch.allclose(default[perm] * torch.tensor(sign), default, atol=1e-6), 'the standing pose is its own mirror'
    reach = env.env.action_manager.get_term(env.game.names[0])._scale[0].cpu()
    assert torch.allclose(reach[perm], reach), 'an action of 1 reaches as far on the left as on the right'
    env.reset()
    mirrored_world(env, torch.Generator(device=env.device).manual_seed(5), 8)
    names = list(entity.body_names)
    partner = [names.index(n.replace('left_', 'RIGHT_').replace('right_', 'left_').replace('RIGHT_', 'right_')) for n in names]
    assert sum(i != j for i, j in enumerate(partner)) == 26, 'thirteen bodies a side'
    place = entity.data.body_link_pos_w
    gap = (place[8:] - place[:8][:, partner] * FLIP_Y.to(env.device)).abs().max()
    assert gap < 2e-3, f'every body of the mirrored robot is at the mirror place of its partner; largest gap {float(gap):.4f} m'


@pytest.mark.parametrize('team_size', [0, 2])
def test_a_mirrored_world_shows_the_mirrored_observation_and_mirrored_actions_keep_it_so(team_size):
    """What `symmetry_loss` relies on: `obs[:, obs_perm] * obs_sign` is what the player would see in the mirror image
    of its world, and `action[:, act_perm] * act_sign` is the action that does there what `action` does here. Two
    halves of an env, the second the mirror image of the first, are stepped with mirrored actions (in the air: no
    contact, so the physics is the same to rounding) until the five steps of history are all from after the start."""
    scenes, half = 16, 8
    players = max(1, 2 * team_size)
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', scenes * players, team_size=team_size, **QUIET)
    maps = sym.maps(team_size)
    obs_perm, obs_sign, act_perm, act_sign = (torch.tensor(maps[k], device=env.device) for k in ('obs_perm', 'obs_sign', 'act_perm', 'act_sign'))
    assert len(obs_perm) == len(obs_sign) == env.obs_dim and len(act_perm) == len(act_sign) == mo.JOINTS
    assert torch.equal(obs_perm[obs_perm], torch.arange(env.obs_dim, device=env.device)), 'the mirror of the mirror is the observation'
    assert torch.equal(obs_sign[obs_perm], obs_sign)
    assert (obs_sign < 0).sum() > 100 and (obs_perm != torch.arange(env.obs_dim, device=env.device)).sum() > 300
    generator = torch.Generator(device=env.device).manual_seed(9)
    env.reset()
    env.env.episode_length_buf[:] = 0
    mirrored_world(env, generator, half)
    for step in range(7):
        action = 0.15 * (2.0 * torch.rand(half * players, mo.JOINTS, generator=generator, device=env.device) - 1.0)
        obs, _, dones, _ = env.step(torch.cat([action, action[:, act_perm] * act_sign]))
        assert not dones.any()
    seen = obs['obs'].reshape(scenes, players, env.obs_dim)
    here, there = seen[:half], seen[half:]
    assert (here - there).abs().max() > 0.5, 'the two halves are not the same world'
    gap = (there - here[..., obs_perm] * obs_sign).abs() / (1.0 + there.abs())       # joint speeds are tens of rad/s
    worst = int(gap.max(dim=0).values.max(dim=0).values.argmax())
    assert gap.max() < 1e-2, f'largest gap {float(gap.max()):.4f} at observation index {worst}'
    assert gap.mean() < 5e-4


def test_the_maps_are_there_under_the_names_a_config_gives():
    for name, team_size in (('solo', 0), ('two_v_two', 2)):
        assert getattr(sym, name)() == sym.maps(team_size)


@pytest.mark.parametrize('team_size', [0, 3])
def test_a_two_footed_player_plays_the_mirrored_world_as_the_mirror_image(team_size):
    """`two_footed` (Denys, 24 Dec: "need to add symmetry loss"; the loss left the ball on one side 90% of the time, and
    the mean of a left and a right kick is no kick): a player whose goal lies to one side of its way to the ball is shown
    the mirror of what it sees and moves the mirror of what the policy says. So the policy meets a world and its mirror
    image as one and the same, and what it does in one is the mirror of what it does in the other, whatever the policy."""
    players = max(1, 2 * team_size)
    env = ve.MjlabSoccerVecEnv('mjlab_soccer', 32 * players, team_size=team_size, ball_info=team_size > 0, two_footed=True, **QUIET)
    env.reset()
    generator = torch.Generator(device='cuda').manual_seed(5)
    mirrored_world(env, generator, 16)
    env.game.heading[16:] = -env.game.heading[:16]          # what a player whose pose has no heading goes by
    env.both_feet.decide_anew(torch.ones(32, players, dtype=torch.bool, device='cuda'))
    obs = env._observations(env.env.observation_manager.compute())
    flip = env.both_feet.flip.clone()
    assert (flip[16:] == ~flip[:16]).all() and 0.2 < flip[:16].float().mean() < 0.8
    for key in ('obs', 'states'):
        a, b = obs[key].reshape(32, players, -1).split(16)
        assert torch.allclose(a[..., 465:], b[..., 465:], atol=1e-4), key
    act = (0.2 * torch.rand(16, players, mo.JOINTS, device='cuda', generator=generator) - 0.1)
    env.step(torch.cat([act, act]).reshape(-1, mo.JOINTS))
    perm, sign = (torch.tensor(v, device='cuda') for v in sym.joint_maps())
    moved = env.game.actions()
    assert torch.allclose(moved[16:], moved[:16][..., perm] * sign, atol=1e-6)
    assert ((moved[:16] == act).all(dim=-1) == ~flip[:16]).all(), 'one that is not mirrored moves as the policy says'
    for _ in range(6):                                      # until the five steps of history are all from after the start
        act = 0.2 * torch.rand(16, players, mo.JOINTS, device='cuda', generator=generator) - 0.1
        obs, *_ = env.step(torch.cat([act, act]).reshape(-1, mo.JOINTS))
    a, b = obs['states'].reshape(32, players, -1).split(16)
    same = ((a - b).abs() / (1.0 + a.abs())).amax(dim=-1) < 1e-2
    assert same.float().mean() > 0.9, 'all but the few whose limbs touch each other, where the physics is chaotic'
    assert (env.both_feet.flip[16:] == ~env.both_feet.flip[:16]).all()


def test_when_a_two_footed_player_changes_over():
    """The side is chosen while the ball is over SIDE_FAR away and kept nearer than that; far away it changes only when the
    goal is clearly (SIDE_SLACK) to the other side; a player placed anew chooses at once, wherever the ball is."""
    feet = sym.BothFeet(1, 1, 0, False, 'cpu')
    def game(ball, goal):                                   # the ball and the attacked goal in the player's frame
        obs = torch.zeros(1, 1, 465 + 14)
        obs[..., 465:467], obs[..., 473:475] = torch.tensor(ball), torch.tensor(goal)
        return obs
    left, right = [6.0, 6.0], [6.0, -6.0]
    feet.choose(game([1.0, 0.0], left))
    first = bool(feet.flip)
    feet.choose(game([1.0, 0.0], right))
    assert bool(feet.flip) == first, 'the ball is near: it goes on as it began'
    feet.choose(game([3.0, 0.0], right))
    assert bool(feet.flip) != first
    feet.choose(game([3.0, 0.0], [6.0, 0.05]))
    assert bool(feet.flip) != first, 'hardly to the other side'
    feet.choose(game([3.0, 0.0], left))
    assert bool(feet.flip) == first
    feet.decide_anew(torch.ones(1, 1, dtype=torch.bool))
    feet.choose(game([1.0, 0.0], right))
    assert bool(feet.flip) != first
    seen = game([3.0, 1.0], left)
    assert torch.equal(feet.shown(feet.shown(seen)), seen)
    with pytest.raises(ValueError, match='two_footed'):
        ve.MjlabSoccerVecEnv('mjlab_soccer', 4, team_size=0, two_footed=True, game_obs=False, latent={'dim': 8}, **QUIET)
