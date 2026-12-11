"""dm_control BoxHead soccer with the game as Warp kernels (rl_games/envs/dmc_soccer_wp.py), tested against
the torch env on the same physics, SoccerWarp.

Both envs are built with the same options. Before every step the physics and game state of the torch env is
copied into the Warp env, both get the same home actions, and what they return is compared. What a random
draw decides (a spawn, a throw-in, a random opponent) cannot match, the generators differ: those matches are
left out of the comparison of observations and are checked against the game's rules instead.

Needs CUDA and mujoco_warp; skipped without them.
"""

import math
import os

import pytest
import torch

pytest.importorskip('mujoco')
pytest.importorskip('dm_control.locomotion.soccer')
pytest.importorskip('mujoco_warp')
if not torch.cuda.is_available():
    pytest.skip('needs CUDA', allow_module_level=True)

from rl_games.envs.dmc_soccer_warp import SoccerWarp  # noqa: E402
from rl_games.envs.dmc_soccer_warp_sim import BALL_CLEARANCE, PLAYER_CLEARANCE, POST_CLEARANCE  # noqa: E402
from rl_games.envs.dmc_soccer_wp import SoccerWp  # noqa: E402

DEVICE = 'cuda:0'
GAME = dict(team_size=2, pitch_scale=0.6, enable_field_box=True, player_margin=2.5, terminate_on_goal=False,
            max_episode_steps=40, goal_w_score=150.0, goal_w_concede=0.0, vel_ball_w=0.5, vel_player_w=0.25,
            time_w=0.05, team_chase=True, dense_anneal_steps=0, seed=3, device=DEVICE)
LEAGUE = dict(GAME, opponent='league', league_refresh=62)     # league_ckpt_dir: the `snapshots` fixture adds it
SELF = dict(GAME, opponent='self')


@pytest.fixture(autouse=True)
def full_precision_matmul():
    """rl_games' Runner turns TF32 matrix products on for the whole process, so they are on here whenever a
    test that built a Runner ran before. With them a snapshot's forward pass depends on the batch it is in at
    the 1e-3 level, and the two envs batch the snapshots' rows differently: the comparison is made without."""
    before = torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.set_float32_matmul_precision(before[0])
    torch.backends.cuda.matmul.allow_tf32 = before[1]


@pytest.fixture(scope='module', autouse=True)
def snapshots(tmp_path_factory):
    """Three league snapshots (the recipe's network shape, random weights) in a folder of their own."""
    folder = tmp_path_factory.mktemp('league')
    g = torch.Generator().manual_seed(0)
    r = lambda *shape: torch.randn(*shape, generator=g)
    for i in range(3):
        model = {'running_mean_std.running_mean': r(113) * 0.5, 'running_mean_std.running_var': r(113).abs() + 0.5,
                 'a2c_network.actor_mlp.0.weight': r(64, 113) * 0.1, 'a2c_network.actor_mlp.0.bias': r(64) * 0.1,
                 'a2c_network.actor_mlp.2.weight': r(32, 64) * 0.15, 'a2c_network.actor_mlp.2.bias': r(32) * 0.1,
                 'a2c_network.mu.weight': r(3, 32) * 0.2, 'a2c_network.mu.bias': r(3) * 0.1}
        path = str(folder / f'last_test_ep_{100 + i}_rew_0.pth')
        torch.save({'model': model}, path)
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))     # the league orders snapshots by file time
    LEAGUE['league_ckpt_dir'] = str(folder)
    yield str(folder)
    LEAGUE.pop('league_ckpt_dir', None)


def pair(matches, mine_only=(), **cfg):
    controlled = 2 * cfg['team_size'] if cfg['opponent'] == 'self' else cfg['team_size']
    shared = {k: v for k, v in cfg.items() if k not in mine_only}
    return SoccerWp('test', matches * controlled, **cfg), SoccerWarp('test', matches * controlled, **shared)


def sync(mine, theirs):
    """Copy the torch env's physics and game state into the Warp env and recompute what follows from it."""
    a, b = mine, theirs.sim
    for name in ('qpos', 'qvel', 'sensordata', 'warmstart', 'goals', 'off_court'):
        getattr(a.sim, name).copy_(getattr(b, name))
    a.sim.physics.time.copy_(b.physics.time)
    a.pitch.copy_(b.pitch)
    a.steps.copy_(b.steps)
    a.done.copy_(b.done)
    a.kickoff_spawn.copy_(b.kickoff_spawn)
    a.prev_action.copy_(b.prev_action)
    a.observe_now(new_pitch=True)


def sync_counters(mine, theirs):
    mine.spell_kickoff.copy_(theirs._spell_kickoff)


def ball_into_goal(theirs, worlds, which):
    """Put the ball at rest in the middle of the goal box `which` (0: the home goal) of the matches `worlds`."""
    sim, lay = theirs.sim, theirs.sim.layout
    lower, upper = sim.physics._bank_lower[sim.pitch[worlds], which], sim.physics._bank_upper[sim.pitch[worlds], which]
    sim.qpos[worlds, lay.ball_q:lay.ball_q + 3] = 0.5 * (lower + upper)
    sim.qvel[worlds, lay.ball_d:lay.ball_d + 6] = 0.0
    reobserve(theirs)


def ball_off_court(theirs, worlds):
    sim, lay = theirs.sim, theirs.sim.layout
    field = sim.bank_field[sim.pitch[worlds], :2]
    sim.qpos[worlds, lay.ball_q:lay.ball_q + 2] = field * torch.tensor([0.5, 1.0], device=sim.device) + torch.tensor([0.0, 0.8], device=sim.device)
    sim.qpos[worlds, lay.ball_q + 2] = 0.4
    sim.qvel[worlds, lay.ball_d:lay.ball_d + 6] = 0.0
    reobserve(theirs)


def reobserve(theirs):
    theirs.sim.physics.refresh()
    theirs._obs = theirs.sim.observe()
    theirs._flatten(theirs._obs)


def close(a, b, what, atol, rtol=0.0):
    a, b = a.float(), b.float()
    assert a.shape == b.shape, f'{what}: shapes {tuple(a.shape)} and {tuple(b.shape)}'
    if a.numel() == 0:
        return 0.0
    gap = (a - b).abs() - rtol * b.abs()
    worst = float(gap.max())
    assert worst <= atol, f'{what}: off by {worst:.3g} at {int(gap.argmax())} of {a.numel()} (allowed {atol} + {rtol} relative)'
    return float((a - b).abs().max())


def same(a, b, what):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    assert a.shape == b.shape, f'{what}: shapes {tuple(a.shape)} and {tuple(b.shape)}'
    differ = (a.float().cpu() != b.float().cpu())
    assert not differ.any(), f'{what}: {int(differ.sum())} of {differ.numel()} differ, first at {int(differ.flatten().nonzero()[0])}'


def per_match(x, env):
    return torch.as_tensor(x.__array__() if hasattr(x, '__array__') and not torch.is_tensor(x) else x).reshape(env.num_matches, env.controlled)


def info(infos, key, env):
    value = infos[key]
    value = value.tensor if hasattr(value, 'tensor') else value
    return value.reshape(env.num_matches, env.controlled).float().cpu()


def run_together(cfg, matches=64, steps=130, events=None, mine_only=()):
    """Step both envs side by side. Returns what was seen, for the caller to check that the cases it is
    there for did happen. mine_only: the keys of cfg that only the Warp env takes."""
    mine, theirs = pair(matches, mine_only, **cfg)
    m, c, p = mine.num_matches, mine.controlled, mine.players
    first_theirs = theirs.reset()
    mine.reset()
    sync(mine, theirs)
    sync_counters(mine, theirs)
    close(mine.obs, first_theirs, 'first observation', atol=2e-4, rtol=1e-4)
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(11)
    seen = dict(goals=0, ended=0, timeouts=0, restarts=0, throw_ins=0, obs_gap=0.0, reward_gap=0.0, ctrl_gap=0.0, compared=0)
    # the matches whose away team acts on a random draw: their physics differs from the first step on
    if mine.league is not None:
        types = [mine.league.types[t] for t in mine.league.assign]
        random_world = torch.tensor([t in ('random', 'random_weak') for t in types], device=DEVICE)
    else:
        random_world = torch.zeros(m, dtype=torch.bool, device=DEVICE)
    for step in range(steps):
        if events is not None:
            events(step, theirs)
        sync(mine, theirs)
        resetting = theirs._new_episode.clone()
        thrown = ((theirs.sim.off_court != 0) & ~theirs.sim.kickoff_spawn & ~resetting) if not theirs.sim.field_box else torch.zeros_like(resetting)
        before = theirs.sim.geom_xpos[:, theirs.sim.layout.ball_geom, :2].clone()
        actions = torch.rand(m * c, 3, generator=generator, device=DEVICE) * 2 - 1
        obs_t, reward_t, done_t, infos_t = theirs.step(actions.clone())
        obs_m, reward_m, done_m, infos_m = mine.step(actions.clone())
        scored = (theirs.sim.goals != 0).any(dim=1) & ~resetting
        home_goal = theirs._net_goals  # not used for the comparison, only to count
        placed = (scored & (not cfg['terminate_on_goal'])) | resetting
        fair = ~random_world
        # the away actions that are not drawn
        if c < p:
            gap = close(mine.sim.ctrl[fair], theirs.sim.ctrl[fair], f'step {step}: actions sent to the physics', atol=2e-4)
            seen['ctrl_gap'] = max(seen['ctrl_gap'], gap)
            assert float(mine.sim.ctrl[random_world].abs().max()) <= 1.0
        # flags and counters, where the play was the same
        rows = fair.repeat_interleave(c).cpu()
        same(done_m.cpu()[rows], done_t.cpu()[rows], f'step {step}: done')
        same(torch.as_tensor(infos_m['time_outs']).cpu()[rows], infos_t['time_outs'].cpu()[rows], f'step {step}: time_outs')
        for key in ('scores', 'goal_diff', 'kickoff_spells', 'kickoff_goal_diff', 'vs_snapshot'):
            same(info(infos_m, key, mine)[fair.cpu()], info(infos_t, key, theirs)[fair.cpu()], f'step {step}: info {key}')
        same(mine.sim.off_court[fair], theirs.sim.off_court[fair], f'step {step}: off_court')
        # a throw-in draws where the ball lands, and the dense reward follows the ball
        paid = (fair & ~thrown).repeat_interleave(c)
        seen['reward_gap'] = max(seen['reward_gap'], close(reward_m[paid], reward_t[paid], f'step {step}: reward', atol=5e-4, rtol=1e-4))
        # observations where nothing was drawn in this step
        keep = (fair & ~placed & ~thrown).repeat_interleave(c)
        seen['obs_gap'] = max(seen['obs_gap'], close(obs_m[keep], obs_t[keep], f'step {step}: observation', atol=3e-2, rtol=3e-3))
        seen['compared'] += int(keep.sum())
        if mine.net_worlds.numel():
            kept = (fair & ~placed & ~thrown)[mine.net_worlds]
            ours = mine.net_in.reshape(mine.net_worlds.numel(), p - c, -1)[kept]
            close(ours, theirs._flat_away[mine.net_worlds][kept], f'step {step}: the snapshots\' input', atol=3e-2, rtol=3e-3)
        # a thrown-in ball comes back 70 to 90% of the way out, half a metre up
        if thrown.any():
            limit = theirs.sim.bank_field[theirs.sim.pitch, :2]
            origin = torch.maximum(torch.minimum(before, limit), -limit) if cfg['pitch_scale'] < 1 else before
            now = mine.sim.geom_xpos[:, mine.sim.layout.ball_geom]
            ratio = (now[:, :2] / origin)[thrown]
            assert bool(((ratio > 0.69) & (ratio < 0.91)).all()), f'step {step}: a throw-in landed at {ratio.min():.3f} to {ratio.max():.3f} of the way out'
            # dropped from 0.5 in the ball joint's own coordinate (the geom's centre is a radius above it)
            height = mine.sim.qpos[thrown, mine.sim.layout.ball_q + 2]
            # in free fall, unless it came down on a player standing on the spot (the game does not lift it over one)
            falling = (height > 0.49) & (height < 0.5)
            assert float(falling.float().mean()) > 0.8 and bool(((height > 0.3) & (height < 1.5)).all()), f'step {step}: thrown-in balls at heights {height}'
        check_spawns(mine, placed & fair, cfg)
        seen['goals'] += int((scored & fair).sum())
        seen['ended'] += int(done_t.reshape(m, c)[:, 0][fair].sum())
        seen['timeouts'] += int(infos_t['time_outs'].reshape(m, c)[:, 0][fair].sum())
        seen['restarts'] += int((resetting & fair).sum())
        seen['throw_ins'] += int((thrown & fair).sum())
    assert mine.health()['diverged'] == 0
    return seen


def check_spawns(mine, worlds, cfg):
    """The matches `worlds` were just spawned: the rules of a spawn hold for them."""
    if not worlds.any():
        return
    sim, lay = mine.sim, mine.sim.layout
    q = sim.qpos[worlds]
    pitch = mine.pitch[worlds].long()
    xy = q[:, lay.root_q[:, :2]]                                             # (n, P, 2)
    ball = q[:, lay.ball_q:lay.ball_q + 2]
    gap = torch.cdist(xy, xy) + torch.eye(mine.players, device=q.device) * 1e3
    half = sim.bank_kickoff[pitch]
    post = torch.stack([sim.bank_field[pitch, 0], sim.bank_goal_width[pitch]], dim=1)
    assert float(gap.amin()) > PLAYER_CLEARANCE - 1e-4, f'spawned players {float(gap.amin()):.3f} m apart'
    assert float((xy - ball[:, None]).norm(dim=-1).amin()) > BALL_CLEARANCE - 1e-4
    assert float((xy.abs() - post[:, None]).norm(dim=-1).amin()) > POST_CLEARANCE[0] - 1e-4
    assert float((ball.abs() - post).norm(dim=-1).amin()) > POST_CLEARANCE[1] - 1e-4
    assert bool((xy.abs() <= half[:, None] + 1e-4).all()), 'a player spawned outside the spawn range'
    close(q[:, lay.ball_q + 2], torch.full_like(q[:, 0], 0.5), 'spawned ball height', atol=1e-6)
    close(q[:, lay.ball_q + 3:lay.ball_q + 7], torch.tensor([1.0, 0, 0, 0], device=q.device).expand(len(q), 4), 'spawned ball upright', atol=1e-6)
    close(q[:, lay.limb_q], lay.limb_q0[None].expand(len(q), -1, -1), 'spawned limbs', atol=1e-6)
    close(sim.qvel[worlds][:, lay.root_d], torch.zeros(len(q), mine.players, 4, device=q.device), 'spawned players at rest', atol=1e-6)
    close(sim.qvel[worlds][:, lay.ball_d:lay.ball_d + 6], torch.zeros(len(q), 6, device=q.device), 'spawned ball at rest', atol=1e-6)
    kick = mine.kickoff_spawn[worlds] != 0
    if cfg.get('kickoff_prob', 0.0) >= 1:
        assert bool(kick.all())
    if cfg.get('kickoff_prob', 0.0) <= 0:
        assert not bool(kick.any())
    if kick.any():
        k_xy, k_ball, k_half = xy[kick], ball[kick], half[kick]
        home = torch.arange(mine.players, device=q.device) < mine.team_size
        assert bool((k_xy[:, home, 0] < 0).all()) and bool((k_xy[:, ~home, 0] > 0).all()), 'a kick-off with a player in the wrong half'
        assert bool((k_xy[..., 0].abs() >= 0.25 * k_half[:, None, 0] - 1e-4).all())
        assert float(k_ball.norm(dim=-1).max()) <= cfg.get('kickoff_ball_radius', 0.0) + 1e-5
        heading = q[kick][:, lay.root_q[:, 3]]
        want = -torch.atan2(-k_xy[..., 1], -k_xy[..., 0]) - math.pi / 2
        turn = torch.atan2((heading - want).sin(), (heading - want).cos())
        assert float(turn.abs().max()) < 1e-4, 'a kick-off player not facing the centre spot'


# --- the tests -----------------------------------------------------------------------------------------------

def test_league_game_matches_the_torch_env():
    """The recipe's game: league opponents, field box, goals respawn, 40-step episodes."""
    def events(step, theirs):
        if step % 9 == 4:
            ball_into_goal(theirs, torch.arange(step % 5, theirs.num_matches, 5, device=DEVICE), (step // 9) % 2)
    seen = run_together(LEAGUE, events=events)
    print('   ', seen)
    assert seen['goals'] > 50 and seen['timeouts'] > 50 and seen['restarts'] > 50 and seen['compared'] > 5000, seen


def test_the_torch_envs_own_physics_passes_match_too():
    """fused: False keeps a refresh after every substep, as the torch env has it."""
    def events(step, theirs):
        if step % 9 == 4:
            ball_into_goal(theirs, torch.arange(step % 5, theirs.num_matches, 5, device=DEVICE), (step // 9) % 2)
    seen = run_together(dict(LEAGUE, fused=False), steps=60, events=events, mine_only=('fused',))
    print('   ', seen)
    assert seen['goals'] > 30 and seen['timeouts'] > 30, seen


def test_self_play_terminating_kickoffs_match():
    """All players controlled, a goal ends the episode, every spawn is a kick-off with a displaced ball."""
    cfg = dict(SELF, terminate_on_goal=True, kickoff_prob=1.0, kickoff_ball_radius=0.5, max_episode_steps=60)

    def events(step, theirs):
        if step % 7 == 3:
            ball_into_goal(theirs, torch.arange(step % 4, theirs.num_matches, 4, device=DEVICE), (step // 7) % 2)
    seen = run_together(cfg, events=events)
    print('   ', seen)
    assert seen['goals'] > 50 and seen['ended'] > 50 and seen['restarts'] > 50, seen


def test_the_other_reward_options_match():
    """The chase term for the nearest player only, a cost for conceding, the dense terms annealed away."""
    cfg = dict(SELF, team_chase=False, goal_w_concede=20.0, dense_anneal_steps=50, dense_floor=0.15, max_episode_steps=60)

    def events(step, theirs):
        if step % 7 == 3:
            ball_into_goal(theirs, torch.arange(step % 4, theirs.num_matches, 4, device=DEVICE), (step // 7) % 2)
    seen = run_together(cfg, steps=70, events=events)
    print('   ', seen)
    assert seen['goals'] > 50, seen


def test_throw_ins_without_the_field_box():
    for scale in (0.6, 1.0):
        cfg = dict(SELF, enable_field_box=False, player_margin=-1.0, pitch_scale=scale, max_episode_steps=400)

        def events(step, theirs):
            if step % 6 == 2:
                ball_off_court(theirs, torch.arange(step % 3, theirs.num_matches, 3, device=DEVICE))
        seen = run_together(cfg, steps=60, events=events)
        print('   ', scale, seen)
        assert seen['throw_ins'] > 50, seen


def test_three_a_side_matches():
    cfg = dict(SELF, team_size=3)
    seen = run_together(cfg, matches=32, steps=50)
    print('   ', seen)
    assert seen['timeouts'] > 20, seen


def test_spawns_follow_the_rules_and_the_odds():
    cfg = dict(SELF, kickoff_prob=0.5, kickoff_ball_radius=1.0, max_episode_steps=3)
    mine = SoccerWp('test', 4096 * 4, **cfg)
    mine.reset()
    everyone = torch.ones(4096, dtype=torch.bool, device=DEVICE)
    check_spawns(mine, everyone, cfg)
    share = float((mine.kickoff_spawn != 0).float().mean())
    assert abs(share - 0.5) < 0.04, f'{share:.3f} of the spawns were kick-offs, 0.5 asked for'
    counts = torch.bincount(mine.pitch.long(), minlength=64).float()
    assert counts.numel() == 64 and float(counts.min()) > 30 and float(counts.max()) < 110, f'pitch sizes drawn {counts.min():.0f} to {counts.max():.0f} times of 64 expected'
    first = mine.sim.qpos.clone()
    for _ in range(5):                       # episodes of 3 steps: every match restarts once in here
        mine.step(torch.zeros(4096 * 4, 3, device=DEVICE))
    check_spawns(mine, everyone & (mine.steps == 0), cfg)
    moved = (mine.sim.qpos[:, mine.sim.layout.root_q[0, 0]] != first[:, mine.sim.layout.root_q[0, 0]]).float().mean()
    assert float(moved) > 0.99, 'a restart drew the same spawn again'
    # where the players are spawned, against the torch env's own spawns: both fresh from a reset
    theirs = SoccerWarp('test', 4096 * 4, **cfg)
    theirs.reset()
    mine.reset()
    lay = mine.sim.layout
    for kick in (False, True):
        a = mine.sim.qpos[(mine.kickoff_spawn != 0) == kick][:, lay.root_q[:, :2]]
        b = theirs.sim.qpos[theirs.sim.kickoff_spawn == kick][:, lay.root_q[:, :2]]
        close(a.abs().mean(dim=(0, 1)), b.abs().mean(dim=(0, 1)), f'mean distance of spawned players from the centre lines (kick-off {kick})', atol=0.25)
        close(a.std(dim=(0, 1)), b.std(dim=(0, 1)), f'spread of spawned players (kick-off {kick})', atol=0.25)


def test_the_captured_graph_plays_the_same_as_direct_launches():
    envs = [SoccerWp('test', 64 * 2, **dict(LEAGUE, cuda_graph=flag)) for flag in (True, False)]
    assert envs[0].graph is not None and envs[1].graph is None and envs[0].fused and envs[1].fused
    firsts = [env.reset().clone() for env in envs]
    close(firsts[0], firsts[1], 'first observation', atol=1e-5)
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(5)
    for step in range(4):
        actions = torch.rand(128, 3, generator=generator, device=DEVICE) * 2 - 1
        outs = [env.step(actions.clone()) for env in envs]
        close(outs[0][0], outs[1][0], f'step {step}: observation', atol=5e-2, rtol=5e-3)
        close(outs[0][1], outs[1][1], f'step {step}: reward', atol=5e-2)
        same(outs[0][2], outs[1][2], f'step {step}: done')


def test_what_the_env_returns_is_the_kernels_own_memory():
    mine = SoccerWp('test', 64 * 2, **LEAGUE)
    obs = mine.reset()
    out = mine.step(torch.zeros(128, 3, device=DEVICE))
    assert obs.data_ptr() == mine.obs_array.ptr == out[0].data_ptr(), 'the observation is not the kernels\' array'
    assert out[1].data_ptr() == mine.reward_array.ptr and out[2].data_ptr() == mine.done_array.ptr
    assert out[2].dtype == torch.bool and out[0].shape == (128, 113) and out[1].shape == (128,)
    assert mine.net_in.data_ptr() == mine.obs_array.ptr + 128 * 113 * 4, 'the snapshots do not read the observation array itself'
    assert mine.sim.qpos.data_ptr() == mine.sim.physics.data.qpos.ptr


def test_an_exploded_physics_state_never_reaches_the_outputs():
    """A match whose velocities or positions are non-finite, or finite but far outside the game (normal play
    stays under 50 in every velocity), is cut short as broken in the same step and restarted once. Whatever the
    state, observation and reward stay finite and bounded: one reward in the millions ends a training run."""
    mine = SoccerWp('test', 64 * 2, **dict(LEAGUE, max_episode_steps=400))
    mine.reset()
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(11)
    act = lambda: torch.rand(128, 3, generator=generator, device=DEVICE) * 2 - 1
    for _ in range(3):
        mine.step(act())
    qpos, qvel = mine.sim.qpos, mine.sim.qvel
    qvel[0:8] = 1e18
    qvel[8:16] = float('nan')
    qvel[16:24] = float('inf')
    qpos[24:32] = 1e12
    qpos[32:40] = float('nan')
    qvel[40:48] = 5e3                     # finite and it stays finite through a step: the case that got through
    qpos[48:56] = 300.0                   # moved far off the pitch: may play on or break, must stay bounded
    index = torch.arange(64, device=DEVICE)
    certain, healthy = (index < 48).repeat_interleave(2), (index >= 56).repeat_interleave(2)
    assert mine.health()['diverged'] == 0
    for step in range(6):
        obs, reward, done, infos = mine.step(act())
        assert torch.isfinite(obs).all() and obs.abs().max() <= 1e3, f'step {step}: observation not finite and bounded'
        assert torch.isfinite(reward).all(), f'step {step}: reward not finite: {reward[~torch.isfinite(reward)][:4]}'
        assert reward.abs().max() <= 1e3, f'step {step}: a reward of {float(reward.abs().max()):.3g}'
        if step == 0:
            assert done[certain].all() and infos['time_outs'][certain].all(), 'a broken match was not cut short at once'
        else:
            assert not done[certain].any(), f'step {step}: a restarted match ended again'
        assert not done[healthy].any(), f'step {step}: a healthy match was cut short'
        assert 48 <= mine.health()['diverged'] <= 56, f"step {step}: {mine.health()['diverged']} matches counted as broken"
    assert torch.isfinite(qpos).all() and torch.isfinite(qvel).all() and qvel.abs().max() <= 1e3
    print(f"    64 matches, 56 with an injected state: {mine.health()['diverged']} cut short as broken, outputs finite and bounded throughout")


def test_a_broken_match_pays_nothing_and_counts_no_goal():
    """The step that cuts a match short as broken pays its players nothing and counts no goal, whatever the
    state says. Two cases: the ball at rest in a goal while a player moves at 2e4, and the ball itself flying at
    2e4, whose speed towards a goal is worth the reward's bound of 1e3 (a goal is 150). The same ball in a goal
    in a healthy match is counted and paid."""
    mine = SoccerWp('test', 32 * 4, **dict(SELF, max_episode_steps=400))
    mine.reset()
    sim, lay = mine.sim, mine.sim.layout
    in_goal = torch.arange(0, 24, device=DEVICE)                 # matches 0 to 23: the ball at rest in the away goal
    box = mine.pitch[in_goal].long()
    sim.qpos[in_goal, lay.ball_q:lay.ball_q + 3] = 0.5 * (sim.physics._bank_lower[box, 1] + sim.physics._bank_upper[box, 1])
    sim.qvel[in_goal, lay.ball_d:lay.ball_d + 6] = 0.0
    sim.qvel[0:8, lay.root_d[0, 0]] = 2e4                        # matches 0 to 7: and a player far outside the game's speeds
    sim.qvel[24:28, lay.ball_d] = 2e4                            # matches 24 to 27: the ball far outside them
    index = torch.arange(32, device=DEVICE)
    broken, scored = (index < 8) | ((index >= 24) & (index < 28)), (index >= 8) & (index < 24)
    mine.observe_now(new_pitch=False)
    obs, reward, done, infos = mine.step(torch.zeros(128, 3, device=DEVICE))
    rows = mine.row_of.long()                                    # rows[match]: its two home players, then the away ones
    assert done[rows[broken]].all() and infos['time_outs'][rows[broken]].all(), 'a broken match was not cut short at once'
    assert not done[rows[~broken]].any(), 'a healthy match was cut short'
    assert mine.health()['diverged'] == 12, f"{mine.health()['diverged']} matches counted as broken, 12 were"
    assert int(mine.tally[broken].sum()) == 0, f'{int(mine.tally[broken].sum())} goals counted in broken matches'
    paid = reward[rows[broken]]
    assert (paid == 0).all(), f'broken matches paid {float(paid.min()):.2f} to {float(paid.max()):.2f}'
    assert (mine.tally[scored, 0] == 1).all() and int(mine.tally[scored, 1].sum()) == 0, 'a goal in a healthy match was not counted'
    assert (reward[rows[scored][:, :2]] > 140).all(), 'a goal in a healthy match was not paid to the home players'
    print(f'    32 matches: 12 broken ones paid nothing and counted no goal, 16 healthy ones counted and paid theirs')


POPULATION = {'teams': 3, 'pairs': [[0, 1, 8], [1, 2, 8], [2, 0, 8], [0, 0, 4], [1, 1, 4]]}   # 32 matches


def population_pair(**extra):
    """The plain self-play env and the same game with its rows grouped by team, same seed."""
    cfg = dict(SELF, max_episode_steps=5, **extra)
    return SoccerWp('test', 32 * 4, **cfg), SoccerWp('test', 32 * 4, **dict(cfg, population=POPULATION))


def test_a_population_is_the_self_play_game_with_each_teams_rows_in_one_slice():
    plain, pop = population_pair()
    rows = pop.row_of.long()                                           # (matches, players) -> output row
    flat = rows.flatten()
    assert sorted(flat.tolist()) == list(range(128)), 'the rows are not a permutation'
    # a team's slice: its home appearances block by block, then its away appearances; 2 players each
    assert pop.team_rows == [(0, 48), (48, 96), (96, 128)], pop.team_rows
    assert pop.blocks == [(0, 1, 0, 8), (1, 2, 8, 8), (2, 0, 16, 8), (0, 0, 24, 4), (1, 1, 28, 4)], pop.blocks
    assert rows[0].tolist() == [0, 1, 48 + 24, 48 + 25], rows[0].tolist()    # match 0: team 0 at home, team 1 away
    assert rows[24].tolist() == [16, 17, 40, 41], rows[24].tolist()          # match 24: team 0 against itself
    for team, (lo, hi) in enumerate(pop.team_rows):
        sides = pop.team_of.long().repeat_interleave(2, dim=1)               # (matches, players) -> team
        assert sorted(flat[sides.flatten() == team].tolist()) == list(range(lo, hi)), f'team {team}'
    close(pop.reset()[flat], plain.reset(), 'first observation', atol=1e-5)
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(5)
    ends = 0
    for step in range(8):                                              # episodes of 5 steps: one restart inside
        actions = torch.rand(128, 3, generator=generator, device=DEVICE) * 2 - 1
        grouped = torch.empty_like(actions)
        grouped[flat] = actions
        a, b = plain.step(actions), pop.step(grouped)
        close(b[0][flat], a[0], f'step {step}: observation', atol=5e-2, rtol=5e-3)
        close(b[1][flat], a[1], f'step {step}: reward', atol=5e-2)
        same(b[2][flat], a[2], f'step {step}: done')
        same(b[3]['time_outs'][flat], a[3]['time_outs'], f'step {step}: time-outs')
        ends += int(a[2].sum())
    assert ends == 128, ends


def test_a_population_counts_the_goals_of_each_match_by_side():
    pop = SoccerWp('test', 32 * 4, **dict(SELF, max_episode_steps=400, population=POPULATION))
    pop.reset()
    sim, lay = pop.sim, pop.sim.layout
    conceding, scoring = torch.arange(0, 4, device=DEVICE), torch.arange(8, 12, device=DEVICE)
    for worlds, which in ((conceding, 0), (scoring, 1)):               # box 0 is the home team's own goal
        lower, upper = sim.physics._bank_lower[pop.pitch[worlds].long(), which], sim.physics._bank_upper[pop.pitch[worlds].long(), which]
        sim.qpos[worlds, lay.ball_q:lay.ball_q + 3] = 0.5 * (lower + upper)
        sim.qvel[worlds, lay.ball_d:lay.ball_d + 6] = 0.0
    pop.observe_now(new_pitch=False)
    assert int(pop.tally.sum()) == 0
    pop.step(torch.zeros(128, 3, device=DEVICE))
    expect = torch.zeros(32, 2, dtype=torch.int32)
    expect[conceding, 1], expect[scoring, 0] = 1, 1
    same(pop.tally, expect, 'goals by the home and by the away team of each match')
    # matches 0-3 are team 0 at home to team 1 (team 1 scores), matches 8-11 team 1 at home to team 2 (team 1 scores)
    assert pop.results().tolist() == [[0, 0, 0], [4, 0, 4], [0, 0, 0]], pop.results().tolist()   # [team, opponent] -> goals scored
    pop.tally.zero_()
    pop.step(torch.zeros(128, 3, device=DEVICE))
    assert int(pop.tally.sum()) == 0, 'a goal was counted twice'


def test_each_team_of_a_population_has_its_own_shaping_weights():
    plain, pop = population_pair()
    other = SoccerWp('test', 32 * 4, **dict(SELF, max_episode_steps=5, vel_ball_w=1.0, vel_player_w=0.0, time_w=0.1))
    assert pop.weights.shape == (3, 5) and torch.allclose(pop.weights[1].cpu(), torch.tensor([150.0, 0.0, 0.5, 0.25, 0.05]))
    pop.weights[1, 2:] = torch.tensor([1.0, 0.0, 0.1], device=DEVICE)  # team 1: [score, concede, ball, player, time]
    flat = pop.row_of.long().flatten()
    changed = (pop.team_of.long().repeat_interleave(2, dim=1) == 1).flatten()
    for env in (plain, pop, other):
        env.reset()
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(6)
    gaps = []
    for step in range(4):
        actions = torch.rand(128, 3, generator=generator, device=DEVICE) * 2 - 1
        grouped = torch.empty_like(actions)
        grouped[flat] = actions
        usual, got, new = plain.step(actions)[1].clone(), pop.step(grouped)[1][flat], other.step(actions)[1]
        close(got[~changed], usual[~changed], f'step {step}: reward of the teams left alone', atol=5e-2)
        close(got[changed], new[changed], f'step {step}: reward of the team with new weights', atol=5e-2)
        gaps.append(float((usual[changed] - new[changed]).abs().mean()))
    assert min(gaps) > 0.03, f'the two weight sets give the same reward, the test shows nothing: {gaps}'


def test_unsupported_options_are_refused():
    for extra in (dict(central_state=True), dict(ball_potential_w=1.0), dict(league_types=['smart', 'chaser'])):
        with pytest.raises((NotImplementedError, ValueError)):
            SoccerWp('test', 16, **dict(LEAGUE, **extra))
