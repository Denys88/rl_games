"""Getting up: fallen starts, recovery episodes and the get-up clips, on the CPU physics backend."""

import os

import pytest
import torch

pytest.importorskip('h5py')
pytest.importorskip('dm_control')

from rl_games.envs import dmc_soccer_motion as motion_module                                    # noqa: E402
from rl_games.envs.dmc_soccer_humanoid import HumanoidSoccer                                    # noqa: E402
from rl_games.envs.dmc_soccer_humanoid_sim import ACTION_DIM, HumanoidSoccerSim                 # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(motion_module.default_path()), reason='needs the CMU 2019 mocap file')

MOTION = {'subjects': ('009',)}


def make_sim(matches=2, **kwargs):
    return HumanoidSoccerSim(matches, **{**dict(motion=MOTION, physics='mujoco', pitch_grid=1, seed=3), **kwargs})


def make_env(num_actors=4, **kwargs):
    return HumanoidSoccer('humanoid', num_actors, **{**dict(physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu'), **kwargs})


# --- the reference data ------------------------------------------------------------------------------------

def test_demo_clips_add_get_up_windows_to_the_reference_data():
    env = make_env(demo_clips='get_up', demo_share=0.25)
    assert len(env.demo_motion.names) == 7 and env.demo_motion.min_head_height < 0.2
    demo = env.fetch_disc_obs_demo(64)
    assert demo.shape == (64, 1400) and torch.isfinite(demo).all()
    height = demo.reshape(64, 10, 140)[:, -1, 0]            # the root height of the newest frame
    assert (height[:16] < 0.95).all() and (height[:16] < 0.5).any()     # get-up clips never reach running height
    assert (height[16:] > 0.7).all()                        # the placing clips stay upright


def test_demo_clips_can_be_named():
    env = make_env(demo_clips=['CMU_139_16', 'CMU_140_01'], demo_share=0.5)
    assert env.demo_motion.names == ['CMU_139_16', 'CMU_140_01']
    assert env.motion.min_head_height > 0.9, 'the players are still placed on the upright clips'


def test_without_demo_clips_the_reference_data_is_the_placing_clips():
    env = make_env()
    assert env.demo_motion is None
    assert (env.fetch_disc_obs_demo(32).reshape(32, 10, 140)[:, -1, 0] > 0.7).all()


def test_demo_share_must_leave_room_for_both_kinds():
    for share in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match='demo_share: above 0 and below 1'):
            make_env(demo_clips='get_up', demo_share=share)
    with pytest.raises(ValueError, match='demo_share needs demo_clips'):
        make_env(demo_share=0.3)                            # without demo_clips it means nothing


def test_a_small_demo_batch_still_has_both_kinds():
    env = make_env(demo_clips='get_up', demo_share=0.01)
    height = env.fetch_disc_obs_demo(4).reshape(4, 10, 140)[:, -1, 0]
    assert height[0] < 0.95 and (height[1:] > 0.7).all()
    env = make_env(demo_clips='get_up', demo_share=0.99)
    height = env.fetch_disc_obs_demo(4).reshape(4, 10, 140)[:, -1, 0]
    assert (height[:3] < 0.95).all() and height[3] > 0.7


# --- the sim: fallen states and recovery episodes -----------------------------------------------------------

def _zero(sim):
    return torch.zeros(sim.num_matches, sim.players, ACTION_DIM, dtype=sim.dtype)


def test_the_fall_bank_holds_settled_states_on_the_ground():
    sim = make_sim(matches=8, fall_init_prob=1.0, recovery_steps=50, fall_bank_size=12)
    bank = sim.fall_bank
    assert bank['qpos'].shape[1:] == (63,) and bank['qvel'].shape[1:] == (62,) and 1 <= len(bank['qpos']) <= 12
    assert len(bank['qvel']) == len(bank['qpos'])
    assert (bank['qpos'][:, :2] == 0).all() and (bank['qpos'][:, 2] < 0.9).all() and (bank['qpos'][:, 2] > 0.0).all()
    assert bank['qvel'][:, :3].norm(dim=1).max() < 0.5 and torch.isfinite(bank['qpos']).all() and torch.isfinite(bank['qvel']).all()
    assert torch.allclose(bank['qpos'][:, 3:7].norm(dim=1), torch.ones(len(bank['qpos']), dtype=sim.dtype), atol=1e-6)


def test_a_fallen_start_is_down_and_keeps_its_episode_while_it_recovers():
    sim = make_sim(matches=4, fall_init_prob=1.0, recovery_steps=5)
    assert (sim.spawn_frame == -1).all() and sim.down().all() and (sim.recovery == 5).all()
    for step in range(4):
        sim.step(_zero(sim))
        assert not sim.fallen.any() and (sim.recovery == 4 - step).all()
    sim.step(_zero(sim))                                    # the counter runs out on players still on the ground
    assert sim.fallen.all() and not sim.timed_out.any() and not sim.left_lying.any()


def test_fallen_starts_face_different_ways_at_different_places():
    sim = make_sim(matches=16, fall_init_prob=1.0, recovery_steps=5)
    root = sim.qpos[:, sim.layout.q_slice[:, :7]]
    assert root[..., 0].std() > 1.0 and root[..., 1].std() > 1.0
    assert motion_module.heading_of(root[..., 3:7]).std() > 0.3


def test_a_share_of_the_starts_is_fallen():
    sim = make_sim(matches=64, fall_init_prob=0.25, recovery_steps=5)
    fallen_start = sim.spawn_frame == -1
    assert 0.1 < fallen_start.float().mean() < 0.4
    assert (sim.down() == fallen_start).all() and ((sim.recovery == 5) == fallen_start).all() and (sim.recovery[~fallen_start] == 0).all()


def test_a_fall_ends_the_episode_and_with_the_recovery_probability_the_player_is_left_lying():
    """As in ASE: every fall is the end of an episode; the next one starts where the player lies, with a new
    clock and the fall rule held off, instead of on a reference frame."""
    sim = make_sim(matches=64, recovery_episode_prob=0.5, recovery_steps=40)
    for _ in range(3):
        sim.step(_zero(sim))
    sim.fall_root_height = 2.0                              # by this rule everybody is down
    before = sim.qpos.clone()
    sim.step(_zero(sim))
    assert sim.fallen.all() and not sim.timed_out.any()
    lying = sim.left_lying
    assert 0.3 < lying.float().mean() < 0.7
    assert (sim.recovery[lying] == 40).all() and (sim.recovery[~lying] == 0).all()
    assert (sim.player_steps[lying] == 0).all() and (sim.player_steps[~lying] == 4).all()
    after = sim.qpos.clone()
    sim.respawn(sim.fallen & ~sim.left_lying)
    lay = sim.layout
    kept = sim.qpos[:, lay.q_slice] == after[:, lay.q_slice]
    assert kept[lying].all(), 'a player left lying is not moved'
    assert not kept[~lying].all(dim=-1).any() and (sim.recovery[~lying] == 0).all() and (sim.spawn_frame[~lying] >= 0).all()
    sim.step(_zero(sim))
    assert not sim.fallen[lying].any() and not sim.left_lying[lying].any(), 'the fall rule is held off while it recovers'
    assert (sim.recovery[lying] == 39).all() and (sim.player_steps[lying] == 1).all()


def test_a_recovery_that_runs_out_on_the_ground_can_be_granted_again():
    sim = make_sim(matches=64, fall_init_prob=1.0, recovery_episode_prob=0.5, recovery_steps=2)
    sim.step(_zero(sim))
    assert not sim.fallen.any()
    sim.step(_zero(sim))
    assert sim.fallen.all() and 0.3 < sim.left_lying.float().mean() < 0.7
    assert (sim.recovery[sim.left_lying] == 2).all() and (sim.player_steps[sim.left_lying] == 0).all()


def test_a_recovering_player_put_back_on_a_clip_has_no_recovery_left():
    sim = make_sim(matches=4, fall_init_prob=1.0, recovery_steps=30)
    sim.step(_zero(sim))
    assert (sim.recovery == 29).all()
    sim.fall_init_prob = 0.0
    mask = torch.zeros(4, 2, dtype=torch.bool)
    mask[1, 0] = True
    sim.respawn(mask)
    assert sim.recovery[1, 0] == 0 and sim.spawn_frame[1, 0] >= 0 and not sim.down()[1, 0]
    assert (sim.recovery[~mask] == 29).all()


def test_recovery_settings_are_checked():
    with pytest.raises(ValueError, match='recovery_steps'):
        make_sim(fall_init_prob=0.1)
    with pytest.raises(ValueError, match='recovery_steps'):
        make_sim(recovery_episode_prob=0.1)
    with pytest.raises(ValueError, match='fall_init_prob'):
        make_sim(fall_init_prob=1.5, recovery_steps=10)
    with pytest.raises(ValueError, match='recovery_episode_prob'):
        make_sim(recovery_episode_prob=-0.1, recovery_steps=10)


def test_defaults_build_no_bank_and_grant_no_recovery():
    sim = make_sim()
    assert sim.fall_bank is None and (sim.recovery == 0).all() and (sim.spawn_frame >= 0).all()
    sim.qpos[0, sim.layout.q_slice[1, 2]] = 0.3
    sim.step(_zero(sim))
    assert sim.fallen.tolist() == [[False, True], [False, False]] and not sim.left_lying.any()


def test_a_time_limit_still_ends_the_episode_of_a_recovering_player():
    sim = make_sim(matches=2, fall_init_prob=1.0, recovery_steps=50, episode_seconds=0.09)
    for _ in range(2):
        sim.step(_zero(sim))
        assert not sim.timed_out.any() and not sim.fallen.any()
    sim.step(_zero(sim))
    assert sim.timed_out.all() and not sim.fallen.any()


def test_fallen_starts_keep_clear_of_the_ball_when_reaching_it_moves_it():
    sim = make_sim(matches=32, fall_init_prob=1.0, recovery_steps=5, ball_reach_radius=1.0)
    gap = (sim.ball_position()[:, None, :2] - sim.root_position()[..., :2]).norm(dim=-1)
    assert gap.min() >= 1.5 - 1e-6


def test_a_restarted_match_starts_with_clean_recovery_counters():
    sim = make_sim(matches=2, fall_init_prob=1.0, recovery_steps=6)
    sim.recovery[:] = 0                                     # nobody is spared: a player on the ground falls
    sim.qpos[0, sim.layout.ball_q] = float('nan')
    sim.step(_zero(sim))
    assert sim.broken.tolist() == [True, False]
    assert sim.fallen[1].all()
    assert not sim.fallen[0].any() and not sim.left_lying[0].any(), 'the restarted match has new players, not fallen ones'
    assert (sim.recovery[0] == 6).all() and (sim.spawn_frame[0] == -1).all() and sim.down()[0].all()


# --- the vecenv ---------------------------------------------------------------------------------------------

def test_a_fallen_start_has_its_own_frame_as_history():
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=50)
    frame = env.sim.amp_frame().float()
    assert torch.allclose(env.history, frame[:, :, None].expand_as(env.history)) and torch.isfinite(env.history).all()
    _, _, dones, infos = env.step(torch.zeros(8, 56))
    window = infos['disc_obs'].reshape(4, 2, 10, 140)
    assert not dones.any() and torch.allclose(window[:, :, :-1], frame[:, :, None].expand(4, 2, 9, 140))
    assert torch.allclose(window[:, :, -1], env.sim.amp_frame().float())


def test_a_mix_of_starts_gets_each_its_own_history():
    env = make_env(num_actors=32, fall_init_prob=0.5, recovery_steps=50)
    on_ground = env.sim.spawn_frame == -1
    assert on_ground.any() and (~on_ground).any()
    frame = env.sim.amp_frame().float()
    assert torch.allclose(env.history[on_ground], frame[on_ground][:, None].expand(-1, 10, -1))
    reference = env.motion.windows(env.sim.spawn_frame[~on_ground], 10).reshape(-1, 10, 140).float()
    assert torch.allclose(env.history[~on_ground], reference)


def test_a_fallen_start_after_a_reset_by_fall_has_its_own_frame_as_history():
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=2)
    env.step(torch.zeros(8, 56))
    _, _, dones, infos = env.step(torch.zeros(8, 56))       # the counters run out: everybody is put down anew
    assert dones.all() and not infos['time_outs'].any()
    frame = env.sim.amp_frame().float()
    assert torch.allclose(env.history, frame[:, :, None].expand_as(env.history))


def test_stats_count_fall_events_resets_and_time_on_the_ground():
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=3)
    for _ in range(3):
        env.step(torch.zeros(8, 56))
    stats = env.pop_stats()
    assert stats['falls'] == 0 and stats['resets_by_fall'] == 8 and stats['upright_fraction'] == 0.0 and stats['get_ups'] == 0


def test_a_player_left_lying_ends_its_episode_and_keeps_its_history():
    env = make_env(num_actors=8, recovery_episode_prob=1.0, recovery_steps=30)
    env.step(torch.zeros(8, 56))
    env.pop_stats()
    env.sim.fall_root_height = 2.0                          # by this rule everybody is down
    _, _, dones, infos = env.step(torch.zeros(8, 56))
    stats = env.pop_stats()
    assert dones.all() and not infos['time_outs'].any(), 'a fall is terminal whether or not the player is put back'
    assert stats['falls'] == 8 and stats['resets_by_fall'] == 0 and stats['upright_fraction'] == 0.0
    window = infos['disc_obs'].reshape(4, 2, 10, 140)
    assert torch.allclose(env.history, window), 'nobody was placed: the history goes on'
    _, _, dones, infos = env.step(torch.zeros(8, 56))
    assert not dones.any() and env.pop_stats()['falls'] == 0
    assert torch.allclose(infos['disc_obs'].reshape(4, 2, 10, 140)[:, :, :-1], window[:, :, 1:])


def test_every_fall_is_counted_also_inside_a_recovery(monkeypatch):
    env = make_env(num_actors=4, fall_init_prob=1.0, recovery_steps=100)
    state = {'down': True}
    monkeypatch.setattr(env.sim, 'down', lambda: torch.full((2, 2), state['down'], dtype=torch.bool))
    monkeypatch.setattr(env.sim, 'head_height', lambda: torch.full((2, 2), 0.2 if state['down'] else 1.3, dtype=env.sim.dtype))
    env.step(torch.zeros(4, 56))
    assert env.pop_stats()['falls'] == 0, 'a start on the ground is not a fall'
    for down in (False, True, True, False, True):
        state['down'] = down
        env.step(torch.zeros(4, 56))
    stats = env.pop_stats()
    assert stats['falls'] == 8 and stats['get_ups'] == 8 and stats['resets_by_fall'] == 0


def test_a_player_put_back_on_its_feet_is_not_a_get_up():
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=2)
    env.step(torch.zeros(8, 56))
    env.sim.fall_init_prob = 0.0                            # the counters run out: everybody is put back on a clip
    env.step(torch.zeros(8, 56))
    for _ in range(3):
        env.step(torch.zeros(8, 56))
    stats = env.pop_stats()
    assert stats['resets_by_fall'] == 8 and stats['get_ups'] == 0 and stats['falls'] == 0


def test_a_player_back_on_its_feet_counts_as_a_get_up_once(monkeypatch):
    env = make_env(num_actors=4, fall_init_prob=1.0, recovery_steps=50)
    env.step(torch.zeros(4, 56))
    assert env.pop_stats()['get_ups'] == 0
    monkeypatch.setattr(env.sim, 'head_height', lambda: torch.full((2, 2), 1.3, dtype=env.sim.dtype))
    monkeypatch.setattr(env.sim, 'down', lambda: torch.zeros(2, 2, dtype=torch.bool))
    for _ in range(3):
        env.step(torch.zeros(4, 56))
    stats = env.pop_stats()
    assert stats['get_ups'] == 4 and stats['upright_fraction'] == 1.0


def test_the_report_line_has_the_recovery_numbers_only_when_recovery_is_on(capsys):
    env = make_env(num_actors=4, fall_init_prob=1.0, recovery_steps=50, report=True, health_every=2)
    for _ in range(2):
        env.step(torch.zeros(4, 56))
    assert 'upright 0.0% of steps, 0.00 get-ups a player-minute' in capsys.readouterr().out
    env = make_env(num_actors=4, report=True, health_every=2)
    for _ in range(2):
        env.step(torch.zeros(4, 56))
    out = capsys.readouterr().out
    assert 'humanoid soccer at step 2' in out and 'upright' not in out


# --- the measures -------------------------------------------------------------------------------------------

def test_measure_getup_reports_who_stands_from_8_to_10_seconds(monkeypatch):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    env = make_env(num_actors=8, fall_init_prob=1.0, recovery_steps=400, episode_seconds=12.0)
    heights = torch.full((4, 2), 0.2, dtype=env.sim.dtype)
    steps = [0]

    def head():                                      # players 0..2 stand from step 100 on, player 3 only until step 300
        up = torch.zeros(8, dtype=torch.bool)
        up[:3] = steps[0] >= 100
        up[3] = 100 <= steps[0] < 300
        return torch.where(up.reshape(4, 2), torch.full_like(heights, 1.3), heights)

    def policy(obs, deterministic):
        steps[0] += 1
        return torch.zeros(8, 56)

    monkeypatch.setattr(env.sim, 'head_height', head)
    result = tools.measure_getup(env, policy)
    assert result['standing'] == 3 / 8 and abs(result['median_seconds_to_stand'] - 3.0) < 0.1


def test_measure_getup_refuses_an_env_that_resets_players():
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    env = make_env(num_actors=4, fall_init_prob=1.0, recovery_steps=5)
    with pytest.raises(ValueError, match='reset'):
        tools.measure_getup(env, lambda obs, deterministic: torch.zeros(4, 56))


# --- the head-height reward and the normalisers of a continued checkpoint ----------------------------------

def test_the_head_height_term_pays_for_lifting_the_head(monkeypatch):
    env = make_env(num_actors=4, reward={'head_height': 2.0}, fall_init_prob=1.0, recovery_steps=50)
    env.pop_stats()
    zero = torch.zeros(2, 2, dtype=env.sim.dtype)
    monkeypatch.setattr(env, '_speed_to_ball', lambda: (zero, zero + 5.0))
    head = torch.tensor([[0.1, 0.6], [1.1, 1.6]], dtype=env.sim.dtype)      # on the ground, half way, a runner's lowest, above it
    monkeypatch.setattr(env.sim, 'head_height', lambda: head)
    _, reward, _, _ = env.step(torch.zeros(4, 56))
    assert torch.allclose(reward, torch.tensor([0.0, 1.0, 2.0, 2.0]))
    assert torch.allclose(env.task_reward().flatten().float(), torch.tensor([0.0, 1.0, 2.0, 2.0]))
    assert abs(env.pop_stats()['task_reward'] - 1.25) < 1e-6


def test_the_head_height_term_adds_to_the_speed_term(monkeypatch):
    env = make_env(num_actors=4, reward={'head_height': 0.5})
    speed = torch.tensor([[2.0, -1.0], [8.0, 3.0]], dtype=env.sim.dtype)
    monkeypatch.setattr(env, '_speed_to_ball', lambda: (speed, speed * 0 + 5.0))
    monkeypatch.setattr(env.sim, 'head_height', lambda: torch.full((2, 2), 1.4, dtype=env.sim.dtype))
    _, reward, _, _ = env.step(torch.zeros(4, 56))
    assert torch.allclose(reward, torch.tensor([1.0, 0.5, 1.5, 1.25]))


def test_without_the_head_height_term_the_reward_is_the_speed_term(monkeypatch):
    env = make_env(num_actors=4)
    speed = torch.tensor([[2.0, -1.0], [8.0, 3.0]], dtype=env.sim.dtype)
    monkeypatch.setattr(env, '_speed_to_ball', lambda: (speed, speed * 0 + 5.0))
    _, reward, _, _ = env.step(torch.zeros(4, 56))
    assert reward.tolist() == [0.5, 0.0, 1.0, 0.75]


def test_loosen_normalizers_cuts_the_counts_and_nothing_else(tmp_path):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    big = torch.tensor(4_000_000_000, dtype=torch.int64)
    checkpoint = {'model': {'running_mean_std.running_mean': torch.ones(3), 'running_mean_std.count': big.clone(),
                            'value_mean_std.running_var': torch.ones(1) * 2, 'value_mean_std.count': big.clone(),
                            'a2c_network.actor_mlp.0.weight': torch.ones(2, 3)},
                  'amp': {'disc': {'w': torch.ones(2)}, 'disc_obs_norm': {'running_mean': torch.zeros(4), 'count': big.clone()}},
                  'frame': 123, 'epoch': 7}
    source, out = str(tmp_path / 'in.pth'), str(tmp_path / 'out.pth')
    torch.save(checkpoint, source)
    assert tools.loosen_normalizers(source, out, count=1000) == ['running_mean_std.count', 'value_mean_std.count', 'amp.disc_obs_norm.count']
    loose = torch.load(out, weights_only=False)
    for count in (loose['model']['running_mean_std.count'], loose['model']['value_mean_std.count'], loose['amp']['disc_obs_norm']['count']):
        assert count.dtype == torch.int64 and int(count) == 1000
    assert torch.equal(loose['model']['running_mean_std.running_mean'], torch.ones(3)) and loose['frame'] == 123
    assert torch.equal(loose['model']['a2c_network.actor_mlp.0.weight'], torch.ones(2, 3))
    assert int(torch.load(source, weights_only=False)['model']['running_mean_std.count']) == 4_000_000_000, 'the source is left alone'
    with pytest.raises(ValueError, match='same file'):
        tools.loosen_normalizers(source, source, count=1000)


# --- starts on frames of the get-up clips -------------------------------------------------------------------

GET_UP = ['CMU_139_16', 'CMU_140_01']


def test_a_share_of_the_starts_is_on_frames_of_the_recovery_clips():
    sim = make_sim(matches=64, recovery_motion={'clips': GET_UP}, recovery_init_prob=0.5, recovery_steps=20)
    on_clip = sim.spawn_source == 2
    assert 0.35 < on_clip.float().mean() < 0.65 and (sim.spawn_source[~on_clip] == 0).all()
    assert (sim.recovery[on_clip] == 20).all() and (sim.recovery[~on_clip] == 0).all()
    assert torch.allclose(sim.amp_frame()[on_clip], sim.recovery_motion.frames[sim.spawn_frame[on_clip]], atol=1e-6)
    assert torch.allclose(sim.amp_frame()[~on_clip], sim.motion.frames[sim.spawn_frame[~on_clip]], atol=1e-6)
    assert sim.down()[on_clip].float().mean() > 0.3, 'much of a get-up clip is below the fall heights'
    heading = motion_module.heading_of(sim.qpos[:, sim.layout.q_slice[:, 3:7]])[on_clip]
    assert heading.std() > 0.3


def test_the_three_kinds_of_start_share_the_draw():
    sim = make_sim(matches=128, recovery_motion={'clips': GET_UP}, recovery_init_prob=0.3, fall_init_prob=0.2, recovery_steps=20)
    share = [float((sim.spawn_source == k).float().mean()) for k in range(3)]
    assert 0.4 < share[0] < 0.6 and 0.1 < share[1] < 0.3 and 0.2 < share[2] < 0.4
    assert ((sim.spawn_frame == -1) == (sim.spawn_source == 1)).all()
    assert ((sim.recovery == 20) == (sim.spawn_source > 0)).all()


def test_a_start_inside_a_get_up_clip_settles_without_breaking_the_physics():
    sim = make_sim(matches=32, recovery_motion={'clips': GET_UP}, recovery_init_prob=1.0, recovery_steps=100)
    for _ in range(30):                                     # the clips' lowest frames are partly in the floor
        sim.step(_zero(sim))
        assert not sim.broken.any() and not sim.fallen.any()
    assert torch.isfinite(sim.qpos).all() and sim.qvel.abs().max() < 100.0
    assert sim.root_position()[..., 2].min() > 0.02 and sim.root_position()[..., 2].max() < 1.5


def test_recovery_clip_settings_are_checked():
    with pytest.raises(ValueError, match='recovery_motion'):
        make_sim(recovery_init_prob=0.2, recovery_steps=10)
    with pytest.raises(ValueError, match='recovery_steps'):
        make_sim(recovery_motion={'clips': GET_UP}, recovery_init_prob=0.2)
    with pytest.raises(ValueError, match='more than 1'):
        make_sim(recovery_motion={'clips': GET_UP}, recovery_init_prob=0.6, fall_init_prob=0.6, recovery_steps=10)


def test_demo_init_prob_starts_players_inside_the_demo_clips_with_the_clip_behind_them():
    env = make_env(num_actors=64, demo_clips=GET_UP, demo_init_prob=0.5, recovery_steps=30)
    on_clip = env.sim.spawn_source == 2
    assert on_clip.any() and (~on_clip).any() and env.sim.recovery_motion is env.demo_motion
    behind = env.demo_motion.windows(env.sim.spawn_frame[on_clip], 10).reshape(-1, 10, 140).float()
    assert torch.allclose(env.history[on_clip], behind)
    placed = env.motion.windows(env.sim.spawn_frame[~on_clip], 10).reshape(-1, 10, 140).float()
    assert torch.allclose(env.history[~on_clip], placed)
    assert torch.allclose(env.history[:, :, -1], env.sim.amp_frame().float(), atol=1e-5)
    with pytest.raises(ValueError, match='demo_init_prob needs demo_clips'):
        make_env(demo_init_prob=0.5, recovery_steps=30)


def test_the_getup_and_left_alone_measures_take_no_starts_from_the_clips(monkeypatch):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    seen = []
    monkeypatch.setattr(tools, '_params', lambda path: {})
    monkeypatch.setattr(tools, 'make_env', lambda params, players, seed=0, **overrides: seen.append(overrides) or make_env())
    monkeypatch.setattr(tools, 'load_player', lambda *a: None)
    monkeypatch.setattr(tools, 'load_judge', lambda *a: None)
    monkeypatch.setattr(tools, 'measure_getup', lambda *a: {})
    monkeypatch.setattr(tools, 'measure', lambda *a: {})
    tools.getup('config.yaml', 'checkpoint.pth', demo_init_prob=0.2)
    tools.left_alone('config.yaml', 'checkpoint.pth')
    assert seen[0]['demo_init_prob'] == 0.0 and seen[0]['fall_init_prob'] == 1.0
    assert seen[1]['demo_init_prob'] == 0.0 and seen[1]['fall_init_prob'] == 0.0


# --- an upward push on recovering players, taken away over training -----------------------------------------

def _lift(sim):
    return sim.physics.xfrc[:, sim.layout.thorax_body]          # (M, P, 6): force then torque on the chest


def test_the_assist_carries_a_share_of_a_recovering_players_weight():
    sim = make_sim(matches=4, fall_init_prob=0.5, recovery_steps=50, recovery_assist=0.6)
    recovering = sim.recovery > 0
    assert recovering.any() and (~recovering).any()
    head = sim.head_height().clone()
    sim.step(_zero(sim))
    weight = float(sim.mj_model.body_subtreemass[int(sim.layout.root_body[0])]) * 9.81
    assert 300 < weight < 1200
    fade = ((1.0 - head) / 0.5).clamp(0.0, 1.0)
    assert fade[recovering].max() == 1.0, 'a player lying on the ground gets all of it'
    expected = torch.where(recovering, 0.6 * weight * fade, torch.zeros_like(fade))
    assert torch.allclose(_lift(sim)[..., 2], expected.to(sim.dtype), rtol=1e-3)
    assert (_lift(sim)[~recovering] == 0).all() and (_lift(sim)[..., [0, 1, 3, 4, 5]] == 0).all()
    assert sim.physics.xfrc.abs().sum() == _lift(sim).abs().sum(), 'no other body is pushed'


def test_the_assist_pulls_at_the_chest_not_at_the_hips():
    sim = make_sim(matches=2, fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.5)
    import mujoco
    names = [mujoco.mj_id2name(sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, int(b)) for b in sim.layout.thorax_body]
    assert all(name.endswith('thorax') for name in names) and len(set(names)) == sim.players
    sim.step(_zero(sim))
    assert (sim.physics.xfrc[:, sim.layout.root_body] == 0).all() and (_lift(sim)[..., 2] > 0).all()


def test_the_assist_fades_out_as_the_head_comes_up(monkeypatch):
    sim = make_sim(matches=2, fall_init_prob=1.0, recovery_steps=50, recovery_assist=1.0)
    head = torch.tensor([[0.2, 0.5], [0.75, 1.3]], dtype=sim.dtype)
    monkeypatch.setattr(sim, 'head_height', lambda: head)
    sim.step(_zero(sim))
    weight = float(sim.mj_model.body_subtreemass[int(sim.layout.root_body[0])]) * 9.81
    assert torch.allclose(_lift(sim)[..., 2] / weight, torch.tensor([[1.0, 1.0], [0.5, 0.0]], dtype=sim.dtype), atol=1e-4)


def test_the_assist_lifts_a_player_off_the_ground():
    lifted = make_sim(matches=4, fall_init_prob=1.0, recovery_steps=50, recovery_assist=1.5)
    left = make_sim(matches=4, fall_init_prob=1.0, recovery_steps=50)
    assert torch.equal(lifted.qpos, left.qpos)
    for _ in range(10):
        lifted.step(_zero(lifted))
        left.step(_zero(left))
    rise = lifted.root_position()[..., 2] - left.root_position()[..., 2]
    assert rise.min() > 0.05 and not lifted.broken.any()


def test_the_assist_stops_when_it_is_set_to_zero_and_when_the_recovery_is_over():
    sim = make_sim(matches=2, fall_init_prob=1.0, recovery_steps=3, recovery_assist=0.5)
    sim.fall_head_height = sim.fall_root_height = -1.0          # nobody falls: the players stay where they are
    sim.step(_zero(sim))
    assert (_lift(sim)[..., 2] > 0).all()
    sim.recovery_assist = 0.0
    sim.step(_zero(sim))
    assert sim.physics.xfrc.abs().sum() == 0
    sim.recovery_assist = 0.5
    sim.step(_zero(sim))
    assert (_lift(sim)[..., 2] > 0).all() and (sim.recovery == 0).all()
    sim.step(_zero(sim))
    assert sim.physics.xfrc.abs().sum() == 0, 'the recovery has run out'


def test_without_the_assist_no_force_is_written():
    sim = make_sim(matches=2, fall_init_prob=1.0, recovery_steps=50)
    sim.step(_zero(sim))
    assert sim.recovery_assist == 0.0 and sim.physics.xfrc.abs().sum() == 0


def test_assist_settings_are_checked():
    with pytest.raises(ValueError, match='recovery_assist'):
        make_sim(fall_init_prob=1.0, recovery_steps=50, recovery_assist=-0.1)
    with pytest.raises(ValueError, match='recovery_steps'):
        make_sim(recovery_assist=0.5)
    with pytest.raises(ValueError, match='recovery_assist_steps'):
        make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist_steps=100)


def test_the_assist_is_taken_away_linearly_over_the_env_steps():
    env = make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, recovery_assist_steps=10, report=False)
    assert env.sim.recovery_assist == 0.8
    seen = []
    for _ in range(12):
        env.step(torch.zeros(4, 56))
        seen.append(env.sim.recovery_assist)
    assert abs(seen[4] - 0.4) < 1e-9 and abs(seen[8] - 0.08) < 1e-9 and seen[9] == 0.0 and seen[11] == 0.0
    assert abs(env.pop_stats()['recovery_assist'] - 0.0) < 1e-9
    constant = make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, report=False)
    for _ in range(3):
        constant.step(torch.zeros(4, 56))
    assert constant.sim.recovery_assist == 0.8


def test_the_report_line_names_the_assist(capsys):
    env = make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, recovery_assist_steps=1000, report=True, health_every=5)
    for _ in range(5):
        env.step(torch.zeros(4, 56))
    assert 'assist 80% of the weight' in capsys.readouterr().out


def test_the_measures_give_no_assist(monkeypatch):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    params = {'config': {'env_config': dict(physics='mujoco', pitch_grid=1, motion=MOTION, seed=5, device='cpu', fall_init_prob=1.0,
                                            recovery_steps=50, recovery_assist=0.8, recovery_assist_steps=1000)}}
    env = tools.make_env(params, 4)
    assert env.sim.recovery_assist == 0.0
    env.step(torch.zeros(4, 56))
    assert env.sim.recovery_assist == 0.0 and env.sim.physics.xfrc.abs().sum() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_on_the_gpu_the_assist_lifts_players_started_on_the_ground_and_in_the_clips():
    kwargs = dict(matches=32, physics='warp', device='cuda:0', fall_init_prob=0.5, recovery_init_prob=0.5,
                  recovery_motion={'clips': GET_UP}, recovery_steps=50, njmax=400)
    lifted, left = make_sim(recovery_assist=1.5, **kwargs), make_sim(**kwargs)      # the GPU's fall states differ a little between builds
    assert (lifted.spawn_source > 0).all()
    rise = []
    for sim in (lifted, left):
        low, start = sim.head_height() < 0.5, sim.root_position()[..., 2].clone()
        for _ in range(10):
            sim.step(_zero(sim).to(sim.device))
        assert low.sum() > 10 and not sim.broken.any()
        rise.append((sim.root_position()[..., 2] - start)[low])
    assert rise[0].min() > 0.03 and rise[0].median() > rise[1].median() + 0.1
    assert not any(lifted.health().get(k, 0) for k in ('nefc', 'broadphase', 'narrowphase'))
    lifted.recovery_assist = 0.0
    lifted.step(_zero(lifted).to(lifted.device))
    assert lifted.physics.xfrc.abs().sum() == 0


# --- the assist lowered only while the players keep getting up ------------------------------------------------

def _adaptive(**kwargs):
    return make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8,
                    recovery_assist_adapt={'upright': 0.9, 'step': 0.1, 'every': 4}, **kwargs)


def test_the_adaptive_assist_goes_down_a_step_when_enough_of_the_steps_were_upright(monkeypatch):
    env = _adaptive()
    monkeypatch.setattr(env.sim, 'down', lambda: torch.zeros(2, 2, dtype=torch.bool))       # everybody is up
    for _ in range(3):
        env.step(torch.zeros(4, 56))
    assert env.sim.recovery_assist == 0.8, 'not before the window is full'
    env.step(torch.zeros(4, 56))
    assert abs(env.sim.recovery_assist - 0.7) < 1e-9
    for _ in range(8):
        env.step(torch.zeros(4, 56))
    assert abs(env.sim.recovery_assist - 0.5) < 1e-9


def test_the_adaptive_assist_holds_while_too_many_are_down_and_never_goes_below_zero(monkeypatch):
    env = _adaptive()
    down = torch.tensor([[True, False], [False, False]])                                    # 75% upright: below 0.9
    monkeypatch.setattr(env.sim, 'down', lambda: down)
    for _ in range(8):
        env.step(torch.zeros(4, 56))
    assert env.sim.recovery_assist == 0.8
    down[:] = False
    for _ in range(40):
        env.step(torch.zeros(4, 56))
    assert env.sim.recovery_assist == 0.0


def test_the_adaptive_window_starts_anew_after_each_decision(monkeypatch):
    env = _adaptive()
    down = torch.ones(2, 2, dtype=torch.bool)
    monkeypatch.setattr(env.sim, 'down', lambda: down)
    for _ in range(4):
        env.step(torch.zeros(4, 56))                        # a window with everybody down: hold
    down[:] = False
    for _ in range(4):
        env.step(torch.zeros(4, 56))                        # a clean window: the earlier one does not count against it
    assert abs(env.sim.recovery_assist - 0.7) < 1e-9


def test_adaptive_assist_settings_are_checked():
    with pytest.raises(ValueError, match='recovery_assist_adapt'):
        make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist_adapt={'upright': 0.9, 'step': 0.1, 'every': 4})
    with pytest.raises(ValueError, match='one of'):
        make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, recovery_assist_steps=100,
                 recovery_assist_adapt={'upright': 0.9, 'step': 0.1, 'every': 4})
    with pytest.raises(ValueError, match='upright, step, every'):
        make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, recovery_assist_adapt={'upright': 0.9})
    with pytest.raises(ValueError, match='upright'):
        make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, recovery_assist_adapt={'upright': 1.5, 'step': 0.1, 'every': 4})


def test_the_fallen_start_video_takes_every_start_from_the_ground(monkeypatch):
    from rl_games.envs import dmc_soccer_humanoid_tools as tools
    seen = {}
    monkeypatch.setattr(tools, 'video', lambda *args, **kwargs: seen.update(kwargs) or {})
    tools.main(['video', '--config', 'c.yaml', '--checkpoint', 'k.pth', '--fallen-start'])
    assert seen['fall_init_prob'] == 1.0 and seen['demo_init_prob'] == 0.0 and seen['recovery_steps'] > 0


# --- from the second review ----------------------------------------------------------------------------------

def test_a_continued_run_picks_the_linear_assist_up_where_the_checkpoint_left_it():
    kwargs = dict(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, recovery_assist_steps=10)
    first = make_env(**kwargs)
    for _ in range(8):
        first.step(torch.zeros(4, 56))
    state = first.get_env_state()
    assert abs(first.sim.recovery_assist - 0.16) < 1e-9
    import pickle
    state = pickle.loads(pickle.dumps(state))                   # it goes into a checkpoint
    second = make_env(**kwargs)
    second.set_env_state(state)
    assert abs(second.sim.recovery_assist - 0.16) < 1e-9
    second.step(torch.zeros(4, 56))
    assert abs(second.sim.recovery_assist - 0.08) < 1e-9
    second.step(torch.zeros(4, 56))
    assert second.sim.recovery_assist == 0.0


def test_a_continued_run_picks_the_adaptive_assist_up_where_the_checkpoint_left_it(monkeypatch):
    first = _adaptive()
    monkeypatch.setattr(first.sim, 'down', lambda: torch.zeros(2, 2, dtype=torch.bool))
    for _ in range(8):
        first.step(torch.zeros(4, 56))
    assert abs(first.sim.recovery_assist - 0.6) < 1e-9
    second = _adaptive()
    second.set_env_state(first.get_env_state())
    assert abs(second.sim.recovery_assist - 0.6) < 1e-9
    monkeypatch.setattr(second.sim, 'down', lambda: torch.zeros(2, 2, dtype=torch.bool))
    for _ in range(4):
        second.step(torch.zeros(4, 56))
    assert abs(second.sim.recovery_assist - 0.5) < 1e-9


def test_env_state_is_only_the_assist_schedule():
    assert make_env().get_env_state() is None
    assert make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8).get_env_state() is None, 'a constant assist has no state'
    scheduled = make_env(fall_init_prob=1.0, recovery_steps=50, recovery_assist=0.8, recovery_assist_steps=10)
    scheduled.set_env_state(None)                               # a checkpoint from before the schedule: start it
    assert scheduled.sim.recovery_assist == 0.8
    plain = make_env()
    plain.set_env_state({'recovery_assist': 0.5, 'assist_step': 3})         # a config without the schedule takes none
    assert plain.sim.recovery_assist == 0.0


def test_the_head_height_reward_is_for_the_pose_before_the_player_is_put_back(monkeypatch):
    env = make_env(fall_init_prob=1.0, recovery_steps=50, reward={'head_height': 1.0, 'speed_to_ball': 0.0})
    env.sim.fall_init_prob = 0.0                                # whoever is put back now stands on a clip frame
    env.sim.player_steps[0, 0] = env.sim.max_steps - 1          # and this one's time is up on this step
    _, reward, dones, _ = env.step(torch.zeros(4, 56))
    assert dones[0] == 1 and env.sim.head_height()[0, 0] > 1.0, 'it was put back on its feet'
    assert reward[0] < 0.5, 'and is paid for where it lay'


def test_a_player_placed_in_a_get_up_clip_during_a_step_gets_that_clips_frames_as_history():
    env = make_env(demo_clips=GET_UP, demo_init_prob=1.0, recovery_steps=30)
    env.sim.player_steps[1, 0] = env.sim.max_steps - 1
    before = env.sim.spawn_frame.clone()
    _, _, dones, infos = env.step(torch.zeros(4, 56))
    assert dones.tolist() == [0, 0, 1, 0] and env.sim.spawn_source[1, 0] == 2
    frame = env.sim.spawn_frame[1, 0]
    expected = env.demo_motion.windows(frame[None], 10).reshape(10, 140).float()
    assert torch.allclose(env.history[1, 0], expected)
    wrong = env.motion.windows(frame.clamp(max=len(env.motion.frames) - 1)[None], 10).reshape(10, 140).float()
    assert not torch.allclose(env.history[1, 0], wrong)
