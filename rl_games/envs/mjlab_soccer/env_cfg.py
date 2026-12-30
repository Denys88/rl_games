"""mjlab's part of G1 soccer: the scene, the motors, the robots' own sensors, the randomisation, the time-out.

One action term per player, named as the player (`scene.player_names`), and one observation group, `players`,
for all of them: only what a real G1 measures (gyro, direction of gravity, joint angles and speeds, its last
action), each with mjlab's noise, over the last `history` steps. `proprio` lays that group out player by player.
It is one group because an env step is mostly the cost of launching small operations: five terms that read all
the players cost a quarter of five terms a player. The game (what a localisation system would give, rewards,
goals, spawning) is `game.SoccerGame`; it places the players through the `spawn` event.
"""
import functools
from types import SimpleNamespace

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from rl_games.envs.mjlab_soccer.motion import JOINTS
from rl_games.envs.mjlab_soccer.scene import player_names, sim_sizes, soccer_scene_cfg

PROPRIO_TERMS = (3, 3, JOINTS, JOINTS, JOINTS)        # gyro, gravity, joint angles, joint speeds, last action
PROPRIO_STEP = sum(PROPRIO_TERMS)
HISTORY = 5
PROPRIO_DIM = PROPRIO_STEP * HISTORY
FOOT_GEOMS = tuple(f'{side}_foot{i}_collision' for side in ('left', 'right') for i in range(1, 8))
IMPRATIO = 10.0                 # MuJoCo's `opt.impratio` with the elliptic friction cone, as mjlab's Go1 task; 1 is mjlab's own contact (every run before 17 Dec)
FOOT_FRICTION = (0.3, 1.2)      # a robot's feet draw their friction with the floor from this range (`foot_friction` sets another)
# What an action of 1 moves a joint's target from the standing pose, in rad. Each is at least four of mjlab's
# action units (the offset that asks for the motor's full torque) and at least 1.25 times what the LAFAN1 clips
# move that joint from the standing pose; the knee has room to push when folded as far as the get-up clips fold it.
ACTION_REACH = {'.*_hip_pitch_joint': 2.2, '.*_hip_roll_joint': 1.4, '.*_hip_yaw_joint': 2.2, '.*_knee_joint': 2.8,
                '.*_ankle_pitch_joint': 1.76, '.*_ankle_roll_joint': 1.76,
                'waist_yaw_joint': 2.2, 'waist_roll_joint': 1.76, 'waist_pitch_joint': 1.76,
                '.*_shoulder_pitch_joint': 2.1, '.*_shoulder_roll_joint': 2.0, '.*_shoulder_yaw_joint': 1.9, '.*_elbow_joint': 2.1,
                '.*_wrist_roll_joint': 2.5, '.*_wrist_pitch_joint': 0.65, '.*_wrist_yaw_joint': 1.25}
PUSH_SECONDS = (5.0, 10.0)          # mjlab's walking task pushes every 1 to 3 s; a player that is getting up is spared that


BROKEN_SPEED = 50.0             # m/s of a pelvis: no robot moves like this, the scene's physics has blown up
BROKEN_JOINT_SPEED = 1000.0     # rad/s of a joint, the same (a G1 joint turns at 37 rad/s at most)


def blown_up(env, names):
    """(N,) the scenes whose physics has blown up with finite numbers: a player flies or a joint spins as no robot
    can. They restart like a scene with a NaN and pay nothing. On 20 Dec 2026 one scene of a 3v3 run did this
    for some steps before its first NaN, and the joint_limit penalty of those steps (-76M) reached a learner."""
    broken = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in names:
        data = env.scene[name].data
        broken |= (data.root_link_lin_vel_w.norm(dim=-1) > BROKEN_SPEED) | (data.joint_vel.abs().amax(dim=-1) > BROKEN_JOINT_SPEED)
    return broken


def _spawn(env, env_ids):
    game = getattr(env, 'soccer_game', None)
    if game is not None:
        game.spawn(env_ids)


def _respawn(env, env_ids):
    game = getattr(env, 'soccer_game', None)
    if game is not None and game.after_goal:
        game.respawn()


def player_tables(env, names):
    """Where the players' states are in the simulation's arrays (mjlab's torch view of them), so that one gather
    reads every player: `sim`, `root` (P,) bodies, `joint_q` and `joint_v` (P, 29) places in qpos and qvel,
    `entities`. Built once an env."""
    tables = getattr(env, '_soccer_player_tables', None)
    if tables is None or tables.names != tuple(names):
        entities = [env.scene[name] for name in names]
        index = lambda rows: torch.stack([torch.as_tensor(row, dtype=torch.long, device=env.device) for row in rows])
        tables = env._soccer_player_tables = SimpleNamespace(
            names=tuple(names), entities=entities, sim=entities[0].data.data,
            root=index([int(entity.indexing.root_body_id) for entity in entities]),
            joint_q=index([entity.indexing.joint_q_adr for entity in entities]),
            joint_v=index([entity.indexing.joint_v_adr for entity in entities]))
    return tables


def _each(tables, read):
    return torch.stack([read(entity.data) for entity in tables.entities], dim=1)


def players_ang_vel(env, names):
    """(N, P * 3) every player's gyro: its pelvis' angular velocity in the pelvis' frame (mjlab's `base_ang_vel`)."""
    t = player_tables(env, names)
    return quat_apply_inverse(t.sim.xquat[:, t.root], t.sim.cvel[:, t.root, 0:3]).flatten(1)


def players_gravity(env, names):
    """(N, P * 3) the direction of gravity in every pelvis' frame (mjlab's `projected_gravity`)."""
    t = player_tables(env, names)
    return quat_apply_inverse(t.sim.xquat[:, t.root], _each(t, lambda d: d.gravity_vec_w)).flatten(1)


def players_joint_pos(env, names, biased=False):
    """(N, P * 29) joint angles from the standing pose, with the encoders' bias if `biased` (mjlab's `joint_pos_rel`)."""
    t = player_tables(env, names)
    angles = t.sim.qpos[:, t.joint_q] - _each(t, lambda d: d.default_joint_pos)
    return (angles + _each(t, lambda d: d.encoder_bias) if biased else angles).flatten(1)


def players_joint_vel(env, names):
    """(N, P * 29) joint speeds (mjlab's `joint_vel_rel`)."""
    t = player_tables(env, names)
    return (t.sim.qvel[:, t.joint_v] - _each(t, lambda d: d.default_joint_vel)).flatten(1)


def players_actions(env, names):
    """(N, P * 29) every player's last action (mjlab's `last_action`)."""
    return torch.cat([env.action_manager.get_term(name).raw_action for name in names], dim=1)


def _proprio(names, noise, history, biased):
    who = {'names': tuple(names)}
    terms = {
        'base_ang_vel': ObservationTermCfg(func=players_ang_vel, params=who, noise=Unoise(n_min=-0.2, n_max=0.2)),
        'projected_gravity': ObservationTermCfg(func=players_gravity, params=who, noise=Unoise(n_min=-0.05, n_max=0.05)),
        'joint_pos': ObservationTermCfg(func=players_joint_pos, params={**who, 'biased': biased}, noise=Unoise(n_min=-0.01, n_max=0.01)),
        'joint_vel': ObservationTermCfg(func=players_joint_vel, params=who, noise=Unoise(n_min=-1.5, n_max=1.5)),
        'actions': ObservationTermCfg(func=players_actions, params=who),
    }
    return ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=noise, history_length=history)


@functools.lru_cache(maxsize=None)
def _proprio_index(players, history, device):
    """(P, PROPRIO_DIM) where in the group `players` each number of a player's proprioception is. The group is,
    term after term, that term's history (oldest first) of all the players' values; a player's own layout is,
    term after term, that term's history of its values."""
    rows, start = [], 0
    for size in PROPRIO_TERMS:
        step = torch.arange(history)[:, None] * players * size + torch.arange(size)[None, :]          # (H, size) of player 0
        rows.append(start + step.reshape(1, -1) + torch.arange(players)[:, None] * size)             # (P, H * size)
        start += history * players * size
    return torch.cat(rows, dim=1).to(device)


def proprio(groups, players):
    """(N, P, PROPRIO_DIM) every player's proprioception out of mjlab's observation groups."""
    group = groups['players']
    return group[:, _proprio_index(players, HISTORY, str(group.device))]


def soccer_env_cfg(num_envs, team_size, episode_seconds=30.0, randomize=True, noise=True, pushes=True, wall_margin=None,
                   foot_friction=None, impratio=None, broadcast=False, ball_bounce=None, pitch=None,
                   ball_rolling_friction=None):
    """The `ManagerBasedRlEnvCfg` of G1 soccer. `team_size` 0 is one player alone. `randomize`: mjlab's
    randomisation of the G1 (foot friction, encoder bias, the torso's centre of mass); `pushes`: a shove now
    and then; `noise`: sensor noise; `foot_friction`: the range (low, high) the feet's friction with the floor is drawn
    from, a robot each, when `randomize` is on (`FOOT_FRICTION` without it); `impratio`: MuJoCo's `opt.impratio`, how
    much stiffer friction is than the normal force (`IMPRATIO` without it; Denys, 17 Dec, after "Set impration 20 as the
    default then for all future runs": "Ok I think we can use then just 10"). MuJoCo Warp has no noslip pass, so at 1 a planted foot creeps under a sideways
    load. MuJoCo means the option for elliptic friction cones, so the cone is elliptic too; `impratio: 1` is mjlab's
    own contact, pyramidal cones at 1, which every run before 17 Dec trained on. `broadcast`: the scene dressed for a video (`looks`);
    `ball_bounce`: the ball's contact damping ratio (`scene.BALL_BOUNCE` without it) and `ball_rolling_friction`: what
    brakes it as it rolls (`scene.BALL_ROLLING_FRICTION`); `pitch`: (length, width) between
    the lines (`scene.PITCH` without it)."""
    impratio = IMPRATIO if impratio is None else float(impratio)
    if not impratio > 0.0:
        raise ValueError(f'impratio is more than 0 (MuJoCo: 10 to 100 for legged robots; 1 is mjlab\'s own contact); got {impratio}')
    contact = {} if impratio == 1.0 else {'impratio': impratio, 'cone': 'elliptic'}
    grip = FOOT_FRICTION if foot_friction is None else tuple(float(value) for value in foot_friction)
    if len(grip) != 2 or not 0.0 < grip[0] <= grip[1]:
        raise ValueError(f'foot_friction is a range (low, high) with 0 < low <= high; got {foot_friction}')
    names = player_names(team_size)
    sizes = sim_sizes(team_size)
    events = {'spawn': EventTermCfg(func=_spawn, mode='reset'), 'respawn': EventTermCfg(func=_respawn, mode='step')}
    for name in names:
        if randomize:
            events[f'{name}_foot_friction'] = EventTermCfg(mode='startup', func=dr.geom_friction, params={
                'asset_cfg': SceneEntityCfg(name, geom_names=FOOT_GEOMS), 'operation': 'abs', 'ranges': grip, 'shared_random': True})
            events[f'{name}_encoder_bias'] = EventTermCfg(mode='startup', func=dr.encoder_bias, params={
                'asset_cfg': SceneEntityCfg(name), 'bias_range': (-0.015, 0.015)})
            events[f'{name}_base_com'] = EventTermCfg(mode='startup', func=dr.body_com_offset, params={
                'asset_cfg': SceneEntityCfg(name, body_names=('torso_link',)), 'operation': 'add',
                'ranges': {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)}})
        if pushes:
            events[f'{name}_push'] = EventTermCfg(func=mdp.push_by_setting_velocity, mode='interval', interval_range_s=PUSH_SECONDS, params={
                'asset_cfg': SceneEntityCfg(name), 'velocity_range': {'x': (-0.5, 0.5), 'y': (-0.5, 0.5), 'yaw': (-0.5, 0.5)}})
    return ManagerBasedRlEnvCfg(
        scene=soccer_scene_cfg(num_envs, team_size, broadcast=broadcast, **({} if wall_margin is None else {'wall_margin': wall_margin}),
                               **({} if ball_bounce is None else {'ball_bounce': ball_bounce}), **({} if pitch is None else {'pitch': pitch}),
                               **({} if ball_rolling_friction is None else {'ball_rolling_friction': ball_rolling_friction})),
        observations={'players': _proprio(names, noise, HISTORY, randomize)},
        actions={name: JointPositionActionCfg(entity_name=name, actuator_names=('.*',), scale=ACTION_REACH, use_default_offset=True)
                 for name in names},
        events=events,
        terminations={'time_out': TerminationTermCfg(func=mdp.time_out, time_out=True),
                      'nan': TerminationTermCfg(func=mdp.nan_detection),
                      'blown_up': TerminationTermCfg(func=blown_up, params={'names': names})},
        sim=SimulationCfg(nconmax=sizes['nconmax'], njmax=sizes['njmax'],
                          mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=50, **contact)),
        decimation=4,
        episode_length_s=episode_seconds,
    )
