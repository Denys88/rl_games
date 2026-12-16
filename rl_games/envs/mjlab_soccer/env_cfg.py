"""mjlab's part of G1 soccer: the scene, the motors, the robots' own sensors, the randomisation, the time-out.

One action term and one observation group per player, named as the player (`scene.player_names`). A player's
observation group holds only what a real G1 measures: gyro, direction of gravity, joint angles and speeds, its
last action, each with mjlab's noise, over the last `history` steps. The game (what a localisation system
would give, rewards, goals, spawning) is `game.SoccerGame`; it places the players through the `spawn` event.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from rl_games.envs.mjlab_soccer.motion import JOINTS
from rl_games.envs.mjlab_soccer.scene import player_names, sim_sizes, soccer_scene_cfg

PROPRIO_STEP = 3 + 3 + JOINTS + JOINTS + JOINTS
HISTORY = 5
PROPRIO_DIM = PROPRIO_STEP * HISTORY
FOOT_GEOMS = tuple(f'{side}_foot{i}_collision' for side in ('left', 'right') for i in range(1, 8))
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


def _spawn(env, env_ids):
    game = getattr(env, 'soccer_game', None)
    if game is not None:
        game.spawn(env_ids)


def _proprio(name, noise, history, biased):
    robot = SceneEntityCfg(name)
    terms = {
        'base_ang_vel': ObservationTermCfg(func=mdp.base_ang_vel, params={'asset_cfg': robot}, noise=Unoise(n_min=-0.2, n_max=0.2)),
        'projected_gravity': ObservationTermCfg(func=mdp.projected_gravity, params={'asset_cfg': robot}, noise=Unoise(n_min=-0.05, n_max=0.05)),
        'joint_pos': ObservationTermCfg(func=mdp.joint_pos_rel, params={'asset_cfg': robot, 'biased': biased}, noise=Unoise(n_min=-0.01, n_max=0.01)),
        'joint_vel': ObservationTermCfg(func=mdp.joint_vel_rel, params={'asset_cfg': robot}, noise=Unoise(n_min=-1.5, n_max=1.5)),
        'actions': ObservationTermCfg(func=mdp.last_action, params={'action_name': name}),
    }
    return ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=noise, history_length=history)


def soccer_env_cfg(num_envs, team_size, episode_seconds=30.0, randomize=True, noise=True, pushes=True, wall_margin=None,
                   foot_friction=None, impratio=None):
    """The `ManagerBasedRlEnvCfg` of G1 soccer. `team_size` 0 is one player alone. `randomize`: mjlab's
    randomisation of the G1 (foot friction, encoder bias, the torso's centre of mass); `pushes`: a shove now
    and then; `noise`: sensor noise; `foot_friction`: the range (low, high) the feet's friction with the floor is drawn
    from, a robot each, when `randomize` is on (`FOOT_FRICTION` without it); `impratio`: MuJoCo's `opt.impratio`, how
    much stiffer friction is than the normal force. MuJoCo Warp has no noslip pass, so at mjlab's 1 a planted foot
    creeps under a sideways load; MuJoCo means the option for elliptic friction cones, so a value here switches the
    cone from mjlab's pyramidal one as well. Without it nothing changes."""
    if impratio is not None and not float(impratio) > 0.0:
        raise ValueError(f'impratio is more than 0 (MuJoCo: 10 to 100 for legged robots); got {impratio}')
    contact = {} if impratio is None else {'impratio': float(impratio), 'cone': 'elliptic'}
    grip = FOOT_FRICTION if foot_friction is None else tuple(float(value) for value in foot_friction)
    if len(grip) != 2 or not 0.0 < grip[0] <= grip[1]:
        raise ValueError(f'foot_friction is a range (low, high) with 0 < low <= high; got {foot_friction}')
    names = player_names(team_size)
    sizes = sim_sizes(team_size)
    events = {'spawn': EventTermCfg(func=_spawn, mode='reset')}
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
        scene=soccer_scene_cfg(num_envs, team_size, **({} if wall_margin is None else {'wall_margin': wall_margin})),
        observations={name: _proprio(name, noise, HISTORY, randomize) for name in names},
        actions={name: JointPositionActionCfg(entity_name=name, actuator_names=('.*',), scale=ACTION_REACH, use_default_offset=True)
                 for name in names},
        events=events,
        terminations={'time_out': TerminationTermCfg(func=mdp.time_out, time_out=True),
                      'nan': TerminationTermCfg(func=mdp.nan_detection)},
        sim=SimulationCfg(nconmax=sizes['nconmax'], njmax=sizes['njmax'],
                          mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=50, **contact)),
        decimation=4,
        episode_length_s=episode_seconds,
    )
