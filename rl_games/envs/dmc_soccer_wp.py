"""dm_control BoxHead soccer on the GPU with the whole env step in Warp: `SoccerWp`.

The same game as rl_games.envs.dmc_soccer_warp.SoccerWarp (MuJoCo Warp physics, the self-play recipe's rules,
rewards, league opponents and infos), but the game is not torch code around the physics graph: opponents'
scripted actions, throw-ins, goals, respawns, restarts with a new pitch, observations, rewards and the score
counters are Warp kernels, recorded with the five physics substeps in ONE CUDA graph. A control step is one
graph launch.

What stays outside the graph is what is not the env: the policy's actions come in as a torch tensor (one copy
into the graph's action array, because a captured graph reads fixed addresses), and frozen league snapshots
are torch networks that read their observations from the kernels' array and write their actions into it.

Data movement:
  * physics state <-> game kernels: the same Warp arrays, nothing copied;
  * observations, rewards, dones, infos: torch views of the kernels' output arrays (valid until the next step);
  * league snapshots: read a slice of the observation array itself; their output is one copy into an array;
  * policy actions: one copy of (rows, 3) floats.
Warp's device stream is a blocking CUDA stream and torch runs on the legacy default stream, so CUDA orders a
torch read after the graph launch without an explicit synchronisation.

The model, the pitch bank, the layout and the physics passes are SoccerWarpSim's own (it is built once for
them, with its graph off); its torch step and observe are not used.

`fused: True` (the default) also drops physics passes that only a game inside the graph can drop, with the
same results: see _substeps_fused. `fused: False` runs SoccerWarpSim's passes unchanged.

`population: {teams: T, pairs: [[home team, away team, matches], ...]}` (with `opponent: self`) lays the
matches out in these blocks and groups the output rows by team, so that each team's observations, actions,
rewards and dones are one slice of the env's arrays (`team_rows`), each team has its own row of reward
weights (`weights`), and the goals of every match are counted by side (`tally`, `results()`). It is what
rl_games.envs.dmc_soccer_wp_population trains several policies on in one batch.

A match whose physics state is non-finite or far outside the game is cut short as a time-out in the same
step and restarted. That step counts no goal and pays nothing, and observations and rewards are bounded
whatever the state, so a diverged contact cannot reach training.

Not supported here (refused): central_state, ball_potential_w, the scripted 'smart' team, recurrent league
snapshots, physics: mujoco.
"""

import gymnasium
import numpy as np
import torch
import warp as wp

from rl_games.common.ivecenv import IVecEnv
from rl_games.envs.dmc_soccer_opponents import OpponentLeague
from rl_games.envs.dmc_soccer_selfplay import NATIVE_ENV_ID, obs_keys
from rl_games.envs.dmc_soccer_warp import SIM_KEYS, LazyArray, TorchOpponentLeague
from rl_games.envs.dmc_soccer_warp_sim import (ACTION_DIM, ARENA_KEYS, BALL_CLEARANCE, PLAYER_CLEARANCE,
                                               POST_CLEARANCE, SoccerWarpSim)

OPP_ZERO = wp.constant(0)
OPP_RANDOM = wp.constant(1)
OPP_SCRIPT = wp.constant(2)
OPP_NET = wp.constant(3)
SCRIPT_CHASER = wp.constant(0)
SCRIPT_KEEPER = wp.constant(1)
CLEAR_PLAYER = wp.constant(PLAYER_CLEARANCE)
CLEAR_BALL = wp.constant(BALL_CLEARANCE)
CLEAR_POST_PLAYER = wp.constant(POST_CLEARANCE[0])
CLEAR_POST_BALL = wp.constant(POST_CLEARANCE[1])

KINDS = {'zero': (0, 0.0, 0), 'random': (1, 1.0, 0), 'random_weak': (1, 0.3, 0), 'chaser': (2, 1.0, 0),
         'chaser_weak': (2, 0.5, 0), 'keeper': (2, 1.0, 1), 'league_latest': (3, 0.3, 0), 'league_old': (3, 0.3, 0)}


@wp.func
def fix(v: float):
    """torch.nan_to_num(v, 0, 0, 0).clamp(-1e3, 1e3)"""
    if not wp.isfinite(v):
        return 0.0
    return wp.clamp(v, -1000.0, 1000.0)


@wp.func
def spawn(w: int, players: int, team_size: int, kickoff_prob: float, ball_radius: float, half: wp.vec2, post: wp.vec2,
          ball_q: int, ball_d: int, root_q: wp.array2d(dtype=wp.int32), root_d: wp.array2d(dtype=wp.int32),
          limb_q: wp.array2d(dtype=wp.int32), limb_q0: wp.array2d(dtype=float),
          rng: wp.array(dtype=wp.uint32), qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float)):
    """Place the ball and the players of match `w`: a kick-off with probability `kickoff_prob` (the ball on or
    near the centre spot, each team in its own half facing the spot), otherwise all uniform over the spawn range
    with uniform headings. A draw is rejected while players, ball and goal posts are too close; the 101st is
    kept. Returns 1 for a kick-off."""
    state = rng[w]
    kick = int(0)
    if kickoff_prob >= 1.0:
        kick = 1
    elif kickoff_prob > 0.0:
        if wp.randf(state) < kickoff_prob:
            kick = 1
    spot_x = float(0.0)
    spot_y = float(0.0)
    if ball_radius > 0.0:
        radius = ball_radius * wp.sqrt(wp.randf(state))
        angle = wp.randf(state, -wp.pi, wp.pi)
        spot_x = radius * wp.cos(angle)
        spot_y = radius * wp.sin(angle)
    bx = float(0.0)
    by = float(0.0)
    for attempt in range(101):
        if kick == 1:
            bx = spot_x
            by = spot_y
        else:
            bx = wp.randf(state, -1.0, 1.0) * half[0]
            by = wp.randf(state, -1.0, 1.0) * half[1]
        for p in range(players):
            x = wp.randf(state, -1.0, 1.0) * half[0]
            y = wp.randf(state, -1.0, 1.0) * half[1]
            turn = wp.randf(state, -wp.pi, wp.pi)
            if kick == 1:
                side = float(1.0)
                if p < team_size:
                    side = -1.0
                x = side * (0.25 * half[0] + 0.75 * wp.abs(x))
                # BoxHead's steer hinge turns clockwise and its forward axis is a quarter turn from the hinge zero
                turn = -wp.atan2(-y, -x) - 0.5 * wp.pi
            qpos[w, root_q[p, 0]] = x
            qpos[w, root_q[p, 1]] = y
            qpos[w, root_q[p, 2]] = 0.0
            qpos[w, root_q[p, 3]] = wp.atan2(wp.sin(turn), wp.cos(turn))
        ok = int(1)
        if attempt < 100:
            if wp.length(wp.vec2(wp.abs(bx) - post[0], wp.abs(by) - post[1])) <= CLEAR_POST_BALL:
                ok = 0
            for p in range(players):
                x = qpos[w, root_q[p, 0]]
                y = qpos[w, root_q[p, 1]]
                if wp.length(wp.vec2(x - bx, y - by)) <= CLEAR_BALL:
                    ok = 0
                if wp.length(wp.vec2(wp.abs(x) - post[0], wp.abs(y) - post[1])) <= CLEAR_POST_PLAYER:
                    ok = 0
                for q in range(p + 1, players):
                    if wp.length(wp.vec2(x - qpos[w, root_q[q, 0]], y - qpos[w, root_q[q, 1]])) <= CLEAR_PLAYER:
                        ok = 0
        if ok == 1:
            break
    qpos[w, ball_q] = bx
    qpos[w, ball_q + 1] = by
    qpos[w, ball_q + 2] = 0.5
    qpos[w, ball_q + 3] = 1.0
    for i in range(3):
        qpos[w, ball_q + 4 + i] = 0.0
    for i in range(6):
        qvel[w, ball_d + i] = 0.0
    for p in range(players):
        for i in range(2):
            qpos[w, limb_q[p, i]] = limb_q0[p, i]
        for i in range(4):
            qvel[w, root_d[p, i]] = 0.0
    rng[w] = state
    return kick


@wp.func
def restart_world(w: int, nq: int, nv: int, nbank: int, players: int, team_size: int, kickoff_prob: float, ball_radius: float,
                  ball_q: int, ball_d: int, root_q: wp.array2d(dtype=wp.int32), root_d: wp.array2d(dtype=wp.int32),
                  limb_q: wp.array2d(dtype=wp.int32), limb_q0: wp.array2d(dtype=float), qpos0: wp.array(dtype=float),
                  bank_kickoff: wp.array(dtype=wp.vec2), bank_field: wp.array(dtype=wp.vec3), bank_goal_width: wp.array(dtype=float),
                  rng: wp.array(dtype=wp.uint32), pitch: wp.array(dtype=wp.int32), time: wp.array(dtype=float),
                  qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), steps: wp.array(dtype=wp.int32),
                  prev_action: wp.array3d(dtype=float), goals: wp.array2d(dtype=wp.int32), off_court: wp.array(dtype=wp.int32)):
    """A new episode for match `w`: a new pitch from the bank, the model's rest state, a spawn."""
    state = rng[w]
    b = wp.randi(state, 0, nbank)
    rng[w] = state
    pitch[w] = b
    time[w] = 0.0
    for i in range(nq):
        qpos[w, i] = qpos0[i]
    for i in range(nv):
        qvel[w, i] = 0.0
    steps[w] = 0
    for p in range(players):
        for k in range(3):
            prev_action[w, p, k] = 0.0
    goals[w, 0] = 0
    goals[w, 1] = 0
    off_court[w] = 0
    field = bank_field[b]
    return spawn(w, players, team_size, kickoff_prob, ball_radius, bank_kickoff[b], wp.vec2(field[0], bank_goal_width[b]),
                 ball_q, ball_d, root_q, root_d, limb_q, limb_q0, rng, qpos, qvel)


@wp.func
def after_placement(w: int, players: int, nv: int, accel_slot: wp.array2d(dtype=wp.int32), accel_rest: wp.vec3,
                    sensordata: wp.array2d(dtype=float), warmstart: wp.array2d(dtype=float)):
    """A placed player's accelerometer reads what it reads at rest; the solver starts afresh."""
    for p in range(players):
        for k in range(3):
            sensordata[w, accel_slot[p, k]] = accel_rest[k]
    for i in range(nv):
        warmstart[w, i] = 0.0


@wp.kernel
def k_seed(seed: int, rng: wp.array(dtype=wp.uint32)):
    w = wp.tid()
    rng[w] = wp.rand_init(seed, w)


@wp.kernel
def k_reset(players: int, team_size: int, nq: int, nv: int, nbank: int, kickoff_prob: float, ball_radius: float,
            ball_q: int, ball_d: int, root_q: wp.array2d(dtype=wp.int32), root_d: wp.array2d(dtype=wp.int32),
            limb_q: wp.array2d(dtype=wp.int32), limb_q0: wp.array2d(dtype=float), qpos0: wp.array(dtype=float),
            accel_slot: wp.array2d(dtype=wp.int32), accel_rest: wp.vec3,
            bank_kickoff: wp.array(dtype=wp.vec2), bank_field: wp.array(dtype=wp.vec3), bank_goal_width: wp.array(dtype=float),
            rng: wp.array(dtype=wp.uint32), pitch: wp.array(dtype=wp.int32), time: wp.array(dtype=float),
            qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), sensordata: wp.array2d(dtype=float),
            warmstart: wp.array2d(dtype=float), steps: wp.array(dtype=wp.int32), prev_action: wp.array3d(dtype=float),
            goals: wp.array2d(dtype=wp.int32), off_court: wp.array(dtype=wp.int32), done: wp.array(dtype=wp.int32),
            kickoff: wp.array(dtype=wp.int32), restart_flag: wp.array(dtype=wp.int32), home_goal: wp.array(dtype=float),
            a_goals: wp.array(dtype=float), a_net: wp.array(dtype=float), a_kspells: wp.array(dtype=float),
            a_knet: wp.array(dtype=float), spell_kickoff: wp.array(dtype=wp.int32)):
    """Every match anew."""
    w = wp.tid()
    kick = restart_world(w, nq, nv, nbank, players, team_size, kickoff_prob, ball_radius, ball_q, ball_d, root_q, root_d, limb_q,
                         limb_q0, qpos0, bank_kickoff, bank_field, bank_goal_width, rng, pitch, time, qpos, qvel, steps,
                         prev_action, goals, off_court)
    after_placement(w, players, nv, accel_slot, accel_rest, sensordata, warmstart)
    kickoff[w] = kick
    spell_kickoff[w] = kick
    done[w] = 0
    restart_flag[w] = 1
    home_goal[w] = 0.0
    a_goals[w] = 0.0
    a_net[w] = 0.0
    a_kspells[w] = 0.0
    a_knet[w] = 0.0


@wp.kernel
def k_begin(players: int, controlled: int, field_box: int, shrink: int, ball_q: int, ball_d: int, ball_geom: int,
            act_home: wp.array2d(dtype=float), row: wp.array2d(dtype=wp.int32), act_script: wp.array3d(dtype=float),
            net_out: wp.array2d(dtype=float), opp_kind: wp.array(dtype=wp.int32), opp_scale: wp.array(dtype=float),
            net_id: wp.array(dtype=wp.int32), net_row: wp.array(dtype=wp.int32), net_ready: wp.array(dtype=wp.int32),
            pitch: wp.array(dtype=wp.int32), bank_field: wp.array(dtype=wp.vec3), geom_xpos: wp.array2d(dtype=wp.vec3),
            done: wp.array(dtype=wp.int32), rng: wp.array(dtype=wp.uint32), ctrl: wp.array2d(dtype=float),
            prev_action: wp.array3d(dtype=float), qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
            off_court: wp.array(dtype=wp.int32), kickoff: wp.array(dtype=wp.int32), goals: wp.array2d(dtype=wp.int32),
            resetting: wp.array(dtype=wp.int32)):
    """Before the physics: every player's action into the controls (the policy's, a scripted opponent's, a
    snapshot's or a random draw), and a throw-in for a ball that left the field on the last step."""
    w = wp.tid()
    state = rng[w]
    resetting[w] = done[w]
    kind = opp_kind[w]
    for p in range(players):
        for k in range(3):
            a = float(0.0)
            if p < controlled:
                a = act_home[row[w, p], k]
            elif kind == OPP_RANDOM:
                a = wp.randf(state, -1.0, 1.0) * opp_scale[w]
            elif kind == OPP_SCRIPT:
                a = act_script[w, p - controlled, k]
            elif kind == OPP_NET:
                if net_ready[net_id[w]] != 0:
                    a = net_out[net_row[w] + p - controlled, k]
                else:                           # no checkpoint yet: weak random warm-up
                    a = wp.randf(state, -1.0, 1.0) * opp_scale[w]
            a = wp.clamp(a, -1.0, 1.0)
            ctrl[w, p * 3 + k] = a
            prev_action[w, p, k] = a
    # never with the field box, which skips that detector; a ball just placed by a kick-off is left where it is
    if field_box == 0:
        if off_court[w] != 0 and kickoff[w] == 0 and done[w] == 0:
            centre = geom_xpos[w, ball_geom]
            x = centre[0]
            y = centre[1]
            if shrink != 0:
                limit = bank_field[pitch[w]]
                x = wp.clamp(x, -limit[0], limit[0])
                y = wp.clamp(y, -limit[1], limit[1])
            qpos[w, ball_q] = x * wp.randf(state, 0.7, 0.9)
            qpos[w, ball_q + 1] = y * wp.randf(state, 0.7, 0.9)
            qpos[w, ball_q + 2] = 0.5
            qpos[w, ball_q + 3] = 1.0
            for i in range(3):
                qpos[w, ball_q + 4 + i] = 0.0
            for i in range(6):
                qvel[w, ball_d + i] = 0.0
    kickoff[w] = 0
    goals[w, 0] = 0
    goals[w, 1] = 0
    rng[w] = state


@wp.kernel
def k_detect_ball(ball_q: int, offset: wp.vec3, qpos: wp.array2d(dtype=float), goal_lower: wp.array2d(dtype=wp.vec3),
                  goal_upper: wp.array2d(dtype=wp.vec3), field_upper: wp.array(dtype=wp.vec3),
                  goals: wp.array2d(dtype=wp.int32), off_court: wp.array(dtype=wp.int32)):
    """SoccerWarpSim's goal and field-line detector, reading the ball's centre from qpos instead of from the
    kinematics: the ball is a free body under the world, its geom a fixed offset in the body's frame."""
    w = wp.tid()
    turn = wp.normalize(wp.quat(qpos[w, ball_q + 4], qpos[w, ball_q + 5], qpos[w, ball_q + 6], qpos[w, ball_q + 3]))
    ball = wp.vec3(qpos[w, ball_q], qpos[w, ball_q + 1], qpos[w, ball_q + 2]) + wp.quat_rotate(turn, offset)
    for g in range(2):
        lo = goal_lower[w, g]
        hi = goal_upper[w, g]
        if lo[0] < ball[0] and ball[0] < hi[0] and lo[1] < ball[1] and ball[1] < hi[1] and lo[2] < ball[2] and ball[2] < hi[2]:
            goals[w, g] = 1
    f = field_upper[w]
    if -f[0] < ball[0] and ball[0] < f[0] and -f[1] < ball[1] and ball[1] < f[1]:
        off_court[w] = 0
    else:
        off_court[w] = 1


@wp.kernel
def k_game(players: int, team_size: int, controlled: int, nq: int, nv: int, nbank: int, max_steps: int, terminate_on_goal: int,
           field_box: int, score_abs: int, kickoff_prob: float, ball_radius: float, ball_q: int, ball_d: int,
           root_q: wp.array2d(dtype=wp.int32), root_d: wp.array2d(dtype=wp.int32), limb_q: wp.array2d(dtype=wp.int32),
           limb_q0: wp.array2d(dtype=float), qpos0: wp.array(dtype=float), accel_slot: wp.array2d(dtype=wp.int32),
           accel_rest: wp.vec3, bank_kickoff: wp.array(dtype=wp.vec2), bank_field: wp.array(dtype=wp.vec3),
           bank_goal_width: wp.array(dtype=float), opp_kind: wp.array(dtype=wp.int32), net_id: wp.array(dtype=wp.int32),
           net_ready: wp.array(dtype=wp.int32), resetting: wp.array(dtype=wp.int32),
           rng: wp.array(dtype=wp.uint32), pitch: wp.array(dtype=wp.int32), time: wp.array(dtype=float),
           qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), sensordata: wp.array2d(dtype=float),
           warmstart: wp.array2d(dtype=float), steps: wp.array(dtype=wp.int32), prev_action: wp.array3d(dtype=float),
           goals: wp.array2d(dtype=wp.int32), off_court: wp.array(dtype=wp.int32), done: wp.array(dtype=wp.int32),
           kickoff: wp.array(dtype=wp.int32), restart_flag: wp.array(dtype=wp.int32), home_goal: wp.array(dtype=float),
           a_goals: wp.array(dtype=float), a_net: wp.array(dtype=float), a_kspells: wp.array(dtype=float),
           a_knet: wp.array(dtype=float), spell_kickoff: wp.array(dtype=wp.int32), diverged: wp.array(dtype=wp.int32),
           broken_match: wp.array(dtype=wp.int32),
           o_done: wp.array(dtype=wp.uint8), o_timeout: wp.array(dtype=wp.uint8), o_vs: wp.array(dtype=wp.uint8),
           o_scores: wp.array(dtype=float), o_goal_diff: wp.array(dtype=float), o_kspells: wp.array(dtype=float),
           o_knet: wp.array(dtype=float), row_of: wp.array2d(dtype=wp.int32), tally: wp.array2d(dtype=wp.int32)):
    """After the physics: goals, the end of an episode, respawns and restarts, the score counters."""
    w = wp.tid()
    if field_box != 0:
        off_court[w] = 0
    steps[w] = steps[w] + 1
    was_reset = resetting[w]

    # broken: a state that is not finite, or finite but far outside the game. Normal play stays under 50 in
    # every velocity and under 1,300 in every coordinate (a wheel's angle); a physics blow-up passes through
    # large finite values a step or more before it turns non-finite. A broken match is cut short in this step,
    # counts no goal and pays nothing (k_reward).
    broken = int(0)
    if was_reset == 0:
        for i in range(nq):
            if not wp.isfinite(qpos[w, i]) or wp.abs(qpos[w, i]) > 1.0e5:
                broken = 1
        for i in range(nv):
            if not wp.isfinite(qvel[w, i]) or wp.abs(qvel[w, i]) > 1.0e3:
                broken = 1
    broken_match[w] = broken

    # the home goal is checked first, as upstream: +1 when the home team scores, -1 when it concedes
    home = float(0.0)
    if was_reset == 0 and broken == 0:
        if goals[w, 0] != 0:
            home = -1.0
        elif goals[w, 1] != 0:
            home = 1.0
    scored = int(0)
    if home != 0.0:
        scored = 1
    terminated = int(0)
    if scored == 1 and terminate_on_goal != 0:
        terminated = 1
    truncated = int(0)
    if was_reset == 0:
        if steps[w] >= max_steps:
            truncated = 1
        if broken == 1:
            truncated = 1
            wp.atomic_add(diverged, 0, 1)
    over = int(0)
    if terminated == 1 or truncated == 1:
        over = 1
    done[w] = over
    home_goal[w] = home

    restart_flag[w] = 0
    if scored == 1 and terminated == 0:
        b = pitch[w]
        field = bank_field[b]
        kickoff[w] = spawn(w, players, team_size, kickoff_prob, ball_radius, bank_kickoff[b], wp.vec2(field[0], bank_goal_width[b]),
                           ball_q, ball_d, root_q, root_d, limb_q, limb_q0, rng, qpos, qvel)
        after_placement(w, players, nv, accel_slot, accel_rest, sensordata, warmstart)
    if was_reset != 0:
        kickoff[w] = restart_world(w, nq, nv, nbank, players, team_size, kickoff_prob, ball_radius, ball_q, ball_d, root_q, root_d,
                                   limb_q, limb_q0, qpos0, bank_kickoff, bank_field, bank_goal_width, rng, pitch, time, qpos, qvel,
                                   steps, prev_action, goals, off_court)
        after_placement(w, players, nv, accel_slot, accel_rest, sensordata, warmstart)
        restart_flag[w] = 1

    # the counters of the infos: goals, net goals, and the same over the spells that began with a kick-off
    count = wp.max(home, 0.0)
    if score_abs != 0:
        count = wp.abs(home)
    total = a_goals[w] + count
    net = a_net[w] + home
    spells = a_kspells[w]
    spell_net = a_knet[w]
    if home != 0.0 and spell_kickoff[w] != 0:
        spells = spells + 1.0
        spell_net = spell_net + home
    snapshot = int(0)
    if opp_kind[w] == OPP_NET:
        if net_ready[net_id[w]] != 0:
            snapshot = 1
    if home > 0.0:
        tally[w, 0] = tally[w, 0] + 1
    elif home < 0.0:
        tally[w, 1] = tally[w, 1] + 1
    for j in range(controlled):
        row = row_of[w, j]
        o_done[row] = wp.uint8(over)
        o_timeout[row] = wp.uint8(truncated)
        o_vs[row] = wp.uint8(snapshot)
        o_scores[row] = total
        o_goal_diff[row] = net
        o_kspells[row] = spells
        o_knet[row] = spell_net
    if over == 1:
        total = 0.0
        net = 0.0
        spells = 0.0
        spell_net = 0.0
    a_goals[w] = total
    a_net[w] = net
    a_kspells[w] = spells
    a_knet[w] = spell_net
    # a new spell starts where a goal left the game running and on the first observation of an episode
    if (home != 0.0 and over == 0) or was_reset != 0:
        spell_kickoff[w] = kickoff[w]


@wp.kernel
def k_pitch_field(width: int, flag: wp.array(dtype=wp.int32), pitch: wp.array(dtype=wp.int32),
                  bank: wp.array2d(dtype=float), field: wp.array2d(dtype=float)):
    """One of the model's pitch-dependent fields, for the matches that started an episode."""
    w = wp.tid()
    if flag[w] != 0:
        b = pitch[w]
        for i in range(width):
            field[w, i] = bank[b, i]


@wp.kernel
def k_pitch_rest(count: int, flag: wp.array(dtype=wp.int32), pitch: wp.array(dtype=wp.int32),
                 static_geom: wp.array(dtype=wp.int32), bank_xpos: wp.array2d(dtype=wp.vec3),
                 bank_xmat: wp.array2d(dtype=wp.mat33), bank_lower: wp.array2d(dtype=wp.vec3),
                 bank_upper: wp.array2d(dtype=wp.vec3), bank_field: wp.array(dtype=wp.vec3),
                 geom_xpos: wp.array2d(dtype=wp.vec3), geom_xmat: wp.array2d(dtype=wp.mat33),
                 goal_lower: wp.array2d(dtype=wp.vec3), goal_upper: wp.array2d(dtype=wp.vec3),
                 field_upper: wp.array(dtype=wp.vec3)):
    """The world poses of the geoms welded to the world (MuJoCo Warp places them once and never again), and
    the goal boxes and field lines the detector reads."""
    w = wp.tid()
    if flag[w] != 0:
        b = pitch[w]
        for i in range(count):
            geom_xpos[w, static_geom[i]] = bank_xpos[b, i]
            geom_xmat[w, static_geom[i]] = bank_xmat[b, i]
        for g in range(2):
            goal_lower[w, g] = bank_lower[b, g]
            goal_upper[w, g] = bank_upper[b, g]
        field_upper[w] = bank_field[b]


@wp.kernel
def k_obs(team_size: int, controlled: int, width: int, o_jpos: int, o_jvel: int, o_height: int, o_zaxis: int, o_prev: int,
          o_arena: int, o_onehot: int, sens_idx: wp.array2d(dtype=wp.int32), ball_slot: wp.array2d(dtype=wp.int32),
          root_body: wp.array(dtype=wp.int32), limb_q: wp.array2d(dtype=wp.int32), limb_d: wp.array2d(dtype=wp.int32),
          dest_row: wp.array2d(dtype=wp.int32), opp_kind: wp.array(dtype=wp.int32), opp_script: wp.array(dtype=wp.int32),
          opp_scale: wp.array(dtype=float), pitch: wp.array(dtype=wp.int32), bank_arena: wp.array2d(dtype=wp.vec3),
          sensordata: wp.array2d(dtype=float), qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
          xpos: wp.array2d(dtype=wp.vec3), xmat: wp.array2d(dtype=wp.mat33), prev_action: wp.array3d(dtype=float),
          obs: wp.array2d(dtype=float), act_script: wp.array3d(dtype=float)):
    """One player's policy input (obs_keys in order, then the within-team slot), written where it is read: a
    controlled player's row, or a league snapshot's input. A scripted opponent's next action instead."""
    w, p = wp.tid()
    body = root_body[p]
    origin = xpos[w, body]
    frame = xmat[w, body]
    b = pitch[w]
    shift = int(0)
    if p >= team_size:
        shift = 4                                # away players see the pitch's landmarks mirrored
    row = dest_row[w, p]
    if row >= 0:
        for i in range(width):
            s = sens_idx[p, i]
            if s >= 0:
                obs[row, i] = fix(sensordata[w, s])
        obs[row, o_jpos] = fix(qpos[w, limb_q[p, 0]])
        obs[row, o_jvel] = fix(qvel[w, limb_d[p, 0]])
        obs[row, o_height] = fix(origin[2])
        for k in range(3):
            obs[row, o_zaxis + k] = fix(frame[2, k])
            obs[row, o_prev + k] = fix(prev_action[w, p, k])
        col = int(o_arena)
        for k in range(8):
            offset = bank_arena[b, (k + shift) % 8] - origin
            if k == 1 or k == 5:                 # the goal mids are seen in 3D, the rest on the ground plane
                for j in range(3):
                    obs[row, col + j] = fix(offset[0] * frame[0, j] + offset[1] * frame[1, j] + offset[2] * frame[2, j])
                col = col + 3
            else:
                for j in range(2):
                    obs[row, col + j] = fix(offset[0] * frame[0, j] + offset[1] * frame[1, j])
                col = col + 2
        for k in range(team_size):
            slot = float(0.0)
            if k == p % team_size:
                slot = 1.0
            obs[row, o_onehot + k] = slot
    if p >= controlled:
        if opp_kind[w] == OPP_SCRIPT:
            j = p - controlled
            bx = sensordata[w, ball_slot[p, 0]]
            by = sensordata[w, ball_slot[p, 1]]
            reach = wp.sqrt(bx * bx + by * by)
            roll = float(0.0)
            kick = float(0.0)
            angle = float(0.0)
            strength = opp_scale[w]
            if opp_script[w] == SCRIPT_CHASER:   # chase the ball, kick when close
                angle = wp.atan2(by, bx)
                if wp.abs(angle) < 0.6:
                    roll = -1.0
                if reach < 1.0:
                    kick = 1.0
            else:                                # the keeper: 60% of the way from the own goal to the ball
                goal = bank_arena[b, (1 + shift) % 8] - origin
                gx = goal[0] * frame[0, 0] + goal[1] * frame[1, 0] + goal[2] * frame[2, 0]
                gy = goal[0] * frame[0, 1] + goal[1] * frame[1, 1] + goal[2] * frame[2, 1]
                tx = 0.6 * bx + 0.4 * gx
                ty = 0.6 * by + 0.4 * gy
                angle = wp.atan2(ty, tx)
                if wp.abs(angle) < 0.6 and wp.sqrt(tx * tx + ty * ty) > 0.5:
                    roll = -1.0
                if reach < 1.2:
                    kick = 1.0
            # steer > 0 turns the walker clockwise, which grows the bearing
            act_script[w, j, 0] = roll * strength
            act_script[w, j, 1] = wp.clamp(-2.0 * angle, -1.0, 1.0) * strength
            act_script[w, j, 2] = kick


@wp.kernel
def k_reward(team_size: int, controlled: int, ball_geom: int, ball_vel: wp.vec3i, team_chase: int,
             weights: wp.array2d(dtype=float), team_of: wp.array2d(dtype=wp.int32), row: wp.array2d(dtype=wp.int32),
             dense: wp.array(dtype=float),
             root_body: wp.array(dtype=wp.int32), pitch: wp.array(dtype=wp.int32), bank_arena: wp.array2d(dtype=wp.vec3),
             geom_xpos: wp.array2d(dtype=wp.vec3), sensordata: wp.array2d(dtype=float), xpos: wp.array2d(dtype=wp.vec3),
             cvel: wp.array2d(dtype=wp.spatial_vector), home_goal: wp.array(dtype=float),
             broken_match: wp.array(dtype=wp.int32), reward: wp.array(dtype=float)):
    """The shaped reward of the controlled players: goals, the ball's speed towards the goal to score in
    (one-sided), the speed towards the ball of the team's player nearest to it, a cost per step. Nothing in the
    step that cuts a match short as broken."""
    w = wp.tid()
    ball = geom_xpos[w, ball_geom]
    velocity = wp.vec3(sensordata[w, ball_vel[0]], sensordata[w, ball_vel[1]], sensordata[w, ball_vel[2]])
    b = pitch[w]
    scale = dense[0]
    for team in range(2):
        target = bank_arena[b, 5 - 4 * team]     # the home team scores in the away goal, landmark 5
        to_goal = target - ball
        progress = wp.dot(to_goal, velocity) / wp.max(wp.length(to_goal), 1.0e-12)
        nearest = int(0)
        nearest_gap = float(1.0e30)
        nearest_speed = float(0.0)
        for i in range(team_size):
            body = root_body[team * team_size + i]
            to_ball = ball - xpos[w, body]
            gap = wp.length(to_ball)
            if gap < nearest_gap:
                motion = cvel[w, body]
                nearest = i
                nearest_gap = gap
                nearest_speed = (to_ball[0] * motion[3] + to_ball[1] * motion[4]) / (wp.sqrt(to_ball[0] * to_ball[0] + to_ball[1] * to_ball[1]) + 1.0e-7)
        goal = home_goal[w]
        if team == 1:
            goal = -goal
        k = team_of[w, team]                     # the team's own weights: score, concede, ball, player, time
        for i in range(team_size):
            p = team * team_size + i
            if p < controlled:
                chase = nearest_speed
                if team_chase == 0 and i != nearest:
                    chase = 0.0
                # fix(): finite and within 1e3 whatever the state; a legitimate reward is under 250
                value = float(0.0)
                if broken_match[w] == 0:
                    value = fix(weights[k, 0] * wp.max(goal, 0.0) - weights[k, 1] * wp.max(-goal, 0.0)
                                + scale * weights[k, 2] * wp.max(progress, 0.0) + scale * weights[k, 3] * chase
                                - weights[k, 4])
                reward[row[w, p]] = value


class SoccerWp(IVecEnv):
    """`env_name: dmc_soccer_wp`. The env_config keys of SoccerWarp, less the ones the module docstring lists."""

    def __init__(self, config_name, num_actors, **kwargs):
        env_name = kwargs.pop('env_name', NATIVE_ENV_ID)
        if env_name != NATIVE_ENV_ID:
            raise ValueError(f'dmc_soccer_wp plays the BoxHead walker only ({NATIVE_ENV_ID}), got {env_name}')
        kwargs.pop('num_threads', None)
        team_size = int(kwargs.pop('team_size', 2))
        w_score, w_concede = float(kwargs.pop('goal_w_score', 150.0)), float(kwargs.pop('goal_w_concede', 0.0))
        w_ball, w_player = float(kwargs.pop('vel_ball_w', 0.5)), float(kwargs.pop('vel_player_w', 0.25))
        w_time, team_chase = float(kwargs.pop('time_w', 0.05)), bool(kwargs.pop('team_chase', True))
        self.dense_anneal_steps, self.dense_floor = kwargs.pop('dense_anneal_steps', 0), kwargs.pop('dense_floor', 0.15)
        self._anneal_step = 0
        if float(kwargs.pop('ball_potential_w', 0.0)):
            raise NotImplementedError('dmc_soccer_wp has no ball potential reward (ball_potential_w)')
        kwargs.pop('potential_gamma', None)
        if kwargs.pop('central_state', False):
            raise NotImplementedError('dmc_soccer_wp has no central value state (central_state)')
        seed = int(kwargs.pop('seed', 0))
        max_steps = kwargs.pop('max_episode_steps', 600)
        self.opponent = kwargs.pop('opponent', 'self')
        if self.opponent not in ('self', 'random', 'league'):
            raise ValueError(f'opponent must be self, random or league, got {self.opponent!r}')
        league_types, league_ckpt_dir = kwargs.pop('league_types', None), kwargs.pop('league_ckpt_dir', None)
        league_refresh = kwargs.pop('league_refresh', 500)
        population = kwargs.pop('population', None)
        if population and self.opponent != 'self':
            raise ValueError('population needs opponent: self (every player is controlled by one of its teams)')
        unknown = [t for t in (league_types or ()) if t not in KINDS]
        if unknown:
            raise NotImplementedError(f'dmc_soccer_wp has no opponent of the types {unknown}; it has {sorted(KINDS)}')
        self.team_size, self.players = team_size, 2 * team_size
        self.controlled = self.players if self.opponent == 'self' else team_size
        if num_actors % self.controlled:
            raise ValueError(f'num_actors={num_actors} must be a multiple of the controlled players per match={self.controlled}')
        self.num_matches = m = num_actors // self.controlled
        device = kwargs.pop('device', 'cuda:0')
        cuda_graph = bool(kwargs.pop('cuda_graph', True))
        self.fused = bool(kwargs.pop('fused', True))
        sim_kwargs = {k: kwargs.pop(k) for k in SIM_KEYS if k in kwargs}
        if kwargs:
            raise ValueError(f'dmc_soccer_wp does not know the env_config keys {sorted(kwargs)}')
        if sim_kwargs.get('physics', 'warp') != 'warp':
            raise NotImplementedError('dmc_soccer_wp runs on MuJoCo Warp only')
        # SoccerWarpSim's model, pitch bank, layout and physics passes; its torch game is not stepped
        self.sim = sim = SoccerWarpSim(m, team_size=team_size, device=device, seed=seed, max_episode_steps=max_steps,
                                       cuda_graph=False, **sim_kwargs)
        self.device = sim.device
        self._wp_device = str(self.device)
        p, c, lay, ph = self.players, self.controlled, sim.layout, sim.physics
        pa = p - c
        model = sim.mj_model
        self._keys = obs_keys(p)
        first = sim.observe()
        dims = [first[k].shape[-1] for k in self._keys]
        self.obs_dim = d = sum(dims) + team_size
        self.act_dim = ACTION_DIM
        self.max_steps = sim.max_steps
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (d,), dtype=np.float32)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)

        # --- the opponents ---------------------------------------------------------------------------------
        self.league = None
        kind, scale, script = np.zeros(m, np.int32), np.zeros(m, np.float32), np.zeros(m, np.int32)
        net_id, net_row = np.zeros(m, np.int32), np.zeros(m, np.int32)
        self._net_slices, net_worlds = [], []
        if self.opponent == 'league':
            self.league = lg = TorchOpponentLeague(m, self.device, seed=seed + 12345, types=league_types, ckpt_dir=league_ckpt_dir,
                                                   refresh_every=league_refresh, act_dim=ACTION_DIM, obs_dim=d,
                                                   rng=np.random.RandomState(seed + 12345))
            for ti, name in enumerate(lg.types):
                rows = lg.rows[ti].cpu().numpy()
                kind[rows], scale[rows], script[rows] = KINDS[name]
                if name in lg.LEAGUE_TYPES:
                    start = len(net_worlds)
                    net_id[rows] = lg.LEAGUE_TYPES.index(name)
                    net_row[rows] = (start + np.arange(len(rows))) * pa
                    net_worlds.extend(rows.tolist())
                    self._net_slices.append((name, start * pa, len(net_worlds) * pa))
        elif self.opponent == 'random':
            kind[:], scale[:] = KINDS['random'][:2]
        self.net_worlds = torch.as_tensor(np.asarray(net_worlds, dtype=np.int64), device=self.device)
        rows_home, rows_net = m * c, len(net_worlds) * pa
        dest = np.full((m, p), -1, np.int32)
        dest[:, :c] = np.arange(m * c).reshape(m, c)
        if net_worlds:
            dest[np.asarray(net_worlds), c:] = rows_home + np.arange(rows_net).reshape(-1, pa)

        # --- a population: several teams in one batch ------------------------------------------------------
        # population = {'teams': T, 'pairs': [[home team, away team, matches], ...]}: the matches are laid out in
        # these blocks, and the output rows are grouped by team (its home appearances block by block, then its
        # away appearances), so that each team's observations, actions, rewards and dones are one slice.
        team_of, teams = np.zeros((m, 2), np.int32), 1
        self.team_rows, self.blocks = None, None
        if population:
            teams = int(population['teams'])
            pairs = [tuple(int(v) for v in pair) for pair in population['pairs']]
            if sum(count for _, _, count in pairs) != m or any(not (0 <= t < teams) for h, a, _ in pairs for t in (h, a)):
                raise ValueError(f'population: the pairs must name teams 0..{teams - 1} and hold {m} matches in all')
            start, self.blocks = 0, []
            for home, away, count in pairs:
                team_of[start:start + count] = (home, away)
                self.blocks.append((home, away, start, count))
                start += count
            row, self.team_rows = 0, []
            for team in range(teams):
                first_row = row
                for side in range(2):
                    for block in self.blocks:
                        if block[side] == team:
                            lo, count = block[2], block[3]
                            dest[lo:lo + count, side * team_size:(side + 1) * team_size] = row + np.arange(count * team_size).reshape(count, team_size)
                            row += count * team_size
                self.team_rows.append((first_row, row))

        # --- where an observation comes from ---------------------------------------------------------------
        offsets, sens_idx, col = {}, np.full((p, d), -1, np.int32), 0
        for key, width in zip(self._keys, dims):
            offsets[key] = col
            if key in lay.sensors:
                sens_idx[:, col:col + width] = lay.sensors[key].cpu().numpy()
            col += width
        arena = [first[k].shape[-1] for k in ARENA_KEYS]
        assert arena == [2, 3, 2, 2, 2, 3, 2, 2] and [k for k in self._keys if k in ARENA_KEYS] == list(ARENA_KEYS), arena
        assert offsets[ARENA_KEYS[-1]] + 2 == col == d - team_size
        self.offsets = offsets                   # where each observation key starts in the policy input
        computed = [k for k in self._keys if k not in lay.sensors and k not in ARENA_KEYS]
        assert computed == ['joints_pos', 'joints_vel', 'body_height', 'world_zaxis', 'prev_action'], computed

        # --- arrays ----------------------------------------------------------------------------------------
        with wp.ScopedDevice(self._wp_device):
            ints = lambda x: wp.array(np.ascontiguousarray(np.asarray(x.cpu() if torch.is_tensor(x) else x), dtype=np.int32), dtype=wp.int32)
            share = lambda t, dtype: wp.from_torch(self._keep(t.float().contiguous()), dtype=wp.float32 if dtype is float else dtype)
            zeros = lambda shape, dtype=float: wp.zeros(shape, dtype=dtype)
            self.obs_array = zeros((rows_home + rows_net, d))
            self.reward_array, self.done_array = zeros(rows_home), zeros(rows_home, wp.uint8)
            self._timeout, self._vs = zeros(rows_home, wp.uint8), zeros(rows_home, wp.uint8)
            self._scores, self._goal_diff, self._kspells, self._knet = (zeros(rows_home) for _ in range(4))
            self._act_home, self._act_script = zeros((rows_home, 3)), zeros((m, max(pa, 1), 3))
            self._net_out = zeros((max(rows_net, 1), 3))
            self._rng, self._done, self._resetting = zeros(m, wp.uint32), zeros(m, wp.int32), zeros(m, wp.int32)
            self._steps, self._kickoff, self._pitch = zeros(m, wp.int32), zeros(m, wp.int32), zeros(m, wp.int32)
            self._restart, self._spell = zeros(m, wp.int32), zeros(m, wp.int32)
            self._prev_action, self._home_goal = zeros((m, p, 3)), zeros(m)
            self._a_goals, self._a_net, self._a_kspells, self._a_knet = (zeros(m) for _ in range(4))
            self._diverged, self._dense, self._net_ready = zeros(1, wp.int32), wp.ones(1, dtype=float), zeros(2, wp.int32)
            self._broken = zeros(m, wp.int32)                # 1 in the step that cuts a match short as broken
            self._weights = wp.array(np.tile(np.asarray([w_score, w_concede, w_ball, w_player, w_time], np.float32), (teams, 1)), dtype=float)
            self._tally = zeros((m, 2), wp.int32)
            wp.launch(k_seed, dim=m, inputs=[seed], outputs=[self._rng])

            t_root_q, t_root_d, t_limb_q, t_limb_d = ints(lay.root_q), ints(lay.root_d), ints(lay.limb_q), ints(lay.limb_d)
            t_limb_q0, t_qpos0 = share(lay.limb_q0, float), share(sim.qpos0, float)
            t_accel = ints(lay.sensors['sensors_accelerometer'])
            accel_rest = wp.vec3(*[float(x) for x in sim.accelerometer.cpu()])
            t_root_body, t_sens, t_ball_slot = ints(lay.root_body), ints(sens_idx), ints(lay.sensors['ball_ego_position'])
            ball_vel = wp.vec3i(*[int(x) for x in lay.ball_velocity.cpu()])
            b_kickoff, b_field = share(sim.bank_kickoff, wp.vec2), share(sim.bank_field, wp.vec3)
            b_goal_width, b_arena = share(sim.bank_goal_width, float), share(sim.bank_arena, wp.vec3)
            b_lower, b_upper = share(ph._bank_lower, wp.vec3), share(ph._bank_upper, wp.vec3)
            b_xpos, b_xmat, t_static = share(ph._bank_xpos, wp.vec3), share(ph._bank_xmat, wp.mat33), ints(ph._static)
            t_kind, t_script, t_net_id, t_net_row, t_dest = ints(kind), ints(script), ints(net_id), ints(net_row), ints(dest)
            t_team = ints(team_of)
            t_scale = wp.array(scale, dtype=float)
            data = ph.data
            nbank, nq, nv = len(sim.mj_models), model.nq, model.nv
            spawn_args = [float(sim.kickoff_prob), float(sim.kickoff_ball_radius), lay.ball_q, lay.ball_d]
            tables = [t_root_q, t_root_d, t_limb_q, t_limb_q0, t_qpos0, t_accel, accel_rest, b_kickoff, b_field, b_goal_width]
            state = [self._rng, self._pitch, data.time, data.qpos, data.qvel, data.sensordata, data.qacc_warmstart, self._steps,
                     self._prev_action, ph._goals, ph._off_court, self._done, self._kickoff, self._restart, self._home_goal,
                     self._a_goals, self._a_net, self._a_kspells, self._a_knet, self._spell]
            self._launch_reset = (k_reset, m, [p, team_size, nq, nv, nbank] + spawn_args + tables + state)
            self._launch_begin = (k_begin, m, [
                p, c, int(sim.field_box), int(sim.pitch_scale < 1), lay.ball_q, lay.ball_d, lay.ball_geom, self._act_home,
                t_dest, self._act_script, self._net_out, t_kind, t_scale, t_net_id, t_net_row, self._net_ready, self._pitch, b_field,
                data.geom_xpos, self._done, self._rng, data.ctrl, self._prev_action, data.qpos, data.qvel, ph._off_court,
                self._kickoff, ph._goals, self._resetting])
            self._launch_game = (k_game, m, [
                p, team_size, c, nq, nv, nbank, int(self.max_steps), int(sim.terminate_on_goal), int(sim.field_box),
                int(self.opponent == 'self')] + spawn_args + tables + [t_kind, t_net_id, self._net_ready, self._resetting] + state + [
                self._diverged, self._broken, self.done_array, self._timeout, self._vs, self._scores, self._goal_diff, self._kspells, self._knet,
                t_dest, self._tally])
            ball_body = int(model.geom_bodyid[lay.ball_geom])
            free_under_world = (model.body_parentid[ball_body] == 0 and model.body_jntnum[ball_body] == 1
                                and model.jnt_type[model.body_jntadr[ball_body]] == 0
                                and model.jnt_qposadr[model.body_jntadr[ball_body]] == lay.ball_q)
            if self.fused and not free_under_world:
                raise NotImplementedError('fused: the ball is not a free body under the world in this model')
            self._launch_detect = (k_detect_ball, m, [lay.ball_q, wp.vec3(*[float(x) for x in model.geom_pos[lay.ball_geom]]), data.qpos,
                                                      ph._goal_lower, ph._goal_upper, ph._field_upper, ph._goals, ph._off_court])
            self._launch_pitch = []
            for name, view in ph.model_fields.items():
                per_world = wp.from_torch(self._keep(view.reshape(m, -1)), dtype=wp.float32)
                bank = share(ph.bank[name].reshape(nbank, -1), float)
                self._launch_pitch.append((k_pitch_field, m, [bank.shape[1], self._restart, self._pitch, bank, per_world]))
            self._launch_pitch.append((k_pitch_rest, m, [
                len(ph._static), self._restart, self._pitch, t_static, b_xpos, b_xmat, b_lower, b_upper, b_field, data.geom_xpos,
                data.geom_xmat, ph._goal_lower, ph._goal_upper, ph._field_upper]))
            self._launch_obs = (k_obs, (m, p), [
                team_size, c, d, offsets['joints_pos'], offsets['joints_vel'], offsets['body_height'], offsets['world_zaxis'],
                offsets['prev_action'], offsets[ARENA_KEYS[0]], d - team_size, t_sens, t_ball_slot, t_root_body, t_limb_q, t_limb_d,
                t_dest, t_kind, t_script, t_scale, self._pitch, b_arena, data.sensordata, data.qpos, data.qvel, data.xpos,
                data.xmat, self._prev_action, self.obs_array, self._act_script])
            self._launch_reward = (k_reward, m, [
                team_size, c, lay.ball_geom, ball_vel, int(team_chase), self._weights, t_team, t_dest, self._dense,
                t_root_body, self._pitch, b_arena, data.geom_xpos, data.sensordata, data.xpos, data.cvel, self._home_goal,
                self._broken, self.reward_array])

        # --- the same memory, seen from torch ---------------------------------------------------------------
        view = wp.to_torch
        self._obs_all = view(self.obs_array)
        self.obs, self.net_in = self._obs_all[:rows_home], self._obs_all[rows_home:]
        self.reward, self.done_rows = view(self.reward_array), view(self.done_array).view(torch.bool)
        self._act_home_t, self._net_out_t = view(self._act_home), view(self._net_out)
        self.actions = self._act_home_t          # the controlled players' actions, by row: written in place by a population
        self.pitch, self.steps, self.done, self.kickoff_spawn = view(self._pitch), view(self._steps), view(self._done), view(self._kickoff)
        self.prev_action, self.spell_kickoff = view(self._prev_action), view(self._spell)
        self._restart_t, self._dense_t, self._net_ready_t, self._diverged_t = view(self._restart), view(self._dense), view(self._net_ready), view(self._diverged)
        self.infos = {'time_outs': view(self._timeout).view(torch.bool), 'scores': LazyArray(view(self._scores)),
                      'goal_diff': LazyArray(view(self._goal_diff)), 'vs_snapshot': LazyArray(view(self._vs).view(torch.bool)),
                      'kickoff_spells': LazyArray(view(self._kspells)), 'kickoff_goal_diff': LazyArray(view(self._knet))}
        # row_of[match, player]: the output row; team_of[match, side]: the team; weights[team]: score, concede,
        # ball, player, time (writable between steps); tally[match, side]: goals since it was last zeroed
        self.row_of, self.team_of, self.weights, self.tally = view(t_dest), view(t_team), view(self._weights), view(self._tally)
        self.health_every = 2000
        self._count, self._reported, self._ready = 0, {}, [None, None]

        # compile and allocate, then record the step
        self.graph = None
        self.reset()
        with wp.ScopedDevice(self._wp_device):
            self._step_body()
            if cuda_graph and self.device.type == 'cuda':
                with wp.ScopedCapture() as capture:
                    self._step_body()
                self.graph = capture.graph
        self._diverged_t.zero_()
        ph.overflow.zero_()

    def results(self):
        """[team, opponent] -> goals the team scored against that opponent since `tally` was last zeroed."""
        table = torch.zeros(len(self.team_rows), len(self.team_rows), dtype=torch.long, device=self.device)
        for home, away, first, count in self.blocks:
            goals = self.tally[first:first + count].sum(0)
            table[home, away] += goals[0]
            table[away, home] += goals[1]
        return table

    def _keep(self, tensor):
        """Hold on to a tensor whose memory a Warp array wraps."""
        if not hasattr(self, '_held'):
            self._held = []
        self._held.append(tensor)
        return tensor

    # --- the step ------------------------------------------------------------------------------------------

    def _launch(self, entry):
        kernel, dim, inputs = entry
        wp.launch(kernel, dim=dim, inputs=inputs, device=self._wp_device)

    def _observe_body(self):
        for entry in self._launch_pitch:
            self._launch(entry)
        self.sim.physics._refresh()
        self._launch(self._launch_obs)

    def _substeps_fused(self):
        """SoccerWarpSim's five substeps (solve and integrate, refresh, detect), less what a game inside the graph
        does not need. Sensors are read once per control step: the acceleration sensors in the last solve, the
        others in the refresh that follows the placements. And the last substep has no refresh of its own: its
        detector reads the ball from qpos, so the one refresh after the placements serves the whole step."""
        ph = self.sim.physics
        mjw, model, data = ph._mjw, ph.model, ph.data
        flags, count = model.opt.disableflags, ph.substeps_count
        try:
            for i in range(count):
                last = i == count - 1
                # the sensor passes look at this flag when they are called, which is when the graph is recorded
                model.opt.disableflags = flags if last else flags | int(mjw.DisableBit.SENSOR)
                mjw.step2(model, data)
                if not last:
                    mjw.fwd_position(model, data)
                    mjw.fwd_velocity(model, data)
                    wp.launch(ph._kernel, dim=self.num_matches, device=self._wp_device,
                              inputs=[data.geom_xpos, ph.ball_geom, ph._goal_lower, ph._goal_upper, ph._field_upper],
                              outputs=[ph._goals, ph._off_court])
        finally:
            model.opt.disableflags = flags
        self._launch(self._launch_detect)

    def _step_body(self):
        """One control step, start to finish. Recorded once as a CUDA graph."""
        ph = self.sim.physics
        self._launch(self._launch_begin)
        if not self.sim.field_box:
            ph._refresh()                        # a thrown-in ball's position, before the physics sees it
        if self.fused:
            self._substeps_fused()
        else:
            ph._substeps()                       # SoccerWarpSim's passes, a refresh after every substep
        self._launch(self._launch_game)
        self._observe_body()
        self._launch(self._launch_reward)

    def observe_now(self, new_pitch=False):
        """Recompute what follows from the state as it stands (after writing a state from outside): the
        derived physics quantities, the observations, the scripted opponents' next actions."""
        self._restart_t.fill_(1 if new_pitch else 0)
        with wp.ScopedDevice(self._wp_device):
            self._observe_body()

    @torch.no_grad()
    def reset(self):
        with wp.ScopedDevice(self._wp_device):
            self._launch(self._launch_reset)
            self._observe_body()
        self.done_rows.fill_(False)
        self.reward.zero_()
        return self.obs

    def _league_step(self):
        """The league's own bookkeeping (which snapshots are loaded) and the snapshots' actions for this step:
        torch networks reading the kernels' observation array and writing the kernels' action array."""
        league = self.league
        league._step += 1
        if (league._step - 1) % league.refresh_every == 0:
            league._refresh_league()
            nets = [league._net(name) for name in league.LEAGUE_TYPES]
            if [id(n) for n in nets] != [id(n) for n in self._ready]:
                for i, net in enumerate(nets):
                    if net is not None and net.rnn is not None:
                        raise NotImplementedError('dmc_soccer_wp plays feed-forward league snapshots only')
                    self._net_ready_t[i] = int(net is not None)
                self._ready = nets
        for name, lo, hi in self._net_slices:
            net = self._ready[league.LEAGUE_TYPES.index(name)]
            if net is not None:
                self._net_out_t[lo:hi] = net.act(self.net_in[lo:hi])

    @torch.no_grad()
    def step(self, actions):
        if actions is not self.actions:          # a population writes its teams' actions into `actions` itself
            self._act_home_t.copy_(torch.as_tensor(actions, device=self.device).reshape(-1, ACTION_DIM))
        if self.league is not None:
            self._league_step()
        self._anneal_step += 1                   # counted before the reward, as SoccerWarp does
        if self.dense_anneal_steps > 0:
            self._dense_t[0] = max(self.dense_floor, 1.0 - self._anneal_step / self.dense_anneal_steps)
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            with wp.ScopedDevice(self._wp_device):
                self._step_body()
        self._count += 1
        if self._count % self.health_every == 0:
            self._check_health()
        return self.obs, self.reward, self.done_rows, self.infos

    # --- the rest of the vecenv ----------------------------------------------------------------------------

    def health(self, clear=True):
        """As SoccerWarpSim.health: `diverged`, a running total of the matches cut short by a non-finite state,
        and per kind of overflow the number of matches it hit since the last call."""
        flags, ph = self.sim.physics.overflow, self.sim.physics
        report = {'diverged': int(self._diverged_t[0])}
        for name, bit in ph.overflow_flags.items():
            count = int(((flags & bit) != 0).sum())
            if count:
                report[name] = count
        if clear:
            flags.zero_()
        return report

    def _check_health(self):
        report = self.health()
        new = {k: v for k, v in report.items() if k not in ('iterations', 'ls_iterations')
               and v != (self._reported.get(k, 0) if k == 'diverged' else 0)}
        if new:
            print(f'WARNING: dmc_soccer_wp physics at step {self._count}: {new} (diverged: matches cut short by a non-finite '
                  f'state, a running total; the others: matches that overflowed a buffer in the last {self.health_every} steps)')
        self._reported = report

    def get_number_of_agents(self):
        return 1

    def get_env_info(self):
        return {'observation_space': self.observation_space, 'action_space': self.action_space, 'agents': 1,
                'autoreset_mode': 'next_step'}

    def get_env_state(self):
        state = {'anneal_step': self._anneal_step, 'game_rng_wp': wp.to_torch(self._rng).clone()}
        if self.league is not None:
            state['league_rng'] = self.league.rng.get_state()
        return state

    def set_env_state(self, env_state):
        if not env_state:
            return
        self._anneal_step = int(env_state.get('anneal_step', self._anneal_step))
        if isinstance(env_state.get('game_rng_wp'), torch.Tensor) and env_state['game_rng_wp'].shape == (self.num_matches,):
            wp.to_torch(self._rng).copy_(env_state['game_rng_wp'])
        if self.league is not None and isinstance(env_state.get('league_rng'), tuple):
            self.league.rng.set_state(env_state['league_rng'])


def register():
    """Make `env_name: dmc_soccer_wp` known to rl_games."""
    from rl_games.common import env_configurations, vecenv
    vecenv.register('DMC_SOCCER_WP', lambda config_name, num_actors, **kwargs: SoccerWp(config_name, num_actors, **kwargs))
    env_configurations.register('dmc_soccer_wp', {'vecenv_type': 'DMC_SOCCER_WP'})
