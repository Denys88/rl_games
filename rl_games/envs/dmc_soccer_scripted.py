"""A scripted team for dm_control BoxHead soccer: `SmartTeam`, for 1 to 3 players a side.

It acts on the players' own egocentric observations (the keys of dmc_soccer_selfplay.obs_keys), all matches
at once on the observations' device, so it plays on the GPU env and, through numpy, on envpool. Nothing is
learned: `PARAMS` holds every number, and each can be a per-match tensor, which is how they were tuned (many
parameter sets in one batch of matches).

How it plays, every control step:
  1. The team's observations are turned into one field frame (origin the centre spot, x towards the goal to
     score in): players, ball, opponents, with velocities.
  2. The ball's path is predicted (rolling friction, walls).
  3. One player is the striker: the one who can be behind the ball soonest. It picks where to send the ball
     (a part of the goal no opponent covers, or a team-mate in a better place: a pass), gets behind the ball
     on that line and drives through it.
  4. The others take places: the last one guards the line from the ball to the own goal and steps into
     shots; with three, one more keeps near the ball, to its side, for a pass or a loose ball.

The defaults were tuned by cross-entropy search over matches against a trained network (2v2) and against
the team itself (3v3); docs/DMC_SOCCER_WARP.md has the results.

BoxHead facts this relies on (measured, see docs/DMC_SOCCER_WARP.md): action = [roll, steer, kick];
roll = -1 drives along the body's x axis and +1 drives backwards just as fast; steer = +1 turns clockwise;
a ball hit at speed v leaves at about 1.8 v along the way the player was going.
"""

import math

import torch

# name: (default, low, high). The bounds are the search range of the tuner, not limits of the code.
PARAMS = {
    # ball model
    'ball_decel': (2.59, 0.5, 3.0),         # m/s^2, a rolling ball slows by this much
    # driving
    'steer_gain': (5.09, 1.0, 8.0),         # steer per radian of heading error
    'steer_damp': (0.6, 0.0, 0.8),          # steer per rad/s of yaw rate
    'drift_comp': (0.4, 0.0, 1.0),          # how much of the own velocity is steered against
    'throttle_gain': (1.9, 0.3, 3.0),       # roll per m/s of speed error
    'brake_decel': (3.06, 1.5, 6.0),        # m/s^2 assumed when slowing down for a place to stand
    'reverse_cos': (-0.019, -0.9, 0.3),     # drive backwards when the target is further behind than this cosine
    # striker
    'run_speed': (6.82, 3.0, 10.0),         # m/s assumed when estimating the time to the ball
    'detour': (0.6, 0.0, 8.0),              # m charged to a player on the wrong side of the ball
    'curve': (0.35, 0.3, 2.5),              # how far the run swings out, per radian off the line behind the ball
    'curve_max': (1.45, 1.3, 2.6),          # rad, the most the run points away from the ball, next to it
    'circle': (1.55, 0.8, 6.0),             # m, the radius the ball is gone round at
    'circle_speed': (0.015, 0.0, 0.25),     # m more radius per (m/s)^2 of the striker's own speed
    'grip': (5.01, 0.0, 12.0),              # m/s^2 sideways the run may count on when it arcs in behind the ball
    'wall_room': (1.6, 0.0, 2.4),           # m beyond the field's lines a player may plan to go
    'straight': (0.83, 0.05, 1.0),          # rad off the line within which the run is flat out
    'turn_speed': (2.75, 0.5, 8.0),         # m/s wanted next to the ball while off the line ...
    'turn_room': (1.05, 0.2, 4.0),          # ... plus this much per metre from it
    'flick': (-0.059, -1.0, 1.0),           # steer added at the ball, towards the aim
    'hit_speed': (9.1, 3.0, 16.0),          # m/s a struck ball is taken to leave at ...
    'vel_comp': (0.21, 0.0, 1.5),           # ... when leaning the strike against the ball's own motion (0: not at all)
    'flick_dist': (1.05, 0.7, 2.0),         # m from the ball where the flick starts
    'kick_dist': (0.34, 0.0, 2.5),          # the kick action is on within this distance of the ball
    'hysteresis': (0.033, 0.0, 1.5),        # s the current striker is preferred by
    'last_man_cost': (0.029, 0.0, 2.0),     # s added to the rearmost player's time to the ball
    # where to send the ball
    'lane_width': (4.96, 1.0, 6.0),         # m an opponent must be off the ball's line for it to count as free
    'goal_spread': (0.59, 0.2, 0.95),       # the side aims, as a fraction of the goal's half width
    'align_weight': (0.97, 0.0, 2.0),       # value of a target the striker already faces
    'centre_weight': (0.32, 0.0, 1.0),      # value of the middle of the goal over its sides
    'pass_bias': (-0.54, -1.0, 1.0),        # value added to a pass over a shot
    'pass_lead': (0.93, 0.0, 1.5),          # s of the receiver's own motion the pass is led by
    'pass_ahead': (0.44, 0.0, 6.0),         # m towards the goal the pass is put ahead of the receiver
    'shot_range': (1.14, 0.4, 2.5),         # shots lose value over this many field half lengths
    # the others
    'guard_frac': (0.53, 0.1, 0.9),         # the guard stands this far from the own goal towards the ball ...
    'guard_frac_up': (0.64, 0.1, 0.95),     # ... and this far when the ball is at the other end
    'guard_min': (5.09, 0.5, 6.0),          # m, never nearer the own goal than this
    'guard_gap': (2.24, 0.5, 8.0),          # m kept between the guard and the ball
    'shot_speed': (2.49, 0.5, 6.0),         # m/s towards the own goal at which a ball counts as a shot to step into
    'support_ahead': (7.2, -2.0, 12.0),     # m ahead of the ball where the free player waits
    'support_wide': (4.34, 1.0, 10.0),      # m to the side of the ball
    'stuck_after': (0.59, 0.2, 2.0),        # s of pushing without moving after which a player is taken to be jammed ...
    'escape_for': (0.57, 0.2, 1.5),         # ... and drives the other way for this long ...
    'escape_turn': (0.64, 0.0, 1.0),        # ... steering this much, to alternate sides
    'stand_tol': (0.74, 0.2, 2.0),          # m from its place at which a waiting player turns to face the ball
}

# what a team of three plays differently (tuned against the team above): its third player trails the ball
# instead of waiting ahead of it, and its guard comes further out
PARAMS_3 = {'brake_decel': 2.44, 'detour': 1.36, 'vel_comp': 0.63, 'pass_ahead': 0.48, 'guard_frac_up': 0.88, 'support_ahead': -0.77, 'support_wide': 3.13}

NEEDS = ('team_goal_mid', 'opponent_goal_mid', 'team_goal_front_left', 'field_front_left', 'sensors_velocimeter',
         'sensors_gyro', 'ball_ego_position', 'ball_ego_linear_velocity')

CONTROL_STEP = 0.025    # s between actions
MAX_SPEED = 10.0        # m/s, about what a BoxHead reaches
BALL_RADIUS = 0.35
REACH = 0.7             # m between the centres of a player and the ball in contact


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _perp(v):
    """A quarter turn counter-clockwise."""
    return torch.stack([-v[..., 1], v[..., 0]], dim=-1)


def _dot(a, b):
    return (a * b).sum(-1)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _segment_distance(points, start, end):
    """Distance from `points` (..., 2) to the segments start-end (..., 2), broadcast."""
    line = end - start
    along = (_dot(points - start, line) / _dot(line, line).clamp_min(1e-6)).clamp(0.0, 1.0)
    return (points - start - along.unsqueeze(-1) * line).norm(dim=-1)


class Field:
    """The team's view of a step, in its field frame: (M, T, ...) per own player, (M, ...) per match."""

    def __init__(self, obs, team_size):
        t = team_size
        own, opp = obs['team_goal_mid'][..., :2].float(), obs['opponent_goal_mid'][..., :2].float()
        ex = _unit(opp - own)
        ey = _perp(ex)
        centre = 0.5 * (own + opp)

        def point(p):
            q = p[..., :2].float() - centre
            return torch.stack([_dot(q, ex), _dot(q, ey)], dim=-1)

        def vector(v):
            v = v[..., :2].float()
            return torch.stack([_dot(v, ex), _dot(v, ey)], dim=-1)

        self.pos = point(torch.zeros_like(own))                                  # (M, T, 2)
        self.heading = torch.stack([ex[..., 0], ey[..., 0]], dim=-1)             # unit, the body's x axis
        self.vel = vector(obs['sensors_velocimeter'])
        self.spin = obs['sensors_gyro'][..., 2].float()                          # rad/s, counter-clockwise

        def seen_velocity(position, relative):
            # the ego velocity sensors are relative to the player's moving, turning frame
            return vector(relative) + self.vel + self.spin.unsqueeze(-1) * _perp(point(position) - self.pos)

        # every player sees the same ball and the same opponents: the first player's view is taken
        self.ball = point(obs['ball_ego_position'])[:, 0]                                             # (M, 2)
        self.ball_vel = seen_velocity(obs['ball_ego_position'], obs['ball_ego_linear_velocity'])[:, 0]
        self.ball_height = obs['ball_ego_position'][:, 0, 2].float() + 1.085 - BALL_RADIUS            # above rest
        if f'opponent_{t - 1}_ego_position' in obs:
            self.opp = torch.stack([point(obs[f'opponent_{k}_ego_position'])[:, 0] for k in range(t)], dim=1)   # (M, T, 2)
            self.opp_vel = torch.stack([seen_velocity(obs[f'opponent_{k}_ego_position'],
                                                      obs[f'opponent_{k}_ego_linear_velocity'])[:, 0] for k in range(t)], dim=1)
        else:                                               # a caller without the opponents: they are far away
            self.opp = torch.full_like(self.pos, 1e3)
            self.opp_vel = torch.zeros_like(self.pos)
        half = point(obs['field_front_left'])[:, 0].abs()
        self.length, self.width = half[:, 0], half[:, 1]                                              # (M,) half sizes
        self.goal_width = point(obs['team_goal_front_left'])[:, 0, 1].abs()                           # (M,) half width


class SmartTeam:
    """A scripted team. `act(obs)` takes the team's observations, (M, T, d) per key, and returns (M, T, 3).

    params: {name: float or (M,) tensor} over PARAMS' defaults."""

    def __init__(self, team_size, params=None):
        if not 1 <= team_size <= 3:
            raise ValueError('SmartTeam plays with 1 to 3 players a side')
        self.team_size = team_size
        self.params = {name: default for name, (default, _, _) in PARAMS.items()}
        unknown = set(params or {}) - set(PARAMS)
        if unknown:
            raise ValueError(f'unknown parameters {sorted(unknown)}')
        if team_size == 3:
            self.params.update(PARAMS_3)
        self.params.update(params or {})
        self.striker = None                # (M,) the last step's striker
        self.jammed = None                 # (M, T) s each player has pushed without moving
        self.escape = None                 # (M, T) s left of driving out of a jam, signed by the roll to use
        self.escapes = None                # (M, T) how many times it has done so, for the side to steer to
        self.last = {}                     # what the last step decided, for tools and tests

    def _p(self, name, like):
        """A parameter as (M, 1) on the device of `like`."""
        value = self.params[name]
        if torch.is_tensor(value):
            return value.to(like.device, like.dtype).reshape(-1, 1)
        return torch.full((1, 1), float(value), device=like.device, dtype=like.dtype)

    # --- the ball ------------------------------------------------------------------------------------------

    def _ball_at(self, f, time, decel):
        """The ball's place `time` (M, K) seconds on: straight, slowing by `decel`, folded back at the walls."""
        speed = f.ball_vel.norm(dim=-1, keepdim=True)                               # (M, 1)
        moving = torch.minimum(time, speed / decel)
        travel = speed * moving - 0.5 * decel * moving * moving                      # (M, K)
        raw = f.ball[:, None] + _unit(f.ball_vel)[:, None] * travel.unsqueeze(-1)    # (M, K, 2)
        limit = torch.stack([f.length, f.width], dim=-1)[:, None] - BALL_RADIUS      # (M, 1, 2)
        span = 4.0 * limit
        folded = torch.remainder(raw + limit, span)
        return torch.where(folded > 2.0 * limit, span - folded, folded) - limit

    # --- driving -------------------------------------------------------------------------------------------

    def _drive(self, f, target, speed, stop, floor=0.0):
        """Roll and steer for every player towards `target` (M, T, 2), wanting `speed` (M, T) there;
        `stop` (M, T) bool slows down to arrive, to no less than `floor`. Either end of the body leads."""
        like = f.pos
        to = target - f.pos
        distance = to.norm(dim=-1)
        direction = _unit(to)
        arrive = torch.sqrt(2.0 * self._p('brake_decel', like) * distance)
        wanted = torch.where(stop, torch.minimum(speed, arrive.clamp_min(floor)), speed)
        wanted_vel = direction * wanted.unsqueeze(-1)
        aim = _unit(wanted_vel - self._p('drift_comp', like).unsqueeze(-1) * (f.vel - direction * _dot(f.vel, direction).unsqueeze(-1)))
        cos, sin = _dot(f.heading, aim), _cross(f.heading, aim)
        backwards = cos < self._p('reverse_cos', like)
        lead = torch.where(backwards, -1.0, 1.0)                                     # which end goes first
        error = torch.atan2(sin * lead, cos * lead)                                  # counter-clockwise turn wanted
        steer = -(self._p('steer_gain', like) * error - self._p('steer_damp', like) * f.spin)
        along = _dot(f.vel, f.heading) * lead
        push = self._p('throttle_gain', like) * (wanted * torch.cos(error).clamp_min(0.0) - along)
        # roll < 0 drives forwards
        return (-lead * push).clamp(-1.0, 1.0), steer.clamp(-1.0, 1.0), error

    def _unjam(self, f, roll, steer):
        """Players lock into each other, the ball and the walls: one that pushes and does not move drives
        the other way for a moment. Returns roll, steer and who is doing so, (M, T) each."""
        like = f.pos
        if self.jammed is None or self.jammed.shape != roll.shape:
            self.jammed, self.escape, self.escapes = torch.zeros_like(roll), torch.zeros_like(roll), torch.zeros_like(roll)
        pushing = (roll.abs() > 0.5) & (f.vel.norm(dim=-1) < 0.4) & (self.escape == 0)
        self.jammed = torch.where(pushing, self.jammed + CONTROL_STEP, torch.zeros_like(roll))
        start = self.jammed > self._p('stuck_after', like)
        self.escape = torch.where(start, -torch.sign(roll) * self._p('escape_for', like), self.escape)
        self.escapes = self.escapes + start.to(roll.dtype)
        self.jammed = torch.where(start, torch.zeros_like(roll), self.jammed)
        escaping = self.escape != 0
        side = torch.where(torch.remainder(self.escapes, 2.0) < 1.0, -1.0, 1.0)
        roll = torch.where(escaping, torch.sign(self.escape), roll)
        steer = torch.where(escaping, side * self._p('escape_turn', like), steer)
        left = (self.escape.abs() - CONTROL_STEP).clamp_min(0.0)
        self.escape = torch.sign(self.escape) * left
        return roll, steer, escaping

    # --- a step --------------------------------------------------------------------------------------------

    @torch.no_grad()
    def act(self, obs):
        t = self.team_size
        f = Field(obs, t)
        like = f.pos
        m = like.shape[0]
        p = lambda name: self._p(name, like)
        rows = torch.arange(m, device=like.device)
        goal = torch.stack([f.length, torch.zeros_like(f.length)], dim=-1)           # (M, 2) the goal to score in
        own_goal = -goal

        # who strikes: the time each player needs to the ball, more from the wrong side of it
        decel = p('ball_decel')
        time = (f.pos - f.ball[:, None]).norm(dim=-1) / p('run_speed')
        for _ in range(2):
            ball = self._ball_at(f, time, decel)                                     # (M, T, 2)
            to = ball - f.pos
            behind = _dot(_unit(to), _unit(goal[:, None] - ball))                    # 1 behind the ball, -1 in front of it
            time = (to.norm(dim=-1) + p('detour') * (1.0 - behind)) / p('run_speed')
        cost = time.clone()
        if t > 1:
            rear = f.pos[..., 0].argmin(dim=1)
            cost[rows, rear] += p('last_man_cost')[:, 0]
            if self.striker is not None and self.striker.shape[0] == m:
                cost[rows, self.striker] -= p('hysteresis')[:, 0]
        striker = cost.argmin(dim=1)
        self.striker = striker
        is_striker = torch.nn.functional.one_hot(striker, t).bool()                  # (M, T)

        # where each player would meet the ball, and the striker
        ball_all = self._ball_at(f, time, decel)                                     # (M, T, 2)
        s_pos, s_time, ball_then = f.pos[rows, striker], time[rows, striker], ball_all[rows, striker]

        # where to send it: three parts of the goal, and each team-mate
        spread = p('goal_spread')[:, 0] * f.goal_width
        aims = [torch.stack([f.length + 1.0, spread * k], dim=-1) for k in (-1.0, 0.0, 1.0)]
        lead = f.pos + f.vel * p('pass_lead').unsqueeze(-1)
        lead = lead + torch.stack([p('pass_ahead'), torch.zeros_like(p('pass_ahead'))], dim=-1)
        lead = torch.minimum(torch.maximum(lead, -(torch.stack([f.length, f.width], -1)[:, None] - 1.0)),
                             torch.stack([f.length, f.width], -1)[:, None] - 1.0)
        aims = torch.cat([torch.stack(aims, dim=1), lead], dim=1)                    # (M, 3 + T, 2)
        opp_then = f.opp + f.opp_vel * s_time[:, None, None].clamp(max=1.0)
        lane = _segment_distance(opp_then[:, None], ball_then[:, None, None], aims[:, :, None]).amin(dim=-1)   # (M, 3 + T)
        free = (lane / p('lane_width')).clamp(max=1.0)
        way = _unit(aims - ball_then[:, None])
        facing = _dot(way, _unit(ball_then - s_pos)[:, None])                        # 1: the striker is behind the ball for it
        far = (aims - ball_then[:, None]).norm(dim=-1) / f.length[:, None]
        value = free + p('align_weight') * facing
        value[:, 1] += p('centre_weight')[:, 0]
        value[:, :3] -= far[:, :3] / p('shot_range')
        # a pass: to a team-mate nearer the goal than the ball, valued by how free the receiver's own shot is
        receiver_shot = _segment_distance(opp_then[:, None], lead[:, :, None], goal[:, None, None]).amin(dim=-1)
        ahead = lead[..., 0] > ball_then[:, None, 0] + 1.0
        length = (lead - ball_then[:, None]).norm(dim=-1)
        pass_ok = ahead & ~is_striker & (length > 4.0)
        value[:, 3:] = torch.where(pass_ok, value[:, 3:] + p('pass_bias') + (receiver_shot / p('lane_width')).clamp(max=1.0)
                                   - (goal[:, None] - lead).norm(dim=-1) / f.length[:, None] / p('shot_range'), -1e3)
        choice = value.argmax(dim=1)
        aim = aims[rows, choice]                                                     # (M, 2)
        passing = choice >= 3

        # every player's run at the ball, on a curve that ends behind it: the further off the line through the
        # ball to the aim, the more the run points away from the ball, to the side the player is already on.
        # The striker's aim is the one chosen above, the others' the middle of the goal.
        # A moving ball keeps its motion across the strike, so the strike leans against it.
        aim_all = torch.where(is_striker[..., None], aim[:, None], goal[:, None])
        shot = _unit(_unit(aim_all - ball_all) * p('hit_speed').unsqueeze(-1) - p('vel_comp').unsqueeze(-1) * f.ball_vel[:, None])
        to = ball_all - f.pos
        reach = to.norm(dim=-1)                                                      # (M, T)
        line = _unit(to)
        off = torch.atan2(_cross(shot, line), _dot(shot, line))                      # 0 behind the ball, +-pi in front of it
        # far from the ball the run points at the edge of a circle round it; inside the circle, outwards
        circle = p('circle') + p('circle_speed') * _dot(f.vel, f.vel)
        most = torch.where(reach > circle, torch.asin((circle / reach.clamp_min(1e-3)).clamp(max=1.0)),
                           0.5 * math.pi + (p('curve_max') - 0.5 * math.pi) * (1.0 - reach / circle))
        way_round = torch.where(off >= 0, 1.0, -1.0)
        # the circle's point on the player's side of the ball; when it is beyond the walls, the other way round
        beside = ball_all - _perp(shot) * (way_round * circle).unsqueeze(-1)
        room = (torch.stack([f.length, f.width], dim=-1) + p('wall_room'))[:, None]
        blocked = (beside.abs() > room).any(dim=-1)
        swing = torch.where(blocked, -way_round * most, way_round * torch.minimum(p('curve') * off.abs(), most))
        travel = line * torch.cos(swing).unsqueeze(-1) + _perp(line) * torch.sin(swing).unsqueeze(-1)
        run_target = f.pos + travel * reach.clamp_min(2.0).unsqueeze(-1)
        lined_up = (off.abs() < p('straight')) & ~blocked
        # off the line: slow enough to turn in, or as fast as the arc from here to behind the ball allows
        arc = torch.sqrt(p('grip') * reach / (2.0 * torch.sin(off).abs() + 1e-3))
        run_speed = torch.maximum(p('turn_speed') + p('turn_room') * reach, arc).clamp(max=MAX_SPEED)
        run_speed = torch.where(lined_up, MAX_SPEED, run_speed)

        target, speed = run_target, run_speed
        stop = torch.zeros(m, t, dtype=torch.bool, device=like.device)
        at_place = stop
        if t > 1:
            # the guard: the rearmost of the others, on the line from the ball to the own goal
            others = f.pos[..., 0].masked_fill(is_striker, 1e3)
            guard = others.argmin(dim=1)
            is_guard = torch.nn.functional.one_hot(guard, t).bool()
            up = ((f.ball[:, 0] / f.length + 1.0) * 0.5).clamp(0.0, 1.0)[:, None]    # 0 at the own goal, 1 at theirs
            frac = p('guard_frac') + (p('guard_frac_up') - p('guard_frac')) * up
            out = f.ball - own_goal
            gap = out.norm(dim=-1, keepdim=True)
            place = (frac * gap).clamp(max=(gap - p('guard_gap')).clamp_min(0.0)).clamp_min(p('guard_min'))
            g_target = own_goal + _unit(out) * place
            # a ball coming at the goal: step into its path where it passes the guard's depth
            towards = -f.ball_vel[:, 0]
            cross_time = ((f.ball[:, 0] - g_target[:, 0]) / towards.clamp_min(1e-3)).clamp(0.0, 3.0)
            crossing = f.ball[:, 1] + f.ball_vel[:, 1] * cross_time
            is_shot = (towards > p('shot_speed')[:, 0]) & (f.ball[:, 0] > g_target[:, 0])
            g_target = torch.where(is_shot[:, None], torch.stack([g_target[:, 0], crossing.clamp(-f.width, f.width)], dim=-1), g_target)
            place_target = g_target[:, None].expand(m, t, 2)
            if t > 2:
                # the free player: ahead of the ball, on the side with more room
                wide = torch.where(f.ball[:, 1] >= 0, -1.0, 1.0) * p('support_wide')[:, 0]
                spot = torch.stack([(f.ball[:, 0] + p('support_ahead')[:, 0]).clamp(-f.length + 2.0, f.length - 3.0),
                                    (f.ball[:, 1] + wide).clamp(-f.width + 1.5, f.width - 1.5)], dim=-1)
                place_target = torch.where(is_guard[..., None], place_target, spot[:, None])
            target = torch.where(is_striker[..., None], run_target, place_target)
            speed = torch.where(is_striker, run_speed, torch.full_like(run_speed, MAX_SPEED))
            stop = ~is_striker
            # a waiting player at its place turns to face the ball
            at_place = stop & ((target - f.pos).norm(dim=-1) < p('stand_tol'))

        roll, steer, _ = self._drive(f, target, speed, stop)
        if at_place.any():
            to_ball = _unit(f.ball[:, None] - f.pos)
            cos, sin = _dot(f.heading, to_ball), _cross(f.heading, to_ball)
            error = torch.atan2(sin, cos)
            face = (-(p('steer_gain') * error - p('steer_damp') * f.spin)).clamp(-1.0, 1.0)
            hold = (p('throttle_gain') * -_dot(f.vel, f.heading)).clamp(-1.0, 1.0)
            steer = torch.where(at_place, face, steer)
            roll = torch.where(at_place, -hold, roll)
        roll, steer, escaping = self._unjam(f, roll, steer)
        ball_gap = (f.ball[:, None] - f.pos).norm(dim=-1)
        # at the ball the striker adds a turn that swings its body towards the aim
        flick = -p('flick') * torch.sign(off)
        steer = torch.where(is_striker & ~escaping & (ball_gap < p('flick_dist')), (steer + flick).clamp(-1.0, 1.0), steer)
        kick = torch.where(ball_gap < p('kick_dist'), 1.0, 0.0).to(like.dtype)
        self.last = {'striker': striker, 'passing': passing, 'aim': aim, 'lined_up': lined_up[rows, striker], 'field': f}
        return torch.stack([roll, steer, kick], dim=-1)
