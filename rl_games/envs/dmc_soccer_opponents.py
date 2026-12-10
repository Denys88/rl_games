"""Opponent league for EnvPool dm_control soccer self-play.

Each match is assigned one of several opponent types for the away team.
Scripted opponents act from the away players' own egocentric observations;
league opponents run frozen past checkpoints of the training policy
(lagged self-play), refreshed from the run's checkpoint dir.

BoxHead action conventions (measured on envpool 1.2.7, not assumed):
action = [roll, steer, kick], all in [-1, 1]. roll = -1 drives forward (the
actuator gear is negative). steer = +1 turns the walker CLOCKWISE, i.e. it
INCREASES the egocentric bearing of a fixed landmark -- so steering toward a
target at bearing `ang` needs steer = -ang, which is what `_steer_to` returns.
These are the 3-DoF boxhead conventions; the ant (8) and humanoid (56) soccer
walkers have their own action layouts and the scripted opponents below do not
apply to them.
"""

import glob
import os

import numpy as np


def _steer_to(ang):
    # NEGATIVE: steer > 0 rotates the walker clockwise, which grows `ang`.
    # Verified by driving steer = +1 and watching a fixed landmark's ego
    # bearing climb monotonically; the opposite sign steers away from the
    # target (the chaser then loses ground on the ball instead of closing).
    return np.clip(-2.0 * ang, -1, 1)


def chaser(obs_away, strength=1.0):
    """Chase the ball, kick when close."""
    bx = obs_away["ball_ego_position"][..., 0]
    by = obs_away["ball_ego_position"][..., 1]
    ang = np.arctan2(by, bx)
    dist = np.sqrt(bx * bx + by * by)
    roll = np.where(np.abs(ang) < 0.6, -1.0, 0.0) * strength
    steer = _steer_to(ang) * strength
    kick = np.where(dist < 1.0, 1.0, 0.0)
    return np.stack([roll, steer, kick], axis=-1)


def keeper(obs_away):
    """Sit between own goal and the ball; clear when the ball is close."""
    bx = obs_away["ball_ego_position"][..., 0]
    by = obs_away["ball_ego_position"][..., 1]
    gx = obs_away["team_goal_mid"][..., 0]
    gy = obs_away["team_goal_mid"][..., 1]
    # target: 60% of the way from own goal toward the ball
    tx = 0.6 * bx + 0.4 * gx
    ty = 0.6 * by + 0.4 * gy
    ang = np.arctan2(ty, tx)
    dist = np.sqrt(tx * tx + ty * ty)
    roll = np.where((np.abs(ang) < 0.6) & (dist > 0.5), -1.0, 0.0)
    steer = _steer_to(ang)
    ball_dist = np.sqrt(bx * bx + by * by)
    kick = np.where(ball_dist < 1.2, 1.0, 0.0)
    return np.stack([roll, steer, kick], axis=-1)


class FrozenPolicy:
    """Minimal torch replica of the rl_games actor (mlp + mu) for inference.

    Hardcodes the shipped config's network and checks none of it:
    `activation: elu` (a checkpoint trained with another activation loads
    without error and plays wrong actions), `fixed_sigma: True` with
    `mu_activation: None` (only the mu head is read and the mean is played,
    clamped to [-1, 1]), `normalize_input: True` (the running_mean_std.*
    keys must exist), Linear layers at even actor_mlp indices (no layernorm
    or dropout between them).

    A policy with memory (`network.rnn`, name lstm, shared trunk) is played
    with its LSTM: `act` keeps one hidden state per row and per `key`, so one
    snapshot can serve several groups of matches, and `reset` clears the rows
    whose episode ended. The options before_mlp, concat_input, concat_output
    and layer_norm are read off the weight shapes.
    """

    def __init__(self, checkpoint_path):
        import torch

        # mtime read BEFORE the load: a file rewritten during the load then
        # reads as stale at the next refresh instead of being kept
        self.mtime = os.path.getmtime(checkpoint_path)
        ckpt = torch.load(checkpoint_path, map_location="cpu",
                          weights_only=False)
        # torch.compile'd models save keys with an "_orig_mod." prefix
        model = {k.replace("_orig_mod.", ""): v
                 for k, v in ckpt["model"].items()}
        self.mean = model["running_mean_std.running_mean"].float()
        self.var = model["running_mean_std.running_var"].float()
        self.linears = []
        i = 0
        while f"a2c_network.actor_mlp.{i}.weight" in model:
            self.linears.append((
                model[f"a2c_network.actor_mlp.{i}.weight"].float(),
                model[f"a2c_network.actor_mlp.{i}.bias"].float()))
            i += 2  # Linear layers sit at even indices (activation between)
        self.mu_w = model["a2c_network.mu.weight"].float()
        self.mu_b = model["a2c_network.mu.bias"].float()
        self.path = checkpoint_path
        self.rnn = None
        self._states = {}  # key -> (h, c), each (layers, rows, hidden)
        if any(k.startswith("a2c_network.a_rnn.") for k in model):
            raise ValueError(
                "a snapshot with `network.separate: True` and an rnn is not "
                "supported: only the shared trunk's `network.rnn`")
        if "a2c_network.rnn.rnn.weight_ih_l0" in model:
            self._load_rnn(model)

    def _load_rnn(self, model):
        import torch

        prefix = "a2c_network.rnn.rnn."
        weights = {k[len(prefix):]: v.float() for k, v in model.items()
                   if k.startswith(prefix)}
        rnn_in = weights["weight_ih_l0"].shape[1]
        hidden = weights["weight_hh_l0"].shape[1]
        if weights["weight_ih_l0"].shape[0] != 4 * hidden:
            raise ValueError(
                "only LSTM snapshots are supported (`network.rnn.name: lstm`)")
        layers = sum(k.startswith("weight_ih_l") for k in weights)
        self.rnn = torch.nn.LSTM(rnn_in, hidden, layers)
        self.rnn.load_state_dict(weights)
        self.rnn.eval()
        self.layer_norm = None
        if "a2c_network.layer_norm.weight" in model:
            self.layer_norm = (model["a2c_network.layer_norm.weight"].float(),
                               model["a2c_network.layer_norm.bias"].float())
        # the layout, from the shapes: the LSTM sits after the MLP unless the
        # MLP's first layer is not obs-wide; either side may also get the
        # normalized observation appended
        obs_dim = self.mean.shape[0]
        mlp_in = self.linears[0][0].shape[1]
        mlp_out = self.linears[-1][0].shape[0]
        head_in = self.mu_w.shape[1]
        self.rnn_first = mlp_in != obs_dim
        if self.rnn_first:
            self.concat_input = False
            self.concat_output = mlp_in == hidden + obs_dim
            ok = (rnn_in == obs_dim and head_in == mlp_out
                  and mlp_in in (hidden, hidden + obs_dim))
        else:
            self.concat_input = rnn_in == mlp_out + obs_dim
            self.concat_output = head_in == hidden + obs_dim
            ok = (rnn_in in (mlp_out, mlp_out + obs_dim)
                  and head_in in (hidden, hidden + obs_dim))
        if not ok:
            raise ValueError(
                f"unrecognised rnn layout: obs {obs_dim}, mlp {mlp_in}->"
                f"{mlp_out}, lstm {rnn_in}->{hidden}, mean head {head_in}")

    def _mlp(self, x):
        import torch

        for w, b in self.linears:
            x = torch.nn.functional.elu(x @ w.T + b)
        return x

    def act(self, obs, key=None):
        """The mean action for each row of `obs`. For a policy with memory the
        rows must be the same players in the same order at every call with the
        same `key`: each call advances their hidden state by one step."""
        import torch

        with torch.no_grad():
            x = torch.from_numpy(obs).float()
            x = torch.clamp(
                (x - self.mean) / torch.sqrt(self.var + 1e-5), -5, 5)
            if self.rnn is None:
                out = self._mlp(x)
            else:
                out = x if self.rnn_first else self._mlp(x)
                if self.concat_input:
                    out = torch.cat([out, x], dim=1)
                state = self._states.get(key)
                if state is None or state[0].shape[1] != x.shape[0]:
                    shape = (self.rnn.num_layers, x.shape[0],
                             self.rnn.hidden_size)
                    state = (torch.zeros(shape), torch.zeros(shape))
                out, self._states[key] = self.rnn(out[None], state)
                out = out[0]
                if self.layer_norm is not None:
                    out = torch.nn.functional.layer_norm(
                        out, out.shape[-1:], *self.layer_norm)
                if self.concat_output:
                    out = torch.cat([out, x], dim=1)
                if self.rnn_first:
                    out = self._mlp(out)
            mu = out @ self.mu_w.T + self.mu_b
            return torch.clamp(mu, -1, 1).numpy()

    def reset(self, rows=None, key=None):
        """Forget the past of the rows where `rows` is True (all rows when
        None): their episode ended. Nothing to do without memory."""
        import torch

        state = self._states.get(key)
        if state is None:
            return
        if rows is None or len(rows) != state[0].shape[1]:
            del self._states[key]
            return
        rows = torch.as_tensor(np.asarray(rows, dtype=bool))
        for part in state:
            part[:, rows] = 0


class OpponentLeague:
    """Assigns one opponent type per match and computes away-team actions."""

    DEFAULT_TYPES = (
        "zero", "random_weak", "random", "chaser_weak",
        "chaser", "keeper", "league_latest", "league_old",
    )

    LEAGUE_TYPES = ("league_latest", "league_old")

    SCRIPTED_TYPES = ("chaser", "chaser_weak", "keeper")

    # what loads a snapshot; a subclass may keep the weights elsewhere (the GPU
    # league keeps them on the env's device)
    policy_class = FrozenPolicy

    def __init__(self, num_matches, types=None, ckpt_dir=None,
                 refresh_every=500, rng=None, act_dim=3, obs_dim=None):
        self.types = list(types or self.DEFAULT_TYPES)
        self.act_dim = act_dim
        # the env's flat observation width; a snapshot trained on another
        # width (another team_size) is rejected in _load. None skips the check.
        self.obs_dim = obs_dim
        scripted = [t for t in self.types if t in self.SCRIPTED_TYPES]
        assert not (scripted and act_dim != 3), (
            f"scripted opponents {scripted} encode the 3-DoF boxhead action "
            f"[roll, steer, kick]; this walker takes {act_dim} actions. Use "
            f"DmcSoccerBoxhead-v1 or drop them from league_types.")
        self.assign = np.arange(num_matches) % len(self.types)
        self.ckpt_dir = ckpt_dir
        self.refresh_every = refresh_every
        self.rng = rng or np.random.RandomState(0)
        self._step = 0
        # load failures already reported, keyed (path, exception type); a
        # path's keys clear when it loads, so a failure that returns after a
        # transient one is reported again instead of silenced for the run
        self._warned = set()
        self._warned_missing_dir = False
        self._latest = None  # FrozenPolicy
        self._old = None
        plays_snapshots = any(t in self.LEAGUE_TYPES for t in self.types)
        if not ckpt_dir and plays_snapshots:
            print('WARNING: league_latest/league_old configured without '
                  'league_ckpt_dir; they play weak-random for the whole run. '
                  'Set league_ckpt_dir to <train_dir>/<full_experiment_name>/nn')
        if ckpt_dir and plays_snapshots and os.path.isdir(ckpt_dir):
            found = sorted(glob.glob(os.path.join(ckpt_dir, "*.pth")),
                           key=os.path.getmtime)
            if found:
                # expected on a resume; on a fresh run these are another
                # run's snapshots and the league plays them from step one
                print(f'WARNING: league_ckpt_dir {ckpt_dir} already holds '
                      f'{len(found)} checkpoint(s), newest '
                      f'{os.path.basename(found[-1])}; league_latest/'
                      f'league_old load them from the first step. Expected '
                      f'when resuming this run; a fresh run needs its own '
                      f'full_experiment_name and league_ckpt_dir.')

    def _load(self, path):
        """FrozenPolicy for `path`, or None when the load fails (mid-write
        checkpoint, key mismatch, another observation width), reported once
        per (path, exception type)."""
        try:
            net = self.policy_class(path)
            width = net.mean.shape[0]
            if self.obs_dim is not None and width != self.obs_dim:
                raise ValueError(
                    f"it reads {width}-wide observations, this env's are "
                    f"{self.obs_dim} wide (a run with another team_size?)")
        except Exception as e:
            # keep the previous nets but say so: a persistent load failure
            # silently degrades the league to weak-random opponents, which
            # invalidates a self-play run while looking like healthy training
            key = (path, type(e))
            if key not in self._warned:
                print(f'WARNING: opponent league checkpoint {path} failed to '
                      f'load ({type(e).__name__}: {e}); keeping previous '
                      f'opponents. Reported once per checkpoint and error.')
                self._warned.add(key)
            return None
        self._warned = {k for k in self._warned if k[0] != path}
        return net

    @staticmethod
    def _stale(net, path):
        # <name>.pth (the best checkpoint) is overwritten in place, so a path
        # match alone would keep its first-loaded weights for the whole run
        return (net is None
                or (net.path, net.mtime) != (path, os.path.getmtime(path)))

    def _refresh_league(self):
        if not self.ckpt_dir:
            return
        if not os.path.isdir(self.ckpt_dir):
            # a train_dir override or experiment rename: the glob below stays
            # empty for the whole run and league_* silently play weak-random
            if not self._warned_missing_dir:
                print(f'WARNING: league_ckpt_dir {self.ckpt_dir} does not '
                      f'exist; league_latest/league_old play weak-random until '
                      f'it does. Expected <train_dir>/<full_experiment_name>/nn '
                      f'of this run.')
                self._warned_missing_dir = True
            return
        paths = sorted(glob.glob(os.path.join(self.ckpt_dir, "*.pth")),
                       key=os.path.getmtime)
        if not paths:
            return  # present but empty before the first save: the warmup
        if self._stale(self._latest, paths[-1]):
            self._latest = self._load(paths[-1]) or self._latest
        if len(paths) > 1:
            pick = paths[self.rng.randint(0, len(paths) - 1)]
            if self._stale(self._old, pick):
                self._old = self._load(pick) or self._old

    def episode_ended(self, done):
        """`done`: (M,) bool, the matches whose episode has ended. Snapshots
        with memory forget those matches' past. Call it once the terminal
        observation has been acted on, before the new episode's first one."""
        done = np.asarray(done, dtype=bool)
        if not done.any():
            return
        for ti, tname in enumerate(self.types):
            if tname not in self.LEAGUE_TYPES:
                continue
            net = self._latest if tname == "league_latest" else self._old
            net = net or self._latest
            state = None if net is None else net._states.get(ti)
            if state is None:
                continue
            ended = done[self.assign == ti]
            # the group's rows are match-major: every player of an ended match
            net.reset(np.repeat(ended, state[0].shape[1] // len(ended)), key=ti)

    def snapshot_matches(self):
        """(M,) bool: the matches whose away team is a snapshot held in memory.
        league_latest / league_old without one play the weak-random warmup,
        which is no snapshot."""
        mask = np.zeros(len(self.assign), dtype=bool)
        for ti, tname in enumerate(self.types):
            if tname not in self.LEAGUE_TYPES:
                continue
            net = self._latest if tname == "league_latest" else self._old
            if (net or self._latest) is not None:
                mask |= self.assign == ti
        return mask

    def actions(self, obs_away_dict, flat_obs_away):
        """obs_away_dict: per-key arrays sliced to away players (M, P_away, ...)
        flat_obs_away: policy-format obs for away players (M, P_away, obs_dim).
        Returns (M, P_away, act_dim) actions."""
        self._step += 1
        # refresh on the first call and every refresh_every calls after it
        # (`_step % refresh_every == 1` never fires for league_refresh: 1)
        if (self._step - 1) % self.refresh_every == 0:
            self._refresh_league()

        m, pa = flat_obs_away.shape[:2]
        ad = self.act_dim
        acts = np.zeros((m, pa, ad))
        for ti, tname in enumerate(self.types):
            sel = self.assign == ti
            if not sel.any():
                continue
            sub = {k: v[sel] for k, v in obs_away_dict.items()}
            if tname == "zero":
                a = np.zeros((sel.sum(), pa, ad))
            elif tname == "random":
                a = self.rng.uniform(-1, 1, (sel.sum(), pa, ad))
            elif tname == "random_weak":
                a = self.rng.uniform(-0.3, 0.3, (sel.sum(), pa, ad))
            elif tname == "chaser":
                a = chaser(sub)
            elif tname == "chaser_weak":
                a = chaser(sub, strength=0.5)
            elif tname == "keeper":
                a = keeper(sub)
            elif tname in ("league_latest", "league_old"):
                net = self._latest if tname == "league_latest" else self._old
                net = net or self._latest
                if net is None:  # no checkpoint yet: weak random warmup
                    a = self.rng.uniform(-0.3, 0.3, (sel.sum(), pa, ad))
                else:
                    fo = flat_obs_away[sel].reshape(-1, flat_obs_away.shape[-1])
                    # key: this group's rows, so that a snapshot played by two
                    # groups keeps a separate memory for each
                    a = net.act(fo, key=ti).reshape(sel.sum(), pa, ad)
            else:
                raise ValueError(f"unknown opponent type {tname}")
            acts[sel] = a
        return acts
