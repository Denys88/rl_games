from rl_games.algos_torch import torch_ext
import torch
import numpy as np


class AlgoObserver:
    def __init__(self):
        pass

    def before_init(self, base_name, config, experiment_name):
        pass

    def after_init(self, algo):
        pass

    def process_infos(self, infos, done_indices):
        pass

    def before_steps(self):
        """PPO agents: at the start of every training epoch (epoch_num counts it already), before the
        rollout; on every rank."""
        pass

    def after_steps(self):
        pass

    def after_clear_stats(self):
        pass

    def after_print_stats(self, frame, epoch_num, total_time):
        pass

    def after_train(self, reason):
        """PPO agents: train() is about to return, on every rank. `reason` (the same on every rank) is
        the first condition that held, in the order checked: 'score_to_win', 'max_epochs', 'max_frames',
        'stop_fn'. Not called when training raises."""
        pass


def call_new_hook(observer, name, *args):
    """Call a hook that 2.0 added. An observer written for 1.6 without this base class does not have it."""
    hook = getattr(observer, name, None)
    if hook is not None:
        hook(*args)


class DefaultAlgoObserver(AlgoObserver):
    def __init__(self):
        pass

    def after_init(self, algo):
        self.algo = algo
        self.game_scores = torch_ext.AverageMeter(1, self.algo.games_to_track).to(self.algo.ppo_device)  
        self.writer = self.algo.writer

    def process_infos(self, infos, done_indices):
        if not infos:
            return

        done_indices = done_indices.cpu().numpy()

        if not isinstance(infos, dict) and len(infos) > 0 and isinstance(infos[0], dict):
            for ind in done_indices:
                ind = ind.item()
                if len(infos) <= ind//self.algo.num_agents:
                    continue
                info = infos[ind//self.algo.num_agents]
                game_res = None
                if 'battle_won' in info:
                    game_res = info['battle_won']
                if 'scores' in info:
                    game_res = info['scores']

                if game_res is not None:
                    self.game_scores.update(torch.from_numpy(np.asarray([game_res])).to(self.algo.ppo_device))

        elif isinstance(infos, dict):
            if 'lives' in infos:
                # envpool: a game ends at game over or at the time limit, which restarts it with
                # lives left (Envpool._set_scores starts the score over at both)
                game_over = np.asarray(infos['lives']) == 0
                if 'time_outs' in infos:
                    game_over = game_over | np.asarray(infos['time_outs'], dtype=bool)
                done_indices = np.argwhere(game_over).squeeze(1)

            game_res = None
            if 'battle_won' in infos:
                game_res = infos['battle_won']
            if 'scores' in infos:
                game_res = infos['scores']
            if game_res is None or len(done_indices) == 0:
                return

            game_res = np.asarray(game_res)
            res_indices = np.asarray(done_indices, dtype=np.int64) // self.algo.num_agents
            res_indices = res_indices[res_indices < len(game_res)]
            entries = np.asarray(game_res[res_indices], dtype=np.float32)
            # Drop NaN fillers that _merge_ray_infos inserts for done workers
            # lacking a score (e.g. episodic-life atari) to keep NaN out of
            # AverageMeter's running mean.
            entries = entries[np.isfinite(entries)]
            if entries.size > 0:
                # one batched H2D copy + meter update instead of one per done env
                self.game_scores.update(torch.from_numpy(entries).to(self.algo.ppo_device))

    def after_clear_stats(self):
        self.game_scores.clear()

    def after_print_stats(self, frame, epoch_num, total_time):
        if self.game_scores.current_size > 0 and self.writer is not None:
            mean_scores = self.game_scores.get_mean()
            self.writer.add_scalar('scores/mean', mean_scores, frame)
            self.writer.add_scalar('scores/iter', mean_scores, epoch_num)
            self.writer.add_scalar('scores/time', mean_scores, total_time)


class IsaacAlgoObserver(AlgoObserver):
    """Log statistics from the environment along with the algorithm running stats."""

    def __init__(self):
        pass

    def after_init(self, algo):
        self.algo = algo
        self.mean_scores = torch_ext.AverageMeter(1, self.algo.games_to_track).to(self.algo.ppo_device)
        self.ep_infos = []
        self.direct_info = {}
        self.writer = self.algo.writer

    def process_infos(self, infos, done_indices):
        if not isinstance(infos, dict):
            classname = self.__class__.__name__
            raise ValueError(f"{classname} expected 'infos' as dict. Received: {type(infos)}")
        # store episode information (skip empty dicts: they would pin the
        # key set used by after_print_stats to nothing)
        if infos.get("episode"):
            self.ep_infos.append(infos["episode"])
        # log other variables directly
        if len(infos) > 0 and isinstance(infos, dict):  # allow direct logging from env
            self.direct_info = {}
            for k, v in infos.items():
                # only log scalars
                if isinstance(v, float) or isinstance(v, int) or (isinstance(v, torch.Tensor) and len(v.shape) == 0):
                    self.direct_info[k] = v

    def after_clear_stats(self):
        # clear stored buffers
        self.mean_scores.clear()

    def after_print_stats(self, frame, epoch_num, total_time):
        # log scalars from the episode
        if self.ep_infos:
            device = getattr(self.algo, 'device', getattr(self.algo, 'ppo_device', 'cpu'))
            # union of keys: different reset bursts can carry different subsets
            all_keys = set().union(*self.ep_infos)
            for key in sorted(all_keys):
                info_tensor = torch.tensor([], device=device)
                for ep_info in (e for e in self.ep_infos if key in e):
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    info_tensor = torch.cat((info_tensor, ep_info[key].to(device)))
                value = torch.mean(info_tensor)
                self.writer.add_scalar("Episode/" + key, value, epoch_num)
            self.ep_infos.clear()
        # log scalars from env information
        for k, v in self.direct_info.items():
            self.writer.add_scalar(f"{k}/frame", v, frame)
            self.writer.add_scalar(f"{k}/iter", v, epoch_num)
            self.writer.add_scalar(f"{k}/time", v, total_time)
        # log mean reward/score from the env
        if self.mean_scores.current_size > 0:
            mean_scores = self.mean_scores.get_mean()
            self.writer.add_scalar("scores/mean", mean_scores, frame)
            self.writer.add_scalar("scores/iter", mean_scores, epoch_num)
            self.writer.add_scalar("scores/time", mean_scores, total_time)
