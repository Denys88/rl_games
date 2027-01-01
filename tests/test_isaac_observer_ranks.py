"""IsaacAlgoObserver in a multi-GPU PPO run: only rank 0 logs, so only rank 0 stores the episode
infos of the env. CPU only."""

import datetime
import os
import types

import pytest
import torch

from rl_games.common.algo_observer import IsaacAlgoObserver
from tests.test_critical_fixes import make_cartpole_runner
from tests.test_pbt import free_port, leave_rank
from tests.test_pbt_learner_api import _CpuConfig

EPOCHS, HORIZON = 3, 8


class Writer:
    def __init__(self):
        self.scalars = []

    def add_scalar(self, name, value, step):
        self.scalars.append((name, float(value), step))


def make_observer(writer):
    observer = IsaacAlgoObserver()
    observer.after_init(types.SimpleNamespace(games_to_track=10, ppo_device="cpu", writer=writer))
    return observer


def test_a_rank_without_a_writer_stores_no_episode_infos():
    observer = make_observer(writer=None)
    for step in range(5):
        observer.process_infos({"episode": {"reward": torch.tensor(float(step))}}, None)
    assert observer.ep_infos == []


def test_the_logging_rank_writes_the_epoch_mean_and_starts_over():
    writer = Writer()
    observer = make_observer(writer)
    for epoch, rewards in ((1, (1.0, 2.0, 6.0)), (2, (5.0, 7.0))):
        for reward in rewards:
            observer.process_infos({"episode": {"reward": torch.tensor(reward)}}, None)
        observer.after_print_stats(frame=0, epoch_num=epoch, total_time=0.0)
        assert observer.ep_infos == []
    assert writer.scalars == [("Episode/reward", 3.0, 1), ("Episode/reward", 6.0, 2)]


class EpisodeInfos(IsaacAlgoObserver):
    """Reports an episode log at every step, as an Isaac Lab env does."""
    steps = 0

    def process_infos(self, infos, done_indices):
        self.steps += 1
        super().process_infos({"episode": {"reward": torch.tensor(1.0)}}, done_indices)


def _train_rank(rank, world_size, port, workdir):
    """One rank of a 2-rank CartPole run (gloo, DDP on CPU). Results: <workdir>/rank<r>.pt."""
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world_size))
    import torch.distributed as dist
    dist.init_process_group("gloo", rank=rank, world_size=world_size, init_method=f"tcp://127.0.0.1:{port}",
                            timeout=datetime.timedelta(seconds=60))
    dist.init_process_group = lambda *args, **kwargs: None   # the learner asks for NCCL: the group is up
    torch.cuda.set_device = lambda *args: None                # the learner pins the rank's GPU
    observer = EpisodeInfos()
    runner = make_cartpole_runner(multi_gpu=True, train_dir=workdir, full_experiment_name=f"run_{rank}",
                                  max_epochs=EPOCHS, horizon_length=HORIZON)
    runner.params["config"] = _CpuConfig(runner.params["config"])
    runner.params["config"]["features"]["observer"] = observer
    agent = runner.algo_factory.create(runner.algo_name, base_name="ddp", params=runner.params)
    agent.train()
    torch.save({"steps": observer.steps, "stored": len(observer.ep_infos)}, os.path.join(workdir, f"rank{rank}.pt"))
    dist.destroy_process_group()
    leave_rank()


def test_no_rank_of_a_two_rank_run_accumulates_episode_infos(tmp_path):
    import torch.multiprocessing as mp
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "")
        mp.spawn(_train_rank, args=(2, free_port(), str(tmp_path)), nprocs=2, join=True)
    ranks = [torch.load(tmp_path / f"rank{rank}.pt") for rank in (0, 1)]
    assert ranks == [{"steps": EPOCHS * HORIZON, "stored": 0}] * 2
