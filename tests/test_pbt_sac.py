"""PBT with SAC members: the hooks SAC calls, the PBT keys in its checkpoints, the restore where
the config's learning rates win, set_param, the in-process transfer that keeps the member's own
replay buffer, and short populations on Pendulum (2 envs, one frame per env and epoch)."""

import json
import os
import types

import pytest
import torch

from rl_games.algos_torch.sac_agent import SACAgent
from rl_games.common.algo_observer import AlgoObserver
from rl_games.common.pbt import pbt_utils
from rl_games.common.pbt.pbt import PbtAlgoObserver
from rl_games.interfaces.base_algorithm import BaseAlgorithm
from rl_games.torch_runner import Runner
from tests.test_critical_fixes import SAC_YAML, _load_params
from tests.test_pbt_records import ExecCalled, execs, restore_environ  # noqa: F401

CONFIG = "agent.params.config."
ACTORS = 2
LRS = {"actor_lr": 3e-4, "critic_lr": 5e-4, "alpha_lr": 7e-4}


def sac(train_dir, observer=None, seed=3, **config):
    """A Pendulum SAC learner on the CPU; `observer(params)` builds its observer."""
    params = _load_params(SAC_YAML)
    cfg = params["config"]
    cfg.pop("env_config", None)
    cfg.update({"device": "cpu", "device_name": "cpu", "multi_gpu": False, "env_name": "Pendulum-v1",
                "num_actors": ACTORS, "print_stats": False, "max_epochs": 4, "save_frequency": 0,
                "save_best_after": 10_000, "replay_buffer_size": 4000, "batch_size": 16, "num_warmup_frames": 4,
                "train_dir": str(train_dir), "name": "sac_pbt", "full_experiment_name": "sac_pbt",
                "env_config": {"use_async": False}}, **LRS)
    cfg.update(config)
    runner = Runner()
    runner.load({"params": params})
    if observer is not None:
        runner.params["config"]["features"]["observer"] = observer(runner.params)
    torch.manual_seed(seed)
    return runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)


def member(idx, num=2, **pbt):
    """An observer factory for member `idx`: an iteration every 100 frames (50 epochs), the
    objective the episode return (a Pendulum episode is 200 steps). The members of a population
    share the learner's train_dir, which holds the workspace."""
    section = dict({"policy_idx": idx, "num_policies": num, "interval_steps": 100,
                    "start_after": 0, "objective_fn": "rl_games.common.pbt.objectives:episode_return",
                    "mutation_rate": 1.0, "mutation": {CONFIG + "actor_lr": "mutate_float",
                                                       CONFIG + "critic_lr": "mutate_float"}}, **pbt)
    return lambda params: PbtAlgoObserver({"pbt": section, "params": params}, args_cli=types.SimpleNamespace(),
                                          launch_argv=["train.py", "--seed", "3"])


def decisions(train_dir, idx):
    path = os.path.join(str(train_dir), "pbt_workspace", f"{idx:03d}", pbt_utils.DECISIONS)
    with open(path, encoding="utf-8") as fobj:
        return [json.loads(line) for line in fobj]


def lrs(agent):
    return {"actor_lr": agent.actor_optimizer.param_groups[0]["lr"],
            "critic_lr": agent.critic_optimizer.param_groups[0]["lr"],
            "alpha_lr": agent.log_alpha_optimizer.param_groups[0]["lr"]}


# ---------------------------------------------------------------------------------------------
# the learner interface

def test_sac_implements_the_learner_interface(tmp_path):
    for name in ("check_pbt_support", "load_state_in_process"):
        assert getattr(SACAgent, name) is not getattr(BaseAlgorithm, name), name
    assert set(SACAgent.SET_PARAMS) == {"actor_lr", "critic_lr", "alpha_lr", "critic_tau"}
    agent = sac(tmp_path)
    agent.check_pbt_support()
    assert agent.pbt_state is None and agent.pbt_history == []
    assert agent.curr_frames == ACTORS, "the frames one epoch adds on a rank"


def test_what_sac_does_not_support_under_pbt_is_refused_by_name(tmp_path):
    agent = sac(tmp_path)
    agent.multi_gpu = True
    with pytest.raises(NotImplementedError, match="multi_gpu"):
        agent.check_pbt_support()
    with pytest.raises(ValueError, match="save_replay_buffer"):
        sac(tmp_path, save_replay_buffer=True).check_pbt_support()


class Hooks(AlgoObserver):
    def __init__(self):
        self.calls = []

    def before_init(self, base_name, config, experiment_name):
        self.calls.append("before_init")

    def after_init(self, algo):
        self.algo = algo
        self.calls.append("after_init")

    def before_steps(self):
        self.calls.append(("before_steps", self.algo.epoch_num, self.algo.frame))

    def after_steps(self):
        self.calls.append(("after_steps", self.algo.epoch_num, self.algo.frame))

    def after_train(self, reason):
        self.calls.append(("after_train", reason))


def test_sac_calls_every_hook_once_per_epoch(tmp_path):
    hooks = Hooks()
    agent = sac(tmp_path, observer=lambda params: hooks, max_epochs=3)
    agent.train()
    assert hooks.calls == [
        "before_init", "after_init",
        ("before_steps", 1, 0), ("after_steps", 1, 0),      # before the epoch's frames are added
        ("before_steps", 2, 2), ("after_steps", 2, 2),
        ("before_steps", 3, 4), ("after_steps", 3, 4),
        ("after_train", "max_epochs")]


def test_after_train_names_max_frames(tmp_path):
    hooks = Hooks()
    sac(tmp_path, observer=lambda params: hooks, max_epochs=-1, max_frames=4).train()
    assert hooks.calls[-1] == ("after_train", "max_frames")


# ---------------------------------------------------------------------------------------------
# checkpoints and the restore

def test_checkpoints_carry_the_pbt_keys(tmp_path):
    agent = sac(tmp_path)
    assert "pbt" not in agent.get_full_state_weights() and "pbt_history" not in agent.get_full_state_weights()
    agent.pbt_state = {"policy_idx": 1, "restart_count": 2}
    agent.pbt_history.append({"policy_idx": 1, "source_policy": 0})
    state = agent.get_full_state_weights()
    assert state["pbt"] == {"policy_idx": 1, "restart_count": 2} and len(state["pbt_history"]) == 1
    assert state["config_hparams"] == LRS
    other = sac(tmp_path / "other")
    other.set_full_state_weights(state)
    assert other.pbt_state == agent.pbt_state and other.pbt_history == agent.pbt_history
    assert other.pbt_state is not agent.pbt_state


def test_a_restore_takes_the_learning_rates_from_the_config(tmp_path, capsys):
    """The optimizer state brings the checkpoint's rates back; a mutated rate would be lost."""
    state = sac(tmp_path).get_full_state_weights()
    new = {"actor_lr": 6e-4, "critic_lr": 5e-4, "alpha_lr": 1e-3}
    agent = sac(tmp_path / "other", **new)
    capsys.readouterr()
    agent.set_full_state_weights(state)
    assert lrs(agent) == pytest.approx(new)
    out = capsys.readouterr().out
    assert "restore: the config changes the checkpoint's actor_lr 0.0003 -> 0.0006, alpha_lr 0.0007 -> 0.001" in out
    assert "critic_lr" not in out


def test_an_unchanged_config_restores_without_the_line(tmp_path, capsys):
    state = sac(tmp_path).get_full_state_weights()
    agent = sac(tmp_path / "other")
    capsys.readouterr()
    agent.set_full_state_weights(state)
    assert lrs(agent) == pytest.approx(LRS) and "restore:" not in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# set_param

def test_set_param_changes_the_running_learner_and_its_config(tmp_path):
    agent = sac(tmp_path)
    agent.set_param("actor_lr", 1e-3)
    agent.set_param("critic_tau", 0.01)
    assert agent.get_param("actor_lr") == 1e-3 and lrs(agent)["actor_lr"] == 1e-3
    assert agent.config["actor_lr"] == 1e-3 and agent.get_full_state_weights()["config_hparams"]["actor_lr"] == 1e-3
    assert agent.get_param("critic_tau") == 0.01 and agent.critic_tau == 0.01 and agent.config["critic_tau"] == 0.01
    assert lrs(agent)["critic_lr"] == LRS["critic_lr"]
    for call in (lambda: agent.set_param("gamma", 0.9), lambda: agent.get_param("batch_size")):
        with pytest.raises(NotImplementedError, match="gamma|batch_size"):
            call()


def test_set_param_under_a_cosine_schedule_moves_the_base_rate(tmp_path):
    agent = sac(tmp_path, lr_schedule="cosine", lr_warmup_steps=0, lr_decay_steps=1000, max_epochs=8)
    agent.set_param("critic_lr", 1e-3)
    agent.train()
    assert agent.critic_lr == 1e-3
    assert 0.5e-3 < lrs(agent)["critic_lr"] <= 1e-3, "the schedule runs from the new base rate"


# ---------------------------------------------------------------------------------------------
# the in-process transfer

def test_an_in_process_load_takes_the_donors_policy_and_keeps_the_members_buffer(tmp_path):
    donor = sac(tmp_path / "donor", seed=11, max_epochs=12, n_step=3)
    donor.train()
    state = donor.get_full_state_weights()
    agent = sac(tmp_path / "member", seed=5, max_epochs=20, n_step=3)
    agent.train()
    assert agent.replay_buffer.folder.pending, "steps wait in the n-step queue"
    stored, best = agent.replay_buffer.idx, agent.last_mean_rewards
    agent.last_mean_rewards = best = 123.0
    agent.current_rewards += 5.0
    agent.load_state_in_process(state)
    for name in ("actor", "critic", "critic_target"):
        ours, theirs = getattr(agent.model.sac_network, name).state_dict(), state[name]
        assert all(torch.equal(ours[key], theirs[key]) for key in theirs), name
    assert torch.equal(agent.log_alpha.detach().cpu(), state["log_alpha"])
    assert (agent.epoch_num, agent.frame, agent.last_mean_rewards) == (20, 40, best), "the member's own counters"
    assert agent.replay_buffer.idx == stored, "the member keeps its replay buffer"
    assert agent._refill_frames_left == 0, "so it is not refilled"
    assert not agent.replay_buffer.folder.pending, "the envs were reset: no window spans the reset"
    assert float(agent.current_rewards.abs().sum()) == 0.0 and not bool(agent._prev_dones.any())


def test_the_memory_efficient_replay_can_be_emptied():
    """A reset outside an episode end breaks the rows a next obs is read from: the ring starts over."""
    from rl_games.common.experience import MemoryEfficientReplayBuffer

    replay = MemoryEfficientReplayBuffer((2,), (1,), 64, "cpu", num_envs=2, n_step=3, gamma=0.5)

    def add(step, timeout=False):
        obs = torch.full((2, 2), float(step))
        replay.add(obs, torch.zeros(2, 1), torch.ones(2, 1), obs + 1, torch.zeros(2, 1, dtype=torch.bool),
                   torch.full((2, 1), timeout))

    for step in range(8):
        add(step, timeout=step == 5)
    assert replay.can_sample() and replay.folder.pending
    replay.clear()
    assert (replay.size, replay.ptr, replay.steps) == (0, 0, 0) and not replay.can_sample()
    assert not replay.folder.pending and int((replay.final_slot >= 0).sum()) == 0
    for step in range(100, 108):
        add(step)
    obs = replay.sample_batch(0, rows=torch.arange(replay.size - 3 * 2))["obs"]
    assert float(obs.min()) >= 100.0, "nothing of the old ring is read"


def test_clear_pending_drops_only_the_open_windows():
    from rl_games.common.experience import VectorizedReplayBuffer

    replay = VectorizedReplayBuffer((1,), (1,), 32, "cpu", n_step=3, gamma=0.5)
    for step in range(5):
        obs = torch.full((2, 1), float(step))
        replay.add(obs, torch.zeros(2, 1), torch.ones(2, 1), obs + 1, torch.zeros(2, 1, dtype=torch.bool))
    stored = replay.idx
    assert stored == 6 and len(replay.folder.pending) == 2
    replay.clear_pending()
    assert replay.idx == stored and not replay.folder.pending
    VectorizedReplayBuffer((1,), (1,), 32, "cpu").clear_pending()     # n_step 1: nothing waits


# ---------------------------------------------------------------------------------------------
# short populations

def test_a_self_mutation_in_process_changes_the_rates_of_the_running_learner(tmp_path):
    observer = member(0, force_outcome="self", self_mutation="in_process")
    agent = sac(tmp_path, observer=observer, max_epochs=330)
    agent.train()
    outcomes = [line["outcome"] for line in decisions(tmp_path, 0)]
    assert "in_process" in outcomes, outcomes
    assert agent.actor_lr != LRS["actor_lr"] and agent.critic_lr != LRS["critic_lr"]
    assert lrs(agent)["actor_lr"] == agent.actor_lr and lrs(agent)["critic_lr"] == agent.critic_lr
    assert agent.alpha_lr == LRS["alpha_lr"], "not mutated"
    assert agent.pbt_state["policy_idx"] == 0


def test_a_transfer_in_process_loads_the_donor_into_the_running_learner(tmp_path):
    donor = sac(tmp_path, observer=member(0), seed=11, max_epochs=330, full_experiment_name="member0")
    donor.train()
    observer = member(1, force_outcome="donor:0", transfer="in_process")
    agent = sac(tmp_path, observer=observer, seed=5, max_epochs=330, full_experiment_name="member1")
    loads = []
    load = agent.load_state_in_process
    agent.load_state_in_process = lambda state: (loads.append(agent.epoch_num), load(state))[1]
    agent.train()
    assert loads, [line["outcome"] for line in decisions(tmp_path, 1)]
    assert agent.pbt_history and agent.pbt_history[-1]["source_policy"] == 0
    assert agent.epoch_num == 330 and agent.frame == 660


def test_a_restart_writes_a_checkpoint_a_new_process_restores_and_refills(tmp_path, execs):  # noqa: F811
    observer = member(0, force_outcome="self")
    agent = sac(tmp_path, observer=observer, max_epochs=330)
    with pytest.raises(ExecCalled):
        agent.train()
    restart = os.path.join(str(tmp_path), "pbt_workspace", "000", "restart.pth")
    assert os.path.exists(restart) and len(execs) == 1
    state = torch.load(restart, map_location="cpu", weights_only=False)
    assert state["pbt"]["policy_idx"] == 0 and "replay_buffer" not in state
    new_lr = float(observer_new_value(execs[0], "actor_lr"))
    child = sac(tmp_path / "child", actor_lr=new_lr)
    child.restore(restart)
    assert child.frame == state["frame"] and child.epoch_num == state["epoch"]
    assert lrs(child)["actor_lr"] == pytest.approx(new_lr)
    assert child._refill_frames_left == 4, "a restarted member refills before its first update"


def observer_new_value(exec_call, key):
    """The value of `agent.params.config.<key>` on a restart's command line."""
    argv = exec_call[1] if isinstance(exec_call, (tuple, list)) and isinstance(exec_call[1], (list, tuple)) else exec_call
    for arg in argv:
        if isinstance(arg, str) and arg.startswith(f"{CONFIG}{key}="):
            return arg.split("=", 1)[1]
    raise AssertionError(f"{key} not on the restart command line: {argv}")
