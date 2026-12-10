"""The learner interface PBT calls (`rl_games.interfaces.base_algorithm.BaseAlgorithm`):
`check_pbt_support()` and `load_state_in_process()`, whose defaults raise and name the algorithm,
and the attributes PBT sets or reads on a learner. PPO implements it; SAC inherits the defaults."""

import pytest

from rl_games.algos_torch.sac_agent import SACAgent
from rl_games.common.a2c_common import A2CBase
from rl_games.interfaces.base_algorithm import BaseAlgorithm


class ToyAgent(BaseAlgorithm):
    """A learner that implements nothing of the PBT interface."""

    device = "cpu"

    def clear_stats(self):
        pass

    def train(self):
        pass

    def train_epoch(self):
        pass

    def get_full_state_weights(self):
        return {}

    def set_full_state_weights(self, weights, set_epoch=True):
        pass

    def get_weights(self):
        return {}

    def set_weights(self, weights):
        pass

    def get_param(self, param_name):
        pass

    def set_param(self, param_name, param_value):
        pass


def test_the_defaults_raise_and_name_the_algorithm():
    agent = ToyAgent("toy", {})
    with pytest.raises(NotImplementedError, match=r"ToyAgent.*a2c_continuous"):
        agent.check_pbt_support()
    with pytest.raises(NotImplementedError, match="ToyAgent"):
        agent.load_state_in_process({})


def test_the_base_class_declares_what_pbt_sets_and_reads():
    assert BaseAlgorithm.SET_PARAMS == ()
    assert BaseAlgorithm.pbt_state is None and BaseAlgorithm.pbt_history is None


def test_ppo_implements_the_interface_and_sac_inherits_the_defaults():
    for name in ("check_pbt_support", "load_state_in_process"):
        assert getattr(A2CBase, name) is not getattr(BaseAlgorithm, name), name
        assert getattr(SACAgent, name) is getattr(BaseAlgorithm, name), name
    assert "learning_rate" in A2CBase.SET_PARAMS
    assert SACAgent.SET_PARAMS == ()


def test_the_observer_rejects_a_learner_without_pbt_support_by_name(tmp_path):
    """Not only SAC: any learner on BaseAlgorithm that does not implement the interface."""
    from tests.test_pbt_config import observer

    with pytest.raises(NotImplementedError, match="ToyAgent"):
        observer(tmp_path).after_init(ToyAgent("toy", {}))
