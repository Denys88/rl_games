from abc import ABC
from abc import abstractmethod, abstractproperty


class BaseAlgorithm(ABC):
    # What population-based training (rl_games.common.pbt) sets and reads on a learner. An
    # algorithm that supports PBT overrides these and the two methods at the end of the class.
    # The config keys `set_param` can change on the running learner.
    SET_PARAMS = ()
    # A PBT member's identity, set by its observer; the learner's checkpoints carry it as 'pbt'.
    pbt_state = None
    # The PBT lineage of the current weights, a list the learner's checkpoints carry.
    pbt_history = None

    def __init__(self, base_name, config):
        pass

    @abstractproperty
    def device(self):
        pass

    @abstractmethod
    def clear_stats(self):
        pass

    @abstractmethod
    def train(self):
        pass

    @abstractmethod
    def train_epoch(self):
        pass

    @abstractmethod
    def get_full_state_weights(self):
        pass

    @abstractmethod
    def set_full_state_weights(self, weights, set_epoch):
        pass

    @abstractmethod
    def get_weights(self):
        pass

    @abstractmethod
    def set_weights(self, weights):
        pass

    # Get algo training parameters
    @abstractmethod
    def get_param(self, param_name):
        pass

    # Set algo training parameters
    @abstractmethod
    def set_param(self, param_name, param_value):
        pass

    # The learner interface of population-based training. The defaults raise.

    def check_pbt_support(self):
        """Called by the PBT observer when the learner is handed to it: return when this
        algorithm runs under PBT, raise NotImplementedError when it does not."""
        raise self._no_pbt("check_pbt_support")

    def load_state_in_process(self, state):
        """Load `state`, a full checkpoint (`get_full_state_weights`) of another member, into the
        running learner as a restarted process would restore it, and start over what belonged to
        the old policy: the envs, their episodes and the recurrent states. The learner keeps its
        epoch, its frame and its best reward. Called on every rank."""
        raise self._no_pbt("load_state_in_process")

    def _no_pbt(self, method):
        return NotImplementedError(
            f"{type(self).__name__} does not implement {method}(): PBT supports the PPO agents "
            f"(a2c_continuous, a2c_discrete)")


