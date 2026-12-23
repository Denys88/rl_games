import os
import copy
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
import torch.distributed as dist
from rl_games.algos_torch import optimizers, torch_ext
from rl_games.algos_torch.running_mean_std import RunningMeanStd, RunningMeanStdObs
from rl_games.common import common_losses
from rl_games.common import datasets
from rl_games.common import schedulers
from rl_games.common.a2c_common import resolve_obs_norm_init_count


class CentralValueTrain(nn.Module):

    def __init__(
        self, state_shape, value_size, ppo_device, num_agents, horizon_length, num_actors,
        num_actions, seq_length, normalize_value, network, config, writter, max_epochs,
        multi_gpu, zero_rnn_on_done, normalize_input_init_count=None,
        ddp_find_unused_parameters=False, max_frames=-1
    ):
        nn.Module.__init__(self)
        # normalize_input_init_count: the central_value_config key, else the
        # agent's RAW top-level key (passed in; never its resolved count, which
        # overweights the prior by actor_mini_epochs * num_agents /
        # cv_mini_epochs), else one central value epoch: cv mini_epochs *
        # horizon * num_actors -- stats accrue over EVERY mini-epoch (no
        # freeze), hence the mini_epochs factor
        normalize_input_init_count = resolve_obs_norm_init_count(
            config.get('normalize_input_init_count', normalize_input_init_count),
            config['mini_epochs'], horizon_length * num_actors)

        self.ppo_device = ppo_device
        self.amp_dtype = torch_ext.resolve_mixed_precision(config.get('mixed_precision', False), ppo_device)
        self.mixed_precision = self.amp_dtype is not None
        self.scaler = torch_ext.grad_scaler(self.amp_dtype)


        self.num_agents = num_agents
        self.horizon_length = horizon_length
        self.num_actors = num_actors
        self.seq_length = seq_length
        self.normalize_value = normalize_value
        self.num_actions = num_actions
        self.state_shape = state_shape
        self.value_size = value_size
        self.max_epochs = max_epochs
        self.multi_gpu = multi_gpu
        self.multi_gpu_grad_sync = config.get('multi_gpu_grad_sync', 'ddp')
        # plain attribute on purpose: nn.Module.__setattr__ would register the
        # DDP wrapper as a child and duplicate its params in state_dict()
        self.__dict__['_ddp_model'] = None
        self.config = config
        self.normalize_input = config['normalize_input']
        # central_value_config key wins over the agent's top-level value
        self.ddp_find_unused_parameters = config.get(
            'ddp_find_unused_parameters', ddp_find_unused_parameters)
        self.zero_rnn_on_done = zero_rnn_on_done

        state_config = {
            'value_size': value_size,
            'input_shape': state_shape,
            'actions_num': num_actions,
            'num_agents': num_agents,
            'num_seqs': num_actors,
            'normalize_input': self.normalize_input,
            'normalize_input_init_count': normalize_input_init_count,
            'normalize_value': self.normalize_value,
        }

        self.model = network.build(state_config)
        self.lr = float(config['learning_rate'])
        self.linear_lr = config.get('lr_schedule') == 'linear'

        # the learner's rule: on its epochs, else on its frames (see _learner_frames)
        if self.linear_lr and (max_epochs != -1 or max_frames != -1):
            use_epochs = max_epochs != -1
            self.scheduler = schedulers.LinearScheduler(self.lr,
                max_steps=max_epochs if use_epochs else max_frames,
                use_epochs=use_epochs,
                apply_to_entropy=False,
                start_entropy_coef=0)
        else:
            if self.linear_lr:
                print("Central value: max epochs and max frames are not set, so the linear learning rate "
                      "schedule can't be used; switching to the constant (identity) one.")
            self.scheduler = schedulers.IdentityScheduler()

        self.mini_epoch = config['mini_epochs']
        # Either minibatch_size_per_env or minibatch_size should be present in a config
        # if both are present, minibatch_size is used
        # otherwise minibatch_size_per_env is used to calculate minibatch_size
        if 'minibatch_size' not in self.config and 'minibatch_size_per_env' not in self.config:
            raise ValueError(
                "Configuration must include either 'minibatch_size' or 'minibatch_size_per_env'. "
                "Neither was found in the provided config."
            )

        self.minibatch_size_per_env = self.config.get('minibatch_size_per_env', 0)
        self.minibatch_size = self.config.get('minibatch_size', self.num_actors * self.minibatch_size_per_env)
        self.num_minibatches = self.horizon_length * self.num_actors // self.minibatch_size
        self.clip_value = config['clip_value']

        self.writter = writter
        self.weight_decay = optimizers.number(config.get('weight_decay', 0.0))  # PyYAML reads 1e-4 as a string
        self.model = self.model.to(self.ppo_device)  # Move explicitly to the device
        # optimizer: a registered name or {name: ..., settings} (optimizers.py), this network's own key. The
        # default adam decays every parameter; the others decay weight tensors only
        try:
            self.optimizer = optimizers.build_optimizer(config.get('optimizer'), self.model, float(self.lr),
                                                        self.weight_decay, adam_decays_all=True, eps=1e-08,
                                                        fused=True)
        except ValueError as error:  # the learner has the same keys: say whose these are
            raise ValueError(f'central_value_config: {error}') from None
        self.frame = 0
        self.epoch_num = 0
        self.running_mean_std = None
        self.grad_norm = config.get('grad_norm', 1)
        self.truncate_grads = config.get('truncate_grads', False)
        self.e_clip = config.get('e_clip', 0.2)

        self.is_rnn = self.model.is_rnn()
        self.rnn_states = None
        self.batch_size = self.horizon_length * self.num_actors

        if self.is_rnn:
            self.rnn_states = self.model.get_default_rnn_state()
            self.rnn_states = [s.to(self.ppo_device) for s in self.rnn_states]

            total_agents = self.num_actors #* self.num_agents
            num_seqs = self.horizon_length // self.seq_length
            assert ((self.horizon_length * total_agents // self.num_minibatches) % self.seq_length == 0)
            self.mb_rnn_states = [torch.zeros((num_seqs, s.size()[0], total_agents, s.size()[2]), dtype=torch.float32, device=self.ppo_device) for s in self.rnn_states]

        self.local_rank = 0
        self.global_rank = 0
        self.world_size = 1
        if self.multi_gpu:
            # local rank of the GPU in a node
            self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
            # global rank of the GPU
            self.global_rank = int(os.getenv("RANK", "0"))
            # total number of GPUs across all nodes
            self.world_size = int(os.getenv("WORLD_SIZE", "1"))

            self.device_name = 'cuda:' + str(self.local_rank)
            config['device'] = self.device_name

            if self.global_rank != 0:
                config['print_stats'] = False
                config['lr_schedule'] = None

        if self.global_rank == 0 and not optimizers.is_default(config.get('optimizer')):
            print(f'central value optimizer: {optimizers.describe(self.optimizer, self.weight_decay)}')

        self.dataset = datasets.PPODataset(self.batch_size, self.minibatch_size, True, self.is_rnn, self.ppo_device, self.seq_length)

    def _learner_frames(self, frame):
        """The learner's frame count for this net's: `frame` counts one rank's actors, the learner
        (and so its max_frames) every agent on every rank."""
        return frame * self.num_agents * self.world_size

    def restore_epoch(self, epoch):
        """Counters and `lr` as at the end of learner epoch `epoch`, for a checkpoint restore (they
        aren't saved): this net trains once per learner epoch, so its counters follow the learner's,
        and its LR is its schedule's value then, from the configured LR. The learner's restore
        applies `lr` to the optimizer."""
        self.epoch_num, self.frame = epoch, epoch * self.batch_size
        self.lr = float(self.config['learning_rate'])
        if epoch > 0:   # the value train_net set at that epoch, before its frame increment
            frames = self._learner_frames(self.frame - self.batch_size)
            self.lr, _ = self.scheduler.update(self.lr, 0, epoch, frames, 0)

    def update_lr(self, lr):
        if self.multi_gpu:
            lr_tensor = torch.tensor([lr], device=self.ppo_device)
            dist.broadcast(lr_tensor, 0)
            lr = lr_tensor.item()

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_stats_weights(self, model_stats=False):
        state = {}
        if model_stats:
            if self.normalize_input:
                state['running_mean_std'] = self.model.running_mean_std.state_dict()
            if self.normalize_value:
                state['reward_mean_std'] = self.model.value_mean_std.state_dict()
        return state

    def set_stats_weights(self, weights):
        pass

    def update_dataset(self, batch_dict):
        value_preds = batch_dict['old_values']
        returns = batch_dict['returns']
        actions = batch_dict['actions']
        dones = batch_dict['dones']
        rnn_masks = batch_dict['rnn_masks']
        if self.num_agents > 1:
            res = self.update_multiagent_tensors(value_preds, returns, actions, dones)
            batch_dict['old_values'] = res[0]
            batch_dict['returns'] = res[1]
            batch_dict['actions'] = res[2]
            batch_dict['dones'] = res[3]

        if self.is_rnn:
            states = []
            for mb_s in self.mb_rnn_states:
                t_size = mb_s.size()[0] * mb_s.size()[2]
                h_size = mb_s.size()[3]
                states.append(mb_s.permute(1, 2, 0, 3).reshape(-1, t_size, h_size))

            batch_dict['rnn_states'] = states
            # if self.num_agents > 1:
            #     rnn_masks = res[3]
            # batch_dict['rnn_masks'] = rnn_masks
        self.dataset.update_values_dict(batch_dict)

    def _preproc_obs(self, obs_batch):
        if type(obs_batch) is dict:
            obs_batch = copy.copy(obs_batch)
            for k, v in obs_batch.items():
                if v.dtype == torch.uint8:
                    obs_batch[k] = v.float() / 255.0
                else:
                    obs_batch[k] = v
        else:
            if obs_batch.dtype == torch.uint8:
                obs_batch = obs_batch.float() / 255.0
        return obs_batch

    def pre_step_rnn(self, n):
        if not self.is_rnn:
            return
        if n % self.seq_length == 0:
            for s, mb_s in zip(self.rnn_states, self.mb_rnn_states):
                mb_s[n // self.seq_length, :, :, :] = s

    def post_step_rnn(self, all_done_indices, zero_rnn_on_done=True):
        if not self.is_rnn:
            return
        if not self.zero_rnn_on_done:
            return
        all_done_indices = all_done_indices[::self.num_agents] // self.num_agents
        for s in self.rnn_states:
            s[:, all_done_indices, :] = 0

    def forward(self, input_dict):
        return self.model(input_dict)

    def get_value(self, input_dict):
        """
        Get value estimates for the given observations.
        """
        self.eval()
        obs_batch = input_dict['states']
        actions = input_dict.get('actions', None)

        obs_batch = self._preproc_obs(obs_batch)
        with torch_ext.autocast(self.amp_dtype):
            res_dict = self.forward({
                'obs': obs_batch,
                'actions': actions,
                'rnn_states': self.rnn_states,
                'is_train': False
            })
        value = res_dict['values']
        # Bootstrap reads the next observation without consuming it in the
        # rollout's recurrent stream; the next action query will consume it.
        if input_dict.get('update_rnn_states', True):
            self.rnn_states = res_dict['rnn_states']
        if self.num_agents > 1:
            value = value.repeat(1, self.num_agents)
            value = value.view(value.size()[0]*self.num_agents, -1)

        return value

    def train_critic(self, input_dict):
        self.train()
        loss = self.calc_gradients(input_dict)
        return loss.item()

    def update_multiagent_tensors(self, value_preds, returns, actions, dones):
        batch_size = self.batch_size
        ma_batch_size = self.num_actors * self.num_agents * self.horizon_length
        value_preds = value_preds.view(self.num_actors, self.num_agents, self.horizon_length, self.value_size).transpose(0, 1)
        returns = returns.view(self.num_actors, self.num_agents, self.horizon_length, self.value_size).transpose(0, 1)
        value_preds = value_preds.contiguous().view(ma_batch_size, self.value_size)[:batch_size]
        returns = returns.contiguous().view(ma_batch_size, self.value_size)[:batch_size]
        # dones are per agent row like the tensors above: same env-major -> agent-major
        # reorder, so that row e keeps the dones of env e
        dones = dones.view(self.num_actors, self.num_agents, self.horizon_length).transpose(0, 1)
        dones = dones.contiguous().view(ma_batch_size)[:batch_size]

        return value_preds, returns, actions, dones

    def setup_train_model(self):
        """Wrap the training forward in DDP; called once from the agent's
        setup_multi_gpu(). Plain-attribute assignment on purpose: nn.Module
        registration would duplicate the wrapper's params in state_dict()."""
        if self.multi_gpu and self.multi_gpu_grad_sync == 'ddp' and self._ddp_model is None:
            self.__dict__['_ddp_model'] = torch_ext.wrap_model_ddp(
                self.model, self.ppo_device,
                find_unused_parameters=self.ddp_find_unused_parameters)
            print('Using DistributedDataParallel for central value gradient sync')

    def train_model(self):
        """Model for the training forward pass (see setup_train_model)."""
        return self._ddp_model if self._ddp_model is not None else self.model

    def train_net(self):
        """
        Train the value network on multiple mini-batches.
        """
        self.train()  # Set module to training mode
        loss = 0
        for epoch_idx in range(self.mini_epoch):
            if self.config.get('freeze_critic', False):
                break
            for i in range(len(self.dataset)):
                loss += self.train_critic(self.dataset[i])

        avg_loss = loss / (self.mini_epoch * self.num_minibatches)

        self.epoch_num += 1
        self.lr, _ = self.scheduler.update(self.lr, 0, self.epoch_num, self._learner_frames(self.frame), 0)
        self.update_lr(self.lr)
        self.frame += self.batch_size
        if self.writter is not None:
            self.writter.add_scalar('losses/cval_loss', avg_loss, self.frame)
            self.writter.add_scalar('info/cval_lr', self.lr, self.frame)
        return avg_loss

    def calc_loss(self, value_preds_batch, values, returns_batch, rnn_masks_batch):
        """
        Calculate value function loss with optional clipping.
        """
        loss = common_losses.critic_loss(
            self.model,
            value_preds_batch,
            values,
            self.e_clip,
            returns_batch,
            self.clip_value
        )
        losses, _ = torch_ext.apply_masks([loss], rnn_masks_batch)
        return losses[0]

    def calc_gradients(self, batch):
        """
        Calculate gradients for the given batch of data.
        """
        obs_batch = self._preproc_obs(batch['obs'])
        value_preds_batch = batch['old_values']
        returns_batch = batch['returns']
        actions_batch = batch['actions']
        dones_batch = batch['dones']
        rnn_masks_batch = batch.get('rnn_masks')

        batch_dict = {
            'obs': obs_batch,
            'actions': actions_batch,
            'seq_length': self.seq_length,
            'dones': dones_batch
        }
        if self.is_rnn:
            batch_dict['rnn_states'] = batch['rnn_states']

        # mixed precision for the forward pass and the loss only: the optimizer steps outside it, as the learner's
        with torch_ext.autocast(self.amp_dtype):
            res_dict = self.train_model()(batch_dict)
            values = res_dict['values']
            loss = self.calc_loss(
                value_preds_batch, values, returns_batch, rnn_masks_batch
            )

        # Efficiently clear gradients
        self.optimizer.zero_grad(set_to_none=True)

        self.scaler.scale(loss).backward()

        if self.multi_gpu:
            if self.multi_gpu_grad_sync == 'flat_allreduce':
                torch_ext.flat_allreduce_grads(self.model, self.world_size)
            elif self._ddp_model is None:
                raise RuntimeError(
                    "multi-GPU gradient sync runs through DDP: route the training "
                    "forward through self.train_model(), or set "
                    "multi_gpu_grad_sync: 'flat_allreduce'")
        if self.truncate_grads:
            self.scaler.unscale_(self.optimizer)
            clip_grad_norm_(self.model.parameters(), self.grad_norm)

        self.scaler.step(self.optimizer)
        self.scaler.update()

        return loss

    def to(self, device):
        """
        Move the network to the specified device.
        """
        self.ppo_device = device
        self.model = self.model.to(device)
        if self.is_rnn:
            self.rnn_states = [s.to(device) for s in self.rnn_states]
        return self

    def train(self, mode=True):
        """
        Override the default nn.Module train method to ensure proper behavior when
        switching between training/evaluation modes.
        """
        return nn.Module.train(self, mode)
