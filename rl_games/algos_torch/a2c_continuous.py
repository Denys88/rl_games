from rl_games.common import a2c_common
from rl_games.algos_torch import sac_helper, torch_ext

from rl_games.algos_torch import central_value
from rl_games.common import common_losses
from rl_games.common import datasets

from torch import optim
import importlib
import torch


class A2CAgent(a2c_common.ContinuousA2CBase):
    """Continuous PPO Agent

    The A2CAgent class inerits from the continuous asymmetric actor-critic class and makes modifications for PPO.

    """
    def __init__(self, base_name, params):
        """Initialise the algorithm with passed params

        Args:
            base_name (:obj:`str`): Name passed on to the observer and used for checkpoints etc.
            params (:obj `dict`): Algorithm parameters

        """

        a2c_common.ContinuousA2CBase.__init__(self, base_name, params)
        obs_shape = self.obs_shape
        build_config = {
            'actions_num': self.actions_num,
            'input_shape': obs_shape,
            'num_seqs': self.num_actors * self.num_agents,
            'value_size': self.env_info.get('value_size', 1),
            'normalize_value': self.normalize_value,
            'normalize_input': self.normalize_input,
            'normalize_input_init_count': self.normalize_input_init_count,
        }

        self.model = self.network.build(build_config)
        self.model.to(self.ppo_device)
        self.states = None
        self.init_rnn_from_model(self.model)
        if self.kl_schedule_source == 'optimizer_step' and self.is_rnn:
            raise ValueError("kl_schedule_source='optimizer_step' does not support recurrent (RNN) policies")
        self.last_lr = float(self.last_lr)
        self.bound_loss_type = self.config.get('bound_loss_type', 'bound') # 'regularisation' or 'bound'
        self.optimizer = optim.Adam(self.model.parameters(),
                                    float(self.last_lr),
                                    eps=1e-08,
                                    weight_decay=self.weight_decay,
                                    fused=True)

        if self.has_central_value:
            cv_config = {
                'state_shape': self.state_shape,
                'value_size': self.value_size,
                'ppo_device': self.ppo_device,
                'num_agents': self.num_agents,
                'horizon_length': self.horizon_length,
                'num_actors': self.num_actors,
                'num_actions': self.actions_num,
                'seq_length': self.seq_length,
                'normalize_value': self.normalize_value,
                'network': self.central_value_config['network'],
                # the critic follows the policy's precision unless its own config sets one
                'config': {'mixed_precision': self.config.get('mixed_precision', False),
                           **self.central_value_config, 'multi_gpu_grad_sync': self.multi_gpu_grad_sync},
                'writter': self.writer,
                'max_epochs': self.max_epochs,
                'max_frames': self.max_frames,
                'multi_gpu': self.multi_gpu,
                'zero_rnn_on_done': self.zero_rnn_on_done,
                'ddp_find_unused_parameters': self.ddp_find_unused_parameters,
                'normalize_input_init_count': self.config.get('normalize_input_init_count'),
            }
            self.central_value_net = central_value.CentralValueTrain(**cv_config).to(self.ppo_device)

        self.use_experimental_cv = self.config.get('use_experimental_cv', True)
        self.dataset = datasets.PPODataset(self.batch_size, self.minibatch_size, self.is_discrete, self.is_rnn, self.ppo_device, self.seq_length)
        if self.normalize_value:
            self.value_mean_std = self.central_value_net.model.value_mean_std if self.has_central_value else self.model.value_mean_std

        self.has_value_loss = self.use_experimental_cv or not self.has_central_value
        self.symmetry_loss_coef, self._symmetry_maps = self._init_symmetry_loss(self.config.get('symmetry_loss'))
        if self.config.get('update_cuda_graph', False):
            self._init_cuda_graph()
        self.algo_observer.after_init(self)

    def _init_cuda_graph(self):
        """update_cuda_graph: capture the gradient step of a minibatch once in a CUDA graph and replay it."""
        compile_cfg = self.config.get('torch_compile', False)
        mode = compile_cfg.get('mode') if isinstance(compile_cfg, dict) else compile_cfg
        refused = [reason for reason, applies in (
            ('without a CUDA device', torch.device(self.ppo_device).type != 'cuda'),
            ('with multi_gpu', self.multi_gpu),
            ('with a recurrent network', self.is_rnn),
            ('with dict observations', isinstance(self.obs_shape, dict)),
            ('with mixed_precision fp16 (bf16 works)', self.scaler.is_enabled()),
            ('with schedule_entropy, which changes a captured number at every step', self._linear_entropy),
            (f'with torch_compile {mode}, which captures graphs of its own', mode in ('reduce-overhead', 'max-autotune')),
            (f'with {type(self).__name__}, which has its own calc_gradients',
             type(self).calc_gradients is not A2CAgent.calc_gradients),
        ) if applies]
        if refused:
            raise ValueError(f"update_cuda_graph does not work {', '.join(refused)}")
        self.graph_step = sac_helper.CudaGraphStep(self._captured_step, int(self.config.get('update_cuda_graph_warmup', 3)))

    def _captured_step(self, batch, branch):
        out = self._gradient_step(batch)
        out.update({f'aux/{name}': loss[0] for name, loss in self.aux_loss_dict.items()})
        return out

    def _captured_values(self, batch):
        """What a graph keeps as it was at the capture: Python numbers, the inputs, the weights it trains."""
        return (self.optimizer, self.e_clip, self.critic_coef, self.entropy_coef, self.bounds_loss_coef, self.grad_norm,
                self.symmetry_loss_coef, self.clip_value, *((k, v.shape, v.dtype, v.device) for k, v in batch.items()),
                *(v for group in self.optimizer.param_groups for k, v in group.items() if k not in ('params', 'lr')),
                *((p.requires_grad, p.data_ptr()) for p in self.model.parameters()))

    def _replayed_gradient_step(self, input_dict):
        batch = {k: v for k, v in input_dict.items() if k != 'dones' and v is not None}
        if self._captured_values(batch) != self._graph_values:   # set_param, PBT, a restore, an observer
            sac_helper.make_capturable(self.optimizer, self.ppo_device)
            self._graph_lrs = [group['lr'] for group in self.optimizer.param_groups]
            self._graph_values = self._captured_values(batch)
            self.graph_step.reset()
        for group, lr in zip(self.optimizer.param_groups, self._graph_lrs):
            if group['lr'] is not lr:   # somebody wrote a number: the graph reads the tensor
                group['lr'] = lr.fill_(float(group['lr']))
        out = self.graph_step(batch, None)
        self.aux_loss_dict = {k[len('aux/'):]: [v] for k, v in out.items() if k.startswith('aux/')}
        return out

    def update_epoch(self):
        self.epoch_num += 1
        return self.epoch_num

    def save(self, fn):
        state = self.get_full_state_weights()
        torch_ext.save_checkpoint(fn, state)

    def restore(self, fn, set_epoch=True):
        checkpoint = torch_ext.load_checkpoint(fn)
        self.set_full_state_weights(checkpoint, set_epoch=set_epoch)

    def restore_central_value_function(self, fn):
        checkpoint = torch_ext.load_checkpoint(fn)
        self.set_central_value_function_weights(checkpoint)

    def get_masked_action_values(self, obs, action_masks):
        raise NotImplementedError("Masked action values are not implemented for continuous actions")

    def calc_losses(
        self,
        actor_loss_func,
        old_action_log_probs_batch,
        action_log_probs,
        advantage,
        curr_e_clip,
        value_preds_batch,
        values,
        return_batch,
        mu,
        entropy,
        rnn_masks
    ):
        a_loss = actor_loss_func(old_action_log_probs_batch, action_log_probs, advantage, self.ppo, curr_e_clip)
        if self.has_value_loss:
            c_loss = common_losses.critic_loss(
                self.model,
                value_preds_batch,
                values,
                curr_e_clip,
                return_batch,
                self.clip_value
            )
        elif self._ddp_model is not None:
            # 0-coef term keeps the value head in the autograd graph so DDP's
            # static bucket accounting sees every parameter (exact-zero grads).
            # Only under DDP: it turns the value head's None grads into zeros,
            # which lets optimizer weight_decay act on an otherwise dead head.
            c_loss = 0.0 * values.sum() + torch.zeros(1, device=self.ppo_device)
        else:
            c_loss = torch.zeros(1, device=self.ppo_device)
        if self.bound_loss_type == 'regularisation':
            b_loss = self.reg_loss(mu)
        elif self.bound_loss_type == 'bound':
            b_loss = self.bound_loss(mu)
        else:
            b_loss = torch.zeros(1, device=self.ppo_device)

        losses, sum_mask = torch_ext.apply_masks([a_loss.unsqueeze(1), c_loss, entropy.unsqueeze(1), b_loss.unsqueeze(1)], rnn_masks)
        a_loss, c_loss, entropy, b_loss = losses[0], losses[1], losses[2], losses[3]
        bounds_coef = self.bounds_loss_coef if self.bounds_loss_coef is not None else 0.0
        loss = a_loss + 0.5 * c_loss * self.critic_coef - entropy * self.entropy_coef + b_loss * bounds_coef
        return loss, a_loss, c_loss, entropy, b_loss, sum_mask

    def _gradient_step(self, input_dict):
        """Forward, losses, backward and the optimizer step on one minibatch; returns tensors for the schedule and the
        logs. With update_cuda_graph it is captured: device work only, nothing may read a value back to the host."""
        value_preds_batch = input_dict['old_values']
        old_action_log_probs_batch = input_dict['old_logp_actions']
        advantage = input_dict['advantages']
        old_mu_batch = input_dict['mu']
        old_sigma_batch = input_dict['sigma']
        return_batch = input_dict['returns']
        actions_batch = input_dict['actions']
        obs_batch = input_dict['obs']

        curr_e_clip = self.e_clip

        batch_dict = {
            'is_train': True,
            'prev_actions': actions_batch,
            'obs': obs_batch,
        }

        # masks may exist without an RNN: next_step-autoreset garbage rows
        rnn_masks = input_dict.get('rnn_masks', None)
        if self.is_rnn:
            batch_dict['rnn_states'] = input_dict['rnn_states']
            batch_dict['return_rnn_states'] = False
            batch_dict['seq_length'] = self.seq_length

            if self.zero_rnn_on_done:
                batch_dict['dones'] = input_dict['dones']

        train_model = self.train_model()
        with torch_ext.autocast(self.amp_dtype):
            res_dict = train_model(batch_dict)
            action_log_probs = res_dict['prev_neglogp']
            values = res_dict['values']
            entropy = res_dict['entropy']
            mu = res_dict['mus']
            sigma = res_dict['sigmas']

            loss, a_loss, c_loss, entropy, b_loss, sum_mask = self.calc_losses(
                self.actor_loss_func,
                old_action_log_probs_batch,
                action_log_probs,
                advantage,
                curr_e_clip,
                value_preds_batch,
                values,
                return_batch,
                mu,
                entropy,
                rnn_masks
            )
            if self.symmetry_loss_coef > 0:
                sym_loss = self.symmetry_loss(obs_batch, mu, rnn_masks)
                loss = loss + self.symmetry_loss_coef * sym_loss

            aux_loss = self.model.get_aux_loss()
            self.aux_loss_dict = {}
            if self.symmetry_loss_coef > 0:
                self.aux_loss_dict['symmetry_loss'] = [sym_loss.detach()]
            if aux_loss is not None:
                for k, v in aux_loss.items():
                    loss += v
                    if k in self.aux_loss_dict:
                        self.aux_loss_dict[k] = v.detach()
                    else:
                        self.aux_loss_dict[k] = [v.detach()]

            if self.multi_gpu:
                self.optimizer.zero_grad(set_to_none=True)
            else:
                for param in self.model.parameters():
                    param.grad = None

        self.scaler.scale(loss).backward()
        #TODO: Refactor this ugliest code of they year
        self.trancate_gradients_and_step()

        with torch.no_grad():
            reduce_kl = rnn_masks is None
            kl_dist = torch_ext.policy_kl(mu.detach(), sigma.detach(), old_mu_batch, old_sigma_batch, reduce_kl)
            if rnn_masks is not None:
                # mean over VALID rows only: dividing by numel() understates
                # KL by the invalid fraction and biases adaptive LR upward
                kl_dist = (kl_dist * rnn_masks).sum() / rnn_masks.sum().clamp(min=1.0)

        out = {'a_loss': a_loss, 'c_loss': c_loss, 'entropy': entropy, 'b_loss': b_loss, 'kl': kl_dist,
               'mu': mu, 'sigma': sigma, 'neglogp': action_log_probs}
        # a subclass may have no bounds loss (None or 0)
        return {k: v.detach() for k, v in out.items() if torch.is_tensor(v)}

    def calc_gradients(self, input_dict):
        """Compute gradients needed to step the networks of the algorithm.

        The step itself is `_gradient_step`; what is measured after it (the KL of the step, the diagnostics) follows.

        Args:
            input_dict (:obj:`dict`): Algo inputs as a dict.

        """
        input_dict = {**input_dict, 'obs': self._preproc_obs(input_dict['obs'])}
        step = self._gradient_step if self.graph_step is None else self._replayed_gradient_step
        out = step(input_dict)
        mu, sigma, kl_dist = out['mu'], out['sigma'], out['kl']
        self.kl_schedule_value = kl_dist

        lr_mul = 1.0
        curr_e_clip = self.e_clip
        old_mu_batch, old_sigma_batch = input_dict['mu'], input_dict['sigma']
        actions_batch = input_dict['actions']
        rnn_masks = input_dict.get('rnn_masks', None)
        diag_batch = {
            'values': input_dict['old_values'],
            'returns': input_dict['returns'],
            'new_neglogp': out['neglogp'],
            'old_neglogp': input_dict['old_logp_actions'],
            'masks': rnn_masks,
            'mu': mu,
            'sigma': sigma,
            'advantages': input_dict['advantages'],
            'actions': actions_batch,
        }
        measure_step = getattr(self, 'kl_schedule_source', 'reference') == 'optimizer_step'
        log_post_step = self.use_diagnostics and self.global_rank == 0 and not self.is_rnn
        if measure_step or log_post_step:
            # post-step KL on the same minibatch (kl_step: this step's change;
            # kl_post_ref: drift from the scheduler's reference); one extra
            # no-grad forward with running statistics frozen. The scheduler
            # needs this on EVERY rank, even when diagnostics are disabled.
            stats_mods = [m for m in (getattr(self.model, 'running_mean_std', None), getattr(self.model, 'value_mean_std', None)) if m is not None]
            was_training = [m.training for m in stats_mods]
            for m in stats_mods:
                m.eval()
            # BatchNorm must retain training-mode batch statistics for a
            # matched replay, but its running buffers must advance only once
            # per optimizer update, rather than again for this measurement.
            batchnorm_buffers = [
                (buffer, buffer.detach().clone())
                for module in self.model.modules()
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                for buffer in module.buffers(recurse=False)
            ]
            # the model normalises obs in place in its input dict: rebuild it
            post_dict = {'is_train': True, 'prev_actions': actions_batch, 'obs': input_dict['obs']}
            try:
                with torch.no_grad(), torch_ext.autocast(self.amp_dtype):
                    post = self.model(post_dict)
            finally:
                with torch.no_grad():
                    for buffer, saved in batchnorm_buffers:
                        buffer.copy_(saved)
                for m, t in zip(stats_mods, was_training):
                    m.train(t)
            post_mu, post_sigma = post['mus'].float(), post['sigmas'].float()
            if measure_step:
                # Same observations and normalizer state on both sides:
                # unlike reference KL, this responds to the step just taken.
                # Direction matches policy_kl(new_policy, old_policy).
                step_kl = torch_ext.policy_kl(post_mu, post_sigma, mu.float(), sigma.float(), False)
                if rnn_masks is None:
                    self.kl_schedule_value = step_kl.mean()
                else:
                    masks = rnn_masks.reshape(-1)
                    self.kl_schedule_value = (step_kl * masks).sum() / masks.sum().clamp(min=1.0)
            if log_post_step:
                # Preserve the historical diagnostic's pre||post direction.
                diag_batch['kl_step'] = torch_ext.policy_kl(mu.float(), sigma.float(), post_mu, post_sigma, False)
                diag_batch['kl_post_ref'] = torch_ext.policy_kl(post_mu, post_sigma, old_mu_batch.float(), old_sigma_batch.float(), False)
        self.diagnostics.mini_batch(self, diag_batch, curr_e_clip, 0)

        self.train_result = (out['a_loss'], out['c_loss'], out['entropy'],
            kl_dist, self.last_lr, lr_mul,
            mu, sigma, out.get('b_loss'))

    def _init_symmetry_loss(self, cfg):
        """Opt-in mirror-consistency loss on the policy mean (rsl-rl's mirror loss).

        ``config.symmetry_loss``::

            coef: 0.5                  # loss weight
            maps: pkg.module:attr      # or an inline dict

        ``maps`` holds ``obs_perm``, ``obs_sign``, ``act_perm`` and ``act_sign``:
        the mirror of an observation is ``obs[:, obs_perm] * obs_sign`` on the raw
        (unnormalized) layout, and likewise for actions. A string names a dict or
        a zero-argument callable that returns one.
        """
        if not cfg:
            return 0.0, None
        if self.is_rnn:
            raise ValueError('symmetry_loss supports feed-forward policies only')
        if isinstance(self.obs_shape, dict):
            raise ValueError('symmetry_loss supports flat observations only')
        if self.multi_gpu and self.multi_gpu_grad_sync != 'flat_allreduce':
            # the mirrored forward goes through the unwrapped model, so DDP
            # would not sync the gradient it adds
            raise ValueError("symmetry_loss on several GPUs needs multi_gpu_grad_sync: 'flat_allreduce'")
        maps = cfg['maps']
        if isinstance(maps, str):
            module_name, attr = maps.rsplit(':', 1)
            maps = getattr(importlib.import_module(module_name), attr)
        if callable(maps):
            maps = maps()
        sizes = {'obs': self.obs_shape[0], 'act': self.actions_num}
        tensors = []
        for kind in ('obs', 'act'):
            perm = torch.as_tensor(list(maps[f'{kind}_perm']), dtype=torch.long)
            sign = torch.as_tensor(list(maps[f'{kind}_sign']), dtype=torch.float32)
            if len(perm) != sizes[kind] or len(sign) != sizes[kind]:
                raise ValueError(f'symmetry_loss {kind}_perm / {kind}_sign need {sizes[kind]} entries, '
                                 f'got {len(perm)} / {len(sign)}')
            if not torch.equal(torch.sort(perm).values, torch.arange(sizes[kind])):
                raise ValueError(f'symmetry_loss {kind}_perm is not a permutation')
            tensors += [perm.to(self.ppo_device), sign.to(self.ppo_device)]
        return float(cfg.get('coef', 0.5)), tuple(tensors)

    def symmetry_loss(self, obs, mu, masks=None):
        """MSE between the policy mean on mirrored observations and the mirrored
        (detached) policy mean on the original ones."""
        obs_perm, obs_sign, act_perm, act_sign = self._symmetry_maps
        mirrored = obs[:, obs_perm] * obs_sign
        rms = getattr(self.model, 'running_mean_std', None)
        was_training = rms is not None and rms.training
        if was_training:
            rms.eval()  # mirrored rows must not update the observation statistics
        try:
            mirrored = self.model.norm_obs(mirrored)
        finally:
            if was_training:
                rms.train()
        mu_mirrored = self.model.a2c_network({'obs': mirrored})[0].float()
        target = (mu.float()[:, act_perm] * act_sign).detach()
        per_row = ((mu_mirrored - target) ** 2).mean(dim=-1)
        if masks is None:
            return per_row.mean()
        masks = masks.reshape(-1).to(per_row.dtype)
        return (per_row * masks).sum() / masks.sum().clamp(min=1.0)

    def train_actor_critic(self, input_dict):
        self.set_train()
        self.calc_gradients(input_dict)
        return self.train_result

    def reg_loss(self, mu):
        if self.bounds_loss_coef is not None:
            reg_loss = (mu*mu).sum(axis=-1)
        else:
            reg_loss = 0
        return reg_loss

    def bound_loss(self, mu):
        if self.bounds_loss_coef is not None:
            soft_bound = 1.1
            mu_loss_high = torch.clamp_min(mu - soft_bound, 0.0)**2
            mu_loss_low = torch.clamp_max(mu + soft_bound, 0.0)**2
            b_loss = (mu_loss_low + mu_loss_high).sum(axis=-1)
        else:
            # zero TENSOR, not int: the masked-loss path calls .unsqueeze on it
            b_loss = torch.zeros(mu.shape[0], device=mu.device)
        return b_loss
