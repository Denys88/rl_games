# PPO or SAC?

rl_games trains policies with two algorithms, PPO and SAC. Both use the same environments and the same kind of config.

**Start with PPO when the simulator is fast. Take SAC when simulation steps are expensive.**

MJLab on a GPU and EnvPool on a processor are fast. There PPO usually learns in less time, although SAC often needs
fewer steps. We calculated the limit for the G1 humanoid. If the simulator makes fewer than about 100,000 steps per
second, G1 walks earlier with [FlashSAC](#flashsac), a SAC made for thousands of robots. MJLab makes about 260,000 on
our GPU.

If PPO does not get far on a walking humanoid or a robot hand, try FlashSAC next. Its authors report more reward than with
the PPO of rsl_rl, the library that MJLab uses, on all ten of their tasks of this kind
([paper](https://arxiv.org/abs/2604.04539), section 5.1).

| | PPO | SAC |
|---|---|---|
| How it learns | It learns only from the steps of its newest policy. It uses each of them 4 or 5 times and throws them away. | It keeps old steps in a replay buffer and goes on learning from them. Our configs for the MuJoCo tasks use each step 256 times, [FlashSAC](#flashsac) uses it about 4 times. |
| What that means | Needs many steps. Learning from them takes little time. | Often needs fewer steps, but much more computing for each. |
| Number of environments | 4,096 to 16,384 when the simulator runs on the GPU, 64 to 128 when it runs on the processor | 4,096 with FlashSAC, 32 with plain SAC |
| Policies with memory (LSTM, GRU), discrete actions, population-based training | yes | no |
| Configs to start from | [`mjlab/ppo_go1_velocity.yaml`](../rl_games/configs/mjlab/ppo_go1_velocity.yaml), [`mujoco/ant_envpool.yaml`](../rl_games/configs/mujoco/ant_envpool.yaml) | [`mjlab/sac_flash_go1_velocity.yaml`](../rl_games/configs/mjlab/sac_flash_go1_velocity.yaml), [`mujoco/sac_ant_tuned.yaml`](../rl_games/configs/mujoco/sac_ant_tuned.yaml) |

## Two walking robots on the GPU

Unitree Go1 (four legs) and Unitree G1 (a humanoid) learn to walk at a commanded speed in [MJLab](MJLAB.md), with 4,096
robots on one RTX PRO 6000. A robot "walks" when it covers at least 80 % of the distance that the command asks for. The
dashed line in the picture marks this.

![Share of the commanded speed during training: PPO and FlashSAC of rl_games, and rsl_rl](pictures/mjlab/walking_training.png)

*How much of the commanded speed the robots reach, over minutes (top) and over simulation steps (bottom). A thin line is
one training, the thick line with dots is their mean. Each policy was tested with 256 robots, without exploration noise.
rsl_rl trained with its PPO. The minutes are calculated from the number of steps and the speed of a training that had the
GPU to itself.*

- **Go1:** PPO is ahead by the clock and by steps.
- **G1:** FlashSAC needs a quarter fewer steps than PPO until the robot walks, but a third more time, because it also
  computes more for every step.
- **Reward on G1:** By the clock its reward is higher than PPO's for the first 4 minutes. After 7 minutes both are
  level. This does not mean that the robot walks earlier. The reward also pays for standing upright.

![Reward of an episode over minutes of training: PPO and FlashSAC of rl_games, and rsl_rl](pictures/mjlab/walking_reward.png)

*The task's own reward for the same policies, over minutes. For Go1 the axis starts at 70, because a robot that only
stands already gets about 80.*

| | Go1, PPO | Go1, FlashSAC | G1, PPO | G1, FlashSAC |
|---|---|---|---|---|
| Time until the robot walks | **1.0 minutes** | 3.7 minutes | **3.4 minutes** | 4.5 minutes |
| Steps until the robot walks | **16 million** | 32 million | 43 million | **33 million** |
| Reward after 4 minutes | **102.0** | 98.2 | 82.5 | **85.8** |
| Reward after 50 million steps | **101.6** | 100.5 | 81.2 | **94.7** |

The reward is the task's own, for an episode of 20 seconds. It counts the speed, an upright posture, smooth movements and
feet that do not slip. A robot that only stands gets about 80 on Go1 and up to 75 on G1. All numbers are means of three
trainings.

**When is a simulator slow enough for FlashSAC?** The limit of 100,000 steps per second at the top of this page follows
from the steps and the computing time of both on G1. On Go1 PPO stays ahead with every simulator, because it also needs
fewer steps.

**With many more steps FlashSAC has no lead on G1.** We compared one long training with FlashSAC and two with PPO. The
points are the reward, and the percentages are the share of the commanded speed:

| | PPO | FlashSAC |
|---|---|---|
| After 100 million steps | 95 points, 89 % | 96 points, 91 % |
| After 200 million steps | 98 points, 91 % | 97 points, 87 % |
| Time for 200 million steps | 15 minutes | 27 minutes |

## FlashSAC

Plain SAC makes one small update for every simulation step. With 4,096 robots on a GPU that would be 4,096 updates each
time the robots move once. [FlashSAC](https://arxiv.org/abs/2604.04539) (Holiday Robotics, 2026) is a SAC made for that
case. In rl_games it is the network `flash_sac` and a few config keys:

- **Few updates with large batches.** After each step of all 4,096 robots the networks get 8 updates. Each update uses
  2,048 stored steps. So every step is used 4 times on average.
- **Large networks that stay stable.** Larger networks make up for the small number of updates. The two critics together
  have about ten times as many weights as the critic of our PPO configs. Policy and critic are residual networks with
  batch normalization. After every update their weights are scaled back to length one, so they cannot grow without limit.
- **A critic that predicts a distribution.** It does not predict one number for the sum of the future rewards. It gives a
  probability to each of 101 values between -5 and 5. The rewards are scaled so that their sum fits between these two.
- **Longer exploration moves.** The exploration noise stays the same for 1 to 16 steps. A robot then tries a movement
  instead of trembling.

The two configs for Go1 and G1 use two more things, and both made a clear difference:

- **The critic sees more than the policy** (`asymmetric_critic`), for example contact forces and the speed without sensor
  noise. Only the simulator knows these. The policy does without them, as it has to on a real robot. The authors of
  FlashSAC do this too in some of their simulators.
- **Newer steps are used more often** (`replay_recent_frames`). Old steps come from a policy that could not walk yet. The
  method is [Sample Weight Decay](https://arxiv.org/abs/2604.01913), and the
  [WarpSAC paper](https://arxiv.org/abs/2608.24479) brought it to FlashSAC.

<details>
<summary>What each of the two brings, and what the WarpSAC paper found</summary>

Share of the commanded speed after 25 and after 50 million steps:

| Settings | Go1, 25M | Go1, 50M | G1, 25M | G1, 50M |
|---|---|---|---|---|
| Both, as in the configs (3 trainings) | 64 % | 89 % | 46 % | 87 % |
| Only the critic that sees more (1 training) | 40 % | 85 % | 11 % | 81 % |
| Only the newer steps more often (1 training) | 36 % | 66 % | 44 % | 68 % |

With both, Go1 walks after 32 million steps and G1 after 33 million. With the critic alone they need 40 and 44 million.
With the newer steps alone neither of them walks within 50 million steps.

We also tried two other changes, with one training for each robot:

- **Without scaling the weights back to length one,** as two variants of WarpSAC do. After 50 million steps the reward was
  about the same. On G1 it was ahead after 10 million steps. One training is too few to rule out the small gain that the
  paper reports for G1.
- **With wider action limits** (-2 to 2 and -3 to 3 instead of -1 to 1). After 25 million steps the robots still stood.

The WarpSAC paper trained the same two robots, with 1,024 robots at a time and an older version of MJLab. It also found
that the newer steps help most early in the training. This is how much reward they add after 30 and after 50 million
steps:

| | Go1, 30M | Go1, 50M | G1, 30M | G1, 50M |
|---|---|---|---|---|
| WarpSAC paper | +4.8 | +1.2 | +8.7 | +2.3 |
| rl_games | +2.5 | +1.0 | +6.5 | +3.4 |

The paper made 5 trainings for each number. We made 3 with the newer steps and 1 without.

</details>

## Train with FlashSAC

```bash
python runner.py --train --file rl_games/configs/mjlab/sac_flash_go1_velocity.yaml
```

MJLab has to be installed first, see its [setup](MJLAB.md#setup). Watch the trained robot in the
[live viewer](MJLAB.md#live-viewer-play):

```bash
python -m rl_games.envs.mjlab_play \
    --file rl_games/configs/mjlab/sac_flash_go1_velocity.yaml \
    --checkpoint $(ls -t runs/MJLab_Go1_FlashSAC_*/nn/MJLab_Go1_FlashSAC.pth | head -1)
```

For a task of your own, copy the config and look at these keys. [CONFIG_PARAMS.md](CONFIG_PARAMS.md#sac-options-under-config-and-network)
explains most of them. `num_actors` and `gamma` are in the [table of the README](../README.md#config-parameters).

| Key | What to set |
|---|---|
| `num_actors`, `num_updates_per_step`, `batch_size` | Keep each step used about 4 times: `num_updates_per_step` x `batch_size` / `num_actors`. The training prints this number when it starts. |
| `replay_buffer_size` | 10 million stored steps. A training then takes 11 GB of GPU memory on G1 and 7 GB on Go1. `replay_storage: host` keeps the steps in the computer's memory instead. |
| `asymmetric_critic` | `True` if the environment returns `states` beside `obs`. Otherwise leave it out. |
| `gamma`, `n_step` | 0.99 and 3, as the authors use for Isaac Lab. For MuJoCo Playground they use 0.97 and 1. |
| `max_frames` | The number of steps that you really want to train, because the learning rate falls over the whole training. |

**If the robot does not learn to move:**

- Look at what it does, not only at its reward. On Go1 a robot that only stands already gets 80 of the 100 points of one
  that walks.
- Keep `init_alpha` at 0.01 and `target_entropy_sigma` at 0.15. They set how much the policy explores. These are the
  values of the FlashSAC authors.
- SAC's actions stay between the limits that the environment reports. In MJLab these are -1 and 1. If your robot needs
  larger actions, change the scale in the environment.
