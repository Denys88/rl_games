"""Exploration noise that an agent keeps for several steps."""

import math

import torch


def hold_noise(agent, steps):
    """The agent explores with random numbers it keeps for `steps` steps: an action is mean + std * noise as ever, but an
    actor's noise is drawn anew only every `steps` steps, each actor at its own time. So a player tries "a bit further
    forward" for seconds, long enough to pay or cost a goal; noise drawn at every step takes itself back before anything
    comes of it. The policy does not see the noise. An action comes with its own probability, as if the noise were new.
    That is wrong as far as the observation gives the noise away (a robot leans where its noise pushed it): the policy
    is then pushed along its noise whatever the reward says. `lasting_noise` does not have this fault."""
    steps, sample, state = int(steps), agent.get_action_values, {}
    if steps < 1:
        raise ValueError(f'noise_hold is a number of steps, 1 or more; got {steps}')

    def held(obs, *args, **kwargs):
        out = sample(obs, *args, **kwargs)
        mus, sigmas = out['mus'], out['sigmas']
        new = torch.randn_like(mus)
        if not state:
            state.update(noise=new, left=torch.randint(steps, (len(mus),), device=mus.device))
        else:
            again = state['left'] == 0
            state['noise'] = torch.where(again[:, None], new, state['noise'])
            state['left'] = torch.where(again, steps - 1, state['left'] - 1)
        noise = state['noise']
        neglogp = (0.5 * noise ** 2 + sigmas.log() + 0.5 * math.log(2.0 * math.pi)).sum(dim=-1)
        return {**out, 'actions': mus + sigmas * noise, 'neglogpacs': neglogp}

    agent.get_action_values = held
    return agent


def lasting_noise(agent, keep):
    """The agent explores with noise that fades slowly: every step keeps the share `keep` of the noise before it and adds
    its own, std * new. Only what the step adds belongs to the policy's action and its probability; the rest is added on
    the way to the env, like a wind the policy did not make. So the noise lasts about 1 / (1 - keep) steps, its std in play
    is std / sqrt(1 - keep^2), and PPO's gradient is without a push where the reward says nothing."""
    keep, sample, step, state = float(keep), agent.get_action_values, agent.env_step, {}
    if not 0.0 <= keep < 1.0:
        raise ValueError(f'noise_keep is a share, 0 or more and below 1; got {keep}')

    def sampled(obs, *args, **kwargs):
        out = sample(obs, *args, **kwargs)
        state['new'] = out['actions'] - out['mus']
        return out

    def played(actions):
        wind = keep * state['noise'] if 'noise' in state else torch.zeros_like(actions)
        state['noise'] = wind + state['new']
        return step(actions + wind)

    agent.get_action_values, agent.env_step = sampled, played
    return agent
