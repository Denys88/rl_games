# G1 controller with ASE instead of AMP — implementation plan

> Executed natively (superpowers:executing-plans), test first. Ledger: `.superpowers/sdd/2026-12-13-g1-ase-controller/progress.md`.

**Goal:** Denys's next test (13 Dec 2026): train the G1's controller with ASE (adversarial skill embeddings) and compare it with the AMP controller. A low-level policy conditioned on a latent skill vector `z` is trained with the style reward and a skill reward and no game; then a high-level policy that outputs `z` is trained on the drills and on 2v2 with the low-level frozen.

**Reference:** MimicKit `mimickit/learning/ase_agent.py`, `ase_model.py`, `data/agents/ase_humanoid_agent.yaml` (checkout `/mnt/d/ubuntu/git/mimickit_ref/MimicKit`). No written spec: Denys's message and my answer to it in the session are the brief; rulings made without one are provisional.

**Architecture:** the latent lives in the environment, not in the agent as in MimicKit: the env appends `z` to every player's observation (and critic state), draws a new one after a random time and at a new match, and reports in `infos['latents']` the `z` each action was chosen under. So the network sizes, rl_games' player and the G1 tools (video, measures) work unchanged. The agent `ase_continuous` (a subclass of `AMPAgent`) adds an encoder `q(z | motion window)` with its own optimiser, the skill reward `max(0, z · enc(window))`, and MimicKit's diversity loss on the actor.

## Global constraints

- Nothing is committed or pushed. Tests first, seen failing. Fallen players are never put back.
- MimicKit's numbers unless a task says otherwise: latent 64 on the unit sphere, a new latent every 0 to 5 s, encoder `[1024, 1024]`, Adam 5e-5, 2 encoder epochs, `enc_reward_weight` 0.5, `disc_reward_weight` 0.5, `diversity_weight` 0.01, `diversity_tar` 1.0.
- The GPU is shared with the running 2v2 run: tests and smoke runs only; a training run starts on Denys's word.

## Review focus

- A recurrent policy with ASE (not supported: must be refused, not silently wrong).
- The observation normaliser must not count the diversity loss's second forward pass.
- A continued run must restore the encoder and its optimiser.
- An env that reports latents of the wrong shape or none at all.
- The latent of the step that ends a match belongs to the old match's window.

## Task 1: the agent `ase_continuous`

**Files:** create `rl_games/algos_torch/ase.py`, `rl_games/algos_torch/ase_continuous.py`, `tests/test_ase_agent.py`; modify `rl_games/algos_torch/a2c_continuous.py` (hook `extra_losses`), `rl_games/torch_runner.py` (register), `docs/AMP.md`.

**Produces:** `ase.Encoder(disc_obs_dim, units, latent_dim)`, `ase.skill_reward(latents, predicted)`, `ase.diversity_loss(mu, new_mu, latents, new_latents, target)`, `ase.sample_latents(n, dim, device)`; `ASEAgent` with `mb_latents`, `skill_reward(disc_obs, latents)`, `ase_stats`; settings `config['ase']` (`ASE_DEFAULTS`); checkpoint key `ase`.

**Consumes from the env:** `env_info['latent_dim']` (the last numbers of `obs`), `infos['latents']` `[rows, latent_dim]`.

Tests: the rollout keeps the latent of each step; skill reward formula; reward blend against a manual GAE; the encoder learns to read a latent that the window shows; diversity loss on a hand case, present in the update, absent at weight 0, and the normaliser's count unchanged by it; checkpoint round trip; refusals (unknown setting, no `latent_dim`, no or misshapen `infos['latents']`, recurrent net).

## Task 2: the latent and a game-less observation in the G1 env

**Files:** modify `rl_games/envs/mjlab_soccer_vecenv.py`, `tests/test_mjlab_soccer_vecenv.py`, `docs/MJLAB_G1_SOCCER.md`.

**Produces:** settings `latent: {dim, seconds: [min, max]}` (obs and states get `dim` more numbers, `env_info['latent_dim']`, `infos['latents']`) and `game_obs: False` (the observation is the robot's own sensors only, 465 numbers, for a low-level policy that knows no game).

## Task 3: config and a two-epoch run

**Files:** create `rl_games/configs/mjlab/g1_skills_ase.yaml`; test in `tests/test_mjlab_soccer_vecenv.py` (as `test_config_builds_and_trains_two_epochs`).

## Task 4: the game stage on the skills (revised 14 Dec)

Denys, 14 Dec: "for ASE later you don't need freeze all the weights". So not ASE's own second stage (a policy
whose action is `z` over a frozen low level inside the env) but one network trained whole: a head names `z`
from the whole observation, the skills' actor makes the joints' targets, PPO on the joints' targets.

**Files:** create `rl_games/algos_torch/skills_network.py`, `tests/test_skills_network.py`,
`rl_games/configs/mjlab/g1_soccer_2v2_ase.yaml`; modify `rl_games/algos_torch/model_builder.py` (register
`skills_actor`), `rl_games/algos_torch/amp_continuous.py` (`controller_hold_epochs`),
`rl_games/envs/mjlab_soccer/league.py` (`FrozenActor` plays a `skills_actor` checkpoint), tests of each,
`docs/AMP.md`, `docs/MJLAB_G1_SOCCER.md`.

**Produces:** `SkillsBuilder.Network` with `skill(obs)`, `act_under(obs, z)`, buffers `low_mean`, `low_var`,
modules `high_norm`, `high_mlp`, `high_out`; setting `amp.controller_hold_epochs`.

Filming the skills needs no code: the skills config draws a new latent every 0 to 5 s, so a film of one robot
shows one skill after another.
