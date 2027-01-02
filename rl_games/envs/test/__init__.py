import gymnasium as gym

gym.register(
     id='TestRnnEnv-v0',
     entry_point='rl_games.envs.test.rnn_env:TestRNNEnv',
     max_episode_steps=100500,
     disable_env_checker=True,   # with a central value its observation is {'obs', 'state'}, not the declared space
)

gym.register(
     id='TestAsymmetricEnv-v0',
     entry_point='rl_games.envs.test.test_asymmetric_env:TestAsymmetricCritic',
     disable_env_checker=True,
)
