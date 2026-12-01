15 frozen policies, 3 rewards x 5 different seeds trained on 100x100 maps
The models are in models/selected/ and the reward function used is apparent from the file name
Seeds used for training: (42, 123, 456, 789, 2026)
Seeds used for validation: 10000–10019
Suggested seeds for testing: 20000–20029
Suggested map sizes for testing: 100x100, 200x200, 300x300
Suggested baselines: Nearest frontier, random frontier

Reward parameters (not needed but I'll provide them anyway):
Area: alpha=0.02
Area-distance: alpha=0.02, beta=0.03
Potential: alpha=0.02, eta=2.0, gama=0.99

Use indoor_env.env_updated.IndoorEnv for testing
