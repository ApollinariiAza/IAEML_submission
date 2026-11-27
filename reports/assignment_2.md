# Assignment 2 — PPO and Reward Shaping for Autonomous Navigation

Apollinariia Azarskova

## Experimental setup and RL model
The agent uses the Robotaxi environment from Assignment 1, map 1, 32 rays, 60 Hz and a 1000-step episode limit. PPO uses a shared MLP with two 128-unit tanh hidden layers, two Gaussian action means and one value output. The latent Gaussian has fixed standard deviation 0.6; actions are squashed with tanh. The likelihood ratio is computed in latent space, where the transformation Jacobian cancels. Generalized advantage estimation uses gamma 0.995 and lambda 0.95. The clipped surrogate uses epsilon 0.2; the value loss is weighted by 0.5. Adam uses learning rate 0.0003 and global gradient clipping at 0.5. Each update collects 128 steps from 32 environments and performs four epochs with minibatches of 512. Time limits are treated as terminal.

## Reward comparison
The initial 122,880-step smoke run did not reach the goal. The final comparison uses 150 updates (614,400 environment steps) per model and seed 123. The guided variant replaces the baseline Euclidean progress term with four times the dot product of displacement and the normalized local navigation direction. Other reward terms are retained. Both the direction and coefficient change, so the experiment does not isolate their individual effects.

## Computational optimization
JAX jit compiles rollout collection, advantage estimation and gradient updates. vmap batches environment transitions; lax.scan performs sequential rollout collection and reverse GAE on device. The Python loop orchestrates minibatches. No measured speedup against an unoptimized implementation is claimed.

## Results
| Metric | Baseline | Path-guided |
|---|---:|---:|
| Training steps | 614400 | 614400 |
| Completed episodes, final 30 updates | 128 | 285 |
| Successes | 0 | 268 |
| Collisions | 0 | 17 |
| Timeouts | 128 | 0 |
| Training success rate | 0% | 94.04% |
| Deterministic evaluation steps | 1000 | 441 |
| Mean evaluation speed | 0.00000128 | 2.62242 |
| Evaluation success | No | Yes |

![Rolling training success rate](../results/success_rate.png)

The baseline remains almost stationary in deterministic evaluation, whereas the guided policy reaches the goal without a collision. The 94.04% figure describes stochastic training episodes, not independent evaluation. Only one map and one training seed were used; generalization and statistical robustness remain untested. The reward comparison changes both direction and scale of progress feedback.

## Technical difficulties and reproduction
The initial policy exhibited near-stationary behavior. Longer baseline training did not resolve this in the final run. Reward shaping was therefore evaluated as an alternative. Archive renaming in Colab and a Pandas column/method naming conflict also required fixes in the experimental workflow.

Run the notebooks in the order documented in the README. Final checkpoints are in `checkpoints/`, CSV metrics and trajectory arrays in `results/`, and evaluation videos in `videos/`. The final comparison notebook loads the guided checkpoint and retrains the baseline.

## Personal reflection
I was already familiar with the importance of reward functions from the Reinforcement Learning course, but it was interesting to see their influence in practice. The first model barely moved and failed to reach the goal. After changing the reward function, the agent performed much better. If I had more time, I would like to test the trained agent on different maps and experiment with other reward functions. It would also be interesting to see how the agent performs with different training parameters and whether it can successfully navigate more complex environments.

## Reference
Schulman et al., Proximal Policy Optimization Algorithms (2017), https://arxiv.org/abs/1707.06347.
