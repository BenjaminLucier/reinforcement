---
cover: [src]
---
# reinforcement

Reinforcement learning for Rust.

- [Learning](learning.md): environments, the tabular methods and the policy they return
- [Step-wise learning](step-wise.md): the learners driven a step at a time by the caller
- [n-step SARSA](n-step-sarsa.md): learning from the next n rewards, between SARSA and Monte Carlo
- [Dyna-Q](dyna-q.md): Q-learning plus steps remembered and replayed, a model learned by acting
- [Eligibility traces](eligibility-traces.md): SARSA(λ) and Q(λ), each update shared with the
  actions taken before it
- [Double Q-learning](double-q-learning.md): two tables, each learning from the other's value of
  its own best, against the overvaluing of noisy rewards
- [Monte Carlo](monte-carlo.md): learning from whole episodes, once each is over
- [Planning](planning.md): working out the best way to act from known rules
- [Evaluating](evaluating.md): how well a policy does
- [Saving](saving.md): a learned table read out and built again, and saved with serde
- [Recorder](recorder.md): each episode played, and a learning curve from them
- [Bandits](bandits.md): which arm to pull, asked and told one pull at a time
- [Tic-tac-toe](tic-tac-toe.md): the game to try things on
- [Cliff walking](cliff-walking.md): the shortest way against the safe way
- [Windy gridworld](windy-gridworld.md): a goal reached by overshooting it
- [Random walk](random-walk.md): nothing to decide, and values known exactly
- [Frozen lake](frozen-lake.md): a crossing where a step can slip sideways
- [Taxi](taxi.md): a passenger to pick up and set down, in 500 states
- [Blackjack](blackjack.md): a hand of cards against a dealer
