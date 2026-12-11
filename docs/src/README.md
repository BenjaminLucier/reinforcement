# reinforcement

This crate is traditional reinforcement learning for Rust: methods that learn how to act by
trying actions and keeping count of how they turn out, with no neural networks. An agent acts in
an **environment**, gets a reward for each step, and learns a value for every state and action
it meets. What it learns is a **policy**: a rule for which action to take in each state.

It is the sibling of [predict](https://benjaminlucier.github.io/predict/), which does machine
learning on feature data, and [recommend](https://github.com/BenjaminLucier/recommend), which does
recommender systems. Deep reinforcement learning is out of scope.

It is for problems with few enough states to list, such as a board game, a grid, a queue or a
small simulation: the methods keep a table with a row for every state they meet. Four things
guide it:

- **Two types per method:** a method's settings, which learn, and what learning returns, which
  acts. Asking a policy that hasn't been learned for an action doesn't compile.
- **The same result everywhere:** the same settings and seed give the same table on every
  machine, down to the last bit, so results can be checked and repeated.
- **Errors, not panics or NaN:** anything an environment can hand back, such as a reward that
  isn't finite or a state with no actions, is an error.
- **Few dependencies:** `thiserror`, and `libm` for a logarithm that is the same on every
  machine. `serde` is an optional feature.

It is in early development, and every `0.0.x` release may break the API. This book describes
what is in the repository today:

- environments, built-in and your own, with time limits and a recorder for learning curves;
- the tabular learners: Sarsa, Q-learning, Expected Sarsa, n-step Sarsa, Sarsa($\lambda$) and
  Q($\lambda$), double Q-learning, Monte Carlo control and Dyna-Q;
- the same learners driven a step at a time, for a caller that owns the loop;
- value iteration and policy iteration, which plan from a model without acting;
- multi-armed bandits: epsilon-greedy, UCB1 and Thompson sampling;
- evaluating a policy, and saving a learned table.

The API reference is [on docs.rs](https://docs.rs/reinforcement/latest/reinforcement/). How each
feature behaves, rule by rule, is in the repository's
[spec](https://github.com/BenjaminLucier/reinforcement/tree/main/spec) folder.

## Notation

The book follows Sutton and Barto's
[*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html)
(2nd edition), where most of these methods and environments come from. Capital letters are what
happened at a step of an episode; lower case letters are any state, action or reward.

| Symbol | Meaning | In the code |
|---|---|---|
| $s$, $s'$ | a state, and the state after it | `Environment::State` |
| $a$, $a'$ | an action, and the action after it | `Environment::Action` |
| $r$ | a reward | `Step::reward` |
| $t$ | a step of an episode, counted from 0 | |
| $S_t$, $A_t$ | the state at step $t$, and the action taken there | |
| $R_{t+1}$ | the reward that action got | |
| $T$ | the step at which the episode ended | |
| $\mathcal{A}(s)$ | the actions that can be taken in $s$ | `Environment::actions` |
| $G_t$ | the return from step $t$: the rewards after it, discounted | |
| $\gamma$ | the discount, from 0 to 1 | `with_discount` |
| $\alpha$ | the learning rate, above 0 and at most 1 | `with_learning_rate` |
| $\varepsilon$ | how often to act at random while learning | `with_epsilon` |
| $\pi$ | a policy; $\pi(a \mid s)$ is how likely it is to take $a$ in $s$ | `Policy` |
| $Q(s, a)$ | the learned value of taking $a$ in $s$ | `QTable::value` |
| $q_\pi(s, a)$ | the true value of taking $a$ in $s$ and following $\pi$ after | |
| $q_{\ast}(s, a)$ | the true value of taking $a$ in $s$ and acting at the best after | |
| $V(s)$, $v_\pi(s)$, $v_{\ast}(s)$ | the same, for a state alone | |
| $\delta_t$ | the error of step $t$: what was seen less what was expected | |
| $\lambda$ | how slowly an eligibility trace fades | `with_lambda` |
| $z(s, a)$ | the eligibility trace of $a$ in $s$ | |
| $p(s', r \mid s, a)$ | how likely $a$ in $s$ is to lead to $s'$ with reward $r$ | `Model::transitions` |
