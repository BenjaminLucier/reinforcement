use crate::{End, Environment, Model, Step, Transition};

/// Records each episode played through an environment: its return, its length and how it
/// ended.
///
/// Learners run their own loop, so a recorder is the way to watch them learn: wrap the
/// environment, learn from the wrapper, then read the [`episodes`](Recorder::episodes) or a
/// learning curve from [`window_means`](Recorder::window_means). It records whatever plays
/// through it, so [`evaluate`](crate::evaluate) can play through it too.
///
/// Recording changes nothing about the environment. A learner given the same seed learns the
/// same table through a recorder as without one.
///
/// To record episodes cut short by a [`TimeLimit`](super::TimeLimit), put the recorder
/// outside it, `Recorder::new(TimeLimit::new(environment, limit))`. The other way round, the
/// recorder never sees the cut-off, so it records such an episode only when the next reset
/// starts another, with no end.
///
/// ```
/// use reinforcement::environments::{CliffWalking, Recorder};
/// use reinforcement::{Learn, Sarsa};
///
/// let mut cliff = Recorder::new(CliffWalking::new());
/// Sarsa::new().with_episodes(500).learn(&mut cliff)?;
/// assert_eq!(cliff.episodes().len(), 500);
///
/// // The mean return of every 100 episodes: a learning curve.
/// let curve = cliff.window_means(100);
/// assert_eq!(curve.len(), 5);
/// assert!(curve[4] > curve[0]);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Recorder<E> {
    environment: E,
    episodes: Vec<Episode>,
    /// The return of the episode being played, so far.
    total: f64,
    /// The steps of the episode being played, so far.
    length: usize,
}

/// One episode, as a [`Recorder`] saw it.
///
/// ```
/// use reinforcement::environments::{CliffWalking, Direction, Recorder, TimeLimit};
/// use reinforcement::{End, Environment};
///
/// let mut cliff = Recorder::new(TimeLimit::new(CliffWalking::new(), 2));
/// cliff.reset();
/// cliff.step(&Direction::Right); // Over the edge and back to the start, for 100.
/// cliff.step(&Direction::Up); // Out of time.
///
/// let episode = cliff.episodes()[0];
/// assert_eq!(episode.total, -101.0);
/// assert_eq!(episode.length, 2);
/// assert_eq!(episode.end, Some(End::Truncated));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Episode {
    /// The episode's return: its rewards added up, with no discount.
    pub total: f64,
    /// How many steps it took.
    pub length: usize,
    /// How it ended, or `None` if a reset started another before it ended.
    pub end: Option<End>,
}

impl<E> Recorder<E> {
    /// Records the episodes played through `environment`. Nothing is recorded yet.
    ///
    /// ```
    /// use reinforcement::environments::{Recorder, Taxi};
    ///
    /// let taxi = Recorder::new(Taxi::new());
    /// assert!(taxi.episodes().is_empty());
    /// ```
    pub fn new(environment: E) -> Self {
        Self {
            environment,
            episodes: Vec::new(),
            total: 0.0,
            length: 0,
        }
    }

    /// The episodes recorded, oldest first.
    ///
    /// An episode is recorded on the step that ends it, or, if it is cut off by a reset
    /// before it ends, on that reset with no end. So nothing played is lost, and steps taken
    /// before the first reset make an episode too. The episode being played is not among them
    /// until then. A reset with no steps since the last one records nothing.
    ///
    /// ```
    /// use reinforcement::environments::{Direction, Recorder, WindyGridworld};
    /// use reinforcement::Environment;
    ///
    /// let mut windy = Recorder::new(WindyGridworld::new());
    /// windy.reset();
    /// windy.step(&Direction::Up);
    /// windy.step(&Direction::Up);
    /// assert!(windy.episodes().is_empty());
    ///
    /// // Given up on after two steps.
    /// windy.reset();
    /// assert_eq!(windy.episodes()[0].length, 2);
    /// assert_eq!(windy.episodes()[0].end, None);
    /// ```
    pub fn episodes(&self) -> &[Episode] {
        &self.episodes
    }

    /// Forgets the episodes recorded, so the same recorder can watch learning and then
    /// evaluation. The episode being played carries on and is recorded when it is over.
    ///
    /// ```
    /// use reinforcement::environments::{CliffWalking, Recorder};
    /// use reinforcement::{Learn, QLearning, evaluate};
    ///
    /// let mut cliff = Recorder::new(CliffWalking::new());
    /// let policy = QLearning::new().with_learning_rate(0.5).with_episodes(500).learn(&mut cliff)?;
    ///
    /// cliff.clear();
    /// evaluate(&policy, &mut cliff, 3)?;
    /// assert_eq!(cliff.episodes().len(), 3);
    /// assert_eq!(cliff.episodes()[0].length, 13);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn clear(&mut self) {
        self.episodes.clear();
    }

    /// The mean return of each run of `size` episodes in turn: the first `size` recorded, the
    /// next `size`, and so on. A learning curve, smoothed by averaging.
    ///
    /// The last episodes are left out if there are fewer than `size` of them, so every mean is
    /// over the same number of episodes. Fewer than `size` episodes give no means.
    ///
    /// ```
    /// use reinforcement::environments::{FrozenLake, Recorder};
    /// use reinforcement::{Learn, QLearning};
    ///
    /// let mut lake = Recorder::new(FrozenLake::new());
    /// QLearning::new().with_episodes(1_050).learn(&mut lake)?;
    ///
    /// // The share of crossings that reached the goal, every 100 episodes.
    /// let curve = lake.window_means(100);
    /// assert_eq!(curve.len(), 10);
    /// assert!(curve.iter().all(|&share| (0.0..=1.0).contains(&share)));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// If `size` is 0, which has no mean.
    pub fn window_means(&self, size: usize) -> Vec<f64> {
        assert!(size > 0, "a window must hold at least one episode");
        #[expect(
            clippy::cast_precision_loss,
            reason = "a window of over 2^53 episodes can't be recorded"
        )]
        let count = size as f64;
        self.episodes
            .chunks_exact(size)
            .map(|window| window.iter().map(|episode| episode.total).sum::<f64>() / count)
            .collect()
    }

    /// The environment being recorded.
    ///
    /// ```
    /// use reinforcement::environments::{Recorder, TimeLimit, Taxi};
    ///
    /// let taxi = Recorder::new(TimeLimit::new(Taxi::new(), 200));
    /// let _limited: &TimeLimit<Taxi> = taxi.environment();
    /// ```
    pub fn environment(&self) -> &E {
        &self.environment
    }

    /// The environment being recorded, to change. Steps taken on it directly are not recorded.
    ///
    /// ```
    /// use reinforcement::environments::{CliffWalking, Recorder};
    /// use reinforcement::Environment;
    ///
    /// let mut cliff = Recorder::new(CliffWalking::new());
    /// cliff.environment_mut().reset();
    /// assert!(cliff.episodes().is_empty());
    /// ```
    pub fn environment_mut(&mut self) -> &mut E {
        &mut self.environment
    }

    /// The environment, without its recorder. What was recorded is dropped.
    ///
    /// ```
    /// use reinforcement::environments::{Recorder, Taxi};
    ///
    /// let taxi: Taxi = Recorder::new(Taxi::new()).into_inner();
    /// ```
    pub fn into_inner(self) -> E {
        self.environment
    }

    fn record(&mut self, end: Option<End>) {
        self.episodes.push(Episode {
            total: self.total,
            length: self.length,
            end,
        });
        self.total = 0.0;
        self.length = 0;
    }
}

impl<E: Environment> Environment for Recorder<E> {
    type State = E::State;
    type Action = E::Action;

    fn reset(&mut self) -> E::State {
        if self.length > 0 {
            self.record(None);
        }
        self.environment.reset()
    }

    fn actions(&self, state: &E::State) -> Vec<E::Action> {
        self.environment.actions(state)
    }

    fn step(&mut self, action: &E::Action) -> Step<E::State> {
        let step = self.environment.step(action);
        self.total += step.reward;
        self.length += 1;
        if step.end.is_some() {
            self.record(step.end);
        }
        step
    }
}

/// A recorder has the rules of the environment it records: recording changes none of them.
/// Planning reads the rules and plays no episode, so it records nothing.
impl<E: Model> Model for Recorder<E> {
    fn states(&self) -> Vec<E::State> {
        self.environment.states()
    }

    fn transitions(&self, state: &E::State, action: &E::Action) -> Vec<Transition<E::State>> {
        self.environment.transitions(state, action)
    }
}
