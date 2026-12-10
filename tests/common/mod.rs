#![allow(dead_code, reason = "each test binary uses some of these")]

use reinforcement::{End, Environment, Policy, Step};

/// A corridor of squares numbered from 0. The agent starts on square 0, and the exit is the
/// last square. Every step costs 1.
pub(crate) struct Corridor {
    pub(crate) length: u8,
    pub(crate) position: u8,
}

impl Corridor {
    pub(crate) fn new(length: u8) -> Self {
        Self {
            length,
            position: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Move {
    Left,
    Right,
}

pub(crate) const MOVES: [Move; 2] = [Move::Left, Move::Right];

impl Environment for Corridor {
    type State = u8;
    type Action = Move;

    fn reset(&mut self) -> u8 {
        self.position = 0;
        0
    }

    fn actions(&self, _state: &u8) -> Vec<Move> {
        MOVES.to_vec()
    }

    fn step(&mut self, action: &Move) -> Step<u8> {
        match action {
            Move::Left => self.position = self.position.saturating_sub(1),
            Move::Right => self.position += 1,
        }
        Step {
            state: self.position,
            reward: -1.0,
            end: (self.position == self.length - 1).then_some(End::Terminated),
        }
    }
}

/// One step, then the episode is over. Its reward and its actions are whatever it is given.
pub(crate) struct OneStep {
    pub(crate) reward: f64,
    pub(crate) actions: Vec<u8>,
}

impl Environment for OneStep {
    type State = ();
    type Action = u8;

    fn reset(&mut self) {}

    fn actions(&self, _state: &()) -> Vec<u8> {
        self.actions.clone()
    }

    fn step(&mut self, _action: &u8) -> Step<()> {
        Step {
            state: (),
            reward: self.reward,
            end: Some(End::Terminated),
        }
    }
}

/// Goes on forever, with one thing to do and a reward of 1 each time.
pub(crate) struct Endless;

impl Environment for Endless {
    type State = ();
    type Action = ();

    fn reset(&mut self) {}

    fn actions(&self, _state: &()) -> Vec<()> {
        vec![()]
    }

    fn step(&mut self, _action: &()) -> Step<()> {
        Step {
            state: (),
            reward: 1.0,
            end: None,
        }
    }
}

/// Takes the action listed first.
pub(crate) struct First;

impl<S, A> Policy<S, A> for First {
    fn act<'a>(&self, _state: &S, actions: &'a [A]) -> Option<&'a A> {
        actions.first()
    }
}

/// Plays the episodes it is given in turn, one reward a step, and starts over after the last.
/// A reset starts the next episode.
pub(crate) struct Scripted {
    pub(crate) episodes: Vec<Vec<f64>>,
    pub(crate) episode: usize,
    pub(crate) step: usize,
}

impl Scripted {
    /// Starts before the first episode: the first reset begins it.
    pub(crate) fn new(episodes: Vec<Vec<f64>>) -> Self {
        let episode = episodes.len() - 1;
        Self {
            episodes,
            episode,
            step: 0,
        }
    }
}

impl Environment for Scripted {
    type State = ();
    type Action = ();

    fn reset(&mut self) {
        self.episode = (self.episode + 1) % self.episodes.len();
        self.step = 0;
    }

    fn actions(&self, _state: &()) -> Vec<()> {
        vec![()]
    }

    fn step(&mut self, _action: &()) -> Step<()> {
        let rewards = &self.episodes[self.episode];
        let reward = rewards[self.step];
        self.step += 1;
        Step {
            state: (),
            reward,
            end: (self.step == rewards.len()).then_some(End::Terminated),
        }
    }
}
