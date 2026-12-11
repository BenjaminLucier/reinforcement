//! Learners: any learner behind `Learn`, on the same environment.
//! Run with `cargo run --example learners`.

use reinforcement::environments::{Cell, CliffWalking, Direction, TimeLimit};
use reinforcement::{
    DoubleQLearning, DynaQ, ExpectedSarsa, Learn, MonteCarlo, NStepSarsa, QLambda, QLearning,
    QTable, Sarsa, SarsaLambda, evaluate,
};

// ANCHOR: generic
/// How many steps the way learned by `learner` takes from the start to the goal.
fn steps_taken<L>(learner: &L) -> reinforcement::Result<f64>
where
    L: Learn<TimeLimit<CliffWalking>, Learned = QTable<Cell, Direction>>,
{
    // A learned way can go round in a loop, which a time limit stops.
    let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
    let policy = learner.learn(&mut cliff)?;
    Ok(evaluate(&policy, &mut cliff, 1)?.mean_length)
}
// ANCHOR_END: generic

fn main() -> reinforcement::Result<()> {
    // ANCHOR: compare
    let ways = [
        ("Sarsa", steps_taken(&Sarsa::new())?),
        ("QLearning", steps_taken(&QLearning::new())?),
        ("ExpectedSarsa", steps_taken(&ExpectedSarsa::new())?),
        ("NStepSarsa", steps_taken(&NStepSarsa::new())?),
        ("SarsaLambda", steps_taken(&SarsaLambda::new())?),
        ("QLambda", steps_taken(&QLambda::new())?),
        ("DoubleQLearning", steps_taken(&DoubleQLearning::new())?),
        ("DynaQ", steps_taken(&DynaQ::new())?),
        ("MonteCarlo", steps_taken(&MonteCarlo::new())?),
    ];
    for (name, steps) in ways {
        println!("{name:>15}: {steps} steps");
    }
    // ANCHOR_END: compare
    let steps = |wanted: &str| {
        ways.iter()
            .find(|(name, _)| *name == wanted)
            .map(|(_, s)| *s)
    };
    // Q-learning and Dyna-Q take the shortest way, along the edge.
    assert_eq!(steps("QLearning"), Some(13.0));
    assert_eq!(steps("DynaQ"), Some(13.0));
    // The learners that allow for their own random moves keep away from it.
    for name in [
        "Sarsa",
        "ExpectedSarsa",
        "NStepSarsa",
        "SarsaLambda",
        "MonteCarlo",
    ] {
        assert!(
            steps(name).is_some_and(|steps| (15.0..100.0).contains(&steps)),
            "{name}"
        );
    }
    Ok(())
}
