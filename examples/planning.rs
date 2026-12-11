//! Planning: the best way to act worked out from a model, without acting.
//! Run with `cargo run --example planning`.

use reinforcement::environments::{CliffWalking, Direction, FrozenLake, TimeLimit};
use reinforcement::{
    Environment, Model, Plan, Policy, PolicyIteration, Step, Transition, ValueIteration, evaluate,
};

// ANCHOR: model
/// A coin to toss or keep. A toss pays 1 on heads and nothing on tails, and either ends the game.
struct Coin;

impl Environment for Coin {
    type State = bool; // whether the game is over
    type Action = &'static str;

    fn reset(&mut self) -> bool {
        false
    }

    fn actions(&self, over: &bool) -> Vec<&'static str> {
        if *over {
            Vec::new()
        } else {
            vec!["keep", "toss"]
        }
    }

    fn step(&mut self, _action: &&'static str) -> Step<bool> {
        unimplemented!("only planned, never played")
    }
}

impl Model for Coin {
    fn states(&self) -> Vec<bool> {
        vec![false, true]
    }

    fn transitions(&self, _state: &bool, action: &&'static str) -> Vec<Transition<bool>> {
        match *action {
            "keep" => vec![Transition {
                probability: 1.0,
                state: true,
                reward: 0.0,
            }],
            _ => vec![
                Transition {
                    probability: 0.5,
                    state: true,
                    reward: 1.0,
                },
                Transition {
                    probability: 0.5,
                    state: true,
                    reward: 0.0,
                },
            ],
        }
    }
}
// ANCHOR_END: model

fn main() -> reinforcement::Result<()> {
    // ANCHOR: coin
    let table = ValueIteration::new().plan(&Coin)?;
    assert_eq!(table.value(&false, &"toss"), 0.5);
    assert_eq!(table.act(&false, &["keep", "toss"]), Some(&"toss"));
    // ANCHOR_END: coin

    // ANCHOR: cliff
    let table = ValueIteration::new().plan(&CliffWalking::new())?;
    let start = CliffWalking::START;
    let best = table.act(&start, &Direction::ALL).unwrap();
    println!(
        "from the start: {best:?}, worth {}",
        table.value(&start, best)
    );
    // ANCHOR_END: cliff
    // The shortest way, up and along the edge: 13 steps that cost 1 each.
    assert_eq!(*best, Direction::Up);
    assert_eq!(table.value(&start, best), -13.0);

    // ANCHOR: lake
    let lake = FrozenLake::new();
    let by_values = ValueIteration::new().plan(&lake)?;
    let by_policies = PolicyIteration::new().plan(&lake)?;

    let start = lake.start();
    let directions = lake.actions(&start);
    let worth = |table: &reinforcement::QTable<_, _>| {
        let best = table.act(&start, &directions).unwrap();
        table.value(&start, best)
    };
    println!(
        "the start is worth {:.4} and {:.4}",
        worth(&by_values),
        worth(&by_policies)
    );

    // Played under Gymnasium's limit of 100 steps.
    let report = evaluate(
        &by_values,
        &mut TimeLimit::new(FrozenLake::new(), 100),
        10_000,
    )?;
    println!("{report}");
    // ANCHOR_END: lake
    // 14/17: the chance of getting across with no limit on steps.
    assert!((worth(&by_values) - 14.0 / 17.0).abs() < 1e-7);
    assert!((worth(&by_policies) - 14.0 / 17.0).abs() < 1e-7);
    // The safest way is slow, so a limit of 100 steps cuts some crossings short.
    assert!(report.mean_return < worth(&by_values));
    assert!(report.truncated > 0);
    Ok(())
}
