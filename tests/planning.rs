//! Models of the environments, and planning with them by value iteration and policy iteration.

use std::fmt::Debug;
use std::hash::Hash;

use reinforcement::environments::{
    Cell, CliffWalking, Direction, FrozenLake, Landmark, Passenger, RandomWalk, Taxi, TaxiState,
    TimeLimit, WindyGridworld,
};
use reinforcement::{
    End, Environment, Model, Plan, Policy, PolicyIteration, QTable, ReinforcementError, Step,
    Transition, ValueIteration, evaluate,
};

/// Close enough for values planned to the default tolerance.
const CLOSE: f64 = 1e-6;

/// What the best action in `state` is worth by `table`.
fn worth<S, A>(table: &QTable<S, A>, state: &S, actions: &[A]) -> f64
where
    S: Eq + Hash,
    A: Eq + Hash,
{
    let best = table.act(state, actions).expect("the state has actions");
    table.value(state, best)
}

/// The start's value by value iteration and by policy iteration, which must agree.
fn start_value<M>(model: &M, start: &M::State, discount: f64) -> f64
where
    M: Model,
    M::State: Clone + Eq + Hash,
    M::Action: Clone + Eq + Hash,
{
    let actions = model.actions(start);
    let by_values = ValueIteration::new()
        .with_discount(discount)
        .plan(model)
        .unwrap();
    let by_policies = PolicyIteration::new()
        .with_discount(discount)
        .plan(model)
        .unwrap();
    let (a, b) = (
        worth(&by_values, start, &actions),
        worth(&by_policies, start, &actions),
    );
    assert!(
        (a - b).abs() < CLOSE,
        "value iteration {a}, policy iteration {b}"
    );
    a
}

/// A few random numbers for the tests, the same every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        // xorshift64
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % n as u64).unwrap()
    }
}

/// Steps `model` at random and checks every step against the transitions it lists, and that
/// each action's probabilities add up to 1.
fn agrees_with_its_steps<M>(mut model: M, steps: usize)
where
    M: Model,
    M::State: Clone + PartialEq + Debug,
    M::Action: Clone + Debug,
{
    let states = model.states();
    for state in &states {
        for action in model.actions(state) {
            let transitions = model.transitions(state, &action);
            let total: f64 = transitions.iter().map(|t| t.probability).sum();
            assert!((total - 1.0).abs() < 1e-12, "{state:?} {action:?}: {total}");
            for transition in &transitions {
                assert!((0.0..=1.0).contains(&transition.probability));
                assert!(
                    states.contains(&transition.state),
                    "{transition:?} isn't listed"
                );
            }
        }
    }

    let mut dice = Dice(0x2545_f491_4f6c_dd1d);
    let mut state = model.reset();
    for _ in 0..steps {
        let actions = model.actions(&state);
        if actions.is_empty() {
            state = model.reset();
            continue;
        }
        let action = actions[dice.below(actions.len())].clone();
        let listed = model.transitions(&state, &action);
        let step = model.step(&action);
        assert!(
            listed.iter().any(|transition| transition.probability > 0.0
                && transition.state == step.state
                && (transition.reward - step.reward).abs() < 1e-12),
            "{action:?} from {state:?} gave {step:?}, not among {listed:?}"
        );
        assert_eq!(
            step.end == Some(End::Terminated),
            model.actions(&step.state).is_empty()
        );
        state = step.state;
    }
}

#[test]
fn the_cliff_model_agrees_with_its_steps() {
    assert_eq!(CliffWalking::new().states().len(), 4 * 12 - 10);
    agrees_with_its_steps(CliffWalking::new(), 20_000);
}

#[test]
fn the_windy_model_agrees_with_its_steps() {
    assert_eq!(WindyGridworld::new().states().len(), 70);
    agrees_with_its_steps(WindyGridworld::new(), 20_000);
}

#[test]
fn the_lake_models_agree_with_their_steps() {
    assert_eq!(FrozenLake::new().states().len(), 16);
    agrees_with_its_steps(FrozenLake::new(), 20_000);
    agrees_with_its_steps(FrozenLake::new().with_slippery(false), 20_000);
    agrees_with_its_steps(FrozenLake::eight_by_eight().with_seed(3), 20_000);
}

#[test]
fn slippery_ice_has_three_transitions_and_firm_ice_one() {
    let start = Cell::new(0, 0);
    let slippery = FrozenLake::new().transitions(&start, &Direction::Down);
    let cells: Vec<Cell> = slippery.iter().map(|transition| transition.state).collect();
    // Down, or a quarter turn to the left of it, right, or to the right of it, left: the edge.
    assert_eq!(cells, [Cell::new(1, 0), Cell::new(0, 1), start]);
    let probabilities: Vec<f64> = slippery.iter().map(|t| t.probability).collect();
    assert_eq!(probabilities, [1.0 / 3.0; 3]);
    let firm = FrozenLake::new()
        .with_slippery(false)
        .transitions(&start, &Direction::Down);
    assert_eq!(
        firm,
        [Transition {
            probability: 1.0,
            state: Cell::new(1, 0),
            reward: 0.0
        }]
    );
}

#[test]
fn the_taxi_model_agrees_with_its_steps() {
    assert_eq!(Taxi::new().states().len(), 500);
    agrees_with_its_steps(Taxi::new().with_seed(5), 50_000);
}

#[test]
fn the_random_walk_model_agrees_with_its_steps() {
    // `RandomWalk::states` is the count of states between the ends, so the model's needs its name.
    assert_eq!(Model::states(&RandomWalk::new()), [0, 1, 2, 3, 4, 5, 6]);
    agrees_with_its_steps(RandomWalk::new(), 20_000);
    agrees_with_its_steps(
        RandomWalk::new().with_states(19).with_left_reward(-1.0),
        20_000,
    );
}

#[test]
fn along_the_cliff_the_start_is_worth_minus_13() {
    let value = start_value(&CliffWalking::new(), &CliffWalking::START, 1.0);
    assert!((value + 13.0).abs() < CLOSE, "{value}");
}

#[test]
fn the_planned_way_along_the_cliff_takes_13_steps() {
    let table = ValueIteration::new().plan(&CliffWalking::new()).unwrap();
    let report = evaluate(&table, &mut TimeLimit::new(CliffWalking::new(), 100), 3).unwrap();
    assert_eq!(report.mean_return, -13.0);
}

#[test]
fn through_the_wind_the_start_is_worth_minus_15() {
    let value = start_value(&WindyGridworld::new(), &WindyGridworld::START, 1.0);
    assert!((value + 15.0).abs() < CLOSE, "{value}");
}

#[test]
fn the_random_walk_values_are_the_true_ones() {
    let walk = RandomWalk::new();
    for table in [
        ValueIteration::new().plan(&walk).unwrap(),
        PolicyIteration::new().plan(&walk).unwrap(),
    ] {
        for (state, sixths) in (1..=5).zip([1.0, 2.0, 3.0, 4.0, 5.0]) {
            let value = table.value(&state, &());
            assert!(
                (value - walk.value(state)).abs() < CLOSE,
                "{state}: {value}"
            );
            assert!((value - sixths / 6.0).abs() < CLOSE, "{state}: {value}");
        }
    }
}

#[test]
fn on_slippery_ice_the_best_start_is_worth_14_17ths() {
    let value = start_value(&FrozenLake::new(), &Cell::new(0, 0), 1.0);
    println!("start value {value:.12}, 14/17 = {:.12}", 14.0 / 17.0);
    assert!((value - 14.0 / 17.0).abs() < CLOSE, "{value}");
}

#[test]
fn on_firm_ice_with_a_discount_the_start_is_worth_six_steps_less() {
    let lake = FrozenLake::new().with_slippery(false);
    let value = start_value(&lake, &lake.start(), 0.9);
    assert!((value - 0.9_f64.powi(5)).abs() < CLOSE, "{value}");
}

#[test]
fn the_taxi_from_yellow_to_green_is_worth_11() {
    let start = TaxiState {
        taxi: Landmark::Yellow.cell(),
        passenger: Passenger::At(Landmark::Yellow),
        destination: Landmark::Green,
    };
    // A pick-up, eight moves and a drop-off: -1 nine times, then 20.
    let value = start_value(&Taxi::new(), &start, 1.0);
    assert!((value - 11.0).abs() < CLOSE, "{value}");

    let table = PolicyIteration::new().plan(&Taxi::new()).unwrap();
    let report = evaluate(&table, &mut Taxi::new().with_start(start), 1).unwrap();
    assert_eq!(report.mean_return, 11.0);
}

/// Value iteration and policy iteration give every action the same value, to within `close`.
fn planners_agree<M>(model: &M, discount: f64, close: f64)
where
    M: Model,
    M::State: Clone + Eq + Hash + Debug,
    M::Action: Clone + Eq + Hash + Debug,
{
    let by_values = ValueIteration::new()
        .with_discount(discount)
        .plan(model)
        .unwrap();
    let by_policies = PolicyIteration::new()
        .with_discount(discount)
        .plan(model)
        .unwrap();
    for state in model.states() {
        for action in model.actions(&state) {
            let (a, b) = (
                by_values.value(&state, &action),
                by_policies.value(&state, &action),
            );
            assert!(
                (a - b).abs() < close,
                "{state:?} {action:?}: {a} against {b}"
            );
        }
    }
}

#[test]
fn value_iteration_and_policy_iteration_agree_everywhere() {
    for discount in [1.0, 0.9] {
        planners_agree(&CliffWalking::new(), discount, CLOSE);
        planners_agree(&WindyGridworld::new(), discount, CLOSE);
        planners_agree(&FrozenLake::new(), discount, CLOSE);
        planners_agree(&FrozenLake::new().with_slippery(false), discount, CLOSE);
        planners_agree(&FrozenLake::eight_by_eight(), discount, CLOSE);
        planners_agree(&Taxi::new(), discount, CLOSE);
        planners_agree(
            &RandomWalk::new().with_states(19).with_left_reward(-1.0),
            discount,
            CLOSE,
        );
    }
}

#[test]
fn bad_settings_are_refused() {
    let walk = RandomWalk::new();
    let refused = |result: reinforcement::Result<QTable<usize, ()>>, setting| {
        let name = match result {
            Err(ReinforcementError::InvalidParameter { name, .. }) => Some(name),
            _ => None,
        };
        assert_eq!(name, Some(setting));
    };
    for discount in [-0.1, 1.1, f64::NAN] {
        refused(
            ValueIteration::new().with_discount(discount).plan(&walk),
            "discount",
        );
        refused(
            PolicyIteration::new().with_discount(discount).plan(&walk),
            "discount",
        );
    }
    for tolerance in [0.0, -1e-9, f64::NAN, f64::INFINITY] {
        refused(
            ValueIteration::new().with_tolerance(tolerance).plan(&walk),
            "tolerance",
        );
        refused(
            PolicyIteration::new().with_tolerance(tolerance).plan(&walk),
            "tolerance",
        );
    }
    refused(
        ValueIteration::new().with_max_sweeps(0).plan(&walk),
        "max_sweeps",
    );
    refused(
        PolicyIteration::new().with_max_sweeps(0).plan(&walk),
        "max_sweeps",
    );
}

#[test]
fn a_cap_on_sweeps_too_low_is_an_error_not_a_half_planned_table() {
    let cliff = CliffWalking::new();
    for result in [
        ValueIteration::new().with_max_sweeps(1).plan(&cliff),
        PolicyIteration::new().with_max_sweeps(1).plan(&cliff),
    ] {
        assert!(matches!(
            result,
            Err(ReinforcementError::NotConverged { sweeps: 1 })
        ));
    }
    // Enough sweeps, and the same planners settle.
    assert!(
        ValueIteration::new()
            .with_max_sweeps(100)
            .plan(&cliff)
            .is_ok()
    );
    assert!(
        PolicyIteration::new()
            .with_max_sweeps(100)
            .plan(&cliff)
            .is_ok()
    );
}

/// A model of one state that never ends, where every step costs 1, and an exit unless
/// `trapped`. What `transitions` gives is whatever it is told to.
struct Loop {
    trapped: bool,
    states: Vec<u8>,
    transitions: Vec<Transition<u8>>,
}

impl Loop {
    fn new(trapped: bool) -> Self {
        let stay = Transition {
            probability: 1.0,
            state: 0,
            reward: -1.0,
        };
        Self {
            trapped,
            states: vec![0, 1],
            transitions: vec![stay],
        }
    }
}

impl Environment for Loop {
    type State = u8;
    type Action = u8;

    fn reset(&mut self) -> u8 {
        0
    }

    fn actions(&self, state: &u8) -> Vec<u8> {
        match (state, self.trapped) {
            (0, true) => vec![0],
            (0, false) => vec![0, 1],
            _ => Vec::new(),
        }
    }

    fn step(&mut self, _action: &u8) -> Step<u8> {
        unimplemented!("only planned")
    }
}

impl Model for Loop {
    fn states(&self) -> Vec<u8> {
        self.states.clone()
    }

    fn transitions(&self, _state: &u8, action: &u8) -> Vec<Transition<u8>> {
        if *action == 1 {
            vec![Transition {
                probability: 1.0,
                state: 1,
                reward: -5.0,
            }]
        } else {
            self.transitions.clone()
        }
    }
}

#[test]
fn with_a_discount_of_1_a_state_that_never_ends_has_no_value() {
    let trapped = Loop::new(true);
    assert!(matches!(
        ValueIteration::new().plan(&trapped),
        Err(ReinforcementError::NotConverged { sweeps: 10_000 })
    ));
    assert!(matches!(
        PolicyIteration::new().plan(&trapped),
        Err(ReinforcementError::NotConverged { .. })
    ));
    // Discounted, it is worth -1 - 0.5 - 0.25 - ... = -2.
    let table = ValueIteration::new()
        .with_discount(0.5)
        .plan(&trapped)
        .unwrap();
    assert!((table.value(&0, &0) + 2.0).abs() < CLOSE);
}

#[test]
fn policy_iteration_starts_from_a_policy_that_ends() {
    // Staying costs 1 a step for ever, so the first action can't be the first policy. Leaving
    // costs 5, which is the best there is.
    let table = PolicyIteration::new().plan(&Loop::new(false)).unwrap();
    assert_eq!(table.act(&0, &[0, 1]), Some(&1));
    assert!((table.value(&0, &1) + 5.0).abs() < CLOSE);
    assert!((table.value(&0, &0) + 6.0).abs() < CLOSE);
}

#[test]
fn a_model_that_contradicts_itself_is_refused() {
    let invalid = |model: &Loop| {
        for result in [
            ValueIteration::new().plan(model),
            PolicyIteration::new().plan(model),
        ] {
            assert!(matches!(
                result,
                Err(ReinforcementError::InvalidModel { .. })
            ));
        }
    };
    let mut model = Loop::new(true);
    model.states = vec![0, 1, 0];
    invalid(&model);

    // Leaving leads to state 1, which isn't listed.
    let mut model = Loop::new(false);
    model.states = vec![0];
    invalid(&model);

    let mut model = Loop::new(true);
    model.transitions[0].probability = 0.9;
    invalid(&model);

    let mut model = Loop::new(true);
    model.transitions[0].probability = f64::NAN;
    invalid(&model);

    let mut model = Loop::new(true);
    model.transitions = Vec::new();
    invalid(&model);

    let mut model = Loop::new(true);
    model.transitions[0].reward = f64::INFINITY;
    assert!(matches!(
        ValueIteration::new().plan(&model),
        Err(ReinforcementError::NonFiniteReward { .. })
    ));
}
