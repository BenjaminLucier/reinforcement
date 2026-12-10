//! The rules of `TicTacToe`, and that `Sarsa` learns to play it.

mod common;

use common::First;
use reinforcement::environments::{Board, Mark, TicTacToe};
use reinforcement::{End, Environment, Learn, Policy, Sarsa, Step, evaluate};

/// Plays `cells` for the agent in a new game, with the opponent replying, and returns the last
/// step. `None` if the opponent took one of the cells first.
fn play(game: &mut TicTacToe, cells: &[usize]) -> Option<Step<Board>> {
    let mut board = game.reset();
    let mut last = None;
    for cell in cells {
        if !game.actions(&board).contains(cell) {
            return None;
        }
        let step = game.step(cell);
        board = step.state;
        last = Some(step);
    }
    last
}

const TOP_ROW: [usize; 3] = [0, 1, 2];

/// A seed whose opponent leaves the top row alone and doesn't win first, and the winning step.
fn a_win() -> (u64, Step<Board>) {
    (0..1_000)
        .find_map(|seed| {
            let step = play(&mut TicTacToe::new().with_seed(seed), &TOP_ROW)?;
            (step.reward > 0.0).then_some((seed, step))
        })
        .expect("some seed lets the agent take the top row")
}

#[test]
fn a_new_game_is_an_empty_board() {
    let mut game = TicTacToe::new();
    let board = game.reset();
    assert_eq!(board, Board::default());
    assert_eq!(game.actions(&board), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(board.to_string(), "...\n...\n...");
    assert_eq!(board.winner(), None);
    assert!(!board.is_over());
}

#[test]
fn a_step_is_the_agents_move_and_the_opponents_reply() {
    let mut game = TicTacToe::new();
    game.reset();
    let step = game.step(&4);
    assert_eq!(step.state.mark(4), Some(Mark::X));
    let replies = (0..9)
        .filter(|&cell| step.state.mark(cell) == Some(Mark::O))
        .count();
    assert_eq!(replies, 1);
    assert_eq!(step.reward, 0.0);
    assert_eq!(step.end, None);
    assert!(!game.actions(&step.state).contains(&4));
    assert_eq!(game.actions(&step.state).len(), 7);
}

#[test]
fn three_in_a_line_wins() {
    let (_, step) = a_win();
    assert_eq!(step.end, Some(End::Terminated));
    assert_eq!(step.reward, 1.0);
    assert_eq!(step.state.winner(), Some(Mark::X));
    assert!(
        TOP_ROW
            .iter()
            .all(|&cell| step.state.mark(cell) == Some(Mark::X))
    );
    assert!(step.state.is_over());
    // Nothing more can be played on a finished board.
    assert_eq!(TicTacToe::new().actions(&step.state), Vec::<usize>::new());
}

#[test]
fn every_game_ends_in_a_win_a_loss_or_a_draw() {
    let mut game = TicTacToe::new().with_seed(11);
    let (mut wins, mut losses, mut draws) = (0, 0, 0);
    for _ in 0..500 {
        let mut state = game.reset();
        loop {
            let actions = game.actions(&state);
            let step = game.step(First.act(&state, &actions).unwrap());
            if step.end.is_some() {
                match step.state.winner() {
                    Some(Mark::X) => {
                        assert_eq!(step.reward, 1.0);
                        wins += 1;
                    }
                    Some(Mark::O) => {
                        assert_eq!(step.reward, -1.0);
                        losses += 1;
                    }
                    None => {
                        assert_eq!(step.reward, 0.0);
                        assert_eq!(step.state.free(), Vec::<usize>::new());
                        draws += 1;
                    }
                }
                break;
            }
            assert_eq!(step.reward, 0.0);
            state = step.state;
        }
    }
    assert!(
        wins > 0 && losses > 0 && draws > 0,
        "{wins} wins, {losses} losses, {draws} draws"
    );
}

#[test]
fn the_same_seed_gives_the_same_replies() {
    let replay = |seed| {
        let mut game = TicTacToe::new().with_seed(seed);
        game.reset();
        game.step(&4).state
    };
    assert_eq!(replay(5), replay(5));
    assert!((0..20).any(|seed| replay(seed) != replay(5)));
}

#[test]
fn reset_clears_the_board_and_the_next_game_differs() {
    let mut game = TicTacToe::new();
    let boards: Vec<Board> = (0..20)
        .map(|_| {
            assert_eq!(game.reset(), Board::default());
            game.step(&4).state
        })
        .collect();
    assert!(boards.iter().any(|board| *board != boards[0]));
}

#[test]
#[should_panic(expected = "cell 4 isn't free")]
fn a_taken_cell_cannot_be_played() {
    let mut game = TicTacToe::new();
    game.reset();
    game.step(&4);
    game.step(&4);
}

#[test]
#[should_panic(expected = "cell 9 isn't free")]
fn a_cell_off_the_board_cannot_be_played() {
    let mut game = TicTacToe::new();
    game.reset();
    game.step(&9);
}

#[test]
#[should_panic(expected = "the game is over")]
fn a_finished_game_cannot_be_played_on() {
    let (seed, _) = a_win();
    let mut game = TicTacToe::new().with_seed(seed);
    let won = play(&mut game, &TOP_ROW).unwrap();
    game.step(&won.state.free()[0]);
}

#[test]
fn sarsa_learns_to_beat_a_random_opponent() {
    let mut game = TicTacToe::new();
    let policy = Sarsa::new().with_episodes(50_000).learn(&mut game).unwrap();

    let learned = evaluate(&policy, &mut game, 2_000).unwrap().mean_return;
    let baseline = evaluate(&First, &mut game, 2_000).unwrap().mean_return;
    println!("learned {learned:.3}, baseline {baseline:.3}");
    assert!(learned > 0.9, "mean return {learned}");
    assert!(
        learned > baseline + 0.2,
        "learned {learned}, baseline {baseline}"
    );
}
