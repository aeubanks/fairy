use super::checkpoint::load_model;
use super::game::{BoardState, GameOutcome, all_possible_moves_idx};
use super::mcts::{EvalOutput, MctsSearch, SearchConfig};
use crate::batch_eval::{BatchQueue, BatchWorker, DEFAULT_FLUSH_TIMEOUT, Stopped};
use crate::board::{Board, Move, presets};
use crate::moves;
use crate::nn::{ComputeDevice, EncodedBoard, PolicyValueNet, encoded_boards_to_tensor};
use crate::player::Player;
use crate::timer::Timer;
use burn::tensor::{Device, Tensor};
use log::info;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng, thread_rng};
use rustc_hash::FxHashSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const DEFAULT_INFERENCE_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(128).unwrap();

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum EvalExecution {
    Direct {
        num_workers: Option<NonZeroUsize>,
    },
    Batched {
        inference_batch_size: NonZeroUsize,
        num_workers: NonZeroUsize,
    },
}

impl EvalExecution {
    pub(super) fn for_device(
        compute_device: ComputeDevice,
        inference_batch_size: NonZeroUsize,
        num_workers: Option<NonZeroUsize>,
    ) -> Self {
        match compute_device {
            ComputeDevice::Cpu => Self::Direct { num_workers },
            ComputeDevice::Cuda(_) => Self::Batched {
                inference_batch_size,
                num_workers: num_workers.unwrap_or_else(|| {
                    NonZeroUsize::new(inference_batch_size.get().saturating_mul(2))
                        .expect("non-zero batch size * 2 is non-zero")
                }),
            },
        }
    }
}

fn bucketed_batch_size(actual_len: usize, max_batch_size: usize) -> usize {
    assert!(
        actual_len > 0 && actual_len <= max_batch_size,
        "actual_len ({actual_len}) must be in 1..={max_batch_size}"
    );
    actual_len
        .checked_next_power_of_two()
        .unwrap_or(max_batch_size)
        .min(max_batch_size)
}

pub(super) struct InFlightEval {
    combined: Tensor<2>,
    actual_len: usize,
}

impl InFlightEval {
    pub(super) fn submit(
        model: &PolicyValueNet,
        device: &Device,
        boards: &[EncodedBoard],
        max_batch_size: usize,
    ) -> Self {
        let padded_len = bucketed_batch_size(boards.len(), max_batch_size);
        let xs = encoded_boards_to_tensor(boards, padded_len, (device, model.dtype()));
        let combined = model.forward_combined(xs);
        Self {
            combined,
            actual_len: boards.len(),
        }
    }

    pub(super) fn finish(self) -> Vec<EvalOutput> {
        let [batch_size, row_len] = self.combined.dims();
        assert!(
            self.actual_len <= batch_size,
            "actual_len ({}) exceeds combined batch_size ({batch_size})",
            self.actual_len
        );
        let data = self.combined.try_into_vec_as::<f32>().unwrap();
        assert_eq!(data.len(), batch_size * row_len);
        let batch_data = Arc::new(data);
        (0..self.actual_len)
            .map(|i| EvalOutput::new(Arc::clone(&batch_data), i * row_len, row_len))
            .collect()
    }
}

#[cfg(test)]
fn eval_batch_on_device(
    model: &PolicyValueNet,
    device: &Device,
    boards: &[EncodedBoard],
    max_batch_size: usize,
) -> Vec<EvalOutput> {
    InFlightEval::submit(model, device, boards, max_batch_size).finish()
}

fn run_batched_games<T: Send>(
    models: &[&PolicyValueNet],
    device: &Device,
    num_games: usize,
    inference_batch_size: NonZeroUsize,
    num_workers: NonZeroUsize,
    run_game: impl Fn(usize, &BatchWorker<EncodedBoard, EvalOutput>) -> Result<T, Stopped> + Sync,
) -> Vec<T> {
    assert!(!models.is_empty(), "models must not be empty");
    assert!(num_games > 0, "num_games must be positive");
    let worker_count = num_workers.get().min(num_games);
    let (mut server, workers) = BatchQueue::channel(
        models.len(),
        worker_count,
        inference_batch_size.get(),
        DEFAULT_FLUSH_TIMEOUT,
    );
    let next_game = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let handles: Vec<_> = workers
            .into_iter()
            .map(|worker| {
                let next_game = &next_game;
                let run_game = &run_game;
                s.spawn(move || {
                    let mut games = Vec::new();
                    loop {
                        let g = next_game.fetch_add(1, Ordering::Relaxed);
                        if g >= num_games {
                            break;
                        }
                        match run_game(g, &worker) {
                            Ok(res) => games.push(res),
                            Err(Stopped) => break,
                        }
                    }
                    games
                })
            })
            .collect();

        server.serve_all_pipelined(
            |model_id, reqs| {
                InFlightEval::submit(models[model_id], device, reqs, inference_batch_size.get())
            },
            InFlightEval::finish,
        );
        drop(server);

        let mut all_games = Vec::with_capacity(num_games);
        let mut first_panic = None;
        for handle in handles {
            match handle.join() {
                Ok(games) => all_games.extend(games),
                Err(payload) => {
                    if first_panic.is_none() {
                        first_panic = Some(payload);
                    }
                }
            }
        }
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
        assert_eq!(all_games.len(), num_games);
        all_games
    })
}

fn run_parallel_games<T: Send>(
    num_games: usize,
    num_workers: Option<NonZeroUsize>,
    run_game: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    assert!(num_games > 0, "num_games must be positive");
    let num_threads = num_workers
        .map(NonZeroUsize::get)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        })
        .min(num_games);
    let next_game = AtomicUsize::new(0);
    let run_worker = || {
        let mut games = Vec::new();
        loop {
            let g = next_game.fetch_add(1, Ordering::Relaxed);
            if g >= num_games {
                break;
            }
            games.push(run_game(g));
        }
        games
    };
    std::thread::scope(|s| {
        let handles: Vec<_> = (1..num_threads).map(|_| s.spawn(run_worker)).collect();
        let mut all_games = run_worker();
        for handle in handles {
            match handle.join() {
                Ok(games) => all_games.extend(games),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        all_games
    })
}

fn play_game<const W: usize, const H: usize>(
    starting_state: &BoardState<W, H>,
    mut choose_move: impl FnMut(
        &BoardState<W, H>,
        &mut FxHashSet<BoardState<W, H>>,
    ) -> Result<Move, Stopped>,
) -> Result<(GameOutcome, usize), Stopped> {
    let mut state = starting_state.clone();
    let mut visited = FxHashSet::default();
    loop {
        if let Some(result) = state.game_result(&visited) {
            return Ok((result.outcome(state.player), visited.len()));
        }
        let m = choose_move(&state, &mut visited)?;
        let next_state = state.make_move(m);
        assert!(visited.insert(state));
        state = next_state;
    }
}

fn play_vs_random<const W: usize, const H: usize>(
    search: &MctsSearch<'_, W, H>,
    starting_state: &BoardState<W, H>,
    model_player: Player,
    rng: &mut impl Rng,
) -> Result<GameOutcome, Stopped> {
    play_game(starting_state, |state, visited| {
        if state.player == model_player {
            search.select_best_move(state, visited)
        } else {
            let legal_moves = moves::all_legal_moves(&state.board, state.player);
            Ok(legal_moves[rng.gen_range(0..legal_moves.len())])
        }
    })
    .map(|(outcome, _)| outcome)
}

fn play_match_game<const W: usize, const H: usize>(
    white: &MctsSearch<'_, W, H>,
    black: &MctsSearch<'_, W, H>,
    starting_state: &BoardState<W, H>,
) -> Result<(GameOutcome, usize), Stopped> {
    play_game(starting_state, |state, visited| match state.player {
        Player::White => white.select_best_move(state, visited),
        Player::Black => black.select_best_move(state, visited),
    })
}

fn generate_openings<const W: usize, const H: usize>(
    starting_state: &BoardState<W, H>,
    num_openings: usize,
    opening_plies: usize,
    rng: &mut impl Rng,
) -> Vec<BoardState<W, H>> {
    assert!(num_openings > 0, "num_openings must be positive");
    assert!(
        starting_state.game_result(&FxHashSet::default()).is_none(),
        "starting_state must be non-terminal"
    );
    let mut openings = Vec::with_capacity(num_openings);
    for _ in 0..num_openings {
        let mut state = starting_state.clone();
        let mut visited = FxHashSet::default();
        for _ in 0..opening_plies {
            assert!(visited.insert(state.clone()));
            let mut candidates: Vec<_> = moves::all_legal_moves(&state.board, state.player)
                .into_iter()
                .map(|m| state.make_move(m))
                .filter(|next| next.game_result(&visited).is_none())
                .collect();
            if candidates.is_empty() {
                break;
            }
            let idx = rng.gen_range(0..candidates.len());
            state = candidates.swap_remove(idx);
        }
        openings.push(state);
    }
    openings
}

pub(super) fn eval_vs_random<const W: usize, const H: usize>(
    config: SearchConfig<'_>,
    model: &PolicyValueNet,
    device: &Device,
    exec: EvalExecution,
    starting_state: &BoardState<W, H>,
    num_games: usize,
) -> EvalStats {
    assert!(
        num_games > 0 && num_games.is_multiple_of(2),
        "eval num_games must be positive and even: {num_games}"
    );
    let play_one =
        |g: usize, search: &MctsSearch<'_, W, H>| -> Result<(Player, GameOutcome), Stopped> {
            let model_player = if g.is_multiple_of(2) {
                Player::White
            } else {
                Player::Black
            };
            let mut rng = thread_rng();
            let outcome = play_vs_random(search, starting_state, model_player, &mut rng)?;
            Ok((model_player, outcome))
        };
    let results = match exec {
        EvalExecution::Direct { num_workers } => run_parallel_games(num_games, num_workers, |g| {
            let search = MctsSearch::direct(config, model, device);
            play_one(g, &search).expect("Direct evaluator cannot stop")
        }),
        EvalExecution::Batched {
            inference_batch_size,
            num_workers,
        } => run_batched_games(
            &[model],
            device,
            num_games,
            inference_batch_size,
            num_workers,
            |g, worker| {
                let search = MctsSearch::batched(config, worker, 0);
                play_one(g, &search)
            },
        ),
    };
    let mut stats = EvalStats::default();
    for (model_player, outcome) in results {
        stats.record(outcome, model_player);
    }
    stats
}

pub(super) fn eval_match<const W: usize, const H: usize>(
    config_a: SearchConfig<'_>,
    model_a: &PolicyValueNet,
    config_b: SearchConfig<'_>,
    model_b: &PolicyValueNet,
    device: &Device,
    exec: EvalExecution,
    openings: &[BoardState<W, H>],
) -> MatchStats {
    assert!(!openings.is_empty(), "openings must not be empty");
    let play_one = |g: usize,
                    search_a: &MctsSearch<'_, W, H>,
                    search_b: &MctsSearch<'_, W, H>|
     -> Result<(Player, GameOutcome, usize), Stopped> {
        let opening = &openings[g / 2];
        let (model_a_player, white, black) = if g.is_multiple_of(2) {
            (Player::White, search_a, search_b)
        } else {
            (Player::Black, search_b, search_a)
        };
        let (outcome, plies) = play_match_game(white, black, opening)?;
        Ok((model_a_player, outcome, plies))
    };
    let num_games = openings.len() * 2;
    let results = match exec {
        EvalExecution::Direct { num_workers } => run_parallel_games(num_games, num_workers, |g| {
            let search_a = MctsSearch::direct(config_a, model_a, device);
            let search_b = MctsSearch::direct(config_b, model_b, device);
            play_one(g, &search_a, &search_b).expect("Direct evaluator cannot stop")
        }),
        EvalExecution::Batched {
            inference_batch_size,
            num_workers,
        } => run_batched_games(
            &[model_a, model_b],
            device,
            num_games,
            inference_batch_size,
            num_workers,
            |g, worker| {
                let search_a = MctsSearch::batched(config_a, worker, 0);
                let search_b = MctsSearch::batched(config_b, worker, 1);
                play_one(g, &search_a, &search_b)
            },
        ),
    };
    let mut stats = MatchStats::default();
    for (model_a_player, outcome, plies) in results {
        stats.record(outcome, model_a_player, plies);
    }
    stats
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct EvalStats {
    pub(super) wins: usize,
    pub(super) draws: usize,
    pub(super) losses: usize,
}

impl EvalStats {
    fn record(&mut self, outcome: GameOutcome, player: Player) {
        match outcome {
            GameOutcome::Win(winner) if winner == player => self.wins += 1,
            GameOutcome::Win(_) => self.losses += 1,
            GameOutcome::Draw => self.draws += 1,
        }
    }

    pub(super) fn games(&self) -> usize {
        self.wins + self.draws + self.losses
    }

    pub(super) fn score(&self) -> f64 {
        let games = self.games();
        assert!(games > 0, "cannot compute score with zero games");
        (self.wins as f64 + 0.5 * self.draws as f64) / games as f64
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct MatchStats {
    pub(super) as_white: EvalStats,
    pub(super) as_black: EvalStats,
    pub(super) total_plies: usize,
}

impl MatchStats {
    fn record(&mut self, outcome: GameOutcome, player: Player, plies: usize) {
        match player {
            Player::White => self.as_white.record(outcome, Player::White),
            Player::Black => self.as_black.record(outcome, Player::Black),
        }
        self.total_plies += plies;
    }

    fn overall(&self) -> EvalStats {
        EvalStats {
            wins: self.as_white.wins + self.as_black.wins,
            draws: self.as_white.draws + self.as_black.draws,
            losses: self.as_white.losses + self.as_black.losses,
        }
    }

    fn games(&self) -> usize {
        self.overall().games()
    }

    fn score(&self) -> f64 {
        self.overall().score()
    }

    fn avg_game_length(&self) -> f64 {
        let games = self.games();
        assert!(games > 0, "cannot compute avg_game_length with zero games");
        self.total_plies as f64 / games as f64
    }
}

fn elo_diff(score: f64) -> Option<f64> {
    if !score.is_finite() || score <= 0.0 || score >= 1.0 {
        return None;
    }
    let elo = 400.0 * (score / (1.0 - score)).log10();
    Some(if elo == 0.0 { 0.0 } else { elo })
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchConfig {
    pub model_a_path: PathBuf,
    pub model_b_path: PathBuf,
    pub num_games: usize,
    pub rollouts_a: NonZeroUsize,
    pub rollouts_b: NonZeroUsize,
    pub exploration_factor: f32,
    pub opening_plies: usize,
    pub seed: Option<u64>,
    pub device: ComputeDevice,
    pub inference_batch_size: NonZeroUsize,
    pub num_workers: Option<NonZeroUsize>,
}

pub fn play_match(config: MatchConfig) {
    assert!(
        config.num_games > 0 && config.num_games.is_multiple_of(2),
        "num_games must be positive and even: {}",
        config.num_games
    );
    assert!(
        config.exploration_factor.is_finite() && config.exploration_factor >= 0.0,
        "exploration_factor must be finite and >= 0.0: {}",
        config.exploration_factor
    );

    let seed = config.seed.unwrap_or_else(|| thread_rng().r#gen());
    let exec = EvalExecution::for_device(
        config.device,
        config.inference_batch_size,
        config.num_workers,
    );
    match exec {
        EvalExecution::Direct { num_workers } => info!(
            "match device={}, seed={seed}, games={}, rollouts_a={}, rollouts_b={}, exploration={}, opening_plies={}, workers={}",
            config.device,
            config.num_games,
            config.rollouts_a,
            config.rollouts_b,
            config.exploration_factor,
            config.opening_plies,
            num_workers
                .map(|w| w.to_string())
                .unwrap_or_else(|| "auto".to_string()),
        ),
        EvalExecution::Batched {
            inference_batch_size,
            num_workers,
        } => info!(
            "match device={}, seed={seed}, games={}, rollouts_a={}, rollouts_b={}, exploration={}, opening_plies={}, inference_batch_size={}, workers={}",
            config.device,
            config.num_games,
            config.rollouts_a,
            config.rollouts_b,
            config.exploration_factor,
            config.opening_plies,
            inference_batch_size,
            num_workers.get().min(config.num_games),
        ),
    }

    let starting_state = BoardState {
        board: presets::los_alamos(),
        player: Player::White,
    };
    let all_possible_moves_idx =
        all_possible_moves_idx(starting_state.board.width(), starting_state.board.height());
    let num_moves = all_possible_moves_idx.len();
    let device = config.device.to_burn_device();
    let inference_dtype = config.device.inference_dtype(&device);

    info!("loading model A from {:?}", config.model_a_path);
    let model_a =
        load_model::<6, 6>(&config.model_a_path, num_moves, &device).to_inference(inference_dtype);
    info!("model A config: {:?}", model_a.config());
    info!("loading model B from {:?}", config.model_b_path);
    let model_b =
        load_model::<6, 6>(&config.model_b_path, num_moves, &device).to_inference(inference_dtype);
    info!("model B config: {:?}", model_b.config());

    let search_config_a = SearchConfig {
        all_possible_moves_idx: &all_possible_moves_idx,
        exploration_factor: config.exploration_factor,
        num_rollouts_per_state: config.rollouts_a.get(),
    };
    let search_config_b = SearchConfig {
        all_possible_moves_idx: &all_possible_moves_idx,
        exploration_factor: config.exploration_factor,
        num_rollouts_per_state: config.rollouts_b.get(),
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let openings = generate_openings(
        &starting_state,
        config.num_games / 2,
        config.opening_plies,
        &mut rng,
    );

    let timer = Timer::new();
    let stats = eval_match(
        search_config_a,
        &model_a,
        search_config_b,
        &model_b,
        &device,
        exec,
        &openings,
    );
    let elapsed = timer.elapsed();

    let overall = stats.overall();
    let score = stats.score();
    let elo_str = match elo_diff(score) {
        Some(elo) => format!("{elo:+.1}"),
        None if score >= 1.0 => "+inf".to_string(),
        None => "-inf".to_string(),
    };
    println!(
        "Model A: {} ({} rollouts)",
        config.model_a_path.display(),
        config.rollouts_a,
    );
    println!(
        "Model B: {} ({} rollouts)",
        config.model_b_path.display(),
        config.rollouts_b,
    );
    println!(
        "Result (A vs B, {} games): W={} D={} L={} score={:.3} elo={}",
        stats.games(),
        overall.wins,
        overall.draws,
        overall.losses,
        score,
        elo_str,
    );
    println!(
        "  as White ({} games): W={} D={} L={} score={:.3}",
        stats.as_white.games(),
        stats.as_white.wins,
        stats.as_white.draws,
        stats.as_white.losses,
        stats.as_white.score(),
    );
    println!(
        "  as Black ({} games): W={} D={} L={} score={:.3}",
        stats.as_black.games(),
        stats.as_black.wins,
        stats.as_black.draws,
        stats.as_black.losses,
        stats.as_black.score(),
    );
    println!(
        "Avg game length: {:.1} plies | Elapsed: {:?}",
        stats.avg_game_length(),
        elapsed,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::BoardSquare;
    use crate::coord::Coord;
    use crate::nn::NNConfig;
    use crate::nn_ai::checkpoint::save_model;
    use crate::nn_ai::mcts::PlayoutCap;
    use crate::nn_ai::test_support::{
        TempFileGuard, TestSearch, forced_cycle_state, nz, opposing_kings_state, save_raw_model,
        tiny_nn_config,
    };
    use crate::piece::{Piece, Type};
    use std::collections::HashSet;

    #[test]
    fn test_play_vs_random_forced_outcomes() {
        let mut rng = StdRng::seed_from_u64(101);

        let white_win = BoardState {
            board: BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let white_ts = TestSearch::<1, 2>::with_rollouts(4);
        let white_search = white_ts.search();
        for model_player in [Player::White, Player::Black] {
            assert_eq!(
                play_vs_random(&white_search, &white_win, model_player, &mut rng).unwrap(),
                GameOutcome::Win(Player::White)
            );
        }

        let black_win = BoardState {
            board: BoardSquare::<1, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let black_ts = TestSearch::<1, 3>::with_rollouts(4);
        let black_search = black_ts.search();
        for model_player in [Player::White, Player::Black] {
            assert_eq!(
                play_vs_random(&black_search, &black_win, model_player, &mut rng).unwrap(),
                GameOutcome::Win(Player::Black)
            );
        }

        let draw_state = forced_cycle_state();
        let draw_ts = TestSearch::<1, 6>::with_rollouts(4);
        let draw_search = draw_ts.search();
        for model_player in [Player::White, Player::Black] {
            assert_eq!(
                play_vs_random(&draw_search, &draw_state, model_player, &mut rng).unwrap(),
                GameOutcome::Draw
            );
        }
    }

    #[test]
    fn test_eval_vs_random() {
        // White always wins on 1x2, so a balanced White/Black split yields equal wins and losses.
        let white_win = BoardState {
            board: BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let white_ts = TestSearch::<1, 2>::with_rollouts(4);
        assert_eq!(
            eval_vs_random(
                white_ts.search_config(),
                &white_ts.model,
                &white_ts.device,
                EvalExecution::Direct { num_workers: None },
                &white_win,
                6,
            ),
            EvalStats {
                wins: 3,
                draws: 0,
                losses: 3,
            }
        );

        let draw_ts = TestSearch::<1, 6>::with_rollouts(4);
        assert_eq!(
            eval_vs_random(
                draw_ts.search_config(),
                &draw_ts.model,
                &draw_ts.device,
                EvalExecution::Direct {
                    num_workers: Some(nz(2)),
                },
                &forced_cycle_state(),
                4,
            ),
            EvalStats {
                wins: 0,
                draws: 4,
                losses: 0,
            }
        );

        let choice_state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let choice_ts = TestSearch::<2, 2>::with_options(NNConfig::default(), 1.0, 50);
        let stats = eval_vs_random(
            choice_ts.search_config(),
            &choice_ts.model,
            &choice_ts.device,
            EvalExecution::Direct { num_workers: None },
            &choice_state,
            4,
        );
        assert_eq!(stats.wins + stats.draws + stats.losses, 4);
        assert!(stats.wins >= 2);
    }

    #[test]
    fn test_generate_openings() {
        let los_alamos = BoardState {
            board: presets::los_alamos(),
            player: Player::White,
        };

        // Deterministic for a fixed seed, non-terminal, even-ply side-to-move, and diverse.
        let run1 = generate_openings(&los_alamos, 8, 4, &mut StdRng::seed_from_u64(42));
        let run2 = generate_openings(&los_alamos, 8, 4, &mut StdRng::seed_from_u64(42));
        assert_eq!(run1, run2);
        assert_eq!(run1.len(), 8);
        let empty_visited = FxHashSet::default();
        for opening in &run1 {
            assert_eq!(opening.game_result(&empty_visited), None);
            assert_eq!(opening.player, Player::White);
        }
        assert!(run1.iter().collect::<HashSet<_>>().len() > 1);

        // opening_plies = 0 returns the starting position unchanged.
        let zero_ply = generate_openings(&los_alamos, 4, 0, &mut StdRng::seed_from_u64(7));
        assert_eq!(zero_ply, vec![los_alamos; 4]);

        // Early stop at ply 0 when every legal continuation is terminal (1x2 immediate capture).
        let immediate_capture = BoardState {
            board: BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let stopped_at_0 =
            generate_openings(&immediate_capture, 3, 4, &mut StdRng::seed_from_u64(9));
        assert_eq!(stopped_at_0, vec![immediate_capture; 3]);

        // Early stop after 1 ply when ply 2 would be a forced king capture (1x3).
        let one_ply_then_capture = BoardState {
            board: BoardSquare::<1, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let expected_ply1 = one_ply_then_capture.make_move(Move {
            from: Coord::new(0, 0),
            to: Coord::new(0, 1),
        });
        let stopped_at_1 =
            generate_openings(&one_ply_then_capture, 3, 4, &mut StdRng::seed_from_u64(9));
        assert_eq!(stopped_at_1, vec![expected_ply1; 3]);
        assert_eq!(stopped_at_1[0].game_result(&FxHashSet::default()), None);
    }

    #[test]
    fn test_eval_match_forced_outcomes() {
        fn check<const W: usize, const H: usize>(
            state: BoardState<W, H>,
            num_openings: usize,
            (ww, wd, wl): (usize, usize, usize),
            (bw, bd, bl): (usize, usize, usize),
            plies_per_game: usize,
        ) {
            let ts_a = TestSearch::<W, H>::with_rollouts(4);
            let ts_b = TestSearch::<W, H>::with_rollouts(4);
            let openings = vec![state; num_openings];
            let stats = eval_match(
                ts_a.search_config(),
                &ts_a.model,
                ts_b.search_config(),
                &ts_b.model,
                &ts_a.device,
                EvalExecution::Direct { num_workers: None },
                &openings,
            );
            assert_eq!(
                stats,
                MatchStats {
                    as_white: EvalStats {
                        wins: ww,
                        draws: wd,
                        losses: wl,
                    },
                    as_black: EvalStats {
                        wins: bw,
                        draws: bd,
                        losses: bl,
                    },
                    total_plies: num_openings * 2 * plies_per_game,
                }
            );
            assert_eq!(stats.score(), 0.5);
            assert_eq!(stats.avg_game_length(), plies_per_game as f64);
        }

        let white_win = BoardState {
            board: BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        check(white_win, 3, (3, 0, 0), (0, 0, 3), 1);

        let black_win = BoardState {
            board: BoardSquare::<1, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        check(black_win, 2, (0, 0, 2), (2, 0, 0), 2);

        check(forced_cycle_state(), 2, (0, 2, 0), (0, 2, 0), 4);
    }

    #[test]
    fn test_match_stats_and_elo_diff() {
        assert_eq!(elo_diff(0.0), None);
        assert_eq!(elo_diff(1.0), None);
        assert_eq!(elo_diff(-0.1), None);
        assert_eq!(elo_diff(1.1), None);
        assert_eq!(elo_diff(f64::NAN), None);

        let even = elo_diff(0.5).unwrap();
        assert_eq!(even.to_bits(), 0.0_f64.to_bits());

        assert!((elo_diff(10.0 / 11.0).unwrap() - 400.0).abs() < 1e-9);
        for s in [0.1, 0.25, 0.6, 0.75, 0.9] {
            let e = elo_diff(s).unwrap();
            let neg_e = elo_diff(1.0 - s).unwrap();
            assert!((e + neg_e).abs() < 1e-9, "s={s} e={e} neg_e={neg_e}");
        }

        let mut stats = MatchStats::default();
        stats.record(GameOutcome::Win(Player::White), Player::White, 10);
        stats.record(GameOutcome::Draw, Player::White, 20);
        stats.record(GameOutcome::Win(Player::Black), Player::Black, 14);
        stats.record(GameOutcome::Win(Player::White), Player::Black, 16);

        assert_eq!(
            stats.as_white,
            EvalStats {
                wins: 1,
                draws: 1,
                losses: 0,
            }
        );
        assert_eq!(
            stats.as_black,
            EvalStats {
                wins: 1,
                draws: 0,
                losses: 1,
            }
        );
        assert_eq!(
            stats.overall(),
            EvalStats {
                wins: 2,
                draws: 1,
                losses: 1,
            }
        );
        assert_eq!(stats.games(), 4);
        assert_eq!(stats.score(), 0.625);
        assert_eq!(stats.avg_game_length(), 15.0);
    }

    #[test]
    fn test_load_model_and_eval_match_round_trip() {
        let state = BoardState {
            board: BoardSquare::<3, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let device = Device::flex();
        let ts_a = TestSearch::<3, 3>::new();
        let ts_b = TestSearch::<3, 3>::new();
        let (va, pa) = ts_a.search().value_and_policy(&state).unwrap();
        let (vb, pb) = ts_b.search().value_and_policy(&state).unwrap();
        assert_ne!(va, vb);

        let guard_a = TempFileGuard::new_bpk("match_model_a");
        let guard_b = TempFileGuard::new_bpk("match_model_b");
        save_model(&ts_a.model, &guard_a);
        save_model(&ts_b.model, &guard_b);

        let moves_idx = all_possible_moves_idx(3, 3);
        let num_moves = moves_idx.len();
        let loaded_a = load_model::<3, 3>(&guard_a, num_moves, &device);
        let loaded_b = load_model::<3, 3>(&guard_b, num_moves, &device);

        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let search_a = MctsSearch::<3, 3>::direct(search_config, &loaded_a, &device);
        let search_b = MctsSearch::<3, 3>::direct(search_config, &loaded_b, &device);

        assert_eq!(search_a.value_and_policy(&state), Ok((va, pa)));
        assert_eq!(search_b.value_and_policy(&state), Ok((vb, pb)));

        let openings = generate_openings(&state, 2, 2, &mut StdRng::seed_from_u64(5));
        let stats = eval_match(
            search_config,
            &loaded_a,
            search_config,
            &loaded_b,
            &device,
            EvalExecution::Direct { num_workers: None },
            &openings,
        );
        assert_eq!(stats.games(), 4);
        assert_eq!(stats.as_white.games(), 2);
        assert_eq!(stats.as_black.games(), 2);
        assert!(stats.total_plies >= 4);
        assert!((0.0..=1.0).contains(&stats.score()));
    }

    #[test]
    fn test_eval_match_mixed_architectures() {
        let state = BoardState {
            board: BoardSquare::<3, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let device = Device::flex();
        let moves_idx = all_possible_moves_idx(3, 3);
        let num_moves = moves_idx.len();

        // Model A: pre-metadata raw 3x32 BurnpackStore checkpoint.
        let ts_a = TestSearch::<3, 3>::new();
        let guard_a = TempFileGuard::new_bpk("mixed_match_a");
        save_raw_model(&ts_a.model, &guard_a);

        // Model B: smaller custom architecture saved with metadata.
        let config_b = NNConfig {
            body_num_filters: nz(10),
            body_num_res_blocks: 1,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(16),
            policy_head_num_filters: nz(4),
        };
        let ts_b = TestSearch::<3, 3>::with_config(config_b);
        let guard_b = TempFileGuard::new_bpk("mixed_match_b");
        save_model(&ts_b.model, &guard_b);

        let loaded_a = load_model::<3, 3>(&guard_a, num_moves, &device);
        let loaded_b = load_model::<3, 3>(&guard_b, num_moves, &device);
        assert_eq!(loaded_a.config(), NNConfig::DEFAULT);
        assert_eq!(loaded_b.config(), config_b);

        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };

        let openings = generate_openings(&state, 2, 2, &mut StdRng::seed_from_u64(17));
        let stats = eval_match(
            search_config,
            &loaded_a,
            search_config,
            &loaded_b,
            &device,
            EvalExecution::Direct { num_workers: None },
            &openings,
        );
        assert_eq!(stats.games(), 4);
        assert_eq!(stats.as_white.games(), 2);
        assert_eq!(stats.as_black.games(), 2);
        assert!(stats.total_plies >= 4);
        assert!((0.0..=1.0).contains(&stats.score()));
    }

    #[test]
    fn test_mcts_search_batched_matches_direct() {
        let device = Device::flex();
        let moves_idx = all_possible_moves_idx(3, 3);
        let num_moves = moves_idx.len();
        let tiny_config = NNConfig {
            body_num_filters: nz(8),
            body_num_res_blocks: 1,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(8),
            policy_head_num_filters: nz(4),
        };
        let model_a = PolicyValueNet::new(3, 3, num_moves, tiny_config, &device);
        let model_b = PolicyValueNet::new(3, 3, num_moves, tiny_config, &device);
        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 12,
        };
        let state = BoardState {
            board: BoardSquare::<3, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };

        let direct_a = MctsSearch::direct(search_config, &model_a, &device);
        let direct_b = MctsSearch::direct(search_config, &model_b, &device);
        let direct_vp = direct_a.value_and_policy(&state).unwrap();
        let mut direct_visited = FxHashSet::default();
        let direct_best = direct_a
            .search_best_move(&state, &mut direct_visited)
            .unwrap()
            .unwrap();
        let direct_match = play_match_game(&direct_a, &direct_b, &state).unwrap();

        // Single-worker batched search matches Direct identically on evaluation, search, and 2-model game.
        let (mut server, mut workers) = BatchQueue::channel(2, 1, 4, DEFAULT_FLUSH_TIMEOUT);
        let worker = workers.remove(0);
        let (batched_vp, batched_best, batched_match) = std::thread::scope(|s| {
            let handle = s.spawn(|| {
                let worker = worker;
                let search_a = MctsSearch::batched(search_config, &worker, 0);
                let search_b = MctsSearch::batched(search_config, &worker, 1);
                let vp = search_a.value_and_policy(&state).unwrap();
                let mut visited = FxHashSet::default();
                let best = search_a
                    .search_best_move(&state, &mut visited)
                    .unwrap()
                    .unwrap();
                let game = play_match_game(&search_a, &search_b, &state).unwrap();
                (vp, best, game)
            });

            let models = [&model_a, &model_b];
            server.serve_all(|model_id, reqs| {
                eval_batch_on_device(models[model_id], &device, reqs, 4)
            });
            handle.join().unwrap()
        });
        assert_eq!(batched_vp, direct_vp);
        assert_eq!(batched_best, direct_best);
        assert_eq!(batched_match, direct_match);

        // Multi-worker batched search forms real batches (>= 2) and agrees with Direct.
        let (mut server, workers) = BatchQueue::channel(1, 4, 4, std::time::Duration::from_secs(5));
        let mut max_batch_seen = 0usize;
        let start_barrier = std::sync::Barrier::new(4);
        let start_barrier_ref = &start_barrier;
        let state_ref = &state;
        let worker_results = std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .into_iter()
                .map(|worker| {
                    s.spawn(move || {
                        let search = MctsSearch::batched(search_config, &worker, 0);
                        let mut visited = FxHashSet::default();
                        start_barrier_ref.wait();
                        search
                            .search_best_move(state_ref, &mut visited)
                            .unwrap()
                            .unwrap()
                    })
                })
                .collect();

            server.serve_all(|model_id, reqs| {
                assert_eq!(model_id, 0);
                max_batch_seen = max_batch_seen.max(reqs.len());
                eval_batch_on_device(&model_a, &device, reqs, 4)
            });

            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert!(
            max_batch_seen >= 2,
            "expected multi-worker batching, max batch size was {max_batch_seen}"
        );
        for res in worker_results {
            assert_eq!(res.mv, direct_best.mv);
            assert_eq!(res.visits, direct_best.visits);
            assert_eq!(res.total_visits, direct_best.total_visits);
            assert!((res.value - direct_best.value).abs() < 1e-5);
        }
    }

    #[test]
    fn test_mcts_search_stopped_propagates_and_restores_visited() {
        let device = Device::flex();
        let moves_idx = all_possible_moves_idx(3, 3);
        let num_moves = moves_idx.len();
        let tiny_config = NNConfig {
            body_num_filters: nz(4),
            body_num_res_blocks: 0,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(4),
            policy_head_num_filters: nz(2),
        };
        let model = PolicyValueNet::new(3, 3, num_moves, tiny_config, &device);
        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let state = BoardState {
            board: BoardSquare::<3, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };

        // Allow only the root create_node evaluation, then stop before the first rollout expands a child.
        let (mut server, mut workers) = BatchQueue::channel(1, 1, 4, DEFAULT_FLUSH_TIMEOUT);
        let worker = workers.remove(0);

        std::thread::scope(|s| {
            let handle = s.spawn(|| {
                let worker = worker;
                let search = MctsSearch::batched(search_config, &worker, 0);
                let mut visited = FxHashSet::default();
                let mut root = search.create_node(&state, &visited).unwrap();
                assert_eq!(root.n(), 1);

                // First rollout stops mid-expansion and must restore visited without updating root.
                assert_eq!(
                    search.perform_one_rollout(&mut root, &state, &mut visited),
                    Err(Stopped)
                );
                assert!(visited.is_empty());
                assert_eq!(root.n(), 1);

                // All higher-level entry points propagate Err(Stopped).
                assert_eq!(search.value_and_policy(&state), Err(Stopped));
                assert_eq!(search.search_best_move(&state, &mut visited), Err(Stopped));
                assert_eq!(search.select_best_move(&state, &mut visited), Err(Stopped));
                assert!(matches!(
                    search.get_examples(&state, PlayoutCap::fixed(nz(4))),
                    Err(Stopped)
                ));
                let mut rng = StdRng::seed_from_u64(0);
                assert_eq!(
                    play_vs_random(&search, &state, Player::White, &mut rng),
                    Err(Stopped)
                );
                assert_eq!(play_match_game(&search, &search, &state), Err(Stopped));
            });

            let served = std::cell::Cell::new(0usize);
            server.serve_until(
                || served.get() >= 1,
                |_, reqs| {
                    served.set(served.get() + 1);
                    eval_batch_on_device(&model, &device, reqs, 4)
                },
            );
            server.close();
            handle.join().unwrap();
        });
    }

    #[test]
    fn test_eval_execution_for_device() {
        assert_eq!(
            EvalExecution::for_device(ComputeDevice::Cpu, nz(128), None),
            EvalExecution::Direct { num_workers: None }
        );
        assert_eq!(
            EvalExecution::for_device(ComputeDevice::Cpu, nz(64), Some(nz(4))),
            EvalExecution::Direct {
                num_workers: Some(nz(4)),
            }
        );
        assert_eq!(
            EvalExecution::for_device(ComputeDevice::Cuda(0), nz(128), None),
            EvalExecution::Batched {
                inference_batch_size: nz(128),
                num_workers: nz(256),
            }
        );
        assert_eq!(
            EvalExecution::for_device(ComputeDevice::Cuda(2), nz(64), Some(nz(10))),
            EvalExecution::Batched {
                inference_batch_size: nz(64),
                num_workers: nz(10),
            }
        );
    }

    #[test]
    fn test_run_batched_games_and_panic_propagation() {
        let device = Device::flex();
        let moves_idx = all_possible_moves_idx(3, 3);
        let model_a = PolicyValueNet::new(3, 3, moves_idx.len(), tiny_nn_config(6, 0), &device);
        let model_b = PolicyValueNet::new(3, 3, moves_idx.len(), tiny_nn_config(10, 1), &device);
        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let state = opposing_kings_state::<3, 3>();
        let expected_v = [&model_a, &model_b].map(|m| {
            MctsSearch::direct(search_config, m, &device)
                .value_and_policy(&state)
                .unwrap()
                .0
        });

        // Multi-game execution with num_workers < num_games and mixed-arch models.
        let mut results = run_batched_games(
            &[&model_a, &model_b],
            &device,
            6,
            nz(2),
            nz(4),
            |g, worker| {
                let search = MctsSearch::batched(search_config, worker, g % 2);
                Ok((g, search.value_and_policy(&state)?.0))
            },
        );
        results.sort_by_key(|&(g, _)| g);
        assert_eq!(results.len(), 6);
        for (idx, (g, v)) in results.into_iter().enumerate() {
            assert_eq!(g, idx);
            assert!((v - expected_v[idx % 2]).abs() < 1e-5);
        }

        // num_workers > num_games caps workers to num_games.
        let capped = run_batched_games(&[&model_a], &device, 2, nz(8), nz(16), |g, worker| {
            let search = MctsSearch::batched(search_config, worker, 0);
            Ok((g, search.value_and_policy(&state)?.0))
        });
        assert_eq!(capped.len(), 2);

        // Worker panic unblocks server and peer workers and propagates after joining.
        let started = std::time::Instant::now();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_batched_games(&[&model_a], &device, 8, nz(4), nz(4), |g, worker| {
                if g == 1 {
                    panic!("simulated batched worker panic");
                }
                let search = MctsSearch::batched(search_config, worker, 0);
                let mut visited = FxHashSet::default();
                search.search_best_move(&state, &mut visited)
            })
        }));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let payload = panic_res.expect_err("expected worker panic to propagate");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            msg.contains("simulated batched worker panic"),
            "unexpected panic payload: {msg:?}"
        );
    }

    #[test]
    fn test_eval_vs_random_batched() {
        let device = Device::flex();
        let cfg = tiny_nn_config(6, 0);

        let moves_1x2 = all_possible_moves_idx(1, 2);
        let model_1x2 = PolicyValueNet::new(1, 2, moves_1x2.len(), cfg, &device);
        assert_eq!(
            eval_vs_random(
                SearchConfig {
                    all_possible_moves_idx: &moves_1x2,
                    exploration_factor: 1.0,
                    num_rollouts_per_state: 4,
                },
                &model_1x2,
                &device,
                EvalExecution::Batched {
                    inference_batch_size: nz(2),
                    num_workers: nz(4),
                },
                &opposing_kings_state::<1, 2>(),
                6,
            ),
            EvalStats {
                wins: 3,
                draws: 0,
                losses: 3,
            }
        );

        let moves_2x2 = all_possible_moves_idx(2, 2);
        let model_2x2 = PolicyValueNet::new(2, 2, moves_2x2.len(), cfg, &device);
        let stats = eval_vs_random(
            SearchConfig {
                all_possible_moves_idx: &moves_2x2,
                exploration_factor: 1.0,
                num_rollouts_per_state: 50,
            },
            &model_2x2,
            &device,
            EvalExecution::Batched {
                inference_batch_size: nz(8),
                num_workers: nz(16),
            },
            &opposing_kings_state::<2, 2>(),
            4,
        );
        assert_eq!(stats.games(), 4);
        assert!(stats.wins >= 2);
    }

    #[test]
    fn test_eval_match_batched_mixed_architectures() {
        let device = Device::flex();
        let cfg_a = tiny_nn_config(6, 0);
        let cfg_b = tiny_nn_config(10, 1);
        assert_ne!(cfg_a, cfg_b);

        // Forced-outcome 1x3 board verifies exact color-swapped scoring through batched eval_match.
        let moves_1x3 = all_possible_moves_idx(1, 3);
        let m1_a = PolicyValueNet::new(1, 3, moves_1x3.len(), cfg_a, &device);
        let m1_b = PolicyValueNet::new(1, 3, moves_1x3.len(), cfg_b, &device);
        let forced_config = SearchConfig {
            all_possible_moves_idx: &moves_1x3,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let forced_stats = eval_match(
            forced_config,
            &m1_a,
            forced_config,
            &m1_b,
            &device,
            EvalExecution::Batched {
                inference_batch_size: nz(2),
                num_workers: nz(4),
            },
            &vec![opposing_kings_state::<1, 3>(); 3],
        );
        assert_eq!(
            forced_stats,
            MatchStats {
                as_white: EvalStats {
                    wins: 0,
                    draws: 0,
                    losses: 3,
                },
                as_black: EvalStats {
                    wins: 3,
                    draws: 0,
                    losses: 0,
                },
                total_plies: 12,
            }
        );

        // Single-worker batch=1 matches Direct identically on mixed architectures.
        let moves_3x3 = all_possible_moves_idx(3, 3);
        let model_a = PolicyValueNet::new(3, 3, moves_3x3.len(), cfg_a, &device);
        let model_b = PolicyValueNet::new(3, 3, moves_3x3.len(), cfg_b, &device);
        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_3x3,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let openings = generate_openings(
            &opposing_kings_state::<3, 3>(),
            2,
            2,
            &mut StdRng::seed_from_u64(31),
        );
        assert_eq!(
            eval_match(
                search_config,
                &model_a,
                search_config,
                &model_b,
                &device,
                EvalExecution::Batched {
                    inference_batch_size: nz(1),
                    num_workers: nz(1),
                },
                &openings,
            ),
            eval_match(
                search_config,
                &model_a,
                search_config,
                &model_b,
                &device,
                EvalExecution::Direct {
                    num_workers: Some(nz(2)),
                },
                &openings,
            )
        );

        // Multi-worker batched mixed-architecture match.
        let openings = generate_openings(
            &opposing_kings_state::<3, 3>(),
            3,
            2,
            &mut StdRng::seed_from_u64(31),
        );
        let stats = eval_match(
            search_config,
            &model_a,
            search_config,
            &model_b,
            &device,
            EvalExecution::Batched {
                inference_batch_size: nz(2),
                num_workers: nz(4),
            },
            &openings,
        );
        assert_eq!(stats.games(), 6);
        assert_eq!(stats.as_white.games(), 3);
        assert_eq!(stats.as_black.games(), 3);
        assert!(stats.total_plies >= 6);
        assert!((0.0..=1.0).contains(&stats.score()));
    }

    #[test]
    fn test_eval_match_asymmetric_rollouts() {
        let device = Device::flex();
        let moves_idx = all_possible_moves_idx(3, 3);
        let model = PolicyValueNet::new(3, 3, moves_idx.len(), tiny_nn_config(6, 0), &device);
        let config_a = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 1,
        };
        let config_b = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 12,
        };
        let openings = generate_openings(
            &opposing_kings_state::<3, 3>(),
            3,
            2,
            &mut StdRng::seed_from_u64(41),
        );

        let search_a = MctsSearch::direct(config_a, &model, &device);
        let search_b = MctsSearch::direct(config_b, &model, &device);
        let mut expected = MatchStats::default();
        for opening in &openings {
            let (outcome, plies) = play_match_game(&search_a, &search_b, opening).unwrap();
            expected.record(outcome, Player::White, plies);
            let (outcome, plies) = play_match_game(&search_b, &search_a, opening).unwrap();
            expected.record(outcome, Player::Black, plies);
        }

        let direct_exec = EvalExecution::Direct {
            num_workers: Some(nz(2)),
        };
        let batched_single_exec = EvalExecution::Batched {
            inference_batch_size: nz(1),
            num_workers: nz(1),
        };
        for exec in [direct_exec, batched_single_exec] {
            let stats = eval_match(config_a, &model, config_b, &model, &device, exec, &openings);
            assert_eq!(stats, expected);

            let swapped = eval_match(config_b, &model, config_a, &model, &device, exec, &openings);
            assert_eq!(stats.as_white.wins, swapped.as_black.losses);
            assert_eq!(stats.as_white.losses, swapped.as_black.wins);
            assert_eq!(stats.as_white.draws, swapped.as_black.draws);
            assert_eq!(stats.as_black.wins, swapped.as_white.losses);
            assert_eq!(stats.as_black.losses, swapped.as_white.wins);
            assert_eq!(stats.as_black.draws, swapped.as_white.draws);
            assert_eq!(stats.total_plies, swapped.total_plies);
        }

        let multi = eval_match(
            config_a,
            &model,
            config_b,
            &model,
            &device,
            EvalExecution::Batched {
                inference_batch_size: nz(2),
                num_workers: nz(4),
            },
            &openings,
        );
        assert_eq!(multi.games(), 6);
        assert_eq!(multi.as_white.games(), 3);
        assert_eq!(multi.as_black.games(), 3);
        assert!(multi.total_plies >= 6);
        assert!((0.0..=1.0).contains(&multi.score()));
    }

    #[test]
    fn test_bucketed_batch_size() {
        let cases: &[(usize, &[(usize, usize)])] = &[
            (1, &[(1, 1)]),
            (
                8,
                &[
                    (1, 1),
                    (2, 2),
                    (3, 4),
                    (4, 4),
                    (5, 8),
                    (6, 8),
                    (7, 8),
                    (8, 8),
                ],
            ),
            (
                128,
                &[
                    (1, 1),
                    (2, 2),
                    (3, 4),
                    (5, 8),
                    (9, 16),
                    (17, 32),
                    (33, 64),
                    (64, 64),
                    (65, 128),
                    (128, 128),
                ],
            ),
            (3, &[(1, 1), (2, 2), (3, 3)]),
            (6, &[(1, 1), (2, 2), (3, 4), (4, 4), (5, 6), (6, 6)]),
            (
                96,
                &[(1, 1), (32, 32), (33, 64), (64, 64), (65, 96), (96, 96)],
            ),
        ];

        for &(max_batch_size, expected) in cases {
            for &(actual_len, want) in expected {
                assert_eq!(
                    bucketed_batch_size(actual_len, max_batch_size),
                    want,
                    "actual_len={actual_len}, max_batch_size={max_batch_size}"
                );
            }
        }
    }

    #[test]
    fn test_eval_batch_on_device_padding_invariance() {
        let device = Device::flex();
        let num_moves = all_possible_moves_idx(6, 6).len();
        let model = PolicyValueNet::new(6, 6, num_moves, NNConfig::default(), &device);

        let los_alamos = presets::los_alamos();
        let after_white = {
            let mut b = los_alamos.clone();
            let mv = moves::all_legal_moves(&b, Player::White)[0];
            b.make_move(mv);
            b
        };
        let after_black = {
            let mut b = after_white.clone();
            let mv = moves::all_legal_moves(&b, Player::Black)[0];
            b.make_move(mv);
            b
        };
        let sparse = BoardSquare::<6, 6>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(5, 5), Piece::new(Player::Black, Type::King)),
            (Coord::new(2, 3), Piece::new(Player::White, Type::Rook)),
        ]);

        let items = [
            (&los_alamos, Player::White),
            (&los_alamos, Player::Black),
            (&after_white, Player::Black),
            (&after_black, Player::White),
            (&sparse, Player::White),
        ];

        let expected: Vec<(f32, Vec<f32>)> = items
            .iter()
            .map(|&(board, player)| {
                let xs = crate::nn::boards_to_tensor([(board, player)], &device);
                let (data, row_len) = model.forward_flat(xs);
                assert_eq!(data.len(), row_len);
                (data[0], data[1..].to_vec())
            })
            .collect();
        let encoded: Vec<EncodedBoard> = items
            .iter()
            .map(|&(board, player)| EncodedBoard::encode(board, player))
            .collect();

        for (actual_len, max_batch_size) in [(3, 8), (5, 6)] {
            let outputs =
                eval_batch_on_device(&model, &device, &encoded[..actual_len], max_batch_size);
            assert_eq!(outputs.len(), actual_len);
            for (i, (out, (exp_v, exp_logits))) in
                outputs.iter().zip(&expected[..actual_len]).enumerate()
            {
                assert!(
                    (out.value() - exp_v).abs() < 1e-5,
                    "bucket ({actual_len}/{max_batch_size}) item {i}: value {} != {exp_v}",
                    out.value()
                );
                assert_eq!(out.policy_logits().len(), exp_logits.len());
                for (j, (&got, &want)) in out.policy_logits().iter().zip(exp_logits).enumerate() {
                    assert!(
                        (got - want).abs() < 1e-5,
                        "bucket ({actual_len}/{max_batch_size}) item {i} logit {j}: {got} != {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_bf16_eval_batch_and_direct_search_parity() {
        let device = Device::flex();
        let moves_idx = all_possible_moves_idx(3, 3);
        let fp32 = PolicyValueNet::new(3, 3, moves_idx.len(), tiny_nn_config(8, 1), &device);
        let bf16 = fp32.to_inference(burn::tensor::FloatDType::BF16);

        let state = opposing_kings_state::<3, 3>();
        let empty = BoardSquare::<3, 3>::default();
        let encoded = [
            EncodedBoard::encode(&state.board, state.player),
            EncodedBoard::encode(&empty, Player::Black),
            EncodedBoard::encode(&state.board, Player::Black),
        ];

        let fp32_batch = eval_batch_on_device(&fp32, &device, &encoded, 4);
        let bf16_batch = eval_batch_on_device(&bf16, &device, &encoded, 4);
        assert_eq!(fp32_batch.len(), bf16_batch.len());
        for (i, (want, got)) in fp32_batch.iter().zip(&bf16_batch).enumerate() {
            assert!(
                (want.value() - got.value()).abs() <= 5e-2,
                "batch item {i} value mismatch: fp32={}, bf16={}",
                want.value(),
                got.value()
            );
            assert_eq!(want.policy_logits().len(), got.policy_logits().len());
            for (j, (&w, &g)) in want
                .policy_logits()
                .iter()
                .zip(got.policy_logits())
                .enumerate()
            {
                assert!(
                    (w - g).abs() <= 5e-2,
                    "batch item {i} logit {j} mismatch: fp32={w}, bf16={g}"
                );
            }
        }

        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let (fp32_v, fp32_p) = MctsSearch::direct(search_config, &fp32, &device)
            .value_and_policy(&state)
            .unwrap();
        let (bf16_v, bf16_p) = MctsSearch::direct(search_config, &bf16, &device)
            .value_and_policy(&state)
            .unwrap();
        assert!(
            (fp32_v - bf16_v).abs() <= 5e-2,
            "direct search value mismatch: fp32={fp32_v}, bf16={bf16_v}"
        );
        assert_eq!(fp32_p.len(), bf16_p.len());
        for (mv, want_p) in fp32_p {
            let got_p = bf16_p[&mv];
            assert!(
                (want_p - got_p).abs() <= 5e-2,
                "direct search policy mismatch for {mv:?}: fp32={want_p}, bf16={got_p}"
            );
        }
    }
}
