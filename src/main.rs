use clap::{Args, Parser, Subcommand, ValueEnum};
use fairy::board::{Board, Move, presets};
use fairy::coord::Coord;
use fairy::moves::all_legal_moves;
use fairy::nn::{ComputeDevice, NNConfigOverrides};
use fairy::nn_ai::{DrawReason, GameState, GameTermination, NnMove, NnPlayer};
use fairy::piece::{Type::*, *};
use fairy::player::{Player, Player::*};
use fairy::tablebase::*;
use fairy::tablebase::{Tablebase, generate_tablebase};
use fairy::timer::Timer;
use fairy::{nn_ai, nn_tablebase};
use log::info;
use std::env;
use std::fs;
use std::io::{BufRead, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const DEFAULT_PLAY_ROLLOUTS: NonZeroUsize = NonZeroUsize::new(100).unwrap();
const DEFAULT_PLAY_EXPLORATION: f32 = 1.0;
const DEFAULT_LOG_FILTER: &str = "warn,fairy=info";

#[cfg(target_os = "macos")]
const DEVICE_HELP: &str = "Compute device (cpu, flex, metal)";
#[cfg(not(target_os = "macos"))]
const DEVICE_HELP: &str = "Compute device (cpu, flex, cuda, cuda:<N>)";

#[cfg(target_os = "macos")]
const PLAY_DEVICE_HELP: &str =
    "Compute device for NN inference (cpu, flex, metal) [default: metal]";
#[cfg(not(target_os = "macos"))]
const PLAY_DEVICE_HELP: &str =
    "Compute device for NN inference (cpu, flex, cuda, cuda:<N>) [default: cuda:0]";

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum PlaySide {
    White,
    Black,
}

impl From<PlaySide> for Player {
    fn from(side: PlaySide) -> Self {
        match side {
            PlaySide::White => White,
            PlaySide::Black => Black,
        }
    }
}

enum Opponent<const W: usize, const H: usize> {
    Human,
    Cpu {
        side: Player,
        tablebase: Tablebase<W, H>,
    },
    Nn {
        side: Player,
        player: NnPlayer<W, H>,
    },
}

fn play_tablebase() -> Tablebase<6, 6> {
    let mut all_pieces = Vec::new();
    for ty in [Pawn, Knight, Rook, Queen] {
        for pl in [White, Black] {
            all_pieces.push(Piece::new(pl, ty));
        }
    }
    let wk = Piece::new(White, King);
    let bk = Piece::new(Black, King);
    let mut sets = vec![];
    for p in &all_pieces {
        sets.push(PieceSet::new(&[wk, bk, *p]));
    }
    generate_tablebase(&sets)
}

fn format_move(m: Move) -> String {
    format!("{} {} -> {} {}", m.from.x, m.from.y, m.to.x, m.to.y)
}

fn format_nn_move(nn_move: NnMove, elapsed: Duration) -> String {
    format!(
        "NN played {} (eval {:+.2}, visits {}/{}, {:.2}s)",
        format_move(nn_move.mv),
        nn_move.value,
        nn_move.visits,
        nn_move.total_visits,
        elapsed.as_secs_f64()
    )
}

fn read_move(line: &str) -> Option<Move> {
    let split: Vec<_> = line.split_whitespace().collect();
    if split.len() != 4 {
        return None;
    }
    let a = split[0].parse::<i8>().ok()?;
    let b = split[1].parse::<i8>().ok()?;
    let c = split[2].parse::<i8>().ok()?;
    let d = split[3].parse::<i8>().ok()?;
    Some(Move {
        from: Coord::new(a, b),
        to: Coord::new(c, d),
    })
}

fn write_board(board: &impl Board, output: &mut impl Write) -> std::io::Result<()> {
    writeln!(output, "------------")?;
    writeln!(output)?;
    write!(output, "  ")?;
    for x in 0..board.width() {
        write!(output, "{x}")?;
    }
    writeln!(output)?;
    writeln!(output)?;
    for y in (0..board.height()).rev() {
        write!(output, "{y} ")?;
        for x in 0..board.width() {
            write!(
                output,
                "{}",
                match board.get(Coord::new(x, y)) {
                    None => '.',
                    Some(p) => p.char(),
                }
            )?;
        }
        writeln!(output, " {y}")?;
    }
    writeln!(output)?;
    write!(output, "  ")?;
    for x in 0..board.width() {
        write!(output, "{x}")?;
    }
    writeln!(output)?;
    writeln!(output)?;
    Ok(())
}

fn play_game_with_io<const W: usize, const H: usize>(
    mut game: GameState<W, H>,
    opponent: Opponent<W, H>,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> std::io::Result<()> {
    loop {
        write_board(game.board(), output)?;
        if let Some(term) = game.termination() {
            match term {
                GameTermination::Win(winner) => writeln!(output, "{winner:?} wins!")?,
                GameTermination::Draw(DrawReason::Stalemate) => {
                    writeln!(output, "Draw (stalemate)!")?
                }
                GameTermination::Draw(DrawReason::Repetition) => {
                    writeln!(output, "Draw (repetition)!")?
                }
                GameTermination::Draw(DrawReason::MoveLimit) => {
                    writeln!(output, "Draw (move limit reached)!")?
                }
            }
            break;
        }

        let player = game.player();
        writeln!(output, "{player:?} turn")?;
        match &opponent {
            Opponent::Cpu { side, tablebase } if *side == player => {
                let board = game.board();
                let mut num_pieces = 0;
                board.foreach_piece(|_, _| num_pieces += 1);

                let m = if num_pieces > 3 {
                    use rand::Rng;
                    writeln!(output, "randomly moving")?;
                    let all = all_legal_moves(board, player);
                    all[rand::thread_rng().gen_range(0..all.len())]
                } else {
                    let (m, depth, move_type) = tablebase.result_for_real_board(player, board);
                    match move_type {
                        TBMoveType::Win => {
                            writeln!(output, "{depth} moves until checkmating player")?
                        }
                        TBMoveType::Lose => writeln!(
                            output,
                            "{depth} moves until checkmated by player (optimally)"
                        )?,
                        TBMoveType::Draw => {
                            writeln!(output, "moving to known safe drawn position")?
                        }
                    }
                    m
                };
                writeln!(output, "CPU played {}", format_move(m))?;
                game.make_move(m);
            }
            Opponent::Nn { side, player: nn } if *side == player => {
                let start = Instant::now();
                let nn_move = nn
                    .select_move(&mut game)
                    .expect("non-terminal position must yield an NN move");
                writeln!(output, "{}", format_nn_move(nn_move, start.elapsed()))?;
                game.make_move(nn_move.mv);
            }
            Opponent::Human | Opponent::Cpu { .. } | Opponent::Nn { .. } => {
                write!(output, "> ")?;
                output.flush()?;

                let mut buf = String::new();
                let bytes_read = input.read_line(&mut buf)?;

                let line = buf.trim();
                if bytes_read == 0 || line == "exit" {
                    break;
                } else if line == "help" {
                    writeln!(output, "exit")?;
                    writeln!(output, "help")?;
                    writeln!(output, "x_from y_from x_to y_to")?;
                } else if let Some(m) = read_move(line) {
                    let all_moves = all_legal_moves(game.board(), player);
                    if all_moves.contains(&m) {
                        game.make_move(m);
                    } else {
                        writeln!(output, "invalid move")?;
                    }
                } else {
                    writeln!(output, "invalid input (try \"help\")")?;
                }
            }
        }
    }
    Ok(())
}

fn play_game(args: PlayArgs) -> std::io::Result<()> {
    let opponent = args.into_opponent()?;
    let game = GameState::new(presets::los_alamos(), White);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut input = stdin.lock();
    let mut output = stdout.lock();
    play_game_with_io(game, opponent, &mut input, &mut output)
}

fn run_perft() {
    use fairy::perft::{Position, perft};
    println!(
        "perft(4): {}",
        perft(
            &Position {
                board: presets::classical(),
                player: White
            },
            4
        )
    );
}

fn tablebase<const N: usize, const M: usize>(parallel: Option<usize>, num_pieces: usize) {
    assert!(num_pieces >= 1);
    assert!(num_pieces <= 5);

    let mut all_pieces = Vec::new();
    for ty in [Pawn, Knight, Bishop, Rook, Queen] {
        for pl in [White, Black] {
            all_pieces.push(Piece::new(pl, ty));
        }
    }
    let wk = Piece::new(White, King);
    let bk = Piece::new(Black, King);
    let mut sets = vec![vec![wk, bk]];
    for _ in 2..num_pieces {
        let copy = sets;
        sets = Vec::new();
        for c in copy {
            for p in &all_pieces {
                let mut clone = c.clone();
                clone.push(*p);
                sets.push(clone);
            }
        }
    }
    let piece_sets = sets
        .into_iter()
        .map(|v| PieceSet::new(&v))
        .collect::<Vec<_>>();
    let tablebase = if parallel.is_some() {
        generate_tablebase_parallel::<N, M>(&piece_sets, parallel)
    } else {
        generate_tablebase(&piece_sets)
    };
    tablebase.dump_stats();
    if let Ok(home) = env::var("HOME") {
        let buf = tablebase.serialize();
        let mut path = PathBuf::new();
        path.push(home);
        path.push("tb");
        info!("writing tablebase to {:?}", path);
        let timer = Timer::new();
        fs::write(path, buf).unwrap();
        info!("writing took {:?}", timer.elapsed());
    }
}

fn parse_positive_even_usize(s: &str) -> Result<usize, String> {
    let n: usize = s.parse().map_err(|e| format!("{e}"))?;
    if n == 0 || !n.is_multiple_of(2) {
        return Err(format!("must be positive and even, got {n}"));
    }
    Ok(n)
}

fn parse_non_negative_finite_f32(s: &str) -> Result<f32, String> {
    let x: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if !x.is_finite() || x < 0.0 {
        return Err(format!("must be finite and >= 0.0, got {x}"));
    }
    Ok(x)
}

fn parse_full_search_prob(s: &str) -> Result<f64, String> {
    let p: f64 = s.parse().map_err(|e| format!("{e}"))?;
    if !p.is_finite() || p <= 0.0 || p > 1.0 {
        return Err(format!("must be finite and in (0.0, 1.0], got {p}"));
    }
    Ok(p)
}

#[derive(Args, Debug, Default)]
struct NnBodyArgs {
    #[arg(
        long,
        help = "Number of convolutional filters in the NN body [default: 32]"
    )]
    body_num_filters: Option<NonZeroUsize>,
    #[arg(long, help = "Number of residual blocks in the NN body [default: 3]")]
    body_num_res_blocks: Option<usize>,
}

#[derive(Args, Debug, Default)]
struct NnValueHeadArgs {
    #[arg(
        long,
        help = "Number of convolutional filters in the NN value head [default: 4]"
    )]
    value_head_num_filters: Option<NonZeroUsize>,
    #[arg(long, help = "Hidden layer size in the NN value head [default: 64]")]
    value_head_hidden_layer_size: Option<NonZeroUsize>,
}

#[derive(Args, Debug, Default)]
struct NnPolicyHeadArgs {
    #[arg(
        long,
        help = "Number of convolutional filters in the NN policy head [default: 8]"
    )]
    policy_head_num_filters: Option<NonZeroUsize>,
}

#[derive(Args, Debug, Default)]
struct NnArgs {
    #[command(flatten)]
    body: NnBodyArgs,
    #[command(flatten)]
    value_head: NnValueHeadArgs,
    #[command(flatten)]
    policy_head: NnPolicyHeadArgs,
}

impl NnArgs {
    fn to_overrides(&self) -> NNConfigOverrides {
        NNConfigOverrides {
            body_num_filters: self.body.body_num_filters,
            body_num_res_blocks: self.body.body_num_res_blocks,
            value_head_num_filters: self.value_head.value_head_num_filters,
            value_head_hidden_layer_size: self.value_head.value_head_hidden_layer_size,
            policy_head_num_filters: self.policy_head.policy_head_num_filters,
        }
    }
}

#[derive(Args, Debug)]
struct NnAiArgs {
    #[arg(long = "load-vars", help = "load vars from file")]
    load_vars_path: Option<PathBuf>,
    #[arg(long = "save-vars", help = "save vars to file")]
    save_vars_path: Option<PathBuf>,
    #[arg(long = "stats", help = "write stats to file")]
    stats_path: Option<PathBuf>,
    #[arg(long, default_value = "50000")]
    epochs: usize,
    #[arg(long, default_value = "0.001")]
    learning_rate: f64,
    #[arg(long, default_value = "1.0")]
    exploration_factor: f32,
    #[arg(long, default_value = "50")]
    num_games_per_epoch: usize,
    #[arg(
        long,
        default_value = "100",
        help = "Full MCTS rollouts per self-play move"
    )]
    num_rollouts_per_state: NonZeroUsize,
    #[arg(
        long,
        help = "Fast MCTS rollouts for playout cap randomization (must be < --num-rollouts-per-state)"
    )]
    fast_rollouts: Option<NonZeroUsize>,
    #[arg(
        long,
        requires = "fast_rollouts",
        value_parser = parse_full_search_prob,
        help = "Probability of full search when --fast-rollouts is set [default: 0.25]"
    )]
    full_search_prob: Option<f64>,
    #[arg(long, default_value_t = nn_ai::DEFAULT_BATCH_SIZE)]
    batch_size: NonZeroUsize,
    #[arg(
        long,
        default_value_t = nn_ai::DEFAULT_TRAINING_STEPS_PER_EPOCH,
        help = "Optimizer steps per epoch at full replay buffer (scaled proportionally while filling)"
    )]
    training_steps_per_epoch: NonZeroUsize,
    #[arg(
        long,
        default_value_t = nn_ai::DEFAULT_REPLAY_BUFFER_CAPACITY,
        help = "Maximum number of training positions kept in the replay buffer"
    )]
    replay_buffer_capacity: NonZeroUsize,
    #[arg(
        long,
        default_value_t = nn_ai::DEFAULT_INFERENCE_BATCH_SIZE,
        help = "Max batch size for leaf inference"
    )]
    inference_batch_size: NonZeroUsize,
    #[arg(
        long,
        help = "Number of concurrent self-play workers [default: 2*inference-batch-size]"
    )]
    num_workers: Option<NonZeroUsize>,
    #[arg(
        long,
        default_value_t = ComputeDevice::default(),
        help = DEVICE_HELP
    )]
    device: ComputeDevice,
    #[command(flatten)]
    nn: NnArgs,
}

impl NnAiArgs {
    fn into_config(self) -> Result<nn_ai::TrainAiConfig, String> {
        let playout_cap = match (self.fast_rollouts, self.full_search_prob) {
            (None, None) => nn_ai::PlayoutCap::fixed(self.num_rollouts_per_state),
            (Some(fast_rollouts), prob) => nn_ai::PlayoutCap::randomized(
                self.num_rollouts_per_state,
                fast_rollouts,
                prob.unwrap_or(nn_ai::DEFAULT_FULL_SEARCH_PROB),
            )?,
            (None, Some(_)) => {
                return Err("--full-search-prob requires --fast-rollouts".to_string());
            }
        };
        Ok(nn_ai::TrainAiConfig {
            load_vars_path: self.load_vars_path,
            save_vars_path: self.save_vars_path,
            stats_path: self.stats_path,
            epochs: self.epochs,
            learning_rate: self.learning_rate,
            exploration_factor: self.exploration_factor,
            num_games_per_epoch: self.num_games_per_epoch,
            playout_cap,
            batch_size: self.batch_size,
            training_steps_per_epoch: self.training_steps_per_epoch,
            replay_buffer_capacity: self.replay_buffer_capacity,
            inference_batch_size: self.inference_batch_size,
            num_workers: self.num_workers,
            nn_config_overrides: self.nn.to_overrides(),
            device: self.device,
        })
    }
}

#[derive(Args, Debug, PartialEq)]
struct NnMatchArgs {
    model_a: PathBuf,
    model_b: PathBuf,
    #[arg(long, default_value = "40", value_parser = parse_positive_even_usize)]
    num_games: usize,
    #[arg(
        long,
        default_value = "100",
        help = "Default MCTS rollouts per move for both models"
    )]
    num_rollouts_per_state: NonZeroUsize,
    #[arg(
        long,
        help = "MCTS rollouts per move for model A (overrides --num-rollouts-per-state)"
    )]
    rollouts_a: Option<NonZeroUsize>,
    #[arg(
        long,
        help = "MCTS rollouts per move for model B (overrides --num-rollouts-per-state)"
    )]
    rollouts_b: Option<NonZeroUsize>,
    #[arg(long, default_value = "1.0", value_parser = parse_non_negative_finite_f32)]
    exploration_factor: f32,
    #[arg(long, default_value = "4")]
    opening_plies: usize,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(
        long,
        default_value_t = ComputeDevice::default(),
        help = DEVICE_HELP
    )]
    device: ComputeDevice,
    #[arg(
        long,
        default_value_t = nn_ai::DEFAULT_INFERENCE_BATCH_SIZE,
        help = "Max batch size for leaf inference"
    )]
    inference_batch_size: NonZeroUsize,
    #[arg(
        long,
        help = "Number of concurrent game workers [default: 2*inference-batch-size]"
    )]
    num_workers: Option<NonZeroUsize>,
}

impl NnMatchArgs {
    fn into_config(self) -> nn_ai::MatchConfig {
        nn_ai::MatchConfig {
            model_a_path: self.model_a,
            model_b_path: self.model_b,
            num_games: self.num_games,
            rollouts_a: self.rollouts_a.unwrap_or(self.num_rollouts_per_state),
            rollouts_b: self.rollouts_b.unwrap_or(self.num_rollouts_per_state),
            exploration_factor: self.exploration_factor,
            opening_plies: self.opening_plies,
            seed: self.seed,
            device: self.device,
            inference_batch_size: self.inference_batch_size,
            num_workers: self.num_workers,
        }
    }
}

#[derive(Args, Debug, Default, PartialEq)]
struct PlayArgs {
    #[arg(long = "cpu", short, group = "opponent")]
    cpu: bool,
    #[arg(long = "nn", group = "opponent")]
    nn: Option<PathBuf>,
    #[arg(
        long,
        value_enum,
        requires = "opponent",
        help = "Side played by the human [default: white]"
    )]
    side: Option<PlaySide>,
    // `conflicts_with = "cpu"` is required alongside `requires = "nn"` because clap waives
    // `requires` on a group member when another member of the exclusive `opponent` group is set.
    #[arg(
        long,
        requires = "nn",
        conflicts_with = "cpu",
        help = "Number of MCTS rollouts per move [default: 100]"
    )]
    num_rollouts_per_state: Option<NonZeroUsize>,
    #[arg(
        long,
        requires = "nn",
        conflicts_with = "cpu",
        value_parser = parse_non_negative_finite_f32,
        help = "MCTS exploration constant [default: 1.0]"
    )]
    exploration_factor: Option<f32>,
    #[arg(
        long,
        requires = "nn",
        conflicts_with = "cpu",
        help = PLAY_DEVICE_HELP
    )]
    device: Option<ComputeDevice>,
}

impl PlayArgs {
    fn into_opponent(self) -> std::io::Result<Opponent<6, 6>> {
        let ai_side = Player::from(self.side.unwrap_or(PlaySide::White)).next();
        match (self.cpu, self.nn) {
            (false, None) => Ok(Opponent::Human),
            (true, None) => Ok(Opponent::Cpu {
                side: ai_side,
                tablebase: play_tablebase(),
            }),
            (false, Some(path)) => {
                let rollouts = self.num_rollouts_per_state.unwrap_or(DEFAULT_PLAY_ROLLOUTS);
                let exploration = self.exploration_factor.unwrap_or(DEFAULT_PLAY_EXPLORATION);
                let device = self.device.unwrap_or_default();
                let player = NnPlayer::<6, 6>::load(&path, rollouts, exploration, device)
                    .map_err(std::io::Error::other)?;
                info!(
                    "loaded NN from {:?} on device {} with config {:?} (rollouts={}, exploration={})",
                    path,
                    device,
                    player.config(),
                    rollouts,
                    exploration
                );
                Ok(Opponent::Nn {
                    side: ai_side,
                    player,
                })
            }
            (true, Some(_)) => unreachable!("clap group \"opponent\" prevents both --cpu and --nn"),
        }
    }
}

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Tablebase {
        #[arg(long, short, default_value = "3")]
        num_pieces: usize,
        #[arg(long, short)]
        parallel: Option<usize>,
    },
    Perft,
    NnTablebasePolicy {
        #[arg(
            long,
            default_value_t = ComputeDevice::default(),
            help = DEVICE_HELP
        )]
        device: ComputeDevice,
        #[command(flatten)]
        body: NnBodyArgs,
        #[command(flatten)]
        policy_head: NnPolicyHeadArgs,
    },
    NnTablebaseValue {
        #[arg(
            long,
            default_value_t = ComputeDevice::default(),
            help = DEVICE_HELP
        )]
        device: ComputeDevice,
        #[command(flatten)]
        body: NnBodyArgs,
        #[command(flatten)]
        value_head: NnValueHeadArgs,
    },
    NnAi(NnAiArgs),
    NnMatch(NnMatchArgs),
    Play(PlayArgs),
}

fn main() -> std::io::Result<()> {
    use env_logger::{Builder, Env};
    Builder::from_env(Env::default().default_filter_or(DEFAULT_LOG_FILTER)).init();

    use Command::*;
    match Cli::parse().command {
        Tablebase {
            num_pieces,
            parallel,
        } => tablebase::<6, 6>(parallel, num_pieces),
        Perft => run_perft(),
        NnTablebasePolicy {
            device,
            body,
            policy_head,
        } => {
            let nn_config = NNConfigOverrides {
                body_num_filters: body.body_num_filters,
                body_num_res_blocks: body.body_num_res_blocks,
                policy_head_num_filters: policy_head.policy_head_num_filters,
                ..NNConfigOverrides::default()
            }
            .resolve_default();
            nn_tablebase::train_nn_tablebase_policy::<6, 6>(500, 500, 500, nn_config, device);
        }
        NnTablebaseValue {
            device,
            body,
            value_head,
        } => {
            let nn_config = NNConfigOverrides {
                body_num_filters: body.body_num_filters,
                body_num_res_blocks: body.body_num_res_blocks,
                value_head_num_filters: value_head.value_head_num_filters,
                value_head_hidden_layer_size: value_head.value_head_hidden_layer_size,
                ..NNConfigOverrides::default()
            }
            .resolve_default();
            nn_tablebase::train_nn_tablebase_value::<6, 6>(500, 500, 500, nn_config, device);
        }
        NnAi(args) => nn_ai::train_ai(args.into_config().map_err(std::io::Error::other)?),
        NnMatch(args) => nn_ai::play_match(args.into_config()),
        Play(args) => play_game(args)?,
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    const ACTIVE_GPU_ARG: &str = "metal";
    #[cfg(not(target_os = "macos"))]
    const ACTIVE_GPU_ARG: &str = "cuda";

    #[cfg(target_os = "macos")]
    const CUSTOM_GPU_ARG: &str = "metal";
    #[cfg(not(target_os = "macos"))]
    const CUSTOM_GPU_ARG: &str = "cuda:1";

    #[cfg(target_os = "macos")]
    const CUSTOM_GPU_DEVICE: ComputeDevice = ComputeDevice::Metal;
    #[cfg(not(target_os = "macos"))]
    const CUSTOM_GPU_DEVICE: ComputeDevice = ComputeDevice::Cuda(1);

    #[test]
    fn test_nn_ai_cli_parsing() {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let parse = |extra: &[&str]| {
            Cli::try_parse_from(["fairy", "nn-ai"].into_iter().chain(extra.iter().copied()))
        };
        let parse_config = |extra: &[&str]| match parse(extra).unwrap().command {
            Command::NnAi(args) => args.into_config(),
            _ => panic!("expected NnAi command"),
        };

        let defaults = parse_config(&[]).unwrap();
        assert_eq!(defaults.playout_cap, nn_ai::PlayoutCap::fixed(nz(100)));
        assert_eq!(defaults.batch_size, nn_ai::DEFAULT_BATCH_SIZE);
        assert_eq!(
            defaults.training_steps_per_epoch,
            nn_ai::DEFAULT_TRAINING_STEPS_PER_EPOCH
        );
        assert_eq!(
            defaults.replay_buffer_capacity,
            nn_ai::DEFAULT_REPLAY_BUFFER_CAPACITY
        );
        assert_eq!(defaults.replay_buffer_capacity.get(), 100_000);
        assert_eq!(
            defaults.inference_batch_size,
            nn_ai::DEFAULT_INFERENCE_BATCH_SIZE
        );
        assert_eq!(defaults.num_workers, None);
        assert_eq!(defaults.device, ComputeDevice::default());
        assert_eq!(
            parse_config(&["--device", "cpu"]).unwrap().device,
            ComputeDevice::Cpu
        );

        let custom = parse_config(&[
            "--num-rollouts-per-state",
            "50",
            "--batch-size",
            "32",
            "--training-steps-per-epoch",
            "16",
            "--replay-buffer-capacity",
            "25000",
            "--inference-batch-size",
            "64",
            "--num-workers",
            "8",
            "--device",
            CUSTOM_GPU_ARG,
        ])
        .unwrap();
        assert_eq!(custom.playout_cap, nn_ai::PlayoutCap::fixed(nz(50)));
        assert_eq!(custom.batch_size.get(), 32);
        assert_eq!(custom.training_steps_per_epoch.get(), 16);
        assert_eq!(custom.replay_buffer_capacity.get(), 25_000);
        assert_eq!(custom.inference_batch_size.get(), 64);
        assert_eq!(custom.num_workers.map(NonZeroUsize::get), Some(8));
        assert_eq!(custom.device, CUSTOM_GPU_DEVICE);

        let randomized_default_prob = parse_config(&["--fast-rollouts", "20"]).unwrap();
        assert_eq!(
            randomized_default_prob.playout_cap,
            nn_ai::PlayoutCap::randomized(nz(100), nz(20), nn_ai::DEFAULT_FULL_SEARCH_PROB)
                .unwrap()
        );

        let randomized_custom = parse_config(&[
            "--num-rollouts-per-state",
            "80",
            "--fast-rollouts",
            "16",
            "--full-search-prob",
            "0.5",
        ])
        .unwrap();
        assert_eq!(
            randomized_custom.playout_cap,
            nn_ai::PlayoutCap::randomized(nz(80), nz(16), 0.5).unwrap()
        );

        let randomized_prob_one =
            parse_config(&["--fast-rollouts", "20", "--full-search-prob", "1.0"]).unwrap();
        assert_eq!(
            randomized_prob_one.playout_cap,
            nn_ai::PlayoutCap::randomized(nz(100), nz(20), 1.0).unwrap()
        );

        for invalid in [
            &["--num-rollouts-per-state", "0"][..],
            &["--fast-rollouts", "0"],
            &["--full-search-prob", "0.25"],
            &["--fast-rollouts", "20", "--full-search-prob", "0.0"],
            &["--fast-rollouts", "20", "--full-search-prob=-0.1"],
            &["--fast-rollouts", "20", "--full-search-prob", "1.5"],
            &["--fast-rollouts", "20", "--full-search-prob", "NaN"],
            &["--fast-rollouts", "20", "--full-search-prob", "inf"],
            &["--fast-rollouts", "20", "--full-search-prob=-inf"],
            &["--batch-size", "0"],
            &["--batch-size=-1"],
            &["--training-steps-per-epoch", "0"],
            &["--training-steps-per-epoch=-1"],
            &["--replay-buffer-capacity", "0"],
            &["--replay-buffer-capacity=-1"],
            &["--inference-batch-size", "0"],
            &["--inference-batch-size=-1"],
            &["--num-workers", "0"],
            &["--num-workers=-1"],
        ] {
            assert!(parse(invalid).is_err(), "expected failure for {invalid:?}");
        }

        for invalid_combo in [
            &["--num-rollouts-per-state", "50", "--fast-rollouts", "50"][..],
            &["--num-rollouts-per-state", "50", "--fast-rollouts", "60"],
        ] {
            assert!(
                parse_config(invalid_combo).is_err(),
                "expected config error for {invalid_combo:?}"
            );
        }
    }

    #[test]
    fn test_nn_match_cli_parsing() {
        let parse = |extra: &[&str]| {
            Cli::try_parse_from(
                ["fairy", "nn-match", "a.bpk", "b.bpk"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };
        let parse_config = |extra: &[&str]| match parse(extra).unwrap().command {
            Command::NnMatch(args) => args.into_config(),
            _ => panic!("expected NnMatch command"),
        };

        let defaults = parse_config(&[]);
        assert_eq!(defaults.model_a_path, PathBuf::from("a.bpk"));
        assert_eq!(defaults.model_b_path, PathBuf::from("b.bpk"));
        assert_eq!(defaults.num_games, 40);
        assert_eq!(defaults.rollouts_a.get(), 100);
        assert_eq!(defaults.rollouts_b.get(), 100);
        assert_eq!(defaults.exploration_factor, 1.0);
        assert_eq!(defaults.opening_plies, 4);
        assert_eq!(defaults.seed, None);
        assert_eq!(defaults.device, ComputeDevice::default());
        assert_eq!(
            defaults.inference_batch_size,
            nn_ai::DEFAULT_INFERENCE_BATCH_SIZE
        );
        assert_eq!(defaults.num_workers, None);

        let custom = parse_config(&[
            "--num-games",
            "10",
            "--num-rollouts-per-state",
            "25",
            "--exploration-factor",
            "0.0",
            "--opening-plies",
            "0",
            "--seed",
            "99",
            "--device",
            CUSTOM_GPU_ARG,
            "--inference-batch-size",
            "64",
            "--num-workers",
            "16",
        ]);
        assert_eq!(custom.num_games, 10);
        assert_eq!(custom.rollouts_a.get(), 25);
        assert_eq!(custom.rollouts_b.get(), 25);
        assert_eq!(custom.exploration_factor, 0.0);
        assert_eq!(custom.opening_plies, 0);
        assert_eq!(custom.seed, Some(99));
        assert_eq!(custom.device, CUSTOM_GPU_DEVICE);
        assert_eq!(custom.inference_batch_size.get(), 64);
        assert_eq!(custom.num_workers.map(NonZeroUsize::get), Some(16));

        for (extra, want_a, want_b) in [
            (&[][..], 100, 100),
            (&["--num-rollouts-per-state", "25"], 25, 25),
            (&["--rollouts-a", "25", "--rollouts-b", "400"], 25, 400),
            (&["--rollouts-a", "400"], 400, 100),
            (&["--rollouts-b", "50"], 100, 50),
            (
                &["--num-rollouts-per-state", "200", "--rollouts-a", "50"],
                50,
                200,
            ),
            (
                &["--num-rollouts-per-state", "200", "--rollouts-b", "50"],
                200,
                50,
            ),
            (
                &[
                    "--num-rollouts-per-state",
                    "200",
                    "--rollouts-a",
                    "50",
                    "--rollouts-b",
                    "75",
                ],
                50,
                75,
            ),
        ] {
            let config = parse_config(extra);
            assert_eq!(
                (config.rollouts_a.get(), config.rollouts_b.get()),
                (want_a, want_b),
                "unexpected rollouts for {extra:?}"
            );
        }

        for invalid in [
            &["--num-games", "0"][..],
            &["--num-games", "3"],
            &["--num-rollouts-per-state", "0"],
            &["--rollouts-a", "0"],
            &["--rollouts-b", "0"],
            &["--rollouts-a=-1"],
            &["--rollouts-b=-1"],
            &["--exploration-factor=-0.1"],
            &["--exploration-factor=NaN"],
            &["--exploration-factor=inf"],
            &["--body-num-filters", "64"],
            &["--device", "gpu"],
            &["--inference-batch-size", "0"],
            &["--inference-batch-size=-1"],
            &["--num-workers", "0"],
            &["--num-workers=-1"],
        ] {
            assert!(parse(invalid).is_err(), "expected failure for {invalid:?}");
        }
    }

    #[test]
    fn test_nn_arch_cli_parsing() {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let parse_sub = |sub: &str, extra: &[&str]| {
            Cli::try_parse_from(["fairy", sub].into_iter().chain(extra.iter().copied()))
        };

        // nn-ai: omitted flags stay None and device defaults to platform GPU.
        let Command::NnAi(args) = parse_sub("nn-ai", &[]).unwrap().command else {
            panic!("expected NnAi command");
        };
        assert_eq!(args.nn.to_overrides(), NNConfigOverrides::default());
        assert_eq!(args.device, ComputeDevice::default());

        // nn-ai: custom flags including --body-num-res-blocks 0 and --device.
        let Command::NnAi(args) = parse_sub(
            "nn-ai",
            &[
                "--body-num-filters",
                "64",
                "--body-num-res-blocks",
                "0",
                "--value-head-num-filters",
                "2",
                "--value-head-hidden-layer-size",
                "128",
                "--policy-head-num-filters",
                "16",
                "--device",
                ACTIVE_GPU_ARG,
            ],
        )
        .unwrap()
        .command
        else {
            panic!("expected NnAi command");
        };
        assert_eq!(
            args.nn.to_overrides(),
            NNConfigOverrides {
                body_num_filters: Some(nz(64)),
                body_num_res_blocks: Some(0),
                value_head_num_filters: Some(nz(2)),
                value_head_hidden_layer_size: Some(nz(128)),
                policy_head_num_filters: Some(nz(16)),
            }
        );
        assert_eq!(args.device, ComputeDevice::default());

        // nn-ai: reject 0 for positive dims, negative values, and invalid --device values.
        for invalid in [
            &["--body-num-filters", "0"][..],
            &["--value-head-num-filters", "0"],
            &["--value-head-hidden-layer-size", "0"],
            &["--policy-head-num-filters", "0"],
            &["--body-num-filters=-1"],
            &["--body-num-res-blocks=-1"],
            &["--value-head-num-filters=-1"],
            &["--value-head-hidden-layer-size=-1"],
            &["--policy-head-num-filters=-1"],
            &["--device", "wgpu"],
        ] {
            assert!(
                parse_sub("nn-ai", invalid).is_err(),
                "expected nn-ai failure for {invalid:?}"
            );
        }

        // nn-tablebase-policy: defaults device to platform GPU, accepts body + policy + device, rejects value-head.
        let Command::NnTablebasePolicy { device, .. } =
            parse_sub("nn-tablebase-policy", &[]).unwrap().command
        else {
            panic!("expected NnTablebasePolicy command");
        };
        assert_eq!(device, ComputeDevice::default());

        let Command::NnTablebasePolicy {
            device,
            body,
            policy_head,
        } = parse_sub(
            "nn-tablebase-policy",
            &[
                "--device",
                CUSTOM_GPU_ARG,
                "--body-num-filters",
                "48",
                "--body-num-res-blocks",
                "2",
                "--policy-head-num-filters",
                "12",
            ],
        )
        .unwrap()
        .command
        else {
            panic!("expected NnTablebasePolicy command");
        };
        assert_eq!(device, CUSTOM_GPU_DEVICE);
        assert_eq!(body.body_num_filters, Some(nz(48)));
        assert_eq!(body.body_num_res_blocks, Some(2));
        assert_eq!(policy_head.policy_head_num_filters, Some(nz(12)));

        for invalid in [
            &["--value-head-num-filters", "4"][..],
            &["--value-head-hidden-layer-size", "64"],
            &["--device", "cuda:"],
        ] {
            assert!(
                parse_sub("nn-tablebase-policy", invalid).is_err(),
                "expected nn-tablebase-policy failure for {invalid:?}"
            );
        }

        // nn-tablebase-value: defaults device to platform GPU, accepts body + value + device, rejects policy-head.
        let Command::NnTablebaseValue { device, .. } =
            parse_sub("nn-tablebase-value", &[]).unwrap().command
        else {
            panic!("expected NnTablebaseValue command");
        };
        assert_eq!(device, ComputeDevice::default());

        let Command::NnTablebaseValue {
            device,
            body,
            value_head,
        } = parse_sub(
            "nn-tablebase-value",
            &[
                "--device",
                "flex",
                "--body-num-filters",
                "16",
                "--body-num-res-blocks",
                "0",
                "--value-head-num-filters",
                "6",
                "--value-head-hidden-layer-size",
                "32",
            ],
        )
        .unwrap()
        .command
        else {
            panic!("expected NnTablebaseValue command");
        };
        assert_eq!(device, ComputeDevice::Cpu);
        assert_eq!(body.body_num_filters, Some(nz(16)));
        assert_eq!(body.body_num_res_blocks, Some(0));
        assert_eq!(value_head.value_head_num_filters, Some(nz(6)));
        assert_eq!(value_head.value_head_hidden_layer_size, Some(nz(32)));

        for invalid in [
            &["--policy-head-num-filters", "8"][..],
            &["--device", "cuda:"],
        ] {
            assert!(
                parse_sub("nn-tablebase-value", invalid).is_err(),
                "expected nn-tablebase-value failure for {invalid:?}"
            );
        }
    }

    #[test]
    fn test_play_cli_parsing() {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let parse = |extra: &[&str]| {
            Cli::try_parse_from(["fairy", "play"].into_iter().chain(extra.iter().copied()))
        };
        let parse_play = |extra: &[&str]| match parse(extra).unwrap().command {
            Command::Play(args) => args,
            _ => panic!("expected Play command"),
        };

        assert_eq!(parse_play(&[]), PlayArgs::default());
        for flag in ["--cpu", "-c"] {
            assert_eq!(
                parse_play(&[flag]),
                PlayArgs {
                    cpu: true,
                    ..PlayArgs::default()
                }
            );
        }
        assert_eq!(
            parse_play(&["--cpu", "--side", "black"]),
            PlayArgs {
                cpu: true,
                side: Some(PlaySide::Black),
                ..PlayArgs::default()
            }
        );
        assert_eq!(
            parse_play(&["--nn", "model.bpk"]),
            PlayArgs {
                nn: Some(PathBuf::from("model.bpk")),
                ..PlayArgs::default()
            }
        );
        assert_eq!(
            parse_play(&[
                "--nn",
                "model.bpk",
                "--side",
                "black",
                "--num-rollouts-per-state",
                "25",
                "--exploration-factor",
                "0.0",
                "--device",
                CUSTOM_GPU_ARG,
            ]),
            PlayArgs {
                cpu: false,
                nn: Some(PathBuf::from("model.bpk")),
                side: Some(PlaySide::Black),
                num_rollouts_per_state: Some(nz(25)),
                exploration_factor: Some(0.0),
                device: Some(CUSTOM_GPU_DEVICE),
            }
        );

        for invalid in [
            &["--cpu", "--nn", "m.bpk"][..],
            &["-c", "--nn", "m.bpk"],
            &["--side", "black"],
            &["--side", "white"],
            &["--num-rollouts-per-state", "10"],
            &["--exploration-factor", "0.5"],
            &["--device", ACTIVE_GPU_ARG],
            &["--device", "cpu"],
            &["--cpu", "--num-rollouts-per-state", "10"],
            &["--cpu", "--exploration-factor", "0.5"],
            &["--cpu", "--device", ACTIVE_GPU_ARG],
            &["--cpu", "--device", "cpu"],
            &["--nn", "m.bpk", "--num-rollouts-per-state", "0"],
            &["--nn", "m.bpk", "--exploration-factor=-0.1"],
            &["--nn", "m.bpk", "--exploration-factor=NaN"],
            &["--nn", "m.bpk", "--exploration-factor=inf"],
            &["--nn", "m.bpk", "--device", "gpu"],
            &["--cpu", "--side", "red"],
            &["--nn", "m.bpk", "--side", "red"],
        ] {
            assert!(parse(invalid).is_err(), "expected failure for {invalid:?}");
        }
    }

    #[test]
    fn test_play_game_with_io() {
        use fairy::board::BoardSquare;
        use std::io::Cursor;

        let board_3x3 = BoardSquare::<3, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(White, King)),
            (Coord::new(2, 2), Piece::new(Black, King)),
        ]);

        // Opponent::Human: invalid input, help, illegal move, legal move, then exit.
        let mut out = Vec::new();
        let mut input = Cursor::new("bogus\nhelp\n0 0 2 2\n0 0 1 0\nexit\n");
        play_game_with_io(
            GameState::new(board_3x3.clone(), White),
            Opponent::Human,
            &mut input,
            &mut out,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("invalid input (try \"help\")"), "{text}");
        assert!(text.contains("x_from y_from x_to y_to"), "{text}");
        assert!(text.contains("invalid move"), "{text}");
        assert!(text.contains("Black turn"), "{text}");

        // Opponent::Human: EOF ends immediately without error.
        let mut out = Vec::new();
        let mut input = Cursor::new("");
        play_game_with_io(
            GameState::new(board_3x3, White),
            Opponent::Human,
            &mut input,
            &mut out,
        )
        .unwrap();
        assert!(String::from_utf8(out).unwrap().contains("White turn"));

        // Opponent::Human: stalemate draw after White's forced pawn push on 1x5.
        let mut out = Vec::new();
        let mut input = Cursor::new("0 1 0 2\n");
        let stalemate_board = BoardSquare::<1, 5>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(White, King)),
            (Coord::new(0, 1), Piece::new(White, Pawn)),
            (Coord::new(0, 3), Piece::new(Black, Pawn)),
            (Coord::new(0, 4), Piece::new(Black, King)),
        ]);
        play_game_with_io(
            GameState::new(stalemate_board, White),
            Opponent::Human,
            &mut input,
            &mut out,
        )
        .unwrap();
        assert!(
            String::from_utf8(out)
                .unwrap()
                .contains("Draw (stalemate)!")
        );

        // Opponent::Human: repetition draw on 1x6 forced-cycle board.
        let mut out = Vec::new();
        let mut input = Cursor::new("0 0 0 1\n0 5 0 4\n0 1 0 0\n0 4 0 5\n");
        let cycle_board = BoardSquare::<1, 6>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(White, King)),
            (Coord::new(0, 2), Piece::new(White, Knight)),
            (Coord::new(0, 3), Piece::new(Black, Knight)),
            (Coord::new(0, 5), Piece::new(Black, King)),
        ]);
        play_game_with_io(
            GameState::new(cycle_board, White),
            Opponent::Human,
            &mut input,
            &mut out,
        )
        .unwrap();
        assert!(
            String::from_utf8(out)
                .unwrap()
                .contains("Draw (repetition)!")
        );

        // Opponent::Cpu with a 1x2 tablebase: AI moves first as White and wins.
        let wk = Piece::new(White, King);
        let bk = Piece::new(Black, King);
        let tb = generate_tablebase::<1, 2>(&[PieceSet::new(&[wk, bk])]);
        let capture_board =
            BoardSquare::<1, 2>::with_pieces(&[(Coord::new(0, 0), wk), (Coord::new(0, 1), bk)]);
        let mut out = Vec::new();
        let mut input = Cursor::new("");
        play_game_with_io(
            GameState::new(capture_board, White),
            Opponent::Cpu {
                side: White,
                tablebase: tb,
            },
            &mut input,
            &mut out,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("CPU played 0 0 -> 0 1"), "{text}");
        assert!(text.contains("White wins!"), "{text}");

        // NN move formatting (positive win eval and normalized +0.00 draw eval).
        assert_eq!(
            format_nn_move(
                NnMove {
                    mv: Move {
                        from: Coord::new(0, 0),
                        to: Coord::new(0, 1),
                    },
                    value: 1.0,
                    visits: 2,
                    total_visits: 2,
                },
                Duration::from_millis(150),
            ),
            "NN played 0 0 -> 0 1 (eval +1.00, visits 2/2, 0.15s)"
        );
        assert_eq!(
            format_nn_move(
                NnMove {
                    mv: Move {
                        from: Coord::new(1, 2),
                        to: Coord::new(2, 3),
                    },
                    value: 0.0,
                    visits: 3,
                    total_visits: 10,
                },
                Duration::from_millis(1234),
            ),
            "NN played 1 2 -> 2 3 (eval +0.00, visits 3/10, 1.23s)"
        );

        // Missing checkpoint returns io::Error from PlayArgs::into_opponent.
        let missing =
            std::env::temp_dir().join(format!("fairy_play_missing_{}.bpk", std::process::id()));
        let err = PlayArgs {
            nn: Some(missing),
            device: Some(ComputeDevice::Cpu),
            ..PlayArgs::default()
        }
        .into_opponent();
        assert!(err.is_err());
    }

    #[test]
    fn test_default_log_filter() {
        use log::{Level, Log, Metadata};

        let logger = env_logger::Builder::new()
            .parse_filters(DEFAULT_LOG_FILTER)
            .build();
        let enabled = |level, target| {
            logger.enabled(&Metadata::builder().level(level).target(target).build())
        };

        assert!(enabled(Level::Info, "fairy"));
        assert!(enabled(Level::Info, "fairy::nn_ai"));
        assert!(!enabled(Level::Debug, "fairy::nn_ai"));
        assert!(!enabled(Level::Info, "pliron::pass"));
        assert!(enabled(Level::Warn, "pliron::pass"));
    }
}
