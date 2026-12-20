use clap::{Args, Parser, Subcommand};
use fairy::board::{presets, Board, Move};
use fairy::coord::Coord;
use fairy::moves::all_legal_moves;
use fairy::nn::NNConfigOverrides;
use fairy::piece::{Type::*, *};
use fairy::player::Player::*;
use fairy::tablebase::*;
use fairy::tablebase::{generate_tablebase, Tablebase};
use fairy::timer::Timer;
use fairy::{nn_ai, nn_tablebase};
use log::info;
use std::env;
use std::fs;
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::PathBuf;

fn play_game(cpu_as_black: bool) -> std::io::Result<()> {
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
    let tablebase = play_tablebase();
    let mut board = presets::los_alamos();
    let mut player = White;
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
    loop {
        println!("------------");
        println!();
        print!("  ");
        for x in 0..board.width() {
            print!("{}", x);
        }
        println!();
        println!();
        for y in (0..board.height()).rev() {
            print!("{} ", y);
            for x in 0..board.width() {
                print!(
                    "{}",
                    match board.get(Coord::new(x, y)) {
                        None => '.',
                        Some(p) => p.char(),
                    }
                );
            }
            println!(" {}", y);
        }
        println!();
        print!("  ");
        for x in 0..board.width() {
            print!("{}", x);
        }
        println!();
        println!();
        if board.maybe_king_coord(player).is_none() {
            println!("{:?} wins!", player.next());
            break;
        }

        println!("{:?} turn", player);
        if cpu_as_black && player == Black {
            let rand_move = || {
                use rand::Rng;
                println!("randomly moving");
                let all = all_legal_moves(&board, player);
                all[rand::thread_rng().gen_range(0..all.len())]
            };
            let mut num_pieces = 0;
            board.foreach_piece(|_, _| num_pieces += 1);

            let m = if num_pieces > 3 {
                rand_move()
            } else {
                let (m, depth, move_type) = tablebase.result_for_real_board(player, &board);
                match move_type {
                    TBMoveType::Win => println!("{} moves until checkmating player", depth),
                    TBMoveType::Lose => {
                        println!("{} moves until checkmated by player (optimally)", depth)
                    }
                    TBMoveType::Draw => println!("moving to known safe drawn position"),
                }
                m
            };
            println!("CPU made {:?}", m);
            board.make_move(m);
            player = player.next();
        } else {
            print!("> ");
            std::io::stdout().flush()?;

            let mut buf = Default::default();
            let bytes_read = std::io::stdin().read_line(&mut buf)?;

            let line = buf.trim();
            if bytes_read == 0 || line == "exit" {
                break;
            } else if line == "help" {
                println!("exit");
                println!("help");
                println!("x_from y_from x_to y_to");
            } else if let Some(m) = read_move(line) {
                let all_moves = all_legal_moves(&board, player);
                if all_moves.contains(&m) {
                    board.make_move(m);
                    player = player.next();
                } else {
                    println!("invalid move");
                }
            } else {
                println!("invalid input (try \"help\")");
            }
        }
    }
    Ok(())
}

fn run_perft() {
    use fairy::perft::{perft, Position};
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
        #[command(flatten)]
        body: NnBodyArgs,
        #[command(flatten)]
        policy_head: NnPolicyHeadArgs,
    },
    NnTablebaseValue {
        #[command(flatten)]
        body: NnBodyArgs,
        #[command(flatten)]
        value_head: NnValueHeadArgs,
    },
    NnAi {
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
        #[arg(long, default_value = "100")]
        num_rollouts_per_state: usize,
        #[command(flatten)]
        nn: NnArgs,
    },
    NnMatch {
        model_a: PathBuf,
        model_b: PathBuf,
        #[arg(long, default_value = "40", value_parser = parse_positive_even_usize)]
        num_games: usize,
        #[arg(long, default_value = "100")]
        num_rollouts_per_state: NonZeroUsize,
        #[arg(long, default_value = "1.0", value_parser = parse_non_negative_finite_f32)]
        exploration_factor: f32,
        #[arg(long, default_value = "4")]
        opening_plies: usize,
        #[arg(long)]
        seed: Option<u64>,
    },
    Play {
        #[arg(long = "cpu", short)]
        cpu_as_black: bool,
    },
}

fn main() -> std::io::Result<()> {
    use env_logger::{Builder, Env};
    Builder::from_env(Env::default().default_filter_or("info")).init();

    use Command::*;
    match Cli::parse().command {
        Tablebase {
            num_pieces,
            parallel,
        } => tablebase::<6, 6>(parallel, num_pieces),
        Perft => run_perft(),
        NnTablebasePolicy { body, policy_head } => {
            let nn_config = NNConfigOverrides {
                body_num_filters: body.body_num_filters,
                body_num_res_blocks: body.body_num_res_blocks,
                policy_head_num_filters: policy_head.policy_head_num_filters,
                ..NNConfigOverrides::default()
            }
            .resolve_default();
            nn_tablebase::train_nn_tablebase_policy::<6, 6>(500, 500, 500, nn_config);
        }
        NnTablebaseValue { body, value_head } => {
            let nn_config = NNConfigOverrides {
                body_num_filters: body.body_num_filters,
                body_num_res_blocks: body.body_num_res_blocks,
                value_head_num_filters: value_head.value_head_num_filters,
                value_head_hidden_layer_size: value_head.value_head_hidden_layer_size,
                ..NNConfigOverrides::default()
            }
            .resolve_default();
            nn_tablebase::train_nn_tablebase_value::<6, 6>(500, 500, 500, nn_config);
        }
        NnAi {
            load_vars_path,
            save_vars_path,
            stats_path,
            epochs,
            learning_rate,
            exploration_factor,
            num_games_per_epoch,
            num_rollouts_per_state,
            nn,
        } => nn_ai::train_ai(
            load_vars_path,
            save_vars_path,
            stats_path,
            epochs,
            learning_rate,
            exploration_factor,
            num_games_per_epoch,
            num_rollouts_per_state,
            nn.to_overrides(),
        ),
        NnMatch {
            model_a,
            model_b,
            num_games,
            num_rollouts_per_state,
            exploration_factor,
            opening_plies,
            seed,
        } => nn_ai::play_match(
            model_a,
            model_b,
            num_games,
            num_rollouts_per_state.get(),
            exploration_factor,
            opening_plies,
            seed,
        ),
        Play { cpu_as_black } => play_game(cpu_as_black)?,
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nn_match_cli_parsing() {
        let parse = |extra: &[&str]| {
            Cli::try_parse_from(
                ["fairy", "nn-match", "a.bpk", "b.bpk"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };

        let Command::NnMatch {
            model_a,
            model_b,
            num_games,
            num_rollouts_per_state,
            exploration_factor,
            opening_plies,
            seed,
        } = parse(&[]).unwrap().command
        else {
            panic!("expected NnMatch command");
        };
        assert_eq!(model_a, PathBuf::from("a.bpk"));
        assert_eq!(model_b, PathBuf::from("b.bpk"));
        assert_eq!(num_games, 40);
        assert_eq!(num_rollouts_per_state.get(), 100);
        assert_eq!(exploration_factor, 1.0);
        assert_eq!(opening_plies, 4);
        assert_eq!(seed, None);

        let Command::NnMatch {
            num_games,
            num_rollouts_per_state,
            exploration_factor,
            opening_plies,
            seed,
            ..
        } = parse(&[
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
        ])
        .unwrap()
        .command
        else {
            panic!("expected NnMatch command");
        };
        assert_eq!(num_games, 10);
        assert_eq!(num_rollouts_per_state.get(), 25);
        assert_eq!(exploration_factor, 0.0);
        assert_eq!(opening_plies, 0);
        assert_eq!(seed, Some(99));

        for invalid in [
            &["--num-games", "0"][..],
            &["--num-games", "3"],
            &["--num-rollouts-per-state", "0"],
            &["--exploration-factor=-0.1"],
            &["--exploration-factor=NaN"],
            &["--exploration-factor=inf"],
            &["--body-num-filters", "64"],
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

        // nn-ai: omitted flags stay None.
        let Command::NnAi { nn, .. } = parse_sub("nn-ai", &[]).unwrap().command else {
            panic!("expected NnAi command");
        };
        assert_eq!(nn.to_overrides(), NNConfigOverrides::default());

        // nn-ai: custom flags including --body-num-res-blocks 0.
        let Command::NnAi { nn, .. } = parse_sub(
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
            ],
        )
        .unwrap()
        .command
        else {
            panic!("expected NnAi command");
        };
        assert_eq!(
            nn.to_overrides(),
            NNConfigOverrides {
                body_num_filters: Some(nz(64)),
                body_num_res_blocks: Some(0),
                value_head_num_filters: Some(nz(2)),
                value_head_hidden_layer_size: Some(nz(128)),
                policy_head_num_filters: Some(nz(16)),
            }
        );

        // nn-ai: reject 0 for positive dims and negative values for all dims.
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
        ] {
            assert!(
                parse_sub("nn-ai", invalid).is_err(),
                "expected nn-ai failure for {invalid:?}"
            );
        }

        // nn-tablebase-policy: accepts body + policy, rejects value-head.
        let Command::NnTablebasePolicy { body, policy_head } = parse_sub(
            "nn-tablebase-policy",
            &[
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
        assert_eq!(body.body_num_filters, Some(nz(48)));
        assert_eq!(body.body_num_res_blocks, Some(2));
        assert_eq!(policy_head.policy_head_num_filters, Some(nz(12)));

        for invalid in [
            &["--value-head-num-filters", "4"][..],
            &["--value-head-hidden-layer-size", "64"],
        ] {
            assert!(
                parse_sub("nn-tablebase-policy", invalid).is_err(),
                "expected nn-tablebase-policy failure for {invalid:?}"
            );
        }

        // nn-tablebase-value: accepts body + value, rejects policy-head.
        let Command::NnTablebaseValue { body, value_head } = parse_sub(
            "nn-tablebase-value",
            &[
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
        assert_eq!(body.body_num_filters, Some(nz(16)));
        assert_eq!(body.body_num_res_blocks, Some(0));
        assert_eq!(value_head.value_head_num_filters, Some(nz(6)));
        assert_eq!(value_head.value_head_hidden_layer_size, Some(nz(32)));

        assert!(parse_sub("nn-tablebase-value", &["--policy-head-num-filters", "8"]).is_err());
    }
}
