use super::game::{BoardState, all_possible_moves_idx};
use super::mcts::{MctsSearch, PlayoutCap, SearchConfig};
use crate::board::{Board, BoardSquare, Move};
use crate::coord::Coord;
use crate::nn::{NNConfig, PolicyValueNet, ResNetConfig};
use crate::piece::{Piece, Type};
use crate::player::Player;
use burn::store::BurnpackStore;
use burn::tensor::Device;
use rand::{Rng, thread_rng};
use rustc_hash::FxHashMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

pub(super) fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

pub(super) fn tiny_nn_config(filters: usize, res_blocks: usize) -> NNConfig {
    NNConfig::ResNet(ResNetConfig {
        body_num_filters: nz(filters),
        body_num_res_blocks: res_blocks,
        value_head_num_filters: nz(2),
        value_head_hidden_layer_size: nz(filters),
        policy_head_num_filters: nz(2 + res_blocks * 2),
    })
}

pub(super) fn forced_cycle_state() -> BoardState<1, 6> {
    let board = BoardSquare::<1, 6>::with_pieces(&[
        (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
        (Coord::new(0, 2), Piece::new(Player::White, Type::Knight)),
        (Coord::new(0, 3), Piece::new(Player::Black, Type::Knight)),
        (Coord::new(0, 5), Piece::new(Player::Black, Type::King)),
    ]);
    BoardState {
        board,
        player: Player::White,
    }
}

pub(super) fn opposing_kings_state<const W: usize, const H: usize>() -> BoardState<W, H> {
    BoardState {
        board: BoardSquare::<W, H>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (
                Coord::new((W - 1) as i8, (H - 1) as i8),
                Piece::new(Player::Black, Type::King),
            ),
        ]),
        player: Player::White,
    }
}

pub(super) struct TempFileGuard(pub(super) PathBuf);

impl TempFileGuard {
    pub(super) fn new_bpk(prefix: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "fairy_{prefix}_{}_{}.bpk",
            std::process::id(),
            thread_rng().r#gen::<u64>()
        )))
    }
}

impl AsRef<Path> for TempFileGuard {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(super) fn save_raw_model(model: &PolicyValueNet, p: impl AsRef<Path>) {
    let mut raw_store = BurnpackStore::from_file(p.as_ref()).overwrite(true);
    model.save_into_store(&mut raw_store).unwrap();
}

pub(super) struct TestSearch<const W: usize, const H: usize> {
    pub(super) all_possible_moves_idx: FxHashMap<Move, usize>,
    pub(super) exploration_factor: f32,
    pub(super) num_rollouts_per_state: usize,
    pub(super) model: PolicyValueNet,
    pub(super) device: Device,
}

impl<const W: usize, const H: usize> TestSearch<W, H> {
    pub(super) fn new() -> Self {
        Self::with_options(NNConfig::default(), 0.1, 50)
    }

    pub(super) fn for_testing() -> Self {
        Self::with_options(NNConfig::default(), 0.1, 10)
    }

    pub(super) fn with_rollouts(num_rollouts_per_state: usize) -> Self {
        Self::with_options(NNConfig::default(), 0.1, num_rollouts_per_state)
    }

    pub(super) fn with_config(nn_config: NNConfig) -> Self {
        Self::with_options(nn_config, 0.1, 10)
    }

    pub(super) fn with_options(
        nn_config: NNConfig,
        exploration_factor: f32,
        num_rollouts_per_state: usize,
    ) -> Self {
        let all_possible_moves_idx = all_possible_moves_idx(W as i8, H as i8);
        let num_moves = all_possible_moves_idx.len();
        let device = Device::flex();
        let model = PolicyValueNet::new(W, H, num_moves, nn_config, &device);
        Self {
            all_possible_moves_idx,
            exploration_factor,
            num_rollouts_per_state,
            model,
            device,
        }
    }

    pub(super) fn search_config(&self) -> SearchConfig<'_> {
        SearchConfig {
            all_possible_moves_idx: &self.all_possible_moves_idx,
            exploration_factor: self.exploration_factor,
            num_rollouts_per_state: self.num_rollouts_per_state,
        }
    }

    pub(super) fn search(&self) -> MctsSearch<'_, W, H> {
        MctsSearch::direct(self.search_config(), &self.model, &self.device)
    }

    pub(super) fn playout_cap(&self) -> PlayoutCap {
        PlayoutCap::fixed(nz(self.num_rollouts_per_state))
    }
}
