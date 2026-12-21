use crate::board::{Board, BoardSquare, Move};
use crate::coord::Coord;
use crate::moves;
use crate::piece::Type;
use crate::player::Player;
use derive_enum::EnumFrom;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashSet;

pub(super) const MAX_DEPTH: usize = 200;

pub(super) fn all_possible_moves_idx(width: i8, height: i8) -> FxHashMap<Move, usize> {
    let offsets = {
        let mut offsets = HashSet::new();
        for ty in Type::all() {
            if ty == Type::Pawn {
                continue;
            }
            offsets.extend(ty.leaper_offsets());
            offsets.extend(ty.rider_offsets());
        }
        offsets.into_iter().collect::<Vec<_>>()
    };
    let mut moves = HashSet::new();
    for y in 0..height {
        for x in 0..width {
            let in_bounds = |c: Coord| c.x >= 0 && c.x < width && c.y >= 0 && c.y < height;
            let from = Coord::new(x, y);
            for &d in &offsets {
                let mut try_to = d + from;
                while in_bounds(try_to) {
                    moves.insert(Move { from, to: try_to });
                    try_to = try_to + d;
                }
            }
        }
    }
    let mut v = moves.into_iter().collect::<Vec<_>>();
    v.sort_by_key(|c| (c.from.x, c.from.y, c.to.x, c.to.y));
    v.into_iter().enumerate().map(|(i, m)| (m, i)).collect()
}

// Vertical reflection is self-inverse, mapping both canonical-to-actual and actual-to-canonical moves.
pub(super) fn flip_move_for_player<const H: usize>(m: Move, player: Player) -> Move {
    match player {
        Player::White => m,
        Player::Black => Move {
            from: Coord::new(m.from.x, H as i8 - 1 - m.from.y),
            to: Coord::new(m.to.x, H as i8 - 1 - m.to.y),
        },
    }
}

pub(super) fn move_probabilities<const W: usize, const H: usize>(
    logits: &[f32],
    all_possible_moves_idx: &FxHashMap<Move, usize>,
    state: &BoardState<W, H>,
) -> FxHashMap<Move, f32> {
    assert_eq!(logits.len(), all_possible_moves_idx.len());
    let legal_moves = moves::all_legal_moves(&state.board, state.player);
    let mut ret = FxHashMap::with_capacity_and_hasher(legal_moves.len(), Default::default());
    let mut max_logit = f32::NEG_INFINITY;
    for m in legal_moves {
        // all_possible_moves_idx is always indexed as if the current player is White, so flip if current player is Black
        let canonical_move = flip_move_for_player::<H>(m, state.player);
        let logit = logits[all_possible_moves_idx[&canonical_move]];
        assert!(logit.is_finite(), "non-finite policy logit: {logit}");
        max_logit = max_logit.max(logit);
        ret.insert(m, logit);
    }
    let mut total_weight = 0.0;
    for p in ret.values_mut() {
        *p = (*p - max_logit).exp();
        total_weight += *p;
    }
    for p in ret.values_mut() {
        *p /= total_weight;
    }
    ret
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DrawReason {
    MoveLimit,
    Repetition,
    Stalemate,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GameTermination {
    Win(Player),
    Draw(DrawReason),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum GameOutcome {
    Win(Player),
    Draw,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum GameResult {
    Draw,
    Loss,
}

impl GameResult {
    pub(super) fn value(self) -> f32 {
        match self {
            GameResult::Loss => -1.0,
            GameResult::Draw => 0.0,
        }
    }

    pub(super) fn outcome(self, side_to_move: Player) -> GameOutcome {
        match self {
            GameResult::Draw => GameOutcome::Draw,
            GameResult::Loss => GameOutcome::Win(side_to_move.next()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct BoardState<const W: usize, const H: usize> {
    // this is always the unflipped board
    pub(super) board: BoardSquare<W, H>,
    pub(super) player: Player,
}

impl<const W: usize, const H: usize> BoardState<W, H> {
    pub(super) fn make_move(&self, m: Move) -> Self {
        let mut clone = self.board.clone();
        clone.make_move(m);
        Self {
            board: clone,
            player: self.player.next(),
        }
    }

    fn termination(&self, visited: &FxHashSet<BoardState<W, H>>) -> Option<GameTermination> {
        // if game is too long, consider it a draw
        if visited.len() >= MAX_DEPTH {
            return Some(GameTermination::Draw(DrawReason::MoveLimit));
        }

        // if king is captured, player loses
        if self.board.maybe_king_coord(self.player).is_none() {
            return Some(GameTermination::Win(self.player.next()));
        }

        // if state has been seen this game before, consider it a draw
        if visited.contains(self) {
            return Some(GameTermination::Draw(DrawReason::Repetition));
        }

        // if player has no legal moves, consider it a draw (stalemate)
        if moves::all_legal_moves(&self.board, self.player).is_empty() {
            return Some(GameTermination::Draw(DrawReason::Stalemate));
        }

        // TODO: use tablebase
        None
    }

    pub(super) fn game_result(&self, visited: &FxHashSet<BoardState<W, H>>) -> Option<GameResult> {
        self.termination(visited).map(|term| match term {
            GameTermination::Win(winner) => {
                debug_assert_eq!(winner, self.player.next());
                GameResult::Loss
            }
            GameTermination::Draw(
                DrawReason::MoveLimit | DrawReason::Repetition | DrawReason::Stalemate,
            ) => GameResult::Draw,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameState<const W: usize, const H: usize> {
    state: BoardState<W, H>,
    visited: FxHashSet<BoardState<W, H>>,
}

impl<const W: usize, const H: usize> GameState<W, H> {
    pub fn new(board: BoardSquare<W, H>, player: Player) -> Self {
        Self {
            state: BoardState { board, player },
            visited: FxHashSet::default(),
        }
    }

    pub fn board(&self) -> &BoardSquare<W, H> {
        &self.state.board
    }

    pub fn player(&self) -> Player {
        self.state.player
    }

    pub fn termination(&self) -> Option<GameTermination> {
        self.state.termination(&self.visited)
    }

    pub fn make_move(&mut self, m: Move) {
        assert!(
            self.termination().is_none(),
            "cannot make a move in a terminal position"
        );
        let next = self.state.make_move(m);
        let prev = std::mem::replace(&mut self.state, next);
        assert!(self.visited.insert(prev));
    }

    pub(super) fn state_and_visited_mut(
        &mut self,
    ) -> (&BoardState<W, H>, &mut FxHashSet<BoardState<W, H>>) {
        (&self.state, &mut self.visited)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::piece::Piece;

    #[test]
    fn test_move_probabilities_masked_softmax() {
        let state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let all_moves_idx = all_possible_moves_idx(2, 2);
        let m_right = Move {
            from: Coord::new(0, 0),
            to: Coord::new(1, 0),
        };
        let m_up = Move {
            from: Coord::new(0, 0),
            to: Coord::new(0, 1),
        };
        let m_diag = Move {
            from: Coord::new(0, 0),
            to: Coord::new(1, 1),
        };

        let mut logits = vec![200.0f32; all_moves_idx.len()];
        logits[all_moves_idx[&m_right]] = -200.0;
        logits[all_moves_idx[&m_up]] = -200.0;
        logits[all_moves_idx[&m_diag]] = -200.0 + 2.0_f32.ln();

        let probs = move_probabilities(&logits, &all_moves_idx, &state);
        assert_eq!(probs.len(), 3);
        for (m, expected) in [(m_right, 0.25), (m_up, 0.25), (m_diag, 0.5)] {
            let actual = probs[&m];
            assert!(actual.is_finite());
            assert!((actual - expected).abs() < 1e-4);
        }
    }
}
