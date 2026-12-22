use super::checkpoint::try_load_model;
use super::game::{
    BoardState, GameOutcome, GameResult, GameState, all_possible_moves_idx, move_probabilities,
};
use crate::batch_eval::{BatchWorker, Stopped};
use crate::board::Move;
use crate::nn::{ComputeDevice, EncodedBoard, NNConfig, PolicyValueNet, boards_to_tensor};
use burn::tensor::Device;
use rand::distributions::Open01;
use rand::{Rng, thread_rng};
use rustc_hash::{FxHashMap, FxHashSet};
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;

const DIRICHLET_ALPHA: f64 = 0.3;
const DIRICHLET_NOISE_WEIGHT: f32 = 0.25;
const TEMPERATURE_DROP_PLY: usize = 12;
pub const DEFAULT_FULL_SEARCH_PROB: f64 = 0.25;

#[derive(Copy, Clone, Debug, PartialEq)]
enum PlayoutCapKind {
    Fixed(NonZeroUsize),
    Randomized {
        full_rollouts: NonZeroUsize,
        fast_rollouts: NonZeroUsize,
        full_search_prob: f64,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MoveSearch {
    Full(usize),
    Fast(usize),
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlayoutCap(PlayoutCapKind);

impl PlayoutCap {
    pub const fn fixed(rollouts: NonZeroUsize) -> Self {
        Self(PlayoutCapKind::Fixed(rollouts))
    }

    pub fn randomized(
        full_rollouts: NonZeroUsize,
        fast_rollouts: NonZeroUsize,
        full_search_prob: f64,
    ) -> Result<Self, String> {
        if fast_rollouts >= full_rollouts {
            return Err(format!(
                "fast_rollouts ({fast_rollouts}) must be less than full_rollouts ({full_rollouts})"
            ));
        }
        if !full_search_prob.is_finite() || full_search_prob <= 0.0 || full_search_prob > 1.0 {
            return Err(format!(
                "full_search_prob must be finite and in (0.0, 1.0], got {full_search_prob}"
            ));
        }
        Ok(Self(PlayoutCapKind::Randomized {
            full_rollouts,
            fast_rollouts,
            full_search_prob,
        }))
    }

    pub const fn full_rollouts(self) -> NonZeroUsize {
        match self.0 {
            PlayoutCapKind::Fixed(rollouts) => rollouts,
            PlayoutCapKind::Randomized { full_rollouts, .. } => full_rollouts,
        }
    }

    fn sample_move_search(self, rng: &mut impl Rng) -> MoveSearch {
        match self.0 {
            PlayoutCapKind::Fixed(rollouts) => MoveSearch::Full(rollouts.get()),
            PlayoutCapKind::Randomized {
                full_rollouts,
                fast_rollouts,
                full_search_prob,
            } => {
                if rng.gen_bool(full_search_prob) {
                    MoveSearch::Full(full_rollouts.get())
                } else {
                    MoveSearch::Fast(fast_rollouts.get())
                }
            }
        }
    }
}

impl fmt::Display for PlayoutCap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            PlayoutCapKind::Fixed(rollouts) => write!(f, "fixed({rollouts})"),
            PlayoutCapKind::Randomized {
                full_rollouts,
                fast_rollouts,
                full_search_prob,
            } => write!(
                f,
                "randomized(full={full_rollouts}, fast={fast_rollouts}, prob={full_search_prob})"
            ),
        }
    }
}

// Marsaglia-Tsang (2000) sampler for Gamma(alpha, 1) with alpha >= 1.
fn sample_gamma_ge_one(alpha: f64, rng: &mut impl Rng) -> f64 {
    assert!(
        alpha >= 1.0 && alpha.is_finite(),
        "gamma shape must be finite and >= 1.0: {alpha}"
    );
    let d = alpha - 1.0 / 3.0;
    let c = (9.0 * d).sqrt().recip();
    loop {
        let u1: f64 = rng.sample(Open01);
        let u2: f64 = rng.sample(Open01);
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let v = (1.0 + c * z).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u: f64 = rng.sample(Open01);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

fn sample_dirichlet(len: usize, alpha: f64, rng: &mut impl Rng) -> Vec<f32> {
    assert!(len > 0, "dirichlet length must be positive");
    assert!(
        alpha > 0.0 && alpha.is_finite(),
        "dirichlet alpha must be positive and finite: {alpha}"
    );
    let mut log_samples = Vec::with_capacity(len);
    let mut max_log = f64::NEG_INFINITY;
    for _ in 0..len {
        let log_gamma = if alpha < 1.0 {
            let u: f64 = rng.sample(Open01);
            sample_gamma_ge_one(alpha + 1.0, rng).ln() + u.ln() / alpha
        } else {
            sample_gamma_ge_one(alpha, rng).ln()
        };
        max_log = max_log.max(log_gamma);
        log_samples.push(log_gamma);
    }
    let mut sum = 0.0;
    for x in &mut log_samples {
        *x = (*x - max_log).exp();
        sum += *x;
    }
    log_samples.into_iter().map(|w| (w / sum) as f32).collect()
}

fn add_dirichlet_noise(
    policy: &mut FxHashMap<Move, f32>,
    alpha: f64,
    noise_weight: f32,
    rng: &mut impl Rng,
) {
    assert!(
        alpha > 0.0 && alpha.is_finite(),
        "dirichlet alpha must be positive and finite: {alpha}"
    );
    assert!(
        (0.0..=1.0).contains(&noise_weight),
        "dirichlet noise weight out of range: {noise_weight}"
    );
    if policy.len() <= 1 {
        return;
    }
    let noise = sample_dirichlet(policy.len(), alpha, rng);
    let prior_weight = 1.0 - noise_weight;
    for (p, n) in policy.values_mut().zip(noise) {
        *p = prior_weight * *p + noise_weight * n;
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NnMove {
    pub mv: Move,
    pub value: f32,
    pub visits: u32,
    pub total_visits: u32,
}

pub(super) enum MctsNode {
    Leaf { result: GameResult, n: NonZeroU32 },
    Parent(MctsParent),
}

impl MctsNode {
    pub(super) fn n(&self) -> u32 {
        match self {
            MctsNode::Leaf { n, .. } => n.get(),
            MctsNode::Parent(p) => p.n.get(),
        }
    }

    fn v(&self) -> f32 {
        let ret = match self {
            MctsNode::Leaf { result, .. } => result.value(),
            MctsNode::Parent(p) => p.q / p.n.get() as f32,
        };
        assert!(
            (-1.0..=1.0).contains(&ret),
            "node value out of range: {ret}"
        );
        ret
    }

    pub(super) fn best_move(&self) -> Move {
        match self {
            MctsNode::Leaf { .. } => panic!("evaluating leaf node?"),
            MctsNode::Parent(parent) => parent.best_move(),
        }
    }

    pub(super) fn into_child(self, m: Move) -> MctsNode {
        match self {
            MctsNode::Leaf { .. } => panic!("evaluating leaf node?"),
            MctsNode::Parent(mut parent) => parent.children.remove(&m).unwrap(),
        }
    }
}

pub(super) struct MctsParent {
    n: NonZeroU32,
    q: f32,
    policy: FxHashMap<Move, f32>,
    children: FxHashMap<Move, MctsNode>,
}

impl MctsParent {
    fn best_move(&self) -> Move {
        *self
            .children
            .iter()
            .max_by(|(_, c1), (_, c2)| {
                c1.n()
                    .cmp(&c2.n())
                    .then_with(|| (-c1.v()).total_cmp(&(-c2.v())))
            })
            .unwrap()
            .0
    }

    fn improved_policy(&self) -> FxHashMap<Move, f32> {
        let total_n: u32 = self.children.values().map(MctsNode::n).sum();
        assert!(total_n > 0);
        debug_assert_eq!(total_n, self.n.get() - 1);
        let total_n = total_n as f32;
        self.children
            .iter()
            .map(|(&m, c)| (m, c.n() as f32 / total_n))
            .collect()
    }
}

fn select_self_play_move(parent: &MctsParent, ply: usize, rng: &mut impl Rng) -> Move {
    if ply >= TEMPERATURE_DROP_PLY {
        return parent.best_move();
    }
    let total_visits: u32 = parent.children.values().map(MctsNode::n).sum();
    assert!(total_visits > 0);
    debug_assert_eq!(total_visits, parent.n.get() - 1);
    let mut draw = rng.gen_range(0..total_visits);
    for (&m, child) in &parent.children {
        let visits = child.n();
        if draw < visits {
            return m;
        }
        draw -= visits;
    }
    unreachable!("draw < sum of child visit counts")
}

#[derive(Debug)]
pub(super) struct MctsExample<const W: usize, const H: usize> {
    pub(super) state: BoardState<W, H>,
    pub(super) policy: FxHashMap<Move, f32>,
    pub(super) reward: f32,
}

pub(super) struct SelfPlayGame<const W: usize, const H: usize> {
    pub(super) examples: Vec<MctsExample<W, H>>,
    pub(super) outcome: GameOutcome,
    pub(super) plies: usize,
}

pub(super) struct EvalOutput {
    batch_data: Arc<Vec<f32>>,
    row_start: usize,
    row_len: usize,
}

impl EvalOutput {
    pub(super) fn new(batch_data: Arc<Vec<f32>>, row_start: usize, row_len: usize) -> Self {
        assert!(row_len >= 1, "EvalOutput row_len must be at least 1");
        assert!(
            row_start
                .checked_add(row_len)
                .is_some_and(|end| end <= batch_data.len()),
            "EvalOutput slice {row_start}..+{row_len} out of bounds for len {}",
            batch_data.len()
        );
        Self {
            batch_data,
            row_start,
            row_len,
        }
    }

    pub(super) fn value(&self) -> f32 {
        self.batch_data[self.row_start]
    }

    pub(super) fn policy_logits(&self) -> &[f32] {
        &self.batch_data[self.row_start + 1..self.row_start + self.row_len]
    }
}

enum LeafEvaluator<'a> {
    Direct {
        model: &'a PolicyValueNet,
        device: &'a Device,
    },
    Batched {
        worker: &'a BatchWorker<EncodedBoard, EvalOutput>,
        model_id: usize,
    },
}

#[derive(Copy, Clone)]
pub(super) struct SearchConfig<'a> {
    pub(super) all_possible_moves_idx: &'a FxHashMap<Move, usize>,
    pub(super) exploration_factor: f32,
    pub(super) num_rollouts_per_state: usize,
}

pub(super) struct MctsSearch<'a, const W: usize, const H: usize> {
    config: SearchConfig<'a>,
    evaluator: LeafEvaluator<'a>,
}

impl<'a, const W: usize, const H: usize> MctsSearch<'a, W, H> {
    pub(super) fn direct(
        config: SearchConfig<'a>,
        model: &'a PolicyValueNet,
        device: &'a Device,
    ) -> Self {
        Self {
            config,
            evaluator: LeafEvaluator::Direct { model, device },
        }
    }

    pub(super) fn batched(
        config: SearchConfig<'a>,
        worker: &'a BatchWorker<EncodedBoard, EvalOutput>,
        model_id: usize,
    ) -> Self {
        Self {
            config,
            evaluator: LeafEvaluator::Batched { worker, model_id },
        }
    }
}

impl<const W: usize, const H: usize> MctsSearch<'_, W, H> {
    pub(super) fn value_and_policy(
        &self,
        state: &BoardState<W, H>,
    ) -> Result<(f32, FxHashMap<Move, f32>), Stopped> {
        match self.evaluator {
            LeafEvaluator::Direct { model, device } => {
                let xs = boards_to_tensor([(&state.board, state.player)], (device, model.dtype()));
                let (data, row_len) = model.forward_flat(xs);
                assert_eq!(data.len(), row_len);
                Ok((
                    data[0],
                    move_probabilities(&data[1..], self.config.all_possible_moves_idx, state),
                ))
            }
            LeafEvaluator::Batched { worker, model_id } => {
                let encoded = EncodedBoard::encode(&state.board, state.player);
                let output = worker.infer(model_id, encoded)?;
                Ok((
                    output.value(),
                    move_probabilities(
                        output.policy_logits(),
                        self.config.all_possible_moves_idx,
                        state,
                    ),
                ))
            }
        }
    }

    pub(super) fn perform_one_rollout(
        &self,
        node: &mut MctsNode,
        state: &BoardState<W, H>,
        visited: &mut FxHashSet<BoardState<W, H>>,
    ) -> Result<f32, Stopped> {
        match node {
            MctsNode::Leaf { result, n } => {
                *n = n.checked_add(1).unwrap();
                Ok(result.value())
            }
            MctsNode::Parent(parent) => {
                assert!(visited.insert(state.clone()));
                let n_sqrt = (parent.n.get() as f32).sqrt();
                let u = |m: Move, prior: f32| -> f32 {
                    let (q_val, child_n) = match parent.children.get(&m) {
                        Some(child) => (-child.v(), child.n()),
                        None => (0.0, 0),
                    };
                    q_val + self.config.exploration_factor * prior * n_sqrt / (1.0 + child_n as f32)
                };
                let best_move = *parent
                    .policy
                    .iter()
                    .max_by(|&(&m1, &p1), &(&m2, &p2)| u(m1, p1).total_cmp(&u(m2, p2)))
                    .unwrap()
                    .0;

                let next_state = state.make_move(best_move);
                let q_res = if let Some(child) = parent.children.get_mut(&best_move) {
                    self.perform_one_rollout(child, &next_state, visited)
                        .map(|v| -v)
                } else {
                    self.create_node(&next_state, visited).map(|child| {
                        let q = -child.v();
                        parent.children.insert(best_move, child);
                        q
                    })
                };
                assert!(visited.remove(state));
                let q = q_res?;
                parent.q += q;
                parent.n = parent.n.checked_add(1).unwrap();
                Ok(q)
            }
        }
    }

    pub(super) fn create_node(
        &self,
        state: &BoardState<W, H>,
        visited: &FxHashSet<BoardState<W, H>>,
    ) -> Result<MctsNode, Stopped> {
        if let Some(result) = state.game_result(visited) {
            return Ok(MctsNode::Leaf {
                result,
                n: NonZeroU32::MIN,
            });
        }
        let (v, policy) = self.value_and_policy(state)?;
        Ok(MctsNode::Parent(MctsParent {
            n: NonZeroU32::MIN,
            q: v,
            policy,
            children: Default::default(),
        }))
    }

    pub(super) fn get_examples(
        &self,
        starting_state: &BoardState<W, H>,
        playout_cap: PlayoutCap,
    ) -> Result<SelfPlayGame<W, H>, Stopped> {
        let mut rng = thread_rng();
        self.get_examples_with_rng(starting_state, playout_cap, &mut rng)
    }

    fn get_examples_with_rng(
        &self,
        starting_state: &BoardState<W, H>,
        playout_cap: PlayoutCap,
        rng: &mut impl Rng,
    ) -> Result<SelfPlayGame<W, H>, Stopped> {
        let mut state = starting_state.clone();
        let mut examples = Vec::<MctsExample<W, H>>::default();

        let mut visited = FxHashSet::default();
        let mut node = self.create_node(&state, &visited)?;
        loop {
            if let MctsNode::Leaf { result, .. } = node {
                let v = result.value();
                for e in &mut examples {
                    e.reward = v;
                    if e.state.player != state.player {
                        e.reward *= -1.0;
                    }
                }
                return Ok(SelfPlayGame {
                    examples,
                    outcome: result.outcome(state.player),
                    plies: visited.len(),
                });
            }

            let move_search = playout_cap.sample_move_search(rng);
            let rollouts = match move_search {
                MoveSearch::Full(rollouts) => {
                    let MctsNode::Parent(parent) = &mut node else {
                        unreachable!("non-terminal root must be Parent");
                    };
                    add_dirichlet_noise(
                        &mut parent.policy,
                        DIRICHLET_ALPHA,
                        DIRICHLET_NOISE_WEIGHT,
                        rng,
                    );
                    rollouts
                }
                MoveSearch::Fast(rollouts) => rollouts,
            };

            for _ in 0..rollouts {
                self.perform_one_rollout(&mut node, &state, &mut visited)?;
            }

            let MctsNode::Parent(mut parent) = node else {
                unreachable!("non-terminal root must remain Parent");
            };
            let m = select_self_play_move(&parent, visited.len(), rng);
            let next_state = state.make_move(m);
            match move_search {
                MoveSearch::Full(_) => {
                    let improved_policy = parent.improved_policy();
                    examples.push(MctsExample {
                        state: state.clone(),
                        policy: improved_policy,
                        reward: f32::NAN,
                    });
                }
                MoveSearch::Fast(_) => {}
            }
            assert!(visited.insert(state));
            node = parent.children.remove(&m).unwrap();
            state = next_state;
        }
    }

    pub(super) fn search_best_move(
        &self,
        state: &BoardState<W, H>,
        visited: &mut FxHashSet<BoardState<W, H>>,
    ) -> Result<Option<NnMove>, Stopped> {
        let mut node = self.create_node(state, visited)?;
        if matches!(node, MctsNode::Leaf { .. }) {
            return Ok(None);
        }
        for _ in 0..self.config.num_rollouts_per_state {
            self.perform_one_rollout(&mut node, state, visited)?;
        }
        match node {
            MctsNode::Parent(parent) => {
                let best = parent.best_move();
                let child = &parent.children[&best];
                let value = -child.v();
                let value = if value == 0.0 { 0.0 } else { value };
                Ok(Some(NnMove {
                    mv: best,
                    value,
                    visits: child.n(),
                    total_visits: parent.n.get() - 1,
                }))
            }
            MctsNode::Leaf { .. } => unreachable!("non-terminal root must remain Parent"),
        }
    }

    pub(super) fn select_best_move(
        &self,
        state: &BoardState<W, H>,
        visited: &mut FxHashSet<BoardState<W, H>>,
    ) -> Result<Move, Stopped> {
        Ok(self
            .search_best_move(state, visited)?
            .expect("non-terminal root must be Parent")
            .mv)
    }
}

pub struct NnPlayer<const W: usize, const H: usize> {
    all_possible_moves_idx: FxHashMap<Move, usize>,
    exploration_factor: f32,
    num_rollouts_per_state: NonZeroUsize,
    model: Box<PolicyValueNet>,
    device: Device,
}

impl<const W: usize, const H: usize> NnPlayer<W, H> {
    pub fn load(
        path: impl AsRef<Path>,
        num_rollouts_per_state: NonZeroUsize,
        exploration_factor: f32,
        compute_device: ComputeDevice,
    ) -> Result<Self, String> {
        if !exploration_factor.is_finite() || exploration_factor < 0.0 {
            return Err(format!(
                "exploration_factor must be finite and >= 0.0, got {exploration_factor}"
            ));
        }
        let all_possible_moves_idx = all_possible_moves_idx(W as i8, H as i8);
        let num_moves = all_possible_moves_idx.len();
        let device = compute_device.to_burn_device();
        let model = Box::new(
            try_load_model::<W, H>(path, num_moves, &device)?
                .to_inference(compute_device.inference_dtype(&device)),
        );
        Ok(Self {
            all_possible_moves_idx,
            exploration_factor,
            num_rollouts_per_state,
            model,
            device,
        })
    }

    pub fn config(&self) -> NNConfig {
        self.model.config()
    }

    #[cfg(test)]
    pub(super) fn model_dtype(&self) -> burn::tensor::DType {
        self.model.dtype()
    }

    pub fn select_move(&self, game: &mut GameState<W, H>) -> Option<NnMove> {
        let config = SearchConfig {
            all_possible_moves_idx: &self.all_possible_moves_idx,
            exploration_factor: self.exploration_factor,
            num_rollouts_per_state: self.num_rollouts_per_state.get(),
        };
        let search = MctsSearch::direct(config, &self.model, &self.device);
        let (state, visited) = game.state_and_visited_mut();
        search
            .search_best_move(state, visited)
            .expect("Direct evaluator cannot stop")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, BoardSquare, presets};
    use crate::coord::Coord;
    use crate::moves;
    use crate::nn_ai::checkpoint::save_model;
    use crate::nn_ai::game::{DrawReason, GameTermination, MAX_DEPTH};
    use crate::nn_ai::test_support::{
        TempFileGuard, TestSearch, forced_cycle_state, nz, save_raw_model, tiny_nn_config,
    };
    use crate::piece::{Piece, Type};
    use crate::player::Player;
    use rand::rngs::StdRng;
    use rand::{RngCore, SeedableRng};
    use std::collections::HashSet;

    struct CountingRng {
        inner: StdRng,
        draws: usize,
    }

    impl CountingRng {
        fn seeded(seed: u64) -> Self {
            Self {
                inner: StdRng::seed_from_u64(seed),
                draws: 0,
            }
        }
    }

    impl RngCore for CountingRng {
        fn next_u32(&mut self) -> u32 {
            self.draws += 1;
            self.inner.next_u32()
        }

        fn next_u64(&mut self) -> u64 {
            self.draws += 1;
            self.inner.next_u64()
        }

        fn fill_bytes(&mut self, dest: &mut [u8]) {
            self.draws += 1;
            self.inner.fill_bytes(dest);
        }

        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
            self.draws += 1;
            self.inner.try_fill_bytes(dest)
        }
    }

    fn dummy_visited_states(count: usize) -> FxHashSet<BoardState<3, 3>> {
        let mut visited = FxHashSet::default();
        for mask in 1..=count {
            let mut board = BoardSquare::<3, 3>::default();
            for sq in 0..9 {
                if (mask & (1 << sq)) != 0 {
                    board.add_piece(
                        Coord::new((sq % 3) as i8, (sq / 3) as i8),
                        Piece::new(Player::White, Type::Pawn),
                    );
                }
            }
            visited.insert(BoardState {
                board,
                player: Player::White,
            });
        }
        assert_eq!(visited.len(), count);
        visited
    }

    fn test_nn_player<const W: usize, const H: usize>(
        config: NNConfig,
        rollouts: usize,
    ) -> NnPlayer<W, H> {
        let all_possible_moves_idx = all_possible_moves_idx(W as i8, H as i8);
        let num_moves = all_possible_moves_idx.len();
        let device = Device::flex();
        let model = Box::new(PolicyValueNet::new(W, H, num_moves, config, &device));
        NnPlayer {
            all_possible_moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: nz(rollouts),
            model,
            device,
        }
    }

    #[test]
    fn test_get_examples_immediate_win_white() {
        let board = BoardSquare::<1, 2>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
        ]);
        let state = BoardState {
            board,
            player: Player::White,
        };

        let ts = TestSearch::<1, 2>::new();
        let game = ts.search().get_examples(&state, ts.playout_cap()).unwrap();
        assert_eq!(game.outcome, GameOutcome::Win(Player::White));
        assert_eq!(game.plies, 1);
        let examples = game.examples;
        assert_eq!(examples.len(), 1);
        assert_eq!(examples[0].reward, 1.0);
        assert_eq!(examples[0].state.player, Player::White);
        assert_eq!(examples[0].policy.len(), 1);
        assert_eq!(
            examples[0].policy[&Move {
                from: Coord::new(0, 0),
                to: Coord::new(0, 1)
            }],
            1.0
        );
    }

    #[test]
    fn test_get_examples_immediate_win_black() {
        let board = BoardSquare::<1, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
        ]);
        let state = BoardState {
            board,
            player: Player::White,
        };

        let ts = TestSearch::<1, 3>::new();
        let game = ts.search().get_examples(&state, ts.playout_cap()).unwrap();
        assert_eq!(game.outcome, GameOutcome::Win(Player::Black));
        assert_eq!(game.plies, 2);
        let examples = game.examples;
        assert_eq!(examples.len(), 2);
        assert_eq!(examples[0].reward, -1.0);
        assert_eq!(examples[0].state.player, Player::White);
        assert_eq!(examples[0].policy.len(), 1);
        assert_eq!(
            examples[0].policy[&Move {
                from: Coord::new(0, 0),
                to: Coord::new(0, 1)
            }],
            1.0
        );
        assert_eq!(examples[1].reward, 1.0);
        assert_eq!(examples[1].state.player, Player::Black);
        assert_eq!(examples[1].policy.len(), 1);
        assert_eq!(
            examples[1].policy[&Move {
                from: Coord::new(0, 2),
                to: Coord::new(0, 1)
            }],
            1.0
        );
    }

    #[test]
    fn test_get_examples_immediate_draw_repetition() {
        let state = forced_cycle_state();

        let ts = TestSearch::<1, 6>::new();
        let game = ts.search().get_examples(&state, ts.playout_cap()).unwrap();
        assert_eq!(game.outcome, GameOutcome::Draw);
        assert_eq!(game.plies, 4);
        assert_eq!(game.examples.len(), 4);
        for e in game.examples {
            assert_eq!(e.reward, 0.0);
        }
    }

    #[test]
    fn test_get_examples_draw_repetition_beyond_rollout_depth() {
        let state = forced_cycle_state();
        let ts = TestSearch::<1, 6>::with_rollouts(3);
        let game = ts.search().get_examples(&state, ts.playout_cap()).unwrap();
        assert_eq!(game.outcome, GameOutcome::Draw);
        assert_eq!(game.plies, 4);
        assert_eq!(game.examples.len(), 4);
        for e in game.examples {
            assert_eq!(e.reward, 0.0);
        }
    }

    #[test]
    fn test_get_examples_stalemate() {
        let board = BoardSquare::<1, 5>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(0, 1), Piece::new(Player::White, Type::Pawn)),
            (Coord::new(0, 3), Piece::new(Player::Black, Type::Pawn)),
            (Coord::new(0, 4), Piece::new(Player::Black, Type::King)),
        ]);
        let pre_stalemate = BoardState {
            board,
            player: Player::White,
        };
        let forced_push = Move {
            from: Coord::new(0, 1),
            to: Coord::new(0, 2),
        };
        let stalemated = pre_stalemate.make_move(forced_push);

        let ts = TestSearch::<1, 5>::for_testing();
        let search = ts.search();

        // Reaching stalemate after White's forced push yields a draw example.
        let game = search
            .get_examples(&pre_stalemate, ts.playout_cap())
            .unwrap();
        assert_eq!(game.outcome, GameOutcome::Draw);
        assert_eq!(game.plies, 1);
        let examples = game.examples;
        assert_eq!(examples.len(), 1);
        assert_eq!(examples[0].reward, 0.0);
        assert_eq!(examples[0].state.player, Player::White);
        assert_eq!(examples[0].policy.len(), 1);
        assert_eq!(examples[0].policy[&forced_push], 1.0);

        // Starting directly from the already-stalemated state returns no examples.
        let stalemated_game = search.get_examples(&stalemated, ts.playout_cap()).unwrap();
        assert_eq!(stalemated_game.outcome, GameOutcome::Draw);
        assert_eq!(stalemated_game.plies, 0);
        assert!(stalemated_game.examples.is_empty());
    }

    #[test]
    fn test_perform_one_rollout_counts_current_state_toward_max_depth() {
        let state = BoardState {
            board: BoardSquare::<3, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let mut visited = dummy_visited_states(MAX_DEPTH - 1);

        let ts = TestSearch::<3, 3>::new();
        let search = ts.search();
        let mut node = search.create_node(&state, &visited).unwrap();
        for _ in 0..2 {
            search
                .perform_one_rollout(&mut node, &state, &mut visited)
                .unwrap();
        }

        match &node {
            MctsNode::Parent(parent) => {
                assert!(!parent.children.is_empty());
                for child in parent.children.values() {
                    assert!(matches!(
                        child,
                        MctsNode::Leaf {
                            result: GameResult::Draw,
                            ..
                        }
                    ));
                }
            }
            MctsNode::Leaf { .. } => {
                panic!("expected root node to remain a parent")
            }
        }
        assert_eq!(visited.len(), MAX_DEPTH - 1);
        assert!(!visited.contains(&state));
    }

    #[test]
    fn test_get_examples_smoke() {
        let state = BoardState {
            board: presets::mini(),
            player: Player::White,
        };

        let ts = TestSearch::for_testing();
        let game = ts.search().get_examples(&state, ts.playout_cap()).unwrap();
        let examples = game.examples;
        assert_eq!(game.plies, examples.len());
        // Shortest legal king capture on presets::mini() is 3 plies (knight jump + capture).
        assert!(examples.len() >= 3);
        assert!(examples.len() <= MAX_DEPTH);
        let first_player = examples[0].state.player;
        let first_reward = examples[0].reward;
        let expected_first_reward = match game.outcome {
            GameOutcome::Win(winner) => {
                if winner == first_player {
                    1.0
                } else {
                    -1.0
                }
            }
            GameOutcome::Draw => 0.0,
        };
        assert_eq!(first_reward, expected_first_reward);
        for e in examples {
            let prob_sum = e.policy.iter().fold(0.0, |total, (_, &p)| total + p);
            assert!(prob_sum > 0.99 && prob_sum < 1.01);
            assert_eq!(
                e.reward,
                first_reward
                    * if e.state.player == first_player {
                        1.0
                    } else {
                        -1.0
                    }
            );
        }
    }

    #[test]
    fn test_value_policy() {
        let state = BoardState {
            board: presets::los_alamos(),
            player: Player::White,
        };

        let ts = TestSearch::new();
        let (v, p) = ts.search().value_and_policy(&state).unwrap();
        assert!((-1.0..=1.0).contains(&v));
        let prob_sum = p.iter().fold(0.0, |total, (_, &p)| total + p);
        assert!(prob_sum > 0.99 && prob_sum < 1.01);

        let xs = boards_to_tensor([(&state.board, state.player)], &ts.device);
        let (pt, _) = ts.model.forward(xs);
        let raw_logits = pt.into_data().try_to_vec::<f32>().unwrap();
        let expected = move_probabilities(&raw_logits, &ts.all_possible_moves_idx, &state);
        assert_eq!(p, expected);
    }

    #[test]
    fn test_mcts_white_black() {
        let ts = TestSearch::new();
        let search = ts.search();
        let (v1, _) = search
            .value_and_policy(&BoardState {
                board: presets::mini(),
                player: Player::White,
            })
            .unwrap();
        let (v2, _) = search
            .value_and_policy(&BoardState {
                board: presets::mini(),
                player: Player::Black,
            })
            .unwrap();
        assert_eq!(v1, v2);
    }

    #[test]
    fn test_obvious_best_move() {
        let ts = TestSearch::<2, 2>::with_options(NNConfig::default(), 1.0, 50);
        let state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let search = ts.search();
        let mut visited = FxHashSet::default();
        let mut node = search.create_node(&state, &visited).unwrap();
        for _ in 0..ts.num_rollouts_per_state {
            search
                .perform_one_rollout(&mut node, &state, &mut visited)
                .unwrap();
        }
        assert_eq!(
            node.best_move(),
            Move {
                from: Coord::new(0, 0),
                to: Coord::new(1, 1)
            }
        );
    }

    #[test]
    fn test_rollout_visit_counts_and_value_averages() {
        let state = BoardState {
            board: BoardSquare::<1, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let white_move = Move {
            from: Coord::new(0, 0),
            to: Coord::new(0, 1),
        };
        let black_move = Move {
            from: Coord::new(0, 2),
            to: Coord::new(0, 1),
        };
        let child_state = state.make_move(white_move);

        let ts = TestSearch::<1, 3>::new();
        let search = ts.search();
        let (v0, _) = search.value_and_policy(&state).unwrap();
        let (v1, _) = search.value_and_policy(&child_state).unwrap();

        let mut visited = FxHashSet::default();
        let mut root = search.create_node(&state, &visited).unwrap();
        assert_eq!(root.n(), 1);
        assert_eq!(root.v(), v0);

        // Rollout 1 expands the single child as a Parent without double-counting.
        let q1 = search
            .perform_one_rollout(&mut root, &state, &mut visited)
            .unwrap();
        assert_eq!(q1, -v1);
        assert_eq!(root.n(), 2);
        assert!((root.v() - (v0 - v1) / 2.0).abs() < 1e-6);
        let MctsNode::Parent(parent) = &root else {
            panic!("expected root to remain Parent");
        };
        assert_eq!(parent.children.len(), 1);
        let child = &parent.children[&white_move];
        assert_eq!(child.n(), 1);
        assert_eq!(child.v(), v1);
        assert!(matches!(child, MctsNode::Parent(_)));

        // Rollout 2 expands the child to the terminal black capture (-1.0 for White -> +1.0 for Black).
        let q2 = search
            .perform_one_rollout(&mut root, &state, &mut visited)
            .unwrap();
        assert_eq!(q2, -1.0);
        assert_eq!(root.n(), 3);
        assert!((root.v() - (v0 - v1 - 1.0) / 3.0).abs() < 1e-6);
        let MctsNode::Parent(parent) = &root else {
            panic!("expected root to remain Parent");
        };
        let child = &parent.children[&white_move];
        assert_eq!(child.n(), 2);
        assert!((child.v() - (v1 + 1.0) / 2.0).abs() < 1e-6);
        let MctsNode::Parent(child_parent) = child else {
            panic!("expected child to be Parent");
        };
        let leaf = &child_parent.children[&black_move];
        assert_eq!(leaf.n(), 1);
        assert_eq!(leaf.v(), -1.0);
        assert!(matches!(
            leaf,
            MctsNode::Leaf {
                result: GameResult::Loss,
                ..
            }
        ));
    }

    #[test]
    fn test_unvisited_children_zero_policy_and_never_sampled() {
        let state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let ts = TestSearch::<2, 2>::new();
        let search = ts.search();
        let mut visited = FxHashSet::default();
        let mut root = search.create_node(&state, &visited).unwrap();

        search
            .perform_one_rollout(&mut root, &state, &mut visited)
            .unwrap();

        let MctsNode::Parent(parent) = &root else {
            panic!("expected root to remain Parent");
        };
        assert_eq!(parent.policy.len(), 3);
        assert_eq!(parent.children.len(), 1);
        assert_eq!(root.n(), 2);

        let highest_prior_move = *parent
            .policy
            .iter()
            .max_by(|(_, p1), (_, p2)| p1.total_cmp(p2))
            .unwrap()
            .0;
        let (&visited_move, child) = parent.children.iter().next().unwrap();
        assert_eq!(visited_move, highest_prior_move);
        assert_eq!(child.n(), 1);

        let improved_policy = parent.improved_policy();
        assert_eq!(improved_policy.len(), 1);
        assert_eq!(improved_policy[&visited_move], 1.0);
        for &m in parent.policy.keys() {
            if m != visited_move {
                assert!(!parent.children.contains_key(&m));
                assert!(!improved_policy.contains_key(&m));
            }
        }
        assert_eq!(root.best_move(), visited_move);

        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..64 {
            assert_eq!(select_self_play_move(parent, 0, &mut rng), visited_move);
        }
    }

    #[test]
    fn test_sample_dirichlet_moments_and_simplex() {
        let mut rng = StdRng::seed_from_u64(7);
        assert_eq!(sample_dirichlet(1, DIRICHLET_ALPHA, &mut rng), vec![1.0]);

        let k = 4usize;
        let samples = 20_000usize;
        let expected_mean = 1.0 / k as f64;
        for alpha in [DIRICHLET_ALPHA, 2.0] {
            let mut sum = vec![0.0f64; k];
            let mut sum_sq = vec![0.0f64; k];
            for _ in 0..samples {
                let draw = sample_dirichlet(k, alpha, &mut rng);
                assert_eq!(draw.len(), k);
                let mut total = 0.0f32;
                for (i, &x) in draw.iter().enumerate() {
                    assert!(x.is_finite() && (0.0..=1.0).contains(&x));
                    total += x;
                    let xf = x as f64;
                    sum[i] += xf;
                    sum_sq[i] += xf * xf;
                }
                assert!((total - 1.0).abs() < 1e-5);
            }
            let alpha_0 = k as f64 * alpha;
            let expected_var = (k - 1) as f64 / ((k * k) as f64 * (alpha_0 + 1.0));
            for i in 0..k {
                let mean = sum[i] / samples as f64;
                let var = sum_sq[i] / samples as f64 - mean * mean;
                assert!(
                    (mean - expected_mean).abs() < 0.01,
                    "alpha={alpha} i={i} mean={mean} expected={expected_mean}"
                );
                assert!(
                    (var - expected_var).abs() < 0.005,
                    "alpha={alpha} i={i} var={var} expected={expected_var}"
                );
            }
        }

        // Extreme alpha << 1 stays finite and normalized in log-space.
        for _ in 0..64 {
            let draw = sample_dirichlet(8, 0.01, &mut rng);
            let sum: f32 = draw.iter().sum();
            assert!(
                draw.iter()
                    .all(|&x| x.is_finite() && (0.0..=1.0).contains(&x))
            );
            assert!((sum - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_add_dirichlet_noise() {
        let mut rng = StdRng::seed_from_u64(13);
        let mv = |x0, y0, x1, y1| Move {
            from: Coord::new(x0, y0),
            to: Coord::new(x1, y1),
        };
        let (m0, m1, m2, m3) = (
            mv(0, 0, 0, 1),
            mv(0, 0, 1, 0),
            mv(0, 0, 1, 1),
            mv(1, 0, 1, 1),
        );

        let mut single = FxHashMap::from_iter([(m0, 1.0f32)]);
        add_dirichlet_noise(
            &mut single,
            DIRICHLET_ALPHA,
            DIRICHLET_NOISE_WEIGHT,
            &mut rng,
        );
        assert_eq!(single.len(), 1);
        assert_eq!(single[&m0], 1.0);

        let base = FxHashMap::from_iter([(m0, 0.5f32), (m1, 0.3), (m2, 0.15), (m3, 0.05)]);
        let w = DIRICHLET_NOISE_WEIGHT;
        let mut saw_change = false;
        for _ in 0..64 {
            let mut noisy = base.clone();
            add_dirichlet_noise(&mut noisy, DIRICHLET_ALPHA, w, &mut rng);
            let sum: f32 = noisy.values().sum();
            assert!((sum - 1.0).abs() < 1e-5);
            for (&m, &p_orig) in &base {
                let p = noisy[&m];
                let lo = (1.0 - w) * p_orig;
                let hi = lo + w;
                assert!(p.is_finite() && p >= lo - 1e-6 && p <= hi + 1e-6);
                if (p - p_orig).abs() > 1e-4 {
                    saw_change = true;
                }
            }
        }
        assert!(saw_change);
    }

    #[test]
    fn test_select_self_play_move_temperature_schedule() {
        let mut rng = StdRng::seed_from_u64(29);
        let mv = |x0, y0, x1, y1| Move {
            from: Coord::new(x0, y0),
            to: Coord::new(x1, y1),
        };
        let (m_a, m_b, m_c) = (mv(0, 0, 0, 1), mv(0, 0, 1, 0), mv(0, 0, 1, 1));

        let make_child = |v: f32, n: u32| {
            MctsNode::Parent(MctsParent {
                n: NonZeroU32::new(n).unwrap(),
                q: v * n as f32,
                policy: FxHashMap::default(),
                children: FxHashMap::default(),
            })
        };

        let parent = MctsParent {
            n: NonZeroU32::new(11).unwrap(),
            q: 0.0,
            policy: FxHashMap::default(),
            children: FxHashMap::from_iter([
                (m_a, make_child(0.0, 6)),
                (m_b, make_child(0.0, 3)),
                (m_c, make_child(0.0, 1)),
            ]),
        };

        for ply in [0, TEMPERATURE_DROP_PLY - 1] {
            let mut counts = FxHashMap::default();
            let trials = 2_000usize;
            for _ in 0..trials {
                let m = select_self_play_move(&parent, ply, &mut rng);
                *counts.entry(m).or_insert(0usize) += 1;
            }
            for (m, expected) in [(m_a, 0.6), (m_b, 0.3), (m_c, 0.1)] {
                let freq = counts[&m] as f64 / trials as f64;
                assert!(
                    (freq - expected).abs() < 0.04,
                    "ply={ply} move={m:?} freq={freq} expected={expected}"
                );
            }
        }

        for ply in [TEMPERATURE_DROP_PLY, TEMPERATURE_DROP_PLY + 5] {
            for _ in 0..64 {
                assert_eq!(select_self_play_move(&parent, ply, &mut rng), m_a);
            }
        }

        // Tied visit counts break ties by -child.v() once temperature drops.
        let tied_parent = MctsParent {
            n: NonZeroU32::new(11).unwrap(),
            q: 0.0,
            policy: FxHashMap::default(),
            children: FxHashMap::from_iter([(m_a, make_child(0.2, 5)), (m_b, make_child(-0.4, 5))]),
        };
        assert_eq!(tied_parent.best_move(), m_b);
        for _ in 0..64 {
            assert_eq!(
                select_self_play_move(&tied_parent, TEMPERATURE_DROP_PLY, &mut rng),
                m_b
            );
        }
        let mut early_seen = HashSet::new();
        for _ in 0..64 {
            early_seen.insert(select_self_play_move(
                &tied_parent,
                TEMPERATURE_DROP_PLY - 1,
                &mut rng,
            ));
        }
        assert_eq!(early_seen, HashSet::from([m_a, m_b]));
    }

    #[test]
    fn test_playout_cap_validation_and_sampling() {
        let fixed = PlayoutCap::fixed(nz(12));
        assert_eq!(fixed.full_rollouts(), nz(12));
        assert_eq!(fixed.to_string(), "fixed(12)");
        let mut rng = CountingRng::seeded(1);
        for _ in 0..8 {
            assert_eq!(fixed.sample_move_search(&mut rng), MoveSearch::Full(12));
        }
        assert_eq!(rng.draws, 0, "Fixed playout cap must not draw from RNG");

        let rand_cap = PlayoutCap::randomized(nz(10), nz(2), DEFAULT_FULL_SEARCH_PROB).unwrap();
        assert_eq!(rand_cap.full_rollouts(), nz(10));
        assert_eq!(
            rand_cap.to_string(),
            "randomized(full=10, fast=2, prob=0.25)"
        );

        let always_full = PlayoutCap::randomized(nz(10), nz(9), 1.0).unwrap();
        assert_eq!(always_full.full_rollouts(), nz(10));
        for _ in 0..16 {
            assert_eq!(
                always_full.sample_move_search(&mut rng),
                MoveSearch::Full(10)
            );
        }

        for (full, fast, prob) in [
            (10, 10, 0.25),
            (10, 11, 0.25),
            (10, 2, 0.0),
            (10, 2, -0.1),
            (10, 2, 1.01),
            (10, 2, f64::NAN),
            (10, 2, f64::INFINITY),
            (10, 2, f64::NEG_INFINITY),
        ] {
            assert!(
                PlayoutCap::randomized(nz(full), nz(fast), prob).is_err(),
                "expected error for full={full} fast={fast} prob={prob}"
            );
        }
    }

    #[test]
    fn test_get_examples_playout_cap_randomization() {
        let ts = TestSearch::<1, 6>::with_rollouts(4);
        let search = ts.search();
        let cycle = forced_cycle_state();
        let cap = PlayoutCap::randomized(nz(6), nz(2), 0.25).unwrap();

        let mut rng = StdRng::seed_from_u64(42);
        let mut total_plies = 0;
        let mut total_examples = 0;
        let mut zero_example_games = 0;
        let mut partial_example_games = 0;
        for _ in 0..80 {
            let game = search.get_examples_with_rng(&cycle, cap, &mut rng).unwrap();
            assert_eq!(game.outcome, GameOutcome::Draw);
            assert_eq!(game.plies, 4);
            assert!(game.examples.len() <= game.plies);
            if game.examples.is_empty() {
                zero_example_games += 1;
            } else if game.examples.len() < game.plies {
                partial_example_games += 1;
            }
            for e in &game.examples {
                assert_eq!(e.reward, 0.0);
                let prob_sum: f32 = e.policy.values().sum();
                assert!((prob_sum - 1.0).abs() < 1e-5);
            }
            total_plies += game.plies;
            total_examples += game.examples.len();
        }
        assert!(zero_example_games > 0);
        assert!(partial_example_games > 0);
        let recorded_frac = total_examples as f64 / total_plies as f64;
        assert!(
            (0.15..=0.35).contains(&recorded_frac),
            "unexpected recorded fraction: {recorded_frac}"
        );

        // Terminal starting state returns immediately with 0 plies and no RNG draws.
        let terminal = BoardState {
            board: BoardSquare::<1, 5>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::White, Type::Pawn)),
                (Coord::new(0, 3), Piece::new(Player::Black, Type::Pawn)),
                (Coord::new(0, 4), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::Black,
        };
        let ts_term = TestSearch::<1, 5>::with_rollouts(4);
        let mut term_rng = CountingRng::seeded(7);
        let term_game = ts_term
            .search()
            .get_examples_with_rng(&terminal, cap, &mut term_rng)
            .unwrap();
        assert_eq!(term_game.outcome, GameOutcome::Draw);
        assert_eq!(term_game.plies, 0);
        assert!(term_game.examples.is_empty());
        assert_eq!(term_rng.draws, 0);

        // Temperature drops based on visited.len() (true ply), even when examples.len() == 0.
        // On 1xH, both kings are walled behind interlocked pawns and the two middle pawns must
        // march (H - 8) plies until colliding in stalemate. Beyond TEMPERATURE_DROP_PLY, each
        // extra fast ply only draws once for playout-cap sampling and never samples a move.
        fn run_forced_march<const H: usize>() -> (usize, usize) {
            let state = BoardState {
                board: BoardSquare::<1, H>::with_pieces(&[
                    (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                    (Coord::new(0, 1), Piece::new(Player::White, Type::Pawn)),
                    (Coord::new(0, 2), Piece::new(Player::Black, Type::Pawn)),
                    (Coord::new(0, 3), Piece::new(Player::White, Type::Pawn)),
                    (
                        Coord::new(0, (H - 4) as i8),
                        Piece::new(Player::Black, Type::Pawn),
                    ),
                    (
                        Coord::new(0, (H - 3) as i8),
                        Piece::new(Player::White, Type::Pawn),
                    ),
                    (
                        Coord::new(0, (H - 2) as i8),
                        Piece::new(Player::Black, Type::Pawn),
                    ),
                    (
                        Coord::new(0, (H - 1) as i8),
                        Piece::new(Player::Black, Type::King),
                    ),
                ]),
                player: Player::White,
            };
            let ts = TestSearch::<1, H>::with_options(tiny_nn_config(4, 0), 0.1, 4);
            let fast_only = PlayoutCap::randomized(nz(4), nz(2), f64::MIN_POSITIVE).unwrap();
            let mut rng = CountingRng::seeded(11);
            let game = ts
                .search()
                .get_examples_with_rng(&state, fast_only, &mut rng)
                .unwrap();
            assert_eq!(game.outcome, GameOutcome::Draw);
            assert_eq!(game.plies, H - 8);
            assert!(game.examples.is_empty());
            (game.plies, rng.draws)
        }

        let (plies_short, draws_short) = run_forced_march::<22>();
        let (plies_long, draws_long) = run_forced_march::<28>();
        assert_eq!(draws_long - draws_short, plies_long - plies_short);
    }

    #[test]
    fn test_nn_player_load_round_trip_and_errors() {
        let board = BoardSquare::<3, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
        ]);
        // Pre-metadata 3x32 checkpoint loads via default fallback.
        let default_ts = TestSearch::<3, 3>::new();
        let pre_meta_guard = TempFileGuard::new_bpk("nn_player_pre_meta");
        save_raw_model(&default_ts.model, &pre_meta_guard);
        let pre_meta_player =
            NnPlayer::<3, 3>::load(&pre_meta_guard, nz(4), 1.0, ComputeDevice::Cpu).unwrap();
        assert_eq!(pre_meta_player.config(), NNConfig::DEFAULT);
        let mut game = GameState::new(board.clone(), Player::White);
        let mv = pre_meta_player.select_move(&mut game).unwrap();
        assert_eq!(mv.total_visits, 4);

        // Custom non-default NNConfig with 0 res blocks loads via both .bpk and extensionless paths.
        let custom_config = NNConfig {
            body_num_filters: nz(10),
            body_num_res_blocks: 0,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(12),
            policy_head_num_filters: nz(4),
        };
        let custom_ts = TestSearch::<3, 3>::with_config(custom_config);
        let custom_guard = TempFileGuard::new_bpk("nn_player_custom");
        save_model(&custom_ts.model, &custom_guard);
        let custom_no_ext = custom_guard.0.with_extension("");

        let mut expected_game = GameState::new(board.clone(), Player::White);
        let p_with_ext =
            NnPlayer::<3, 3>::load(&custom_guard, nz(5), 0.75, ComputeDevice::Cpu).unwrap();
        assert_eq!(p_with_ext.config(), custom_config);
        let mv_with_ext = p_with_ext.select_move(&mut expected_game).unwrap();

        let p_no_ext =
            NnPlayer::<3, 3>::load(&custom_no_ext, nz(5), 0.75, ComputeDevice::Cpu).unwrap();
        assert_eq!(p_no_ext.config(), custom_config);
        let mut game_no_ext = GameState::new(board, Player::White);
        assert_eq!(p_no_ext.select_move(&mut game_no_ext), Some(mv_with_ext));

        // Missing file returns Err.
        let missing = TempFileGuard::new_bpk("nn_player_missing");
        assert!(NnPlayer::<3, 3>::load(&missing, nz(4), 1.0, ComputeDevice::Cpu).is_err());

        // Invalid exploration_factor returns Err.
        for bad_exploration in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                NnPlayer::<3, 3>::load(&custom_guard, nz(4), bad_exploration, ComputeDevice::Cpu)
                    .is_err(),
                "expected load error for exploration_factor={bad_exploration}"
            );
        }
    }

    #[test]
    fn test_nn_player_select_move_and_game_state() {
        let tiny_config = NNConfig {
            body_num_filters: nz(4),
            body_num_res_blocks: 0,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(4),
            policy_head_num_filters: nz(2),
        };
        let board_3x3 = BoardSquare::<3, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
        ]);

        // Legal move + value/visit invariants for White and Black, including 1 rollout.
        for rollouts in [1usize, 5] {
            let player = test_nn_player::<3, 3>(tiny_config, rollouts);
            let mut game = GameState::new(board_3x3.clone(), Player::White);
            for expected_side in [Player::White, Player::Black] {
                assert_eq!(game.player(), expected_side);
                assert_eq!(game.termination(), None);
                let nn_move = player.select_move(&mut game).unwrap();
                let legal = moves::all_legal_moves(game.board(), expected_side);
                assert!(legal.contains(&nn_move.mv));
                assert!((-1.0..=1.0).contains(&nn_move.value));
                assert!(nn_move.visits >= 1 && nn_move.visits <= nn_move.total_visits);
                assert_eq!(nn_move.total_visits, rollouts as u32);
                game.make_move(nn_move.mv);
            }
        }

        // Terminal 1: king capture win.
        let p_1x2 = test_nn_player::<1, 2>(tiny_config, 2);
        let mut capture_game = GameState::new(
            BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            Player::White,
        );
        let winning_move = p_1x2.select_move(&mut capture_game).unwrap();
        assert_eq!(
            winning_move.mv,
            Move {
                from: Coord::new(0, 0),
                to: Coord::new(0, 1),
            }
        );
        assert_eq!(winning_move.value, 1.0);
        capture_game.make_move(winning_move.mv);
        assert_eq!(
            capture_game.termination(),
            Some(GameTermination::Win(Player::White))
        );
        assert_eq!(p_1x2.select_move(&mut capture_game), None);

        // Terminal 2: stalemate draw (and normalized +0.0 value from a drawn child).
        let p_1x5 = test_nn_player::<1, 5>(tiny_config, 2);
        let mut stalemate_game = GameState::new(
            BoardSquare::<1, 5>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::White, Type::Pawn)),
                (Coord::new(0, 3), Piece::new(Player::Black, Type::Pawn)),
                (Coord::new(0, 4), Piece::new(Player::Black, Type::King)),
            ]),
            Player::White,
        );
        let draw_move = p_1x5.select_move(&mut stalemate_game).unwrap();
        assert_eq!(draw_move.value.to_bits(), 0.0_f32.to_bits());
        stalemate_game.make_move(draw_move.mv);
        assert_eq!(
            stalemate_game.termination(),
            Some(GameTermination::Draw(DrawReason::Stalemate))
        );
        assert_eq!(p_1x5.select_move(&mut stalemate_game), None);

        // Terminal 3: repetition draw.
        let p_1x6 = test_nn_player::<1, 6>(tiny_config, 2);
        let cycle = forced_cycle_state();
        let mut rep_game = GameState::new(cycle.board, cycle.player);
        for _ in 0..4 {
            let nn_move = p_1x6.select_move(&mut rep_game).unwrap();
            rep_game.make_move(nn_move.mv);
        }
        assert_eq!(
            rep_game.termination(),
            Some(GameTermination::Draw(DrawReason::Repetition))
        );
        assert_eq!(p_1x6.select_move(&mut rep_game), None);

        // Terminal 4: MAX_DEPTH move limit draw.
        let p_3x3 = test_nn_player::<3, 3>(tiny_config, 2);
        let mut depth_game = GameState::new(board_3x3, Player::White);
        *depth_game.state_and_visited_mut().1 = dummy_visited_states(MAX_DEPTH);
        assert_eq!(
            depth_game.termination(),
            Some(GameTermination::Draw(DrawReason::MoveLimit))
        );
        assert_eq!(p_3x3.select_move(&mut depth_game), None);
    }
}
