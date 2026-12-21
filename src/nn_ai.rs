use crate::batch_eval::{BatchQueue, BatchWorker, DEFAULT_FLUSH_TIMEOUT, Stopped};
use crate::board::{Board, BoardSquare, Move, presets};
use crate::coord::Coord;
use crate::moves;
use crate::nn::{ComputeDevice, NNConfig, NNConfigOverrides, PolicyValueNet, boards_to_tensor};
use crate::piece::Type;
use crate::player::Player;
use crate::timer::Timer;
use burn::module::Module;
use burn::nn::loss::{MseLoss, Reduction};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::store::{BurnpackStore, ModuleSnapshot};
use burn::tensor::activation;
use burn::tensor::{Device, Tensor, TensorData};
use derive_enum::EnumFrom;
use log::info;
use rand::distributions::Open01;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng, thread_rng};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{HashSet, VecDeque};
use std::ffi::OsString;
use std::fs::File;
use std::io::Write;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

fn all_possible_moves_idx(width: i8, height: i8) -> FxHashMap<Move, usize> {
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
fn flip_move_for_player<const H: usize>(m: Move, player: Player) -> Move {
    match player {
        Player::White => m,
        Player::Black => Move {
            from: Coord::new(m.from.x, H as i8 - 1 - m.from.y),
            to: Coord::new(m.to.x, H as i8 - 1 - m.to.y),
        },
    }
}

fn move_probabilities<const W: usize, const H: usize>(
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
enum GameOutcome {
    Win(Player),
    Draw,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GameResult {
    Draw,
    Loss,
}

impl GameResult {
    fn value(self) -> f32 {
        match self {
            GameResult::Loss => -1.0,
            GameResult::Draw => 0.0,
        }
    }

    fn outcome(self, side_to_move: Player) -> GameOutcome {
        match self {
            GameResult::Draw => GameOutcome::Draw,
            GameResult::Loss => GameOutcome::Win(side_to_move.next()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BoardState<const W: usize, const H: usize> {
    // this is always the unflipped board
    board: BoardSquare<W, H>,
    player: Player,
}

impl<const W: usize, const H: usize> BoardState<W, H> {
    fn make_move(&self, m: Move) -> Self {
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

    fn game_result(&self, visited: &FxHashSet<BoardState<W, H>>) -> Option<GameResult> {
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
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NnMove {
    pub mv: Move,
    pub value: f32,
    pub visits: u32,
    pub total_visits: u32,
}

enum MctsNode {
    Leaf { result: GameResult, n: NonZeroU32 },
    Parent(MctsParent),
}

impl MctsNode {
    fn n(&self) -> u32 {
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
}

struct MctsParent {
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
}

fn select_self_play_move(
    parent: &MctsParent,
    improved_policy: &FxHashMap<Move, f32>,
    ply: usize,
    rng: &mut impl Rng,
) -> Move {
    if ply >= TEMPERATURE_DROP_PLY {
        return parent.best_move();
    }
    let sum_prob: f32 = improved_policy.values().copied().filter(|&p| p > 0.0).sum();
    assert!(sum_prob > 0.0 && sum_prob.is_finite());
    let mut draw: f32 = rng.gen_range(0.0..sum_prob);
    let mut last_positive = None;
    for (&m, &p) in improved_policy {
        if p <= 0.0 {
            continue;
        }
        if draw < p {
            return m;
        }
        draw -= p;
        last_positive = Some(m);
    }
    last_positive.unwrap()
}

#[derive(Debug)]
struct MctsExample<const W: usize, const H: usize> {
    state: BoardState<W, H>,
    policy: FxHashMap<Move, f32>,
    reward: f32,
}

struct SelfPlayGame<const W: usize, const H: usize> {
    examples: Vec<MctsExample<W, H>>,
    outcome: GameOutcome,
}

struct ReplayBuffer<const W: usize, const H: usize> {
    examples: VecDeque<MctsExample<W, H>>,
    capacity: usize,
}

impl<const W: usize, const H: usize> ReplayBuffer<W, H> {
    fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "replay buffer capacity must be positive");
        Self {
            examples: VecDeque::new(),
            capacity,
        }
    }

    fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    fn len(&self) -> usize {
        self.examples.len()
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn push(&mut self, examples: impl IntoIterator<Item = MctsExample<W, H>>) {
        for example in examples {
            if self.examples.len() == self.capacity {
                self.examples.pop_front();
            }
            self.examples.push_back(example);
        }
    }

    fn sample_batch(&self, batch_size: usize, rng: &mut impl Rng) -> Vec<&MctsExample<W, H>> {
        assert!(
            !self.examples.is_empty(),
            "cannot sample from an empty replay buffer"
        );
        assert!(batch_size > 0, "batch size must be positive");
        let count = batch_size.min(self.examples.len());
        rand::seq::index::sample(rng, self.examples.len(), count)
            .into_iter()
            .map(|idx| &self.examples[idx])
            .collect()
    }
}

#[derive(Clone)]
struct MctsParams {
    exploration_factor: f32,
    learning_rate: f64,
    num_rollouts_per_state: usize,
    num_games_per_epoch: usize,
    batch_size: usize,
    training_steps_per_epoch: usize,
    inference_batch_size: NonZeroUsize,
    num_workers: Option<NonZeroUsize>,
    nn_config: NNConfig,
}

impl Default for MctsParams {
    fn default() -> Self {
        Self {
            exploration_factor: 0.1,
            learning_rate: 0.001,
            num_games_per_epoch: 20,
            num_rollouts_per_state: 50,
            batch_size: DEFAULT_BATCH_SIZE.get(),
            training_steps_per_epoch: DEFAULT_TRAINING_STEPS_PER_EPOCH.get(),
            inference_batch_size: DEFAULT_INFERENCE_BATCH_SIZE,
            num_workers: None,
            nn_config: NNConfig::default(),
        }
    }
}

#[cfg(test)]
impl MctsParams {
    fn for_testing() -> Self {
        Self {
            exploration_factor: 0.1,
            learning_rate: 0.001,
            num_games_per_epoch: 4,
            num_rollouts_per_state: 10,
            batch_size: 4,
            training_steps_per_epoch: 2,
            inference_batch_size: DEFAULT_INFERENCE_BATCH_SIZE,
            num_workers: None,
            nn_config: NNConfig::default(),
        }
    }
}

struct Mcts<const W: usize, const H: usize> {
    all_possible_moves_idx: FxHashMap<Move, usize>,
    exploration_factor: f32,
    learning_rate: f64,
    num_rollouts_per_state: usize,
    num_games_per_epoch: usize,
    batch_size: usize,
    training_steps_per_epoch: usize,
    inference_batch_size: NonZeroUsize,
    num_workers: Option<NonZeroUsize>,
    model: PolicyValueNet,
    optim: ModuleOptimizer,
    device: Device,
    compute_device: ComputeDevice,
}

const MAX_DEPTH: usize = 200;
const REPLAY_BUFFER_CAPACITY: usize = 100_000;
const DIRICHLET_ALPHA: f64 = 0.3;
const DIRICHLET_NOISE_WEIGHT: f32 = 0.25;
const TEMPERATURE_DROP_PLY: usize = 12;
const CHECKPOINT_INTERVAL_EPOCHS: usize = 5;
const EVAL_INTERVAL_EPOCHS: usize = 10;
const EVAL_GAMES: usize = 20;
pub const DEFAULT_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(64).unwrap();
pub const DEFAULT_TRAINING_STEPS_PER_EPOCH: NonZeroUsize = NonZeroUsize::new(64).unwrap();
pub const DEFAULT_INFERENCE_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(128).unwrap();

fn resolve_burnpack_path(path: &Path) -> PathBuf {
    if path.extension().is_some() {
        return path.to_path_buf();
    }
    let mut resolved = path.to_path_buf();
    resolved.set_extension(burn::store::burn_pack::EXTENSION);
    resolved
}

fn read_model_config(resolved_path: &Path) -> Result<NNConfig, String> {
    let reader = burn::store::burn_pack::Reader::from_file_exact(resolved_path)
        .map_err(|err| format!("failed to read {}: {err}", resolved_path.display()))?;
    NNConfig::from_metadata(reader.metadata()).map_err(|err| {
        format!(
            "invalid model metadata in {}: {err}",
            resolved_path.display()
        )
    })
}

fn save_model(model: &PolicyValueNet, p: impl AsRef<Path>) {
    let mut store = BurnpackStore::from_file(p.as_ref()).overwrite(true);
    for (key, value) in model.config().to_metadata() {
        store = store.metadata(key, value);
    }
    model.save_into(&mut store).unwrap();
}

fn load_tensors_into(model: &mut PolicyValueNet, resolved_path: &Path) -> Result<(), String> {
    let mut store = BurnpackStore::from_file(resolved_path).auto_extension(false);
    let result = model
        .load_from(&mut store)
        .map_err(|err| format!("{err}"))?;
    if !result.unused.is_empty() {
        return Err(format!(
            "checkpoint contains unexpected unused tensors: {}",
            result.unused.join(", ")
        ));
    }
    Ok(())
}

fn try_load_model<const W: usize, const H: usize>(
    p: impl AsRef<Path>,
    num_moves: usize,
    device: &Device,
) -> Result<PolicyValueNet, String> {
    let resolved = resolve_burnpack_path(p.as_ref());
    let config = read_model_config(&resolved)?;
    let mut model = PolicyValueNet::new(W, H, num_moves, config, device);
    load_tensors_into(&mut model, &resolved)
        .map_err(|err| format!("failed to load model from {}: {err}", resolved.display()))?;
    Ok(model)
}

fn load_model<const W: usize, const H: usize>(
    p: impl AsRef<Path>,
    num_moves: usize,
    device: &Device,
) -> PolicyValueNet {
    try_load_model::<W, H>(p, num_moves, device).unwrap_or_else(|err| panic!("{err}"))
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
        let model = Box::new(try_load_model::<W, H>(path, num_moves, &device)?);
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

    pub fn select_move(&self, game: &mut GameState<W, H>) -> Option<NnMove> {
        let config = SearchConfig {
            all_possible_moves_idx: &self.all_possible_moves_idx,
            exploration_factor: self.exploration_factor,
            num_rollouts_per_state: self.num_rollouts_per_state.get(),
        };
        let search = MctsSearch::direct(config, &self.model, &self.device);
        search
            .search_best_move(&game.state, &mut game.visited)
            .expect("Direct evaluator cannot stop")
    }
}

fn resolve_train_nn_config(
    load_vars_path: Option<&Path>,
    overrides: NNConfigOverrides,
) -> Result<NNConfig, String> {
    match load_vars_path {
        None => Ok(overrides.resolve_default()),
        Some(path) => {
            let ckpt = read_model_config(&resolve_burnpack_path(path))?;
            overrides.validate_matches(ckpt)?;
            Ok(ckpt)
        }
    }
}

impl<const W: usize, const H: usize> Mcts<W, H> {
    #[cfg(test)]
    fn new(compute_device: ComputeDevice) -> Self {
        Self::with_params(compute_device, MctsParams::default())
    }

    fn with_params(compute_device: ComputeDevice, params: MctsParams) -> Self {
        assert!(params.batch_size > 0, "batch size must be positive");
        assert!(
            params.training_steps_per_epoch > 0,
            "training steps per epoch must be positive"
        );
        assert!(
            params.num_games_per_epoch > 0,
            "num games per epoch must be positive"
        );
        assert!(
            params.num_rollouts_per_state > 0,
            "num rollouts per state must be positive"
        );
        let all_possible_moves_idx = all_possible_moves_idx(W as i8, H as i8);
        let num_moves = all_possible_moves_idx.len();
        let device = compute_device.to_burn_device();
        let train_device = device.clone().autodiff();
        let model = PolicyValueNet::new(W, H, num_moves, params.nn_config, &train_device);
        let optim = AdamWConfig::new().with_weight_decay(1e-4).init();

        Self {
            all_possible_moves_idx,
            exploration_factor: params.exploration_factor,
            learning_rate: params.learning_rate,
            num_games_per_epoch: params.num_games_per_epoch,
            num_rollouts_per_state: params.num_rollouts_per_state,
            batch_size: params.batch_size,
            training_steps_per_epoch: params.training_steps_per_epoch,
            inference_batch_size: params.inference_batch_size,
            num_workers: params.num_workers,
            model,
            optim,
            device,
            compute_device,
        }
    }

    #[cfg(test)]
    fn save_vars(&self, p: impl AsRef<Path>) {
        save_model(&self.model.valid(), p);
    }

    fn try_load_vars(&mut self, p: impl AsRef<Path>) -> Result<(), String> {
        let resolved = resolve_burnpack_path(p.as_ref());
        let file_config = read_model_config(&resolved)?;
        let model_config = self.model.config();
        if file_config != model_config {
            return Err(format!(
                "checkpoint NN config {:?} in {} does not match model config {:?}",
                file_config,
                resolved.display(),
                model_config
            ));
        }
        load_tensors_into(&mut self.model, &resolved)
            .map_err(|err| format!("failed to load model from {}: {err}", resolved.display()))
    }

    fn load_vars(&mut self, p: impl AsRef<Path>) {
        self.try_load_vars(p).unwrap_or_else(|err| panic!("{err}"));
    }

    fn search_config(&self) -> SearchConfig<'_> {
        SearchConfig {
            all_possible_moves_idx: &self.all_possible_moves_idx,
            exploration_factor: self.exploration_factor,
            num_rollouts_per_state: self.num_rollouts_per_state,
        }
    }

    fn search_with<'a>(&'a self, model: &'a PolicyValueNet) -> MctsSearch<'a, W, H> {
        MctsSearch::direct(self.search_config(), model, &self.device)
    }

    #[cfg(test)]
    fn with_search<R>(&self, f: impl FnOnce(MctsSearch<'_, W, H>) -> R) -> R {
        let model = self.model.valid();
        f(self.search_with(&model))
    }
}

struct EvalOutput {
    value: f32,
    policy_logits: Vec<f32>,
}

enum LeafEvaluator<'a, const W: usize, const H: usize> {
    Direct {
        model: &'a PolicyValueNet,
        device: &'a Device,
    },
    Batched {
        worker: &'a BatchWorker<BoardState<W, H>, EvalOutput>,
        model_id: usize,
    },
}

#[derive(Copy, Clone)]
struct SearchConfig<'a> {
    all_possible_moves_idx: &'a FxHashMap<Move, usize>,
    exploration_factor: f32,
    num_rollouts_per_state: usize,
}

struct MctsSearch<'a, const W: usize, const H: usize> {
    config: SearchConfig<'a>,
    evaluator: LeafEvaluator<'a, W, H>,
}

impl<'a, const W: usize, const H: usize> MctsSearch<'a, W, H> {
    fn direct(config: SearchConfig<'a>, model: &'a PolicyValueNet, device: &'a Device) -> Self {
        Self {
            config,
            evaluator: LeafEvaluator::Direct { model, device },
        }
    }

    fn batched(
        config: SearchConfig<'a>,
        worker: &'a BatchWorker<BoardState<W, H>, EvalOutput>,
        model_id: usize,
    ) -> Self {
        Self {
            config,
            evaluator: LeafEvaluator::Batched { worker, model_id },
        }
    }
}

impl<const W: usize, const H: usize> MctsSearch<'_, W, H> {
    fn value_and_policy(
        &self,
        state: &BoardState<W, H>,
    ) -> Result<(f32, FxHashMap<Move, f32>), Stopped> {
        let EvalOutput {
            value,
            policy_logits,
        } = match self.evaluator {
            LeafEvaluator::Direct { model, device } => {
                let xs = boards_to_tensor([(&state.board, state.player)], device);

                let (pt, vt) = model.forward(xs);

                let [v_batch] = vt.dims();
                let [p_batch, _] = pt.dims();
                assert_eq!(v_batch, 1);
                assert_eq!(p_batch, 1);

                EvalOutput {
                    value: vt.into_scalar::<f32>(),
                    policy_logits: pt.into_data().try_to_vec::<f32>().unwrap(),
                }
            }
            LeafEvaluator::Batched { worker, model_id } => worker.infer(model_id, state.clone())?,
        };

        Ok((
            value,
            move_probabilities(&policy_logits, self.config.all_possible_moves_idx, state),
        ))
    }

    fn perform_one_rollout(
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

    fn create_node(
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

    fn get_examples(
        &self,
        starting_state: &BoardState<W, H>,
    ) -> Result<SelfPlayGame<W, H>, Stopped> {
        let mut state = starting_state.clone();
        let mut examples = Vec::<MctsExample<W, H>>::default();

        let mut visited = FxHashSet::default();
        let mut node = self.create_node(&state, &visited)?;
        let mut rng = thread_rng();
        loop {
            match &mut node {
                MctsNode::Parent(parent) => {
                    add_dirichlet_noise(
                        &mut parent.policy,
                        DIRICHLET_ALPHA,
                        DIRICHLET_NOISE_WEIGHT,
                        &mut rng,
                    );
                }
                MctsNode::Leaf { .. } => {}
            }
            // perform some rollouts from current depth
            for _ in 0..self.config.num_rollouts_per_state {
                self.perform_one_rollout(&mut node, &state, &mut visited)?;
            }
            match node {
                MctsNode::Leaf { result, .. } => {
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
                    });
                }
                MctsNode::Parent(mut parent) => {
                    let improved_policy = Mcts::<W, H>::node_improved_policy(&parent);
                    let m =
                        select_self_play_move(&parent, &improved_policy, examples.len(), &mut rng);
                    let next_state = state.make_move(m);
                    examples.push(MctsExample {
                        state: state.clone(),
                        policy: improved_policy,
                        reward: f32::NAN,
                    });
                    assert!(visited.insert(state));
                    node = parent.children.remove(&m).unwrap();
                    state = next_state;
                }
            }
        }
    }

    fn search_best_move(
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

    fn select_best_move(
        &self,
        state: &BoardState<W, H>,
        visited: &mut FxHashSet<BoardState<W, H>>,
    ) -> Result<Move, Stopped> {
        Ok(self
            .search_best_move(state, visited)?
            .expect("non-terminal root must be Parent")
            .mv)
    }

    fn play_vs_random(
        &self,
        starting_state: &BoardState<W, H>,
        model_player: Player,
        rng: &mut impl Rng,
    ) -> Result<GameOutcome, Stopped> {
        play_game(starting_state, |state, visited| {
            if state.player == model_player {
                self.select_best_move(state, visited)
            } else {
                let legal_moves = moves::all_legal_moves(&state.board, state.player);
                Ok(legal_moves[rng.gen_range(0..legal_moves.len())])
            }
        })
        .map(|(outcome, _)| outcome)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum EvalExecution {
    Direct {
        num_workers: Option<NonZeroUsize>,
    },
    Batched {
        inference_batch_size: NonZeroUsize,
        num_workers: NonZeroUsize,
    },
}

impl EvalExecution {
    fn for_device(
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

fn eval_batch_on_device<const W: usize, const H: usize>(
    model: &PolicyValueNet,
    device: &Device,
    states: &[BoardState<W, H>],
) -> Vec<EvalOutput> {
    let xs = boards_to_tensor(states.iter().map(|s| (&s.board, s.player)), device);
    let (pt, vt) = model.forward(xs);
    let [v_batch] = vt.dims();
    let [p_batch, num_moves] = pt.dims();
    assert_eq!(v_batch, states.len());
    assert_eq!(p_batch, states.len());
    let values = vt.into_data().try_to_vec::<f32>().unwrap();
    let logits = pt.into_data().try_to_vec::<f32>().unwrap();
    values
        .into_iter()
        .zip(logits.chunks_exact(num_moves))
        .map(|(value, row)| EvalOutput {
            value,
            policy_logits: row.to_vec(),
        })
        .collect()
}

fn run_batched_games<const W: usize, const H: usize, T: Send>(
    models: &[&PolicyValueNet],
    device: &Device,
    num_games: usize,
    inference_batch_size: NonZeroUsize,
    num_workers: NonZeroUsize,
    run_game: impl Fn(usize, &BatchWorker<BoardState<W, H>, EvalOutput>) -> Result<T, Stopped> + Sync,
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

        server.serve_all(|model_id, reqs| eval_batch_on_device(models[model_id], device, reqs));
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

fn eval_vs_random<const W: usize, const H: usize>(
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
            let outcome = search.play_vs_random(starting_state, model_player, &mut rng)?;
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

fn eval_match<const W: usize, const H: usize>(
    config: SearchConfig<'_>,
    model_a: &PolicyValueNet,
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
            let search_a = MctsSearch::direct(config, model_a, device);
            let search_b = MctsSearch::direct(config, model_b, device);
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
                let search_a = MctsSearch::batched(config, worker, 0);
                let search_b = MctsSearch::batched(config, worker, 1);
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

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct EvalStats {
    wins: usize,
    draws: usize,
    losses: usize,
}

impl EvalStats {
    fn record(&mut self, outcome: GameOutcome, player: Player) {
        match outcome {
            GameOutcome::Win(winner) if winner == player => self.wins += 1,
            GameOutcome::Win(_) => self.losses += 1,
            GameOutcome::Draw => self.draws += 1,
        }
    }

    fn games(&self) -> usize {
        self.wins + self.draws + self.losses
    }

    fn score(&self) -> f64 {
        let games = self.games();
        assert!(games > 0, "cannot compute score with zero games");
        (self.wins as f64 + 0.5 * self.draws as f64) / games as f64
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct MatchStats {
    as_white: EvalStats,
    as_black: EvalStats,
    total_plies: usize,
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

#[cfg_attr(test, derive(Clone))]
struct TrainingStats {
    white_wins: usize,
    black_wins: usize,
    draws: usize,
    positions_generated: usize,
    training_steps: usize,
    samples_trained: usize,
    value_loss: f64,
    policy_loss: f64,
}

impl TrainingStats {
    fn num_games(&self) -> usize {
        self.white_wins + self.black_wins + self.draws
    }

    fn avg_game_length(&self) -> f64 {
        let games = self.num_games();
        assert!(games > 0, "cannot compute avg_game_length with zero games");
        self.positions_generated as f64 / games as f64
    }
}

#[derive(Default)]
struct TrainingRunSummary {
    epochs: usize,
    games: usize,
    positions_generated: usize,
    optimizer_steps: usize,
    samples_trained: usize,
}

impl TrainingRunSummary {
    fn record_epoch(&mut self, stats: &TrainingStats) {
        let games = stats.num_games();
        assert!(games > 0, "epoch must contain at least one game");
        assert!(
            stats.positions_generated > 0,
            "epoch must generate at least one position"
        );
        self.epochs += 1;
        self.games += games;
        self.positions_generated += stats.positions_generated;
        self.optimizer_steps += stats.training_steps;
        self.samples_trained += stats.samples_trained;
    }

    fn avg_game_length(&self) -> f64 {
        assert!(
            self.games > 0,
            "cannot compute avg_game_length with zero games"
        );
        self.positions_generated as f64 / self.games as f64
    }

    fn samples_per_position(&self) -> f64 {
        assert!(
            self.positions_generated > 0,
            "cannot compute samples_per_position with zero positions"
        );
        self.samples_trained as f64 / self.positions_generated as f64
    }

    fn approx_epochs_in_buffer(&self, buffer_len: usize) -> f64 {
        assert!(
            self.epochs > 0 && self.positions_generated > 0,
            "cannot compute approx_epochs_in_buffer with zero epochs or positions"
        );
        (buffer_len as f64 * self.epochs as f64) / self.positions_generated as f64
    }
}

struct EpochModel<'a, const W: usize, const H: usize> {
    model: &'a PolicyValueNet,
    search_config: SearchConfig<'a>,
    device: &'a Device,
    eval_exec: EvalExecution,
}

impl<const W: usize, const H: usize> EpochModel<'_, W, H> {
    fn save_vars(&self, path: impl AsRef<Path>) {
        save_model(self.model, path);
    }

    fn eval_vs_random(&self, starting_state: &BoardState<W, H>, num_games: usize) -> EvalStats {
        eval_vs_random(
            self.search_config,
            self.model,
            self.device,
            self.eval_exec,
            starting_state,
            num_games,
        )
    }
}

struct EncodedBatchHost<const W: usize, const H: usize> {
    states: Vec<BoardState<W, H>>,
    vs: Vec<f32>,
    ps: Vec<f32>,
    num_moves: usize,
}

impl<const W: usize, const H: usize> EncodedBatchHost<W, H> {
    fn into_tensors(self, train_device: &Device) -> (usize, Tensor<4>, Tensor<1>, Tensor<2>) {
        let num_examples = self.states.len();
        let boards = boards_to_tensor(
            self.states.iter().map(|s| (&s.board, s.player)),
            train_device,
        );
        (
            num_examples,
            boards,
            Tensor::from_data(TensorData::new(self.vs, [num_examples]), train_device),
            Tensor::from_data(
                TensorData::new(self.ps, [num_examples, self.num_moves]),
                train_device,
            ),
        )
    }
}

fn encode_training_batch_host<const W: usize, const H: usize>(
    examples: &[&MctsExample<W, H>],
    all_possible_moves_idx: &FxHashMap<Move, usize>,
) -> EncodedBatchHost<W, H> {
    #[cfg(debug_assertions)]
    for e in examples {
        assert!(e.reward.is_finite());
        for p in e.policy.values() {
            assert!(p.is_finite());
        }
    }

    let num_examples = examples.len();
    let num_moves = all_possible_moves_idx.len();
    let states = examples.iter().map(|e| e.state.clone()).collect();
    let vs: Vec<f32> = examples.iter().map(|e| e.reward).collect();
    let mut ps = vec![0.0f32; num_examples * num_moves];
    for (i, e) in examples.iter().enumerate() {
        let row = &mut ps[i * num_moves..(i + 1) * num_moves];
        for (&m, &p) in &e.policy {
            let canonical_move = flip_move_for_player::<H>(m, e.state.player);
            row[all_possible_moves_idx[&canonical_move]] = p;
        }
    }

    EncodedBatchHost {
        states,
        vs,
        ps,
        num_moves,
    }
}

#[cfg(test)]
fn encode_training_batch<const W: usize, const H: usize>(
    examples: &[&MctsExample<W, H>],
    all_possible_moves_idx: &FxHashMap<Move, usize>,
    train_device: &Device,
) -> (Tensor<4>, Tensor<1>, Tensor<2>) {
    let (_, boards, vs, ps) =
        encode_training_batch_host(examples, all_possible_moves_idx).into_tensors(train_device);
    (boards, vs, ps)
}

fn sample_training_batch<const W: usize, const H: usize>(
    replay: &Mutex<SharedReplay<'_, W, H>>,
    batch_size: usize,
    all_possible_moves_idx: &FxHashMap<Move, usize>,
    train_device: &Device,
    rng: &mut impl Rng,
) -> (usize, Tensor<4>, Tensor<1>, Tensor<2>) {
    let host_batch = {
        let state = replay
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let batch = state.buffer.sample_batch(batch_size, rng);
        encode_training_batch_host(&batch, all_possible_moves_idx)
    };
    host_batch.into_tensors(train_device)
}

struct TrainingStepStats {
    samples_trained: usize,
    value_loss: f64,
    policy_loss: f64,
}

impl TrainingStats {
    fn from_epoch(
        pending: PendingEpochGames,
        training_steps: usize,
        step_stats: TrainingStepStats,
    ) -> Self {
        Self {
            white_wins: pending.white_wins,
            black_wins: pending.black_wins,
            draws: pending.draws,
            positions_generated: pending.positions_generated,
            training_steps,
            samples_trained: step_stats.samples_trained,
            value_loss: step_stats.value_loss,
            policy_loss: step_stats.policy_loss,
        }
    }
}

fn join_worker_handles(handles: Vec<std::thread::ScopedJoinHandle<'_, ()>>) {
    let mut first_panic = None;
    for handle in handles {
        if let Err(payload) = handle.join() {
            if first_panic.is_none() {
                first_panic = Some(payload);
            }
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
}

fn run_training_steps(
    mut model: PolicyValueNet,
    optim: &mut ModuleOptimizer,
    learning_rate: f64,
    training_steps: usize,
    mut sample_encoded_batch: impl FnMut() -> (usize, Tensor<4>, Tensor<1>, Tensor<2>),
) -> (PolicyValueNet, TrainingStepStats) {
    assert!(training_steps > 0, "training steps must be positive");
    let mut value_loss_sum: Option<Tensor<1>> = None;
    let mut policy_loss_sum: Option<Tensor<1>> = None;
    let mut samples_trained = 0;
    for _ in 0..training_steps {
        let (batch_len, xs, target_vs, target_ps) = sample_encoded_batch();
        samples_trained += batch_len;

        let (ps, vs) = model.forward(xs);
        let vs_loss = MseLoss::new().forward(vs, target_vs, Reduction::Mean);
        let ps_loss = -(target_ps * activation::log_softmax(ps, 1))
            .sum_dim(1)
            .mean();
        let vs_detached = vs_loss.clone().detach();
        let ps_detached = ps_loss.clone().detach();
        value_loss_sum = Some(match value_loss_sum {
            Some(acc) => acc + vs_detached,
            None => vs_detached,
        });
        policy_loss_sum = Some(match policy_loss_sum {
            Some(acc) => acc + ps_detached,
            None => ps_detached,
        });

        let loss = vs_loss + ps_loss;
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(learning_rate, model, grads);
    }

    let steps = training_steps as f64;
    let total_value_loss = value_loss_sum.unwrap().into_scalar::<f32>() as f64;
    let total_policy_loss = policy_loss_sum.unwrap().into_scalar::<f32>() as f64;
    (
        model,
        TrainingStepStats {
            samples_trained,
            value_loss: total_value_loss / steps,
            policy_loss: total_policy_loss / steps,
        },
    )
}

#[derive(Default)]
struct PendingEpochGames {
    white_wins: usize,
    black_wins: usize,
    draws: usize,
    positions_generated: usize,
}

impl PendingEpochGames {
    fn num_games(&self) -> usize {
        self.white_wins + self.black_wins + self.draws
    }

    fn record(&mut self, outcome: GameOutcome, positions: usize) {
        match outcome {
            GameOutcome::Win(Player::White) => self.white_wins += 1,
            GameOutcome::Win(Player::Black) => self.black_wins += 1,
            GameOutcome::Draw => self.draws += 1,
        }
        self.positions_generated += positions;
    }
}

struct SharedReplay<'a, const W: usize, const H: usize> {
    buffer: &'a mut ReplayBuffer<W, H>,
    pending: PendingEpochGames,
    worker_panicked: bool,
}

struct StopGuard<'a>(&'a AtomicBool);

impl Drop for StopGuard<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct WorkerGuard<'a, 'buf, const W: usize, const H: usize> {
    stop: &'a AtomicBool,
    replay: &'a Mutex<SharedReplay<'buf, W, H>>,
    condvar: &'a Condvar,
}

impl<const W: usize, const H: usize> Drop for WorkerGuard<'_, '_, W, H> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.stop.store(true, Ordering::Release);
            let mut state = self
                .replay
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.worker_panicked = true;
            drop(state);
            self.condvar.notify_all();
        }
    }
}

impl<const W: usize, const H: usize> Mcts<W, H> {
    // (board, vs, ps)
    #[cfg(test)]
    fn examples_to_training_data(
        &self,
        examples: &[&MctsExample<W, H>],
    ) -> (Tensor<4>, Tensor<1>, Tensor<2>) {
        let train_device = self.device.clone().autodiff();
        encode_training_batch(examples, &self.all_possible_moves_idx, &train_device)
    }

    fn best_move(&self, node: &MctsNode) -> Move {
        match node {
            MctsNode::Leaf { .. } => panic!("evaluating leaf node?"),
            MctsNode::Parent(parent) => parent.best_move(),
        }
    }

    fn node_improved_policy(node: &MctsParent) -> FxHashMap<Move, f32> {
        let total_n: u32 = node.children.values().map(MctsNode::n).sum();
        assert!(total_n > 0);
        debug_assert_eq!(total_n, node.n.get() - 1);
        let total_n = total_n as f32;
        node.children
            .iter()
            .map(|(&m, c)| (m, c.n() as f32 / total_n))
            .collect()
    }

    fn train_epochs(
        self,
        starting_state: &BoardState<W, H>,
        replay_buffer: &mut ReplayBuffer<W, H>,
        epochs: usize,
        on_epoch: impl FnMut(usize, &TrainingStats, &EpochModel<'_, W, H>),
    ) -> Self {
        match EvalExecution::for_device(
            self.compute_device,
            self.inference_batch_size,
            self.num_workers,
        ) {
            EvalExecution::Direct { num_workers } => {
                self.train_epochs_cpu(starting_state, replay_buffer, epochs, num_workers, on_epoch)
            }
            EvalExecution::Batched {
                inference_batch_size,
                num_workers,
            } => self.train_epochs_batched(
                starting_state,
                replay_buffer,
                epochs,
                inference_batch_size,
                num_workers,
                on_epoch,
            ),
        }
    }

    fn train_epochs_cpu(
        self,
        starting_state: &BoardState<W, H>,
        replay_buffer: &mut ReplayBuffer<W, H>,
        epochs: usize,
        num_workers: Option<NonZeroUsize>,
        mut on_epoch: impl FnMut(usize, &TrainingStats, &EpochModel<'_, W, H>),
    ) -> Self {
        if epochs == 0 {
            return self;
        }

        let Self {
            all_possible_moves_idx,
            exploration_factor,
            learning_rate,
            num_rollouts_per_state,
            num_games_per_epoch,
            batch_size,
            training_steps_per_epoch,
            inference_batch_size,
            num_workers: stored_num_workers,
            mut model,
            mut optim,
            device,
            compute_device,
        } = self;

        let search_config = SearchConfig {
            all_possible_moves_idx: &all_possible_moves_idx,
            exploration_factor,
            num_rollouts_per_state,
        };
        let eval_exec = EvalExecution::Direct { num_workers };

        let worker_count = num_workers
            .map(NonZeroUsize::get)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(1)
                    .saturating_sub(1)
                    .max(1)
            })
            .min(epochs.saturating_mul(num_games_per_epoch));

        let replay = Mutex::new(SharedReplay {
            buffer: replay_buffer,
            pending: PendingEpochGames::default(),
            worker_panicked: false,
        });
        let condvar = Condvar::new();
        let latest_model = RwLock::new(Arc::new(model.valid()));
        let stop = AtomicBool::new(false);
        let train_device = device.clone().autodiff();

        let model = std::thread::scope(|s| {
            let stop_guard = StopGuard(&stop);
            let handles: Vec<_> = (0..worker_count)
                .map(|_| {
                    s.spawn(|| {
                        let _worker_guard = WorkerGuard {
                            stop: &stop,
                            replay: &replay,
                            condvar: &condvar,
                        };
                        while !stop.load(Ordering::Acquire) {
                            let worker_model = Arc::clone(&latest_model.read().unwrap());

                            let search = MctsSearch::direct(search_config, &worker_model, &device);
                            let game = search
                                .get_examples(starting_state)
                                .expect("Direct evaluator cannot stop");

                            let Ok(mut state) = replay.lock() else {
                                break;
                            };
                            if stop.load(Ordering::Acquire) {
                                break;
                            }
                            let num_examples = game.examples.len();
                            state.buffer.push(game.examples);
                            state.pending.record(game.outcome, num_examples);
                            drop(state);
                            condvar.notify_one();
                        }
                    })
                })
                .collect();

            let mut rng = thread_rng();
            for epoch in 0..epochs {
                let Ok(guard) = replay.lock() else {
                    break;
                };
                let Ok(mut state) = condvar.wait_while(guard, |state| {
                    !state.worker_panicked && state.pending.num_games() < num_games_per_epoch
                }) else {
                    break;
                };
                if state.worker_panicked {
                    break;
                }

                let pending = std::mem::take(&mut state.pending);
                assert!(
                    !state.buffer.is_empty(),
                    "replay buffer is empty after self-play"
                );
                assert!(
                    pending.positions_generated > 0,
                    "epoch generated zero positions"
                );
                if epoch + 1 == epochs {
                    stop.store(true, Ordering::Release);
                }
                drop(state);

                let (updated_model, step_stats) = run_training_steps(
                    model,
                    &mut optim,
                    learning_rate,
                    training_steps_per_epoch,
                    || {
                        sample_training_batch(
                            &replay,
                            batch_size,
                            &all_possible_moves_idx,
                            &train_device,
                            &mut rng,
                        )
                    },
                );
                model = updated_model;

                let valid_model = Arc::new(model.valid());
                *latest_model.write().unwrap() = Arc::clone(&valid_model);

                let stats =
                    TrainingStats::from_epoch(pending, training_steps_per_epoch, step_stats);
                let epoch_model = EpochModel {
                    model: &valid_model,
                    search_config,
                    device: &device,
                    eval_exec,
                };
                on_epoch(epoch, &stats, &epoch_model);
            }

            drop(stop_guard);
            join_worker_handles(handles);
            model
        });

        Self {
            all_possible_moves_idx,
            exploration_factor,
            learning_rate,
            num_rollouts_per_state,
            num_games_per_epoch,
            batch_size,
            training_steps_per_epoch,
            inference_batch_size,
            num_workers: stored_num_workers,
            model,
            optim,
            device,
            compute_device,
        }
    }

    fn train_epochs_batched(
        self,
        starting_state: &BoardState<W, H>,
        replay_buffer: &mut ReplayBuffer<W, H>,
        epochs: usize,
        inference_batch_size: NonZeroUsize,
        num_workers: NonZeroUsize,
        mut on_epoch: impl FnMut(usize, &TrainingStats, &EpochModel<'_, W, H>),
    ) -> Self {
        if epochs == 0 {
            return self;
        }

        let Self {
            all_possible_moves_idx,
            exploration_factor,
            learning_rate,
            num_rollouts_per_state,
            num_games_per_epoch,
            batch_size,
            training_steps_per_epoch,
            inference_batch_size: stored_inference_batch_size,
            num_workers: stored_num_workers,
            mut model,
            mut optim,
            device,
            compute_device,
        } = self;

        let search_config = SearchConfig {
            all_possible_moves_idx: &all_possible_moves_idx,
            exploration_factor,
            num_rollouts_per_state,
        };
        let eval_exec = EvalExecution::Batched {
            inference_batch_size,
            num_workers,
        };
        let worker_count = num_workers
            .get()
            .min(epochs.saturating_mul(num_games_per_epoch));

        let replay = Mutex::new(SharedReplay {
            buffer: replay_buffer,
            pending: PendingEpochGames::default(),
            worker_panicked: false,
        });
        let stop = AtomicBool::new(false);
        let train_device = device.clone().autodiff();

        let model = std::thread::scope(|s| {
            // Owned inside the scope before spawning workers so any panic (including thread spawn,
            // training, or `on_epoch`) sets `stop` and closes the batch queue before
            // `std::thread::scope` joins worker threads.
            let (mut server, workers) = BatchQueue::channel(
                1,
                worker_count,
                inference_batch_size.get(),
                DEFAULT_FLUSH_TIMEOUT,
            );
            let stop_guard = StopGuard(&stop);
            let handles: Vec<_> = workers
                .into_iter()
                .map(|worker| {
                    let replay = &replay;
                    let stop = &stop;
                    s.spawn(move || {
                        while !stop.load(Ordering::Acquire) {
                            let search = MctsSearch::batched(search_config, &worker, 0);
                            let Ok(game) = search.get_examples(starting_state) else {
                                break;
                            };

                            let should_stop = {
                                let mut state = replay
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                if stop.load(Ordering::Acquire) {
                                    true
                                } else {
                                    let num_examples = game.examples.len();
                                    state.buffer.push(game.examples);
                                    state.pending.record(game.outcome, num_examples);
                                    false
                                }
                            };
                            if should_stop {
                                break;
                            }
                            worker.notify_server();
                        }
                    })
                })
                .collect();

            let mut rng = thread_rng();
            let mut valid_model = Some(model.valid());

            for epoch in 0..epochs {
                {
                    let eval_model = valid_model
                        .as_ref()
                        .expect("valid_model must be populated at epoch start");
                    server.serve_until(
                        || {
                            let state = replay
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            state.pending.num_games() >= num_games_per_epoch
                        },
                        |_model_id, reqs| eval_batch_on_device(eval_model, &device, reqs),
                    );
                }
                // Drop the inference copy before training to avoid retaining duplicate GPU weights.
                valid_model = None;

                if server.worker_panicked() {
                    break;
                }

                let pending = {
                    let mut state = replay
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let pending = std::mem::take(&mut state.pending);
                    assert!(
                        pending.num_games() >= num_games_per_epoch,
                        "self-play ended early with {} games (expected at least {})",
                        pending.num_games(),
                        num_games_per_epoch
                    );
                    assert!(
                        !state.buffer.is_empty(),
                        "replay buffer is empty after self-play"
                    );
                    assert!(
                        pending.positions_generated > 0,
                        "epoch generated zero positions"
                    );
                    if epoch + 1 == epochs {
                        stop.store(true, Ordering::Release);
                    }
                    pending
                };
                if epoch + 1 == epochs {
                    server.close();
                }

                let (updated_model, step_stats) = run_training_steps(
                    model,
                    &mut optim,
                    learning_rate,
                    training_steps_per_epoch,
                    || {
                        sample_training_batch(
                            &replay,
                            batch_size,
                            &all_possible_moves_idx,
                            &train_device,
                            &mut rng,
                        )
                    },
                );
                model = updated_model;

                let refreshed = model.valid();
                let stats =
                    TrainingStats::from_epoch(pending, training_steps_per_epoch, step_stats);
                let epoch_model = EpochModel {
                    model: &refreshed,
                    search_config,
                    device: &device,
                    eval_exec,
                };
                on_epoch(epoch, &stats, &epoch_model);

                if epoch + 1 < epochs {
                    valid_model = Some(refreshed);
                }
            }

            drop(stop_guard);
            drop(server);
            join_worker_handles(handles);
            model
        });

        Self {
            all_possible_moves_idx,
            exploration_factor,
            learning_rate,
            num_rollouts_per_state,
            num_games_per_epoch,
            batch_size,
            training_steps_per_epoch,
            inference_batch_size: stored_inference_batch_size,
            num_workers: stored_num_workers,
            model,
            optim,
            device,
            compute_device,
        }
    }
}

fn checkpoint_path(base: &Path, epoch: usize) -> PathBuf {
    let stem = base
        .file_stem()
        .expect("save_vars_path must have a file name");
    let mut name = OsString::from(stem);
    name.push(format!("_epoch_{epoch}"));
    if let Some(ext) = base.extension() {
        name.push(".");
        name.push(ext);
    }
    base.with_file_name(name)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainAiConfig {
    pub load_vars_path: Option<PathBuf>,
    pub save_vars_path: Option<PathBuf>,
    pub stats_path: Option<PathBuf>,
    pub epochs: usize,
    pub learning_rate: f64,
    pub exploration_factor: f32,
    pub num_games_per_epoch: usize,
    pub num_rollouts_per_state: usize,
    pub batch_size: NonZeroUsize,
    pub training_steps_per_epoch: NonZeroUsize,
    pub inference_batch_size: NonZeroUsize,
    pub num_workers: Option<NonZeroUsize>,
    pub nn_config_overrides: NNConfigOverrides,
    pub device: ComputeDevice,
}

pub fn train_ai(config: TrainAiConfig) {
    let TrainAiConfig {
        load_vars_path,
        save_vars_path,
        stats_path,
        epochs,
        learning_rate,
        exploration_factor,
        num_games_per_epoch,
        num_rollouts_per_state,
        batch_size,
        training_steps_per_epoch,
        inference_batch_size,
        num_workers,
        nn_config_overrides,
        device: compute_device,
    } = config;
    let nn_config = resolve_train_nn_config(load_vars_path.as_deref(), nn_config_overrides)
        .unwrap_or_else(|err| panic!("{err}"));
    info!("device: {compute_device}");
    info!("NN config: {nn_config:?}");

    let mut stats_file = stats_path.map(|p| {
        let mut file = File::create(p).unwrap();
        writeln!(
            file,
            "epoch,value_loss,policy_loss,total_loss,white_wins,black_wins,draws,avg_game_length"
        )
        .unwrap();
        file
    });
    let mut state = BoardState {
        board: presets::los_alamos(),
        player: Player::White,
    };

    let params = MctsParams {
        exploration_factor,
        learning_rate,
        num_games_per_epoch,
        num_rollouts_per_state,
        batch_size: batch_size.get(),
        training_steps_per_epoch: training_steps_per_epoch.get(),
        inference_batch_size,
        num_workers,
        nn_config,
    };
    let mut mcts = Mcts::with_params(compute_device, params);
    if let Some(load) = &load_vars_path {
        info!("loading weights from {load:?}");
        mcts.load_vars(load);
    }
    let mut replay_buffer = ReplayBuffer::new(REPLAY_BUFFER_CAPACITY);
    let mut run_summary = TrainingRunSummary::default();
    let train_timer = Timer::new();
    let mut epoch_timer = Timer::new();
    mcts = mcts.train_epochs(
        &state,
        &mut replay_buffer,
        epochs,
        |epoch, stats, epoch_model| {
            info!("-- epoch {epoch}/{epochs}");
            run_summary.record_epoch(stats);

            info!(
                "outcomes: white={} black={} draw={} avg_len={:.1}",
                stats.white_wins,
                stats.black_wins,
                stats.draws,
                stats.avg_game_length()
            );
            info!("value loss:  {}", stats.value_loss);
            info!("policy loss: {}", stats.policy_loss);

            if let Some(s) = &mut stats_file {
                writeln!(
                    s,
                    "{},{},{},{},{},{},{},{}",
                    epoch,
                    stats.value_loss,
                    stats.policy_loss,
                    stats.value_loss + stats.policy_loss,
                    stats.white_wins,
                    stats.black_wins,
                    stats.draws,
                    stats.avg_game_length(),
                )
                .unwrap();
            }

            if let Some(save) = &save_vars_path {
                info!("saving weights to {save:?}");
                epoch_model.save_vars(save);
                if epoch.is_multiple_of(CHECKPOINT_INTERVAL_EPOCHS) {
                    let checkpoint = checkpoint_path(save, epoch);
                    info!("saving checkpoint to {checkpoint:?}");
                    epoch_model.save_vars(&checkpoint);
                }
            }
            let elapsed = std::mem::replace(&mut epoch_timer, Timer::new()).elapsed();
            info!("epoch {epoch} took {elapsed:?}");

            if epoch.is_multiple_of(EVAL_INTERVAL_EPOCHS) {
                let eval = epoch_model.eval_vs_random(&state, EVAL_GAMES);
                info!(
                    "eval vs random ({} games): W={} D={} L={} score={:.3}",
                    eval.games(),
                    eval.wins,
                    eval.draws,
                    eval.losses,
                    eval.score()
                );
                epoch_timer = Timer::new();
            }
        },
    );

    if epochs > 0 {
        let total_elapsed = train_timer.elapsed();
        let buffer_len = replay_buffer.len();
        let buffer_capacity = replay_buffer.capacity();
        let buffer_fill_pct = 100.0 * buffer_len as f64 / buffer_capacity as f64;
        info!(
            "training summary: epochs={} games={} positions={} avg_len={:.1} elapsed={:?}",
            run_summary.epochs,
            run_summary.games,
            run_summary.positions_generated,
            run_summary.avg_game_length(),
            total_elapsed,
        );
        info!(
            "replay buffer: {}/{} ({:.1}% full, ~{:.1} epochs)",
            buffer_len,
            buffer_capacity,
            buffer_fill_pct,
            run_summary.approx_epochs_in_buffer(buffer_len),
        );
        info!(
            "training reuse: steps={} samples={} samples_per_pos={:.2}",
            run_summary.optimizer_steps,
            run_summary.samples_trained,
            run_summary.samples_per_position(),
        );
    }

    println!("---------------------------");
    println!("playing game...");
    let valid_model = mcts.model.valid();
    let search = mcts.search_with(&valid_model);
    let mut visited = FxHashSet::default();
    let mut node = search
        .create_node(&state, &visited)
        .expect("Direct evaluator cannot stop");
    loop {
        println!("move {}", visited.len());
        println!("{:?}", state.board);
        if let Some(res) = state.game_result(&visited) {
            match res.outcome(state.player) {
                GameOutcome::Draw => println!("draw"),
                GameOutcome::Win(Player::White) => println!("white wins"),
                GameOutcome::Win(Player::Black) => println!("black wins"),
            }
            break;
        }
        for _ in 0..num_rollouts_per_state {
            search
                .perform_one_rollout(&mut node, &state, &mut visited)
                .expect("Direct evaluator cannot stop");
        }
        let m = mcts.best_move(&node);
        assert!(visited.insert(state.clone()));
        state = state.make_move(m);
        node = match node {
            MctsNode::Leaf { .. } => panic!("evaluating leaf node?"),
            MctsNode::Parent(mut parent) => parent.children.remove(&m).unwrap(),
        };
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchConfig {
    pub model_a_path: PathBuf,
    pub model_b_path: PathBuf,
    pub num_games: usize,
    pub num_rollouts_per_state: NonZeroUsize,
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
            "match device={}, seed={seed}, games={}, rollouts={}, exploration={}, opening_plies={}, workers={}",
            config.device,
            config.num_games,
            config.num_rollouts_per_state,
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
            "match device={}, seed={seed}, games={}, rollouts={}, exploration={}, opening_plies={}, inference_batch_size={}, workers={}",
            config.device,
            config.num_games,
            config.num_rollouts_per_state,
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

    info!("loading model A from {:?}", config.model_a_path);
    let model_a = load_model::<6, 6>(&config.model_a_path, num_moves, &device);
    info!("model A config: {:?}", model_a.config());
    info!("loading model B from {:?}", config.model_b_path);
    let model_b = load_model::<6, 6>(&config.model_b_path, num_moves, &device);
    info!("model B config: {:?}", model_b.config());

    let search_config = SearchConfig {
        all_possible_moves_idx: &all_possible_moves_idx,
        exploration_factor: config.exploration_factor,
        num_rollouts_per_state: config.num_rollouts_per_state.get(),
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let openings = generate_openings(
        &starting_state,
        config.num_games / 2,
        config.opening_plies,
        &mut rng,
    );

    let timer = Timer::new();
    let stats = eval_match(search_config, &model_a, &model_b, &device, exec, &openings);
    let elapsed = timer.elapsed();

    let overall = stats.overall();
    let score = stats.score();
    let elo_str = match elo_diff(score) {
        Some(elo) => format!("{elo:+.1}"),
        None if score >= 1.0 => "+inf".to_string(),
        None => "-inf".to_string(),
    };
    println!("Model A: {}", config.model_a_path.display());
    println!("Model B: {}", config.model_b_path.display());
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
    use crate::board::presets;
    use crate::piece::Piece;

    use super::*;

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

        let mcts = Mcts::new(ComputeDevice::Cpu);
        let game = mcts.with_search(|s| s.get_examples(&state).unwrap());
        assert_eq!(game.outcome, GameOutcome::Win(Player::White));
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

        let mcts = Mcts::new(ComputeDevice::Cpu);
        let game = mcts.with_search(|s| s.get_examples(&state).unwrap());
        assert_eq!(game.outcome, GameOutcome::Win(Player::Black));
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

    fn forced_cycle_state() -> BoardState<1, 6> {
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

    #[test]
    fn test_get_examples_immediate_draw_repetition() {
        let state = forced_cycle_state();

        let mcts = Mcts::new(ComputeDevice::Cpu);
        let game = mcts.with_search(|s| s.get_examples(&state).unwrap());
        assert_eq!(game.outcome, GameOutcome::Draw);
        assert_eq!(game.examples.len(), 4);
        for e in game.examples {
            assert_eq!(e.reward, 0.0);
        }
    }

    #[test]
    fn test_get_examples_draw_repetition_beyond_rollout_depth() {
        let state = forced_cycle_state();
        let params = MctsParams {
            num_rollouts_per_state: 3,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let game = mcts.with_search(|s| s.get_examples(&state).unwrap());
        assert_eq!(game.outcome, GameOutcome::Draw);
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

        let mcts = Mcts::with_params(ComputeDevice::Cpu, MctsParams::for_testing());
        let valid_model = mcts.model.valid();
        let search = mcts.search_with(&valid_model);

        // Reaching stalemate after White's forced push yields a draw example.
        let game = search.get_examples(&pre_stalemate).unwrap();
        assert_eq!(game.outcome, GameOutcome::Draw);
        let examples = game.examples;
        assert_eq!(examples.len(), 1);
        assert_eq!(examples[0].reward, 0.0);
        assert_eq!(examples[0].state.player, Player::White);
        assert_eq!(examples[0].policy.len(), 1);
        assert_eq!(examples[0].policy[&forced_push], 1.0);

        // Starting directly from the already-stalemated state returns no examples.
        let stalemated_game = search.get_examples(&stalemated).unwrap();
        assert_eq!(stalemated_game.outcome, GameOutcome::Draw);
        assert!(stalemated_game.examples.is_empty());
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

        let mcts = Mcts::<3, 3>::new(ComputeDevice::Cpu);
        let valid_model = mcts.model.valid();
        let search = mcts.search_with(&valid_model);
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

        let mcts = Mcts::with_params(ComputeDevice::Cpu, MctsParams::for_testing());
        let game = mcts.with_search(|s| s.get_examples(&state).unwrap());
        let examples = game.examples;
        assert!(examples.len() > 4);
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

        let mcts = Mcts::new(ComputeDevice::Cpu);
        let (v, p) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        assert!((-1.0..=1.0).contains(&v));
        let prob_sum = p.iter().fold(0.0, |total, (_, &p)| total + p);
        assert!(prob_sum > 0.99 && prob_sum < 1.01);

        let xs = boards_to_tensor([(&state.board, state.player)], &mcts.device);
        let (pt, _) = mcts.model.valid().forward(xs);
        let raw_logits = pt.into_data().try_to_vec::<f32>().unwrap();
        let expected = move_probabilities(&raw_logits, &mcts.all_possible_moves_idx, &state);
        assert_eq!(p, expected);
    }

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

    #[test]
    fn test_mcts_white_black() {
        let mcts = Mcts::new(ComputeDevice::Cpu);
        let valid_model = mcts.model.valid();
        let search = mcts.search_with(&valid_model);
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
        let mcts = Mcts::with_params(ComputeDevice::Cpu, MctsParams::for_testing());
        let state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let valid_model = mcts.model.valid();
        let search = mcts.search_with(&valid_model);
        let mut visited = FxHashSet::default();
        let mut node = search.create_node(&state, &visited).unwrap();
        for _ in 0..20 {
            search
                .perform_one_rollout(&mut node, &state, &mut visited)
                .unwrap();
        }
        assert_eq!(
            mcts.best_move(&node),
            Move {
                from: Coord::new(0, 0),
                to: Coord::new(1, 1)
            }
        );
    }

    #[test]
    fn test_replay_buffer_fifo_and_sampling() {
        let make_example = |reward: f32| MctsExample::<1, 2> {
            state: BoardState {
                board: BoardSquare::default(),
                player: Player::White,
            },
            policy: FxHashMap::default(),
            reward,
        };

        let mut rng = StdRng::seed_from_u64(42);
        let mut buf = ReplayBuffer::<1, 2>::new(3);
        assert!(buf.is_empty());

        // Clamps batch size to buffer length when len < batch_size.
        buf.push([make_example(1.0), make_example(2.0)]);
        assert_eq!(buf.examples.len(), 2);
        let batch = buf.sample_batch(10, &mut rng);
        assert_eq!(batch.len(), 2);
        let mut rewards: Vec<f32> = batch.iter().map(|e| e.reward).collect();
        rewards.sort_by(f32::total_cmp);
        assert_eq!(rewards, vec![1.0, 2.0]);

        // Evicts oldest entries FIFO when exceeding capacity across pushes.
        buf.push([make_example(3.0), make_example(4.0)]);
        let stored: Vec<f32> = buf.examples.iter().map(|e| e.reward).collect();
        assert_eq!(stored, vec![2.0, 3.0, 4.0]);

        // Single-push overflow keeps only the newest `capacity` entries.
        buf.push([
            make_example(5.0),
            make_example(6.0),
            make_example(7.0),
            make_example(8.0),
        ]);
        let stored: Vec<f32> = buf.examples.iter().map(|e| e.reward).collect();
        assert_eq!(stored, vec![6.0, 7.0, 8.0]);

        // Samples distinct entries without replacement across draws.
        let mut seen = HashSet::new();
        for _ in 0..20 {
            let batch = buf.sample_batch(2, &mut rng);
            assert_eq!(batch.len(), 2);
            let r0 = batch[0].reward.to_bits();
            let r1 = batch[1].reward.to_bits();
            assert_ne!(r0, r1);
            assert!([6.0, 7.0, 8.0].contains(&batch[0].reward));
            assert!([6.0, 7.0, 8.0].contains(&batch[1].reward));
            seen.insert(r0);
            seen.insert(r1);
        }
        assert_eq!(seen.len(), 3);
    }

    fn train_one_epoch<const W: usize, const H: usize>(
        mcts: Mcts<W, H>,
        starting_state: &BoardState<W, H>,
        replay_buffer: &mut ReplayBuffer<W, H>,
    ) -> (Mcts<W, H>, TrainingStats) {
        let mut recorded = None;
        let trained = mcts.train_epochs(starting_state, replay_buffer, 1, |epoch, stats, _| {
            assert_eq!(epoch, 0);
            assert!(recorded.is_none());
            recorded = Some(stats.clone());
        });
        (trained, recorded.expect("expected on_epoch callback"))
    }

    #[test]
    fn test_mcts_train_smoke() {
        let board = BoardSquare::<1, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
        ]);
        let state = BoardState {
            board,
            player: Player::White,
        };
        let params = MctsParams {
            num_games_per_epoch: 1,
            num_rollouts_per_state: 4,
            ..MctsParams::for_testing()
        };
        let batch_size = params.batch_size;
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        assert!(mcts.optim.to_record().is_empty());
        let mut replay_buffer = ReplayBuffer::new(256);

        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let (trained, stats) = train_one_epoch(mcts, &state, &mut replay_buffer);
        assert_eq!(stats.white_wins, 0);
        assert!(stats.black_wins >= 1);
        assert_eq!(stats.draws, 0);
        assert_eq!(stats.num_games(), stats.black_wins);
        assert_eq!(stats.positions_generated, stats.num_games() * 2);
        assert_eq!(stats.training_steps, 2);
        assert_eq!(
            stats.samples_trained,
            stats.training_steps * batch_size.min(replay_buffer.len())
        );
        assert_eq!(stats.avg_game_length(), 2.0);
        assert!(stats.value_loss.is_finite());
        assert!(stats.policy_loss.is_finite());
        assert_eq!(replay_buffer.len(), stats.positions_generated);
        assert_eq!(replay_buffer.capacity(), 256);
        let record1 = trained.optim.to_record();
        assert!(!record1.is_empty());
        let (after_v, _) = trained.with_search(|s| s.value_and_policy(&state).unwrap());
        assert!((-1.0..=1.0).contains(&after_v));
        assert_ne!(before_v, after_v);

        let (trained, stats2) = train_one_epoch(trained, &state, &mut replay_buffer);
        assert_eq!(stats2.white_wins, 0);
        assert!(stats2.black_wins >= 1);
        assert_eq!(stats2.draws, 0);
        assert_eq!(stats2.num_games(), stats2.black_wins);
        assert_eq!(stats2.positions_generated, stats2.num_games() * 2);
        assert_eq!(stats2.training_steps, 2);
        assert_eq!(stats2.samples_trained, stats2.training_steps * batch_size);
        assert_eq!(stats2.avg_game_length(), 2.0);
        assert!(stats2.value_loss.is_finite());
        assert!(stats2.policy_loss.is_finite());
        assert_eq!(
            replay_buffer.len(),
            stats.positions_generated + stats2.positions_generated
        );
        let record2 = trained.optim.to_record();
        assert!(!record2.is_empty());
        assert_eq!(record2.len(), record1.len());
        assert_ne!(record1.into_bytes().unwrap(), record2.into_bytes().unwrap());
        let (after_v2, _) = trained.with_search(|s| s.value_and_policy(&state).unwrap());
        assert!((-1.0..=1.0).contains(&after_v2));
        assert_ne!(after_v, after_v2);
    }

    #[test]
    fn test_training_run_summary() {
        let mut summary = TrainingRunSummary::default();
        summary.record_epoch(&TrainingStats {
            white_wins: 1,
            black_wins: 1,
            draws: 1,
            positions_generated: 20,
            training_steps: 4,
            samples_trained: 32,
            value_loss: 0.5,
            policy_loss: 1.0,
        });
        summary.record_epoch(&TrainingStats {
            white_wins: 2,
            black_wins: 2,
            draws: 1,
            positions_generated: 44,
            training_steps: 4,
            samples_trained: 64,
            value_loss: 0.4,
            policy_loss: 0.8,
        });

        assert_eq!(summary.epochs, 2);
        assert_eq!(summary.games, 8);
        assert_eq!(summary.positions_generated, 64);
        assert_eq!(summary.optimizer_steps, 8);
        assert_eq!(summary.samples_trained, 96);
        assert_eq!(summary.avg_game_length(), 8.0);
        assert_eq!(summary.samples_per_position(), 1.5);
        assert_eq!(summary.approx_epochs_in_buffer(64), 2.0);
        assert_eq!(summary.approx_epochs_in_buffer(48), 1.5);
    }

    #[test]
    fn test_mcts_train_parallel_self_play() {
        let board = BoardSquare::<1, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
        ]);
        let state = BoardState {
            board,
            player: Player::White,
        };
        let num_games = 8;
        let params = MctsParams {
            num_games_per_epoch: num_games,
            num_rollouts_per_state: 4,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let mut replay_buffer = ReplayBuffer::new(REPLAY_BUFFER_CAPACITY);

        let (_trained, stats) = train_one_epoch(mcts, &state, &mut replay_buffer);
        assert_eq!(stats.white_wins, 0);
        assert!(stats.black_wins >= num_games);
        assert_eq!(stats.draws, 0);
        assert_eq!(stats.num_games(), stats.black_wins);
        assert_eq!(stats.positions_generated, stats.num_games() * 2);
        assert_eq!(stats.avg_game_length(), 2.0);
        assert_eq!(replay_buffer.len(), stats.positions_generated);
        assert!(stats.value_loss.is_finite());
        assert!(stats.policy_loss.is_finite());
    }

    #[test]
    fn test_mcts_train_white_win_and_draw_stats() {
        let params = MctsParams {
            num_games_per_epoch: 2,
            num_rollouts_per_state: 4,
            training_steps_per_epoch: 1,
            ..MctsParams::for_testing()
        };

        let white_win_state = BoardState {
            board: BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let mut white_buf = ReplayBuffer::new(REPLAY_BUFFER_CAPACITY);
        let (_, white_stats) = train_one_epoch(
            Mcts::with_params(ComputeDevice::Cpu, params.clone()),
            &white_win_state,
            &mut white_buf,
        );
        assert!(white_stats.white_wins >= 2);
        assert_eq!(white_stats.black_wins, 0);
        assert_eq!(white_stats.draws, 0);
        assert_eq!(white_stats.positions_generated, white_stats.num_games());
        assert_eq!(white_stats.avg_game_length(), 1.0);
        assert_eq!(white_buf.len(), white_stats.positions_generated);

        let draw_state = forced_cycle_state();
        let mut draw_buf = ReplayBuffer::new(REPLAY_BUFFER_CAPACITY);
        let (_, draw_stats) = train_one_epoch(
            Mcts::with_params(
                ComputeDevice::Cpu,
                MctsParams {
                    num_workers: Some(nz(2)),
                    ..params
                },
            ),
            &draw_state,
            &mut draw_buf,
        );
        assert_eq!(draw_stats.white_wins, 0);
        assert_eq!(draw_stats.black_wins, 0);
        assert!(draw_stats.draws >= 2);
        assert_eq!(draw_stats.positions_generated, draw_stats.num_games() * 4);
        assert_eq!(draw_stats.avg_game_length(), 4.0);
        assert_eq!(draw_buf.len(), draw_stats.positions_generated);
    }

    #[test]
    fn test_run_training_steps_batch_clamping() {
        let state = BoardState {
            board: BoardSquare::<1, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let params = MctsParams {
            batch_size: 4,
            training_steps_per_epoch: 2,
            num_rollouts_per_state: 4,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let game1 = mcts.with_search(|s| s.get_examples(&state).unwrap());
        let game2 = mcts.with_search(|s| s.get_examples(&state).unwrap());
        assert_eq!(game1.examples.len(), 2);
        assert_eq!(game2.examples.len(), 2);

        let mut replay_buffer = ReplayBuffer::new(16);
        let train_device = mcts.device.clone().autodiff();
        let mut model = mcts.model;
        let mut optim = mcts.optim;
        let mut rng = StdRng::seed_from_u64(99);

        for (game, expected_samples) in [(game1, 4), (game2, 8)] {
            replay_buffer.push(game.examples);
            let (updated_model, step_stats) = run_training_steps(
                model,
                &mut optim,
                mcts.learning_rate,
                mcts.training_steps_per_epoch,
                || {
                    let batch = replay_buffer.sample_batch(mcts.batch_size, &mut rng);
                    let (xs, target_vs, target_ps) =
                        encode_training_batch(&batch, &mcts.all_possible_moves_idx, &train_device);
                    (batch.len(), xs, target_vs, target_ps)
                },
            );
            model = updated_model;
            assert_eq!(step_stats.samples_trained, expected_samples);
            assert!(step_stats.value_loss.is_finite());
            assert!(step_stats.policy_loss.is_finite());
        }
    }

    #[test]
    fn test_mcts_train_epochs_zero_and_multi_epoch() {
        let state = BoardState {
            board: BoardSquare::<1, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let params = MctsParams {
            num_games_per_epoch: 2,
            num_rollouts_per_state: 4,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let mut replay_buffer = ReplayBuffer::new(REPLAY_BUFFER_CAPACITY);

        let mut called = 0;
        let mcts = mcts.train_epochs(&state, &mut replay_buffer, 0, |_, _, _| {
            called += 1;
        });
        assert_eq!(called, 0);
        assert!(replay_buffer.is_empty());
        assert!(mcts.optim.to_record().is_empty());
        assert_eq!(
            mcts.with_search(|s| s.value_and_policy(&state).unwrap()).0,
            before_v
        );

        let mut seen_epochs = Vec::new();
        let mut total_positions = 0;
        let trained = mcts.train_epochs(&state, &mut replay_buffer, 3, |epoch, stats, _| {
            seen_epochs.push(epoch);
            assert_eq!(stats.white_wins, 0);
            assert!(stats.black_wins >= 2);
            assert_eq!(stats.draws, 0);
            assert_eq!(stats.positions_generated, stats.num_games() * 2);
            assert_eq!(stats.avg_game_length(), 2.0);
            assert!(stats.value_loss.is_finite());
            assert!(stats.policy_loss.is_finite());
            total_positions += stats.positions_generated;
        });
        assert_eq!(seen_epochs, vec![0, 1, 2]);
        assert_eq!(replay_buffer.len(), total_positions);
        assert!(!trained.optim.to_record().is_empty());
    }

    #[test]
    fn test_mcts_train_epochs_panic_safety() {
        let state = BoardState {
            board: BoardSquare::<1, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let params = MctsParams {
            num_games_per_epoch: 1,
            num_rollouts_per_state: 4,
            training_steps_per_epoch: 1,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let mut replay_buffer = ReplayBuffer::new(256);

        let trainer_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = mcts.train_epochs(&state, &mut replay_buffer, 3, |epoch, _, _| {
                if epoch == 0 {
                    panic!("simulated callback panic");
                }
            });
        }));
        assert!(trainer_panic.is_err());

        let mut guard_buf = ReplayBuffer::<1, 3>::new(16);
        let replay = Mutex::new(SharedReplay {
            buffer: &mut guard_buf,
            pending: PendingEpochGames::default(),
            worker_panicked: false,
        });
        let condvar = Condvar::new();
        let stop = AtomicBool::new(false);

        std::thread::scope(|s| {
            let handle = s.spawn(|| {
                let _worker_guard = WorkerGuard {
                    stop: &stop,
                    replay: &replay,
                    condvar: &condvar,
                };
                panic!("simulated worker panic");
            });

            let state = condvar
                .wait_while(replay.lock().unwrap(), |state| !state.worker_panicked)
                .unwrap();
            assert!(state.worker_panicked);
            assert!(stop.load(Ordering::Acquire));
            drop(state);
            assert!(handle.join().is_err());
        });
    }

    struct TempFileGuard(PathBuf);

    impl TempFileGuard {
        fn new_bpk(prefix: &str) -> Self {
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

    #[test]
    fn test_mcts_save_load_vars() {
        let state = BoardState {
            board: presets::mini(),
            player: Player::White,
        };
        let mcts1 = Mcts::new(ComputeDevice::Cpu);
        let mut mcts2 = Mcts::new(ComputeDevice::Cpu);

        let (v1, p1) = mcts1.with_search(|s| s.value_and_policy(&state).unwrap());
        let (v2, _) = mcts2.with_search(|s| s.value_and_policy(&state).unwrap());
        assert_ne!(v1, v2);

        let guard = TempFileGuard::new_bpk("mcts_save_load");
        mcts2.save_vars(&guard);
        mcts1.save_vars(&guard);
        mcts2.load_vars(&guard);

        let (v_loaded, p_loaded) = mcts2.with_search(|s| s.value_and_policy(&state).unwrap());
        assert_eq!(v1, v_loaded);
        assert_eq!(p1, p_loaded);
    }

    #[test]
    fn test_mcts_save_load_vars_after_train() {
        let state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let params = MctsParams {
            num_games_per_epoch: 2,
            num_rollouts_per_state: 4,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let mut replay_buffer = ReplayBuffer::new(256);

        let search_guard = TempFileGuard::new_bpk("mcts_search_save_load_after_train");
        let trained = mcts.train_epochs(&state, &mut replay_buffer, 1, |_, _, epoch_model| {
            epoch_model.save_vars(&search_guard);
        });

        let guard = TempFileGuard::new_bpk("mcts_save_load_after_train");
        // Save immediately after train without calling value_and_policy or valid() first.
        trained.save_vars(&guard);

        let (v_trained, p_trained) = trained.with_search(|s| s.value_and_policy(&state).unwrap());
        for saved in [&guard, &search_guard] {
            let mut loaded = Mcts::<2, 2>::new(ComputeDevice::Cpu);
            loaded.load_vars(saved);
            let (v_loaded, p_loaded) = loaded.with_search(|s| s.value_and_policy(&state).unwrap());
            assert_eq!(v_trained, v_loaded);
            assert_eq!(p_trained, p_loaded);
        }
    }

    #[test]
    fn test_checkpoint_path() {
        let cases = [
            ("model.bpk", 0, "model_epoch_0.bpk"),
            ("weights/model.bpk", 5, "weights/model_epoch_5.bpk"),
            ("weights/model.ckpt", 10, "weights/model_epoch_10.ckpt"),
            ("weights/model", 15, "weights/model_epoch_15"),
            ("weights/model.v1.bpk", 5, "weights/model.v1_epoch_5.bpk"),
            ("dir.v1/model.bpk", 5, "dir.v1/model_epoch_5.bpk"),
            ("dir.v1/model", 5, "dir.v1/model_epoch_5"),
            ("weights/.model", 5, "weights/.model_epoch_5"),
            ("weights/.model.bpk", 5, "weights/.model_epoch_5.bpk"),
        ];
        for (base, epoch, expected) in cases {
            assert_eq!(
                checkpoint_path(Path::new(base), epoch),
                PathBuf::from(expected),
                "base={base} epoch={epoch}"
            );
        }
    }

    #[test]
    fn test_checkpoint_save_load_round_trip() {
        let state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let mcts1 = Mcts::<2, 2>::new(ComputeDevice::Cpu);
        let (v1, p1) = mcts1.with_search(|s| s.value_and_policy(&state).unwrap());

        let base_bpk = TempFileGuard::new_bpk("checkpoint_round_trip");
        let base_no_ext = base_bpk.0.with_extension("");

        for (base, epoch) in [(base_bpk.as_ref(), 5), (base_no_ext.as_path(), 10)] {
            let ckpt = checkpoint_path(base, epoch);
            let on_disk = TempFileGuard(ckpt.with_extension("bpk"));
            let mut mcts2 = Mcts::<2, 2>::new(ComputeDevice::Cpu);
            assert_ne!(
                mcts2.with_search(|s| s.value_and_policy(&state).unwrap()).0,
                v1
            );

            mcts1.save_vars(&ckpt);
            assert!(
                on_disk.as_ref().is_file(),
                "expected checkpoint file at {:?}",
                on_disk.as_ref()
            );

            mcts2.load_vars(&ckpt);
            let (v_loaded, p_loaded) = mcts2.with_search(|s| s.value_and_policy(&state).unwrap());
            assert_eq!(v1, v_loaded);
            assert_eq!(p1, p_loaded);
        }
    }

    #[test]
    fn test_examples_to_training_data_flips_black_policy() {
        let white_board = BoardSquare::<2, 4>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(1, 3), Piece::new(Player::Black, Type::King)),
        ]);
        let black_board = white_board.make_player_white(Player::Black);

        let white_diag = Move {
            from: Coord::new(0, 0),
            to: Coord::new(1, 1),
        };
        let white_fwd = Move {
            from: Coord::new(0, 0),
            to: Coord::new(0, 1),
        };
        let white_side = Move {
            from: Coord::new(0, 0),
            to: Coord::new(1, 0),
        };
        let black_diag = Move {
            from: Coord::new(0, 3),
            to: Coord::new(1, 2),
        };
        let black_fwd = Move {
            from: Coord::new(0, 3),
            to: Coord::new(0, 2),
        };
        let black_side = Move {
            from: Coord::new(0, 3),
            to: Coord::new(1, 3),
        };

        let examples = [
            MctsExample {
                state: BoardState {
                    board: white_board,
                    player: Player::White,
                },
                policy: FxHashMap::from_iter([
                    (white_diag, 0.5),
                    (white_fwd, 0.375),
                    (white_side, 0.125),
                ]),
                reward: 1.0,
            },
            MctsExample {
                state: BoardState {
                    board: black_board,
                    player: Player::Black,
                },
                policy: FxHashMap::from_iter([
                    (black_diag, 0.5),
                    (black_fwd, 0.375),
                    (black_side, 0.125),
                ]),
                reward: 1.0,
            },
        ];

        let mcts = Mcts::<2, 4>::new(ComputeDevice::Cpu);
        let example_refs: Vec<_> = examples.iter().collect();
        let (boards, _, target_ps) = mcts.examples_to_training_data(&example_refs);

        let [batch, planes, height, width] = boards.dims();
        assert_eq!(batch, 2);
        let boards_data = boards.into_data().try_to_vec::<f32>().unwrap();
        let (white_board_slice, black_board_slice) = boards_data.split_at(planes * height * width);
        assert_eq!(white_board_slice, black_board_slice);

        let num_moves = mcts.all_possible_moves_idx.len();
        let ps_data = target_ps.into_data().try_to_vec::<f32>().unwrap();
        let (white_p_row, black_p_row) = ps_data.split_at(num_moves);
        assert_eq!(white_p_row, black_p_row);

        assert_eq!(black_p_row[mcts.all_possible_moves_idx[&white_diag]], 0.5);
        assert_eq!(black_p_row[mcts.all_possible_moves_idx[&white_fwd]], 0.375);
        assert_eq!(black_p_row[mcts.all_possible_moves_idx[&white_side]], 0.125);
        assert_eq!(black_p_row[mcts.all_possible_moves_idx[&black_diag]], 0.0);
        assert_eq!(black_p_row[mcts.all_possible_moves_idx[&black_fwd]], 0.0);
        assert_eq!(black_p_row[mcts.all_possible_moves_idx[&black_side]], 0.0);

        let assert_probs_close = |row: &[f32], example: &MctsExample<2, 4>| {
            let logits: Vec<f32> = row.iter().map(|&p| p.ln()).collect();
            let actual = move_probabilities(&logits, &mcts.all_possible_moves_idx, &example.state);
            assert_eq!(actual.len(), example.policy.len());
            for (&m, &expected) in &example.policy {
                assert!((actual[&m] - expected).abs() < 1e-6);
            }
        };
        assert_probs_close(white_p_row, &examples[0]);
        assert_probs_close(black_p_row, &examples[1]);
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

        let mcts = Mcts::<1, 3>::new(ComputeDevice::Cpu);
        let valid_model = mcts.model.valid();
        let search = mcts.search_with(&valid_model);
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
        let mcts = Mcts::<2, 2>::new(ComputeDevice::Cpu);
        let valid_model = mcts.model.valid();
        let search = mcts.search_with(&valid_model);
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

        let improved_policy = Mcts::<2, 2>::node_improved_policy(parent);
        assert_eq!(improved_policy.len(), 1);
        assert_eq!(improved_policy[&visited_move], 1.0);
        for &m in parent.policy.keys() {
            if m != visited_move {
                assert!(!parent.children.contains_key(&m));
                assert!(!improved_policy.contains_key(&m));
            }
        }
        assert_eq!(mcts.best_move(&root), visited_move);

        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..64 {
            assert_eq!(
                select_self_play_move(parent, &improved_policy, 0, &mut rng),
                visited_move
            );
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
        let improved_policy = Mcts::<2, 2>::node_improved_policy(&parent);

        for ply in [0, TEMPERATURE_DROP_PLY - 1] {
            let mut counts = FxHashMap::default();
            let trials = 2_000usize;
            for _ in 0..trials {
                let m = select_self_play_move(&parent, &improved_policy, ply, &mut rng);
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
                assert_eq!(
                    select_self_play_move(&parent, &improved_policy, ply, &mut rng),
                    m_a
                );
            }
        }

        // Tied visit counts break ties by -child.v() once temperature drops.
        let tied_parent = MctsParent {
            n: NonZeroU32::new(11).unwrap(),
            q: 0.0,
            policy: FxHashMap::default(),
            children: FxHashMap::from_iter([(m_a, make_child(0.2, 5)), (m_b, make_child(-0.4, 5))]),
        };
        let tied_policy = Mcts::<2, 2>::node_improved_policy(&tied_parent);
        assert_eq!(tied_parent.best_move(), m_b);
        for _ in 0..64 {
            assert_eq!(
                select_self_play_move(&tied_parent, &tied_policy, TEMPERATURE_DROP_PLY, &mut rng),
                m_b
            );
        }
        let mut early_seen = HashSet::new();
        for _ in 0..64 {
            early_seen.insert(select_self_play_move(
                &tied_parent,
                &tied_policy,
                TEMPERATURE_DROP_PLY - 1,
                &mut rng,
            ));
        }
        assert_eq!(early_seen, HashSet::from([m_a, m_b]));
    }

    #[test]
    fn test_play_vs_random_forced_outcomes() {
        let mut rng = StdRng::seed_from_u64(101);
        let params = MctsParams {
            num_rollouts_per_state: 4,
            ..MctsParams::for_testing()
        };

        let white_win = BoardState {
            board: BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let white_mcts = Mcts::<1, 2>::with_params(ComputeDevice::Cpu, params.clone());
        let white_model = white_mcts.model.valid();
        let white_search = white_mcts.search_with(&white_model);
        for model_player in [Player::White, Player::Black] {
            assert_eq!(
                white_search
                    .play_vs_random(&white_win, model_player, &mut rng)
                    .unwrap(),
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
        let black_mcts = Mcts::with_params(ComputeDevice::Cpu, params.clone());
        let black_model = black_mcts.model.valid();
        let black_search = black_mcts.search_with(&black_model);
        for model_player in [Player::White, Player::Black] {
            assert_eq!(
                black_search
                    .play_vs_random(&black_win, model_player, &mut rng)
                    .unwrap(),
                GameOutcome::Win(Player::Black)
            );
        }

        let draw_state = forced_cycle_state();
        let draw_mcts = Mcts::<1, 6>::with_params(ComputeDevice::Cpu, params);
        let draw_model = draw_mcts.model.valid();
        let draw_search = draw_mcts.search_with(&draw_model);
        for model_player in [Player::White, Player::Black] {
            assert_eq!(
                draw_search
                    .play_vs_random(&draw_state, model_player, &mut rng)
                    .unwrap(),
                GameOutcome::Draw
            );
        }
    }

    #[test]
    fn test_eval_vs_random() {
        let params = MctsParams {
            num_rollouts_per_state: 4,
            ..MctsParams::for_testing()
        };

        // White always wins on 1x2, so a balanced White/Black split yields equal wins and losses.
        let white_win = BoardState {
            board: BoardSquare::<1, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let white_mcts = Mcts::<1, 2>::with_params(ComputeDevice::Cpu, params.clone());
        assert_eq!(
            eval_vs_random(
                white_mcts.search_config(),
                &white_mcts.model.valid(),
                &white_mcts.device,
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

        let draw_mcts = Mcts::<1, 6>::with_params(ComputeDevice::Cpu, params);
        assert_eq!(
            eval_vs_random(
                draw_mcts.search_config(),
                &draw_mcts.model.valid(),
                &draw_mcts.device,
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
        let choice_mcts = Mcts::<2, 2>::with_params(
            ComputeDevice::Cpu,
            MctsParams {
                num_rollouts_per_state: 20,
                ..MctsParams::for_testing()
            },
        );
        let stats = eval_vs_random(
            choice_mcts.search_config(),
            &choice_mcts.model.valid(),
            &choice_mcts.device,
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
            let params = MctsParams {
                num_rollouts_per_state: 4,
                ..MctsParams::for_testing()
            };
            let mcts_a = Mcts::<W, H>::with_params(ComputeDevice::Cpu, params.clone());
            let mcts_b = Mcts::<W, H>::with_params(ComputeDevice::Cpu, params);
            let openings = vec![state; num_openings];
            let stats = eval_match(
                mcts_a.search_config(),
                &mcts_a.model.valid(),
                &mcts_b.model.valid(),
                &mcts_a.device,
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
        let mcts_a = Mcts::<3, 3>::new(ComputeDevice::Cpu);
        let mcts_b = Mcts::<3, 3>::new(ComputeDevice::Cpu);
        let (va, pa) = mcts_a.with_search(|s| s.value_and_policy(&state).unwrap());
        let (vb, pb) = mcts_b.with_search(|s| s.value_and_policy(&state).unwrap());
        assert_ne!(va, vb);

        let guard_a = TempFileGuard::new_bpk("match_model_a");
        let guard_b = TempFileGuard::new_bpk("match_model_b");
        mcts_a.save_vars(&guard_a);
        mcts_b.save_vars(&guard_b);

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

    fn nz(n: usize) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::new(n).unwrap()
    }

    fn save_raw_model(model: &PolicyValueNet, p: impl AsRef<Path>) {
        let mut raw_store = BurnpackStore::from_file(p.as_ref()).overwrite(true);
        model.save_into(&mut raw_store).unwrap();
    }

    #[test]
    fn test_custom_arch_save_load_and_validation() {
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

        let zero_block_config = NNConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 0,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(17),
            policy_head_num_filters: nz(5),
        };
        let custom_config = NNConfig {
            body_num_filters: nz(16),
            body_num_res_blocks: 2,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(24),
            policy_head_num_filters: nz(6),
        };

        // Round-trip custom architectures (including 0 res blocks and extensionless path).
        for (config, use_no_ext) in [(zero_block_config, false), (custom_config, true)] {
            let mcts = Mcts::<3, 3>::with_params(
                ComputeDevice::Cpu,
                MctsParams {
                    nn_config: config,
                    ..MctsParams::for_testing()
                },
            );
            let (v_orig, p_orig) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());

            let guard = TempFileGuard::new_bpk("custom_arch_round_trip");
            let save_path = if use_no_ext {
                guard.0.with_extension("")
            } else {
                guard.0.clone()
            };
            mcts.save_vars(&save_path);

            let loaded_model = load_model::<3, 3>(&save_path, num_moves, &device);
            assert_eq!(loaded_model.config(), config);
            let search_config = SearchConfig {
                all_possible_moves_idx: &moves_idx,
                exploration_factor: 1.0,
                num_rollouts_per_state: 4,
            };
            let loaded_search = MctsSearch::<3, 3>::direct(search_config, &loaded_model, &device);
            let (v_loaded, p_loaded) = loaded_search.value_and_policy(&state).unwrap();
            assert_eq!(v_loaded, v_orig);
            assert_eq!(p_loaded, p_orig);

            // Mcts::try_load_vars succeeds for matching config and fails closed on mismatch.
            let mut matching_mcts = Mcts::<3, 3>::with_params(
                ComputeDevice::Cpu,
                MctsParams {
                    nn_config: config,
                    ..MctsParams::for_testing()
                },
            );
            assert_eq!(matching_mcts.try_load_vars(&save_path), Ok(()));
            assert_eq!(
                matching_mcts.with_search(|s| s.value_and_policy(&state).unwrap()),
                (v_orig, p_orig)
            );

            let mut default_mcts = Mcts::<3, 3>::new(ComputeDevice::Cpu);
            let mismatch_err = default_mcts.try_load_vars(&save_path).unwrap_err();
            assert!(
                mismatch_err.contains("does not match model config"),
                "unexpected mismatch error: {mismatch_err}"
            );
        }

        // Pre-metadata BurnpackStore checkpoint (no fairy.* keys) loads via default 3x32 fallback.
        let default_mcts = Mcts::<3, 3>::new(ComputeDevice::Cpu);
        let (v_def, p_def) = default_mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let raw_default_guard = TempFileGuard::new_bpk("pre_metadata_default");
        save_raw_model(&default_mcts.model.valid(), &raw_default_guard);
        assert_eq!(
            read_model_config(raw_default_guard.as_ref()),
            Ok(NNConfig::DEFAULT)
        );
        let loaded_default = load_model::<3, 3>(&raw_default_guard, num_moves, &device);
        assert_eq!(loaded_default.config(), NNConfig::DEFAULT);
        let loaded_default_search = MctsSearch::<3, 3>::direct(
            SearchConfig {
                all_possible_moves_idx: &moves_idx,
                exploration_factor: 1.0,
                num_rollouts_per_state: 4,
            },
            &loaded_default,
            &device,
        );
        assert_eq!(
            loaded_default_search.value_and_policy(&state),
            Ok((v_def, p_def))
        );

        // Raw .bpk with extra res blocks (no metadata -> falls back to 3 blocks) is rejected by
        // load_tensors_into because res_blocks 3..5 remain unused instead of being silently dropped.
        let deeper_config = NNConfig {
            body_num_res_blocks: 5,
            ..NNConfig::DEFAULT
        };
        let deeper_model = PolicyValueNet::new(3, 3, num_moves, deeper_config, &device);
        let extra_tensors_guard = TempFileGuard::new_bpk("extra_unused_tensors");
        save_raw_model(&deeper_model, &extra_tensors_guard);
        let mut target_default = PolicyValueNet::new(3, 3, num_moves, NNConfig::DEFAULT, &device);
        let unused_err =
            load_tensors_into(&mut target_default, extra_tensors_guard.as_ref()).unwrap_err();
        assert!(
            unused_err.contains("unused tensors"),
            "expected unused tensors error, got: {unused_err}"
        );
    }

    #[test]
    fn test_resolve_train_nn_config() {
        let device = Device::flex();

        // None -> resolves defaults + overrides.
        assert_eq!(
            resolve_train_nn_config(None, NNConfigOverrides::default()),
            Ok(NNConfig::DEFAULT)
        );
        let custom_overrides = NNConfigOverrides {
            body_num_filters: Some(nz(16)),
            body_num_res_blocks: Some(1),
            value_head_num_filters: Some(nz(2)),
            value_head_hidden_layer_size: Some(nz(18)),
            policy_head_num_filters: Some(nz(4)),
        };
        let custom_config = custom_overrides.resolve_default();
        assert_eq!(
            resolve_train_nn_config(None, custom_overrides),
            Ok(custom_config)
        );

        // Some(custom checkpoint): empty and matching overrides succeed, conflicting fails.
        let custom_guard = TempFileGuard::new_bpk("resolve_train_custom");
        let custom_model = PolicyValueNet::new(3, 3, 10, custom_config, &device);
        save_model(&custom_model, &custom_guard);
        let custom_no_ext = custom_guard.0.with_extension("");

        for path in [custom_guard.as_ref(), custom_no_ext.as_path()] {
            assert_eq!(
                resolve_train_nn_config(Some(path), NNConfigOverrides::default()),
                Ok(custom_config)
            );
            assert_eq!(
                resolve_train_nn_config(Some(path), custom_overrides),
                Ok(custom_config)
            );
            let conflicting = NNConfigOverrides {
                body_num_filters: Some(nz(32)),
                ..NNConfigOverrides::default()
            };
            let err = resolve_train_nn_config(Some(path), conflicting).unwrap_err();
            assert!(
                err.contains("body_num_filters: CLI=32, checkpoint=16"),
                "unexpected conflict error: {err}"
            );
        }

        // Some(pre-metadata checkpoint): resolves to DEFAULT, rejects conflicting overrides.
        let pre_meta_guard = TempFileGuard::new_bpk("resolve_train_pre_meta");
        let default_model = PolicyValueNet::new(3, 3, 10, NNConfig::DEFAULT, &device);
        save_raw_model(&default_model, &pre_meta_guard);
        assert_eq!(
            resolve_train_nn_config(Some(pre_meta_guard.as_ref()), NNConfigOverrides::default()),
            Ok(NNConfig::DEFAULT)
        );
        let err = resolve_train_nn_config(
            Some(pre_meta_guard.as_ref()),
            NNConfigOverrides {
                body_num_res_blocks: Some(0),
                ..NNConfigOverrides::default()
            },
        )
        .unwrap_err();
        assert!(
            err.contains("body_num_res_blocks: CLI=0, checkpoint=3"),
            "unexpected conflict error: {err}"
        );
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
        let mcts_a = Mcts::<3, 3>::new(ComputeDevice::Cpu);
        let guard_a = TempFileGuard::new_bpk("mixed_match_a");
        save_raw_model(&mcts_a.model.valid(), &guard_a);

        // Model B: smaller custom architecture saved with metadata.
        let config_b = NNConfig {
            body_num_filters: nz(10),
            body_num_res_blocks: 1,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(16),
            policy_head_num_filters: nz(4),
        };
        let mcts_b = Mcts::<3, 3>::with_params(
            ComputeDevice::Cpu,
            MctsParams {
                nn_config: config_b,
                ..MctsParams::for_testing()
            },
        );
        let guard_b = TempFileGuard::new_bpk("mixed_match_b");
        mcts_b.save_vars(&guard_b);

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
    fn test_nn_player_load_round_trip_and_errors() {
        let board = BoardSquare::<3, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
        ]);
        // Pre-metadata 3x32 checkpoint loads via default fallback.
        let default_mcts = Mcts::<3, 3>::new(ComputeDevice::Cpu);
        let pre_meta_guard = TempFileGuard::new_bpk("nn_player_pre_meta");
        save_raw_model(&default_mcts.model.valid(), &pre_meta_guard);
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
        let custom_mcts = Mcts::<3, 3>::with_params(
            ComputeDevice::Cpu,
            MctsParams {
                nn_config: custom_config,
                ..MctsParams::for_testing()
            },
        );
        let custom_guard = TempFileGuard::new_bpk("nn_player_custom");
        custom_mcts.save_vars(&custom_guard);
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
        depth_game.visited = dummy_visited_states(MAX_DEPTH);
        assert_eq!(
            depth_game.termination(),
            Some(GameTermination::Draw(DrawReason::MoveLimit))
        );
        assert_eq!(p_3x3.select_move(&mut depth_game), None);
    }

    #[test]
    #[ignore = "requires CUDA runtime"]
    fn test_cuda_cpu_checkpoint_cross_loading() {
        let cpu_dev = ComputeDevice::Cpu.to_burn_device();
        let cuda_dev = ComputeDevice::Cuda(0).to_burn_device();
        let custom_config = NNConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 1,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(20),
            policy_head_num_filters: nz(5),
        };
        let moves_idx = all_possible_moves_idx(6, 6);
        let num_moves = moves_idx.len();

        let boards = [presets::los_alamos(), BoardSquare::<6, 6>::default()];
        let inputs = [(&boards[0], Player::White), (&boards[1], Player::Black)];
        let xs_cpu = boards_to_tensor(inputs, &cpu_dev);
        let xs_cuda = boards_to_tensor(inputs, &cuda_dev);

        // Save a custom-config model on CPU.
        let cpu_model = PolicyValueNet::new(6, 6, num_moves, custom_config, &cpu_dev);
        let (cpu_ps, cpu_vs) = cpu_model.forward(xs_cpu.clone());
        let cpu_ps = cpu_ps.into_data().try_to_vec::<f32>().unwrap();
        let cpu_vs = cpu_vs.into_data().try_to_vec::<f32>().unwrap();

        let cpu_ckpt = TempFileGuard::new_bpk("cross_load_cpu_to_cuda");
        save_model(&cpu_model, &cpu_ckpt);

        // Direction 1: CPU -> CUDA via try_load_model, NnPlayer::load, and Mcts::try_load_vars.
        let cuda_model = try_load_model::<6, 6>(&cpu_ckpt, num_moves, &cuda_dev).unwrap();
        assert_eq!(cuda_model.config(), custom_config);
        let (cuda_ps, cuda_vs) = cuda_model.forward(xs_cuda);
        let cuda_ps = cuda_ps.into_data().try_to_vec::<f32>().unwrap();
        let cuda_vs = cuda_vs.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(cpu_ps.len(), cuda_ps.len());
        assert_eq!(cpu_vs.len(), cuda_vs.len());
        for (i, (a, b)) in cpu_ps.iter().zip(&cuda_ps).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4,
                "CPU->CUDA policy mismatch at {i}: cpu={a}, cuda={b}"
            );
        }
        for (i, (a, b)) in cpu_vs.iter().zip(&cuda_vs).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4,
                "CPU->CUDA value mismatch at {i}: cpu={a}, cuda={b}"
            );
        }

        let cuda_player =
            NnPlayer::<6, 6>::load(&cpu_ckpt, nz(2), 1.0, ComputeDevice::Cuda(0)).unwrap();
        assert_eq!(cuda_player.config(), custom_config);
        let mut game = GameState::new(presets::los_alamos(), Player::White);
        let nn_move = cuda_player.select_move(&mut game).unwrap();
        assert_eq!(nn_move.total_visits, 2);
        assert!(moves::all_legal_moves(game.board(), Player::White).contains(&nn_move.mv));

        let mut cuda_mcts = Mcts::<6, 6>::with_params(
            ComputeDevice::Cuda(0),
            MctsParams {
                nn_config: custom_config,
                ..MctsParams::for_testing()
            },
        );
        cuda_mcts.try_load_vars(&cpu_ckpt).unwrap();

        // Direction 2: CUDA -> CPU.
        let cuda_ckpt = TempFileGuard::new_bpk("cross_load_cuda_to_cpu");
        save_model(&cuda_model, &cuda_ckpt);

        let reloaded_cpu = try_load_model::<6, 6>(&cuda_ckpt, num_moves, &cpu_dev).unwrap();
        assert_eq!(reloaded_cpu.config(), custom_config);
        let (reloaded_ps, reloaded_vs) = reloaded_cpu.forward(xs_cpu);
        let reloaded_ps = reloaded_ps.into_data().try_to_vec::<f32>().unwrap();
        let reloaded_vs = reloaded_vs.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(cpu_ps.len(), reloaded_ps.len());
        assert_eq!(cpu_vs.len(), reloaded_vs.len());
        for (i, (a, b)) in cpu_ps.iter().zip(&reloaded_ps).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "CUDA->CPU policy mismatch at {i}: orig={a}, reloaded={b}"
            );
        }
        for (i, (a, b)) in cpu_vs.iter().zip(&reloaded_vs).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "CUDA->CPU value mismatch at {i}: orig={a}, reloaded={b}"
            );
        }

        let cpu_player =
            NnPlayer::<6, 6>::load(&cuda_ckpt, nz(2), 1.0, ComputeDevice::Cpu).unwrap();
        assert_eq!(cpu_player.config(), custom_config);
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
            server
                .serve_all(|model_id, reqs| eval_batch_on_device(models[model_id], &device, reqs));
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
                eval_batch_on_device(&model_a, &device, reqs)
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
                assert!(matches!(search.get_examples(&state), Err(Stopped)));
                let mut rng = StdRng::seed_from_u64(0);
                assert_eq!(
                    search.play_vs_random(&state, Player::White, &mut rng),
                    Err(Stopped)
                );
                assert_eq!(play_match_game(&search, &search, &state), Err(Stopped));
            });

            let served = std::cell::Cell::new(0usize);
            server.serve_until(
                || served.get() >= 1,
                |_, reqs| {
                    served.set(served.get() + 1);
                    eval_batch_on_device(&model, &device, reqs)
                },
            );
            server.close();
            handle.join().unwrap();
        });
    }

    fn tiny_nn_config(filters: usize, res_blocks: usize) -> NNConfig {
        NNConfig {
            body_num_filters: nz(filters),
            body_num_res_blocks: res_blocks,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(filters),
            policy_head_num_filters: nz(2 + res_blocks * 2),
        }
    }

    fn opposing_kings_state<const W: usize, const H: usize>() -> BoardState<W, H> {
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

    fn assert_eval_vs_random_suite(
        device: &Device,
        exec_forced: EvalExecution,
        exec_choice: EvalExecution,
    ) {
        let cfg = tiny_nn_config(6, 0);

        let moves_1x2 = all_possible_moves_idx(1, 2);
        let model_1x2 = PolicyValueNet::new(1, 2, moves_1x2.len(), cfg, device);
        assert_eq!(
            eval_vs_random(
                SearchConfig {
                    all_possible_moves_idx: &moves_1x2,
                    exploration_factor: 1.0,
                    num_rollouts_per_state: 4,
                },
                &model_1x2,
                device,
                exec_forced,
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
        let model_2x2 = PolicyValueNet::new(2, 2, moves_2x2.len(), cfg, device);
        let stats = eval_vs_random(
            SearchConfig {
                all_possible_moves_idx: &moves_2x2,
                exploration_factor: 1.0,
                num_rollouts_per_state: 20,
            },
            &model_2x2,
            device,
            exec_choice,
            &opposing_kings_state::<2, 2>(),
            4,
        );
        assert_eq!(stats.games(), 4);
        assert!(stats.wins >= 2);
    }

    fn assert_mixed_arch_match(device: &Device, exec: EvalExecution, num_openings: usize) {
        let cfg_a = tiny_nn_config(6, 0);
        let cfg_b = tiny_nn_config(10, 1);
        assert_ne!(cfg_a, cfg_b);

        let moves_3x3 = all_possible_moves_idx(3, 3);
        let model_a = PolicyValueNet::new(3, 3, moves_3x3.len(), cfg_a, device);
        let model_b = PolicyValueNet::new(3, 3, moves_3x3.len(), cfg_b, device);
        let search_config = SearchConfig {
            all_possible_moves_idx: &moves_3x3,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let openings = generate_openings(
            &opposing_kings_state::<3, 3>(),
            num_openings,
            2,
            &mut StdRng::seed_from_u64(31),
        );
        let stats = eval_match(search_config, &model_a, &model_b, device, exec, &openings);
        assert_eq!(stats.games(), num_openings * 2);
        assert_eq!(stats.as_white.games(), num_openings);
        assert_eq!(stats.as_black.games(), num_openings);
        assert!(stats.total_plies >= num_openings * 2);
        assert!((0.0..=1.0).contains(&stats.score()));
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
        assert_eval_vs_random_suite(
            &device,
            EvalExecution::Batched {
                inference_batch_size: nz(2),
                num_workers: nz(4),
            },
            EvalExecution::Batched {
                inference_batch_size: nz(8),
                num_workers: nz(16),
            },
        );
    }

    #[test]
    fn test_eval_match_batched_mixed_architectures() {
        let device = Device::flex();
        let cfg_a = tiny_nn_config(6, 0);
        let cfg_b = tiny_nn_config(10, 1);

        // Forced-outcome 1x3 board verifies exact color-swapped scoring through batched eval_match.
        let moves_1x3 = all_possible_moves_idx(1, 3);
        let m1_a = PolicyValueNet::new(1, 3, moves_1x3.len(), cfg_a, &device);
        let m1_b = PolicyValueNet::new(1, 3, moves_1x3.len(), cfg_b, &device);
        let forced_stats = eval_match(
            SearchConfig {
                all_possible_moves_idx: &moves_1x3,
                exploration_factor: 1.0,
                num_rollouts_per_state: 4,
            },
            &m1_a,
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
                &model_b,
                &device,
                EvalExecution::Direct {
                    num_workers: Some(nz(2)),
                },
                &openings,
            )
        );

        // Multi-worker batched mixed-architecture match.
        assert_mixed_arch_match(
            &device,
            EvalExecution::Batched {
                inference_batch_size: nz(2),
                num_workers: nz(4),
            },
            3,
        );
    }

    #[test]
    fn test_train_epochs_batched_zero_and_multi_epoch() {
        let state = opposing_kings_state::<1, 3>();
        let params = MctsParams {
            num_games_per_epoch: 2,
            num_rollouts_per_state: 4,
            batch_size: 4,
            training_steps_per_epoch: 2,
            inference_batch_size: nz(2),
            num_workers: Some(nz(4)),
            nn_config: tiny_nn_config(6, 0),
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let mut replay_buffer = ReplayBuffer::new(256);

        // Zero-epoch no-op leaves buffer, optimizer, and weights untouched.
        let mut called = 0;
        let mcts =
            mcts.train_epochs_batched(&state, &mut replay_buffer, 0, nz(2), nz(4), |_, _, _| {
                called += 1;
            });
        assert_eq!(called, 0);
        assert!(replay_buffer.is_empty());
        assert!(mcts.optim.to_record().is_empty());
        assert_eq!(
            mcts.with_search(|s| s.value_and_policy(&state).unwrap()).0,
            before_v
        );

        // Multi-epoch batched training with save_vars + batched eval_vs_random inside on_epoch
        // on both a mid-training epoch (workers paused) and the final epoch (workers closed).
        let ckpt_guard = TempFileGuard::new_bpk("train_epochs_batched_ckpt");
        let mut seen_epochs = Vec::new();
        let mut total_positions = 0;
        let trained = mcts.train_epochs_batched(
            &state,
            &mut replay_buffer,
            3,
            nz(2),
            nz(4),
            |epoch, stats, epoch_model| {
                seen_epochs.push(epoch);
                assert_eq!(stats.white_wins, 0);
                assert!(stats.black_wins >= 2);
                assert_eq!(stats.draws, 0);
                assert_eq!(stats.num_games(), stats.black_wins);
                assert_eq!(stats.positions_generated, stats.num_games() * 2);
                assert_eq!(stats.avg_game_length(), 2.0);
                assert_eq!(stats.training_steps, 2);
                assert!(stats.value_loss.is_finite());
                assert!(stats.policy_loss.is_finite());
                total_positions += stats.positions_generated;

                if epoch >= 1 {
                    epoch_model.save_vars(&ckpt_guard);
                    assert_eq!(
                        epoch_model.eval_vs_random(&state, 4),
                        EvalStats {
                            wins: 2,
                            draws: 0,
                            losses: 2,
                        }
                    );
                }
            },
        );
        assert_eq!(seen_epochs, vec![0, 1, 2]);
        assert_eq!(replay_buffer.len(), total_positions);
        assert!(!trained.optim.to_record().is_empty());

        let (after_v, after_p) = trained.with_search(|s| s.value_and_policy(&state).unwrap());
        assert_ne!(after_v, before_v);
        let mut loaded = Mcts::<1, 3>::with_params(
            ComputeDevice::Cpu,
            MctsParams {
                nn_config: tiny_nn_config(6, 0),
                ..MctsParams::for_testing()
            },
        );
        loaded.load_vars(&ckpt_guard);
        assert_eq!(
            loaded.with_search(|s| s.value_and_policy(&state).unwrap()),
            (after_v, after_p)
        );
    }

    #[test]
    fn test_train_epochs_batched_panic_safety() {
        let state = opposing_kings_state::<1, 3>();
        let params = MctsParams {
            num_games_per_epoch: 2,
            num_rollouts_per_state: 4,
            batch_size: 4,
            training_steps_per_epoch: 1,
            nn_config: tiny_nn_config(6, 0),
            ..MctsParams::for_testing()
        };

        // Case 1: Panic inside on_epoch closes the batch queue and joins workers without deadlock.
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params.clone());
        let mut replay_buffer = ReplayBuffer::new(256);
        let started = std::time::Instant::now();
        let on_epoch_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = mcts.train_epochs_batched(
                &state,
                &mut replay_buffer,
                3,
                nz(2),
                nz(4),
                |epoch, _, _| {
                    if epoch == 0 {
                        panic!("simulated batched on_epoch panic");
                    }
                },
            );
        }));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let payload = on_epoch_panic.expect_err("expected on_epoch panic to propagate");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            msg.contains("simulated batched on_epoch panic"),
            "unexpected panic payload: {msg:?}"
        );

        // Case 2: Worker panic unblocks server and peer workers and propagates without deadlock.
        let mut mcts = Mcts::with_params(
            ComputeDevice::Cpu,
            MctsParams {
                num_games_per_epoch: 4,
                ..params
            },
        );
        mcts.all_possible_moves_idx.clear();
        let mut replay_buffer = ReplayBuffer::new(256);
        let mut on_epoch_calls = 0;
        let started = std::time::Instant::now();
        let worker_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = mcts.train_epochs_batched(
                &state,
                &mut replay_buffer,
                2,
                nz(2),
                nz(4),
                |_, _, _| {
                    on_epoch_calls += 1;
                },
            );
        }));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let worker_payload = worker_panic.expect_err("expected worker panic to propagate");
        let worker_msg = worker_payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| worker_payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            worker_msg.contains("assertion"),
            "unexpected worker panic payload: {worker_msg:?}"
        );
        assert_eq!(on_epoch_calls, 0);
    }

    #[test]
    #[ignore = "requires CUDA runtime"]
    fn test_cuda_train_epochs() {
        let state = opposing_kings_state::<1, 3>();
        let cfg = tiny_nn_config(8, 1);
        let params = MctsParams {
            num_games_per_epoch: 2,
            num_rollouts_per_state: 4,
            batch_size: 4,
            training_steps_per_epoch: 2,
            inference_batch_size: nz(4),
            num_workers: Some(nz(4)),
            nn_config: cfg,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cuda(0), params);
        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let mut replay_buffer = ReplayBuffer::new(256);
        let ckpt_guard = TempFileGuard::new_bpk("cuda_train_epochs_ckpt");

        let mut seen_epochs = Vec::new();
        let mut total_positions = 0;
        let trained = mcts.train_epochs(
            &state,
            &mut replay_buffer,
            2,
            |epoch, stats, epoch_model| {
                seen_epochs.push(epoch);
                assert_eq!(stats.white_wins, 0);
                assert!(stats.black_wins >= 2);
                assert_eq!(stats.draws, 0);
                assert_eq!(stats.positions_generated, stats.num_games() * 2);
                assert!(stats.value_loss.is_finite());
                assert!(stats.policy_loss.is_finite());
                total_positions += stats.positions_generated;

                epoch_model.save_vars(&ckpt_guard);
                assert_eq!(
                    epoch_model.eval_vs_random(&state, 4),
                    EvalStats {
                        wins: 2,
                        draws: 0,
                        losses: 2,
                    }
                );
            },
        );
        assert_eq!(seen_epochs, vec![0, 1]);
        assert_eq!(replay_buffer.len(), total_positions);
        assert!(!trained.optim.to_record().is_empty());

        let (after_v, _) = trained.with_search(|s| s.value_and_policy(&state).unwrap());
        assert_ne!(after_v, before_v);
        let mut cpu_loaded = Mcts::<1, 3>::with_params(
            ComputeDevice::Cpu,
            MctsParams {
                nn_config: cfg,
                ..MctsParams::for_testing()
            },
        );
        cpu_loaded.load_vars(&ckpt_guard);
        let (cpu_v, _) = cpu_loaded.with_search(|s| s.value_and_policy(&state).unwrap());
        assert!(
            (cpu_v - after_v).abs() <= 1e-4,
            "CUDA->CPU checkpoint value mismatch: cuda={after_v}, cpu={cpu_v}"
        );
    }

    #[test]
    #[ignore = "requires CUDA runtime"]
    fn test_cuda_eval_vs_random() {
        let compute_device = ComputeDevice::Cuda(0);
        let device = compute_device.to_burn_device();
        assert_eval_vs_random_suite(
            &device,
            EvalExecution::for_device(compute_device, nz(4), None),
            EvalExecution::for_device(compute_device, nz(2), Some(nz(4))),
        );
    }

    #[test]
    #[ignore = "requires CUDA runtime"]
    fn test_cuda_eval_match_mixed_architectures() {
        let compute_device = ComputeDevice::Cuda(0);
        let device = compute_device.to_burn_device();
        assert_mixed_arch_match(
            &device,
            EvalExecution::for_device(compute_device, nz(2), None),
            2,
        );
    }
}
