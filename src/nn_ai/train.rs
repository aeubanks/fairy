use super::checkpoint::{
    checkpoint_path, resolve_train_nn_config, save_model, try_load_model_into,
};
use super::eval::{
    DEFAULT_INFERENCE_BATCH_SIZE, EvalExecution, EvalStats, InFlightEval, eval_vs_random,
};
use super::game::{BoardState, GameOutcome, all_possible_moves_idx, flip_move_for_player};
use super::mcts::{MctsExample, MctsSearch, PlayoutCap, SearchConfig};
use crate::batch_eval::{BatchQueue, DEFAULT_FLUSH_TIMEOUT};
use crate::board::{Move, presets};
use crate::nn::{ComputeDevice, NNConfig, NNConfigOverrides, PolicyValueNet, boards_to_tensor};
use crate::player::Player;
use crate::timer::Timer;
use burn::module::Module;
use burn::nn::loss::{MseLoss, Reduction};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation;
use burn::tensor::{Device, Tensor, TensorData};
use log::info;
use rand::{Rng, thread_rng};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

const CHECKPOINT_INTERVAL_EPOCHS: usize = 5;
const EVAL_INTERVAL_EPOCHS: usize = 10;
const EVAL_GAMES: usize = 20;
pub const DEFAULT_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(64).unwrap();
pub const DEFAULT_TRAINING_STEPS_PER_EPOCH: NonZeroUsize = NonZeroUsize::new(64).unwrap();
pub const DEFAULT_REPLAY_BUFFER_CAPACITY: NonZeroUsize = NonZeroUsize::new(100_000).unwrap();

struct ReplayBuffer<const W: usize, const H: usize> {
    examples: VecDeque<MctsExample<W, H>>,
    capacity: NonZeroUsize,
}

impl<const W: usize, const H: usize> ReplayBuffer<W, H> {
    fn new(capacity: NonZeroUsize) -> Self {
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
        self.capacity.get()
    }

    fn push(&mut self, examples: impl IntoIterator<Item = MctsExample<W, H>>) {
        for example in examples {
            if self.examples.len() == self.capacity.get() {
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

#[cfg_attr(test, derive(Clone))]
struct TrainingStats {
    white_wins: usize,
    black_wins: usize,
    draws: usize,
    total_plies: usize,
    positions_generated: usize,
    training_steps: usize,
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
            total_plies: pending.total_plies,
            positions_generated: pending.positions_generated,
            training_steps,
            samples_trained: step_stats.samples_trained,
            value_loss: step_stats.value_loss,
            policy_loss: step_stats.policy_loss,
        }
    }

    fn num_games(&self) -> usize {
        self.white_wins + self.black_wins + self.draws
    }

    fn avg_game_length(&self) -> f64 {
        let games = self.num_games();
        assert!(games > 0, "cannot compute avg_game_length with zero games");
        self.total_plies as f64 / games as f64
    }
}

#[derive(Default)]
struct TrainingRunSummary {
    epochs: usize,
    games: usize,
    total_plies: usize,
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
        assert!(
            stats.positions_generated <= stats.total_plies,
            "recorded positions ({}) cannot exceed total plies ({})",
            stats.positions_generated,
            stats.total_plies
        );
        self.epochs += 1;
        self.games += games;
        self.total_plies += stats.total_plies;
        self.positions_generated += stats.positions_generated;
        self.optimizer_steps += stats.training_steps;
        self.samples_trained += stats.samples_trained;
    }

    fn avg_game_length(&self) -> f64 {
        assert!(
            self.games > 0,
            "cannot compute avg_game_length with zero games"
        );
        self.total_plies as f64 / self.games as f64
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

#[derive(Default)]
struct PendingEpochGames {
    white_wins: usize,
    black_wins: usize,
    draws: usize,
    total_plies: usize,
    positions_generated: usize,
}

impl PendingEpochGames {
    fn num_games(&self) -> usize {
        self.white_wins + self.black_wins + self.draws
    }

    fn is_ready(&self, min_games: usize) -> bool {
        self.num_games() >= min_games && self.positions_generated > 0
    }

    fn record(&mut self, outcome: GameOutcome, plies: usize, positions: usize) {
        assert!(
            positions <= plies,
            "recorded positions ({positions}) cannot exceed plies ({plies})"
        );
        match outcome {
            GameOutcome::Win(Player::White) => self.white_wins += 1,
            GameOutcome::Win(Player::Black) => self.black_wins += 1,
            GameOutcome::Draw => self.draws += 1,
        }
        self.total_plies += plies;
        self.positions_generated += positions;
    }
}

struct EpochModel<'a, const W: usize, const H: usize> {
    save_model: &'a PolicyValueNet,
    eval_model: &'a PolicyValueNet,
    search_config: SearchConfig<'a>,
    device: &'a Device,
    eval_exec: EvalExecution,
}

impl<const W: usize, const H: usize> EpochModel<'_, W, H> {
    fn save_vars(&self, path: impl AsRef<Path>) {
        save_model(self.save_model, path);
    }

    fn eval_vs_random(&self, starting_state: &BoardState<W, H>, num_games: usize) -> EvalStats {
        eval_vs_random(
            self.search_config,
            self.eval_model,
            self.device,
            self.eval_exec,
            starting_state,
            num_games,
        )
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

fn scaled_training_steps(
    max_steps: usize,
    buffer_len: usize,
    buffer_capacity: NonZeroUsize,
) -> usize {
    assert!(max_steps > 0, "training steps must be positive");
    assert!(
        (1..=buffer_capacity.get()).contains(&buffer_len),
        "buffer_len ({buffer_len}) must be in 1..={}",
        buffer_capacity.get()
    );
    let scaled =
        (max_steps as u128 * buffer_len as u128).div_ceil(buffer_capacity.get() as u128) as usize;
    debug_assert!((1..=max_steps).contains(&scaled));
    scaled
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

#[derive(Clone)]
struct MctsParams {
    exploration_factor: f32,
    learning_rate: f64,
    playout_cap: PlayoutCap,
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
            playout_cap: PlayoutCap::fixed(NonZeroUsize::new(50).unwrap()),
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
            playout_cap: PlayoutCap::fixed(NonZeroUsize::new(10).unwrap()),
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
    playout_cap: PlayoutCap,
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
            playout_cap: params.playout_cap,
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
        try_load_model_into(&mut self.model, p)
    }

    fn load_vars(&mut self, p: impl AsRef<Path>) {
        self.try_load_vars(p).unwrap_or_else(|err| panic!("{err}"));
    }

    fn search_config(&self) -> SearchConfig<'_> {
        SearchConfig {
            all_possible_moves_idx: &self.all_possible_moves_idx,
            exploration_factor: self.exploration_factor,
            num_rollouts_per_state: self.playout_cap.full_rollouts().get(),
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

    // (board, vs, ps)
    #[cfg(test)]
    fn examples_to_training_data(
        &self,
        examples: &[&MctsExample<W, H>],
    ) -> (Tensor<4>, Tensor<1>, Tensor<2>) {
        let train_device = self.device.clone().autodiff();
        encode_training_batch(examples, &self.all_possible_moves_idx, &train_device)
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
        assert!(
            starting_state.game_result(&FxHashSet::default()).is_none(),
            "starting_state must be non-terminal"
        );

        let Self {
            all_possible_moves_idx,
            exploration_factor,
            learning_rate,
            playout_cap,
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
            num_rollouts_per_state: playout_cap.full_rollouts().get(),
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
                                .get_examples(starting_state, playout_cap)
                                .expect("Direct evaluator cannot stop");

                            let Ok(mut state) = replay.lock() else {
                                break;
                            };
                            if stop.load(Ordering::Acquire) {
                                break;
                            }
                            let num_examples = game.examples.len();
                            state.buffer.push(game.examples);
                            state.pending.record(game.outcome, game.plies, num_examples);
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
                    !state.worker_panicked && !state.pending.is_ready(num_games_per_epoch)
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
                let effective_steps = scaled_training_steps(
                    training_steps_per_epoch,
                    state.buffer.len(),
                    state.buffer.capacity,
                );
                if epoch + 1 == epochs {
                    stop.store(true, Ordering::Release);
                }
                drop(state);

                let (updated_model, step_stats) =
                    run_training_steps(model, &mut optim, learning_rate, effective_steps, || {
                        sample_training_batch(
                            &replay,
                            batch_size,
                            &all_possible_moves_idx,
                            &train_device,
                            &mut rng,
                        )
                    });
                model = updated_model;

                let valid_model = Arc::new(model.valid());
                *latest_model.write().unwrap() = Arc::clone(&valid_model);

                let stats = TrainingStats::from_epoch(pending, effective_steps, step_stats);
                let epoch_model = EpochModel {
                    save_model: &valid_model,
                    eval_model: &valid_model,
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
            playout_cap,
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
        assert!(
            starting_state.game_result(&FxHashSet::default()).is_none(),
            "starting_state must be non-terminal"
        );

        let Self {
            all_possible_moves_idx,
            exploration_factor,
            learning_rate,
            playout_cap,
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
            num_rollouts_per_state: playout_cap.full_rollouts().get(),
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
        let inference_dtype = compute_device.inference_dtype(&device);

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
                            let Ok(game) = search.get_examples(starting_state, playout_cap) else {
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
                                    state.pending.record(game.outcome, game.plies, num_examples);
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
            let mut infer_model = Some(model.to_inference(inference_dtype));

            for epoch in 0..epochs {
                {
                    let eval_model = infer_model
                        .as_ref()
                        .expect("infer_model must be populated at epoch start");
                    server.serve_until_pipelined(
                        || {
                            let state = replay
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            state.pending.is_ready(num_games_per_epoch)
                        },
                        |_model_id, reqs| {
                            InFlightEval::submit(
                                eval_model,
                                &device,
                                reqs,
                                inference_batch_size.get(),
                            )
                        },
                        InFlightEval::finish,
                    );
                }
                // Drop the inference copy before training to avoid retaining duplicate GPU weights.
                infer_model = None;

                if server.worker_panicked() {
                    break;
                }

                let (pending, effective_steps) = {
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
                    let effective_steps = scaled_training_steps(
                        training_steps_per_epoch,
                        state.buffer.len(),
                        state.buffer.capacity,
                    );
                    if epoch + 1 == epochs {
                        stop.store(true, Ordering::Release);
                    }
                    (pending, effective_steps)
                };
                if epoch + 1 == epochs {
                    server.close();
                }

                let (updated_model, step_stats) =
                    run_training_steps(model, &mut optim, learning_rate, effective_steps, || {
                        sample_training_batch(
                            &replay,
                            batch_size,
                            &all_possible_moves_idx,
                            &train_device,
                            &mut rng,
                        )
                    });
                model = updated_model;

                let save_valid = model.valid();
                let refreshed_infer = model.to_inference(inference_dtype);
                let stats = TrainingStats::from_epoch(pending, effective_steps, step_stats);
                let epoch_model = EpochModel {
                    save_model: &save_valid,
                    eval_model: &refreshed_infer,
                    search_config,
                    device: &device,
                    eval_exec,
                };
                on_epoch(epoch, &stats, &epoch_model);

                if epoch + 1 < epochs {
                    infer_model = Some(refreshed_infer);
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
            playout_cap,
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

#[derive(Clone, Debug, PartialEq)]
pub struct TrainAiConfig {
    pub load_vars_path: Option<PathBuf>,
    pub save_vars_path: Option<PathBuf>,
    pub stats_path: Option<PathBuf>,
    pub epochs: usize,
    pub learning_rate: f64,
    pub exploration_factor: f32,
    pub num_games_per_epoch: usize,
    pub playout_cap: PlayoutCap,
    pub batch_size: NonZeroUsize,
    pub training_steps_per_epoch: NonZeroUsize,
    pub replay_buffer_capacity: NonZeroUsize,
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
        playout_cap,
        batch_size,
        training_steps_per_epoch,
        replay_buffer_capacity,
        inference_batch_size,
        num_workers,
        nn_config_overrides,
        device: compute_device,
    } = config;
    let nn_config = resolve_train_nn_config(load_vars_path.as_deref(), nn_config_overrides)
        .unwrap_or_else(|err| panic!("{err}"));
    info!("device: {compute_device}");
    info!("playout cap: {playout_cap}");
    info!("replay buffer capacity: {replay_buffer_capacity}");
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
        playout_cap,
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
    let mut replay_buffer = ReplayBuffer::new(replay_buffer_capacity);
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
    let infer_model = mcts
        .model
        .to_inference(mcts.compute_device.inference_dtype(&mcts.device));
    let search = mcts.search_with(&infer_model);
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
        for _ in 0..playout_cap.full_rollouts().get() {
            search
                .perform_one_rollout(&mut node, &state, &mut visited)
                .expect("Direct evaluator cannot stop");
        }
        let m = node.best_move();
        assert!(visited.insert(state.clone()));
        state = state.make_move(m);
        node = node.into_child(m);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, BoardSquare};
    use crate::coord::Coord;
    use crate::moves;
    use crate::nn_ai::checkpoint::try_load_model;
    use crate::nn_ai::eval::{MatchStats, eval_match};
    use crate::nn_ai::game::{GameState, move_probabilities};
    use crate::nn_ai::mcts::NnPlayer;
    use crate::nn_ai::test_support::{
        TempFileGuard, forced_cycle_state, nz, opposing_kings_state, tiny_nn_config,
    };
    use crate::piece::{Piece, Type};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::collections::HashSet;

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
        let mut buf = ReplayBuffer::<1, 2>::new(nz(3));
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
            playout_cap: PlayoutCap::fixed(nz(4)),
            ..MctsParams::for_testing()
        };
        let batch_size = params.batch_size;
        let training_steps_per_epoch = params.training_steps_per_epoch;
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        assert!(mcts.optim.to_record().is_empty());
        let mut replay_buffer = ReplayBuffer::new(nz(256));

        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let (trained, stats) = train_one_epoch(mcts, &state, &mut replay_buffer);
        assert_eq!(stats.white_wins, 0);
        assert!(stats.black_wins >= 1);
        assert_eq!(stats.draws, 0);
        assert_eq!(stats.num_games(), stats.black_wins);
        assert_eq!(stats.positions_generated, stats.num_games() * 2);
        assert_eq!(
            stats.training_steps,
            scaled_training_steps(
                training_steps_per_epoch,
                replay_buffer.len(),
                replay_buffer.capacity
            )
        );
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
        assert_eq!(
            stats2.training_steps,
            scaled_training_steps(
                training_steps_per_epoch,
                replay_buffer.len(),
                replay_buffer.capacity
            )
        );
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
            total_plies: 20,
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
            total_plies: 44,
            positions_generated: 44,
            training_steps: 4,
            samples_trained: 64,
            value_loss: 0.4,
            policy_loss: 0.8,
        });

        assert_eq!(summary.epochs, 2);
        assert_eq!(summary.games, 8);
        assert_eq!(summary.total_plies, 64);
        assert_eq!(summary.positions_generated, 64);
        assert_eq!(summary.optimizer_steps, 8);
        assert_eq!(summary.samples_trained, 96);
        assert_eq!(summary.avg_game_length(), 8.0);
        assert_eq!(summary.samples_per_position(), 1.5);
        assert_eq!(summary.approx_epochs_in_buffer(64), 2.0);
        assert_eq!(summary.approx_epochs_in_buffer(48), 1.5);

        // With playout cap randomization, avg_game_length uses total_plies while
        // samples_per_position and approx_epochs_in_buffer stay denominated by positions_generated.
        let epoch1 = TrainingStats {
            white_wins: 2,
            black_wins: 1,
            draws: 0,
            total_plies: 30,
            positions_generated: 10,
            training_steps: 4,
            samples_trained: 30,
            value_loss: 0.3,
            policy_loss: 0.7,
        };
        let epoch2 = TrainingStats {
            white_wins: 1,
            black_wins: 3,
            draws: 1,
            total_plies: 50,
            positions_generated: 15,
            training_steps: 4,
            samples_trained: 45,
            value_loss: 0.2,
            policy_loss: 0.6,
        };
        assert_eq!(epoch1.avg_game_length(), 10.0);
        assert_eq!(epoch2.avg_game_length(), 10.0);
        let mut randomized_summary = TrainingRunSummary::default();
        randomized_summary.record_epoch(&epoch1);
        randomized_summary.record_epoch(&epoch2);
        assert_eq!(randomized_summary.games, 8);
        assert_eq!(randomized_summary.total_plies, 80);
        assert_eq!(randomized_summary.positions_generated, 25);
        assert_eq!(randomized_summary.avg_game_length(), 10.0);
        assert_eq!(randomized_summary.samples_per_position(), 3.0);
        assert_eq!(randomized_summary.approx_epochs_in_buffer(25), 2.0);
        assert_eq!(randomized_summary.approx_epochs_in_buffer(15), 1.2);

        // PendingEpochGames requires both min_games and at least one recorded position.
        let mut pending = PendingEpochGames::default();
        pending.record(GameOutcome::Draw, 4, 0);
        pending.record(GameOutcome::Win(Player::White), 2, 0);
        assert_eq!(pending.num_games(), 2);
        assert_eq!(pending.total_plies, 6);
        assert_eq!(pending.positions_generated, 0);
        assert!(!pending.is_ready(2));
        pending.record(GameOutcome::Win(Player::Black), 2, 1);
        assert!(pending.is_ready(2));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pending.record(GameOutcome::Draw, 2, 3);
            }))
            .is_err()
        );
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
            playout_cap: PlayoutCap::fixed(nz(4)),
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let mut replay_buffer = ReplayBuffer::new(DEFAULT_REPLAY_BUFFER_CAPACITY);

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
            playout_cap: PlayoutCap::fixed(nz(4)),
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
        let mut white_buf = ReplayBuffer::new(DEFAULT_REPLAY_BUFFER_CAPACITY);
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
        let mut draw_buf = ReplayBuffer::new(DEFAULT_REPLAY_BUFFER_CAPACITY);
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
            playout_cap: PlayoutCap::fixed(nz(4)),
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let game1 = mcts.with_search(|s| s.get_examples(&state, mcts.playout_cap).unwrap());
        let game2 = mcts.with_search(|s| s.get_examples(&state, mcts.playout_cap).unwrap());
        assert_eq!(game1.examples.len(), 2);
        assert_eq!(game2.examples.len(), 2);

        let mut replay_buffer = ReplayBuffer::new(nz(16));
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
            playout_cap: PlayoutCap::fixed(nz(4)),
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let mut replay_buffer = ReplayBuffer::new(DEFAULT_REPLAY_BUFFER_CAPACITY);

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
            playout_cap: PlayoutCap::fixed(nz(4)),
            training_steps_per_epoch: 1,
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let mut replay_buffer = ReplayBuffer::new(nz(256));

        let trainer_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = mcts.train_epochs(&state, &mut replay_buffer, 3, |epoch, _, _| {
                if epoch == 0 {
                    panic!("simulated callback panic");
                }
            });
        }));
        assert!(trainer_panic.is_err());

        let mut guard_buf = ReplayBuffer::<1, 3>::new(nz(16));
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
            playout_cap: PlayoutCap::fixed(nz(4)),
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let mut replay_buffer = ReplayBuffer::new(nz(256));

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
    fn test_train_epochs_batched_zero_and_multi_epoch() {
        let state = opposing_kings_state::<1, 3>();
        let params = MctsParams {
            num_games_per_epoch: 2,
            playout_cap: PlayoutCap::fixed(nz(4)),
            batch_size: 4,
            training_steps_per_epoch: 2,
            inference_batch_size: nz(2),
            num_workers: Some(nz(4)),
            nn_config: tiny_nn_config(6, 0),
            ..MctsParams::for_testing()
        };
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params);
        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let mut replay_buffer = ReplayBuffer::new(nz(256));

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
                total_positions += stats.positions_generated;
                assert_eq!(
                    stats.training_steps,
                    scaled_training_steps(2, total_positions, nz(256))
                );
                assert!(stats.value_loss.is_finite());
                assert!(stats.policy_loss.is_finite());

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
            playout_cap: PlayoutCap::fixed(nz(4)),
            batch_size: 4,
            training_steps_per_epoch: 1,
            nn_config: tiny_nn_config(6, 0),
            ..MctsParams::for_testing()
        };

        // Case 1: Panic inside on_epoch closes the batch queue and joins workers without deadlock.
        let mcts = Mcts::with_params(ComputeDevice::Cpu, params.clone());
        let mut replay_buffer = ReplayBuffer::new(nz(256));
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
        let mut replay_buffer = ReplayBuffer::new(nz(256));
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
    fn test_train_epochs_playout_cap_and_terminal_guard() {
        #[derive(Copy, Clone)]
        enum TrainMode {
            Cpu,
            Batched,
        }

        fn run_mode(mode: TrainMode) {
            let run = |mcts: Mcts<1, 3>,
                       state: &BoardState<1, 3>,
                       buf: &mut ReplayBuffer<1, 3>,
                       epochs: usize,
                       on_epoch: &mut dyn FnMut(usize, &TrainingStats, &EpochModel<'_, 1, 3>)|
             -> Mcts<1, 3> {
                match mode {
                    TrainMode::Cpu => {
                        mcts.train_epochs_cpu(state, buf, epochs, Some(nz(2)), on_epoch)
                    }
                    TrainMode::Batched => {
                        mcts.train_epochs_batched(state, buf, epochs, nz(2), nz(2), on_epoch)
                    }
                }
            };

            let make_mcts = |num_games_per_epoch, playout_cap, batch_size| {
                Mcts::with_params(
                    ComputeDevice::Cpu,
                    MctsParams {
                        num_games_per_epoch,
                        playout_cap,
                        batch_size,
                        training_steps_per_epoch: 1,
                        nn_config: tiny_nn_config(4, 0),
                        ..MctsParams::for_testing()
                    },
                )
            };

            // 1. Randomized playout cap records a subset of plies while avg_game_length stays exact.
            let state = opposing_kings_state::<1, 3>();
            let cap = PlayoutCap::randomized(nz(4), nz(1), 0.25).unwrap();
            let mut buf = ReplayBuffer::new(nz(256));
            let mut stats_out = None;
            let _ = run(
                make_mcts(12, cap, 4),
                &state,
                &mut buf,
                1,
                &mut |_, stats, _| {
                    stats_out = Some(stats.clone());
                },
            );
            let stats = stats_out.expect("expected epoch callback");
            assert!(stats.num_games() >= 12);
            assert_eq!(stats.total_plies, stats.num_games() * 2);
            assert!(stats.positions_generated > 0);
            assert!(stats.positions_generated < stats.total_plies);
            assert_eq!(stats.avg_game_length(), 2.0);
            assert_eq!(buf.len(), stats.positions_generated);

            // 2. Low full_search_prob waits until at least one position is recorded across 0-example games.
            let low_prob_cap = PlayoutCap::randomized(nz(4), nz(1), 0.15).unwrap();
            let mut low_buf = ReplayBuffer::new(nz(256));
            let mut total_positions = 0;
            let _ = run(
                make_mcts(1, low_prob_cap, 2),
                &state,
                &mut low_buf,
                3,
                &mut |_, stats, _| {
                    assert!(stats.num_games() >= 1);
                    assert!(stats.positions_generated > 0);
                    assert!(stats.positions_generated <= stats.total_plies);
                    assert_eq!(stats.total_plies, stats.num_games() * 2);
                    assert_eq!(stats.avg_game_length(), 2.0);
                    total_positions += stats.positions_generated;
                },
            );
            assert_eq!(low_buf.len(), total_positions);

            // 3. Terminal starting_state is a no-op at epochs == 0 and panics at epochs > 0.
            let terminal = BoardState {
                board: BoardSquare::<1, 3>::with_pieces(&[(
                    Coord::new(0, 0),
                    Piece::new(Player::White, Type::King),
                )]),
                player: Player::Black,
            };
            let mut term_buf = ReplayBuffer::new(nz(16));
            let term_mcts = run(
                make_mcts(1, cap, 2),
                &terminal,
                &mut term_buf,
                0,
                &mut |_, _, _| {
                    panic!("epochs == 0 must not invoke callback");
                },
            );
            assert!(term_buf.is_empty());

            let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = run(term_mcts, &terminal, &mut term_buf, 1, &mut |_, _, _| {});
            }));
            let payload = panic_res.expect_err("expected panic on terminal starting_state");
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert!(
                msg.contains("starting_state must be non-terminal"),
                "unexpected panic payload: {msg:?}"
            );
        }

        run_mode(TrainMode::Cpu);
        run_mode(TrainMode::Batched);
    }

    #[test]
    fn test_scaled_training_steps() {
        let cap = nz(100_000);
        assert_eq!(scaled_training_steps(64, 1, cap), 1);
        assert_eq!(scaled_training_steps(64, 1562, cap), 1);
        assert_eq!(scaled_training_steps(64, 1563, cap), 2);
        assert_eq!(scaled_training_steps(64, 50_000, cap), 32);
        assert_eq!(scaled_training_steps(64, 50_001, cap), 33);
        assert_eq!(scaled_training_steps(64, 100_000, cap), 64);

        assert_eq!(scaled_training_steps(1, 1, cap), 1);
        assert_eq!(scaled_training_steps(1, 100_000, cap), 1);

        assert_eq!(
            scaled_training_steps(usize::MAX, usize::MAX, NonZeroUsize::MAX),
            usize::MAX
        );
        assert_eq!(scaled_training_steps(usize::MAX, 1, NonZeroUsize::MAX), 1);
        assert_eq!(
            scaled_training_steps(usize::MAX, usize::MAX / 2, NonZeroUsize::MAX),
            usize::MAX / 2
        );

        for cap in 1..=16 {
            let capacity = nz(cap);
            for max_steps in 1..=16 {
                let mut prev = 1;
                for len in 1..=cap {
                    let steps = scaled_training_steps(max_steps, len, capacity);
                    assert!((1..=max_steps).contains(&steps));
                    assert!(steps >= prev);
                    prev = steps;
                }
                assert_eq!(scaled_training_steps(max_steps, cap, capacity), max_steps);
            }
        }

        assert!(std::panic::catch_unwind(|| scaled_training_steps(0, 1, nz(4))).is_err());
        assert!(std::panic::catch_unwind(|| scaled_training_steps(4, 0, nz(4))).is_err());
        assert!(std::panic::catch_unwind(|| scaled_training_steps(4, 5, nz(4))).is_err());
    }

    #[test]
    fn test_train_epochs_scales_training_steps_by_buffer_fill() {
        #[derive(Copy, Clone)]
        enum TrainMode {
            Cpu,
            Batched,
        }

        let state = opposing_kings_state::<1, 3>();
        let batch_size = 4;
        let max_steps = 8;

        for mode in [TrainMode::Cpu, TrainMode::Batched] {
            let run_once = |capacity: NonZeroUsize| -> (TrainingStats, usize) {
                let mcts = Mcts::with_params(
                    ComputeDevice::Cpu,
                    MctsParams {
                        num_games_per_epoch: 1,
                        playout_cap: PlayoutCap::fixed(nz(4)),
                        batch_size,
                        training_steps_per_epoch: max_steps,
                        num_workers: Some(nz(1)),
                        nn_config: tiny_nn_config(4, 0),
                        ..MctsParams::for_testing()
                    },
                );
                let mut buf = ReplayBuffer::new(capacity);
                let mut stats_out = None;
                let on_epoch = |_, stats: &TrainingStats, _: &EpochModel<'_, 1, 3>| {
                    stats_out = Some(stats.clone());
                };
                match mode {
                    TrainMode::Cpu => {
                        let _ = mcts.train_epochs_cpu(&state, &mut buf, 1, Some(nz(1)), on_epoch);
                    }
                    TrainMode::Batched => {
                        let _ =
                            mcts.train_epochs_batched(&state, &mut buf, 1, nz(2), nz(1), on_epoch);
                    }
                }
                (stats_out.expect("expected epoch callback"), buf.len())
            };

            let (partial_stats, partial_len) = run_once(nz(256));
            assert!(partial_stats.training_steps < max_steps);
            assert_eq!(
                partial_stats.training_steps,
                scaled_training_steps(max_steps, partial_len, nz(256))
            );
            assert_eq!(
                partial_stats.samples_trained,
                partial_stats.training_steps * batch_size.min(partial_len)
            );

            let (full_stats, full_len) = run_once(nz(2));
            assert_eq!(full_len, 2);
            assert_eq!(full_stats.training_steps, max_steps);
            assert_eq!(
                full_stats.samples_trained,
                full_stats.training_steps * batch_size.min(full_len)
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA runtime"]
    fn test_cuda_end_to_end_smoke() {
        let cpu_dev = ComputeDevice::Cpu.to_burn_device();
        let cuda_dev = ComputeDevice::Cuda(0).to_burn_device();
        let expected_dtype = if cuda_dev.supports_dtype(burn::tensor::FloatDType::BF16) {
            burn::tensor::FloatDType::BF16
        } else {
            burn::tensor::FloatDType::F32
        };
        assert_eq!(
            ComputeDevice::Cuda(0).inference_dtype(&cuda_dev),
            expected_dtype
        );
        let state = opposing_kings_state::<1, 3>();
        let empty_board = BoardSquare::<1, 3>::default();
        let cfg = tiny_nn_config(8, 1);
        let moves_idx = all_possible_moves_idx(1, 3);
        let num_moves = moves_idx.len();

        let inputs = [(&state.board, Player::White), (&empty_board, Player::Black)];
        let xs_cpu = boards_to_tensor(inputs, &cpu_dev);
        let xs_cuda = boards_to_tensor(inputs, &cuda_dev);

        let forward_vecs = |model: &PolicyValueNet, xs: Tensor<4>| {
            let (ps, vs) = model.forward(xs);
            (
                ps.into_data().try_to_vec::<f32>().unwrap(),
                vs.into_data().try_to_vec::<f32>().unwrap(),
            )
        };
        let assert_outputs_close = |expected: &[f32], actual: &[f32], tol: f32, label: &str| {
            assert_eq!(expected.len(), actual.len());
            for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
                    "{label} mismatch at {i}: expected={a}, actual={b}"
                );
            }
        };

        // 1. CPU <-> CUDA forward parity.
        let cpu_model = PolicyValueNet::new(1, 3, num_moves, cfg, &cpu_dev);
        let (cpu_ps, cpu_vs) = forward_vecs(&cpu_model, xs_cpu.clone());

        let transferred_cuda = cpu_model.clone().to_device(&cuda_dev);
        assert_eq!(transferred_cuda.config(), cfg);
        let (tr_ps, tr_vs) = forward_vecs(&transferred_cuda, xs_cuda.clone());
        assert_outputs_close(&cpu_ps, &tr_ps, 1e-4, "to_device policy");
        assert_outputs_close(&cpu_vs, &tr_vs, 1e-4, "to_device value");

        // 2. .bpk CPU <-> CUDA cross-loading.
        let cpu_ckpt = TempFileGuard::new_bpk("cuda_e2e_cpu_to_cuda");
        save_model(&cpu_model, &cpu_ckpt);

        let cuda_model = try_load_model::<1, 3>(&cpu_ckpt, num_moves, &cuda_dev).unwrap();
        assert_eq!(cuda_model.config(), cfg);
        let (cuda_ps, cuda_vs) = forward_vecs(&cuda_model, xs_cuda);
        assert_outputs_close(&cpu_ps, &cuda_ps, 1e-4, "CPU->CUDA policy");
        assert_outputs_close(&cpu_vs, &cuda_vs, 1e-4, "CPU->CUDA value");

        let cuda_infer_model = cuda_model.to_inference(expected_dtype);
        assert_eq!(
            cuda_infer_model.dtype(),
            burn::tensor::DType::from(expected_dtype)
        );
        let (cpu_flat, cpu_row_len) = cpu_model.forward_flat(xs_cpu.clone());
        let xs_cuda_infer = boards_to_tensor(inputs, (&cuda_dev, cuda_infer_model.dtype()));
        let (cuda_infer_flat, cuda_infer_row_len) = cuda_infer_model.forward_flat(xs_cuda_infer);
        assert_eq!(cuda_infer_row_len, cpu_row_len);
        let infer_tol = match expected_dtype {
            burn::tensor::FloatDType::BF16 => 5e-2,
            _ => 1e-4,
        };
        assert_outputs_close(
            &cpu_flat,
            &cuda_infer_flat,
            infer_tol,
            "CUDA inference forward_flat",
        );

        let cuda_player =
            NnPlayer::<1, 3>::load(&cpu_ckpt, nz(2), 1.0, ComputeDevice::Cuda(0)).unwrap();
        assert_eq!(cuda_player.config(), cfg);
        assert_eq!(
            cuda_player.model_dtype(),
            burn::tensor::DType::from(expected_dtype)
        );
        let mut game = GameState::new(state.board.clone(), state.player);
        let nn_move = cuda_player.select_move(&mut game).unwrap();
        assert_eq!(nn_move.total_visits, 2);
        assert!(moves::all_legal_moves(game.board(), Player::White).contains(&nn_move.mv));

        let cuda_ckpt = TempFileGuard::new_bpk("cuda_e2e_cuda_to_cpu");
        save_model(&cuda_model, &cuda_ckpt);

        let reloaded_cpu = try_load_model::<1, 3>(&cuda_ckpt, num_moves, &cpu_dev).unwrap();
        assert_eq!(reloaded_cpu.config(), cfg);
        let (reloaded_ps, reloaded_vs) = forward_vecs(&reloaded_cpu, xs_cpu);
        assert_outputs_close(&cpu_ps, &reloaded_ps, 1e-5, "CUDA->CPU policy");
        assert_outputs_close(&cpu_vs, &reloaded_vs, 1e-5, "CUDA->CPU value");

        // 3. ComputeDevice::Cuda(0) training and eval_vs_random.
        let params = MctsParams {
            num_games_per_epoch: 2,
            playout_cap: PlayoutCap::fixed(nz(4)),
            batch_size: 2,
            training_steps_per_epoch: 2,
            inference_batch_size: nz(2),
            num_workers: Some(nz(2)),
            nn_config: cfg,
            ..MctsParams::for_testing()
        };
        let mut mcts = Mcts::<1, 3>::with_params(ComputeDevice::Cuda(0), params);
        mcts.load_vars(&cpu_ckpt);
        let (before_v, _) = mcts.with_search(|s| s.value_and_policy(&state).unwrap());
        let mut replay_buffer = ReplayBuffer::new(nz(256));
        let trained_ckpt = TempFileGuard::new_bpk("cuda_e2e_trained_ckpt");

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

                epoch_model.save_vars(&trained_ckpt);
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
        cpu_loaded.load_vars(&trained_ckpt);
        let (cpu_v, _) = cpu_loaded.with_search(|s| s.value_and_policy(&state).unwrap());
        assert!(
            (cpu_v - after_v).abs() <= 1e-4,
            "CUDA->CPU checkpoint value mismatch: cuda={after_v}, cpu={cpu_v}"
        );

        // 4. ComputeDevice::Cuda(0) eval_match (inference-cast models).
        let trained_cuda_model = trained.model.to_inference(expected_dtype);
        assert_eq!(
            trained_cuda_model.dtype(),
            burn::tensor::DType::from(expected_dtype)
        );
        let match_search_config = SearchConfig {
            all_possible_moves_idx: &moves_idx,
            exploration_factor: 1.0,
            num_rollouts_per_state: 4,
        };
        let match_stats = eval_match(
            match_search_config,
            &cuda_infer_model,
            match_search_config,
            &trained_cuda_model,
            &cuda_dev,
            EvalExecution::for_device(ComputeDevice::Cuda(0), nz(2), None),
            &[state.clone(), state.clone()],
        );
        assert_eq!(
            match_stats,
            MatchStats {
                as_white: EvalStats {
                    wins: 0,
                    draws: 0,
                    losses: 2,
                },
                as_black: EvalStats {
                    wins: 2,
                    draws: 0,
                    losses: 0,
                },
                total_plies: 8,
            }
        );
    }
}
