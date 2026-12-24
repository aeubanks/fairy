use crate::board::{Board, board_piece_to_square};
use crate::coord::Coord;
use crate::nn::{ComputeDevice, NNBody, NNConfig, NNPolicyHead, NNValueHead, boards_to_tensor};
use crate::piece::{Piece, Type};
use crate::player::Player;
use crate::tablebase::{PieceSet, TBBoard, TBMoveType, Tablebase, generate_tablebase};
use crate::timer::Timer;
use burn::module::Module;
use burn::nn::loss::{CrossEntropyLossConfig, MseLoss, Reduction};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Int, Tensor, TensorData};
use log::info;
use rand::{Rng, thread_rng};

#[derive(Module, Debug)]
struct PolicyNet {
    body: NNBody,
    policy_head: NNPolicyHead,
}

impl PolicyNet {
    fn new(
        width: usize,
        height: usize,
        num_outputs: usize,
        nn_config: NNConfig,
        device: &Device,
    ) -> Self {
        Self {
            body: NNBody::new(nn_config, device),
            policy_head: NNPolicyHead::new(width, height, num_outputs, nn_config, device),
        }
    }

    fn forward(&self, xs: Tensor<4>) -> Tensor<2> {
        self.policy_head.forward(self.body.forward(xs))
    }
}

#[derive(Module, Debug)]
struct ValueNet {
    body: NNBody,
    value_head: NNValueHead,
}

impl ValueNet {
    fn new(width: usize, height: usize, nn_config: NNConfig, device: &Device) -> Self {
        Self {
            body: NNBody::new(nn_config, device),
            value_head: NNValueHead::new(width, height, nn_config, device),
        }
    }

    fn forward(&self, xs: Tensor<4>) -> Tensor<1> {
        self.value_head.forward(self.body.forward(xs))
    }
}

fn tablebase<const W: usize, const H: usize>() -> Tablebase<W, H> {
    use Player::*;
    use Type::*;

    let mut pieces = Vec::new();

    for p in [White, Black] {
        for ty in [Queen, Rook, Knight] {
            pieces.push(Piece::new(p, ty));
        }
    }

    let mut sets = Vec::new();

    for p1 in &pieces {
        for p2 in &pieces {
            sets.push(PieceSet::new(&[
                Piece::new(White, King),
                Piece::new(Black, King),
                *p1,
                *p2,
            ]));
        }
    }

    generate_tablebase(&sets)
}

fn rand_board_for_tablebase<const W: usize, const H: usize>() -> TBBoard<W, H> {
    use Player::*;
    use Type::*;

    fn add_piece<const W: usize, const H: usize>(b: &mut TBBoard<W, H>, p: Piece) {
        let mut rng = thread_rng();
        loop {
            let try_coord = Coord::new(rng.gen_range(0..(W as i8)), rng.gen_range(0..(H as i8)));
            if b.get(try_coord).is_some() {
                continue;
            }
            b.add_piece(try_coord, p);
            break;
        }
    }
    let mut b = TBBoard::default();

    add_piece(&mut b, Piece::new(White, King));
    add_piece(&mut b, Piece::new(Black, King));
    let mut rng = thread_rng();
    let mut add_rand_piece = || {
        add_piece(
            &mut b,
            Piece::new(rng.r#gen(), [Queen, Rook, Knight][rng.gen_range(0..3)]),
        );
    };
    add_rand_piece();
    add_rand_piece();

    b
}

fn tb_result<const W: usize, const H: usize>(b: &TBBoard<W, H>, tb: &Tablebase<W, H>) -> i64 {
    // FIXME: this makes a bunch of unnecessary clones of boards, maybe result_for_real_board should work with all types of boards
    tb.result_for_real_board(Player::White, &board_piece_to_square(b))
        .2 as i64
}

fn tb_results_to_tensor_policy<const W: usize, const H: usize>(
    boards: &[TBBoard<W, H>],
    tb: &Tablebase<W, H>,
    device: &Device,
) -> Tensor<1, Int> {
    let ts: Vec<i64> = boards.iter().map(|b| tb_result(b, tb)).collect();
    let len = ts.len();
    Tensor::from_data(TensorData::new(ts, [len]), device)
}

fn tb_result2<const W: usize, const H: usize>(b: &TBBoard<W, H>, tb: &Tablebase<W, H>) -> f32 {
    // FIXME: this makes a bunch of unnecessary clones of boards, maybe result_for_real_board should work with all types of boards
    match tb
        .result_for_real_board(Player::White, &board_piece_to_square(b))
        .2
    {
        TBMoveType::Lose => -1.0,
        TBMoveType::Draw => 0.0,
        TBMoveType::Win => 1.0,
    }
}

fn tb_results_to_tensor_value<const W: usize, const H: usize>(
    boards: &[TBBoard<W, H>],
    tb: &Tablebase<W, H>,
    device: &Device,
) -> Tensor<1> {
    let ts: Vec<f32> = boards.iter().map(|b| tb_result2(b, tb)).collect();
    let len = ts.len();
    Tensor::from_data(TensorData::new(ts, [len]), device)
}

#[derive(Clone, Copy, Debug)]
pub struct PolicyEpochMetrics {
    pub train_loss: f32,
    pub eval_accuracy: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ValueEpochMetrics {
    pub train_loss: f32,
    pub eval_mse: f32,
}

fn train_policy_with_tablebase<const W: usize, const H: usize>(
    tb: &Tablebase<W, H>,
    num_epochs: usize,
    num_boards_per_epoch: usize,
    num_boards_to_evaluate: usize,
    nn_config: NNConfig,
    compute_device: ComputeDevice,
) -> Option<PolicyEpochMetrics> {
    let device = compute_device.to_burn_device();
    let train_device = device.clone().autodiff();
    info!("training tablebase policy NN on device {compute_device}");

    let mut model = PolicyNet::new(W, H, 3, nn_config, &train_device);
    let mut optim = AdamConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(&train_device);

    let (evaluate_xs, evaluate_targets) = {
        let mut evaluate_boards = Vec::with_capacity(num_boards_to_evaluate);
        for _ in 0..num_boards_to_evaluate {
            evaluate_boards.push(rand_board_for_tablebase());
        }
        (
            boards_to_tensor(evaluate_boards.iter().map(|b| (b, Player::White)), &device),
            tb_results_to_tensor_policy(&evaluate_boards, tb, &device),
        )
    };

    let mut last_metrics = None;
    for epoch in 0..num_epochs {
        let timer = Timer::new();
        // train
        let train_loss: f32 = {
            let mut boards = Vec::with_capacity(num_boards_per_epoch);
            for _ in 0..num_boards_per_epoch {
                boards.push(rand_board_for_tablebase());
            }
            let xs = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), &train_device);
            let targets = tb_results_to_tensor_policy(&boards, tb, &train_device);

            let loss = loss_fn.forward(model.forward(xs), targets);
            let train_loss: f32 = loss.clone().into_scalar();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(0.001, model, grads);
            train_loss
        };

        // evaluate
        {
            let logits = model.valid().forward(evaluate_xs.clone());
            let preds = logits.argmax(1).reshape([num_boards_to_evaluate]);
            let eval_accuracy: f32 = preds
                .equal(evaluate_targets.clone())
                .float()
                .mean()
                .into_scalar();
            let elapsed = timer.elapsed();
            info!("epoch {epoch}: accuracy {eval_accuracy:.3} ({elapsed:?})");
            last_metrics = Some(PolicyEpochMetrics {
                train_loss,
                eval_accuracy,
            });
        }
    }
    last_metrics
}

pub fn train_nn_tablebase_policy<const W: usize, const H: usize>(
    num_epochs: usize,
    num_boards_per_epoch: usize,
    num_boards_to_evaluate: usize,
    nn_config: NNConfig,
    compute_device: ComputeDevice,
) -> Option<PolicyEpochMetrics> {
    let tb = tablebase::<W, H>();
    train_policy_with_tablebase(
        &tb,
        num_epochs,
        num_boards_per_epoch,
        num_boards_to_evaluate,
        nn_config,
        compute_device,
    )
}

fn train_value_with_tablebase<const W: usize, const H: usize>(
    tb: &Tablebase<W, H>,
    num_epochs: usize,
    num_boards_per_epoch: usize,
    num_boards_to_evaluate: usize,
    nn_config: NNConfig,
    compute_device: ComputeDevice,
) -> Option<ValueEpochMetrics> {
    let device = compute_device.to_burn_device();
    let train_device = device.clone().autodiff();
    info!("training tablebase value NN on device {compute_device}");

    let mut model = ValueNet::new(W, H, nn_config, &train_device);
    let mut optim = AdamConfig::new().init();

    let (evaluate_xs, evaluate_targets) = {
        let mut evaluate_boards = Vec::with_capacity(num_boards_to_evaluate);
        for _ in 0..num_boards_to_evaluate {
            evaluate_boards.push(rand_board_for_tablebase());
        }
        (
            boards_to_tensor(evaluate_boards.iter().map(|b| (b, Player::White)), &device),
            tb_results_to_tensor_value(&evaluate_boards, tb, &device),
        )
    };

    let mut last_metrics = None;
    for epoch in 0..num_epochs {
        let timer = Timer::new();
        // train
        let train_loss: f32 = {
            let mut boards = Vec::with_capacity(num_boards_per_epoch);
            for _ in 0..num_boards_per_epoch {
                boards.push(rand_board_for_tablebase());
            }
            let xs = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), &train_device);
            let targets = tb_results_to_tensor_value(&boards, tb, &train_device);

            let loss = MseLoss::new().forward(model.forward(xs), targets, Reduction::Mean);
            let train_loss: f32 = loss.clone().into_scalar();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(0.001, model, grads);
            train_loss
        };

        // evaluate
        {
            let eval_mse: f32 = MseLoss::new()
                .forward(
                    model.valid().forward(evaluate_xs.clone()),
                    evaluate_targets.clone(),
                    Reduction::Mean,
                )
                .into_scalar();
            let elapsed = timer.elapsed();
            info!("epoch {epoch:3}: error {eval_mse:.3} ({elapsed:?})");
            last_metrics = Some(ValueEpochMetrics {
                train_loss,
                eval_mse,
            });
        }
    }
    last_metrics
}

pub fn train_nn_tablebase_value<const W: usize, const H: usize>(
    num_epochs: usize,
    num_boards_per_epoch: usize,
    num_boards_to_evaluate: usize,
    nn_config: NNConfig,
    compute_device: ComputeDevice,
) -> Option<ValueEpochMetrics> {
    let tb = tablebase::<W, H>();
    train_value_with_tablebase(
        &tb,
        num_epochs,
        num_boards_per_epoch,
        num_boards_to_evaluate,
        nn_config,
        compute_device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_train_nn_tablebase_policy_and_value() {
        let tb = tablebase::<4, 4>();

        let policy =
            train_policy_with_tablebase(&tb, 2, 3, 2, NNConfig::default(), ComputeDevice::Cpu)
                .expect("expected policy metrics");
        assert!(policy.train_loss.is_finite() && policy.train_loss >= 0.0);
        assert!((0.0..=1.0).contains(&policy.eval_accuracy));

        let value =
            train_value_with_tablebase(&tb, 2, 3, 2, NNConfig::default(), ComputeDevice::Cpu)
                .expect("expected value metrics");
        assert!(value.train_loss.is_finite() && value.train_loss >= 0.0);
        assert!(value.eval_mse.is_finite() && value.eval_mse >= 0.0);
    }
}
