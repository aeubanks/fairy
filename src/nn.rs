use crate::board::Board;
use crate::piece::Type;
use crate::player::Player;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation;
use burn::tensor::{Device, Tensor, TensorData};

const NUM_PLAYERS: usize = 2;
const NUM_PIECE_TYPES: usize = 5;
const NUM_PLANES: usize = NUM_PLAYERS * NUM_PIECE_TYPES;

const BODY_NUM_FILTERS: usize = 32;
const BODY_NUM_RES_BLOCKS: usize = 3;

const VALUE_HEAD_NUM_FILTERS: usize = 4;
const VALUE_HEAD_HIDDEN_LAYER_SIZE: usize = 64;

const POLICY_HEAD_NUM_FILTERS: usize = 8;

fn piece_type_to_index(ty: Type) -> usize {
    use Type::*;
    match ty {
        King => 0,
        Queen => 1,
        Rook => 2,
        Knight => 3,
        Pawn => 4,
        Amazon | Empress | Cardinal | Nightrider | Bishop | Bojack | Ferz | Wazir | Dabbaba
        | Alfil => unreachable!("unsupported piece type for NN encoding: {ty:?}"),
    }
}

fn encode_board_into<T: Board>(original_board: &T, player: Player, buf: &mut [f32]) {
    let width = original_board.width() as usize;
    let height = original_board.height() as usize;
    let plane_size = height * width;
    debug_assert_eq!(buf.len(), NUM_PLANES * plane_size);

    let board = original_board.make_player_white(player);
    board.foreach_piece(|p, c| {
        let plane = p.player() as usize * NUM_PIECE_TYPES + piece_type_to_index(p.ty());
        let idx = plane * plane_size + c.y as usize * width + c.x as usize;
        buf[idx] = 1.0;
    });
}

#[cfg(test)]
fn board_to_tensor<T: Board>(original_board: &T, player: Player, device: &Device) -> Tensor<3> {
    let height = original_board.height() as usize;
    let width = original_board.width() as usize;
    let mut data = vec![0.0; NUM_PLANES * height * width];
    encode_board_into(original_board, player, &mut data);
    Tensor::from_data(TensorData::new(data, [NUM_PLANES, height, width]), device)
}

pub(crate) fn boards_to_tensor<'a, T: Board + 'a>(
    boards: impl IntoIterator<Item = (&'a T, Player)>,
    device: &Device,
) -> Tensor<4> {
    let mut iter = boards.into_iter();
    let (lower, _) = iter.size_hint();
    let (first_board, first_player) = iter
        .next()
        .expect("boards_to_tensor requires at least one board");
    let height = first_board.height() as usize;
    let width = first_board.width() as usize;
    let board_len = NUM_PLANES * height * width;

    let mut data = Vec::with_capacity(lower.max(1) * board_len);
    data.resize(board_len, 0.0);
    encode_board_into(first_board, first_player, &mut data);
    let mut count = 1;

    for (board, player) in iter {
        assert_eq!(
            (board.height() as usize, board.width() as usize),
            (height, width)
        );
        let start = data.len();
        data.resize(start + board_len, 0.0);
        encode_board_into(board, player, &mut data[start..]);
        count += 1;
    }

    Tensor::from_data(
        TensorData::new(data, [count, NUM_PLANES, height, width]),
        device,
    )
}

#[derive(Module, Debug)]
struct ConvBn {
    conv: Conv2d,
    batch_norm: BatchNorm,
}

impl ConvBn {
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        padding: PaddingConfig2d,
        device: &Device,
    ) -> Self {
        let conv = Conv2dConfig::new([in_channels, out_channels], kernel_size)
            .with_padding(padding)
            .with_bias(false)
            .init(device);
        let batch_norm = BatchNormConfig::new(out_channels).init(device);
        Self { conv, batch_norm }
    }

    fn forward(&self, xs: Tensor<4>) -> Tensor<4> {
        self.batch_norm.forward(self.conv.forward(xs))
    }
}

#[derive(Module, Debug)]
struct ResBlock {
    conv1: ConvBn,
    conv2: ConvBn,
}

impl ResBlock {
    fn new(channels: usize, device: &Device) -> Self {
        let conv1 = ConvBn::new(
            channels,
            channels,
            [3, 3],
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            device,
        );
        let conv2 = ConvBn::new(
            channels,
            channels,
            [3, 3],
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            device,
        );
        Self { conv1, conv2 }
    }

    fn forward(&self, xs: Tensor<4>) -> Tensor<4> {
        let x = activation::relu(self.conv1.forward(xs.clone()));
        let x = self.conv2.forward(x);
        activation::relu(x + xs)
    }
}

#[derive(Module, Debug)]
pub(crate) struct NNBody {
    input_block: ConvBn,
    res_blocks: Vec<ResBlock>,
}

impl NNBody {
    pub(crate) fn new(device: &Device) -> Self {
        let input_block = ConvBn::new(
            NUM_PLANES,
            BODY_NUM_FILTERS,
            [3, 3],
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            device,
        );
        let res_blocks = (0..BODY_NUM_RES_BLOCKS)
            .map(|_| ResBlock::new(BODY_NUM_FILTERS, device))
            .collect();
        Self {
            input_block,
            res_blocks,
        }
    }

    pub(crate) fn forward(&self, xs: Tensor<4>) -> Tensor<4> {
        let mut x = activation::relu(self.input_block.forward(xs));
        for block in &self.res_blocks {
            x = block.forward(x);
        }
        x
    }
}

#[derive(Module, Debug)]
pub(crate) struct NNValueHead {
    conv_block: ConvBn,
    lin1: Linear,
    lin2: Linear,
}

impl NNValueHead {
    pub(crate) fn new(input_width: usize, input_height: usize, device: &Device) -> Self {
        let conv_block = ConvBn::new(
            BODY_NUM_FILTERS,
            VALUE_HEAD_NUM_FILTERS,
            [1, 1],
            PaddingConfig2d::Valid,
            device,
        );
        let lin1 = LinearConfig::new(
            VALUE_HEAD_NUM_FILTERS * input_width * input_height,
            VALUE_HEAD_HIDDEN_LAYER_SIZE,
        )
        .init(device);
        let lin2 = LinearConfig::new(VALUE_HEAD_HIDDEN_LAYER_SIZE, 1).init(device);
        Self {
            conv_block,
            lin1,
            lin2,
        }
    }

    pub(crate) fn forward(&self, xs: Tensor<4>) -> Tensor<1> {
        let batch_size = xs.dims()[0];
        let x = activation::relu(self.conv_block.forward(xs));
        let x = x.flatten::<2>(1, 3);
        let x = activation::relu(self.lin1.forward(x));
        let x = activation::tanh(self.lin2.forward(x));
        x.reshape([batch_size])
    }
}

#[derive(Module, Debug)]
pub(crate) struct NNPolicyHead {
    conv_block: ConvBn,
    lin: Linear,
}

impl NNPolicyHead {
    pub(crate) fn new(
        input_width: usize,
        input_height: usize,
        num_outputs: usize,
        device: &Device,
    ) -> Self {
        let conv_block = ConvBn::new(
            BODY_NUM_FILTERS,
            POLICY_HEAD_NUM_FILTERS,
            [1, 1],
            PaddingConfig2d::Valid,
            device,
        );
        let lin = LinearConfig::new(
            POLICY_HEAD_NUM_FILTERS * input_width * input_height,
            num_outputs,
        )
        .init(device);
        Self { conv_block, lin }
    }

    pub(crate) fn forward(&self, xs: Tensor<4>) -> Tensor<2> {
        let x = activation::relu(self.conv_block.forward(xs));
        let x = x.flatten::<2>(1, 3);
        self.lin.forward(x)
    }
}

#[derive(Module, Debug)]
pub(crate) struct PolicyValueNet {
    body: NNBody,
    policy_head: NNPolicyHead,
    value_head: NNValueHead,
}

impl PolicyValueNet {
    pub(crate) fn new(
        input_width: usize,
        input_height: usize,
        num_policy_outputs: usize,
        device: &Device,
    ) -> Self {
        Self {
            body: NNBody::new(device),
            policy_head: NNPolicyHead::new(input_width, input_height, num_policy_outputs, device),
            value_head: NNValueHead::new(input_width, input_height, device),
        }
    }

    pub(crate) fn forward(&self, xs: Tensor<4>) -> (Tensor<2>, Tensor<1>) {
        let bt = self.body.forward(xs);
        let ps = self.policy_head.forward(bt.clone());
        let vs = self.value_head.forward(bt);
        (ps, vs)
    }
}

#[cfg(test)]
mod tests {
    use crate::board::presets;
    use crate::board::BoardSquare;
    use crate::coord::Coord;
    use crate::piece::Piece;
    use burn::module::Param;

    use super::*;

    fn board_tensor_val(t: &Tensor<3>, player: Player, ty: Type, x: usize, y: usize) -> f32 {
        let plane = match player {
            Player::White => 0,
            Player::Black => NUM_PIECE_TYPES,
        } + piece_type_to_index(ty);
        let [_, height, width] = t.dims();
        let data = t.to_data().try_to_vec::<f32>().unwrap();
        data[plane * height * width + y * width + x]
    }

    #[test]
    fn test_board_to_tensor() {
        let dev = Device::flex();
        let board = presets::los_alamos();
        let t = board_to_tensor(&board, Player::White, &dev);
        assert_eq!(t.dims(), [10, 6, 6]);
        assert_eq!(board_tensor_val(&t, Player::White, Type::King, 3, 0), 1.0);
        assert_eq!(board_tensor_val(&t, Player::White, Type::Queen, 2, 0), 1.0);
        assert_eq!(board_tensor_val(&t, Player::Black, Type::King, 3, 0), 0.0);
        assert_eq!(board_tensor_val(&t, Player::White, Type::King, 2, 0), 0.0);
        assert_eq!(board_tensor_val(&t, Player::White, Type::Queen, 3, 0), 0.0);
        assert_eq!(board_tensor_val(&t, Player::Black, Type::King, 3, 5), 1.0);
    }

    #[test]
    fn test_board_to_tensor_size() {
        let dev = Device::flex();
        let board = BoardSquare::<6, 7>::default();
        let t = board_to_tensor(&board, Player::White, &dev);
        assert_eq!(t.dims(), [10, 7, 6]);
    }

    #[test]
    fn test_board_to_tensor_black() {
        let dev = Device::flex();
        let board = BoardSquare::<6, 6>::with_pieces(&[(
            Coord::new(1, 2),
            Piece::new(Player::Black, Type::King),
        )]);
        let t = board_to_tensor(&board, Player::Black, &dev);
        assert_eq!(t.dims(), [10, 6, 6]);
        assert_eq!(board_tensor_val(&t, Player::White, Type::King, 1, 3), 1.0);
        assert_eq!(board_tensor_val(&t, Player::White, Type::King, 1, 2), 0.0);
        assert_eq!(board_tensor_val(&t, Player::Black, Type::King, 1, 2), 0.0);
        assert_eq!(board_tensor_val(&t, Player::Black, Type::King, 1, 3), 0.0);
    }

    #[test]
    fn test_boards_to_tensor() {
        let dev = Device::flex();
        let boards = [
            presets::los_alamos(),
            BoardSquare::<6, 6>::default(),
            presets::los_alamos(),
        ];

        let t = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), &dev);
        assert_eq!(t.dims(), [3, 10, 6, 6]);
        let board_i = |i| t.clone().slice_dim(0, i..i + 1).reshape([NUM_PLANES, 6, 6]);
        assert_eq!(
            board_tensor_val(&board_i(0), Player::White, Type::King, 3, 0),
            1.0
        );
        assert_eq!(
            board_tensor_val(&board_i(1), Player::White, Type::King, 3, 0),
            0.0
        );
        assert_eq!(
            board_tensor_val(&board_i(2), Player::White, Type::King, 3, 0),
            1.0
        );
    }

    #[test]
    fn test_policy_head() {
        let dev = Device::flex();
        let boards = [presets::los_alamos(), Default::default()];
        let xs = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), &dev);
        let body = NNBody::new(&dev);
        let policy_head = NNPolicyHead::new(
            boards[0].width() as usize,
            boards[0].height() as usize,
            8,
            &dev,
        );
        let t = policy_head.forward(body.forward(xs));
        assert_eq!(t.dims(), [2, 8]);
    }

    #[test]
    fn test_value_head() {
        let dev = Device::flex();
        let boards = [presets::los_alamos(), Default::default()];
        let xs = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), &dev);
        let body = NNBody::new(&dev);
        let value_head = NNValueHead::new(
            boards[0].width() as usize,
            boards[0].height() as usize,
            &dev,
        );
        let t = value_head.forward(body.forward(xs));
        assert_eq!(t.dims(), [2]);
    }

    #[test]
    fn test_res_block_inhibition_and_post_add_relu() {
        let dev = Device::flex();
        let mut block = ResBlock::new(1, &dev);

        let center_kernel = |w: f32| {
            let mut k = [0.0f32; 9];
            k[4] = w;
            Param::from_tensor(Tensor::from_data(
                TensorData::new(k.to_vec(), [1, 1, 3, 3]),
                &dev,
            ))
        };
        block.conv1.conv.weight = center_kernel(1.0);
        block.conv2.conv.weight = center_kernel(-0.5);
        block.conv2.batch_norm.beta =
            Param::from_tensor(Tensor::from_data(TensorData::new(vec![-0.5f32], [1]), &dev));

        let xs = Tensor::from_data(TensorData::new(vec![2.0f32, 0.5], [1, 1, 1, 2]), &dev);
        let out = block.forward(xs).to_data().try_to_vec::<f32>().unwrap();

        assert_eq!(out.len(), 2);
        // 2.0 + (-1.5) = 0.5: inhibited below input while remaining positive.
        assert!(out[0] > 0.0 && out[0] < 2.0);
        assert!((out[0] - 0.5).abs() < 1e-3);
        // 0.5 + (-0.75) = -0.25 -> clamped to 0.0 by post-add ReLU.
        assert_eq!(out[1], 0.0);
    }
}
