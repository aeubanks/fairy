use crate::board::Board;
use crate::piece::Type;
use crate::player::Player;
use burn::module::{Module, ModuleMapper, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation;
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorCreationOptions, TensorData};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ComputeDevice {
    #[default]
    Cpu,
    Cuda(usize),
}

impl ComputeDevice {
    pub(crate) fn to_burn_device(self) -> Device {
        match self {
            Self::Cpu => Device::flex(),
            Self::Cuda(idx) => Device::cuda(idx),
        }
    }

    pub(crate) fn inference_dtype(self, device: &Device) -> FloatDType {
        match self {
            Self::Cpu => FloatDType::F32,
            Self::Cuda(_) if device.supports_dtype(FloatDType::BF16) => FloatDType::BF16,
            Self::Cuda(_) => FloatDType::F32,
        }
    }
}

impl fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(idx) => write!(f, "cuda:{idx}"),
        }
    }
}

impl FromStr for ComputeDevice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "cpu" | "flex" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            _ => {
                if let Some(rest) = s.strip_prefix("cuda:") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        let idx = rest
                            .parse::<usize>()
                            .map_err(|err| format!("invalid CUDA device index in {s:?}: {err}"))?;
                        return Ok(Self::Cuda(idx));
                    }
                }
                Err(format!(
                    "invalid compute device {s:?}: expected \"cpu\", \"flex\", \"cuda\", or \"cuda:<N>\""
                ))
            }
        }
    }
}

const NUM_PLAYERS: usize = 2;
const NUM_PIECE_TYPES: usize = 5;
const NUM_PLANES: usize = NUM_PLAYERS * NUM_PIECE_TYPES;

const META_BODY_NUM_FILTERS: &str = "fairy.body_num_filters";
const META_BODY_NUM_RES_BLOCKS: &str = "fairy.body_num_res_blocks";
const META_VALUE_HEAD_NUM_FILTERS: &str = "fairy.value_head_num_filters";
const META_VALUE_HEAD_HIDDEN_LAYER_SIZE: &str = "fairy.value_head_hidden_layer_size";
const META_POLICY_HEAD_NUM_FILTERS: &str = "fairy.policy_head_num_filters";

const ALL_META_KEYS: [&str; 5] = [
    META_BODY_NUM_FILTERS,
    META_BODY_NUM_RES_BLOCKS,
    META_VALUE_HEAD_NUM_FILTERS,
    META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
    META_POLICY_HEAD_NUM_FILTERS,
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NNConfig {
    pub body_num_filters: NonZeroUsize,
    pub body_num_res_blocks: usize,
    pub value_head_num_filters: NonZeroUsize,
    pub value_head_hidden_layer_size: NonZeroUsize,
    pub policy_head_num_filters: NonZeroUsize,
}

impl NNConfig {
    pub const DEFAULT: Self = Self {
        body_num_filters: NonZeroUsize::new(32).unwrap(),
        body_num_res_blocks: 3,
        value_head_num_filters: NonZeroUsize::new(4).unwrap(),
        value_head_hidden_layer_size: NonZeroUsize::new(64).unwrap(),
        policy_head_num_filters: NonZeroUsize::new(8).unwrap(),
    };

    pub(crate) fn to_metadata(self) -> [(&'static str, String); 5] {
        [
            (META_BODY_NUM_FILTERS, self.body_num_filters.to_string()),
            (
                META_BODY_NUM_RES_BLOCKS,
                self.body_num_res_blocks.to_string(),
            ),
            (
                META_VALUE_HEAD_NUM_FILTERS,
                self.value_head_num_filters.to_string(),
            ),
            (
                META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
                self.value_head_hidden_layer_size.to_string(),
            ),
            (
                META_POLICY_HEAD_NUM_FILTERS,
                self.policy_head_num_filters.to_string(),
            ),
        ]
    }

    pub(crate) fn from_metadata(metadata: &BTreeMap<String, String>) -> Result<Self, String> {
        let missing: Vec<&str> = ALL_META_KEYS
            .into_iter()
            .filter(|k| !metadata.contains_key(*k))
            .collect();
        if missing.len() == ALL_META_KEYS.len() {
            return Ok(Self::DEFAULT);
        }
        if !missing.is_empty() {
            return Err(format!(
                "incomplete NN architecture metadata; missing key(s): {}",
                missing.join(", ")
            ));
        }

        let parse_nz = |key: &str| -> Result<NonZeroUsize, String> {
            let raw = &metadata[key];
            raw.parse::<NonZeroUsize>()
                .map_err(|e| format!("invalid metadata value for {key}={raw:?}: {e}"))
        };
        let parse_usize = |key: &str| -> Result<usize, String> {
            let raw = &metadata[key];
            raw.parse::<usize>()
                .map_err(|e| format!("invalid metadata value for {key}={raw:?}: {e}"))
        };

        Ok(Self {
            body_num_filters: parse_nz(META_BODY_NUM_FILTERS)?,
            body_num_res_blocks: parse_usize(META_BODY_NUM_RES_BLOCKS)?,
            value_head_num_filters: parse_nz(META_VALUE_HEAD_NUM_FILTERS)?,
            value_head_hidden_layer_size: parse_nz(META_VALUE_HEAD_HIDDEN_LAYER_SIZE)?,
            policy_head_num_filters: parse_nz(META_POLICY_HEAD_NUM_FILTERS)?,
        })
    }
}

impl Default for NNConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NNConfigOverrides {
    pub body_num_filters: Option<NonZeroUsize>,
    pub body_num_res_blocks: Option<usize>,
    pub value_head_num_filters: Option<NonZeroUsize>,
    pub value_head_hidden_layer_size: Option<NonZeroUsize>,
    pub policy_head_num_filters: Option<NonZeroUsize>,
}

impl NNConfigOverrides {
    pub fn resolve_default(self) -> NNConfig {
        let d = NNConfig::DEFAULT;
        NNConfig {
            body_num_filters: self.body_num_filters.unwrap_or(d.body_num_filters),
            body_num_res_blocks: self.body_num_res_blocks.unwrap_or(d.body_num_res_blocks),
            value_head_num_filters: self
                .value_head_num_filters
                .unwrap_or(d.value_head_num_filters),
            value_head_hidden_layer_size: self
                .value_head_hidden_layer_size
                .unwrap_or(d.value_head_hidden_layer_size),
            policy_head_num_filters: self
                .policy_head_num_filters
                .unwrap_or(d.policy_head_num_filters),
        }
    }

    pub fn validate_matches(self, expected: NNConfig) -> Result<(), String> {
        let mut mismatches = Vec::new();
        let mut check = |name: &str, cli: Option<usize>, ckpt: usize| {
            if let Some(v) = cli {
                if v != ckpt {
                    mismatches.push(format!("{name}: CLI={v}, checkpoint={ckpt}"));
                }
            }
        };
        check(
            "body_num_filters",
            self.body_num_filters.map(NonZeroUsize::get),
            expected.body_num_filters.get(),
        );
        check(
            "body_num_res_blocks",
            self.body_num_res_blocks,
            expected.body_num_res_blocks,
        );
        check(
            "value_head_num_filters",
            self.value_head_num_filters.map(NonZeroUsize::get),
            expected.value_head_num_filters.get(),
        );
        check(
            "value_head_hidden_layer_size",
            self.value_head_hidden_layer_size.map(NonZeroUsize::get),
            expected.value_head_hidden_layer_size.get(),
        );
        check(
            "policy_head_num_filters",
            self.policy_head_num_filters.map(NonZeroUsize::get),
            expected.policy_head_num_filters.get(),
        );
        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "NN architecture CLI flags do not match checkpoint: {}",
                mismatches.join(", ")
            ))
        }
    }
}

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

pub(crate) struct EncodedBoard {
    data: Box<[f32]>,
    height: usize,
    width: usize,
}

impl EncodedBoard {
    pub(crate) fn encode<T: Board>(board: &T, player: Player) -> Self {
        let height = board.height() as usize;
        let width = board.width() as usize;
        let mut data = vec![0.0; NUM_PLANES * height * width];
        encode_board_into(board, player, &mut data);
        Self {
            data: data.into_boxed_slice(),
            height,
            width,
        }
    }
}

pub(crate) fn encoded_boards_to_tensor(
    boards: &[EncodedBoard],
    padded_batch_size: usize,
    options: impl Into<TensorCreationOptions>,
) -> Tensor<4> {
    let first = boards
        .first()
        .expect("encoded_boards_to_tensor requires at least one board");
    assert!(
        padded_batch_size >= boards.len(),
        "padded_batch_size ({padded_batch_size}) must be >= boards.len() ({})",
        boards.len()
    );
    let height = first.height;
    let width = first.width;
    let board_len = NUM_PLANES * height * width;

    let mut data = Vec::with_capacity(padded_batch_size * board_len);
    for board in boards {
        assert_eq!((board.height, board.width), (height, width));
        debug_assert_eq!(board.data.len(), board_len);
        data.extend_from_slice(&board.data);
    }
    data.resize(padded_batch_size * board_len, 0.0);

    Tensor::from_data(
        TensorData::new(data, [padded_batch_size, NUM_PLANES, height, width]),
        options,
    )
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
    options: impl Into<TensorCreationOptions>,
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
        options,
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
    pub(crate) fn new(config: NNConfig, device: &Device) -> Self {
        let body_num_filters = config.body_num_filters.get();
        let input_block = ConvBn::new(
            NUM_PLANES,
            body_num_filters,
            [3, 3],
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            device,
        );
        let res_blocks = (0..config.body_num_res_blocks)
            .map(|_| ResBlock::new(body_num_filters, device))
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
    pub(crate) fn new(
        input_width: usize,
        input_height: usize,
        config: NNConfig,
        device: &Device,
    ) -> Self {
        let value_head_num_filters = config.value_head_num_filters.get();
        let value_head_hidden_layer_size = config.value_head_hidden_layer_size.get();
        let conv_block = ConvBn::new(
            config.body_num_filters.get(),
            value_head_num_filters,
            [1, 1],
            PaddingConfig2d::Valid,
            device,
        );
        let lin1 = LinearConfig::new(
            value_head_num_filters * input_width * input_height,
            value_head_hidden_layer_size,
        )
        .init(device);
        let lin2 = LinearConfig::new(value_head_hidden_layer_size, 1).init(device);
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
        config: NNConfig,
        device: &Device,
    ) -> Self {
        let policy_head_num_filters = config.policy_head_num_filters.get();
        let conv_block = ConvBn::new(
            config.body_num_filters.get(),
            policy_head_num_filters,
            [1, 1],
            PaddingConfig2d::Valid,
            device,
        );
        let lin = LinearConfig::new(
            policy_head_num_filters * input_width * input_height,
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

struct CastFloat(FloatDType);

impl ModuleMapper for CastFloat {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| t.cast(self.0))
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
        config: NNConfig,
        device: &Device,
    ) -> Self {
        Self {
            body: NNBody::new(config, device),
            policy_head: NNPolicyHead::new(
                input_width,
                input_height,
                num_policy_outputs,
                config,
                device,
            ),
            value_head: NNValueHead::new(input_width, input_height, config, device),
        }
    }

    pub(crate) fn config(&self) -> NNConfig {
        NNConfig {
            body_num_filters: NonZeroUsize::new(self.body.input_block.conv.weight.dims()[0])
                .expect("body_num_filters must be non-zero"),
            body_num_res_blocks: self.body.res_blocks.len(),
            value_head_num_filters: NonZeroUsize::new(
                self.value_head.conv_block.conv.weight.dims()[0],
            )
            .expect("value_head_num_filters must be non-zero"),
            value_head_hidden_layer_size: NonZeroUsize::new(self.value_head.lin1.weight.dims()[1])
                .expect("value_head_hidden_layer_size must be non-zero"),
            policy_head_num_filters: NonZeroUsize::new(
                self.policy_head.conv_block.conv.weight.dims()[0],
            )
            .expect("policy_head_num_filters must be non-zero"),
        }
    }

    pub(crate) fn dtype(&self) -> DType {
        self.body.input_block.conv.weight.dtype()
    }

    pub(crate) fn to_inference(&self, dtype: FloatDType) -> Self {
        let valid = self.valid();
        if DType::from(dtype) == valid.dtype() {
            valid
        } else {
            valid.map(&mut CastFloat(dtype))
        }
    }

    pub(crate) fn forward(&self, xs: Tensor<4>) -> (Tensor<2>, Tensor<1>) {
        let bt = self.body.forward(xs);
        let ps = self.policy_head.forward(bt.clone());
        let vs = self.value_head.forward(bt);
        (ps, vs)
    }

    pub(crate) fn forward_combined(&self, xs: Tensor<4>) -> Tensor<2> {
        assert_eq!(xs.dtype(), self.dtype());
        let batch_size = xs.dims()[0];
        let (ps, vs) = self.forward(xs);
        let [v_batch] = vs.dims();
        let [p_batch, _num_moves] = ps.dims();
        assert_eq!(v_batch, batch_size);
        assert_eq!(p_batch, batch_size);
        Tensor::cat(vec![vs.reshape([batch_size, 1]), ps], 1)
    }

    pub(crate) fn forward_flat(&self, xs: Tensor<4>) -> (Vec<f32>, usize) {
        let combined = self.forward_combined(xs);
        let [batch_size, row_len] = combined.dims();
        let data = combined.try_into_vec_as::<f32>().unwrap();
        assert_eq!(data.len(), batch_size * row_len);
        (data, row_len)
    }
}

#[cfg(test)]
mod tests {
    use crate::board::BoardSquare;
    use crate::board::presets;
    use crate::coord::Coord;
    use crate::piece::Piece;
    use burn::module::ModuleVisitor;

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
    fn test_encoded_boards_to_tensor_matches_boards_to_tensor() {
        let dev = Device::flex();
        let los_alamos = presets::los_alamos();
        let custom = BoardSquare::<6, 6>::with_pieces(&[
            (Coord::new(1, 2), Piece::new(Player::Black, Type::King)),
            (Coord::new(4, 3), Piece::new(Player::White, Type::Knight)),
        ]);
        let empty = BoardSquare::<6, 6>::default();
        let items = [
            (&los_alamos, Player::White),
            (&los_alamos, Player::Black),
            (&custom, Player::Black),
            (&empty, Player::White),
        ];

        for batch in [&items[..1], &items[..]] {
            let expected = boards_to_tensor(batch.iter().copied(), &dev);
            let encoded: Vec<EncodedBoard> = batch
                .iter()
                .map(|&(board, player)| EncodedBoard::encode(board, player))
                .collect();
            let actual = encoded_boards_to_tensor(&encoded, encoded.len(), &dev);
            assert_eq!(actual.dims(), expected.dims());
            assert_eq!(
                actual.into_data().try_to_vec::<f32>().unwrap(),
                expected.into_data().try_to_vec::<f32>().unwrap()
            );
        }

        // Verify zero-padding preserves real rows and zeroes the padded tail.
        let encoded_3: Vec<EncodedBoard> = items[..3]
            .iter()
            .map(|&(board, player)| EncodedBoard::encode(board, player))
            .collect();
        let expected_3 = boards_to_tensor(items[..3].iter().copied(), &dev)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let padded = encoded_boards_to_tensor(&encoded_3, 8, &dev);
        assert_eq!(padded.dims(), [8, NUM_PLANES, 6, 6]);
        let padded_data = padded.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(&padded_data[..expected_3.len()], expected_3.as_slice());
        assert!(padded_data[expected_3.len()..].iter().all(|&v| v == 0.0));

        // Verify non-square dimensions preserve [batch, planes, height, width] layout.
        let rect = BoardSquare::<6, 7>::with_pieces(&[
            (Coord::new(5, 6), Piece::new(Player::Black, Type::Rook)),
            (Coord::new(0, 1), Piece::new(Player::White, Type::Queen)),
        ]);
        let rect_items = [(&rect, Player::White), (&rect, Player::Black)];
        let expected_rect = boards_to_tensor(rect_items.iter().copied(), &dev);
        let encoded_rect: Vec<EncodedBoard> = rect_items
            .iter()
            .map(|&(board, player)| EncodedBoard::encode(board, player))
            .collect();
        let actual_rect = encoded_boards_to_tensor(&encoded_rect, encoded_rect.len(), &dev);
        assert_eq!(actual_rect.dims(), [2, NUM_PLANES, 7, 6]);
        assert_eq!(
            actual_rect.into_data().try_to_vec::<f32>().unwrap(),
            expected_rect.into_data().try_to_vec::<f32>().unwrap()
        );
    }

    #[test]
    fn test_policy_head() {
        let dev = Device::flex();
        let boards = [presets::los_alamos(), Default::default()];
        let xs = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), &dev);
        let config = NNConfig::default();
        let body = NNBody::new(config, &dev);
        let policy_head = NNPolicyHead::new(
            boards[0].width() as usize,
            boards[0].height() as usize,
            8,
            config,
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
        let config = NNConfig::default();
        let body = NNBody::new(config, &dev);
        let value_head = NNValueHead::new(
            boards[0].width() as usize,
            boards[0].height() as usize,
            config,
            &dev,
        );
        let t = value_head.forward(body.forward(xs));
        assert_eq!(t.dims(), [2]);
    }

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    #[test]
    fn test_nn_config_metadata_codec() {
        // Empty or Burn-only metadata falls back to default (3x32).
        assert_eq!(
            NNConfig::from_metadata(&BTreeMap::new()),
            Ok(NNConfig::DEFAULT)
        );
        let burn_only = BTreeMap::from([
            ("format".to_string(), "burnpack".to_string()),
            ("producer".to_string(), "burn".to_string()),
            ("version".to_string(), "0.22.1".to_string()),
        ]);
        assert_eq!(NNConfig::from_metadata(&burn_only), Ok(NNConfig::DEFAULT));

        // Round-trip for custom configs including 0 res blocks.
        for config in [
            NNConfig::DEFAULT,
            NNConfig {
                body_num_filters: nz(16),
                body_num_res_blocks: 0,
                value_head_num_filters: nz(2),
                value_head_hidden_layer_size: nz(19),
                policy_head_num_filters: nz(5),
            },
            NNConfig {
                body_num_filters: nz(64),
                body_num_res_blocks: 7,
                value_head_num_filters: nz(6),
                value_head_hidden_layer_size: nz(96),
                policy_head_num_filters: nz(12),
            },
        ] {
            let mut map = burn_only.clone();
            for (k, v) in config.to_metadata() {
                map.insert(k.to_string(), v);
            }
            assert_eq!(NNConfig::from_metadata(&map), Ok(config));
        }

        // Partial metadata is rejected and lists missing keys.
        let full_map: BTreeMap<String, String> = NNConfig::DEFAULT
            .to_metadata()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        for missing_key in ALL_META_KEYS {
            let mut partial = full_map.clone();
            partial.remove(missing_key);
            let err = NNConfig::from_metadata(&partial).unwrap_err();
            assert!(
                err.contains(missing_key),
                "expected missing key {missing_key} in error: {err}"
            );
        }

        // Zero for positive dims, negative values, and non-integers are rejected.
        for positive_key in [
            META_BODY_NUM_FILTERS,
            META_VALUE_HEAD_NUM_FILTERS,
            META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
            META_POLICY_HEAD_NUM_FILTERS,
        ] {
            for bad in ["0", "-1", "abc"] {
                let mut invalid = full_map.clone();
                invalid.insert(positive_key.to_string(), bad.to_string());
                let err = NNConfig::from_metadata(&invalid).unwrap_err();
                assert!(
                    err.contains(positive_key) && err.contains(bad),
                    "expected key {positive_key} and value {bad} in error: {err}"
                );
            }
        }
        for bad in ["-1", "three"] {
            let mut invalid = full_map.clone();
            invalid.insert(META_BODY_NUM_RES_BLOCKS.to_string(), bad.to_string());
            let err = NNConfig::from_metadata(&invalid).unwrap_err();
            assert!(
                err.contains(META_BODY_NUM_RES_BLOCKS) && err.contains(bad),
                "expected key {META_BODY_NUM_RES_BLOCKS} and value {bad} in error: {err}"
            );
        }
    }

    #[test]
    fn test_nn_config_overrides() {
        assert_eq!(
            NNConfigOverrides::default().resolve_default(),
            NNConfig::DEFAULT
        );

        let partial = NNConfigOverrides {
            body_num_filters: Some(nz(48)),
            body_num_res_blocks: Some(0),
            ..NNConfigOverrides::default()
        };
        let expected_partial = NNConfig {
            body_num_filters: nz(48),
            body_num_res_blocks: 0,
            ..NNConfig::DEFAULT
        };
        assert_eq!(partial.resolve_default(), expected_partial);

        let full = NNConfigOverrides {
            body_num_filters: Some(nz(12)),
            body_num_res_blocks: Some(5),
            value_head_num_filters: Some(nz(3)),
            value_head_hidden_layer_size: Some(nz(20)),
            policy_head_num_filters: Some(nz(6)),
        };
        let expected_full = NNConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 5,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(20),
            policy_head_num_filters: nz(6),
        };
        assert_eq!(full.resolve_default(), expected_full);

        // validate_matches passes when empty or matching.
        assert_eq!(
            NNConfigOverrides::default().validate_matches(expected_full),
            Ok(())
        );
        assert_eq!(full.validate_matches(expected_full), Ok(()));
        assert_eq!(partial.validate_matches(expected_partial), Ok(()));

        // validate_matches reports every mismatch with CLI and checkpoint values.
        let err = full.validate_matches(NNConfig::DEFAULT).unwrap_err();
        for expected_part in [
            "body_num_filters: CLI=12, checkpoint=32",
            "body_num_res_blocks: CLI=5, checkpoint=3",
            "value_head_num_filters: CLI=3, checkpoint=4",
            "value_head_hidden_layer_size: CLI=20, checkpoint=64",
            "policy_head_num_filters: CLI=6, checkpoint=8",
        ] {
            assert!(
                err.contains(expected_part),
                "expected {expected_part:?} in error: {err}"
            );
        }
    }

    #[test]
    fn test_policy_value_net_custom_configs() {
        let dev = Device::flex();
        let boards = [presets::los_alamos(), Default::default()];
        let xs = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), &dev);
        let (w, h) = (boards[0].width() as usize, boards[0].height() as usize);

        // Choose distinct dims with value_head_hidden_layer_size != value_head_num_filters * w * h
        // (here 2 * 36 = 72 != 19 and 3 * 36 = 108 != 23) to verify Linear weight dim extraction.
        let configs = [
            NNConfig {
                body_num_filters: nz(11),
                body_num_res_blocks: 0,
                value_head_num_filters: nz(2),
                value_head_hidden_layer_size: nz(19),
                policy_head_num_filters: nz(5),
            },
            NNConfig {
                body_num_filters: nz(13),
                body_num_res_blocks: 2,
                value_head_num_filters: nz(3),
                value_head_hidden_layer_size: nz(23),
                policy_head_num_filters: nz(7),
            },
        ];

        for config in configs {
            let net = PolicyValueNet::new(w, h, 17, config, &dev);
            assert_eq!(net.config(), config);
            let (ps, vs) = net.forward(xs.clone());
            assert_eq!(ps.dims(), [2, 17]);
            assert_eq!(vs.dims(), [2]);
        }
    }

    #[test]
    fn test_policy_value_net_forward_flat_matches_forward() {
        let dev = Device::flex();
        let los_alamos = presets::los_alamos();
        let empty = BoardSquare::<6, 6>::default();
        let num_moves = 17;
        let net = PolicyValueNet::new(6, 6, num_moves, NNConfig::default(), &dev);

        let single: [(&BoardSquare<6, 6>, Player); 1] = [(&los_alamos, Player::White)];
        let multi: [(&BoardSquare<6, 6>, Player); 3] = [
            (&los_alamos, Player::White),
            (&los_alamos, Player::Black),
            (&empty, Player::White),
        ];

        for batch in [single.as_slice(), multi.as_slice()] {
            let xs = boards_to_tensor(batch.iter().copied(), &dev);
            let (ps, vs) = net.forward(xs.clone());
            let expected_values = vs.into_data().try_to_vec::<f32>().unwrap();
            let expected_logits = ps.into_data().try_to_vec::<f32>().unwrap();

            let (flat, row_len) = net.forward_flat(xs);
            assert_eq!(row_len, 1 + num_moves);
            assert_eq!(flat.len(), batch.len() * row_len);

            for i in 0..batch.len() {
                let row = &flat[i * row_len..(i + 1) * row_len];
                assert_eq!(row[0], expected_values[i]);
                assert_eq!(
                    &row[1..],
                    &expected_logits[i * num_moves..(i + 1) * num_moves]
                );
            }
        }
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

    #[test]
    fn test_compute_device_parse_and_display() {
        assert_eq!(ComputeDevice::default(), ComputeDevice::Cpu);

        for (raw, expected) in [
            ("cpu", ComputeDevice::Cpu),
            ("flex", ComputeDevice::Cpu),
            ("cuda", ComputeDevice::Cuda(0)),
            ("cuda:0", ComputeDevice::Cuda(0)),
            ("cuda:1", ComputeDevice::Cuda(1)),
            ("cuda:12", ComputeDevice::Cuda(12)),
        ] {
            assert_eq!(raw.parse::<ComputeDevice>(), Ok(expected), "input={raw:?}");
        }

        for device in [
            ComputeDevice::Cpu,
            ComputeDevice::Cuda(0),
            ComputeDevice::Cuda(3),
        ] {
            let formatted = device.to_string();
            assert_eq!(
                formatted.parse::<ComputeDevice>(),
                Ok(device),
                "round-trip failed for {device:?} -> {formatted:?}"
            );
        }
        assert_eq!(ComputeDevice::Cpu.to_string(), "cpu");
        assert_eq!(ComputeDevice::Cuda(0).to_string(), "cuda:0");
        assert_eq!(ComputeDevice::Cuda(2).to_string(), "cuda:2");

        for invalid in [
            "",
            "cuda:",
            "cuda:-1",
            "cuda:+0",
            "cuda: 0",
            "cuda:0 ",
            " cpu",
            "cpu ",
            "cuda:abc",
            "cuda:99999999999999999999999999999999",
            "CPU",
            "CUDA",
            "wgpu",
            "gpu",
            "metal",
        ] {
            assert!(
                invalid.parse::<ComputeDevice>().is_err(),
                "expected error for {invalid:?}"
            );
        }
    }

    #[test]
    fn test_to_inference_bf16_conversion_isolation_and_forward_flat() {
        struct CollectDTypes(Vec<DType>);
        impl ModuleVisitor for CollectDTypes {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0.push(param.dtype());
            }
        }

        let dev = Device::flex();
        assert_eq!(ComputeDevice::Cpu.inference_dtype(&dev), FloatDType::F32);

        let cfg = NNConfig {
            body_num_filters: nz(8),
            body_num_res_blocks: 1,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(8),
            policy_head_num_filters: nz(4),
        };
        let num_moves = 13;
        let fp32 = PolicyValueNet::new(6, 6, num_moves, cfg, &dev);
        // Clone shares RunningState Arc<Mutex<_>> with `fp32`; casting must isolate via `valid()`.
        let fp32_clone = fp32.clone();

        let same_dtype = fp32.to_inference(FloatDType::F32);
        assert_eq!(same_dtype.dtype(), DType::F32);

        let bf16 = fp32.to_inference(FloatDType::BF16);
        assert_eq!(bf16.dtype(), DType::BF16);
        assert_eq!(
            bf16.body
                .input_block
                .batch_norm
                .running_mean
                .value()
                .dtype(),
            DType::BF16
        );
        assert_eq!(
            bf16.body.input_block.batch_norm.running_var.value().dtype(),
            DType::BF16
        );

        let collect_dtypes = |net: &PolicyValueNet| {
            let mut visitor = CollectDTypes(Vec::new());
            net.visit(&mut visitor);
            assert!(!visitor.0.is_empty());
            visitor.0
        };
        assert!(collect_dtypes(&bf16).iter().all(|&d| d == DType::BF16));
        assert!(collect_dtypes(&fp32).iter().all(|&d| d == DType::F32));
        assert!(collect_dtypes(&fp32_clone).iter().all(|&d| d == DType::F32));

        let los_alamos = presets::los_alamos();
        let empty = BoardSquare::<6, 6>::default();
        let items = [(&los_alamos, Player::White), (&empty, Player::Black)];
        let encoded: Vec<EncodedBoard> = items
            .iter()
            .map(|&(board, player)| EncodedBoard::encode(board, player))
            .collect();

        let xs_fp32 = boards_to_tensor(items, &dev);
        let xs_bf16 = boards_to_tensor(items, (&dev, bf16.dtype()));
        let xs_encoded_bf16 = encoded_boards_to_tensor(&encoded, 4, (&dev, bf16.dtype()));
        assert_eq!(xs_bf16.dtype(), DType::BF16);
        assert_eq!(xs_encoded_bf16.dtype(), DType::BF16);

        let (fp32_flat, fp32_row_len) = fp32.forward_flat(xs_fp32);
        let (bf16_flat, bf16_row_len) = bf16.forward_flat(xs_bf16);
        let (bf16_enc_flat, bf16_enc_row_len) = bf16.forward_flat(xs_encoded_bf16);
        assert_eq!(fp32_row_len, 1 + num_moves);
        assert_eq!(bf16_row_len, fp32_row_len);
        assert_eq!(bf16_enc_row_len, fp32_row_len);
        assert_eq!(bf16_enc_flat.len(), 4 * fp32_row_len);

        for (i, (&want, &got)) in fp32_flat.iter().zip(&bf16_flat).enumerate() {
            assert!(
                want.is_finite() && got.is_finite() && (want - got).abs() <= 5e-2,
                "bf16 boards_to_tensor mismatch at {i}: fp32={want}, bf16={got}"
            );
        }
        for (i, (&want, &got)) in fp32_flat
            .iter()
            .zip(&bf16_enc_flat[..fp32_flat.len()])
            .enumerate()
        {
            assert!(
                want.is_finite() && got.is_finite() && (want - got).abs() <= 5e-2,
                "bf16 encoded_boards_to_tensor mismatch at {i}: fp32={want}, bf16={got}"
            );
        }
    }
}
