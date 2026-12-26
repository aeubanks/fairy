mod config;
mod resnet;
mod transformer;

pub use config::{
    NNConfig, NNConfigOverrides, ResNetConfig, ResNetConfigOverrides, TransformerConfig,
    TransformerConfigOverrides,
};

use self::resnet::ResNet;
use self::transformer::Transformer;
use crate::board::Board;
use crate::moves;
use crate::piece::Type;
use crate::player::Player;
use burn::module::{Module, ModuleMapper, Param};
use burn::store::{ApplyResult, ModuleSnapshot, ModuleStore};
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorCreationOptions, TensorData};
use std::fmt;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeDevice {
    Cpu,
    #[cfg(not(target_os = "macos"))]
    Cuda(usize),
    #[cfg(target_os = "macos")]
    Metal,
}

impl Default for ComputeDevice {
    fn default() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::Metal
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::Cuda(0)
        }
    }
}

impl ComputeDevice {
    pub(crate) fn to_burn_device(self) -> Device {
        match self {
            Self::Cpu => Device::flex(),
            #[cfg(not(target_os = "macos"))]
            Self::Cuda(idx) => Device::cuda(idx),
            #[cfg(target_os = "macos")]
            Self::Metal => Device::metal(burn::tensor::DeviceKind::DefaultDevice),
        }
    }
}

pub(crate) fn inference_dtype(device: &Device) -> FloatDType {
    if device.supports_dtype(FloatDType::BF16) {
        FloatDType::BF16
    } else {
        FloatDType::F32
    }
}

impl fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            #[cfg(not(target_os = "macos"))]
            Self::Cuda(idx) => write!(f, "cuda:{idx}"),
            #[cfg(target_os = "macos")]
            Self::Metal => f.write_str("metal"),
        }
    }
}

impl FromStr for ComputeDevice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "cpu" | "flex" => Ok(Self::Cpu),
            #[cfg(target_os = "macos")]
            "metal" => Ok(Self::Metal),
            #[cfg(not(target_os = "macos"))]
            "cuda" => Ok(Self::Cuda(0)),
            #[cfg(not(target_os = "macos"))]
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
            #[cfg(target_os = "macos")]
            _ => Err(format!(
                "invalid compute device {s:?}: expected \"cpu\", \"flex\", or \"metal\""
            )),
        }
    }
}

const NUM_PLAYERS: usize = 2;
const NUM_PIECE_TYPES: usize = 5;
const NUM_PLANES: usize = NUM_PLAYERS * NUM_PIECE_TYPES;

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

struct CastFloat(FloatDType);

impl ModuleMapper for CastFloat {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| t.cast(self.0))
    }
}

#[derive(Module, Debug)]
enum PolicyValueNetInner {
    ResNet(ResNet),
    Transformer(Transformer),
}

#[derive(Module, Debug)]
pub(crate) struct PolicyValueNet {
    inner: PolicyValueNetInner,
}

impl PolicyValueNet {
    pub(crate) fn new(
        input_width: usize,
        input_height: usize,
        num_policy_outputs: usize,
        config: NNConfig,
        device: &Device,
    ) -> Self {
        let inner = match config {
            NNConfig::ResNet(cfg) => PolicyValueNetInner::ResNet(ResNet::new(
                input_width,
                input_height,
                num_policy_outputs,
                cfg,
                device,
            )),
            NNConfig::Transformer(cfg) => {
                let width_i8 = i8::try_from(input_width).unwrap_or_else(|_| {
                    panic!("board width {input_width} exceeds i8::MAX ({})", i8::MAX)
                });
                let height_i8 = i8::try_from(input_height).unwrap_or_else(|_| {
                    panic!("board height {input_height} exceeds i8::MAX ({})", i8::MAX)
                });
                let expected_moves = moves::all_possible_moves(width_i8, height_i8).len();
                assert_eq!(
                    num_policy_outputs, expected_moves,
                    "Transformer policy outputs for {input_width}x{input_height} must match all_possible_moves ({expected_moves}), got {num_policy_outputs}"
                );
                PolicyValueNetInner::Transformer(Transformer::new(cfg, device))
            }
        };
        Self { inner }
    }

    pub(crate) fn config(&self) -> NNConfig {
        match &self.inner {
            PolicyValueNetInner::ResNet(m) => NNConfig::ResNet(m.config()),
            PolicyValueNetInner::Transformer(m) => NNConfig::Transformer(m.config()),
        }
    }

    pub(crate) fn dtype(&self) -> DType {
        match &self.inner {
            PolicyValueNetInner::ResNet(m) => m.dtype(),
            PolicyValueNetInner::Transformer(m) => m.dtype(),
        }
    }

    pub(crate) fn to_inference(&self, dtype: FloatDType) -> Self {
        let valid = self.valid();
        if DType::from(dtype) == valid.dtype() {
            valid
        } else {
            valid.map(&mut CastFloat(dtype))
        }
    }

    pub(crate) fn save_into_store<S: ModuleStore>(&self, store: &mut S) -> Result<(), S::Error> {
        match &self.inner {
            PolicyValueNetInner::ResNet(m) => m.save_into(store),
            PolicyValueNetInner::Transformer(m) => m.save_into(store),
        }
    }

    pub(crate) fn load_from_store<S: ModuleStore>(
        &mut self,
        store: &mut S,
    ) -> Result<ApplyResult, S::Error> {
        match &mut self.inner {
            PolicyValueNetInner::ResNet(m) => m.load_from(store),
            PolicyValueNetInner::Transformer(m) => m.load_from_store(store),
        }
    }

    pub(crate) fn forward(&self, xs: Tensor<4>) -> (Tensor<2>, Tensor<1>) {
        match &self.inner {
            PolicyValueNetInner::ResNet(m) => m.forward(xs),
            PolicyValueNetInner::Transformer(m) => m.forward(xs),
        }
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
    use burn::store::BurnpackStore;
    use std::num::NonZeroUsize;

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
    fn test_boards_to_tensor() {
        let dev = Device::flex();
        let los_alamos = presets::los_alamos();
        let empty = BoardSquare::<6, 6>::default();
        let black_king = BoardSquare::<6, 6>::with_pieces(&[(
            Coord::new(1, 2),
            Piece::new(Player::Black, Type::King),
        )]);

        let t = boards_to_tensor(
            [
                (&los_alamos, Player::White),
                (&empty, Player::White),
                (&black_king, Player::Black),
            ],
            &dev,
        );
        assert_eq!(t.dims(), [3, 10, 6, 6]);
        let board_i = |i| t.clone().slice_dim(0, i..i + 1).reshape([NUM_PLANES, 6, 6]);

        let b0 = board_i(0);
        assert_eq!(board_tensor_val(&b0, Player::White, Type::King, 3, 0), 1.0);
        assert_eq!(board_tensor_val(&b0, Player::White, Type::Queen, 2, 0), 1.0);
        assert_eq!(board_tensor_val(&b0, Player::Black, Type::King, 3, 0), 0.0);
        assert_eq!(board_tensor_val(&b0, Player::White, Type::King, 2, 0), 0.0);
        assert_eq!(board_tensor_val(&b0, Player::White, Type::Queen, 3, 0), 0.0);
        assert_eq!(board_tensor_val(&b0, Player::Black, Type::King, 3, 5), 1.0);

        let b1 = board_i(1);
        assert_eq!(board_tensor_val(&b1, Player::White, Type::King, 3, 0), 0.0);

        let b2 = board_i(2);
        assert_eq!(board_tensor_val(&b2, Player::White, Type::King, 1, 3), 1.0);
        assert_eq!(board_tensor_val(&b2, Player::White, Type::King, 1, 2), 0.0);
        assert_eq!(board_tensor_val(&b2, Player::Black, Type::King, 1, 2), 0.0);
        assert_eq!(board_tensor_val(&b2, Player::Black, Type::King, 1, 3), 0.0);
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

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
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
            NNConfig::ResNet(ResNetConfig {
                body_num_filters: nz(11),
                body_num_res_blocks: 0,
                value_head_num_filters: nz(2),
                value_head_hidden_layer_size: nz(19),
                policy_head_num_filters: nz(5),
            }),
            NNConfig::ResNet(ResNetConfig {
                body_num_filters: nz(13),
                body_num_res_blocks: 2,
                value_head_num_filters: nz(3),
                value_head_hidden_layer_size: nz(23),
                policy_head_num_filters: nz(7),
            }),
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
    fn test_resnet_burnpack_keys_unprefixed() {
        let dev = Device::flex();
        let net = PolicyValueNet::new(3, 3, 10, NNConfig::DEFAULT, &dev);

        let mut save_store = BurnpackStore::from_bytes(None);
        net.save_into_store(&mut save_store).unwrap();
        let bytes = save_store.get_bytes().unwrap();

        let reader = burn::store::burn_pack::Reader::from_bytes(bytes.clone()).unwrap();
        let names = reader.tensor_names();
        assert!(!names.is_empty());
        for name in &names {
            assert!(
                name.starts_with("body.")
                    || name.starts_with("policy_head.")
                    || name.starts_with("value_head."),
                "unexpected tensor key prefix in ResNet burnpack: {name}"
            );
        }
        assert!(names.contains(&"body.input_block.conv.weight"));
        assert!(names.contains(&"policy_head.lin.weight"));
        assert!(names.contains(&"value_head.lin2.weight"));

        let mut loaded = PolicyValueNet::new(3, 3, 10, NNConfig::DEFAULT, &dev);
        let mut load_store = BurnpackStore::from_bytes(Some(bytes));
        let apply = loaded.load_from_store(&mut load_store).unwrap();
        assert!(apply.unused.is_empty());
        assert!(apply.missing.is_empty());
    }

    #[test]
    fn test_compute_device_parse_and_display() {
        #[cfg(not(target_os = "macos"))]
        {
            assert_eq!(ComputeDevice::default(), ComputeDevice::Cuda(0));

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

        #[cfg(target_os = "macos")]
        {
            assert_eq!(ComputeDevice::default(), ComputeDevice::Metal);

            for (raw, expected) in [
                ("cpu", ComputeDevice::Cpu),
                ("flex", ComputeDevice::Cpu),
                ("metal", ComputeDevice::Metal),
            ] {
                assert_eq!(raw.parse::<ComputeDevice>(), Ok(expected), "input={raw:?}");
            }

            for device in [ComputeDevice::Cpu, ComputeDevice::Metal] {
                let formatted = device.to_string();
                assert_eq!(
                    formatted.parse::<ComputeDevice>(),
                    Ok(device),
                    "round-trip failed for {device:?} -> {formatted:?}"
                );
            }
            assert_eq!(ComputeDevice::Cpu.to_string(), "cpu");
            assert_eq!(ComputeDevice::Metal.to_string(), "metal");

            for invalid in [
                "", " cpu", "cpu ", " metal", "metal ", "metal:", "metal:0", "CPU", "METAL",
                "wgpu", "gpu", "cuda", "cuda:0",
            ] {
                assert!(
                    invalid.parse::<ComputeDevice>().is_err(),
                    "expected error for {invalid:?}"
                );
            }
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
        assert_eq!(inference_dtype(&dev), FloatDType::BF16);

        let cfg = NNConfig::ResNet(ResNetConfig {
            body_num_filters: nz(8),
            body_num_res_blocks: 1,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(8),
            policy_head_num_filters: nz(4),
        });
        let num_moves = 13;
        let fp32 = PolicyValueNet::new(6, 6, num_moves, cfg, &dev);
        // Clone shares RunningState Arc<Mutex<_>> with `fp32`; casting must isolate via `valid()`.
        let fp32_clone = fp32.clone();

        let same_dtype = fp32.to_inference(FloatDType::F32);
        assert_eq!(same_dtype.dtype(), DType::F32);

        let bf16 = fp32.to_inference(FloatDType::BF16);
        assert_eq!(bf16.dtype(), DType::BF16);
        let PolicyValueNetInner::ResNet(bf16_resnet) = &bf16.inner else {
            panic!("expected ResNet variant");
        };
        assert_eq!(
            bf16_resnet
                .body
                .input_block
                .batch_norm
                .running_mean
                .value()
                .dtype(),
            DType::BF16
        );
        assert_eq!(
            bf16_resnet
                .body
                .input_block
                .batch_norm
                .running_var
                .value()
                .dtype(),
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
