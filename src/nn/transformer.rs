use super::NUM_PLANES;
use super::config::TransformerConfig;
use crate::moves;
use burn::module::{Module, Param};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::store::{ApplyResult, ModuleSnapshot, ModuleStore};
use burn::tensor::activation;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use rand::{Rng, thread_rng};
use std::num::NonZeroUsize;
use std::sync::Mutex;

const NUM_COORD_FEATURES: usize = 4;
const INPUT_TOKEN_DIM: usize = NUM_PLANES + NUM_COORD_FEATURES;
const ROPE_FREQ_BASE: f32 = 100.0;
const RMS_NORM_EPS: f32 = 1e-5;

#[derive(Clone, Debug)]
struct CachedGeometry {
    width: usize,
    height: usize,
    device: Device,
    is_autodiff: bool,
    dtype: DType,
    coord_features: Tensor<3>,
    pos_x: Tensor<1>,
    pos_y: Tensor<1>,
    move_indices: Tensor<1, Int>,
}

#[derive(Debug)]
struct BoardGeometryCache(Mutex<Option<CachedGeometry>>);

impl BoardGeometryCache {
    fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn get_or_build(
        &self,
        width: usize,
        height: usize,
        device: &Device,
        dtype: DType,
    ) -> CachedGeometry {
        let is_autodiff = device.is_autodiff();
        {
            let guard = self
                .0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(ref cached) = *guard {
                if cached.width == width
                    && cached.height == height
                    && cached.device == *device
                    && cached.is_autodiff == is_autodiff
                    && cached.dtype == dtype
                {
                    return cached.clone();
                }
            }
        }

        let built = build_board_geometry(width, height, device, dtype);
        let mut guard = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(built.clone());
        built
    }
}

impl Clone for BoardGeometryCache {
    fn clone(&self) -> Self {
        Self::new()
    }
}

fn build_board_geometry(
    width: usize,
    height: usize,
    device: &Device,
    dtype: DType,
) -> CachedGeometry {
    assert!(
        width > 0 && height > 0,
        "board dimensions must be positive, got {width}x{height}"
    );
    let width_i8 = i8::try_from(width)
        .unwrap_or_else(|_| panic!("board width {width} exceeds i8::MAX ({})", i8::MAX));
    let height_i8 = i8::try_from(height)
        .unwrap_or_else(|_| panic!("board height {height} exceeds i8::MAX ({})", i8::MAX));

    let all_moves = moves::all_possible_moves(width_i8, height_i8);
    assert!(
        !all_moves.is_empty(),
        "board dimensions {width}x{height} have no possible moves"
    );

    let seq_len = width * height;
    let inv_w = if width > 1 {
        1.0 / (width - 1) as f32
    } else {
        0.0
    };
    let inv_h = if height > 1 {
        1.0 / (height - 1) as f32
    } else {
        0.0
    };

    let mut coords = Vec::with_capacity(seq_len * NUM_COORD_FEATURES);
    let mut pos_x_vec = Vec::with_capacity(seq_len);
    let mut pos_y_vec = Vec::with_capacity(seq_len);
    for y in 0..height {
        for x in 0..width {
            coords.push(x as f32 * inv_w);
            coords.push(inv_w);
            coords.push(y as f32 * inv_h);
            coords.push(inv_h);
            pos_x_vec.push(x as f32);
            pos_y_vec.push(y as f32);
        }
    }

    let indices: Vec<i64> = all_moves
        .into_iter()
        .map(|m| {
            let s_from = m.from.y as usize * width + m.from.x as usize;
            let s_to = m.to.y as usize * width + m.to.x as usize;
            (s_from * seq_len + s_to) as i64
        })
        .collect();
    let num_moves = indices.len();

    let coord_features = Tensor::from_data(
        TensorData::new(coords, [1, seq_len, NUM_COORD_FEATURES]),
        (device, dtype),
    );
    let pos_x = Tensor::from_data(TensorData::new(pos_x_vec, [seq_len]), (device, DType::F32));
    let pos_y = Tensor::from_data(TensorData::new(pos_y_vec, [seq_len]), (device, DType::F32));
    let move_indices = Tensor::from_data(TensorData::new(indices, [num_moves]), device);

    CachedGeometry {
        width,
        height,
        device: device.clone(),
        is_autodiff: device.is_autodiff(),
        dtype,
        coord_features,
        pos_x,
        pos_y,
        move_indices,
    }
}

fn apply_rope(x: Tensor<4>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<4> {
    let [x0, x1]: [Tensor<4>; 2] = x
        .chunk(2, 3)
        .try_into()
        .expect("even head_dim splits into 2 halves");
    let y0 = x0.clone() * cos.clone() - x1.clone() * sin.clone();
    let y1 = x0 * sin + x1 * cos;
    Tensor::cat(vec![y0, y1], 3)
}

#[derive(Clone, Debug)]
struct CachedRope {
    width: usize,
    height: usize,
    device: Device,
    dtype: DType,
    cos: Tensor<4>,
    sin: Tensor<4>,
}

#[derive(Debug)]
struct RopeCache(Mutex<Option<CachedRope>>);

impl RopeCache {
    fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn clear(&self) {
        let mut guard = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }

    fn get_or_build(
        &self,
        width: usize,
        height: usize,
        device: &Device,
        dtype: DType,
        build: impl FnOnce() -> (Tensor<4>, Tensor<4>),
    ) -> (Tensor<4>, Tensor<4>) {
        {
            let guard = self
                .0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(ref cached) = *guard {
                if cached.width == width
                    && cached.height == height
                    && cached.device == *device
                    && cached.dtype == dtype
                {
                    return (cached.cos.clone(), cached.sin.clone());
                }
            }
        }

        let (cos, sin) = build();
        let mut guard = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(CachedRope {
            width,
            height,
            device: device.clone(),
            dtype,
            cos: cos.clone(),
            sin: sin.clone(),
        });
        (cos, sin)
    }
}

impl Clone for RopeCache {
    fn clone(&self) -> Self {
        Self::new()
    }
}

#[derive(Module, Debug)]
struct SelfAttention2dRope {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    theta_x: Param<Tensor<2>>,
    theta_y: Param<Tensor<2>>,
    #[module(skip)]
    rope_cache: RopeCache,
}

impl SelfAttention2dRope {
    fn new(d_model: usize, num_heads: usize, device: &Device) -> Self {
        let head_dim = d_model / num_heads;
        debug_assert_eq!(head_dim * num_heads, d_model);
        debug_assert!(head_dim.is_multiple_of(2));
        let half_dim = head_dim / 2;

        let mut rng = thread_rng();
        let mut tx = Vec::with_capacity(num_heads * half_dim);
        let mut ty = Vec::with_capacity(num_heads * half_dim);
        for _ in 0..num_heads {
            for m in 0..half_dim {
                let mag = ROPE_FREQ_BASE.powf(-(m as f32) / half_dim as f32);
                let phi: f32 = rng.gen_range(0.0..std::f32::consts::TAU);
                tx.push(mag * phi.cos());
                ty.push(mag * phi.sin());
            }
        }

        let proj = || {
            LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device)
        };
        Self {
            // Keep Q, K, and V as separate 2D projections: [B*S, D] GEMMs already saturate
            // the GPU, whereas a combined 3*D projection plus chunk() forces extra slice
            // copies out of a wider buffer before head reshaping.
            q_proj: proj(),
            k_proj: proj(),
            v_proj: proj(),
            o_proj: proj(),
            theta_x: Param::from_data(TensorData::new(tx, [num_heads, half_dim]), device),
            theta_y: Param::from_data(TensorData::new(ty, [num_heads, half_dim]), device),
            rope_cache: RopeCache::new(),
        }
    }

    fn compute_rope_cos_sin(
        &self,
        pos_x: &Tensor<1>,
        pos_y: &Tensor<1>,
        dtype: DType,
    ) -> (Tensor<4>, Tensor<4>) {
        let [seq_len] = pos_x.dims();
        let [num_heads, half_dim] = self.theta_x.dims();
        let (tx, ty) = if dtype == DType::F32 {
            (self.theta_x.val(), self.theta_y.val())
        } else {
            (
                self.theta_x.val().cast(DType::F32),
                self.theta_y.val().cast(DType::F32),
            )
        };
        let px = pos_x.clone().reshape([1, 1, seq_len, 1]);
        let py = pos_y.clone().reshape([1, 1, seq_len, 1]);
        let angles = px * tx.reshape([1, num_heads, 1, half_dim])
            + py * ty.reshape([1, num_heads, 1, half_dim]);
        if dtype == DType::F32 {
            (angles.clone().cos(), angles.sin())
        } else {
            (angles.clone().cos().cast(dtype), angles.sin().cast(dtype))
        }
    }

    fn rope_cos_sin(&self, geom: &CachedGeometry, dtype: DType) -> (Tensor<4>, Tensor<4>) {
        let device = geom.pos_x.device();
        // Bypass caching whenever inputs or frequency parameters live on an autodiff
        // device so gradients always flow into theta_x and theta_y and parameter updates
        // never read stale cached angles.
        if device.is_autodiff() || self.theta_x.val().device().is_autodiff() {
            return self.compute_rope_cos_sin(&geom.pos_x, &geom.pos_y, dtype);
        }
        self.rope_cache
            .get_or_build(geom.width, geom.height, &device, dtype, || {
                self.compute_rope_cos_sin(&geom.pos_x, &geom.pos_y, dtype)
            })
    }

    fn forward(&self, x: Tensor<2>, batch: usize, geom: &CachedGeometry) -> Tensor<2> {
        let seq_len = geom.width * geom.height;
        let [tokens, d_model] = x.dims();
        debug_assert_eq!(tokens, batch * seq_len);
        let [num_heads, half_dim] = self.theta_x.dims();
        let head_dim = half_dim * 2;
        let dtype = x.dtype();

        let to_heads = |t: Tensor<2>| {
            t.reshape([batch, seq_len, num_heads, head_dim])
                .swap_dims(1, 2)
        };
        let q = to_heads(self.q_proj.forward(x.clone()));
        let k = to_heads(self.k_proj.forward(x.clone()));
        let v = to_heads(self.v_proj.forward(x));

        let (cos, sin) = self.rope_cos_sin(geom, dtype);
        let q =
            apply_rope(q, cos.clone(), sin.clone()).reshape([batch * num_heads, seq_len, head_dim]);
        let k = apply_rope(k, cos, sin).reshape([batch * num_heads, seq_len, head_dim]);
        // Rank-reducing a non-contiguous [B, H, S, head_dim] view to [B*H, S, head_dim]
        // materializes a contiguous V buffer before attn @ v, avoiding CubeCL's
        // HighlyPermuted matmul layout and its degraded autotune key.
        let v = v.reshape([batch * num_heads, seq_len, head_dim]);

        let scale = (head_dim as f32).sqrt().recip();
        let scores = q.matmul(k.swap_dims(1, 2)).mul_scalar(scale);
        let attn = activation::softmax(scores, 2).matmul(v);
        let out = attn
            .reshape([batch, num_heads, seq_len, head_dim])
            .swap_dims(1, 2)
            .reshape([tokens, d_model]);
        self.o_proj.forward(out)
    }
}

#[derive(Module, Debug)]
struct SwiGluFfn {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl SwiGluFfn {
    fn new(d_model: usize, ffn_dim: usize, device: &Device) -> Self {
        let proj = || {
            LinearConfig::new(d_model, ffn_dim)
                .with_bias(false)
                .init(device)
        };
        Self {
            // Keep gate and up as separate 2D projections: [B*S, D] GEMMs already saturate
            // the GPU, and contiguous outputs let Burn fuse silu(gate) * up with zero slice copies.
            gate_proj: proj(),
            up_proj: proj(),
            down_proj: LinearConfig::new(ffn_dim, d_model)
                .with_bias(false)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let gate = self.gate_proj.forward(x.clone());
        let up = self.up_proj.forward(x);
        self.down_proj.forward(activation::silu(gate) * up)
    }
}

#[derive(Module, Debug)]
struct RmsNorm {
    gamma: Param<Tensor<1>>,
}

impl RmsNorm {
    fn new(d_model: usize, device: &Device) -> Self {
        Self {
            gamma: Initializer::Ones.init([d_model], device),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        debug_assert_eq!(x.dims()[1], self.gamma.dims()[0]);
        // Keep RMS reduction in the tensor's native dtype (F32 in training, BF16 in inference)
        // rather than casting to F32 and back: BF16 shares F32's 8-bit exponent range so
        // squaring and adding epsilon stays well-conditioned while letting Burn fuse the norm ops.
        let rms = (x.clone().square().mean_dim(1) + RMS_NORM_EPS).sqrt();
        (x / rms) * self.gamma.val().unsqueeze()
    }
}

#[derive(Module, Debug)]
struct TransformerBlock {
    attn_norm: RmsNorm,
    attn: SelfAttention2dRope,
    ffn_norm: RmsNorm,
    ffn: SwiGluFfn,
}

impl TransformerBlock {
    fn new(config: TransformerConfig, device: &Device) -> Self {
        let d_model = config.d_model().get();
        Self {
            attn_norm: RmsNorm::new(d_model, device),
            attn: SelfAttention2dRope::new(d_model, config.num_heads().get(), device),
            ffn_norm: RmsNorm::new(d_model, device),
            ffn: SwiGluFfn::new(d_model, config.ffn_dim().get(), device),
        }
    }

    fn forward(&self, x: Tensor<2>, batch: usize, geom: &CachedGeometry) -> Tensor<2> {
        let x = x.clone() + self.attn.forward(self.attn_norm.forward(x), batch, geom);
        x.clone() + self.ffn.forward(self.ffn_norm.forward(x))
    }
}

#[derive(Module, Debug)]
struct BilinearPolicyHead {
    from_to_proj: Linear,
}

impl BilinearPolicyHead {
    fn new(d_model: usize, policy_head_dim: usize, device: &Device) -> Self {
        Self {
            // Fuse from/to square projections into one 2D GEMM to better fill matmul tiles.
            from_to_proj: LinearConfig::new(d_model, 2 * policy_head_dim).init(device),
        }
    }

    fn forward(
        &self,
        x: Tensor<2>,
        batch: usize,
        seq_len: usize,
        move_indices: Tensor<1, Int>,
    ) -> Tensor<2> {
        let [tokens, _] = x.dims();
        debug_assert_eq!(tokens, batch * seq_len);
        let out_dim = self.from_to_proj.weight.dims()[1];
        debug_assert!(out_dim.is_multiple_of(2));
        let d_policy = out_dim / 2;

        let [from, to]: [Tensor<2>; 2] = self
            .from_to_proj
            .forward(x)
            .chunk(2, 1)
            .try_into()
            .expect("from_to_proj splits into 2 halves");
        let from = from.reshape([batch, seq_len, d_policy]);
        let to = to.reshape([batch, seq_len, d_policy]);
        let scores = from
            .matmul(to.swap_dims(1, 2))
            .div_scalar((d_policy as f32).sqrt());
        scores
            .reshape([batch, seq_len * seq_len])
            .select(1, move_indices)
    }
}

#[derive(Module, Debug)]
struct AttentionPoolValueHead {
    pool_proj: Linear,
    lin1: Linear,
    lin2: Linear,
}

impl AttentionPoolValueHead {
    fn new(d_model: usize, value_head_dim: usize, device: &Device) -> Self {
        Self {
            pool_proj: LinearConfig::new(d_model, 1).init(device),
            lin1: LinearConfig::new(d_model, value_head_dim).init(device),
            lin2: LinearConfig::new(value_head_dim, 1).init(device),
        }
    }

    fn forward(&self, x: Tensor<2>, batch: usize, seq_len: usize) -> Tensor<1> {
        let [tokens, d_model] = x.dims();
        debug_assert_eq!(tokens, batch * seq_len);
        let pool_logits = self
            .pool_proj
            .forward(x.clone())
            .reshape([batch, seq_len, 1]);
        let weights = activation::softmax(pool_logits, 1);
        let pooled = (x.reshape([batch, seq_len, d_model]) * weights)
            .sum_dim(1)
            .reshape([batch, d_model]);
        let hidden = activation::silu(self.lin1.forward(pooled));
        activation::tanh(self.lin2.forward(hidden)).reshape([batch])
    }
}

#[derive(Module, Debug)]
pub(super) struct Transformer {
    input_proj: Linear,
    blocks: Vec<TransformerBlock>,
    final_norm: RmsNorm,
    policy_head: BilinearPolicyHead,
    value_head: AttentionPoolValueHead,
    #[module(skip)]
    geometry_cache: BoardGeometryCache,
}

impl Transformer {
    pub(super) fn new(config: TransformerConfig, device: &Device) -> Self {
        let d_model = config.d_model().get();
        let blocks = (0..config.num_layers().get())
            .map(|_| TransformerBlock::new(config, device))
            .collect();
        Self {
            input_proj: LinearConfig::new(INPUT_TOKEN_DIM, d_model).init(device),
            blocks,
            final_norm: RmsNorm::new(d_model, device),
            policy_head: BilinearPolicyHead::new(d_model, config.policy_head_dim().get(), device),
            value_head: AttentionPoolValueHead::new(d_model, config.value_head_dim().get(), device),
            geometry_cache: BoardGeometryCache::new(),
        }
    }

    pub(super) fn config(&self) -> TransformerConfig {
        let d_model =
            NonZeroUsize::new(self.input_proj.weight.dims()[1]).expect("d_model must be non-zero");
        let num_layers = NonZeroUsize::new(self.blocks.len()).expect("num_layers must be non-zero");
        let first_block = &self.blocks[0];
        let num_heads = NonZeroUsize::new(first_block.attn.theta_x.dims()[0])
            .expect("num_heads must be non-zero");
        let ffn_dim = NonZeroUsize::new(first_block.ffn.down_proj.weight.dims()[0])
            .expect("ffn_dim must be non-zero");
        let from_to_dim = self.policy_head.from_to_proj.weight.dims()[1];
        debug_assert!(from_to_dim.is_multiple_of(2));
        let policy_head_dim =
            NonZeroUsize::new(from_to_dim / 2).expect("policy_head_dim must be non-zero");
        let value_head_dim = NonZeroUsize::new(self.value_head.lin1.weight.dims()[1])
            .expect("value_head_dim must be non-zero");
        TransformerConfig::new(
            d_model,
            num_layers,
            num_heads,
            ffn_dim,
            policy_head_dim,
            value_head_dim,
        )
        .expect("constructed Transformer weights must satisfy TransformerConfig invariants")
    }

    pub(super) fn dtype(&self) -> DType {
        self.input_proj.weight.dtype()
    }

    pub(super) fn load_from_store<S: ModuleStore>(
        &mut self,
        store: &mut S,
    ) -> Result<ApplyResult, S::Error> {
        let result = self.load_from(store);
        // Clear cached RoPE angles unconditionally, even on Err, because a partial
        // store load may have overwritten theta_x or theta_y in place.
        for block in &self.blocks {
            block.attn.rope_cache.clear();
        }
        result
    }

    pub(super) fn forward(&self, xs: Tensor<4>) -> (Tensor<2>, Tensor<1>) {
        let [batch, planes, height, width] = xs.dims();
        assert_eq!(planes, NUM_PLANES, "expected {NUM_PLANES} board planes");

        let device = xs.device();
        let dtype = xs.dtype();
        let geom = self
            .geometry_cache
            .get_or_build(width, height, &device, dtype);
        let seq_len = height * width;

        let board_tokens = xs.permute([0, 2, 3, 1]).reshape([batch, seq_len, planes]);
        let coords = geom
            .coord_features
            .clone()
            .expand([batch, seq_len, NUM_COORD_FEATURES]);
        // Keep the trunk in 2D [B*S, D] so Burn launches dense 2D GEMMs instead of
        // leaving 3D [B, S, D] matmuls batched with padded row tiles; RmsNorm acts
        // identically along the last dimension.
        let tokens =
            Tensor::cat(vec![board_tokens, coords], 2).reshape([batch * seq_len, INPUT_TOKEN_DIM]);

        let mut x = self.input_proj.forward(tokens);
        for block in &self.blocks {
            x = block.forward(x, batch, &geom);
        }
        x = self.final_norm.forward(x);

        let ps = self
            .policy_head
            .forward(x.clone(), batch, seq_len, geom.move_indices);
        let vs = self.value_head.forward(x, batch, seq_len);
        (ps, vs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, BoardSquare, Move, presets};
    use crate::coord::Coord;
    use crate::nn::{
        ComputeDevice, EncodedBoard, NNConfig, PolicyValueNet, boards_to_tensor,
        encoded_boards_to_tensor, inference_dtype,
    };
    use crate::piece::{Piece, Type};
    use crate::player::Player;
    use burn::module::{ModuleVisitor, ParamId};
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn::store::BurnpackStore;
    use burn::tensor::FloatDType;

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn tiny_transformer_config() -> TransformerConfig {
        TransformerConfig::new(nz(12), nz(2), nz(3), nz(18), nz(7), nz(11)).unwrap()
    }

    #[test]
    fn test_transformer_config_roundtrip_distinct_dims() {
        let dev = Device::flex();
        // All 6 dims mutually distinct (d_model=24, num_layers=3, num_heads=4, ffn_dim=31,
        // policy_head_dim=13, value_head_dim=19) to verify every weight axis extraction.
        let cfg = TransformerConfig::new(nz(24), nz(3), nz(4), nz(31), nz(13), nz(19)).unwrap();
        let net = Transformer::new(cfg, &dev);
        assert_eq!(net.config(), cfg);
    }

    #[test]
    fn test_transformer_coord_features_and_degenerate_dims() {
        let dev = Device::flex();

        // 1x2 board: W == 1 guards x features to 0.0; y in {0.0, 1.0}, inv_h = 1.0.
        let g12 = build_board_geometry(1, 2, &dev, DType::F32);
        let c12 = g12.coord_features.to_data().try_to_vec::<f32>().unwrap();
        assert_eq!(c12, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]);

        // 3x1 board: H == 1 guards y features to 0.0; x in {0.0, 0.5, 1.0}, inv_w = 0.5.
        let g31 = build_board_geometry(3, 1, &dev, DType::F32);
        let c31 = g31.coord_features.to_data().try_to_vec::<f32>().unwrap();
        assert_eq!(
            c31,
            vec![0.0, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0,]
        );

        // 1x1 board has no possible moves and must fail closed.
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                build_board_geometry(1, 1, &dev, DType::F32);
            }))
            .is_err()
        );
    }

    #[test]
    fn test_transformer_variable_board_sizes_single_model() {
        let dev = Device::flex();
        let cfg = tiny_transformer_config();
        let net = Transformer::new(cfg, &dev);

        fn check<const W: usize, const H: usize>(
            net: &Transformer,
            boards: &[BoardSquare<W, H>],
            dev: &Device,
        ) {
            let xs = boards_to_tensor(boards.iter().map(|b| (b, Player::White)), dev);
            let (ps, vs) = net.forward(xs);
            let expected_moves = moves::all_possible_moves(W as i8, H as i8).len();
            assert_eq!(ps.dims(), [boards.len(), expected_moves]);
            assert_eq!(vs.dims(), [boards.len()]);
            let p_vals = ps.into_data().try_to_vec::<f32>().unwrap();
            let v_vals = vs.into_data().try_to_vec::<f32>().unwrap();
            assert!(p_vals.iter().all(|v| v.is_finite()));
            assert!(
                v_vals
                    .iter()
                    .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
            );
        }

        let b12 = BoardSquare::<1, 2>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
        ]);
        let b33 = BoardSquare::<3, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
        ]);
        let b66 = presets::los_alamos();
        let b67 = BoardSquare::<6, 7>::with_pieces(&[
            (Coord::new(5, 6), Piece::new(Player::Black, Type::Rook)),
            (Coord::new(0, 1), Piece::new(Player::White, Type::Queen)),
        ]);

        check(&net, &[b12], &dev);
        check(&net, &[b33.clone(), BoardSquare::<3, 3>::default()], &dev);
        check(&net, &[b66.clone(), BoardSquare::<6, 6>::default()], &dev);
        check(&net, &[b67], &dev);

        // Also cover batch=1, num_heads=1 so single-head and multi-head V reshapes are both tested.
        let single_head_cfg =
            TransformerConfig::new(nz(8), nz(1), nz(1), nz(12), nz(4), nz(6)).unwrap();
        let single_head_net = Transformer::new(single_head_cfg, &dev);
        check(&single_head_net, &[b33], &dev);
        check(&single_head_net, &[b66], &dev);
    }

    #[test]
    fn test_rope_2d_translation_invariance() {
        let dev = Device::flex();
        let attn = SelfAttention2dRope::new(16, 4, &dev);
        let geom = build_board_geometry(5, 5, &dev, DType::F32);
        let (cos, sin) = attn.rope_cos_sin(&geom, DType::F32);

        // Identical unrotated q and k vectors at every square; after 2D RoPE,
        // q_i . k_j must depend solely on (x_j - x_i, y_j - y_i).
        let q_vec: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.13).collect();
        let k_vec: Vec<f32> = (0..16).map(|i| (16.0 - i as f32) * 0.11 - 0.7).collect();
        let q_base = Tensor::<4>::from_data(TensorData::new(q_vec, [1, 4, 1, 4]), &dev)
            .expand([1, 4, 25, 4]);
        let k_base = Tensor::<4>::from_data(TensorData::new(k_vec, [1, 4, 1, 4]), &dev)
            .expand([1, 4, 25, 4]);

        let q_rot = apply_rope(q_base, cos.clone(), sin.clone());
        let k_rot = apply_rope(k_base, cos, sin);
        let dots = q_rot
            .matmul(k_rot.swap_dims(2, 3))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let sq = |x: usize, y: usize| y * 5 + x;
        let dot_at = |h: usize, s_i: usize, s_j: usize| dots[(h * 25 + s_i) * 25 + s_j];

        // Compare pairs with identical displacement (dx, dy) across shifted origins.
        for h in 0..4 {
            for (dx, dy) in [(1usize, 0usize), (0, 2), (2, 1), (1, 2)] {
                let ref_dot = dot_at(h, sq(0, 0), sq(dx, dy));
                for ox in 0..(5 - dx) {
                    for oy in 0..(5 - dy) {
                        let d = dot_at(h, sq(ox, oy), sq(ox + dx, oy + dy));
                        assert!(
                            (d - ref_dot).abs() < 1e-5,
                            "head {h} displacement ({dx},{dy}) at ({ox},{oy}): {d} != {ref_dot}"
                        );
                    }
                }
            }
            // Different displacements must produce distinct dot products (non-zero frequencies).
            assert!(
                (dot_at(h, sq(0, 0), sq(1, 0)) - dot_at(h, sq(0, 0), sq(0, 1))).abs() > 1e-4
                    || (dot_at(h, sq(0, 0), sq(1, 0)) - dot_at(h, sq(0, 0), sq(2, 0))).abs() > 1e-4
            );
        }
    }

    #[test]
    fn test_bilinear_policy_head_gather_alignment() {
        let dev = Device::flex();
        let (w, h) = (3usize, 4usize);
        let seq_len = w * h;
        let geom = build_board_geometry(w, h, &dev, DType::F32);
        let all_moves = moves::all_possible_moves(w as i8, h as i8);

        // Set from_to_proj to identity [2, 2] with d_policy = 1, encoding unique square ids
        // so logit(from, to) = from_val * to_val.
        let mut head = BilinearPolicyHead::new(2, 1, &dev);
        head.from_to_proj.weight =
            Param::from_data(TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0], [2, 2]), &dev);
        head.from_to_proj.bias = Some(Param::from_data(
            TensorData::new(vec![0.0f32, 0.0], [2]),
            &dev,
        ));

        // Token s = y * w + x gets feature [from_val(s), to_val(s)] with prime-like factors.
        let mut x_data = Vec::with_capacity(seq_len * 2);
        for s in 0..seq_len {
            x_data.push((s + 1) as f32);
            x_data.push((s + 101) as f32);
        }
        let x = Tensor::<2>::from_data(TensorData::new(x_data, [seq_len, 2]), &dev);
        let logits = head
            .forward(x, 1, seq_len, geom.move_indices)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(logits.len(), all_moves.len());

        for (idx, m) in all_moves.iter().enumerate() {
            let s_from = m.from.y as usize * w + m.from.x as usize;
            let s_to = m.to.y as usize * w + m.to.x as usize;
            let expected = (s_from + 1) as f32 * (s_to + 101) as f32;
            assert!(
                (logits[idx] - expected).abs() < 1e-4,
                "move {m:?} at idx {idx}: got {}, expected {expected}",
                logits[idx]
            );
        }

        // Spot-check a canonical non-square move explicitly.
        let sample = Move {
            from: Coord::new(2, 3),
            to: Coord::new(0, 1),
        };
        let pos = all_moves.iter().position(|m| *m == sample).unwrap();
        assert!((logits[pos] - (12.0 * 104.0)).abs() < 1e-4);
    }

    #[test]
    fn test_transformer_autodiff_gradients_all_params() {
        struct CollectParams(Vec<(ParamId, usize)>);
        impl ModuleVisitor for CollectParams {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0.push((param.id, D));
            }
        }

        let dev = Device::flex().autodiff();
        let cfg = tiny_transformer_config();
        let mut model = Transformer::new(cfg, &dev);

        let mut visited = CollectParams(Vec::new());
        model.visit(&mut visited);
        assert!(!visited.0.is_empty());

        let board_a = BoardSquare::<3, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
            (Coord::new(1, 0), Piece::new(Player::White, Type::Knight)),
        ]);
        let board_b = BoardSquare::<3, 3>::with_pieces(&[
            (Coord::new(1, 1), Piece::new(Player::White, Type::King)),
            (Coord::new(2, 0), Piece::new(Player::Black, Type::King)),
            (Coord::new(0, 2), Piece::new(Player::Black, Type::Rook)),
        ]);
        let mut optim = AdamWConfig::new().init();

        // Run two consecutive steps on the same board size to prove autodiff bypasses
        // RopeCache and updates theta_x/theta_y on every step.
        for step in 0..2 {
            let prev_thetas: Vec<(Vec<f32>, Vec<f32>)> = model
                .blocks
                .iter()
                .map(|b| {
                    (
                        b.attn.theta_x.val().to_data().try_to_vec::<f32>().unwrap(),
                        b.attn.theta_y.val().to_data().try_to_vec::<f32>().unwrap(),
                    )
                })
                .collect();

            let xs = boards_to_tensor([(&board_a, Player::White), (&board_b, Player::Black)], &dev);
            let (ps, vs) = model.forward(xs);
            let loss = ps.square().mean() + vs.square().mean();
            let grads = loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &model);

            if step == 0 {
                for &(id, rank) in &visited.0 {
                    let vals = match rank {
                        1 => grad_params
                            .get::<1>(id)
                            .unwrap_or_else(|| panic!("missing 1D gradient for param {id:?}"))
                            .into_data()
                            .try_to_vec::<f32>()
                            .unwrap(),
                        2 => grad_params
                            .get::<2>(id)
                            .unwrap_or_else(|| panic!("missing 2D gradient for param {id:?}"))
                            .into_data()
                            .try_to_vec::<f32>()
                            .unwrap(),
                        other => panic!("unexpected Transformer param rank {other} for {id:?}"),
                    };
                    assert!(
                        vals.iter().all(|v| v.is_finite()),
                        "non-finite gradient for param {id:?}"
                    );
                }
            }

            for (layer_idx, block) in model.blocks.iter().enumerate() {
                assert!(
                    block.attn.rope_cache.0.lock().unwrap().is_none(),
                    "step {step} layer {layer_idx} must not populate rope_cache under autodiff"
                );
                let gx = grad_params
                    .get::<2>(block.attn.theta_x.id)
                    .unwrap_or_else(|| {
                        panic!("step {step} missing grad for layer {layer_idx} theta_x")
                    })
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let gy = grad_params
                    .get::<2>(block.attn.theta_y.id)
                    .unwrap_or_else(|| {
                        panic!("step {step} missing grad for layer {layer_idx} theta_y")
                    })
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                assert!(gx.iter().all(|v| v.is_finite()) && gx.iter().any(|&v| v.abs() > 0.0));
                assert!(gy.iter().all(|v| v.is_finite()) && gy.iter().any(|&v| v.abs() > 0.0));
            }

            model = optim.step(1e-2, model, grad_params);
            assert_eq!(model.config(), cfg);

            for (layer_idx, (block, (prev_tx, prev_ty))) in
                model.blocks.iter().zip(&prev_thetas).enumerate()
            {
                let cur_tx = block
                    .attn
                    .theta_x
                    .val()
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let cur_ty = block
                    .attn
                    .theta_y
                    .val()
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                assert_ne!(
                    &cur_tx, prev_tx,
                    "step {step} layer {layer_idx} theta_x did not update"
                );
                assert_ne!(
                    &cur_ty, prev_ty,
                    "step {step} layer {layer_idx} theta_y did not update"
                );
            }
        }
    }

    #[test]
    fn test_transformer_rope_cache_reload_invalidation_and_rect_switch() {
        let dev = Device::flex();
        let tf_cfg = tiny_transformer_config();
        let cfg = NNConfig::Transformer(tf_cfg);
        let num_moves = moves::all_possible_moves(6, 6).len();

        let mut model_a = PolicyValueNet::new(6, 6, num_moves, cfg, &dev);
        let model_b = PolicyValueNet::new(6, 6, num_moves, cfg, &dev);
        let mut save_store = BurnpackStore::from_bytes(None);
        model_b.save_into_store(&mut save_store).unwrap();
        let bytes_b = save_store.get_bytes().unwrap();

        let los_alamos = presets::los_alamos();
        let xs = boards_to_tensor([(&los_alamos, Player::White)], &dev);

        // Warm model_a's RoPE cache before reloading model_b's weights in place.
        let (before_reload, _) = model_a.forward_flat(xs.clone());
        let (expected_b, _) = model_b.forward_flat(xs.clone());
        assert_ne!(before_reload, expected_b);

        let mut load_store = BurnpackStore::from_bytes(Some(bytes_b));
        let apply = model_a.load_from_store(&mut load_store).unwrap();
        assert!(apply.unused.is_empty() && apply.missing.is_empty());

        let (after_reload, _) = model_a.forward_flat(xs.clone());
        let (uncached_clone, _) = model_a.clone().forward_flat(xs);
        assert_eq!(after_reload, uncached_clone);
        assert_eq!(after_reload, expected_b);
        assert_ne!(after_reload, before_reload);

        // Switching 3x4 -> 4x3 keeps seq_len == 12; RopeCache must key on (width, height).
        let net = Transformer::new(tf_cfg, &dev);
        let b34 = BoardSquare::<3, 4>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(2, 3), Piece::new(Player::Black, Type::King)),
            (Coord::new(1, 2), Piece::new(Player::White, Type::Knight)),
        ]);
        let b43 = BoardSquare::<4, 3>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(3, 2), Piece::new(Player::Black, Type::King)),
            (Coord::new(2, 1), Piece::new(Player::Black, Type::Rook)),
        ]);
        let xs_34 = boards_to_tensor([(&b34, Player::White)], &dev);
        let xs_43 = boards_to_tensor([(&b43, Player::White)], &dev);

        let (p34_warm, v34_warm) = net.forward(xs_34.clone());
        let (p43_cached, v43_cached) = net.forward(xs_43.clone());
        let (p43_fresh, v43_fresh) = net.clone().forward(xs_43);
        assert_eq!(
            p43_cached.into_data().try_to_vec::<f32>().unwrap(),
            p43_fresh.into_data().try_to_vec::<f32>().unwrap()
        );
        assert_eq!(
            v43_cached.into_data().try_to_vec::<f32>().unwrap(),
            v43_fresh.into_data().try_to_vec::<f32>().unwrap()
        );

        let (p34_again, v34_again) = net.forward(xs_34);
        assert_eq!(
            p34_again.into_data().try_to_vec::<f32>().unwrap(),
            p34_warm.into_data().try_to_vec::<f32>().unwrap()
        );
        assert_eq!(
            v34_again.into_data().try_to_vec::<f32>().unwrap(),
            v34_warm.into_data().try_to_vec::<f32>().unwrap()
        );
    }

    #[test]
    fn test_transformer_bf16_inference_isolation_and_burnpack_keys() {
        struct CollectDTypes(Vec<DType>);
        impl ModuleVisitor for CollectDTypes {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0.push(param.dtype());
            }
        }

        let dev = Device::flex();
        assert_eq!(inference_dtype(&dev), FloatDType::BF16);
        let cfg = NNConfig::Transformer(tiny_transformer_config());
        let num_moves = moves::all_possible_moves(6, 6).len();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                PolicyValueNet::new(6, 6, num_moves + 1, cfg, &dev);
            }))
            .is_err()
        );
        let fp32 = PolicyValueNet::new(6, 6, num_moves, cfg, &dev);
        assert_eq!(fp32.config(), cfg);

        // Burnpack keys must have no outer PolicyValueNet/Transformer wrapper prefix.
        let mut save_store = BurnpackStore::from_bytes(None);
        fp32.save_into_store(&mut save_store).unwrap();
        let bytes = save_store.get_bytes().unwrap();
        let reader = burn::store::burn_pack::Reader::from_bytes(bytes.clone()).unwrap();
        let names = reader.tensor_names();
        assert!(!names.is_empty());
        for name in &names {
            assert!(
                name.starts_with("input_proj.")
                    || name.starts_with("blocks.")
                    || name.starts_with("final_norm.")
                    || name.starts_with("policy_head.")
                    || name.starts_with("value_head."),
                "unexpected tensor key prefix in Transformer burnpack: {name}"
            );
        }
        assert!(names.contains(&"blocks.0.attn_norm.gamma"));
        assert!(names.contains(&"blocks.0.ffn_norm.gamma"));
        assert!(names.contains(&"final_norm.gamma"));
        assert!(names.contains(&"blocks.0.attn.q_proj.weight"));
        assert!(names.contains(&"blocks.0.attn.k_proj.weight"));
        assert!(names.contains(&"blocks.0.attn.v_proj.weight"));
        assert!(names.contains(&"blocks.0.ffn.gate_proj.weight"));
        assert!(names.contains(&"blocks.0.ffn.up_proj.weight"));
        assert!(names.contains(&"policy_head.from_to_proj.weight"));
        assert!(names.contains(&"blocks.0.attn.theta_x"));
        assert!(names.contains(&"blocks.0.attn.theta_y"));

        // Loading into matching Transformer succeeds; loading into ResNet fails closed.
        let mut reloaded = PolicyValueNet::new(6, 6, num_moves, cfg, &dev);
        let mut load_store = BurnpackStore::from_bytes(Some(bytes.clone()));
        let apply = reloaded.load_from_store(&mut load_store).unwrap();
        assert!(apply.unused.is_empty());
        assert!(apply.missing.is_empty());

        let mut resnet = PolicyValueNet::new(6, 6, num_moves, NNConfig::DEFAULT, &dev);
        let mut wrong_store = BurnpackStore::from_bytes(Some(bytes));
        assert!(resnet.load_from_store(&mut wrong_store).is_err());

        // BF16 conversion isolates FP32 weights and matches FP32 outputs within tolerance.
        let bf16 = fp32.to_inference(FloatDType::BF16);
        assert_eq!(bf16.dtype(), DType::BF16);
        let collect_dtypes = |net: &PolicyValueNet| {
            let mut visitor = CollectDTypes(Vec::new());
            net.visit(&mut visitor);
            assert!(!visitor.0.is_empty());
            visitor.0
        };
        assert!(collect_dtypes(&bf16).iter().all(|&d| d == DType::BF16));
        assert!(collect_dtypes(&fp32).iter().all(|&d| d == DType::F32));

        let los_alamos = presets::los_alamos();
        let empty = BoardSquare::<6, 6>::default();
        let items = [(&los_alamos, Player::White), (&empty, Player::Black)];
        let encoded: Vec<EncodedBoard> = items
            .iter()
            .map(|&(board, player)| EncodedBoard::encode(board, player))
            .collect();

        let xs_fp32 = boards_to_tensor(items, &dev);
        let xs_bf16 = boards_to_tensor(items, (&dev, bf16.dtype()));
        let xs_enc_bf16 = encoded_boards_to_tensor(&encoded, 4, (&dev, bf16.dtype()));

        let (fp32_flat, fp32_row_len) = fp32.forward_flat(xs_fp32);
        let (bf16_flat, bf16_row_len) = bf16.forward_flat(xs_bf16);
        let (bf16_enc_flat, bf16_enc_row_len) = bf16.forward_flat(xs_enc_bf16);
        assert_eq!(fp32_row_len, 1 + num_moves);
        assert_eq!(bf16_row_len, fp32_row_len);
        assert_eq!(bf16_enc_row_len, fp32_row_len);
        assert_eq!(bf16_enc_flat.len(), 4 * fp32_row_len);

        for (i, (&want, &got)) in fp32_flat.iter().zip(&bf16_flat).enumerate() {
            assert!(
                want.is_finite() && got.is_finite() && (want - got).abs() <= 5e-2,
                "bf16 mismatch at {i}: fp32={want}, bf16={got}"
            );
        }
        for (i, (&want, &got)) in fp32_flat
            .iter()
            .zip(&bf16_enc_flat[..fp32_flat.len()])
            .enumerate()
        {
            assert!(
                want.is_finite() && got.is_finite() && (want - got).abs() <= 5e-2,
                "bf16 encoded mismatch at {i}: fp32={want}, bf16={got}"
            );
        }
    }

    #[test]
    #[ignore = "requires GPU runtime"]
    fn test_transformer_gpu_smoke() {
        let gpu_dev = ComputeDevice::default().to_burn_device();
        let cpu_dev = ComputeDevice::Cpu.to_burn_device();
        let expected_dtype = inference_dtype(&gpu_dev);
        let cfg = TransformerConfig::new(nz(16), nz(2), nz(4), nz(32), nz(8), nz(16)).unwrap();
        let num_moves_6x6 = moves::all_possible_moves(6, 6).len();

        let cpu_model =
            PolicyValueNet::new(6, 6, num_moves_6x6, NNConfig::Transformer(cfg), &cpu_dev);
        let gpu_model = cpu_model.clone().to_device(&gpu_dev);

        // Copy exact weights via Burnpack bytes to test CPU<->GPU reload & BF16 inference.
        let mut save_store = BurnpackStore::from_bytes(None);
        cpu_model.save_into_store(&mut save_store).unwrap();
        let bytes = save_store.get_bytes().unwrap();
        let mut gpu_loaded =
            PolicyValueNet::new(6, 6, num_moves_6x6, NNConfig::Transformer(cfg), &gpu_dev);
        let mut load_store = BurnpackStore::from_bytes(Some(bytes));
        let apply = gpu_loaded.load_from_store(&mut load_store).unwrap();
        assert!(apply.unused.is_empty() && apply.missing.is_empty());
        let gpu_bf16 = gpu_loaded.to_inference(expected_dtype);

        // Verify both tiny 1x2 and standard 6x6 boards under F32 and BF16 on GPU.
        let b12 = BoardSquare::<1, 2>::with_pieces(&[
            (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
            (Coord::new(0, 1), Piece::new(Player::Black, Type::King)),
        ]);
        let b66 = presets::los_alamos();

        let check_board = |xs_cpu: Tensor<4>, xs_gpu: Tensor<4>, xs_gpu_infer: Tensor<4>| {
            let (cp, cv) = cpu_model.forward(xs_cpu);
            let (gp, gv) = gpu_model.forward(xs_gpu);
            let cp = cp.into_data().try_to_vec::<f32>().unwrap();
            let cv = cv.into_data().try_to_vec::<f32>().unwrap();
            let gp = gp.into_data().try_to_vec::<f32>().unwrap();
            let gv = gv.into_data().try_to_vec::<f32>().unwrap();
            for (a, b) in cp.iter().zip(&gp).chain(cv.iter().zip(&gv)) {
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-3,
                    "F32 GPU parity mismatch: cpu={a}, gpu={b}"
                );
            }

            let (infer_flat, row_len) = gpu_bf16.forward_flat(xs_gpu_infer);
            assert_eq!(row_len, 1 + cp.len());
            let tol = match expected_dtype {
                FloatDType::BF16 => 5e-2,
                _ => 1e-4,
            };
            assert!((cv[0] - infer_flat[0]).abs() <= tol);
            for (a, b) in cp.iter().zip(&infer_flat[1..]) {
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
                    "GPU inference parity mismatch: cpu={a}, gpu_infer={b}"
                );
            }
        };

        check_board(
            boards_to_tensor([(&b12, Player::White)], &cpu_dev),
            boards_to_tensor([(&b12, Player::White)], &gpu_dev),
            boards_to_tensor([(&b12, Player::White)], (&gpu_dev, gpu_bf16.dtype())),
        );
        check_board(
            boards_to_tensor([(&b66, Player::White)], &cpu_dev),
            boards_to_tensor([(&b66, Player::White)], &gpu_dev),
            boards_to_tensor([(&b66, Player::White)], (&gpu_dev, gpu_bf16.dtype())),
        );

        // Verify F32 autodiff backward + optimizer step on GPU.
        let train_dev = gpu_dev.autodiff();
        let train_model = Transformer::new(cfg, &train_dev);
        let xs = boards_to_tensor([(&b66, Player::White), (&b66, Player::Black)], &train_dev);
        let (ps, vs) = train_model.forward(xs);
        let loss = ps.square().mean() + vs.square().mean();
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &train_model);
        let mut optim = AdamWConfig::new().init();
        let updated = optim.step(1e-3, train_model, grads);
        assert_eq!(updated.config(), cfg);
    }

    #[test]
    fn test_rms_norm_f32_bf16_parity_and_zero_row() {
        let dev = Device::flex();
        let gamma = [0.5f32, 1.0, 1.5, 2.0];
        let mut norm = RmsNorm::new(4, &dev);
        assert_eq!(
            norm.gamma.val().to_data().try_to_vec::<f32>().unwrap(),
            vec![1.0; 4]
        );
        norm.gamma = Param::from_data(TensorData::new(gamma.to_vec(), [4]), &dev);

        let rows: [[f32; 4]; 3] = [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, -2.0, 3.0, -4.0],
            [100.0, -200.0, 50.0, 150.0],
        ];
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let expected: Vec<f32> = rows
            .iter()
            .flat_map(|row| {
                let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
                let rms = (mean_sq + RMS_NORM_EPS).sqrt();
                row.iter().zip(gamma).map(move |(&v, g)| (v / rms) * g)
            })
            .collect();

        let x_f32 = Tensor::<2>::from_data(TensorData::new(flat.clone(), [3, 4]), &dev);
        let out_f32 = norm.forward(x_f32);
        assert_eq!(out_f32.dtype(), DType::F32);
        let got_f32 = out_f32.into_data().try_to_vec::<f32>().unwrap();
        for (i, (&want, &got)) in expected.iter().zip(&got_f32).enumerate() {
            assert!(
                got.is_finite() && (want - got).abs() <= 1e-5,
                "f32 mismatch at {i}: expected {want}, got {got}"
            );
        }
        assert_eq!(&got_f32[..4], &[0.0; 4]);

        let bf16_norm = RmsNorm {
            gamma: Param::from_tensor(norm.gamma.val().cast(DType::BF16)),
        };
        let x_bf16 = Tensor::<2>::from_data(TensorData::new(flat, [3, 4]), (&dev, DType::BF16));
        let out_bf16 = bf16_norm.forward(x_bf16);
        assert_eq!(out_bf16.dtype(), DType::BF16);
        let got_bf16 = out_bf16
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (i, (&want, &got)) in got_f32.iter().zip(&got_bf16).enumerate() {
            assert!(
                got.is_finite() && (want - got).abs() <= 2e-2,
                "bf16 mismatch at {i}: f32={want}, bf16={got}"
            );
        }
        assert_eq!(&got_bf16[..4], &[0.0; 4]);
    }
}
