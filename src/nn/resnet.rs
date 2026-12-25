use super::NUM_PLANES;
use super::config::ResNetConfig;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation;
use burn::tensor::{DType, Device, Tensor};
use std::num::NonZeroUsize;

#[derive(Module, Debug)]
pub(super) struct ConvBn {
    conv: Conv2d,
    pub(super) batch_norm: BatchNorm,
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
pub(super) struct NNBody {
    pub(super) input_block: ConvBn,
    res_blocks: Vec<ResBlock>,
}

impl NNBody {
    fn new(config: ResNetConfig, device: &Device) -> Self {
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

    fn forward(&self, xs: Tensor<4>) -> Tensor<4> {
        let mut x = activation::relu(self.input_block.forward(xs));
        for block in &self.res_blocks {
            x = block.forward(x);
        }
        x
    }
}

#[derive(Module, Debug)]
struct NNValueHead {
    conv_block: ConvBn,
    lin1: Linear,
    lin2: Linear,
}

impl NNValueHead {
    fn new(input_width: usize, input_height: usize, config: ResNetConfig, device: &Device) -> Self {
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

    fn forward(&self, xs: Tensor<4>) -> Tensor<1> {
        let batch_size = xs.dims()[0];
        let x = activation::relu(self.conv_block.forward(xs));
        let x = x.flatten::<2>(1, 3);
        let x = activation::relu(self.lin1.forward(x));
        let x = activation::tanh(self.lin2.forward(x));
        x.reshape([batch_size])
    }
}

#[derive(Module, Debug)]
struct NNPolicyHead {
    conv_block: ConvBn,
    lin: Linear,
}

impl NNPolicyHead {
    fn new(
        input_width: usize,
        input_height: usize,
        num_outputs: usize,
        config: ResNetConfig,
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

    fn forward(&self, xs: Tensor<4>) -> Tensor<2> {
        let x = activation::relu(self.conv_block.forward(xs));
        let x = x.flatten::<2>(1, 3);
        self.lin.forward(x)
    }
}

#[derive(Module, Debug)]
pub(super) struct ResNet {
    pub(super) body: NNBody,
    policy_head: NNPolicyHead,
    value_head: NNValueHead,
}

impl ResNet {
    pub(super) fn new(
        input_width: usize,
        input_height: usize,
        num_policy_outputs: usize,
        config: ResNetConfig,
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

    pub(super) fn config(&self) -> ResNetConfig {
        ResNetConfig {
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

    pub(super) fn dtype(&self) -> DType {
        self.body.input_block.conv.weight.dtype()
    }

    pub(super) fn forward(&self, xs: Tensor<4>) -> (Tensor<2>, Tensor<1>) {
        let bt = self.body.forward(xs);
        let ps = self.policy_head.forward(bt.clone());
        let vs = self.value_head.forward(bt);
        (ps, vs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Param;
    use burn::tensor::TensorData;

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
