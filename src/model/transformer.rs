/// Transformer Block and Stack
///
/// Pre-norm architecture (more stable than post-norm at small scale):
///   x = x + Attention(LayerNorm(x))
///   x = x + MLP(LayerNorm(x))
///
/// MLP: Linear(D → 4D) → GELU → Linear(4D → D)
///
/// Operates on [B, N, D] — identical for image patches and code tokens.

use burn::nn::{Dropout, DropoutConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;

use crate::model::attention::{MultiHeadAttention, MultiHeadAttentionConfig};

#[derive(Config, Debug)]
pub struct TransformerBlockConfig {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub mlp_ratio: usize,
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct TransformerBlock<B: Backend> {
    norm1: LayerNorm<B>,
    attn: MultiHeadAttention<B>,
    norm2: LayerNorm<B>,
    mlp_fc1: Linear<B>,
    mlp_fc2: Linear<B>,
    mlp_act: Gelu,
    dropout: Dropout,
}

impl TransformerBlockConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> TransformerBlock<B> {
        let hidden = self.embed_dim * self.mlp_ratio;
        TransformerBlock {
            norm1: LayerNormConfig::new(self.embed_dim).init(device),
            attn: MultiHeadAttentionConfig {
                embed_dim: self.embed_dim,
                num_heads: self.num_heads,
                dropout: self.dropout,
            }
            .init(device),
            norm2: LayerNormConfig::new(self.embed_dim).init(device),
            mlp_fc1: LinearConfig::new(self.embed_dim, hidden).init(device),
            mlp_fc2: LinearConfig::new(hidden, self.embed_dim).init(device),
            mlp_act: Gelu::new(),
            dropout: DropoutConfig::new(self.dropout).init(),
        }
    }
}

impl<B: Backend> TransformerBlock<B> {
    /// Input/output: [B, N, embed_dim]
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        // Attention sublayer
        let residual = x.clone();
        let x = self.norm1.forward(x);
        let x = self.attn.forward(x);
        let x = self.dropout.forward(x) + residual;

        // MLP sublayer
        let residual = x.clone();
        let x = self.norm2.forward(x);
        let x = self.mlp_fc1.forward(x);
        let x = self.mlp_act.forward(x);
        let x = self.mlp_fc2.forward(x);
        let x = self.dropout.forward(x) + residual;

        x
    }
}

#[derive(Config, Debug)]
pub struct TransformerConfig {
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_ratio: usize,
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct Transformer<B: Backend> {
    pub blocks: Vec<TransformerBlock<B>>,
}

impl TransformerConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Transformer<B> {
        let block_cfg = TransformerBlockConfig {
            embed_dim: self.embed_dim,
            num_heads: self.num_heads,
            mlp_ratio: self.mlp_ratio,
            dropout: self.dropout,
        };
        let blocks = (0..self.depth).map(|_| block_cfg.init(device)).collect();
        Transformer { blocks }
    }
}

impl<B: Backend> Transformer<B> {
    pub fn forward(&self, mut x: Tensor<B, 3>) -> Tensor<B, 3> {
        for block in &self.blocks {
            x = block.forward(x);
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    #[test]
    fn test_block_shape_code_seq() {
        let device = Default::default();
        let block: TransformerBlock<B> = TransformerBlockConfig {
            embed_dim: 96,
            num_heads: 6,
            mlp_ratio: 4,
            dropout: 0.0,
        }
        .init(&device);
        // Code sequence: batch=4, seq_len=128, embed_dim=96
        let x = Tensor::ones([4, 128, 96], &device);
        let out = block.forward(x);
        assert_eq!(out.dims(), [4, 128, 96]);
    }

    #[test]
    fn test_transformer_stack() {
        let device = Default::default();
        let t: Transformer<B> = TransformerConfig {
            embed_dim: 96,
            depth: 6,
            num_heads: 6,
            mlp_ratio: 4,
            dropout: 0.0,
        }
        .init(&device);
        let x = Tensor::zeros([2, 64, 96], &device);
        let out = t.forward(x);
        assert_eq!(out.dims(), [2, 64, 96]);
    }

    #[test]
    fn test_transformer_residual_not_zero() {
        // Identity inputs + non-zero weights → output should differ from zeros
        let device = Default::default();
        let t: Transformer<B> = TransformerConfig {
            embed_dim: 32,
            depth: 2,
            num_heads: 4,
            mlp_ratio: 4,
            dropout: 0.0,
        }
        .init(&device);
        let x = Tensor::ones([1, 16, 32], &device);
        let out = t.forward(x.clone());
        // Output should not be all-ones (transformer modifies it)
        let out_data: Vec<f32> = out.into_data().to_vec().unwrap();
        let is_all_ones = out_data.iter().all(|&v| (v - 1.0).abs() < 1e-6);
        assert!(!is_all_ones, "transformer output should differ from all-ones input");
    }
}
