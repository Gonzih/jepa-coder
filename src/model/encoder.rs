/// Code Sequence Encoder
///
/// Analogous to ViT in feral-jepa, but for token sequences instead of image patches.
///
/// Architecture:
///   TokenEmbed [B, N] → [B, N, D]
///   Transformer (depth blocks of MHA + MLP)
///   LayerNorm
///   Optional linear projection → [B, N, out_dim]
///
/// Two forward modes:
///   forward_all:    process all N tokens → [B, N, D]   (target encoder)
///   forward_masked: process subset of tokens → [B, n_ctx, D]  (context encoder)

use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;

use crate::model::token_embed::{select_tokens, TokenEmbed, TokenEmbedConfig, MAX_SEQ_LEN, VOCAB_SIZE};
use crate::model::transformer::{Transformer, TransformerConfig};

#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub vocab_size: usize,
    pub seq_len: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_ratio: usize,
    pub dropout: f64,
    pub output_dim: Option<usize>,
}

impl EncoderConfig {
    /// Nano config: ~420K params per encoder, CPU-trainable in seconds
    pub fn nano() -> Self {
        EncoderConfig {
            vocab_size: VOCAB_SIZE,
            seq_len: MAX_SEQ_LEN,
            embed_dim: 96,
            depth: 6,
            num_heads: 6,
            mlp_ratio: 4,
            dropout: 0.0,
            output_dim: None,
        }
    }

    /// Micro config for fast unit tests
    pub fn micro() -> Self {
        EncoderConfig {
            vocab_size: VOCAB_SIZE,
            seq_len: 32,
            embed_dim: 32,
            depth: 2,
            num_heads: 4,
            mlp_ratio: 4,
            dropout: 0.0,
            output_dim: None,
        }
    }

    pub fn with_output_dim(mut self, dim: usize) -> Self {
        self.output_dim = Some(dim);
        self
    }
}

#[derive(Module, Debug)]
pub struct Encoder<B: Backend> {
    pub token_embed: TokenEmbed<B>,
    pub transformer: Transformer<B>,
    pub norm: LayerNorm<B>,
    pub proj: Option<Linear<B>>,
    #[module(skip)]
    pub seq_len: usize,
    #[module(skip)]
    pub embed_dim: usize,
}

impl EncoderConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Encoder<B> {
        let token_embed = TokenEmbedConfig {
            vocab_size: self.vocab_size,
            seq_len: self.seq_len,
            embed_dim: self.embed_dim,
        }
        .init(device);

        let transformer = TransformerConfig {
            embed_dim: self.embed_dim,
            depth: self.depth,
            num_heads: self.num_heads,
            mlp_ratio: self.mlp_ratio,
            dropout: self.dropout,
        }
        .init(device);

        let norm = LayerNormConfig::new(self.embed_dim).init(device);

        let proj = self.output_dim.map(|out| {
            LinearConfig::new(self.embed_dim, out).init(device)
        });

        Encoder {
            token_embed,
            transformer,
            norm,
            proj,
            seq_len: self.seq_len,
            embed_dim: self.embed_dim,
        }
    }
}

impl<B: Backend> Encoder<B> {
    /// Forward on ALL tokens: [B, N] → [B, N, D]
    pub fn forward_all(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let x = self.token_embed.forward(tokens);
        let x = self.transformer.forward(x);
        let x = self.norm.forward(x);
        match &self.proj {
            Some(p) => p.forward(x),
            None => x,
        }
    }

    /// Forward on masked subset: [B, N] → [B, n_ctx, D]
    pub fn forward_masked(&self, tokens: Tensor<B, 2, Int>, indices: &[usize]) -> Tensor<B, 3> {
        let x = self.token_embed.forward_masked(tokens, indices);
        let x = self.transformer.forward(x);
        let x = self.norm.forward(x);
        match &self.proj {
            Some(p) => p.forward(x),
            None => x,
        }
    }

    /// Select target embeddings from full encoder output.
    /// embeddings: [B, N, D] (from forward_all)
    /// target_indices: positions to extract
    /// → [B, n_tgt, D]
    pub fn select_target_embeddings(
        embeddings: Tensor<B, 3>,
        target_indices: &[usize],
    ) -> Tensor<B, 3> {
        let [batch, _n, embed_dim] = embeddings.dims();
        let n_tgt = target_indices.len();
        select_tokens(embeddings, target_indices, batch, n_tgt, embed_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    #[test]
    fn test_encoder_forward_all() {
        let device: <B as Backend>::Device = Default::default();
        let enc: Encoder<B> = EncoderConfig::micro().init(&device);
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([2, 32], &device);
        let out = enc.forward_all(tokens);
        assert_eq!(out.dims(), [2, 32, 32]);
    }

    #[test]
    fn test_encoder_forward_masked() {
        let device: <B as Backend>::Device = Default::default();
        let enc: Encoder<B> = EncoderConfig::micro().init(&device);
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([2, 32], &device);
        let indices: Vec<usize> = (0..24).collect(); // 24 context tokens
        let out = enc.forward_masked(tokens, &indices);
        assert_eq!(out.dims(), [2, 24, 32]);
    }

    #[test]
    fn test_select_target_embeddings() {
        let device: <B as Backend>::Device = Default::default();
        let enc: Encoder<B> = EncoderConfig::micro().init(&device);
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([1, 32], &device);
        let all_emb = enc.forward_all(tokens);
        let target_indices: Vec<usize> = (24..32).collect(); // 8 target positions
        let tgt = Encoder::<B>::select_target_embeddings(all_emb, &target_indices);
        assert_eq!(tgt.dims(), [1, 8, 32]);
    }

    #[test]
    fn test_encoder_with_projection() {
        let device: <B as Backend>::Device = Default::default();
        let cfg = EncoderConfig::micro().with_output_dim(16);
        let enc: Encoder<B> = cfg.init(&device);
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([1, 32], &device);
        let out = enc.forward_all(tokens);
        assert_eq!(out.dims(), [1, 32, 16]);
    }
}
