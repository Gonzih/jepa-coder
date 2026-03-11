/// Multi-Head Self-Attention
///
/// Standard transformer attention — encoder-only, no causal masking.
/// Identical to feral-jepa's image attention module; operates on
/// [B, N, D] tensors regardless of whether N is patches or code tokens.
///
/// Q = x · W_q,  K = x · W_k,  V = x · W_v
/// scores = QKᵀ / sqrt(d_k)
/// attn = softmax(scores)
/// out = attn · V → concat heads → linear projection

use burn::prelude::*;
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};

#[derive(Config, Debug)]
pub struct MultiHeadAttentionConfig {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct MultiHeadAttention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    out_proj: Linear<B>,
    dropout: Dropout,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl MultiHeadAttentionConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> MultiHeadAttention<B> {
        assert!(
            self.embed_dim % self.num_heads == 0,
            "embed_dim ({}) must be divisible by num_heads ({})",
            self.embed_dim,
            self.num_heads
        );
        let head_dim = self.embed_dim / self.num_heads;
        let scale = (head_dim as f32).sqrt().recip();
        MultiHeadAttention {
            q_proj: LinearConfig::new(self.embed_dim, self.embed_dim).init(device),
            k_proj: LinearConfig::new(self.embed_dim, self.embed_dim).init(device),
            v_proj: LinearConfig::new(self.embed_dim, self.embed_dim).init(device),
            out_proj: LinearConfig::new(self.embed_dim, self.embed_dim).init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            num_heads: self.num_heads,
            head_dim,
            scale,
        }
    }
}

impl<B: Backend> MultiHeadAttention<B> {
    /// Input:  [B, N, embed_dim]
    /// Output: [B, N, embed_dim]
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, n, _] = x.dims();
        let h = self.num_heads;
        let d = self.head_dim;

        let q = self.q_proj.forward(x.clone());
        let k = self.k_proj.forward(x.clone());
        let v = self.v_proj.forward(x);

        // [B, N, E] → [B, h, N, d]
        let q = q.reshape([b, n, h, d]).permute([0, 2, 1, 3]);
        let k = k.reshape([b, n, h, d]).permute([0, 2, 1, 3]);
        let v = v.reshape([b, n, h, d]).permute([0, 2, 1, 3]);

        // scores: [B, h, N, N]
        let k_t = k.permute([0, 1, 3, 2]);
        let scores = q.matmul(k_t) * self.scale;
        let attn = burn::tensor::activation::softmax(scores, 3);
        let attn = self.dropout.forward(attn);

        // weighted sum: [B, h, N, d] → [B, N, E]
        let out = attn.matmul(v);
        let out = out.permute([0, 2, 1, 3]).reshape([b, n, h * d]);
        self.out_proj.forward(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    #[test]
    fn test_attention_shape() {
        let device = Default::default();
        let mha: MultiHeadAttention<B> = MultiHeadAttentionConfig {
            embed_dim: 96,
            num_heads: 6,
            dropout: 0.0,
        }
        .init(&device);
        let x = Tensor::zeros([2, 128, 96], &device);
        let out = mha.forward(x);
        assert_eq!(out.dims(), [2, 128, 96]);
    }

    #[test]
    fn test_attention_small_seq() {
        let device = Default::default();
        let mha: MultiHeadAttention<B> = MultiHeadAttentionConfig {
            embed_dim: 64,
            num_heads: 4,
            dropout: 0.0,
        }
        .init(&device);
        // 10 context tokens
        let x = Tensor::ones([1, 10, 64], &device);
        let out = mha.forward(x);
        assert_eq!(out.dims(), [1, 10, 64]);
    }
}
