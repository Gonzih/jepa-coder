/// Code-JEPA Model
///
/// Three-network architecture for self-supervised code representation learning:
///
///   Context Encoder (θ, student)   — sees context tokens, receives gradients
///   Target Encoder (θ̄, teacher)    — sees all tokens, EMA-updated, stop_gradient
///   Predictor (φ)                  — bridges context → predicted target embeddings
///
/// Training signal: MSE(predictor_output, target_encoder_output) in latent space
/// No pixel/token reconstruction — purely semantic prediction in embedding space.
///
/// Collapse prevention: EMA creates a "moving target" that requires varied
/// representations to minimize. See research/03-training-dynamics.md.

use burn::module::Param;
use burn::nn::LinearConfig;
use burn::prelude::*;

use crate::model::encoder::{Encoder, EncoderConfig};
use crate::model::transformer::TransformerConfig;

/// Top-level configuration for Code-JEPA
#[derive(Debug, Clone)]
pub struct CodeJepaConfig {
    pub encoder: EncoderConfig,
    pub predictor_embed_dim: usize,
    pub predictor_depth: usize,
    pub ema_tau: f64,
    pub ema_tau_end: f64,
}

impl CodeJepaConfig {
    /// Nano: ~1.4M params, trains on CPU in ~60s for 50 steps
    pub fn nano() -> Self {
        CodeJepaConfig {
            encoder: EncoderConfig::nano(),
            predictor_embed_dim: 48,
            predictor_depth: 2,
            ema_tau: 0.996,
            ema_tau_end: 0.9999,
        }
    }

    /// Micro: ~100K params, for fast tests
    pub fn micro() -> Self {
        CodeJepaConfig {
            encoder: EncoderConfig::micro(),
            predictor_embed_dim: 16,
            predictor_depth: 2,
            ema_tau: 0.996,
            ema_tau_end: 0.9999,
        }
    }

    pub fn embed_dim(&self) -> usize {
        self.encoder.embed_dim
    }

    pub fn seq_len(&self) -> usize {
        self.encoder.seq_len
    }
}

/// The Code-JEPA model — three networks + mask token
#[derive(Module, Debug)]
pub struct CodeJepaModel<B: Backend> {
    /// Student encoder — processes context tokens, updated by gradient
    pub context_encoder: Encoder<B>,
    /// Teacher encoder — processes all tokens, updated by EMA
    pub target_encoder: Encoder<B>,
    /// Predictor — maps context embeddings → target position predictions
    /// Narrower than encoders to prevent shortcut copying
    pub predictor_transformer: burn::nn::Linear<B>, // input projection ctx→pred_dim
    pub predictor_body: crate::model::transformer::Transformer<B>,
    pub predictor_norm: burn::nn::LayerNorm<B>,
    pub predictor_head: burn::nn::Linear<B>, // output projection pred_dim→enc_dim
    /// Learnable mask token: used as placeholder for target positions in predictor
    pub mask_token: Param<Tensor<B, 1>>,
    /// Positional embeddings for predictor (shared with token_embed.pos_embed would
    /// create module aliasing issues — keep separate, same shape)
    pub pred_pos_embed: Param<Tensor<B, 2>>, // [seq_len, pred_dim]
    #[module(skip)]
    pub predictor_embed_dim: usize,
    #[module(skip)]
    pub encoder_embed_dim: usize,
    #[module(skip)]
    pub seq_len: usize,
}

impl CodeJepaConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> CodeJepaModel<B> {
        let enc_dim = self.encoder.embed_dim;
        let pred_dim = self.predictor_embed_dim;
        let seq_len = self.encoder.seq_len;

        let context_encoder: Encoder<B> = self.encoder.clone().init(device);
        let target_encoder: Encoder<B> = self.encoder.clone().init(device);

        // Predictor: narrower transformer
        let predictor_transformer = LinearConfig::new(enc_dim, pred_dim).init(device);

        let pred_body_cfg = TransformerConfig {
            embed_dim: pred_dim,
            depth: self.predictor_depth,
            num_heads: (pred_dim / 16).max(1),
            mlp_ratio: 4,
            dropout: 0.0,
        };
        let predictor_body = pred_body_cfg.init(device);

        let predictor_norm = burn::nn::LayerNormConfig::new(pred_dim).init(device);
        let predictor_head = LinearConfig::new(pred_dim, enc_dim).init(device);

        let mask_token = Param::from_tensor(Tensor::random(
            [pred_dim],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        ));

        let pred_pos_embed = Param::from_tensor(Tensor::random(
            [seq_len, pred_dim],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        ));

        CodeJepaModel {
            context_encoder,
            target_encoder,
            predictor_transformer,
            predictor_body,
            predictor_norm,
            predictor_head,
            mask_token,
            pred_pos_embed,
            predictor_embed_dim: pred_dim,
            encoder_embed_dim: enc_dim,
            seq_len,
        }
    }
}

impl<B: Backend> CodeJepaModel<B> {
    /// Encode context tokens (student path, receives gradients)
    /// tokens: [B, N] full sequence
    /// context_indices: positions not masked
    /// → [B, n_ctx, enc_dim]
    pub fn encode_context(
        &self,
        tokens: Tensor<B, 2, Int>,
        context_indices: &[usize],
    ) -> Tensor<B, 3> {
        self.context_encoder.forward_masked(tokens, context_indices)
    }

    /// Encode all tokens (teacher path, no gradients during EMA update)
    /// → [B, N, enc_dim]
    pub fn encode_target(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.target_encoder.forward_all(tokens)
    }

    /// Predict target embeddings from context embeddings + positional mask tokens.
    ///
    /// Algorithm:
    ///   1. Project context embeddings: enc_dim → pred_dim
    ///   2. Build mask tokens at target positions: mask_token + pred_pos_embed[pos]
    ///   3. Concatenate: [ctx_proj, mask_tokens] → [B, n_ctx+n_tgt, pred_dim]
    ///   4. Run predictor transformer
    ///   5. Slice target positions → project back: pred_dim → enc_dim
    ///
    /// → [B, n_tgt, enc_dim]
    pub fn predict(
        &self,
        context_emb: Tensor<B, 3>,
        target_indices: &[usize],
        _device: &B::Device,
    ) -> Tensor<B, 3> {
        let [batch, n_ctx, _enc_dim] = context_emb.dims();
        let n_tgt = target_indices.len();
        let pred_dim = self.predictor_embed_dim;

        // 1. Project context to predictor dimension: [B, n_ctx, pred_dim]
        let ctx_proj = self.predictor_transformer.forward(context_emb);

        // 2. Build mask tokens with positional info for each target position
        let pos_embed = self.pred_pos_embed.val(); // [seq_len, pred_dim]
        let mask_tok = self.mask_token.val();       // [pred_dim]

        let mut mask_tokens_list = Vec::with_capacity(n_tgt);
        for &tgt_idx in target_indices {
            let pos = pos_embed.clone().slice([tgt_idx..tgt_idx + 1, 0..pred_dim]); // [1, pred_dim]
            let mt = mask_tok.clone().unsqueeze::<2>() + pos; // [1, pred_dim]
            let mt = mt.expand([batch, pred_dim]).unsqueeze_dim(1); // [B, 1, pred_dim]
            mask_tokens_list.push(mt);
        }
        let mask_tokens = Tensor::cat(mask_tokens_list, 1); // [B, n_tgt, pred_dim]

        // 3. Concatenate context + mask tokens
        let predictor_input = Tensor::cat(vec![ctx_proj, mask_tokens], 1); // [B, n_ctx+n_tgt, pred_dim]

        // 4. Predictor transformer
        let pred_out = self.predictor_body.forward(predictor_input);
        let pred_out = self.predictor_norm.forward(pred_out);

        // 5. Slice target positions and project back to enc_dim
        let predicted = pred_out.slice([0..batch, n_ctx..n_ctx + n_tgt, 0..pred_dim]);
        self.predictor_head.forward(predicted) // [B, n_tgt, enc_dim]
    }

    /// Count total parameters across all three networks.
    pub fn param_count(&self) -> usize {
        // Rough: two encoders + predictor
        // Precise count requires iterating module tensors
        let enc_params = encoder_param_count(&self.encoder_embed_dim, &self.context_encoder);
        enc_params * 2 + predictor_param_count(self.predictor_embed_dim, self.encoder_embed_dim)
    }
}

fn encoder_param_count<B: Backend>(embed_dim: &usize, _enc: &Encoder<B>) -> usize {
    // Approximate: embedding + pos_embed + depth*block_params + norm + opt_proj
    // This is a rough estimate for display purposes
    let d = *embed_dim;
    let vocab_embed = 128 * d;
    let pos_embed = 128 * d;
    let per_block = 4 * d * d + 2 * d * 4 * d + 4 * d; // attn + mlp + norms
    let blocks = 6 * per_block;
    let final_norm = 2 * d;
    vocab_embed + pos_embed + blocks + final_norm
}

fn predictor_param_count(pred_dim: usize, enc_dim: usize) -> usize {
    let proj_in = enc_dim * pred_dim;
    let per_block = 4 * pred_dim * pred_dim + 2 * pred_dim * 4 * pred_dim + 4 * pred_dim;
    let blocks = 2 * per_block;
    let proj_out = pred_dim * enc_dim;
    let mask_tok = pred_dim;
    let pos_embed = 128 * pred_dim;
    proj_in + blocks + proj_out + mask_tok + pos_embed
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    fn micro_model() -> (CodeJepaModel<B>, <B as Backend>::Device) {
        let device: <B as Backend>::Device = Default::default();
        let model = CodeJepaConfig::micro().init(&device);
        (model, device)
    }

    #[test]
    fn test_encode_context_shape() {
        let (model, device) = micro_model();
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([2, 32], &device);
        let ctx_idx: Vec<usize> = (0..24).collect();
        let out = model.encode_context(tokens, &ctx_idx);
        assert_eq!(out.dims(), [2, 24, 32]); // micro embed_dim=32
    }

    #[test]
    fn test_encode_target_shape() {
        let (model, device) = micro_model();
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([2, 32], &device);
        let out = model.encode_target(tokens);
        assert_eq!(out.dims(), [2, 32, 32]);
    }

    #[test]
    fn test_predict_shape() {
        let (model, device) = micro_model();
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([2, 32], &device);
        let ctx_idx: Vec<usize> = (0..24).collect();
        let tgt_idx: Vec<usize> = (24..32).collect();

        let ctx_emb = model.encode_context(tokens, &ctx_idx);
        let predicted = model.predict(ctx_emb, &tgt_idx, &device);
        // [B, n_tgt, enc_dim]
        assert_eq!(predicted.dims(), [2, 8, 32]);
    }

    #[test]
    fn test_full_forward_loss() {
        use crate::train::loss::jepa_loss;

        let (model, device) = micro_model();
        let tokens: Tensor<B, 2, Int> = Tensor::zeros([1, 32], &device);
        let ctx_idx: Vec<usize> = (0..24).collect();
        let tgt_idx: Vec<usize> = (24..32).collect();

        // Student path
        let ctx_emb = model.encode_context(tokens.clone(), &ctx_idx);
        // Teacher path
        let target_all = model.encode_target(tokens);
        let target_emb = Encoder::<B>::select_target_embeddings(target_all, &tgt_idx);
        // Predictor
        let predicted = model.predict(ctx_emb, &tgt_idx, &device);
        // Loss
        let loss = jepa_loss(predicted, target_emb);
        let loss_val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!(loss_val > 0.0, "loss should be positive");
        assert!(loss_val.is_finite(), "loss should be finite");
    }
}
