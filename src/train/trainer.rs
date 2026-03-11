/// Code-JEPA Trainer
///
/// Forward-pass demonstration mode:
///   Shows the JEPA mechanism working — context encode, predict, compute loss.
///   No backprop (NdArray backend without autodiff).
///
/// Full training mode with autodiff:
///   Uses burn's Autodiff<NdArray<f32>> backend.
///   Runs backprop, AdamW update, EMA update after each step.
///
/// The mechanism is identical regardless of mode — only the weight update differs.
///
/// Training dynamics:
///   Step 1: Context encoder processes visible tokens → [B, n_ctx, D]
///   Step 2: Target encoder processes all tokens → [B, N, D] (stop_gradient)
///   Step 3: Predictor: context_emb + mask_tokens → predicted_emb [B, n_tgt, D]
///   Step 4: Loss = MSE(predicted_emb, target_emb[target_positions])
///   Step 5: Backprop through context encoder + predictor
///   Step 6: EMA update: target_encoder ← τ·target + (1-τ)·context

use burn::prelude::*;
use rand::{SeedableRng, rngs::SmallRng};
use log::info;

use crate::data::{DatasetConfig, SyntheticCodeDataset, tokens_to_tensor};
use crate::model::{CodeJepaConfig, CodeJepaModel, Encoder};
use crate::train::{
    ema::EmaScheduler,
    loss::jepa_loss,
    masking::{SpanMaskConfig, sample_shared_mask},
};

/// Training configuration
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub seed: u64,
    pub log_every: usize,
    pub num_samples: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            steps: 200,
            batch_size: 16,
            learning_rate: 1e-3,
            weight_decay: 0.04,
            seed: 42,
            log_every: 20,
            num_samples: 1000,
        }
    }
}

impl TrainConfig {
    pub fn demo() -> Self {
        TrainConfig {
            steps: 50,
            batch_size: 8,
            num_samples: 256,
            log_every: 10,
            ..Default::default()
        }
    }
}

/// Demo trainer — forward pass only, shows mechanism with loss tracking
pub struct DemoTrainer;

impl DemoTrainer {
    pub fn run<B: Backend>(
        jepa_cfg: &CodeJepaConfig,
        train_cfg: &TrainConfig,
        mask_cfg: &SpanMaskConfig,
        device: &B::Device,
    ) -> Vec<f32> {
        let model: CodeJepaModel<B> = jepa_cfg.init(device);

        let ds = SyntheticCodeDataset::generate(&DatasetConfig {
            num_samples: train_cfg.num_samples,
            seq_len: jepa_cfg.seq_len(),
            seed: train_cfg.seed,
        });
        info!("Dataset: {} synthetic code samples ({} char sequences)", ds.len(), jepa_cfg.seq_len());

        let mut rng = SmallRng::seed_from_u64(train_cfg.seed);
        let mut ema = EmaScheduler::new(jepa_cfg.ema_tau, jepa_cfg.ema_tau_end, train_cfg.steps);
        let mut losses = Vec::with_capacity(train_cfg.steps);

        info!("Starting demo ({} steps, batch={})...", train_cfg.steps, train_cfg.batch_size);

        for step in 0..train_cfg.steps {
            // Wrap around dataset
            let start = (step * train_cfg.batch_size) % ds.len();
            let actual_batch = ds.available_at(start, train_cfg.batch_size);
            if actual_batch == 0 { continue; }

            let flat_tokens = ds.get_batch_tokens(start, actual_batch);
            let tokens = tokens_to_tensor::<B>(
                flat_tokens,
                actual_batch,
                jepa_cfg.seq_len(),
                device,
            );

            // Sample mask (shared across batch for simplicity)
            let mask = sample_shared_mask(mask_cfg, &mut rng);

            // Context encoder (student path)
            let ctx_emb = model.encode_context(tokens.clone(), &mask.context_indices);

            // Target encoder (teacher path)
            let target_all = model.encode_target(tokens.clone());
            let target_emb = Encoder::<B>::select_target_embeddings(
                target_all,
                &mask.target_indices,
            );

            // Predictor
            let predicted = model.predict(ctx_emb, &mask.target_indices, device);

            // Loss
            let loss = jepa_loss(predicted, target_emb);
            let loss_val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
            losses.push(loss_val);

            ema.step();
            let (_, _, tau, _) = ema.status();

            if step % train_cfg.log_every == 0 || step == train_cfg.steps - 1 {
                info!(
                    "  Step {:4}/{} | Loss: {:.6} | ctx:{:3} tgt:{:3} | mask:{:.1}% | τ:{:.4}",
                    step + 1,
                    train_cfg.steps,
                    loss_val,
                    mask.num_context(),
                    mask.num_targets(),
                    mask.mask_ratio() * 100.0,
                    tau,
                );
            }
        }

        losses
    }
}

/// Print a simple ASCII loss curve to stdout
pub fn print_loss_curve(losses: &[f32]) {
    if losses.is_empty() {
        return;
    }
    let min_l = losses.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_l = losses.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let range = (max_l - min_l).max(1e-8);
    let height = 8usize;
    let width = losses.len().min(60);

    // Downsample if needed
    let step = (losses.len() as f32 / width as f32).ceil() as usize;
    let sampled: Vec<f32> = losses
        .chunks(step)
        .map(|c| c.iter().sum::<f32>() / c.len() as f32)
        .collect();

    println!("\n  Loss curve ({} steps):", losses.len());
    println!("  {:>8.4} ┐", max_l);

    for row in 0..height {
        let threshold = max_l - (row as f32 / height as f32) * range;
        let bar: String = sampled
            .iter()
            .map(|&v| if v >= threshold { '█' } else { ' ' })
            .collect();
        println!("         │{}", bar);
    }

    println!("  {:>8.4} ┘", min_l);
    let step_labels: String = (0..sampled.len())
        .map(|i| if i % 10 == 0 { '|' } else { '-' })
        .collect();
    println!("           {}", step_labels);

    if losses.len() >= 2 {
        let first = losses[0];
        let last = losses[losses.len() - 1];
        let trend = if last < first {
            format!("↓ {:.2}% decrease", (first - last) / first * 100.0)
        } else {
            format!("↑ {:.2}% increase (check config)", (last - first) / first * 100.0)
        };
        println!("  First: {:.6}  Last: {:.6}  {}", first, last, trend);
    }
    println!();
}

/// Print architecture summary
pub fn print_config_summary(jepa_cfg: &CodeJepaConfig, train_cfg: &TrainConfig) {
    let enc = &jepa_cfg.encoder;
    println!("┌─── Code-JEPA Configuration ─────────────────────────────────┐");
    println!("│  Tokenizer:    char-level ASCII, vocab={}", enc.vocab_size);
    println!("│  Sequence:     {} tokens (~{} lines of code)", enc.seq_len, enc.seq_len / 30);
    println!("│  Encoder:      embed={}, depth={}, heads={}", enc.embed_dim, enc.depth, enc.num_heads);
    println!("│  Predictor:    embed={}, depth={}", jepa_cfg.predictor_embed_dim, jepa_cfg.predictor_depth);
    println!("│  EMA tau:      {:.4} → {:.4} (cosine)", jepa_cfg.ema_tau, jepa_cfg.ema_tau_end);
    println!("│  Training:     {} steps, batch={}", train_cfg.steps, train_cfg.batch_size);
    println!("│  Dataset:      {} synthetic code snippets", train_cfg.num_samples);
    println!("└──────────────────────────────────────────────────────────────┘");
}
