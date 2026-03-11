/// Code-JEPA: Joint Embedding Predictive Architecture for Code
///
/// Self-supervised representation learning for code sequences.
/// No labels. No token reconstruction. Pure prediction in latent space.
///
/// Architecture:
///   Context Encoder (θ)  → processes visible tokens → student path
///   Target Encoder (θ̄)   → processes all tokens, EMA updated → teacher path
///   Predictor (φ)        → context embeddings → predicted target embeddings
///
/// Loss: MSE(predictor_output, target_encoder_output) in embedding space
///
/// Built on feral-jepa (https://github.com/Gonzih/feral-jepa) — the image JEPA.
/// This codebase adapts the architecture from 2D image patches to 1D code tokens.
///
/// Usage:
///   jepa-coder train              # train on synthetic code data
///   jepa-coder train --demo       # quick 50-step demo (~30s on CPU)
///   jepa-coder mask-demo          # visualize span masking on code snippets
///   jepa-coder info               # architecture breakdown + param count
///   jepa-coder generate           # show synthetic code dataset samples

mod model;
mod data;
mod train;
mod demo;

use clap::{Parser, Subcommand};
use burn_ndarray::NdArray;

type B = NdArray<f32>;

#[derive(Parser)]
#[command(name = "jepa-coder")]
#[command(version = "0.1.0")]
#[command(about = "Code-JEPA: CPU-trainable Joint Embedding Predictive Architecture for code")]
#[command(long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Train Code-JEPA on synthetic code snippets
    Train {
        /// Quick demo mode (50 steps, 256 samples, ~30s on CPU)
        #[arg(long)]
        demo: bool,

        /// Number of training steps
        #[arg(long, default_value = "200")]
        steps: usize,

        /// Number of synthetic code samples to generate
        #[arg(long, default_value = "1000")]
        samples: usize,

        /// Batch size (number of code snippets per step)
        #[arg(long, default_value = "16")]
        batch: usize,

        /// Learning rate (for future full training mode)
        #[arg(long, default_value = "0.001")]
        lr: f64,

        /// Loss function: mse, l1, cosine
        #[arg(long, default_value = "mse")]
        loss: String,
    },

    /// Visualize span masking on sample code snippets
    MaskDemo,

    /// Show architecture info and parameter counts
    Info,

    /// Show samples from the synthetic code dataset
    Generate {
        /// Number of samples to show
        #[arg(long, default_value = "8")]
        n: usize,
    },
}

fn main() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info")
    ).init();

    let cli = Cli::parse();
    demo::print_banner();

    match cli.command {
        Commands::Train { demo, steps, samples, batch, lr: _, loss: _ } => {
            let (jepa_cfg, train_cfg) = if demo {
                println!("Quick demo mode (50 steps, 256 samples)");
                println!("Full training: --steps 200 --samples 1000\n");
                (
                    model::CodeJepaConfig::nano(),
                    train::TrainConfig::demo(),
                )
            } else {
                let mut tc = train::TrainConfig::default();
                tc.steps = steps;
                tc.num_samples = samples;
                tc.batch_size = batch;
                (model::CodeJepaConfig::nano(), tc)
            };

            train::print_config_summary(&jepa_cfg, &train_cfg);
            println!();

            let mask_cfg = train::SpanMaskConfig::default_128();
            let device: <B as burn::prelude::Backend>::Device = Default::default();

            println!("Starting Code-JEPA training demo...\n");
            let losses = train::DemoTrainer::run::<B>(&jepa_cfg, &train_cfg, &mask_cfg, &device);

            train::print_loss_curve(&losses);

            println!("═══ What just happened ══════════════════════════════════════════");
            println!();
            println!("1. Generated {} synthetic Rust code snippets", train_cfg.num_samples);
            println!("2. Tokenized as character-level ASCII (vocab=128)");
            println!("3. Each step:");
            println!("   a. Sampled span mask: ~15-25% of tokens hidden");
            println!("   b. Context encoder: processes visible tokens → embeddings");
            println!("   c. Target encoder (EMA): processes ALL tokens → embeddings");
            println!("   d. Predictor: context_emb + mask_tokens → predicted_emb");
            println!("   e. Loss = MSE(predicted_emb, target_emb[hidden positions])");
            println!();
            println!("Full training would use burn's Autodiff backend to backpropagate");
            println!("through context encoder + predictor, then EMA-update target encoder.");
            println!();
            println!("The emerging representations capture code structure, token co-");
            println!("occurrence patterns, and syntactic relationships — without labels.");
        }

        Commands::MaskDemo => {
            demo::visualize::run_mask_demo();
        }

        Commands::Info => {
            demo::visualize::print_architecture_info();
        }

        Commands::Generate { n } => {
            use data::{DatasetConfig, SyntheticCodeDataset};
            println!("═══ Synthetic Code Dataset Samples ═════════════════════════════");
            println!();
            let config = DatasetConfig {
                num_samples: n * 8,
                seq_len: model::MAX_SEQ_LEN,
                seed: 42,
            };
            let ds = SyntheticCodeDataset::generate(&config);
            println!("Generated {} samples. Showing {}:\n", ds.len(), n);
            ds.print_samples(n);
            println!();
            println!("Each sample is tokenized to {} char-level tokens.", model::MAX_SEQ_LEN);
            println!("Vocabulary: {} printable ASCII characters.", model::VOCAB_SIZE);
            println!("Patterns: for-loops, functions, variable chains, conditionals,");
            println!("          structs, match expressions, impl blocks, closures.");
        }
    }
}
