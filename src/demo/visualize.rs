/// Visualization utilities for Code-JEPA demos

use crate::train::masking::{SpanMaskConfig, sample_shared_mask, visualize_mask};
use rand::{SeedableRng, rngs::SmallRng};

pub fn print_banner() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║            Code-JEPA: Joint Embedding Predictive             ║");
    println!("║              Architecture for Code Representation            ║");
    println!("║                                                              ║");
    println!("║   Context Encoder → Predictor → Target Encoder              ║");
    println!("║   Prediction in latent space. No token reconstruction.       ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
}

/// Show masked code snippets with ASCII visualization
pub fn run_mask_demo() {
    println!("═══ Span Masking Demo ══════════════════════════════════════════");
    println!();
    println!("Code-JEPA masks contiguous spans of tokens in the sequence.");
    println!("Context encoder sees VISIBLE tokens. Predictor must predict");
    println!("what the target encoder sees at MASKED positions.");
    println!();
    println!("Visualization: visible tokens shown as-is, masked shown as █");
    println!();

    let snippets = [
        ("For loop",
         "for i in 0..10 {\n    acc += i * 2;\n}\n"),
        ("Function def",
         "fn compute(x: i32, y: i32) -> i32 {\n    x + y * 3\n}\n"),
        ("Variable chain",
         "let a = 5;\nlet b = a + 3;\nlet c = b * 2;\n"),
        ("Conditional",
         "let x = 42;\nlet y = if x > 10 { x * 2 } else { 0 };\n"),
        ("Match expression",
         "let result = match n {\n    0 => \"zero\",\n    1 => \"one\",\n    _ => \"many\",\n};\n"),
    ];

    let config = SpanMaskConfig::default_128();
    let mut rng = SmallRng::seed_from_u64(12345);

    for (label, code) in &snippets {
        println!("── {} ────────────────────────────────────────────────────────", label);
        println!("Original:");
        print!("  {}", code);
        println!();

        let mask = sample_shared_mask(&config, &mut rng);
        let viz = visualize_mask(code, &mask);
        println!("After span masking ({:.0}% masked):", mask.mask_ratio() * 100.0);
        print!("  ");
        for (i, c) in viz.chars().enumerate() {
            print!("{}", c);
            if c == '\n' && i < viz.len() - 1 {
                print!("  ");
            }
        }
        println!();
        println!(
            "  [context: {} tokens, targets: {} tokens]",
            mask.num_context(),
            mask.num_targets()
        );
        println!();
    }

    println!("═══ Key insight ════════════════════════════════════════════════");
    println!();
    println!("The predictor sees context embeddings and mask token positions.");
    println!("It knows WHERE to predict (positional embedding in mask token).");
    println!("It must learn WHAT to predict from the code structure context.");
    println!();
    println!("Predicting a function body from its signature requires learning:");
    println!("  - Variable scope and type patterns");
    println!("  - Arithmetic and control flow structure");
    println!("  - Indentation and syntax conventions");
    println!();
    println!("This happens in EMBEDDING SPACE — not token prediction.");
    println!("MSE(predicted_emb, target_emb) is the only training signal.");
}

/// Show architecture info
pub fn print_architecture_info() {
    use crate::model::CodeJepaConfig;
    let cfg = CodeJepaConfig::nano();

    println!("═══ Code-JEPA Architecture ═════════════════════════════════════");
    println!();
    println!("Tokenizer");
    println!("  Type:          Character-level ASCII");
    println!("  Vocab size:    {} (printable ASCII)", crate::model::VOCAB_SIZE);
    println!("  Sequence len:  {} chars ≈ 3-5 lines of code", crate::model::MAX_SEQ_LEN);
    println!();
    println!("Context Encoder (student — receives gradients)");
    println!("  embed_dim:     {}", cfg.encoder.embed_dim);
    println!("  depth:         {}", cfg.encoder.depth);
    println!("  num_heads:     {}", cfg.encoder.num_heads);
    println!("  mlp_ratio:     {}", cfg.encoder.mlp_ratio);
    println!("  Input:         visible tokens only (context mask applied)");
    println!("  Output:        [B, n_ctx, {}]", cfg.encoder.embed_dim);
    println!();
    println!("Target Encoder (teacher — EMA updated, no gradients)");
    println!("  Architecture:  identical to context encoder");
    println!("  Update rule:   θ̄ ← {:.4}·θ̄ + {:.4}·θ (tau → {:.4})", cfg.ema_tau, 1.0 - cfg.ema_tau, cfg.ema_tau_end);
    println!("  Input:         ALL tokens");
    println!("  Output:        [B, N, {}] (select target positions)", cfg.encoder.embed_dim);
    println!();
    println!("Predictor (bridges context → target)");
    println!("  embed_dim:     {} (narrower than encoder to prevent shortcut)", cfg.predictor_embed_dim);
    println!("  depth:         {}", cfg.predictor_depth);
    println!("  Input:         [context_emb | mask_tokens_at_target_positions]");
    println!("  Output:        [B, n_tgt, {}] (projected back to enc_dim)", cfg.encoder.embed_dim);
    println!();
    println!("Loss: MSE(predicted_embeddings, target_embeddings)");
    println!("  Entirely in latent embedding space");
    println!("  NO token reconstruction — semantic prediction only");
    println!();
    println!("Collapse Prevention");
    println!("  EMA asymmetry: target ≠ context (moving target)");
    println!("  If encoder collapses to constant c:");
    println!("    predictor output = constant p");
    println!("    target(x) = varies across different code inputs");
    println!("    loss = MSE(p, target(x)) = non-zero");
    println!("  → encoder MUST produce informative, varied representations");
    println!();
    println!("Parameter Count (approximate)");
    let enc_d = cfg.encoder.embed_dim;
    let vocab_emb = 128 * enc_d;
    let pos_emb = 128 * enc_d;
    let per_block = 4 * enc_d * enc_d + 2 * enc_d * 4 * enc_d;
    let encoder_params = vocab_emb + pos_emb + cfg.encoder.depth * per_block;
    let pred_d = cfg.predictor_embed_dim;
    let pred_params = enc_d * pred_d + cfg.predictor_depth * (4 * pred_d * pred_d + 2 * pred_d * 4 * pred_d) + pred_d * enc_d;
    let total = 2 * encoder_params + pred_params;
    println!("  Context encoder: ~{}K params", encoder_params / 1000);
    println!("  Target encoder:  ~{}K params (identical)", encoder_params / 1000);
    println!("  Predictor:       ~{}K params", pred_params / 1000);
    println!("  Total:           ~{}K params (~{:.1}M)", total / 1000, total as f32 / 1e6);
    println!();
    println!("CPU Training Estimate");
    println!("  Forward pass:  ~10-50ms per step (batch=8)");
    println!("  Demo (50 steps): ~5-30 seconds on modern CPU");
}

