# jepa-coder

**Code-JEPA**: Joint Embedding Predictive Architecture for code representation learning.

Sequel to [feral-jepa](https://github.com/Gonzih/feral-jepa) (image JEPA) — same architecture, code tokens instead of image patches.

Pure Rust. CPU-native. No Python, no CUDA, no C++ deps. Trains and demos in seconds.

---

## What Is Code-JEPA?

Self-supervised representation learning for code. No labels. No token prediction. No pixel reconstruction.

The model learns by predicting **representations** of masked code spans from surrounding context.

```
Code: "fn compute(x: i32) -> i32 { x + ██████ }"
                                         ↑
                         predictor must predict the embedding
                         of this masked span from context
```

Three networks:
- **Context Encoder** (student, θ): sees visible tokens, receives gradients
- **Target Encoder** (teacher, θ̄): sees all tokens, EMA-updated, no gradients
- **Predictor** (φ): maps context embeddings → predicted target embeddings

Loss: `MSE(predictor_output, target_encoder_output)` — entirely in latent space.

---

## Architecture

```
Tokenizer:        char-level ASCII, vocab=128
Sequence length:  128 tokens (~3-5 lines of code)

Context Encoder:  embed_dim=96, depth=6, heads=6, mlp_ratio=4  → ~690K params
Target Encoder:   identical, EMA-updated (τ: 0.996 → 0.9999)   → ~690K params
Predictor:        embed_dim=48, depth=2                          → ~71K params

Total:            ~1.45M params
```

Span masking (1D analog of I-JEPA's block masking):
- 2 contiguous spans per sequence
- Span length: geometric distribution, mean ~12 tokens (~10-25% of sequence)
- Minimum context: 64 tokens always visible

---

## Quick Start

```bash
# Demo training (~30s on CPU)
cargo run -- train --demo

# Visualize span masking on code snippets
cargo run -- mask-demo

# Architecture breakdown + param counts
cargo run -- info

# Show synthetic dataset samples
cargo run -- generate --n 10

# Full training (200 steps, 1000 samples)
cargo run -- train --steps 200 --samples 1000
```

## Run Tests

```bash
cargo test   # 44 tests, all passing
```

---

## Demo Output

```
$ cargo run -- train --demo

Starting Code-JEPA training demo...

  Step    1/50 | Loss: 1.388145 | ctx:112 tgt: 16 | mask:12.5% | τ:0.9960
  Step   11/50 | Loss: 1.392947 | ctx:113 tgt: 15 | mask:11.7% | τ:0.9964
  Step   21/50 | Loss: 1.391912 | ctx:118 tgt: 10 | mask:7.8% | τ:0.9975
  Step   31/50 | Loss: 1.317176 | ctx: 74 tgt: 54 | mask:42.2% | τ:0.9987
  Step   41/50 | Loss: 1.372559 | ctx:118 tgt: 10 | mask:7.8% | τ:0.9996
  Step   50/50 | Loss: 1.340891 | ctx: 92 tgt: 36 | mask:28.1% | τ:0.9999

  Loss curve (50 steps):
    1.4113 ┐
         │...█...
         │ ...
    1.3172 ┘
  First: 1.388145  Last: 1.340891  ↓ 3.40% decrease
```

---

## From Image JEPA → Code JEPA

One substitution, everything else identical:

| feral-jepa (images) | jepa-coder (code) |
|---|---|
| `PatchEmbed`: image → 2D patches | `TokenEmbed`: chars → 1D token sequence |
| 2D block masking (rectangular) | 1D span masking (contiguous range) |
| `ViT` encoder | `Encoder` (same transformer) |
| `SyntheticDataset` (colored rectangles etc.) | `SyntheticCodeDataset` (Rust snippets) |

Shared components (identical code):
- `MultiHeadAttention`
- `TransformerBlock` / `Transformer`
- `EmaScheduler`
- `jepa_loss` (MSE/L1/cosine all implemented)

---

## Source Structure

```
src/
  model/
    token_embed.rs    # char-level tokenization + learned positional embeddings
    attention.rs      # multi-head self-attention
    transformer.rs    # pre-norm transformer block + stack
    encoder.rs        # full sequence encoder (forward_all / forward_masked)
    jepa.rs           # CodeJepaModel: context + target + predictor

  train/
    masking.rs        # 1D span masking engine
    ema.rs            # EMA scheduler (cosine τ schedule)
    loss.rs           # MSE / L1 / cosine / huber losses
    trainer.rs        # demo training loop + visualizations

  data/
    synthetic.rs      # synthetic Rust code generator (8 pattern types)
    mod.rs            # token tensor utilities

  demo/
    visualize.rs      # ASCII visualizations + architecture info

research/
  01-jepa-architecture.md      # architecture deep-dive + data flow
  02-implementation-decisions.md  # why Rust, char-level, span masking
  03-training-dynamics.md      # collapse prevention, EMA math, learning curriculum
  04-code-jepa-vs-llm.md       # Code-JEPA vs language models
```

---

## Collapse Prevention

The EMA mechanism prevents representation collapse without contrastive negatives:

1. Context encoder collapses → `f(x) = constant c`
2. Predictor output → `constant p`
3. Target encoder still varies (`EMA of past encoder states ≠ constant`)
4. `MSE(p, target(x)) > 0` for most inputs
5. → Encoder is incentivized to produce varied, informative representations

See `research/03-training-dynamics.md` for the full argument.

---

## Synthetic Dataset

8 code pattern types, generated procedurally (zero external data):

```rust
// Pattern 0: for loops
let mut acc = 7;
for i in 0..42 {
    acc += i * 3;
}

// Pattern 1: function definitions
fn compute(x: i32, y: f32) -> i32 {
    let result = x + y * 5;
    result
}

// Pattern 5: match expressions
let result = match n {
    3 => 17,
    7 => 42,
    _ => 0,
};
```

All 8 types: for loops, functions, variable chains, conditionals, structs, match, impl blocks, closures.

---

## Dependencies

```toml
burn = "0.16"           # ML framework (NdArray backend = pure Rust)
burn-ndarray = "0.16"   # CPU-only backend, no native deps
rand = "0.8"            # masking + data generation
clap = "4"              # CLI
serde_json = "1"        # serialization
```

No Python. No CUDA. No libtorch. `cargo build` is the entire setup.

---

## Relation to feral-jepa

Built on [feral-jepa](https://github.com/Gonzih/feral-jepa) — the image JEPA implementation that proved the mechanism works at 1.1M params on CPU.

jepa-coder takes the same architecture and asks: what if the input wasn't image patches but code tokens? One substitution (PatchEmbed → TokenEmbed, 2D masking → 1D masking) and the full JEPA mechanism transfers.

---

## References

- [I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (Assran et al., 2023)
- [SpanBERT: Improving Pre-training by Representing and Predicting Spans](https://arxiv.org/abs/1907.10529) (Joshi et al., 2020)
- [LLM-JEPA: Learning Text Representations Using JEPA](https://arxiv.org/abs/2509.14252) (Huang et al., 2025)
- [VICReg: Variance-Invariance-Covariance Regularization](https://arxiv.org/abs/2105.04906) (Bardes et al., 2021)
- [feral-jepa: CPU-trainable JEPA for images](https://github.com/Gonzih/feral-jepa)

---

## License

MIT
