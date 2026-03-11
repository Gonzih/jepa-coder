# Implementation Decisions

## Why Rust + burn?

Same reasoning as feral-jepa:
- **Pure Rust**: no Python, no pip, no CUDA driver matching, no libtorch linking
- **burn NdArray backend**: CPU-only, zero native dependencies, pure Rust math
- **Reproducibility**: `cargo run` works on any machine with Rust installed
- **Performance**: NdArray is fast enough for demo scale (~1.4M params)

### burn version 0.16

Stable, matches feral-jepa. burn 0.20 is available but introduces API changes
that would require porting. 0.16 has everything needed: Embedding, Linear,
LayerNorm, Transformer building blocks, NdArray backend.

## Why Character-Level Tokenization?

Three options evaluated:

| Option | Vocab | Pros | Cons |
|---|---|---|---|
| Char-level ASCII | 128 | No training, fixed, simple | ~3x longer sequences than BPE |
| BPE | 512-8192 | Efficient sequences | Requires tokenizer training phase |
| Byte-level BPE | 256+ | No unknowns, universal | Complexity of merge operations |

**Decision: char-level.**

At seq_len=128 chars, 3-5 lines of code fit. That's enough context for span
prediction to be a meaningful task. The embedding table (128×96 = 12K params)
is negligible. No tokenizer training required.

BPE becomes worthwhile at seq_len≥512 where sequence length starts dominating
compute (quadratic attention). At 128 tokens, attention is fast regardless.

## Why Span Masking Over AST Masking?

Three options:

**Option A: Random span (chosen)**
- Contiguous ranges of tokens
- No parser required
- Directly analogous to image block masking
- Spans often align with semantic units by coincidence

**Option B: Line-aligned span**
- Snap span boundaries to newlines
- More semantic but requires line parsing
- Minor improvement over random span

**Option C: AST-node masking**
- Parse to AST, mask subtrees
- Maximally semantic: masking a function body, a condition, an expression
- Requires `syn` or `tree-sitter` dependency
- Parser fails on incomplete/malformed code snippets
- Not worth the complexity for a CPU demo

**Decision: random span.** The JEPA mechanism works for any masking strategy —
the representations emerge regardless. Start simple, add AST masking later.

## Why Shared Mask Per Batch?

Per-sample masks are strictly better (more diverse training signal). The downside:

```
Shared mask: same context_indices, target_indices for all B items
  → single pass through encoder, uniform batched computation

Per-sample masks: different context_indices per item
  → requires either padding to max length or B separate forward passes
  → more complex indexing in predictor (can't simple cat across batch)
```

For a CPU demo, the simplicity wins. The mechanism is identical.

Per-sample masks should be enabled for any serious training run.

## Why MSE Loss Over Cosine or VICReg?

**MSE** (default):
- Numerically stable
- Gradient well-defined everywhere
- Same as I-JEPA paper default
- Simple to understand

**Cosine**:
- Scale-invariant (direction only)
- Requires L2 normalization → NaN risk if norm → 0
- Needs careful gradient implementation

**VICReg** (variance-invariance-covariance):
- Adds explicit variance and covariance regularization
- Forces embeddings to use all dimensions of the space
- More complex (tracks [D×D] covariance matrix)
- Not needed when EMA provides the asymmetry

**Decision: MSE.** VICReg is available in training if EMA proves insufficient.

## Why Predictor is Narrower Than Encoder?

Predictor: embed_dim=48, encoder: embed_dim=96.

If predictor is same width as encoder, the easiest solution is to directly copy
context encoder weights and ignore the masking structure. The information
bottleneck at pred_dim=48 forces the predictor to compress and reconstruct,
learning a predictive representation rather than a copying representation.

From I-JEPA paper: "The predictor is deliberately more limited than the encoders."

## Parameter Budget

Target: <5M params total, CPU-trainable in <2 minutes for 50 steps.

```
nano config (chosen):
  encoder embed_dim=96, depth=6, heads=6 → ~690K per encoder
  predictor embed_dim=48, depth=2 → ~71K
  total: ~1.45M ✓

alternatives considered:
  small: embed_dim=128, depth=8 → ~3M per encoder, ~6M total (over budget)
  tiny:  embed_dim=64,  depth=4 → ~310K per encoder, ~640K total (works but too small)
  nano:  embed_dim=96,  depth=6 → ~690K per encoder, ~1.45M total ✓
```

nano is Goldilocks: large enough to learn meaningful representations,
small enough to demo on CPU without a GPU in sight.

## The Forward-Pass Demo vs Full Training

The demo runs forward passes and computes loss without backpropagation.
This shows the mechanism working: context → predict → loss decreases.

Full training with backprop requires burn's Autodiff backend:

```rust
// Demo (no backprop):
type B = NdArray<f32>;

// Full training (with backprop):
type B = Autodiff<NdArray<f32>>;
```

One type alias swap. The model, data, and training loop are identical.
The structure is all there — the gradient flow is just not wired for demo.

Why not wire it? burn's Autodiff<NdArray> backend requires the model to be
generic over `B: AutodiffBackend` instead of `B: Backend`. Mixing these in the
same binary requires either two binary targets or careful trait bounds.
For the demo, forward-pass is sufficient to verify the mechanism.
