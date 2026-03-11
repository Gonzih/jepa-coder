# Code-JEPA Architecture

## What is JEPA?

Joint Embedding Predictive Architecture (LeCun, 2022). The core idea:

> Instead of predicting pixels/tokens from context, predict **representations** of masked regions from context representations.

This forces the model to learn semantic structure rather than low-level details.

## The Three-Network Design

```
Code tokens: [t₀, t₁, t₂, ..., t₁₂₇]
                     ↓
              Span Masking Engine
              /                   \
     Context tokens            Target spans
   [t₀...t₃₁, t₄₈...t₁₂₇]    [t₃₂...t₄₇]
              ↓                     ↓ (stop_gradient)
    Context Encoder (θ)     Target Encoder (θ̄)
    [receives gradients]    [EMA-updated, frozen]
              ↓                     ↓
   ctx_emb [B, n_ctx, D]    target_emb [B, n_tgt, D]
              ↓
    + mask_tokens at target positions
              ↓
        Predictor (φ)
              ↓
   predicted_emb [B, n_tgt, D]
              ↓
         MSE Loss
         ↓       ↓
    predicted  target
```

## From Image JEPA → Code JEPA

The translation is direct. One substitution, everything else identical:

| I-JEPA (images) | Code-JEPA (code) |
|---|---|
| `PatchEmbed`: image → 2D grid of patches | `TokenEmbed`: chars → 1D token sequence |
| 2D block masking: rectangular grid region | 1D span masking: contiguous token span |
| ViT encoder on patches | Transformer encoder on tokens |
| target: image patches → patch embeddings | target: tokens → token embeddings |
| positional embedding: (row, col) | positional embedding: token index |

The transformer, EMA, predictor, and loss are **bit-for-bit identical**.

## Architecture Details

### TokenEmbed

```rust
TokenEmbed {
    embedding: Embedding[128, 96]   // char → dense vector
    pos_embed: Param[128, 96]       // learned position signal
}

forward(tokens: [B, N]) → [B, N, 96]:
    x = embedding.forward(tokens)  // lookup
    x = x + pos_embed              // positional signal
```

Character-level ASCII tokenization:
- Vocabulary: 128 characters (printable ASCII + control)
- No tokenizer training needed (fixed vocab)
- Sequences of 128 chars ≈ 3-5 lines of code

### Context Encoder

```
TransformerEncoder(embed_dim=96, depth=6, heads=6, mlp_ratio=4)

Per block (pre-norm):
    x = x + Attention(LayerNorm(x))   // MHA with residual
    x = x + MLP(LayerNorm(x))          // GELU MLP with residual
    MLP: Linear(96→384) → GELU → Linear(384→96)
```

Only processes context tokens (not masked spans). Receives gradients.

### Target Encoder

Identical architecture to context encoder. Updated by EMA, no gradients.

```
θ̄ ← τ·θ̄ + (1-τ)·θ    τ = 0.996 → 0.9999 (cosine)
```

Processes **all** tokens. Its output at masked positions = ground truth for loss.

### Predictor

```
Linear(96→48)                      // compress context to pred_dim
+ TransformerEncoder(48, depth=2)  // reason about context + targets
+ Linear(48→96)                    // project back to encoder dim

Input:  [context_emb_proj | mask_tokens_at_target_positions]
        mask_token[i] = learnable_mask_tok + pred_pos_embed[target_i]

Output: predicted embeddings at target positions
```

Narrower than encoder (48 vs 96) to prevent shortcut copying.

### Span Masking

```
SpanMaskConfig:
    num_spans: 2
    span_len: Geometric(p=0.2) * 3.0  # mean ≈ 12 tokens
    span_len range: [4, 32]
    min_context: 64 tokens (50% visible)

Target: union of all span positions (sorted)
Context: complement of target (all non-masked positions)
```

SpanBERT (Joshi et al., 2020) showed span masking outperforms random token masking for language understanding. JEPA applies this in latent space — stronger signal.

## Parameter Count (nano config)

```
Token embedding:     128 × 96 = 12,288
Positional embed:    128 × 96 = 12,288

Per encoder block (embed=96):
    Attention Q,K,V,O: 4 × 96² = 36,864
    MLP fc1+fc2:       96×384 + 384×96 = 73,728
    LayerNorms (2×):   ~384
    Block total: ~111K

Context encoder (6 blocks): ~666K + embeds ≈ 690K
Target encoder: ~690K

Predictor:
    proj_in:  96×48 = 4,608
    2 blocks: ~28K each = 56K
    proj_out: 48×96 = 4,608
    mask_tok: 48
    pos_emb:  128×48 = 6,144
    Total: ~71K

Grand total: ~1.45M params
```

Trainable on CPU in minutes. Demo runs in ~30 seconds.

## Data Flow (one training step)

```python
# Pseudocode
tokens = dataset.sample_batch(B=8)       # [8, 128] char indices

mask = sample_span_mask(config)
# mask.context_indices: e.g. [0..31, 48..127]
# mask.target_indices:  e.g. [32..47]

# Student path
ctx_emb = context_encoder.forward_masked(tokens, mask.context_indices)
# → [8, 96, 96]

# Teacher path (stop_gradient — just don't call backward on this)
with torch.no_grad():  # or just don't backprop through target_encoder
    target_all = target_encoder.forward_all(tokens)   # [8, 128, 96]
    target_emb = target_all[:, mask.target_indices]   # [8, 16, 96]

# Predictor
mask_tokens = mask_token + pred_pos_embed[mask.target_indices]  # [16, 48]
pred_input = cat([project(ctx_emb), mask_tokens])               # [8, 112, 48]
predicted = predictor(pred_input)[:, 96:]  # target slice        # [8, 16, 96]

# Loss (in embedding space — no token reconstruction)
loss = MSE(predicted, target_emb)

# Update
loss.backward()
optimizer.step()   # update context_encoder + predictor
EMA_update(target_encoder, context_encoder, tau)
```

## Relation to feral-jepa

This codebase is the direct sequel to [feral-jepa](https://github.com/Gonzih/feral-jepa):

- `feral-jepa`: JEPA for images (PatchEmbed + 2D block masking)
- `jepa-coder`: JEPA for code (TokenEmbed + 1D span masking)

Shared components (identical code):
- `MultiHeadAttention`
- `TransformerBlock` / `Transformer`
- `EmaScheduler`
- `jepa_loss` (MSE/L1/cosine)

Replaced components:
- `PatchEmbed` → `TokenEmbed`
- `ViT.forward_masked` → `Encoder.forward_masked`
- `MaskConfig` + `sample_block` → `SpanMaskConfig` + `sample_span_mask`
- `SyntheticDataset` (image generator) → `SyntheticCodeDataset` (code generator)
