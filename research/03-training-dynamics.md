# Training Dynamics

## The Collapse Problem

Self-supervised learning without contrastive negatives faces one fundamental risk:
**representation collapse**.

The encoder could learn `f(x) = constant c` for all inputs. Then:
- Predictor output = `p(c, target_positions) = constant p`
- Loss = `MSE(p, target(x))` = ... but what is `target(x)`?

This is where EMA saves everything.

## Why EMA Prevents Collapse

### The argument

If context_encoder collapses to constant `c`:
- `predictor(c, pos) = constant p` (predictor has no signal)
- `target_encoder(x) = g(x)` — varies because target_encoder is an **exponentially weighted average of past context_encoder states**

At any finite training time, the target encoder has parameters from *earlier* training steps when the encoder wasn't collapsed. So `g(x)` is not constant — it reflects the encoder's history.

Therefore:
```
loss = MSE(p, g(x)) > 0  for most x
```

The only global minimum of the loss is when the predictor can perfectly predict what the target encoder outputs. This requires the context encoder to produce varied, informative representations.

### Why random noise doesn't work

If `f(x) = random noise`, then `predictor(noise, pos) = garbage`. The loss would be high because the predictor can't use random noise to predict anything.

The EMA mechanism creates a **moving target** — it's always slightly ahead of where the context encoder currently is, incentivizing the context encoder to produce representations that the predictor can use to chase the target.

### Math

```
θ̄(t) = τ·θ̄(t-1) + (1-τ)·θ(t)

τ = τ_start + (τ_end - τ_start) · (1 - cos(π·t/T)) / 2

For τ_start=0.996, τ_end=0.9999, T=200 steps:
    t=0:   τ = 0.996  (target tracks student relatively quickly)
    t=100: τ = 0.9979 (target barely moves)
    t=200: τ = 0.9999 (target effectively frozen)
```

Early training: lower τ means target tracks student faster → easier learning signal.
Late training: higher τ means target is very stable → fine-grained refinement.

The cosine schedule is monotonically increasing. Proven in unit tests.

## Why No Contrastive Negatives?

Contrastive methods (SimCLR, MoCo, BYOL) require negative examples to prevent collapse.
JEPA's EMA alone is sufficient because:

1. Stop-gradient on target + EMA creates asymmetry
2. MSE in latent space has a unique minimum only when representations are informative
3. The predictor's bottleneck (48 < 96) prevents trivial solutions

This means:
- No need for large batch sizes (negatives need large batches)
- No data augmentation required
- Simpler implementation
- Works on small datasets (the 256-sample demo)

## Loss Curve Behavior

Expected training behavior with full backprop:

```
Steps 1-10:   Loss ≈ 1.3-1.5 (random initialization, predictor outputting noise)
Steps 10-50:  Loss decreases as encoder learns structure
Steps 50-100: Loss 0.8-1.1 (encoder capturing token patterns)
Steps 100+:   Slow decrease, representations refining
```

In demo mode (no backprop), loss fluctuates based on mask difficulty:
- Easy mask (few targets): lower loss
- Hard mask (many targets, small context): higher loss

This is expected and visible in the ASCII loss curve.

## What the Encoder Learns

Without labels, the encoder must learn to produce representations that allow
the predictor to fill in masked code spans. This implies learning:

**Level 1: Lexical patterns**
- Token co-occurrence (e.g., `fn` followed by identifier and `(`)
- Bracket matching patterns
- Keyword sequences

**Level 2: Syntactic structure**
- Variable scope (a variable used after its declaration)
- Indentation patterns as structure signals
- Return type / function body relationship

**Level 3: Semantic structure** (requires more training)
- Variable type and usage consistency
- Control flow implications
- Expression evaluation patterns

The representations are most useful when:
1. Used as features for downstream tasks (code completion, search, clustering)
2. Fine-tuned on labeled data with a small amount of labeled examples
3. Used as initialization for larger models

## Span Masking Curriculum (Future)

Span difficulty affects what the model learns:

```
Easy:  mask a single short span (5 tokens), large context (120 tokens)
       → model learns local token patterns

Medium: mask 2 spans (15 tokens each), context (100 tokens)
        → model learns clause/expression structure

Hard:  mask 40% of sequence in 3 spans
       → model learns long-range dependencies, function-level structure
```

A curriculum that starts easy and progressively increases mask difficulty
would produce richer representations. Not implemented in demo, but the
`SpanMaskConfig` parameters make this trivial to configure.

## VICReg vs EMA (When to Switch)

Use VICReg if you observe:
1. Loss collapses to near-zero but representations are constant (variance → 0)
2. All dimensions of the embedding collapse to the same value (check covariance)

Add VICReg terms:
```
loss = MSE(predicted, target)
     + λ₁ · variance_loss(embeddings)    # force std ≥ 1 per dimension
     + λ₂ · covariance_loss(embeddings)  # decorrelate dimensions
```

For the demo scale, EMA is sufficient. VICReg becomes important at:
- Large embed_dim (high risk of covariance collapse)
- Very long training (EMA target drifts too slowly)
- No batch diversity (same code patterns repeated)
