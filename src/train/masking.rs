/// Span Masking Engine for Code-JEPA
///
/// Image JEPA uses 2D block masking on a patch grid.
/// Code-JEPA uses 1D span masking on a token sequence — the direct analog.
///
/// Key insight: contiguous spans in code correspond to semantic units:
///   - A function body
///   - A variable declaration
///   - An expression
///   - An import block
///
/// The encoder must predict these from surrounding context, learning to
/// understand code structure, variable relationships, and syntax patterns.
///
/// SpanBERT showed span masking outperforms random token masking for
/// language understanding. JEPA applies this in latent space, not token space.
///
/// Masking strategy:
///   1. Sample N spans with geometric-distributed lengths (~mean 15% of seq)
///   2. Ensure minimum context (50% of tokens always visible)
///   3. Context = all positions NOT in any span
///   4. Target = all positions in spans (union, sorted)

use rand::Rng;

/// A span mask for one code sequence
#[derive(Debug, Clone)]
pub struct SpanMask {
    /// Token positions visible to context encoder (sorted)
    pub context_indices: Vec<usize>,
    /// Token positions to predict (sorted)
    pub target_indices: Vec<usize>,
    /// Full sequence length
    pub seq_len: usize,
}

impl SpanMask {
    pub fn num_context(&self) -> usize {
        self.context_indices.len()
    }
    pub fn num_targets(&self) -> usize {
        self.target_indices.len()
    }
    pub fn mask_ratio(&self) -> f32 {
        self.num_targets() as f32 / self.seq_len as f32
    }
}

/// Configuration for span masking
#[derive(Debug, Clone)]
pub struct SpanMaskConfig {
    pub seq_len: usize,
    /// Number of contiguous spans to mask as targets
    pub num_spans: usize,
    /// Geometric distribution parameter for span length.
    /// Expected span length ≈ 1/p - 1 (geometric) scaled by span_len_scale.
    pub span_geom_p: f32,
    /// Multiplicative scale on raw geometric sample (tunes mean length)
    pub span_len_scale: f32,
    /// Minimum span length (in tokens)
    pub min_span_len: usize,
    /// Maximum span length (in tokens)
    pub max_span_len: usize,
    /// Minimum number of context tokens (prevents degenerate all-masked case)
    pub min_context_tokens: usize,
}

impl SpanMaskConfig {
    /// Default config for seq_len=128
    /// Targets: ~15-25% of tokens (19-32 tokens)
    /// Context: ≥64 tokens always visible
    pub fn default_128() -> Self {
        SpanMaskConfig {
            seq_len: 128,
            num_spans: 2,
            span_geom_p: 0.2,
            span_len_scale: 3.0,
            min_span_len: 4,
            max_span_len: 32,
            min_context_tokens: 64,
        }
    }

    /// Config for shorter micro sequences (seq_len=32)
    pub fn micro() -> Self {
        SpanMaskConfig {
            seq_len: 32,
            num_spans: 1,
            span_geom_p: 0.3,
            span_len_scale: 2.0,
            min_span_len: 2,
            max_span_len: 10,
            min_context_tokens: 16,
        }
    }
}

/// Sample a span mask for one sequence.
///
/// Steps:
///   1. For each span: sample geometric length, random start
///   2. Union all target positions
///   3. Trim if min_context violated
///   4. Context = complement
pub fn sample_span_mask<R: Rng>(config: &SpanMaskConfig, rng: &mut R) -> SpanMask {
    let seq_len = config.seq_len;
    let mut target_set = std::collections::HashSet::new();

    for _ in 0..config.num_spans {
        // Sample span length via geometric distribution
        let raw_len = sample_geometric_len(config, rng);

        if raw_len == 0 || raw_len > seq_len {
            continue;
        }

        // Random start position (uniform)
        let max_start = seq_len.saturating_sub(raw_len);
        let start = if max_start > 0 {
            rng.gen_range(0..max_start)
        } else {
            0
        };

        // Add all positions in this span
        for pos in start..start + raw_len {
            target_set.insert(pos);
        }
    }

    // Enforce minimum context: trim target set if needed
    let max_targets = seq_len - config.min_context_tokens;
    while target_set.len() > max_targets {
        // Remove from the end (arbitrary but deterministic-ish)
        let last = *target_set.iter().max().unwrap();
        target_set.remove(&last);
    }

    // Ensure at least some targets (otherwise training step is trivial)
    let min_targets = config.min_span_len;
    if target_set.len() < min_targets && seq_len > config.min_context_tokens + min_targets {
        // Force at least one span at a random position
        let start = rng.gen_range(0..seq_len - min_targets);
        for pos in start..start + min_targets {
            target_set.insert(pos);
        }
    }

    let target_indices: Vec<usize> = {
        let mut v: Vec<usize> = target_set.into_iter().collect();
        v.sort();
        v
    };

    let target_check: std::collections::HashSet<_> = target_indices.iter().cloned().collect();
    let context_indices: Vec<usize> = (0..seq_len)
        .filter(|i| !target_check.contains(i))
        .collect();

    SpanMask {
        context_indices,
        target_indices,
        seq_len,
    }
}

/// Sample a span length from a geometric distribution, scaled and clamped.
///
/// Geometric(p): P(X=k) = (1-p)^(k-1) * p
/// Expected value: 1/p
/// With scale=3.0, p=0.2: expected raw ≈ 5, scaled ≈ 15 tokens (~12% of 128)
fn sample_geometric_len<R: Rng>(config: &SpanMaskConfig, rng: &mut R) -> usize {
    // Sample geometric by counting Bernoulli trials until success
    let mut len = 0usize;
    let max_iters = 200;
    for _ in 0..max_iters {
        len += 1;
        if rng.gen::<f32>() < config.span_geom_p {
            break;
        }
    }
    let scaled = (len as f32 * config.span_len_scale) as usize;
    scaled.clamp(config.min_span_len, config.max_span_len)
}

/// Sample the same mask for all items in a batch (simpler, matches feral-jepa approach).
/// Per-sample masks are strictly better for training diversity but require
/// careful indexing in the predictor. Start simple.
pub fn sample_shared_mask<R: Rng>(config: &SpanMaskConfig, rng: &mut R) -> SpanMask {
    sample_span_mask(config, rng)
}

/// Sample separate masks for each item in a batch.
pub fn sample_batch_masks<R: Rng>(
    config: &SpanMaskConfig,
    batch_size: usize,
    rng: &mut R,
) -> Vec<SpanMask> {
    (0..batch_size)
        .map(|_| sample_span_mask(config, rng))
        .collect()
}

/// ASCII visualization of a span mask on a code string.
/// Context tokens shown as their character, targets shown as '█'.
pub fn visualize_mask(code: &str, mask: &SpanMask) -> String {
    let target_set: std::collections::HashSet<_> = mask.target_indices.iter().cloned().collect();
    code.chars()
        .enumerate()
        .take(mask.seq_len)
        .map(|(i, c)| if target_set.contains(&i) { '█' } else { c })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    #[test]
    fn test_mask_covers_all_positions() {
        let mut rng = SmallRng::seed_from_u64(42);
        let config = SpanMaskConfig::default_128();
        let mask = sample_span_mask(&config, &mut rng);

        // context + target should cover every position exactly once
        let total = mask.context_indices.len() + mask.target_indices.len();
        assert_eq!(total, config.seq_len, "context+target must cover all positions");

        // No overlap
        let ctx_set: std::collections::HashSet<_> = mask.context_indices.iter().collect();
        for tgt in &mask.target_indices {
            assert!(!ctx_set.contains(tgt), "overlap at position {}", tgt);
        }
    }

    #[test]
    fn test_min_context_enforced() {
        let mut rng = SmallRng::seed_from_u64(99);
        let config = SpanMaskConfig::default_128();
        for _ in 0..200 {
            let mask = sample_span_mask(&config, &mut rng);
            assert!(
                mask.num_context() >= config.min_context_tokens,
                "context too small: {} < {}",
                mask.num_context(),
                config.min_context_tokens
            );
        }
    }

    #[test]
    fn test_indices_sorted() {
        let mut rng = SmallRng::seed_from_u64(7);
        let config = SpanMaskConfig::default_128();
        let mask = sample_span_mask(&config, &mut rng);

        let mut ctx_sorted = mask.context_indices.clone();
        ctx_sorted.sort();
        assert_eq!(mask.context_indices, ctx_sorted, "context not sorted");

        let mut tgt_sorted = mask.target_indices.clone();
        tgt_sorted.sort();
        assert_eq!(mask.target_indices, tgt_sorted, "targets not sorted");
    }

    #[test]
    fn test_at_least_some_targets() {
        let mut rng = SmallRng::seed_from_u64(13);
        let config = SpanMaskConfig::default_128();
        for _ in 0..100 {
            let mask = sample_span_mask(&config, &mut rng);
            assert!(mask.num_targets() >= config.min_span_len,
                "too few targets: {}", mask.num_targets());
        }
    }

    #[test]
    fn test_visualize_mask() {
        let mut rng = SmallRng::seed_from_u64(1);
        let config = SpanMaskConfig::micro();
        let mask = sample_span_mask(&config, &mut rng);
        let code = "fn foo(x: i32) -> i32 { x + 1 }";
        let viz = visualize_mask(code, &mask);
        println!("Mask visualization: {}", viz);
        assert_eq!(viz.chars().count(), mask.seq_len.min(code.len()));
    }

    #[test]
    fn test_micro_config() {
        let mut rng = SmallRng::seed_from_u64(5);
        let config = SpanMaskConfig::micro();
        let mask = sample_span_mask(&config, &mut rng);
        assert_eq!(
            mask.context_indices.len() + mask.target_indices.len(),
            32
        );
        assert!(mask.num_context() >= config.min_context_tokens);
    }

    #[test]
    fn test_batch_masks_independent() {
        let mut rng = SmallRng::seed_from_u64(42);
        let config = SpanMaskConfig::default_128();
        let masks = sample_batch_masks(&config, 4, &mut rng);
        assert_eq!(masks.len(), 4);
        // Masks should differ (with overwhelming probability at seed 42)
        let m0_tgt = &masks[0].target_indices;
        let m1_tgt = &masks[1].target_indices;
        // Not a strict test (could theoretically be equal), just sanity
        let same = m0_tgt == m1_tgt;
        println!("First two masks same: {} (not a failure, just info)", same);
    }
}
