/// Exponential Moving Average (EMA) — Target Encoder Update
///
/// The mechanism that prevents representation collapse in JEPA.
///
/// Update rule: θ̄ ← τ·θ̄ + (1-τ)·θ
///
/// τ (tau) increases from 0.996 to 0.9999 on a cosine schedule.
///
/// Intuition:
///   - Low τ (0.9): target tracks student quickly → training becomes unstable
///   - High τ (0.9999): target barely moves → very stable but slow
///   - Cosine warmup: start with moderate τ, increase as training stabilizes
///
/// Why this prevents collapse:
///   If the context encoder collapses to constant c, then:
///     predictor(c, target_pos) = constant p
///     target_encoder(x) = slowly-drifting function of x (not constant)
///   So loss = MSE(p, target(x)) remains high unless the encoder is informative.
///
/// This is identical to I-JEPA's EMA mechanism. Text sequences don't change
/// the math — the argument holds for any input domain.
///
/// See research/03-training-dynamics.md for full analysis.

/// EMA momentum scheduler
#[derive(Debug, Clone)]
pub struct EmaScheduler {
    pub tau_start: f64,
    pub tau_end: f64,
    pub total_steps: usize,
    pub current_step: usize,
}

impl EmaScheduler {
    pub fn new(tau_start: f64, tau_end: f64, total_steps: usize) -> Self {
        EmaScheduler {
            tau_start,
            tau_end,
            total_steps,
            current_step: 0,
        }
    }

    /// Cosine schedule: τ(t) = τ_start + (τ_end - τ_start) * (1 - cos(π*t/T)) / 2
    /// At t=0: τ = τ_start
    /// At t=T: τ = τ_end
    /// Monotonically increasing (for τ_end > τ_start)
    pub fn tau(&self) -> f64 {
        let progress = self.current_step as f64 / self.total_steps as f64;
        let cosine = (std::f64::consts::PI * progress).cos();
        let blend = (1.0 - cosine) / 2.0;
        self.tau_start + (self.tau_end - self.tau_start) * blend
    }

    pub fn step(&mut self) {
        self.current_step = (self.current_step + 1).min(self.total_steps);
    }

    pub fn reset(&mut self) {
        self.current_step = 0;
    }

    /// (tau_start, tau_end, tau_current, progress_pct)
    pub fn status(&self) -> (f64, f64, f64, f64) {
        let pct = 100.0 * self.current_step as f64 / self.total_steps as f64;
        (self.tau_start, self.tau_end, self.tau(), pct)
    }
}

/// EMA blend two f32 slices in-place.
/// target_weights = tau * target_weights + (1 - tau) * source_weights
pub fn ema_blend_inplace(target: &mut [f32], source: &[f32], tau: f64) {
    let tau_f = tau as f32;
    let one_minus_tau = 1.0 - tau_f;
    for (t, s) in target.iter_mut().zip(source.iter()) {
        *t = tau_f * (*t) + one_minus_tau * s;
    }
}

/// EMA blend to a new Vec (non-destructive)
pub fn ema_blend(target: &[f32], source: &[f32], tau: f64) -> Vec<f32> {
    let tau_f = tau as f32;
    let one_minus_tau = 1.0 - tau_f;
    target
        .iter()
        .zip(source.iter())
        .map(|(t, s)| tau_f * t + one_minus_tau * s)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tau_at_start() {
        let ema = EmaScheduler::new(0.996, 0.9999, 1000);
        // At step 0: cos(0) = 1, blend = 0 → tau = tau_start
        assert!(
            (ema.tau() - 0.996).abs() < 1e-9,
            "tau at step 0 should be tau_start, got {}",
            ema.tau()
        );
    }

    #[test]
    fn test_tau_at_end() {
        let mut ema = EmaScheduler::new(0.996, 0.9999, 1000);
        for _ in 0..1000 {
            ema.step();
        }
        // At step 1000: cos(π) = -1, blend = 1 → tau = tau_end
        assert!(
            (ema.tau() - 0.9999).abs() < 1e-4,
            "tau at end should be tau_end, got {}",
            ema.tau()
        );
    }

    #[test]
    fn test_tau_monotonic_increasing() {
        let mut ema = EmaScheduler::new(0.996, 0.9999, 100);
        let mut prev_tau = ema.tau();
        for _ in 0..100 {
            ema.step();
            let tau = ema.tau();
            assert!(
                tau >= prev_tau - 1e-9,
                "tau not monotonically increasing: {} < {}",
                tau, prev_tau
            );
            prev_tau = tau;
        }
    }

    #[test]
    fn test_ema_blend_tau_1() {
        // tau=1: target unchanged
        let target = vec![1.0f32, 2.0, 3.0];
        let source = vec![0.0f32, 0.0, 0.0];
        let out = ema_blend(&target, &source, 1.0);
        for (o, t) in out.iter().zip(target.iter()) {
            assert!((o - t).abs() < 1e-6);
        }
    }

    #[test]
    fn test_ema_blend_tau_0() {
        // tau=0: target becomes source
        let target = vec![1.0f32; 4];
        let source = vec![0.0f32; 4];
        let out = ema_blend(&target, &source, 0.0);
        for v in &out {
            assert!(v.abs() < 1e-6);
        }
    }

    #[test]
    fn test_ema_blend_midpoint() {
        let target = vec![1.0f32; 4];
        let source = vec![0.0f32; 4];
        let out = ema_blend(&target, &source, 0.9);
        for v in &out {
            assert!((v - 0.9).abs() < 1e-6, "expected 0.9, got {}", v);
        }
    }

    #[test]
    fn test_ema_blend_inplace_matches_pure() {
        let mut target = vec![0.5f32, 1.0, 2.0, 3.0];
        let source = vec![1.0f32, 0.5, 1.0, 0.0];
        let expected = ema_blend(&target.clone(), &source, 0.8);
        ema_blend_inplace(&mut target, &source, 0.8);
        for (a, b) in target.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "{} != {}", a, b);
        }
    }
}
