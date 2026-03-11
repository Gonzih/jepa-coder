/// Loss Functions for Code-JEPA
///
/// All losses operate in embedding space — no token prediction, no cross-entropy.
/// The model predicts REPRESENTATIONS, not tokens.
///
/// This is the fundamental JEPA insight: predict in latent space, not pixel/token space.
/// Token-level prediction (like GPT/BERT) forces the model to model every detail.
/// Representation prediction lets it focus on semantic structure.

use burn::prelude::*;

/// Primary JEPA loss: Mean Squared Error in embedding space.
///
/// predicted: [B, n_tgt, embed_dim]
/// target:    [B, n_tgt, embed_dim]
/// → scalar loss
pub fn jepa_loss<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 1> {
    let diff = predicted - target;
    (diff.clone() * diff).mean()
}

/// L1 loss (more robust to outliers than MSE).
/// Used in V-JEPA 2 for video representation.
pub fn jepa_loss_l1<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 1> {
    (predicted - target).abs().mean()
}

/// Cosine similarity loss: 1 - mean_cosine(predicted, target)
///
/// Range [0, 2]: 0 = perfect alignment, 2 = perfectly anti-aligned
/// Scale-invariant: focuses on direction, not magnitude
/// Useful when embeddings may have varying norms
pub fn jepa_loss_cosine<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 1> {
    let pred_norm = l2_normalize_3d(predicted);
    let tgt_norm = l2_normalize_3d(target);
    let sim = (pred_norm * tgt_norm).sum_dim(2); // [B, N, 1] → cosine per position
    (sim.neg() + 1.0_f32).mean()
}

/// Smooth L1 (Huber) loss: L1 for large errors, MSE for small.
/// Transition at delta=1.0.
/// Good middle ground between MSE (sensitive to outliers) and L1 (slower convergence).
pub fn jepa_loss_huber<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
    delta: f32,
) -> Tensor<B, 1> {
    let diff = (predicted - target).abs();
    // Huber: 0.5*x^2 if x<delta, else delta*(x - 0.5*delta)
    let small = (diff.clone() * diff.clone()) * 0.5;
    let large = diff.clone() * delta - (delta * delta * 0.5);
    let mask_small = diff.clone().lower_elem(delta);
    // burn doesn't have conditional select with mask easily, use multiplication trick
    // mask_small is Bool, convert to float for multiplication
    let mask_f = mask_small.float();
    let mask_inv = mask_f.clone().neg() + 1.0_f32;
    (small * mask_f + large * mask_inv).mean()
}

/// Per-position loss — useful for debugging which tokens are hard to predict.
/// → [B, n_tgt]
pub fn jepa_loss_per_position<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 2> {
    let diff = predicted - target;
    // Mean over embed_dim → [B, n_tgt, 1] → squeeze → [B, n_tgt]
    (diff.clone() * diff).mean_dim(2).squeeze(2)
}

/// L2-normalize along the last dimension of [B, N, D]
fn l2_normalize_3d<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    let [b, n, d] = x.dims();
    let sq_sum = (x.clone() * x.clone()).sum_dim(2); // [B, N, 1]
    let norm = sq_sum.sqrt().clamp_min(1e-8_f32);
    let norm = norm.expand([b, n, d]);
    x / norm
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    #[test]
    fn test_mse_zero_when_equal() {
        let device: <B as Backend>::Device = Default::default();
        let x: Tensor<B, 3> = Tensor::ones([2, 8, 96], &device);
        let loss = jepa_loss(x.clone(), x);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!(val.abs() < 1e-5, "MSE of equal tensors should be 0, got {}", val);
    }

    #[test]
    fn test_mse_positive() {
        let device: <B as Backend>::Device = Default::default();
        let pred: Tensor<B, 3> = Tensor::ones([2, 4, 96], &device);
        let tgt: Tensor<B, 3> = Tensor::zeros([2, 4, 96], &device);
        let loss = jepa_loss(pred, tgt);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!(val > 0.0, "MSE should be positive for different tensors");
        assert!((val - 1.0).abs() < 1e-4, "MSE of all-ones vs all-zeros should be 1.0, got {}", val);
    }

    #[test]
    fn test_cosine_loss_identical() {
        let device: <B as Backend>::Device = Default::default();
        let pred: Tensor<B, 3> = Tensor::random(
            [1, 4, 96],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let loss = jepa_loss_cosine(pred.clone(), pred);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!(val.abs() < 1e-4, "cosine loss of identical tensors ≈ 0, got {}", val);
    }

    #[test]
    fn test_cosine_loss_opposite() {
        let device: <B as Backend>::Device = Default::default();
        let pred: Tensor<B, 3> = Tensor::ones([1, 1, 4], &device);
        let tgt: Tensor<B, 3> = Tensor::ones([1, 1, 4], &device) * (-1.0_f32);
        let loss = jepa_loss_cosine(pred, tgt);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        // cosine(-x, x) = -1, so 1 - (-1) = 2
        assert!((val - 2.0).abs() < 1e-4, "cosine loss for opposite vectors ≈ 2.0, got {}", val);
    }

    #[test]
    fn test_per_position_shape() {
        let device: <B as Backend>::Device = Default::default();
        let pred: Tensor<B, 3> = Tensor::ones([3, 8, 96], &device);
        let tgt: Tensor<B, 3> = Tensor::zeros([3, 8, 96], &device);
        let pp = jepa_loss_per_position(pred, tgt);
        assert_eq!(pp.dims(), [3, 8]);
    }

    #[test]
    fn test_l1_loss() {
        let device: <B as Backend>::Device = Default::default();
        let pred: Tensor<B, 3> = Tensor::ones([1, 2, 4], &device);
        let tgt: Tensor<B, 3> = Tensor::zeros([1, 2, 4], &device);
        let loss = jepa_loss_l1(pred, tgt);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!((val - 1.0).abs() < 1e-5, "L1 loss of ones vs zeros = 1.0, got {}", val);
    }

    #[test]
    fn test_all_losses_finite() {
        let device: <B as Backend>::Device = Default::default();
        let pred: Tensor<B, 3> = Tensor::random(
            [2, 8, 96],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let tgt: Tensor<B, 3> = Tensor::random(
            [2, 8, 96],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );

        let mse: f32 = jepa_loss(pred.clone(), tgt.clone()).into_data().to_vec::<f32>().unwrap()[0];
        let l1: f32 = jepa_loss_l1(pred.clone(), tgt.clone()).into_data().to_vec::<f32>().unwrap()[0];
        let cos: f32 = jepa_loss_cosine(pred.clone(), tgt.clone()).into_data().to_vec::<f32>().unwrap()[0];

        assert!(mse.is_finite(), "MSE loss not finite: {}", mse);
        assert!(l1.is_finite(), "L1 loss not finite: {}", l1);
        assert!(cos.is_finite(), "cosine loss not finite: {}", cos);
    }
}
