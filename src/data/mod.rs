pub mod synthetic;

pub use synthetic::{DatasetConfig, SyntheticCodeDataset};

use burn::prelude::*;

/// Convert a flat Vec<i32> of token indices into a burn Int tensor.
/// tokens_flat: [batch * seq_len] in row-major order
/// Returns: [batch, seq_len] Int tensor
pub fn tokens_to_tensor<B: Backend>(
    tokens_flat: Vec<i32>,
    batch: usize,
    seq_len: usize,
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    // burn's Int tensor uses i64 natively on NdArray
    let data: Vec<i64> = tokens_flat.into_iter().map(|t| t as i64).collect();
    let tensor = Tensor::<B, 1, Int>::from_data(
        burn::tensor::TensorData::new(data, [batch * seq_len]),
        device,
    );
    tensor.reshape([batch, seq_len])
}
