/// Token Embedding for Code-JEPA
///
/// Replaces PatchEmbed (image → patches → linear) with:
///   TokenEmbed (token indices → learned embeddings + positional)
///
/// Tokenization strategy: character-level ASCII (printable range 32-126)
/// Vocabulary: 128 entries covering all printable ASCII
///   - No unknown tokens for typical code
///   - Zero training cost (vs BPE which needs a tokenizer training phase)
///   - Smaller vocab → smaller embedding table → fewer params
///   - At seq_len=128 chars ≈ 3-5 lines of code
///
/// Forward:
///   tokens [B, N] (i64) → embedding table [vocab, D] → [B, N, D]
///   add learnable positional embedding [1, N, D]
///   → [B, N, D] (same shape as PatchEmbed output)

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig};
use burn::prelude::*;

/// Vocabulary covers printable ASCII 0-127.
/// In practice code uses chars 32-126 but we keep 128 for clean power-of-2.
pub const VOCAB_SIZE: usize = 128;

/// Max sequence length the model supports.
/// 128 chars ≈ 3-5 lines of code.
pub const MAX_SEQ_LEN: usize = 128;

/// Convert a raw character to a token index (0..VOCAB_SIZE).
/// Non-ASCII and control chars are mapped to space (32).
pub fn char_to_token(c: char) -> usize {
    let b = c as u32;
    if b < VOCAB_SIZE as u32 {
        b as usize
    } else {
        32 // space fallback
    }
}

/// Tokenize a code string to a fixed-length token sequence.
///
/// - Truncates to MAX_SEQ_LEN
/// - Pads short strings with space (32)
pub fn tokenize(code: &str, seq_len: usize) -> Vec<i32> {
    let mut tokens: Vec<i32> = code
        .chars()
        .take(seq_len)
        .map(|c| char_to_token(c) as i32)
        .collect();
    // Pad with space
    while tokens.len() < seq_len {
        tokens.push(32);
    }
    tokens
}

/// Decode a token sequence back to a string.
pub fn detokenize(tokens: &[i32]) -> String {
    tokens
        .iter()
        .map(|&t| {
            let t = t.clamp(0, VOCAB_SIZE as i32 - 1) as u8;
            if t.is_ascii() {
                t as char
            } else {
                ' '
            }
        })
        .collect()
}

#[derive(Config, Debug)]
pub struct TokenEmbedConfig {
    pub vocab_size: usize,
    pub seq_len: usize,
    pub embed_dim: usize,
}

impl TokenEmbedConfig {
    pub fn default_code() -> Self {
        TokenEmbedConfig {
            vocab_size: VOCAB_SIZE,
            seq_len: MAX_SEQ_LEN,
            embed_dim: 96,
        }
    }
}

#[derive(Module, Debug)]
pub struct TokenEmbed<B: Backend> {
    pub embedding: Embedding<B>,
    pub pos_embed: Param<Tensor<B, 2>>, // [seq_len, embed_dim] — learnable
    #[module(skip)]
    pub seq_len: usize,
    #[module(skip)]
    pub embed_dim: usize,
}

impl TokenEmbedConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> TokenEmbed<B> {
        let embedding = EmbeddingConfig::new(self.vocab_size, self.embed_dim).init(device);

        // Small random init for positional embeddings (same as ViT pos_embed)
        let pos_embed = Param::from_tensor(Tensor::random(
            [self.seq_len, self.embed_dim],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        ));

        TokenEmbed {
            embedding,
            pos_embed,
            seq_len: self.seq_len,
            embed_dim: self.embed_dim,
        }
    }
}

impl<B: Backend> TokenEmbed<B> {
    /// tokens: [B, N] (Int)
    /// output: [B, N, embed_dim]
    pub fn forward(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [_b, n] = tokens.dims();
        let x = self.embedding.forward(tokens); // [B, N, D]
        let pos = self.pos_embed.val().unsqueeze::<3>(); // [1, N, D]
        // Broadcast pos across batch
        x + pos.slice([0..1, 0..n, 0..self.embed_dim])
    }

    /// Forward on a subset of token positions.
    /// tokens: [B, N] full sequence
    /// indices: positions to keep (sorted)
    /// output: [B, n_keep, embed_dim]
    pub fn forward_masked(&self, tokens: Tensor<B, 2, Int>, indices: &[usize]) -> Tensor<B, 3> {
        let [b, _n] = tokens.dims();
        let n_keep = indices.len();
        let d = self.embed_dim;

        let x = self.embedding.forward(tokens); // [B, N, D]
        let pos = self.pos_embed.val().unsqueeze::<3>();

        // Add positional embeddings to all, then select
        let x = x + pos.slice([0..1, 0..self.seq_len, 0..d]);

        // Select indexed positions: [B, n_keep, D]
        select_tokens(x, indices, b, n_keep, d)
    }
}

/// Select token positions from [B, N, D] → [B, n_select, D]
pub fn select_tokens<B: Backend>(
    x: Tensor<B, 3>,
    indices: &[usize],
    batch: usize,
    n_select: usize,
    embed_dim: usize,
) -> Tensor<B, 3> {
    let mut selected = Vec::with_capacity(n_select);
    for &idx in indices {
        let tok = x.clone().slice([0..batch, idx..idx + 1, 0..embed_dim]);
        selected.push(tok);
    }
    Tensor::cat(selected, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    #[test]
    fn test_tokenize_basic() {
        let code = "fn foo() {}";
        let tokens = tokenize(code, 16);
        assert_eq!(tokens.len(), 16);
        // 'f' = 102
        assert_eq!(tokens[0], 102);
        // padding at end should be space (32)
        assert_eq!(tokens[11], 32);
    }

    #[test]
    fn test_tokenize_truncate() {
        let code = "a".repeat(200);
        let tokens = tokenize(&code, 128);
        assert_eq!(tokens.len(), 128);
    }

    #[test]
    fn test_detokenize_roundtrip() {
        let code = "let x = 42;";
        let tokens = tokenize(code, code.len());
        let decoded = detokenize(&tokens);
        assert_eq!(decoded, code);
    }

    #[test]
    fn test_embed_forward_shape() {
        let device: <B as Backend>::Device = Default::default();
        let embed: TokenEmbed<B> = TokenEmbedConfig {
            vocab_size: VOCAB_SIZE,
            seq_len: MAX_SEQ_LEN,
            embed_dim: 96,
        }
        .init(&device);

        let tokens: Tensor<B, 2, Int> = Tensor::zeros([4, 128], &device);
        let out = embed.forward(tokens);
        assert_eq!(out.dims(), [4, 128, 96]);
    }

    #[test]
    fn test_embed_masked_shape() {
        let device: <B as Backend>::Device = Default::default();
        let embed: TokenEmbed<B> = TokenEmbedConfig {
            vocab_size: VOCAB_SIZE,
            seq_len: MAX_SEQ_LEN,
            embed_dim: 96,
        }
        .init(&device);

        let tokens: Tensor<B, 2, Int> = Tensor::zeros([2, 128], &device);
        let indices: Vec<usize> = (0..80).collect(); // 80 context tokens
        let out = embed.forward_masked(tokens, &indices);
        assert_eq!(out.dims(), [2, 80, 96]);
    }
}
