/// Synthetic Code Dataset Generator
///
/// Generates structured code snippets for Code-JEPA training.
/// Zero external dependencies — everything generated procedurally.
///
/// Pattern types:
///   1. For loops with numeric/iterator patterns
///   2. Function definitions with typed arguments
///   3. Variable declarations and arithmetic expressions
///   4. Conditional blocks (if/else)
///   5. Struct definitions
///   6. Match expressions
///   7. Impl blocks with methods
///   8. Nested closures
///
/// Why synthetic works for demo:
///   - Repeated structural patterns → something to learn
///   - Variable names and values vary → encoder can't memorize
///   - Masking a function body from its signature is a learnable task
///   - Code vocabulary is small (~70 distinct ASCII chars) → embedding is efficient
///
/// The goal isn't to learn all of Rust — it's to demonstrate that the JEPA
/// mechanism learns structure from context prediction in latent space.

use rand::Rng;
use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::model::{tokenize, MAX_SEQ_LEN};

/// A single code sample
#[derive(Debug, Clone)]
pub struct CodeSample {
    pub tokens: Vec<i32>,   // char-level token indices, len = seq_len
    pub raw: String,        // original code string (truncated to seq_len chars)
    pub pattern_type: u8,   // which generator produced this (0-7)
}

/// Dataset of synthetic code samples
pub struct SyntheticCodeDataset {
    pub samples: Vec<CodeSample>,
    pub seq_len: usize,
}

/// Configuration for dataset generation
#[derive(Debug, Clone)]
pub struct DatasetConfig {
    pub num_samples: usize,
    pub seq_len: usize,
    pub seed: u64,
}

impl Default for DatasetConfig {
    fn default() -> Self {
        DatasetConfig {
            num_samples: 1000,
            seq_len: MAX_SEQ_LEN,
            seed: 42,
        }
    }
}

impl DatasetConfig {
    pub fn demo() -> Self {
        DatasetConfig {
            num_samples: 256,
            seq_len: MAX_SEQ_LEN,
            seed: 42,
        }
    }
}

impl SyntheticCodeDataset {
    pub fn generate(config: &DatasetConfig) -> Self {
        let mut rng = SmallRng::seed_from_u64(config.seed);
        let samples = (0..config.num_samples)
            .map(|i| generate_sample(i, config.seq_len, &mut rng))
            .collect();
        SyntheticCodeDataset {
            samples,
            seq_len: config.seq_len,
        }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Get a contiguous batch of token tensors as a flat Vec<i32>.
    /// Shape: [actual_batch * seq_len]
    pub fn get_batch_tokens(&self, start: usize, size: usize) -> Vec<i32> {
        let end = (start + size).min(self.samples.len());
        let mut out = Vec::with_capacity((end - start) * self.seq_len);
        for sample in &self.samples[start..end] {
            out.extend_from_slice(&sample.tokens);
        }
        out
    }

    /// Get batch size actually available from `start`
    pub fn available_at(&self, start: usize, requested: usize) -> usize {
        (start + requested).min(self.samples.len()) - start
    }

    /// Print a few samples for visual inspection
    pub fn print_samples(&self, n: usize) {
        println!("Sample code snippets:");
        for s in self.samples.iter().take(n) {
            println!("  [type {}] {}", s.pattern_type, s.raw.replace('\n', "↵"));
        }
    }
}

/// Variable names pool — short, realistic identifiers
fn var_names() -> &'static [&'static str] {
    &["x", "y", "z", "i", "j", "k", "n", "m", "v", "w",
      "acc", "idx", "len", "val", "res", "buf", "ptr", "out",
      "item", "elem", "count", "total", "sum", "diff", "prod"]
}

/// Type names pool — common Rust types
fn type_names() -> &'static [&'static str] {
    &["i32", "i64", "u32", "u64", "f32", "f64", "usize", "bool", "String", "Vec<i32>"]
}

/// Function names pool
fn fn_names() -> &'static [&'static str] {
    &["compute", "process", "transform", "apply", "map", "filter",
      "reduce", "update", "check", "validate", "parse", "build",
      "run", "execute", "handle", "fetch", "push", "pop", "get", "set"]
}

fn rand_var<R: Rng>(rng: &mut R) -> &'static str {
    let names = var_names();
    names[rng.gen_range(0..names.len())]
}

fn rand_type<R: Rng>(rng: &mut R) -> &'static str {
    let types = type_names();
    types[rng.gen_range(0..types.len())]
}

fn rand_fn<R: Rng>(rng: &mut R) -> &'static str {
    let fns = fn_names();
    fns[rng.gen_range(0..fns.len())]
}

fn rand_num<R: Rng>(rng: &mut R) -> i32 {
    rng.gen_range(0..100)
}

/// Generate a single code sample from a random pattern type
fn generate_sample(idx: usize, seq_len: usize, rng: &mut impl Rng) -> CodeSample {
    let pattern = idx % 8;
    let code = match pattern {
        0 => gen_for_loop(rng),
        1 => gen_function(rng),
        2 => gen_variable_chain(rng),
        3 => gen_conditional(rng),
        4 => gen_struct_def(rng),
        5 => gen_match_expr(rng),
        6 => gen_impl_block(rng),
        7 => gen_closure_chain(rng),
        _ => gen_for_loop(rng),
    };

    let raw: String = code.chars().take(seq_len).collect();
    let tokens = tokenize(&raw, seq_len);

    CodeSample {
        tokens,
        raw,
        pattern_type: pattern as u8,
    }
}

/// Pattern 0: for loops
fn gen_for_loop(rng: &mut impl Rng) -> String {
    let v = rand_var(rng);
    let n = rand_num(rng);
    let acc = rand_var(rng);
    let op = if rng.gen_bool(0.5) { "+" } else { "*" };
    let init = rand_num(rng);
    format!(
        "let mut {} = {};\nfor {} in 0..{} {{\n    {} {}= {};\n}}\n",
        acc, init, v, n, acc, op, v
    )
}

/// Pattern 1: function definitions
fn gen_function(rng: &mut impl Rng) -> String {
    let fname = rand_fn(rng);
    let a = rand_var(rng);
    let b = rand_var(rng);
    let ta = rand_type(rng);
    let tb = rand_type(rng);
    let ret = rand_type(rng);
    let n = rand_num(rng);
    format!(
        "fn {}({}: {}, {}: {}) -> {} {{\n    let result = {} + {} * {};\n    result\n}}\n",
        fname, a, ta, b, tb, ret, a, b, n
    )
}

/// Pattern 2: variable chains with arithmetic
fn gen_variable_chain(rng: &mut impl Rng) -> String {
    let vars: Vec<&str> = (0..4).map(|_| rand_var(rng)).collect();
    let nums: Vec<i32> = (0..4).map(|_| rand_num(rng)).collect();
    let ops = ["+", "-", "*"];
    let op1 = ops[rng.gen_range(0..ops.len())];
    let op2 = ops[rng.gen_range(0..ops.len())];
    format!(
        "let {} = {};\nlet {} = {} {} {};\nlet {} = {} {} {};\nlet {} = {} {} {};\n",
        vars[0], nums[0],
        vars[1], vars[0], op1, nums[1],
        vars[2], vars[1], op2, nums[2],
        vars[3], vars[2], op1, vars[1],
    )
}

/// Pattern 3: conditional blocks
fn gen_conditional(rng: &mut impl Rng) -> String {
    let v = rand_var(rng);
    let n = rand_num(rng);
    let a = rand_var(rng);
    let init_a = rand_num(rng);
    let init_b = rand_num(rng);
    let cmp = if rng.gen_bool(0.5) { ">" } else { "<" };
    format!(
        "let {} = {};\nlet {} = if {} {} {} {{\n    {}\n}} else {{\n    {}\n}};\n",
        v, n, a, v, cmp, n / 2, init_a, init_b
    )
}

/// Pattern 4: struct definitions
fn gen_struct_def(rng: &mut impl Rng) -> String {
    let struct_names = &["Point", "Node", "Config", "State", "Item", "Record", "Entry"];
    let sname = struct_names[rng.gen_range(0..struct_names.len())];
    let f1 = rand_var(rng);
    let f2 = rand_var(rng);
    let t1 = rand_type(rng);
    let t2 = rand_type(rng);
    format!(
        "struct {} {{\n    {}: {},\n    {}: {},\n}}\n",
        sname, f1, t1, f2, t2
    )
}

/// Pattern 5: match expressions
fn gen_match_expr(rng: &mut impl Rng) -> String {
    let v = rand_var(rng);
    let n1 = rand_num(rng) % 5;
    let n2 = n1 + 1 + rng.gen_range(0..3);
    let r1 = rand_num(rng);
    let r2 = rand_num(rng);
    format!(
        "let {} = {};\nlet result = match {} {{\n    {} => {},\n    {} => {},\n    _ => 0,\n}};\n",
        v, n1 + n2, v, n1, r1, n2, r2
    )
}

/// Pattern 6: impl block with methods
fn gen_impl_block(rng: &mut impl Rng) -> String {
    let struct_names = &["Counter", "Buffer", "Stack", "Queue", "Cache"];
    let sname = struct_names[rng.gen_range(0..struct_names.len())];
    let fname = rand_fn(rng);
    let field = rand_var(rng);
    let ret_type = rand_type(rng);
    format!(
        "impl {} {{\n    fn {}(&self) -> {} {{\n        self.{}\n    }}\n}}\n",
        sname, fname, ret_type, field
    )
}

/// Pattern 7: closure chains
fn gen_closure_chain(rng: &mut impl Rng) -> String {
    let v = rand_var(rng);
    let n = rand_num(rng) + 5;
    let mul = rand_num(rng) + 1;
    let add = rand_num(rng);
    let threshold = rand_num(rng) % 50;
    format!(
        "let result: Vec<i32> = (0..{})\n    .map(|{}| {} * {} + {})\n    .filter(|&x| x > {})\n    .collect();\n",
        n, v, v, mul, add, threshold
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_dataset() {
        let config = DatasetConfig {
            num_samples: 32,
            seq_len: 128,
            seed: 1,
        };
        let ds = SyntheticCodeDataset::generate(&config);
        assert_eq!(ds.len(), 32);
        for s in &ds.samples {
            assert_eq!(s.tokens.len(), 128, "token length mismatch");
            for &t in &s.tokens {
                assert!(t >= 0 && t < 128, "token out of vocab range: {}", t);
            }
        }
    }

    #[test]
    fn test_batch_tokens_shape() {
        let config = DatasetConfig { num_samples: 16, seq_len: 128, seed: 2 };
        let ds = SyntheticCodeDataset::generate(&config);
        let tokens = ds.get_batch_tokens(0, 8);
        assert_eq!(tokens.len(), 8 * 128);
    }

    #[test]
    fn test_all_pattern_types() {
        let config = DatasetConfig { num_samples: 64, seq_len: 128, seed: 3 };
        let ds = SyntheticCodeDataset::generate(&config);
        // All 8 patterns should be present in 64 samples
        let mut seen = [false; 8];
        for s in &ds.samples {
            seen[s.pattern_type as usize] = true;
        }
        for (i, &v) in seen.iter().enumerate() {
            assert!(v, "pattern type {} not generated", i);
        }
    }

    #[test]
    fn test_samples_are_varied() {
        let config = DatasetConfig { num_samples: 8, seq_len: 128, seed: 42 };
        let ds = SyntheticCodeDataset::generate(&config);
        // First and second samples should have different tokens
        let t0 = &ds.samples[0].tokens;
        let t1 = &ds.samples[1].tokens;
        assert_ne!(t0, t1, "different samples should have different tokens");
    }

    #[test]
    fn test_raw_code_is_ascii() {
        let config = DatasetConfig { num_samples: 16, seq_len: 128, seed: 7 };
        let ds = SyntheticCodeDataset::generate(&config);
        for s in &ds.samples {
            assert!(s.raw.is_ascii(), "generated code should be ASCII: {}", s.raw);
        }
    }
}
