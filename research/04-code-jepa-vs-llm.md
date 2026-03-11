# Code-JEPA vs LLMs: What's Different?

## The Fundamental Difference

**LLMs (GPT, CodeLlama, etc.)**:
```
Objective: P(next_token | context)
→ Predict the exact next token
→ Must model every low-level detail (whitespace, exact variable names)
→ Representations encode surface form, not just semantics
→ Requires massive data and compute
```

**Code-JEPA**:
```
Objective: MSE(predicted_emb[masked], target_emb[masked])
→ Predict the REPRESENTATION of masked regions, not the tokens
→ Low-level details average out in embedding space
→ Representations encode structure, patterns, relationships
→ Works on small data and CPU
```

## Why Representation Prediction Is Better (For Some Tasks)

Token prediction forces the model to waste capacity on:
- Exact whitespace and formatting
- Specific variable names (semantically irrelevant)
- Comments and documentation text
- Import aliases

Representation prediction sidesteps these:
- Two semantically identical functions with different variable names
  should have similar representations
- The model doesn't need to get the exact variable name right —
  just the semantic role it plays

## What Code-JEPA Is Good At

- **Code search**: embed a query, find semantically similar snippets
- **Clone detection**: identical logic, different variable names → similar embeddings
- **Bug pattern recognition**: common bug patterns appear in representation space
- **Transfer learning initialization**: pre-trained encoder, fine-tune with few labels
- **Clustering**: group code by functionality without labels

## What Code-JEPA Is NOT Good At

- **Code generation**: no autoregressive decoding, can't generate tokens
- **Code completion at cursor**: not a language model
- **Exact syntax prediction**: doesn't model token probabilities

The two approaches are complementary. JEPA representations can initialize
a language model head for code generation with far less labeled data.

## Scale Comparison

| Model | Params | Training data | Hardware | What it does |
|---|---|---|---|---|
| Code-JEPA (nano) | 1.45M | 256 synthetic snippets | CPU | Learn code structure |
| CodeBERT | 125M | 6M code+doc pairs | TPU | Bidirectional code understanding |
| CodeT5 | 220M | 8M functions | GPU cluster | Code generation + understanding |
| CodeLlama-7B | 7B | 500B tokens | 2048 A100s | Full code generation |

Code-JEPA nano is 5 orders of magnitude smaller than CodeLlama. The goal is
not to match CodeLlama — it's to demonstrate the JEPA mechanism works for code
at a scale where you can understand every parameter.

## LLM-JEPA (2025)

Huang, LeCun, Balestriero (2025) applied JEPA to language pairs (text↔code).
Their approach treats the two modalities as two views of the same knowledge,
using cosine similarity loss between cross-modal predictions.

Code-JEPA is different: single-modality (code only), predictive (not contrastive),
span masking (not cross-modal). Closer to I-JEPA's direct application to sequences.

## Future: Code-JEPA as Foundation

The hierarchy of what Code-JEPA could become:

```
Level 0 (this repo): demo mechanism, synthetic data, CPU demo
Level 1: train on real code corpus (GitHub repos, 1-10GB)
Level 2: scale encoder (depth=12, embed=384, ~20M params), GPU training
Level 3: add code-specific masking (AST subtree masking, function body masking)
Level 4: use representations for downstream tasks (fine-tune with 100 labeled examples)
Level 5: multi-file context (cross-file reference masking)
```

The architecture at Level 5 is identical to Level 0 — just larger.
The mechanism scales: same EMA, same span masking, same MSE loss.
Only compute budget changes.
