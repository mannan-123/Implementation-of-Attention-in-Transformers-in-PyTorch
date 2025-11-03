# Attention Mechanisms in PyTorch

This repository contains a set of Jupyter notebooks demonstrating the core concepts of **Attention**, **Self-Attention**, **Masked Self-Attention**, and **Multi-Head Attention**, the foundational components of modern Transformer architectures.

---

## Overview

The notebooks walk through the mathematical intuition and PyTorch implementation of different attention mechanisms using small, interpretable examples.
Each implementation focuses on clarity and understanding rather than large-scale training.

---

## Implemented Modules

### 1. **SelfAttention**

Computes how much attention each token should pay to every other token in the same sequence.

**Key Steps:**

- Generates Queries (Q), Keys (K), and Values (V) using linear transformations.
- Computes similarity scores with `Q × Kᵀ`.
- Applies scaling and Softmax to get attention weights.
- Produces weighted sums of V to obtain the final attention output.

---

### 2. **MaskedSelfAttention**

Extends Self-Attention by applying a **mask** to prevent attention to future tokens — essential for autoregressive models like GPT.

**Key Idea:**
Uses `torch.tril()` to create a lower-triangular mask ensuring that each token only attends to previous tokens.

---

### 3. **Attention (Encoder-Decoder Attention)**

Implements general attention where queries, keys, and values may come from **different sources** (e.g., decoder queries attending to encoder outputs).

**Features:**

- Independent input sets for Q, K, and V.
- Optional masking for selective attention.
- Scaled dot-product similarity and Softmax weighting.

---

### 4. **MultiHeadAttention**

Combines multiple independent attention “heads” to capture diverse representational relationships in parallel.

**Process:**

- Runs several `Attention` heads in parallel.
- Concatenates their outputs along the feature dimension.

---

## Requirements

Ensure you have:

```bash
torch >= 2.4.1
```

Install dependencies (if needed):

```bash
pip install torch==2.4.1
```

---

## How to Run

1. Open each notebook or script in your Python environment.
2. Run cells sequentially to:

   - Initialize input tensors.
   - Create attention objects.
   - Observe intermediate computations (`Q`, `K`, `V`, attention scores).

Example:

```python
# Create and compute self-attention
selfAttention = SelfAttention(d_model=2)
encodings = torch.tensor([[1.16, 0.23],
                          [0.57, 1.36],
                          [4.41, -2.16]])
output = selfAttention(encodings)
print(output)
```

---

## Educational Value

These notebooks serve as a **hands-on learning tool** for:

- Understanding the mechanics behind attention.
- Visualizing tensor operations in PyTorch.
- Building intuition for how Transformers process context.
