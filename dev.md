# Language Model Helper Methods Documentation

This document provides detailed explanations of the helper methods used in the language model implementation.

## Tensor Operations

### `split_qkv`
```rust
fn split_qkv(&self, qkv: &Tensor, num_heads: usize) -> Result<(Tensor, Tensor, Tensor)>
```

This method splits a concatenated QKV (Query, Key, Value) tensor into its individual components. The input tensor has shape `[batch_size, seq_length, 3 * hidden_size]`.

Process:
1. Calculate dimensions and head size
2. Reshape tensor to separate QKV dimension: `[batch_size, seq_length, 3, num_heads, head_size]`
3. Transpose to move heads before QKV split: `[batch_size, seq_length, num_heads, 3, head_size]`
4. Extract individual Q, K, V tensors using narrow and squeeze operations

Used by: Llama, Mistral, and other architectures that compute QKV matrices in a single forward pass.

### `split_heads`
```rust
fn split_heads(&self, x: &Tensor, num_heads: usize) -> Result<(Tensor, Tensor, Tensor)>
```

Similar to `split_qkv` but for architectures that compute Q, K, V separately. Input tensor has shape `[batch_size, seq_length, 3 * hidden_size]`.

Process:
1. Split input along hidden dimension into three equal parts
2. Reshape each part to include num_heads: `[batch_size, seq_length, num_heads, head_size]`
3. Transpose for attention computation: `[batch_size, num_heads, seq_length, head_size]`

Used by: GPT-2 and similar architectures that compute attention components separately.

## Position Embeddings

### `get_rotary_embedding`
```rust
fn get_rotary_embedding(&self, position_ids: &Tensor, theta: f32) -> Result<Tensor>
```

Implements Rotary Position Embeddings (RoPE) as described in the paper "RoFormer: Enhanced Transformer with Rotary Position Embedding".

Process:
1. Generate inverse frequency bands: `1/θ^(2i/d)` where i is position and d is dimension
2. Create sinusoidal input by matrix multiplication with position ids
3. Compute sin and cos components
4. Stack and reshape for broadcasting: `[1, 1, seq_length, dim]`

Key features:
- Uses `theta` parameter to control frequency bands (typically 10000.0)
- Enables relative position awareness in self-attention
- Preserves token meaning while adding positional information

Used by: Llama and Mistral models.

### `get_partial_rotary_embedding`
```rust
fn get_partial_rotary_embedding(&self, position_ids: &Tensor) -> Result<Tensor>
```

A variant of RoPE that only applies to a portion of the embedding dimensions (typically 25%).

Process:
1. Similar to `get_rotary_embedding` but operates on reduced dimensions
2. Uses fixed theta (10000.0) but only applies to first 25% of dimensions
3. Helps balance position awareness with content preservation

Used by: Phi architecture.

## Attention Mechanisms

### `apply_rotary_emb`
```rust
fn apply_rotary_emb(&self, x: &Tensor, rotary_emb: &Tensor) -> Result<Tensor>
```

Applies rotary embeddings to input tensors using complex multiplication in real space.

Process:
1. Split rotary embeddings into sin and cos components
2. Split input tensor into two halves along last dimension
3. Apply rotation using complex multiplication formula:
   ```
   x_rot = [x₁cos(θ) - x₂sin(θ), x₁sin(θ) + x₂cos(θ)]
   ```
4. Concatenate rotated halves

Mathematical basis:
- Represents rotation in 2D space
- Preserves norm of input vectors
- Enables relative position modeling through rotation differences

### `create_sliding_window_mask`
```rust
fn create_sliding_window_mask(&self, seq_length: usize, window_size: usize) -> Result<Tensor>
```

Creates an attention mask for sliding window attention, as used in Mistral.

Process:
1. Initialize mask with negative infinity (to create 0 after softmax)
2. Set valid attention positions to 0.0 within window
3. Ensure causal attention (can't attend to future tokens)
4. Reshape for broadcasting in attention computation

Features:
- Enables O(n) attention computation instead of O(n²)
- Maintains local context while allowing for long sequences
- Preserves causal nature of autoregressive models

## Helper Methods

### `split_rotary_components`
```rust
fn split_rotary_components(&self, rotary_emb: &Tensor) -> Result<(Tensor, Tensor)>
```

Splits rotary embedding tensor into sine and cosine components for rotation computation.

### `chunk_tensor`
```rust
fn chunk_tensor(&self, tensor: &Tensor, chunks: usize, dim: i64) -> Result<(Tensor, Tensor)>
```

Splits a tensor into equal chunks along specified dimension. Used primarily for rotary embedding application.

## Performance Considerations

1. **Memory Efficiency**
   - Uses views (`narrow`) instead of copies where possible
   - Minimizes tensor allocations in critical paths
   - Leverages Candle's memory management

2. **Computational Optimization**
   - Batches operations for parallel computation
   - Uses efficient matrix operations
   - Minimizes redundant computations

3. **WASM Compatibility**
   - All operations are compatible with WASM target
   - Avoids platform-specific optimizations
   - Uses f32 precision for WASM efficiency

## References

1. RoPE Paper: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
2. Llama 2 Technical Report
3. Mistral 7B Technical Documentation
4. Phi-1.5 Architecture Specification 