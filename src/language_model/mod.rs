use candle_core::{Device, Tensor, Error, Shape};
use candle_nn::Module;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokenizers::Tokenizer;

use crate::{GenerationConfig, Result, SmolError};

/// Supported model architectures
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Architecture {
    Llama,
    Gpt2,
    Phi,
    Mistral,
    Idefics,
}

/// Cache for key/value attention states
#[derive(Debug)]
pub struct KVCache {
    capacity: usize,
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
}

impl KVCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            keys: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }

    pub fn update(&mut self, key: Tensor, value: Tensor) -> Result<()> {
        // Check capacity
        if self.keys.len() >= self.capacity {
            return Err(SmolError::InferenceError("KV cache capacity exceeded".into()));
        }

        // Ensure tensors are contiguous for better memory access
        let key = key.contiguous()?;
        let value = value.contiguous()?;

        // Validate tensor shapes and devices
        let key_dims = key.dims();
        let value_dims = value.dims();
        
        if key_dims.len() != 4 || value_dims.len() != 4 {
            return Err(Error::UnexpectedShape {
                msg: format!("Expected 4D tensors for KV cache, got key: {:?}D, value: {:?}D",
                    key_dims.len(), value_dims.len()),
                expected: Shape::from(()),  // You'll need to specify the expected shape
                got: Shape::from(()),       // You'll need to specify the actual shape
            }.into());
        }

        if !key.device().same_device(value.device()) {
            return Err(SmolError::DeviceError(
                "Key and value tensors must be on the same device".into()
            ));
        }

        self.keys.push(key);
        self.values.push(value);
        Ok(())
    }

    pub fn clear(&mut self) {
        // Clear vectors to free memory
        self.keys.clear();
        self.values.clear();
        
        // Shrink capacity if it's much larger than needed
        if self.keys.capacity() > self.capacity * 2 {
            self.keys.shrink_to(self.capacity);
            self.values.shrink_to(self.capacity);
        }
    }

    pub fn get_cache(&self) -> Result<Option<(Tensor, Tensor)>> {
        if self.keys.is_empty() {
            return Ok(None);
        }

        // Concatenate all keys and values along sequence dimension
        let keys = Tensor::cat(&self.keys, 1)?.contiguous()?;
        let values = Tensor::cat(&self.values, 1)?.contiguous()?;

        Ok(Some((keys, values)))
    }
}

/// Language model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageModelConfig {
    pub architecture: Architecture,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    // Idefics specific configurations
    pub vision_encoder_layers: Option<usize>,     // Number of vision encoder layers
    pub vision_hidden_size: Option<usize>,        // Hidden size for vision encoder
    pub patch_size: Option<usize>,                // Size of image patches (512 for SmolVLM)
    pub num_visual_tokens: Option<usize>,         // Number of visual tokens per patch (64 for SmolVLM)
    pub compression_factor: Option<usize>,        // Image compression factor (9 for SmolVLM)
}

/// Core language model implementation
pub struct LanguageModel {
    config: LanguageModelConfig,
    tokenizer: Arc<Tokenizer>,
    device: Device,
    kv_cache: KVCache,
    token_embedding: candle_nn::Embedding,
    position_embedding: candle_nn::Embedding,
    qkv_proj: Vec<candle_nn::Linear>,
    o_proj: Vec<candle_nn::Linear>,
    layer_norm1: Vec<candle_nn::LayerNorm>,
    layer_norm2: Vec<candle_nn::LayerNorm>,
    ffn: Vec<candle_nn::Linear>,
    final_layer_norm: candle_nn::LayerNorm,
    lm_head: candle_nn::Linear,
    // Vision components
    vision_layer_norm: Vec<candle_nn::LayerNorm>,
    vision_qkv: Vec<candle_nn::Linear>,
    vision_proj: Vec<candle_nn::Linear>,
    vision_ffn: Vec<candle_nn::Linear>,
    vision_to_tokens: candle_nn::Linear,
}

impl LanguageModel {
    pub fn new(
        config: LanguageModelConfig,
        tokenizer: Arc<Tokenizer>,
        device: Device,
        vb: candle_nn::VarBuilder,
    ) -> Result<Self> {
        // Validate device compatibility
        match device {
            Device::Cpu => Ok(()),
            Device::Cuda(_) => {
                #[cfg(not(feature = "cuda"))]
                return Err(SmolError::DeviceError("CUDA support not enabled".into()));
                #[cfg(feature = "cuda")]
                Ok(())
            },
            _ => Err(SmolError::DeviceError("Unsupported device".into())),
        }?;

        // Create token embeddings
        let token_embedding = candle_nn::Embedding::new(
            Tensor::zeros((config.vocab_size, config.hidden_size), candle_core::DType::F32, &device)?,
            config.hidden_size,
        );

        let position_embedding = candle_nn::Embedding::new(
            Tensor::zeros((config.max_position_embeddings, config.hidden_size), candle_core::DType::F32, &device)?,
            config.hidden_size,
        );

        // Create QKV projection layers
        let mut qkv_proj = Vec::with_capacity(config.num_layers);
        let mut o_proj = Vec::with_capacity(config.num_layers);
        let mut layer_norm1 = Vec::with_capacity(config.num_layers);
        let mut layer_norm2 = Vec::with_capacity(config.num_layers);
        let mut ffn = Vec::with_capacity(config.num_layers);

        for layer_idx in 0..config.num_layers {
            qkv_proj.push(candle_nn::Linear::new(
                Tensor::zeros(
                    (config.hidden_size, 3 * config.hidden_size),
                    candle_core::DType::F32,
                    &device
                )?,
                None,
            ));

            o_proj.push(candle_nn::Linear::new(
                Tensor::zeros(
                    (config.hidden_size, config.hidden_size),
                    candle_core::DType::F32,
                    &device
                )?,
                None,
            ));

            layer_norm1.push(candle_nn::layer_norm(
                config.hidden_size,
                config.layer_norm_eps as f64,
                vb.pp(format!("layer_norm1.{}", layer_idx)),
            )?);

            layer_norm2.push(candle_nn::layer_norm(
                config.hidden_size,
                config.layer_norm_eps as f64,
                vb.pp(format!("layer_norm2.{}", layer_idx)),
            )?);

            ffn.push(candle_nn::Linear::new(
                Tensor::zeros(
                    (config.hidden_size, config.intermediate_size),
                    candle_core::DType::F32,
                    &device
                )?,
                None,
            ));
        }

        let final_layer_norm = candle_nn::layer_norm(
            config.hidden_size,
            config.layer_norm_eps as f64,
            vb.pp("final_layer_norm"),
        )?;

        let lm_head = candle_nn::Linear::new(
            Tensor::zeros(
                (config.hidden_size, config.vocab_size),
                candle_core::DType::F32,
                &device
            )?,
            None,
        );

        // Initialize vision components if needed
        let mut vision_layer_norm = Vec::with_capacity(config.vision_encoder_layers.unwrap_or(12));
        let mut vision_qkv = Vec::with_capacity(config.vision_encoder_layers.unwrap_or(12));
        let mut vision_proj = Vec::with_capacity(config.vision_encoder_layers.unwrap_or(12));
        let mut vision_ffn = Vec::with_capacity(config.vision_encoder_layers.unwrap_or(12));

        if let Some(vision_hidden_size) = config.vision_hidden_size {
            for layer_idx in 0..config.vision_encoder_layers.unwrap_or(12) {
                vision_layer_norm.push(candle_nn::layer_norm(
                    vision_hidden_size,
                    config.layer_norm_eps as f64,
                    vb.pp(format!("vision_layer_norm.{}", layer_idx)),
                )?);

                vision_qkv.push(candle_nn::Linear::new(
                    Tensor::zeros(
                        (vision_hidden_size, 3 * vision_hidden_size),
                        candle_core::DType::F32,
                        &device
                    )?,
                    None,
                ));

                vision_proj.push(candle_nn::Linear::new(
                    Tensor::zeros(
                        (vision_hidden_size, vision_hidden_size),
                        candle_core::DType::F32,
                        &device
                    )?,
                    None,
                ));

                vision_ffn.push(candle_nn::Linear::new(
                    Tensor::zeros(
                        (vision_hidden_size, config.intermediate_size),
                        candle_core::DType::F32,
                        &device
                    )?,
                    None,
                ));
            }
        }

        let vision_to_tokens = candle_nn::Linear::new(
            Tensor::zeros(
                (config.vision_hidden_size.unwrap_or(768), config.num_visual_tokens.unwrap_or(64)),
                candle_core::DType::F32,
                &device
            )?,
            None,
        );

        // Initialize model
        Ok(Self {
            kv_cache: KVCache::new(config.max_position_embeddings),
            config: config.clone(),
            tokenizer,
            device,
            token_embedding,
            position_embedding,
            qkv_proj,
            o_proj,
            layer_norm1,
            layer_norm2,
            ffn,
            final_layer_norm,
            lm_head,
            vision_layer_norm,
            vision_qkv,
            vision_proj,
            vision_ffn,
            vision_to_tokens,
        })
    }

    pub fn forward(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        // Implementation depends on architecture
        match self.config.architecture {
            Architecture::Llama => self.forward_llama(input_ids),
            Architecture::Gpt2 => self.forward_gpt2(input_ids),
            Architecture::Phi => self.forward_phi(input_ids),
            Architecture::Mistral => self.forward_mistral(input_ids),
            Architecture::Idefics => self.forward_idefics(input_ids),
        }
    }

    fn forward_llama(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        // Get embeddings
        let embeddings = self.token_embedding(input_ids)?;
        
        // Apply rotary position embeddings (RoPE)
        let position_ids = Tensor::arange(0i64, input_ids.dim(1)? as i64, &self.device)?;
        let rotary_emb = self.get_rotary_embedding(&position_ids, self.config.rope_theta)?;
        
        let mut hidden_states = embeddings;
        
        // Process through transformer layers
        for layer_idx in 0..self.config.num_layers {
            // Self attention
            let qkv = self.qkv_proj[layer_idx].forward(&hidden_states)?;
            let (q, k, v) = self.split_qkv(&qkv, self.config.num_attention_heads)?;
            
            // Apply rotary embeddings to q and k
            let q = self.apply_rotary_emb(&q, &rotary_emb)?;
            let k = self.apply_rotary_emb(&k, &rotary_emb)?;
            
            // Update KV cache
            self.kv_cache.update(k.clone(), v.clone())?;
            
            // Compute attention scores and weighted sum
            let attention_weights = (q.matmul(&k.transpose(2, 3)?)? / (self.config.hidden_size as f64).sqrt())?;
            let attention_weights = candle_nn::ops::softmax(&attention_weights, 3)?;
            let attention_output = attention_weights.matmul(&v)?;
            
            // Project back to hidden size
            let attention_output = self.o_proj[layer_idx].forward(&attention_output)?;
            
            // Add & Norm
            hidden_states = hidden_states.add(&attention_output)?;
            
            // Feed Forward Network
            let ffn_output = self.ffn[layer_idx].forward(&hidden_states)?;
            hidden_states = self.layer_norm2[layer_idx].forward(&(hidden_states + ffn_output)?)?;
        }
        
        // Final layer norm
        let output = self.final_layer_norm.forward(&hidden_states)?;
        
        // Project to vocab size
        let logits = self.lm_head.forward(&output)?;
        
        Ok(logits)
    }

    fn forward_gpt2(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        // Get token embeddings
        let token_embeddings = self.token_embedding.forward(input_ids)?;
        
        // Get position embeddings
        let seq_length = input_ids.dim(1)?;
        let position_ids = Tensor::arange(0i64, seq_length as i64, &self.device)?;
        let position_embeddings = self.position_embedding.forward(&position_ids)?;
        
        // Combine embeddings
        let mut hidden_states = (token_embeddings + position_embeddings)?;
        
        // Process through transformer layers
        for layer_idx in 0..self.config.num_layers {
            // Layer norm before attention
            let norm1_output = self.layer_norm1[layer_idx].forward(&hidden_states)?;
            
            // Self attention
            let qkv_output = self.qkv_proj[layer_idx].forward(&norm1_output)?;
            let (q, k, v) = self.split_heads(&qkv_output, self.config.num_attention_heads)?;
            
            // Update KV cache
            self.kv_cache.update(k.clone(), v.clone())?;
            
            // Compute attention
            let scale = 1.0 / (self.config.hidden_size as f64 / self.config.num_attention_heads as f64).sqrt();
            let attention_weights = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            let attention_weights = candle_nn::ops::softmax(&attention_weights, 3)?;
            let attention_output = attention_weights.matmul(&v)?;
            
            // Project attention output
            let attention_output = self.o_proj[layer_idx].forward(&attention_output)?;
            
            // Residual connection
            hidden_states = hidden_states.add(&attention_output)?;
            
            // Layer norm before FFN
            let norm2_output = self.layer_norm2[layer_idx].forward(&hidden_states)?;
            
            // Feed Forward Network
            let intermediate_output = self.ffn[layer_idx].forward(&norm2_output)?;
            let intermediate_output = intermediate_output.gelu()?;
            let ffn_output = self.o_proj[layer_idx].forward(&intermediate_output)?;
            
            // Residual connection
            hidden_states = hidden_states.add(&ffn_output)?;
        }
        
        // Final layer norm
        let output = self.final_layer_norm.forward(&hidden_states)?;
        
        // Project to vocabulary
        let logits = self.lm_head.forward(&output)?;
        
        Ok(logits)
    }

    fn forward_phi(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        // Get embeddings
        let embeddings = self.token_embedding.forward(input_ids)?;
        
        // Apply partial rotary embeddings (Phi uses partial rotary embeddings)
        let seq_length = input_ids.dim(1)?;
        let position_ids = Tensor::arange(0i64, seq_length as i64, &self.device)?;
        let rotary_emb = self.get_partial_rotary_embedding(&position_ids)?;
        
        let mut hidden_states = embeddings;
        
        // Process through transformer layers
        for layer_idx in 0..self.config.num_layers {
            // Layer norm before attention
            let norm1_output = self.layer_norm1[layer_idx].forward(&hidden_states)?;
            
            // Self attention with parallel attention
            let qkv = self.qkv_proj[layer_idx].forward(&norm1_output)?;
            let (q, k, v) = self.split_qkv(&qkv, self.config.num_attention_heads)?;
            
            // Apply partial rotary embeddings to q and k
            let (q_rot, q_pass) = self.split_rotary_embedding(&q)?;
            let (k_rot, k_pass) = self.split_rotary_embedding(&k)?;
            let q_rot = self.apply_rotary_emb(&q_rot, &rotary_emb)?;
            let k_rot = self.apply_rotary_emb(&k_rot, &rotary_emb)?;
            let q = self.merge_rotary_embedding(q_rot, q_pass)?;
            let k = self.merge_rotary_embedding(k_rot, k_pass)?;
            
            // Update KV cache
            self.kv_cache.update(k.clone(), v.clone())?;
            
            // Parallel attention mechanism (unique to Phi)
            let attention_weights = (q.matmul(&k.transpose(2, 3)?)? / (self.config.hidden_size as f64).sqrt())?;
            let attention_weights = candle_nn::ops::softmax(&attention_weights, 3)?;
            let attention_output = attention_weights.matmul(&v)?;
            
            // Project attention output
            let attention_output = self.o_proj[layer_idx].forward(&attention_output)?;
            
            // First residual connection
            hidden_states = hidden_states.add(&attention_output)?;
            
            // Layer norm before MLP
            let norm2_output = self.layer_norm2[layer_idx].forward(&hidden_states)?;
            
            // MLP with parallel layers
            let intermediate_output = self.ffn[layer_idx].forward(&norm2_output)?;
            let intermediate_parallel = self.ffn[layer_idx].forward(&norm2_output)?;
            
            // Activation functions
            let intermediate_output = intermediate_output.gelu()?;
            let intermediate_parallel = self.ffn[layer_idx].forward(&intermediate_parallel)?;
            
            // Combine parallel paths
            let mlp_output = self.o_proj[layer_idx].forward(&(intermediate_output * intermediate_parallel)?)?;
            
            // Second residual connection
            hidden_states = hidden_states.add(&mlp_output)?;
        }
        
        // Final layer norm
        let output = self.final_layer_norm.forward(&hidden_states)?;
        
        // Project to vocabulary
        let logits = self.lm_head.forward(&output)?;
        
        Ok(logits)
    }

    fn forward_mistral(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        // Get embeddings
        let embeddings = self.token_embedding.forward(input_ids)?;
        
        // Apply sliding window attention with rotary embeddings
        let seq_length = input_ids.dim(1)?;
        let position_ids = Tensor::arange(0i64, seq_length as i64, &self.device)?;
        let rotary_emb = self.get_rotary_embedding(&position_ids, self.config.rope_theta)?;
        
        let mut hidden_states = embeddings;
        
        // Process through transformer layers
        for layer_idx in 0..self.config.num_layers {
            // Pre-attention layer norm
            let norm1_output = self.layer_norm1[layer_idx].forward(&hidden_states)?;
            
            // Sliding window attention
            let qkv = self.qkv_proj[layer_idx].forward(&norm1_output)?;
            let (q, k, v) = self.split_qkv(&qkv, self.config.num_attention_heads)?;
            
            // Apply rotary embeddings
            let q = self.apply_rotary_emb(&q, &rotary_emb)?;
            let k = self.apply_rotary_emb(&k, &rotary_emb)?;
            
            // Update KV cache with sliding window
            self.kv_cache.update(k.clone(), v.clone())?;
            
            // Apply sliding window attention mask
            let window_size = 4096; // Mistral's default sliding window size
            let attention_mask = self.create_sliding_window_mask(seq_length, window_size)?;
            
            // Compute attention with sliding window
            let scale = 1.0 / (self.config.hidden_size as f64 / self.config.num_attention_heads as f64).sqrt();
            let mut attention_weights = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            attention_weights = (attention_weights + attention_mask)?;
            let attention_weights = candle_nn::ops::softmax(&attention_weights, 3)?;
            let attention_output = attention_weights.matmul(&v)?;
            
            // Project attention output
            let attention_output = self.o_proj[layer_idx].forward(&attention_output)?;
            
            // First residual connection
            hidden_states = hidden_states.add(&attention_output)?;
            
            // Pre-ffn layer norm
            let norm2_output = self.layer_norm2[layer_idx].forward(&hidden_states)?;
            
            // Feed Forward Network with GQA (Grouped Query Attention)
            let gate_output = self.ffn[layer_idx].forward(&norm2_output)?;
            let gate_output = candle_nn::ops::silu(&gate_output)?;
            
            let up_output = self.ffn[layer_idx].forward(&norm2_output)?;
            let down_output = self.o_proj[layer_idx].forward(&(gate_output * up_output)?)?;
            
            // Second residual connection
            hidden_states = hidden_states.add(&down_output)?;
        }
        
        // Final layer norm
        let output = self.final_layer_norm.forward(&hidden_states)?;
        
        // Project to vocabulary
        let logits = self.lm_head.forward(&output)?;
        
        Ok(logits)
    }

    fn forward_idefics(&mut self, input_ids: &Tensor) -> Result<Tensor> {
        // Get embeddings for text tokens
        let text_embeddings = self.token_embedding.forward(input_ids)?;
        
        // Process image patches if present in the input
        let mut hidden_states = if let Some(image_patches) = self.get_image_patches(input_ids)? {
            // Image processing pipeline
            let image_embeddings = self.process_image_patches(image_patches)?;
            
            // Combine text and image embeddings
            Tensor::cat(&[text_embeddings, image_embeddings], 1)?
        } else {
            text_embeddings
        };

        // Apply transformer layers
        for layer_idx in 0..self.config.num_layers {
            // Pre-attention layer norm
            let norm1_output = self.layer_norm1[layer_idx].forward(&hidden_states)?;
            
            // Self attention with sliding window
            let qkv = self.qkv_proj[layer_idx].forward(&norm1_output)?;
            let (q, k, v) = self.split_qkv(&qkv, self.config.num_attention_heads)?;
            
            // Apply rotary embeddings
            let position_ids = Tensor::arange(0i64, hidden_states.dim(1)? as i64, &self.device)?;
            let rotary_emb = self.get_rotary_embedding(&position_ids, self.config.rope_theta)?;
            let q = self.apply_rotary_emb(&q, &rotary_emb)?;
            let k = self.apply_rotary_emb(&k, &rotary_emb)?;
            
            // Update KV cache
            self.kv_cache.update(k.clone(), v.clone())?;
            
            // Compute attention with image-aware masking
            let scale = 1.0 / (self.config.hidden_size as f64 / self.config.num_attention_heads as f64).sqrt();
            let mut attention_weights = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            
            // Apply image-aware attention mask
            if let Some(mask) = self.create_image_aware_mask(&hidden_states)? {
                attention_weights = (attention_weights + mask)?;
            }
            
            let attention_weights = candle_nn::ops::softmax(&attention_weights, 3)?;
            let attention_output = attention_weights.matmul(&v)?;
            
            // Project attention output
            let attention_output = self.o_proj[layer_idx].forward(&attention_output)?;
            
            // First residual connection
            hidden_states = hidden_states.add(&attention_output)?;
            
            // Pre-ffn layer norm
            let norm2_output = self.layer_norm2[layer_idx].forward(&hidden_states)?;
            
            // Feed Forward Network
            let gate_output = self.ffn[layer_idx].forward(&norm2_output)?;
            let gate_output = candle_nn::ops::silu(&gate_output)?;
            
            let up_output = self.ffn[layer_idx].forward(&norm2_output)?;
            let down_output = self.o_proj[layer_idx].forward(&(gate_output * up_output)?)?;
            
            // Second residual connection
            hidden_states = hidden_states.add(&down_output)?;
        }
        
        // Final layer norm
        let output = self.final_layer_norm.forward(&hidden_states)?;
        
        // Project to vocabulary
        let logits = self.lm_head.forward(&output)?;
        
        Ok(logits)
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        config: &GenerationConfig,
    ) -> Result<String> {
        let tokens = self.tokenizer.encode(prompt, true)?;
        let input_ids = Tensor::new(tokens.get_ids(), &self.device)?;
        
        let mut generated_tokens = Vec::new();
        let mut current_length = 0;
        
        while current_length < config.max_tokens {
            let logits = self.forward(&input_ids)?;
            let next_token = self.sample_token(&logits, config.temperature, config.top_p)?;
            
            if self.is_stop_token(next_token, &config.stop_sequences) {
                break;
            }
            
            generated_tokens.push(next_token);
            current_length += 1;
        }
        
        let decoded = self.tokenizer.decode(&generated_tokens, true)?;
        Ok(decoded)
    }

    fn sample_token(&self, logits: &Tensor, temperature: f32, _top_p: f32) -> Result<u32> {
        // Get the last token's logits
        let last_logits = logits.get(logits.dim(0)? - 1)?.get(logits.dim(1)? - 1)?;
        
        // Apply temperature scaling
        let scaled_logits = if temperature > 0.0 && temperature != 1.0 {
            let temp = Tensor::new(temperature as f64, &self.device)?;
            last_logits.div(&temp)?
        } else {
            last_logits
        };
        
        // Convert to probabilities with softmax
        let probs = candle_nn::ops::softmax(&scaled_logits, 0)?;
        
        // For now, we'll just use a simple argmax (greedy) approach to get started
        // We can add more sophisticated sampling later
        let next_token = probs.argmax(0)?;
        Ok(next_token.to_scalar::<u32>()?)
    }

    fn is_stop_token(&self, token: u32, stop_sequences: &[String]) -> bool {
        if stop_sequences.is_empty() {
            return false;
        }
        
        // Get the token as a string
        let token_str = match self.tokenizer.decode(&[token], false) {
            Ok(s) => s,
            Err(_) => return false,
        };
        
        // Check if the token is a complete stop sequence or part of one
        for stop_seq in stop_sequences {
            if &token_str == stop_seq {
                return true;
            }
        }
        
        false
    }

    fn split_qkv(&self, qkv: &Tensor, num_heads: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let dims = qkv.dims();
        if dims.len() != 3 {
            return Err(SmolError::ShapeError(format!(
                "Expected 3D tensor for QKV, got {:?}D",
                dims.len()
            )));
        }
        
        let batch_size = dims[0];
        let seq_length = dims[1];
        let hidden_size = dims[2];
        let head_size = hidden_size / (3 * num_heads);

        // Validate dimensions
        if hidden_size % (3 * num_heads) != 0 {
            return Err(SmolError::ShapeError(format!(
                "Hidden size {} must be divisible by 3 * num_heads {}",
                hidden_size, 3 * num_heads
            )));
        }

        // Reshape and transpose to get separate q, k, v
        let qkv = qkv.reshape((batch_size, seq_length, 3, num_heads, head_size))?;
        let qkv = qkv.transpose(2, 3)?; // Move heads before the qkv split
        
        // Split into q, k, v with proper error handling
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.contiguous()?;

        Ok((q, k, v))
    }

    fn split_heads(&self, x: &Tensor, num_heads: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let dims = x.dims();
        let batch_size = dims[0];
        let seq_length = dims[1];
        let three_times_hidden_size = dims[2];
        let hidden_size = three_times_hidden_size / 3;
        let head_size = hidden_size / num_heads;

        // Split into three parts for q, k, v
        let q = x.narrow(2, 0, hidden_size)?;
        let k = x.narrow(2, hidden_size, hidden_size)?;
        let v = x.narrow(2, 2 * hidden_size, hidden_size)?;

        // Reshape each to include num_heads dimension
        let q = q.reshape(&[batch_size, seq_length, num_heads, head_size])?.transpose(1, 2)?;
        let k = k.reshape(&[batch_size, seq_length, num_heads, head_size])?.transpose(1, 2)?;
        let v = v.reshape(&[batch_size, seq_length, num_heads, head_size])?.transpose(1, 2)?;

        Ok((q, k, v))
    }

    fn get_rotary_embedding(&self, position_ids: &Tensor, theta: f32) -> Result<Tensor> {
        let dims = position_ids.dims();
        if dims.is_empty() {
            return Err(SmolError::ShapeError("Empty position_ids tensor".into()));
        }
        
        let seq_length = dims[dims.len() - 1];
        let dim = self.config.hidden_size / self.config.num_attention_heads;
        
        // Validate dimensions
        if dim % 2 != 0 {
            return Err(SmolError::ShapeError(
                "Head dimension must be even for rotary embeddings".into()
            ));
        }

        // Create inverse frequency buffer
        let inv_freq: Vec<f32> = (0..dim/2)
            .map(|i| 1.0 / theta.powf(2.0 * i as f32 / dim as f32))
            .collect();
        
        let inv_freq_tensor = Tensor::new(inv_freq, &self.device)?;
        
        // Compute sinusoidal positions
        let sinusoid_inp = position_ids
            .to_dtype(candle_core::DType::F32)?
            .matmul(&inv_freq_tensor.reshape(&[1, dim/2])?)?;
        
        let sin = sinusoid_inp.sin()?;
        let cos = sinusoid_inp.cos()?;
        
        // Stack sin and cos and reshape for broadcasting
        let rotary = Tensor::stack(&[sin, cos], dim/2)?
            .reshape(&[seq_length, dim])?
            .expand(&[1, 1, seq_length, dim])?
            .contiguous()?;
            
        Ok(rotary)
    }

    fn get_partial_rotary_embedding(&self, position_ids: &Tensor) -> Result<Tensor> {
        // Phi uses partial rotary embeddings - only apply to a portion of the dimensions
        let rotary_dim = self.config.hidden_size / 4; // Typically uses 25% of dimensions
        let dims = position_ids.dims();
        let seq_length = dims[dims.len() - 1];
        
        // Add this line to define dim
        let dim = rotary_dim;
        
        let inv_freq: Vec<f32> = (0..rotary_dim/2)
            .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / rotary_dim as f32))
            .collect();
            
        let inv_freq_tensor = Tensor::new(inv_freq, &self.device)?;
        let sinusoid_inp = position_ids.matmul(&inv_freq_tensor.reshape(&[1, rotary_dim/2])?)?;
        
        let sin = sinusoid_inp.sin()?;
        let cos = sinusoid_inp.cos()?;
        
        // Stack and reshape for partial rotary dimension
        let rotary = Tensor::stack(&[sin, cos], dim/2)?
            .reshape(&[seq_length, rotary_dim])?
            .expand(&[1, 1, seq_length, rotary_dim])?;
            
        Ok(rotary)
    }

    fn apply_rotary_emb(&self, x: &Tensor, rotary_emb: &Tensor) -> Result<Tensor> {
        // Validate input shapes
        let x_dims = x.dims();
        let rotary_dims = rotary_emb.dims();
        
        if x_dims.len() != 4 || rotary_dims.len() != 4 {
            return Err(SmolError::ShapeError(format!(
                "Expected 4D tensors, got x: {:?}D, rotary: {:?}D",
                x_dims.len(), rotary_dims.len()
            )));
        }

        let (sin, cos) = self.split_rotary_components(rotary_emb)?;
        
        // Get dimension size for chunking
        let dim = x_dims[3];
        
        // Split input into chunks for rotation
        let (x1, x2) = self.chunk_tensor(x, 2, dim/2)?;
        
        // Apply rotation using complex multiplication
        let x1_rot = x1.cos()?.mul(&cos)?.sub(&x1.sin()?.mul(&sin)?)?;
        let x2_rot = x2.cos()?.mul(&sin)?.add(&x2.sin()?.mul(&cos)?)?;
        
        // Concatenate rotated chunks
        Tensor::cat(&[x1_rot, x2_rot], dim/2)?.contiguous().map_err(SmolError::from)
    }

    fn create_sliding_window_mask(&self, seq_length: usize, window_size: usize) -> Result<Tensor> {
        // Create causal mask
        let mut mask = vec![f32::NEG_INFINITY; seq_length * seq_length];
        for i in 0..seq_length {
            for j in 0..=i {
                if i - j < window_size {
                    mask[i * seq_length + j] = 0.0;
                }
            }
        }
        
        // Create tensor and reshape for broadcasting
        let mask = Tensor::new(mask, &self.device)?
            .reshape(&[1, 1, seq_length, seq_length])?;
            
        Ok(mask)
    }

    // Additional helper methods needed by the above implementations
    fn split_rotary_components(&self, rotary_emb: &Tensor) -> Result<(Tensor, Tensor)> {
        let dims = rotary_emb.dims();
        let last_dim = dims[dims.len() - 1];
        let sin = rotary_emb.narrow(dims.len() - 1, 0, last_dim/2)?;
        let cos = rotary_emb.narrow(dims.len() - 1, last_dim/2, last_dim/2)?;
        Ok((sin, cos))
    }

    fn split_rotary_embedding(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let dims = x.dims();
        let hidden_dim = dims[dims.len() - 1];
        let rotary_dim = hidden_dim / 2;  // Split in half for partial rotary
        
        let rotary = x.narrow(dims.len() - 1, 0, rotary_dim)?;
        let pass = x.narrow(dims.len() - 1, rotary_dim, rotary_dim)?;
        Ok((rotary, pass))
    }

    fn merge_rotary_embedding(&self, rotary: Tensor, pass: Tensor) -> Result<Tensor> {
        let dim = rotary.dims()[rotary.dims().len() - 1];
        Ok(Tensor::cat(&[rotary, pass], dim/2)?)
    }

    fn chunk_tensor(&self, tensor: &Tensor, chunks: usize, dim: usize) -> Result<(Tensor, Tensor)> {
        let dims = tensor.dims();
        let chunk_size = dims[dim] / chunks;
        let t1 = tensor.narrow(dim, 0, chunk_size)?;
        let t2 = tensor.narrow(dim, chunk_size, chunk_size)?;
        Ok((t1, t2))
    }

    fn get_image_patches(&self, input_ids: &Tensor) -> Result<Option<Tensor>> {
        // Check if input contains image tokens
        let image_token_id = self.tokenizer.token_to_id("<image>").ok_or(SmolError::TokenizerError("Image token not found".into()))?;
        let ids = input_ids.to_vec1::<u32>()?;
        
        if !ids.contains(&image_token_id) {
            return Ok(None);
        }
        
        // Extract image data from special tokens
        let mut patches = Vec::new();
        let mut i = 0;
        while i < ids.len() {
            if ids[i] == image_token_id {
                // Extract patch data between image tokens
                let mut patch_data = Vec::new();
                i += 1;
                while i < ids.len() && ids[i] != image_token_id {
                    patch_data.push(ids[i]);
                    i += 1;
                }
                if !patch_data.is_empty() {
                    let patch = Tensor::new(patch_data, &self.device)?;
                    patches.push(patch);
                }
            }
            i += 1;
        }
        
        if patches.is_empty() {
            Ok(None)
        } else {
            // Stack patches into a single tensor
            let patches = Tensor::stack(&patches, 0)?;
            Ok(Some(patches))
        }
    }

    fn process_image_patches(&self, patches: Tensor) -> Result<Tensor> {
        let patch_size = self.config.patch_size.unwrap_or(512);
        let compression_factor = self.config.compression_factor.unwrap_or(9);
        let num_visual_tokens = self.config.num_visual_tokens.unwrap_or(64);
        
        // Reshape patches to [batch_size, num_patches, patch_size, patch_size, channels]
        let batch_size = patches.dims()[0];
        let patches = patches.reshape(&[batch_size, patch_size, patch_size, 3])?;
        
        // Apply pixel shuffle compression (9x reduction)
        let _compressed_size = patch_size / compression_factor;
        let _width = patches.dims()[2];
        let compressed = self.apply_pixel_shuffle(&patches, compression_factor)?;
        
        // Process through vision encoder
        let mut hidden_states = compressed;
        let vision_hidden_size = self.config.vision_hidden_size.unwrap_or(768);
        
        // Vision encoder layers
        for layer_idx in 0..self.config.vision_encoder_layers.unwrap_or(12) {
            // Layer norm
            hidden_states = self.vision_layer_norm[layer_idx].forward(&hidden_states)?;
            
            // Self attention
            let qkv = self.vision_qkv[layer_idx].forward(&hidden_states)?;
            let (q, k, v) = self.split_heads(&qkv, num_visual_tokens)?;
            
            let attention_weights = (q.matmul(&k.transpose(2, 3)?)? / (vision_hidden_size as f64).sqrt())?;
            let attention_weights = candle_nn::ops::softmax(&attention_weights, 3)?;
            let attention_output = attention_weights.matmul(&v)?;
            
            // Project back
            hidden_states = self.vision_proj[layer_idx].forward(&attention_output)?;
            
            // FFN
            let ffn_output = self.vision_ffn[layer_idx].forward(&hidden_states)?;
            hidden_states = (hidden_states + ffn_output)?;
        }
        
        // Project to visual tokens
        let visual_tokens = self.vision_to_tokens.forward(&hidden_states)?;
        
        Ok(visual_tokens)
    }

    fn apply_pixel_shuffle(&self, input: &Tensor, factor: usize) -> Result<Tensor> {
        let dims = input.dims();
        let batch_size = dims[0];
        let height = dims[1];
        let _width = dims[2];
        let channels = dims[3];
        
        // Reshape for pixel shuffle
        let output_size = height / factor;
        let mut output = input.reshape(&[
            batch_size,
            output_size,
            factor,
            output_size,
            factor,
            channels
        ])?;
        
        // Permute dimensions
        output = output.permute((0, 1, 3, 2, 4, 5))?;
        
        // Final reshape
        output = output.reshape(&[
            batch_size,
            output_size,
            output_size,
            factor * factor * channels
        ])?;
        
        Ok(output)
    }

    fn create_image_aware_mask(&self, hidden_states: &Tensor) -> Result<Option<Tensor>> {
        let seq_length = hidden_states.dim(1)?;
        
        // Create causal mask base
        let mut mask = vec![f32::NEG_INFINITY; seq_length * seq_length];
        
        // Find image token positions
        let image_positions = self.find_image_token_positions(hidden_states)?;
        
        if image_positions.is_empty() {
            return Ok(None);
        }
        
        // Allow bidirectional attention within image tokens
        for &start_pos in &image_positions {
            let num_tokens = self.config.num_visual_tokens.unwrap_or(64);
            for i in start_pos..start_pos + num_tokens {
                for j in start_pos..start_pos + num_tokens {
                    if i < seq_length && j < seq_length {
                        mask[i * seq_length + j] = 0.0;
                    }
                }
            }
        }
        
        // Create tensor and reshape for broadcasting
        let mask = Tensor::new(mask, &self.device)?
            .reshape(&[1, 1, seq_length, seq_length])?;
            
        Ok(Some(mask))
    }

    fn find_image_token_positions(&self, hidden_states: &Tensor) -> Result<Vec<usize>> {
        let seq_length = hidden_states.dim(1)?;
        let mut positions = Vec::new();
        
        // Get the embedding of the image token for comparison
        let image_token_id = self.tokenizer.token_to_id("<image>").ok_or(SmolError::TokenizerError("Image token not found".into()))?;
        let image_embedding = self.token_embedding(&Tensor::new(&[image_token_id], &self.device)?)?;
        
        // Compare each position's embedding with the image token embedding
        for pos in 0..seq_length {
            let pos_embedding = hidden_states.narrow(1, pos, 1)?;
            let similarity = pos_embedding.matmul(&image_embedding.transpose(0, 1)?)?;
            
            // If similarity is above threshold, consider it an image token
            if similarity.to_scalar::<f32>()? > 0.9 {
                positions.push(pos);
            }
        }
        
        Ok(positions)
    }

    fn token_embedding(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.token_embedding.forward(input_ids).map_err(SmolError::from)
    }
} 