# smol-rs

A Rust library for running inference on language and multimodal models with generative AI capabilities.

## Supported Architectures

### Language Models
1. **Llama**
   - Rotary Position Embeddings (RoPE)
   - Key-value caching for efficient inference
   - Standard transformer architecture with self-attention
   - Layer normalization and feed-forward networks
   - Best for: General language tasks and instruction following

2. **GPT-2**
   - Traditional positional embeddings
   - Token and position embeddings (wte and wpe)
   - Pre-norm architecture with layer normalization
   - Best for: Text generation and completion tasks

3. **Phi**
   - Partial rotary embeddings
   - Parallel attention mechanism
   - Parallel MLP architecture
   - Combined parallel paths in feed-forward network
   - GELU and linear activations
   - Best for: Efficient processing with parallel computation

4. **Mistral**
   - Sliding window attention (4096 window size)
   - Rotary embeddings
   - Grouped Query Attention (GQA)
   - SiLU activation in feed-forward network
   - Gate, up, and down projections
   - Best for: Long sequence processing

5. **Idefics** (Multimodal)
   - Vision-language capabilities
   - 512×512 image patch processing
   - 64 visual tokens per patch encoding
   - 93M parameter vision encoder
   - 9x image compression using pixel shuffle
   - Bidirectional attention for image tokens
   - Special token handling for image/text interleaving
   - Best for: Mixed image-text tasks (SmolVLM models)

## Core Features

- Support for both language-only and multimodal architectures
- Configurable inference parameters (temperature, max tokens, etc.)
- GPU acceleration support (via CUDA)
- Async-first API design
- Memory and performance optimization options
- System prompt configuration
- Tokenization support
- Key-value caching for efficient inference
- Support for both traditional and rotary position embeddings
- Flexible attention mechanisms (standard, sliding window, parallel)
- Image processing capabilities for multimodal models

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
smol-rs = "0.1.0"
```

## Usage

> **Note**: The examples below show the ideal API usage. The current implementation may not yet fully support direct LanguageModelConfig setting through the InferenceEngine constructor. These examples represent the target design that may be implemented in future versions.

### Language Model Example

```rust
use smol_rs::{
    Model, ModelType, ModelConfig, GenerationConfig, LanguageModelConfig,
    InferenceEngine, Architecture,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create model config for loading
    let model_config = ModelConfig::default();
    
    // Load the model
    let model = Model::load("path/to/model", ModelType::Onnx)?;
    
    // Create language model config with architecture specification
    let lang_model_config = LanguageModelConfig {
        architecture: Architecture::Llama,
        // ... other language model parameters ...
    };
    
    // Configure generation parameters
    let generation_config = GenerationConfig {
        temperature: 0.7,
        max_tokens: 1024,
        top_p: 0.9,
        system_prompt: Some("You are a helpful assistant.".to_string()),
        stop_sequences: vec!["\n".to_string()],
    };
    
    // Create and initialize the inference engine
    let engine = InferenceEngine::new(model, model_config, generation_config).await?;
    
    // Run inference
    let result = engine.generate("What is the meaning of life?").await?;
    println!("Generated text: {}", result);
    
    Ok(())
}
```

### Multimodal Example (Idefics/SmolVLM)

```rust
use smol_rs::{
    Model, ModelType, ModelConfig, GenerationConfig, LanguageModelConfig,
    InferenceEngine, Architecture,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create basic model config
    let model_config = ModelConfig::default();
    
    // Load the model
    let model = Model::load("path/to/model", ModelType::Onnx)?;
    
    // Configure language model with architecture and vision settings
    let lang_model_config = LanguageModelConfig {
        architecture: Architecture::Idefics,
        vision_encoder_layers: Some(12),
        vision_hidden_size: Some(768),
        patch_size: Some(512),
        num_visual_tokens: Some(64),
        compression_factor: Some(9),
        // ... other necessary language model parameters ...
    };
    
    // Configure generation
    let generation_config = GenerationConfig::default();
    
    // Create and initialize the inference engine
    let engine = InferenceEngine::new(model, model_config, generation_config).await?;
    
    // Run multimodal inference
    let result = engine.generate(
        "Describe this image: <image>[image_data]"
    ).await?;
    println!("Generated description: {}", result);
    
    Ok(())
}
```

## Configuration

### Model Configuration

The `ModelConfig` struct allows you to configure various aspects of model loading and inference:

- `model_path`: Path to the model file
- `num_threads`: Number of threads to use for inference
- `use_gpu`: Enable GPU acceleration (requires CUDA feature)
- `memory_settings`: Configure memory usage and pooling
- `optimization`: Set quantization and optimization levels

### Language Model Configuration

The `LanguageModelConfig` struct specifies the model architecture and parameters:

- `architecture`: Choose from supported model architectures (Llama, Gpt2, Phi, Mistral, Idefics)
- `vocab_size`: Size of the vocabulary
- `hidden_size`: Hidden dimension size
- `intermediate_size`: Intermediate dimension size in feed-forward networks
- `num_layers`: Number of transformer layers
- `num_attention_heads`: Number of attention heads
- `max_position_embeddings`: Maximum sequence length
- Vision-specific settings (for multimodal models):
  - `vision_encoder_layers`: Number of vision encoder layers
  - `vision_hidden_size`: Hidden size for vision processing
  - `patch_size`: Size of image patches
  - `num_visual_tokens`: Number of visual tokens per patch
  - `compression_factor`: Image compression factor

### Generation Configuration

The `GenerationConfig` struct controls the generation parameters:

- `temperature`: Controls randomness (0.0 to 1.0)
- `max_tokens`: Maximum number of tokens to generate
- `top_p`: Top-p sampling parameter
- `system_prompt`: Optional system prompt for guidance
- `stop_sequences`: Sequences that will halt generation

## Implementation Note

The current implementation has a design gap between the ModelConfig and LanguageModelConfig. While the LanguageModelConfig contains the architecture field needed for specifying models like Idefics (used in SmolVLM), the public API doesn't yet provide a straightforward way to set this during inference engine initialization. This will be addressed in future updates.

## Features

Enable optional features in your `Cargo.toml`:

```toml
[dependencies]
smol-rs = { version = "0.1.0", features = ["cuda"] }
```

Available features:
- `cuda`: Enables GPU acceleration support
- `vision`: Enables support for multimodal models (Idefics architecture)

## License

This project is licensed under the MIT License - see the LICENSE file for details. 