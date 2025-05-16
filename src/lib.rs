use serde::{Deserialize, Serialize};
use std::sync::Arc;

mod config;
mod model;
mod inference;
mod language_model;
mod error;
#[cfg(feature = "wasm")]
mod wasm;

pub use config::ModelConfig;
pub use model::{Model, ModelType};
pub use inference::{InferenceEngine, InferenceResult};
pub use language_model::{LanguageModel, LanguageModelConfig, Architecture};
pub use error::{SmolError, Result};
#[cfg(feature = "wasm")]
pub use wasm::{WasmLanguageModel, WasmGenerationConfig};

/// Configuration for generative AI parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    /// Temperature for controlling randomness (0.0 to 1.0)
    pub temperature: f32,
    /// Maximum number of tokens to generate
    pub max_tokens: usize,
    /// Top-p sampling parameter
    pub top_p: f32,
    /// System prompt to guide the model's behavior
    pub system_prompt: Option<String>,
    /// Stop sequences that will halt generation
    pub stop_sequences: Vec<String>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            max_tokens: 1024,
            top_p: 0.9,
            system_prompt: None,
            stop_sequences: vec![],
        }
    }
}
