use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Configuration for model inference
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Path to the model file
    pub model_path: PathBuf,
    
    /// Number of threads to use for inference
    pub num_threads: Option<usize>,
    
    /// Whether to use GPU acceleration if available
    pub use_gpu: bool,
    
    /// Memory settings
    pub memory_settings: MemorySettings,
    
    /// Model-specific optimization settings
    pub optimization: OptimizationSettings,
}

/// Memory-related settings
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySettings {
    /// Maximum memory to use (in bytes)
    pub max_memory: usize,
    
    /// Whether to use memory pooling
    pub use_memory_pool: bool,
}

/// Optimization settings for inference
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationSettings {
    /// Enable dynamic batching
    pub enable_dynamic_batching: bool,
    
    /// Quantization mode
    pub quantization: QuantizationMode,
    
    /// Optimization level (0-3)
    pub optimization_level: u8,
}

/// Quantization modes for model optimization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum QuantizationMode {
    /// No quantization
    None,
    /// INT8 quantization
    Int8,
    /// FP16 quantization
    Fp16,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            num_threads: None,
            use_gpu: false,
            memory_settings: MemorySettings {
                max_memory: 1024 * 1024 * 1024, // 1GB
                use_memory_pool: true,
            },
            optimization: OptimizationSettings {
                enable_dynamic_batching: true,
                quantization: QuantizationMode::None,
                optimization_level: 1,
            },
        }
    }
} 