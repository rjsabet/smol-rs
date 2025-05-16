use thiserror::Error;

#[derive(Error, Debug)]
pub enum SmolError {
    #[error("Device error: {0}")]
    DeviceError(String),

    #[error("Shape error: {0}")]
    ShapeError(String),

    #[error("Inference error: {0}")]
    InferenceError(String),

    #[error("Config error: {0}")]
    ConfigError(String),

    #[error("Tokenizer error: {0}")]
    TokenizerError(String),

    #[error("Model load error: {0}")]
    ModelLoadError(String),

    #[error("Candle error: {0}")]
    CandleError(#[from] candle_core::Error),

    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, SmolError>;

// Implement conversion from tokenizer errors
impl From<tokenizers::Error> for SmolError {
    fn from(err: tokenizers::Error) -> Self {
        SmolError::TokenizerError(err.to_string())
    }
}

// Helper functions for common error cases
impl SmolError {
    pub fn shape_mismatch(expected: &[usize], got: &[usize]) -> Self {
        Self::ShapeError(format!(
            "Shape mismatch: expected {:?}, got {:?}",
            expected, got
        ))
    }

    pub fn device_mismatch(expected: &str, got: &str) -> Self {
        Self::DeviceError(format!(
            "Device mismatch: expected {}, got {}",
            expected, got
        ))
    }

    pub fn invalid_operation(msg: &str) -> Self {
        Self::InferenceError(msg.to_string())
    }
} 