use crate::{Result, SmolError};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Supported model types
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ModelType {
    /// ONNX format models
    Onnx,
    /// OpenVINO IR format models
    OpenVino,
}

/// Represents a loaded model ready for inference
#[derive(Debug)]
pub struct Model {
    /// Path to the model file
    pub path: PathBuf,
    /// Type of the model
    pub model_type: ModelType,
    /// Model metadata
    pub metadata: ModelMetadata,
}

/// Metadata about the model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// Name of the model
    pub name: String,
    /// Version of the model
    pub version: String,
    /// Description of the model
    pub description: Option<String>,
    /// Input shape requirements
    pub input_shape: Vec<usize>,
    /// Output shape information
    pub output_shape: Vec<usize>,
}

impl Model {
    /// Load a model from the given path
    pub fn load(path: impl Into<PathBuf>, model_type: ModelType) -> Result<Self> {
        let path = path.into();
        
        if !path.exists() {
            return Err(SmolError::ModelLoadError(format!(
                "Model file not found: {}",
                path.display()
            )));
        }

        // Here we would actually load and validate the model file
        // This is a placeholder that would be replaced with actual loading logic
        let metadata = ModelMetadata {
            name: path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string(),
            version: "1.0".to_string(),
            description: None,
            input_shape: vec![],  // Would be populated from actual model
            output_shape: vec![], // Would be populated from actual model
        };

        Ok(Self {
            path,
            model_type,
            metadata,
        })
    }
} 