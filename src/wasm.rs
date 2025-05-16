use wasm_bindgen::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    language_model::{LanguageModel, LanguageModelConfig, Architecture},
    GenerationConfig, Result,
};

#[wasm_bindgen]
pub struct WasmLanguageModel {
    model: LanguageModel,
}

#[wasm_bindgen]
#[derive(Serialize, Deserialize)]
pub struct WasmGenerationConfig {
    pub temperature: f32,
    pub max_tokens: usize,
    pub top_p: f32,
    pub system_prompt: Option<String>,
    pub stop_sequences: Vec<String>,
}

#[wasm_bindgen]
impl WasmLanguageModel {
    #[wasm_bindgen(constructor)]
    pub async fn new(config_json: &str) -> Result<WasmLanguageModel> {
        let config: LanguageModelConfig = serde_json::from_str(config_json)?;
        
        // Use CPU device for WASM
        let device = candle_core::Device::Cpu;
        
        // Load tokenizer from the specified path or URL
        let tokenizer = tokenizers::Tokenizer::from_file("tokenizer.json")?;
        
        let model = LanguageModel::new(config, tokenizer, device)?;
        Ok(WasmLanguageModel { model })
    }

    #[wasm_bindgen]
    pub async fn generate(&mut self, prompt: &str, config_json: &str) -> Result<String> {
        let config: WasmGenerationConfig = serde_json::from_str(config_json)?;
        let generation_config = GenerationConfig {
            temperature: config.temperature,
            max_tokens: config.max_tokens,
            top_p: config.top_p,
            system_prompt: config.system_prompt,
            stop_sequences: config.stop_sequences,
        };
        
        self.model.generate(prompt, &generation_config)
    }
}

// Error conversion for WASM
impl From<serde_json::Error> for crate::SmolError {
    fn from(err: serde_json::Error) -> Self {
        Self::ConfigError(err.to_string())
    }
}

#[wasm_bindgen(start)]
pub fn wasm_main() {
    #[cfg(feature = "wasm")]
    console_error_panic_hook::set_once();
} 