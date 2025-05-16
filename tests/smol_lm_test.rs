use smol_rs::{GenerationConfig, InferenceEngine, Model, ModelConfig, ModelType};
use std::path::PathBuf;
use tokio;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    println!("Loading SmolLM-360M-Instruct model...");

    // Path to your local model
    let model_path = PathBuf::from("/tmp/smollm/onnx/model.onnx");

    // Create a default config and set the model path
    let mut config = ModelConfig::default();
    config.model_path = PathBuf::from("/tmp/smollm"); // For finding tokenizer and other files
    config.num_threads = Some(4);
    config.use_gpu = false;

    // Load the model (specify that it's an ONNX model)
    let model = Model::load(model_path, ModelType::Onnx)?;
    println!("Model loaded successfully!");

    // Configure generation
    let generation_config = GenerationConfig {
        temperature: 0.7,
        max_tokens: 1024,
        top_p: 0.9,
        system_prompt: Some("You are a helpful assistant.".to_string()),
        stop_sequences: vec![],
    };

    // Create inference engine
    let engine = InferenceEngine::new(model, config, generation_config).await?;
    println!("Inference engine initialized!");

    // Initialize the engine
    engine.initialize().await?;

    // Run inference
    println!("Testing inference with prompt...");
    println!("Prompt: What is the Rust programming language?");
    let result = engine
        .run_inference("What is the Rust programming language?")
        .await?;

    println!("Generated response: {}", result.text);
    println!("Tokens generated: {}", result.token_count);
    println!("Inference time: {}ms", result.inference_time_ms);

    Ok(())
} 