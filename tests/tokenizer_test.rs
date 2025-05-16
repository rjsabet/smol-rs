use std::path::PathBuf;
use tokenizers::Tokenizer;
use tokio;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    println!("Testing tokenizer loading...");

    // Path to the tokenizer
    let tokenizer_path = PathBuf::from(
        "/Users/admin/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM-500M-Instruct/snapshots/a7da5b986cb59b408707209984f360a5f4ad7e47/tokenizer.json",
    );
    
    println!("Attempting to load tokenizer from: {}", tokenizer_path.display());
    
    // Check if the file exists
    if !tokenizer_path.exists() {
        println!("Tokenizer file not found!");
        return Err(Box::<dyn std::error::Error + Send + Sync>::from(
            std::io::Error::new(std::io::ErrorKind::NotFound, "Tokenizer file not found")
        ));
    }
    
    // Try to load the tokenizer
    match Tokenizer::from_file(&tokenizer_path) {
        Ok(tokenizer) => {
            println!("Tokenizer loaded successfully!");
            
            // Test tokenization of a simple string
            let encoding = match tokenizer.encode("Hello, world!", true) {
                Ok(enc) => enc,
                Err(e) => return Err(Box::<dyn std::error::Error + Send + Sync>::from(
                    std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                ))
            };
            
            println!("Tokens for 'Hello, world!': {:?}", encoding.get_ids());
            
            // Test detokenization
            let decoded = match tokenizer.decode(encoding.get_ids(), true) {
                Ok(dec) => dec,
                Err(e) => return Err(Box::<dyn std::error::Error + Send + Sync>::from(
                    std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                ))
            };
            
            println!("Decoded text: {}", decoded);
            
            Ok(())
        },
        Err(e) => {
            println!("Failed to load tokenizer: {}", e);
            Err(Box::<dyn std::error::Error + Send + Sync>::from(
                std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
            ))
        }
    }
} 