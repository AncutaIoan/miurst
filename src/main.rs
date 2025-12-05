use anyhow::Result;
use serde_json::json;

use miurst::embedded_db::EmbeddedDB;

/// This is ONLY for testing.
/// Replace it with your real embedding model.
fn fake_embed(text: &str) -> Vec<f32> {
    // Example:
    // Convert each char to f32 and pad to dim 32
    let mut v: Vec<f32> = text
        .bytes()
        .map(|b| b as f32 / 255.0)
        .collect();

    v.resize(32, 0.0);
    v
}

#[tokio::main]
async fn main() -> Result<()> {
    println!("Miurst Example: Insert + Query");

    // Create DB components
    // These files will be created on disk!
    let db = EmbeddedDB::new(
        16,                 // HNSW M
        64,                 // ef_construction
        "chunks.db",        // chunk store
        "metadata.db",      // metadata store
    )?;

    //
    // INSERT SOME DOCUMENTS
    //
    let docs = vec![
        "Rust is a systems programming language.",
        "Cats are wonderful pets.",
        "HNSW is a fast ANN algorithm.",
        "Rust ownership prevents data races.",
        "Dogs are loyal companions.",
    ];

    println!("\nInserting documents...\n");

    for text in &docs {
        let embedding = fake_embed(text);     // vectorize text
        let metadata = json!({
            "source": "example",
            "length": text.len()
        });

        let external_id = db.insert(embedding, text.to_string(), metadata).await?;
        println!("Inserted: \"{}\"  (id = {})", text, external_id);
    }

    //
    // RUN A QUERY
    //
    let query_text = "Tell me about Rust programming";
    let query_vec = fake_embed(query_text);

    println!("\nSearching for: \"{}\"\n", query_text);

    let results = db.query(query_vec, 3, 64).await?;

    for (i, r) in results.iter().enumerate() {
        println!("Result {i}:");
        println!("  Score:     {}", r.score);
        println!("  Chunk:     {}", r.chunk);
        println!("  Metadata:  {}", r.metadata);
        println!();
    }

    //
    // SAVE EVERYTHING
    //
    println!("Saving DB snapshot...");
    db.save_all("snapshot").await?;
    println!("Saved to /snapshot folder.");

    Ok(())
}
