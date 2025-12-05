use anyhow::Result;
use serde_json::json;
use miurst::embedded_db::EmbeddedDB;

/// Fake embedder used only for demo.
/// Replace with your service-level embedding.
fn fake_embed(text: &str) -> Vec<f32> {
    let mut v: Vec<f32> = text
        .bytes()
        .map(|b| b as f32 / 255.0)
        .collect();
    v.resize(32, 0.0);
    v
}

#[tokio::main]
async fn main() -> Result<()> {
    println!("Miurst Example: Insert + Query + Load Snapshot\n");

    //
    // Initialize DB
    //
    let db = EmbeddedDB::new(
        16,
        64,
        "chunks.db",
        "metadata.db",
    )?;

    //
    // LOAD SNAPSHOT IF EXISTS
    //
    let snapshot_dir = "snapshot";

    if std::path::Path::new(snapshot_dir).exists() {
        println!("Loading snapshot...");
        db.load_all(snapshot_dir).await?;
        println!("Snapshot loaded.\n");
    } else {
        println!("No existing snapshot found.\n");
    }

    //
    // INSERT DOCUMENTS
    //
    let docs = vec![
        "Rust is a systems programming language.",
        "Cats are wonderful pets.",
        "HNSW is a fast ANN algorithm.",
        "Rust ownership prevents data races.",
        "Dogs are loyal companions.",
    ];

    println!("Inserting documents...\n");

    for text in &docs {
        let embedding = fake_embed(text);
        let metadata = json!({
            "source": "example",
            "length": text.len()
        });

        let external_id = db.insert(embedding, text.to_string(), metadata).await?;
        println!("Inserted: \"{}\"  (id = {})", text, external_id);
    }

    //
    // QUERY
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
    // SAVE SNAPSHOT
    //
    println!("Saving DB snapshot...");
    db.save_all(snapshot_dir).await?;
    println!("Saved to snapshot/ folder.");

    Ok(())
}
