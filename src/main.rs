use anyhow::Result;
use serde_json::json;
use miurst::embedded_db::EmbeddedDB;

/// Fake embedder used only for demonstration.
/// Replace this with your real embedding model in your RAG service.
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
    println!("Miurst Example: Insert + Query + Snapshot + WAL Recovery\n");

    //
    // INITIALIZE DB WITH WAL
    //
    let db = EmbeddedDB::new(
        16,              // HNSW M
        64,              // ef_construction
        "chunks.db",     // chunk store file
        "metadata.db",   // metadata store file
        "wal.log",       // NEW: write-ahead log
    )?;

    //
    // LOAD SNAPSHOT + REPLAY WAL IF THEY EXIST
    //
    let snapshot_dir = "snapshot";

    if std::path::Path::new(snapshot_dir).exists() {
        println!("Loading snapshot + WAL recovery...");
        db.load_all(snapshot_dir).await?;
        println!("Snapshot + WAL loaded.\n");
    } else {
        println!("No snapshot found. Starting fresh.\n");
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
        println!("Inserted: \"{}\"  (external_id = {})", text, external_id);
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
    // SAVE SNAPSHOT (atomic) + TRUNCATE WAL
    //
    println!("Saving DB snapshot...");
    db.save_all(snapshot_dir).await?;
    println!("Snapshot saved. WAL truncated.\n");

    Ok(())
}
