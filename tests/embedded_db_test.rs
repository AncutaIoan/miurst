use serde_json::json;
use anyhow::Result;
use miurst::embedded_db::EmbeddedDB;

fn fake_embed(text: &str) -> Vec<f32> {
    let mut v: Vec<f32> = text
        .bytes()
        .map(|b| b as f32 / 255.0)
        .collect();
    v.resize(32, 0.0);
    v
}

#[tokio::test]
async fn test_embedded_db_insert_query() -> Result<()> {
    // TEMP FILES
    let chunk_file = "test_chunks.db";
    let meta_file  = "test_meta.db";
    let snapshot   = "test_snapshot";

    // Remove old test files
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_dir_all(snapshot);

    let db = EmbeddedDB::new(16, 64, chunk_file, meta_file)?;

    // Insert test document
    let text = "Rust is fast.";
    let emb = fake_embed(text);
    let meta = json!({ "m": 1 });

    let _uuid = db.insert(emb.clone(), text.to_string(), meta.clone()).await?;

    // Query
    let hits = db.query(emb.clone(), 5, 32).await?;
    assert!(!hits.is_empty(), "Expected at least one result");

    assert_eq!(hits[0].chunk, text);
    assert_eq!(hits[0].metadata, meta);

    // SAVE SNAPSHOT
    db.save_all(snapshot).await?;

    // Reload into fresh DB
    let db2 = EmbeddedDB::new(16, 64, chunk_file, meta_file)?;
    db2.load_all(snapshot).await?;

    // Query again
    let hits2 = db2.query(emb.clone(), 5, 32).await?;
    assert!(!hits2.is_empty(), "Expected hits from reloaded DB");
    assert_eq!(hits2[0].chunk, text);

    Ok(())
}
