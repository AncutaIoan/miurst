use serde_json::json;
use anyhow::Result;
use miurst::embedded_db::EmbeddedDB;

fn fake_embed(text: &str) -> Vec<f32> {
    let mut v: Vec<f32> =
        text.bytes().map(|b| b as f32 / 255.0).collect();
    v.resize(32, 0.0);
    v
}

#[tokio::test]
async fn test_embedded_db_insert_query() -> Result<()> {
    let chunk_file = "test_chunks.db";
    let meta_file  = "test_meta.db";
    let wal_file   = "test_wal.log";
    let snapshot   = "test_snapshot";

    // Clean previous test run
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_file(wal_file);
    let _ = std::fs::remove_dir_all(snapshot);

    let db = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;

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
    let db2 = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;
    db2.load_all(snapshot).await?;

    // Query again
    let hits2 = db2.query(emb.clone(), 5, 32).await?;
    assert!(!hits2.is_empty(), "Expected hits from reloaded DB");
    assert_eq!(hits2[0].chunk, text);

    Ok(())
}


#[tokio::test]
async fn test_embedded_db_wal_recovery() -> Result<()> {
    let chunk_file = "wal_chunks.db";
    let meta_file  = "wal_meta.db";
    let wal_file   = "wal_recovery.log";
    let snapshot   = "wal_snapshot"; // we will NOT create this

    // Clean up
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_file(wal_file);
    let _ = std::fs::remove_dir_all(snapshot);

    // 1. Start DB, insert data (this writes chunks/meta/WAL, but no snapshot)
    {
        let db = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;
        let text = "WAL keeps me safe.";
        let emb = fake_embed(text);
        let meta = json!({ "tag": "wal-test" });

        db.insert(emb.clone(), text.to_string(), meta.clone()).await?;

        // Drop db here (simulated crash: index + idmap lost, files remain)
    }

    // 2. Recreate DB from same files
    let db2 = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;

    db2.load_all(snapshot).await?;

    // 3. Query using same embedding
    let emb = fake_embed("WAL keeps me safe.");
    let hits = db2.query(emb.clone(), 5, 32).await?;

    assert!(
        !hits.is_empty(),
        "Expected results recovered from WAL-only path"
    );
    assert!(hits[0].chunk.contains("WAL keeps me safe"));

    Ok(())
}


#[tokio::test]
async fn test_embedded_db_wal_truncate() -> Result<()> {
    let chunk_file = "truncate_chunks.db";
    let meta_file  = "truncate_meta.db";
    let wal_file   = "truncate.log";
    let snapshot   = "truncate_snapshot";

    // Cleanup
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_file(wal_file);
    let _ = std::fs::remove_dir_all(snapshot);

    let db = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;

    let emb = fake_embed("test WAL truncate");
    db.insert(emb.clone(), "test WAL truncate".into(), json!({})).await?;

    // WAL should NOT be empty before snapshot
    let wal_size_before = std::fs::metadata(wal_file)?.len();
    assert!(wal_size_before > 0, "WAL should contain entries");

    // Save snapshot → WAL flushed & truncated
    db.save_all(snapshot).await?;

    let wal_size_after = std::fs::metadata(wal_file)?.len();
    assert_eq!(wal_size_after, 0, "WAL must be truncated after snapshot");

    Ok(())
}
